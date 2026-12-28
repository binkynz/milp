//! Deterministic run control, cooperative stopping, and operation tallies.
//!
//! [`RunControl`] borrows a caller-owned [`DetClock`] directly and enforces optional
//! [`StopCap`], [`BudgetCap`], multiple [`CancelToken`]s, an optional atomic winning-work
//! ceiling, and iteration limits without reading wall-clock time or exposing remaining
//! time on hard stop caps.

use core::num::NonZeroU64;
use core::sync::atomic::{AtomicU64, Ordering};

pub use milp_core::clock::StopCap;
use milp_core::clock::{
    BudgetCap, BudgetGuard, CancelToken, CounterFamily, Deadline, DetClock, FamilyWeights, Ops,
    SIMPLEX_PIVOT_OPS, StopGuard, Work, WorkMark,
};

/// Reason a [`RunControl`] stop check halted execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StopKind {
    /// A cooperative [`CancelToken`] signaled cancellation.
    Cancelled,
    /// An enclosing hard [`StopCap`], clock deadline, or work ceiling expired.
    WorkLimit,
    /// A scoped planning [`BudgetCap`] was exhausted.
    BudgetLimit,
    /// The configured simplex iteration limit was reached.
    IterationLimit,
}

/// Unweighted simplex lifecycle counters accumulated during a solve or phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Tallies {
    /// Total simplex iterations executed.
    pub iterations: u64,
    /// Total primal simplex pivots accepted.
    pub primal_pivots: u64,
    /// Total dual simplex pivots accepted.
    pub dual_pivots: u64,
    /// Total full basis LU refactorizations performed.
    pub refactorizations: u64,
    /// Total incremental basis factor updates applied.
    pub updates: u64,
    /// Total primal/dual residual checks performed.
    pub residual_checks: u64,
    /// Total exact-arithmetic verification or certification checks performed.
    pub exact_checks: u64,
}

impl Tallies {
    /// Zeroed tally record.
    pub const ZERO: Tallies = Tallies {
        iterations: 0,
        primal_pivots: 0,
        dual_pivots: 0,
        refactorizations: 0,
        updates: 0,
        residual_checks: 0,
        exact_checks: 0,
    };

    /// Returns the saturating sum of primal and dual pivots.
    #[must_use]
    pub const fn total_pivots(&self) -> u64 {
        self.primal_pivots.saturating_add(self.dual_pivots)
    }

    /// Saturatingly folds `other` into `self`.
    pub fn merge(&mut self, other: &Tallies) {
        self.iterations = self.iterations.saturating_add(other.iterations);
        self.primal_pivots = self.primal_pivots.saturating_add(other.primal_pivots);
        self.dual_pivots = self.dual_pivots.saturating_add(other.dual_pivots);
        self.refactorizations = self.refactorizations.saturating_add(other.refactorizations);
        self.updates = self.updates.saturating_add(other.updates);
        self.residual_checks = self.residual_checks.saturating_add(other.residual_checks);
        self.exact_checks = self.exact_checks.saturating_add(other.exact_checks);
    }
}

/// Active clock handle inside [`RunControl`], delegating scoped deadlines to [`DetClock`]'s stack.
#[derive(Debug)]
enum ClockHandle<'a> {
    Root(&'a mut DetClock),
    Budget {
        guard: BudgetGuard<'a>,
        weights: FamilyWeights,
        cancel_probe: &'a DetClock,
    },
    Stop {
        guard: StopGuard<'a>,
        weights: FamilyWeights,
        cancel_probe: &'a DetClock,
    },
}

impl ClockHandle<'_> {
    fn now(&self) -> WorkMark {
        match self {
            ClockHandle::Root(clock) => clock.now(),
            ClockHandle::Budget { guard, .. } => guard.view().now(),
            ClockHandle::Stop { guard, .. } => guard.view().now(),
        }
    }

    fn weights(&self) -> FamilyWeights {
        match self {
            ClockHandle::Root(clock) => clock.weights(),
            ClockHandle::Budget { weights, .. } | ClockHandle::Stop { weights, .. } => *weights,
        }
    }

    fn is_stop_expired(&self) -> bool {
        match self {
            ClockHandle::Root(clock) => clock.is_expired(),
            ClockHandle::Budget { .. } => false,
            ClockHandle::Stop { guard, .. } => guard.is_stopped(),
        }
    }

    fn is_budget_expired(&self) -> bool {
        match self {
            ClockHandle::Budget { guard, .. } => guard.is_expired(),
            ClockHandle::Root(_) | ClockHandle::Stop { .. } => false,
        }
    }

    fn is_clock_cancelled(&self) -> bool {
        match self {
            ClockHandle::Root(clock) => clock.is_cancelled(),
            ClockHandle::Budget { cancel_probe, .. } | ClockHandle::Stop { cancel_probe, .. } => {
                cancel_probe.is_cancelled()
            }
        }
    }

    fn clock_cancel_token(&self) -> Option<&CancelToken> {
        match self {
            ClockHandle::Root(clock) => clock.cancel_token(),
            ClockHandle::Budget { cancel_probe, .. } | ClockHandle::Stop { cancel_probe, .. } => {
                cancel_probe.cancel_token()
            }
        }
    }

    fn record(&mut self, family: CounterFamily, ops: Ops) -> Work {
        match self {
            ClockHandle::Root(clock) => clock.record(family, ops),
            ClockHandle::Budget { guard, weights, .. } => guard.record(*weights, family, ops),
            ClockHandle::Stop { guard, weights, .. } => guard.record(*weights, family, ops),
        }
    }

    fn charge(&mut self, work: Work) {
        match self {
            ClockHandle::Root(clock) => clock.charge(work),
            ClockHandle::Budget { guard, .. } => guard.charge(work),
            ClockHandle::Stop { guard, .. } => guard.charge(work),
        }
    }

    fn stack_budget_remaining(&self) -> Option<Work> {
        match self {
            ClockHandle::Budget { guard, .. } => Some(guard.remaining()),
            ClockHandle::Root(_) | ClockHandle::Stop { .. } => None,
        }
    }
}

/// Single-owner deterministic execution control wrapping a [`DetClock`].
///
/// Hard [`StopCap`] deadlines are kept separate from planning [`BudgetCap`] deadlines
/// so hard limits are never leaked through [`RunControl::budget_remaining`].
#[derive(Debug)]
pub struct RunControl<'a> {
    clock: ClockHandle<'a>,
    cancels: Vec<&'a CancelToken>,
    work_ceiling: Option<&'a AtomicU64>,
    start: WorkMark,
    stop_deadline: Deadline,
    budget_deadline: Deadline,
    iteration_limit: Option<u64>,
    tallies: Tallies,
}

impl<'a> RunControl<'a> {
    /// Creates a run controller borrowing `clock` with no extra local deadlines.
    #[must_use]
    pub fn new(clock: &'a mut DetClock) -> RunControl<'a> {
        let start = clock.now();
        RunControl {
            clock: ClockHandle::Root(clock),
            cancels: Vec::new(),
            work_ceiling: None,
            start,
            stop_deadline: Deadline::NONE,
            budget_deadline: Deadline::NONE,
            iteration_limit: None,
            tallies: Tallies::ZERO,
        }
    }

    /// Tightens the hard [`StopCap`] deadline without exposing remaining stop work.
    #[must_use]
    pub fn with_stop(mut self, cap: StopCap) -> RunControl<'a> {
        let deadline = Deadline::at(self.clock.now().saturating_add(cap.get()));
        self.stop_deadline = self.stop_deadline.tighten(deadline);
        self
    }

    /// Tightens the scoped planning [`BudgetCap`] deadline.
    #[must_use]
    pub fn with_budget(mut self, cap: BudgetCap) -> RunControl<'a> {
        let deadline = Deadline::at(self.clock.now().saturating_add(cap.get()));
        self.budget_deadline = self.budget_deadline.tighten(deadline);
        self
    }

    /// Attaches an additional cooperative [`CancelToken`] without replacing prior tokens.
    #[must_use]
    pub fn with_cancel(mut self, cancel: &'a CancelToken) -> RunControl<'a> {
        self.cancels.push(cancel);
        self
    }

    /// Attaches a shared atomic work ceiling so concurrent workers stop once
    /// `clock.now().get() >= ceiling.load(Ordering::Relaxed)`.
    #[must_use]
    pub fn with_work_ceiling(mut self, ceiling: &'a AtomicU64) -> RunControl<'a> {
        self.work_ceiling = Some(ceiling);
        self
    }

    /// Applies a simplex iteration limit (`None` leaves iterations unlimited).
    #[must_use]
    pub fn with_iteration_limit(mut self, limit: Option<u64>) -> RunControl<'a> {
        self.iteration_limit = limit;
        self
    }

    /// Runs `f` inside a nested scope with tighter optional caps and iteration allowance.
    ///
    /// Deadlines are delegated directly to [`DetClock`]'s RAII frame stack whenever `budget`
    /// or `stop` is supplied, `self.tallies.iterations` is subtracted from any active parent
    /// iteration limit, and child tallies are merged back on both `Ok` and `Err` outcomes.
    pub fn scope<R>(
        &mut self,
        budget: Option<BudgetCap>,
        stop: Option<StopCap>,
        iter_limit: Option<NonZeroU64>,
        f: impl FnOnce(&mut RunControl<'_>) -> R,
    ) -> R {
        let remaining_iters = self
            .iteration_limit
            .map(|cap| cap.saturating_sub(self.tallies.iterations));
        let combined_iters = match (remaining_iters, iter_limit) {
            (Some(a), Some(b)) => Some(a.min(b.get())),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b.get()),
            (None, None) => None,
        };
        let parent_start = self.clock.now();
        let next_budget =
            Deadline::from_option(budget.map(|cap| parent_start.saturating_add(cap.get())));
        let next_stop =
            Deadline::from_option(stop.map(|cap| parent_start.saturating_add(cap.get())));
        let env = ScopeEnv {
            cancels: self.cancels.clone(),
            work_ceiling: self.work_ceiling,
            start: parent_start,
            stop_deadline: self.stop_deadline.tighten(next_stop),
            budget_deadline: self.budget_deadline.tighten(next_budget),
            iteration_limit: combined_iters,
            weights: self.clock.weights(),
        };

        let (result, child_tallies) = match (budget, stop) {
            (None, None) => self.run_unbounded_scope(parent_start, combined_iters, f),
            _ => run_clock_scope(&mut self.clock, env, budget, stop, f),
        };
        self.tallies.merge(&child_tallies);
        result
    }

    fn run_unbounded_scope<R>(
        &mut self,
        parent_start: WorkMark,
        combined_iters: Option<u64>,
        f: impl FnOnce(&mut RunControl<'_>) -> R,
    ) -> (R, Tallies) {
        let saved_start = self.start;
        let saved_iter = self.iteration_limit;
        let saved_tallies = self.tallies;
        self.start = parent_start;
        self.iteration_limit = combined_iters;
        self.tallies = Tallies::ZERO;
        let out = f(self);
        let taken = self.tallies;
        self.start = saved_start;
        self.iteration_limit = saved_iter;
        self.tallies = saved_tallies;
        (out, taken)
    }

    /// Returns the current monotonic [`WorkMark`].
    #[must_use]
    pub fn now(&self) -> WorkMark {
        self.clock.now()
    }

    /// Takes a monotonic [`WorkMark`] snapshot for delta work measurement.
    #[must_use]
    pub fn mark(&self) -> WorkMark {
        self.clock.now()
    }

    /// Returns the deterministic [`Work`] elapsed since `earlier`.
    #[must_use]
    pub fn since(&self, earlier: WorkMark) -> Work {
        self.clock.now().saturating_since(earlier)
    }

    /// Returns the deterministic [`Work`] elapsed since this controller was created.
    #[must_use]
    pub fn elapsed(&self) -> Work {
        self.clock.now().saturating_since(self.start)
    }

    /// Returns remaining planning budget derived solely from [`BudgetCap`].
    ///
    /// Hard [`StopCap`] deadlines and shared work ceilings are intentionally excluded to
    /// preserve prefix invariance.
    #[must_use]
    pub fn budget_remaining(&self) -> Option<Work> {
        let now = self.clock.now();
        match (
            self.budget_deadline.remaining(now),
            self.clock.stack_budget_remaining(),
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Records `ops` in `family` and returns the priced deterministic [`Work`].
    pub fn record(&mut self, family: CounterFamily, ops: Ops) -> Work {
        self.clock.record(family, ops)
    }

    /// Saturatingly charges `work` directly on the borrowed clock.
    pub fn charge(&mut self, work: Work) {
        self.clock.charge(work);
    }

    /// Increments the simplex iteration tally.
    pub fn record_iteration(&mut self) {
        self.tallies.iterations = self.tallies.iterations.saturating_add(1);
    }

    /// Records one primal simplex pivot and charges [`SIMPLEX_PIVOT_OPS`].
    pub fn record_primal_pivot(&mut self) -> Work {
        self.tallies.primal_pivots = self.tallies.primal_pivots.saturating_add(1);
        self.clock.record(CounterFamily::Engine, SIMPLEX_PIVOT_OPS)
    }

    /// Records one dual simplex pivot and charges [`SIMPLEX_PIVOT_OPS`].
    pub fn record_dual_pivot(&mut self) -> Work {
        self.tallies.dual_pivots = self.tallies.dual_pivots.saturating_add(1);
        self.clock.record(CounterFamily::Engine, SIMPLEX_PIVOT_OPS)
    }

    /// Records one basis refactorization with `ops` in [`CounterFamily::Factorisation`].
    pub fn record_refactorization(&mut self, ops: Ops) -> Work {
        self.tallies.refactorizations = self.tallies.refactorizations.saturating_add(1);
        self.clock.record(CounterFamily::Factorisation, ops)
    }

    /// Records one basis update with `ops` in [`CounterFamily::Update`].
    pub fn record_update(&mut self, ops: Ops) -> Work {
        self.tallies.updates = self.tallies.updates.saturating_add(1);
        self.clock.record(CounterFamily::Update, ops)
    }

    /// Records one residual check with `ops` in [`CounterFamily::Scan`].
    pub fn record_residual_check(&mut self, ops: Ops) -> Work {
        self.tallies.residual_checks = self.tallies.residual_checks.saturating_add(1);
        self.clock.record(CounterFamily::Scan, ops)
    }

    /// Records one 384-bit exact check with `ops` in [`CounterFamily::Correction384`].
    pub fn record_exact_check(&mut self, ops: Ops) -> Work {
        self.tallies.exact_checks = self.tallies.exact_checks.saturating_add(1);
        self.clock.record(CounterFamily::Correction384, ops)
    }

    /// Records one wide multi-precision exact check with `ops` in
    /// [`CounterFamily::CorrectionWide`].
    #[cfg(feature = "bigint")]
    pub fn record_exact_wide_check(&mut self, ops: Ops) -> Work {
        self.tallies.exact_checks = self.tallies.exact_checks.saturating_add(1);
        self.clock.record(CounterFamily::CorrectionWide, ops)
    }

    /// Returns `true` if the clock's cancel token or any attached token is cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.clock.is_clock_cancelled() || self.cancels.iter().any(|tok| tok.is_cancelled())
    }

    /// Evaluates cooperative cancellation, work/budget deadlines, work ceiling, and
    /// iteration limits.
    #[must_use]
    pub fn stop_reason(&self) -> Option<StopKind> {
        if self.is_cancelled() {
            return Some(StopKind::Cancelled);
        }
        let now = self.clock.now();
        if self.work_ceiling.is_some_and(|ceil| {
            let limit = ceil.load(Ordering::Relaxed);
            now.get() > limit
        }) {
            return Some(StopKind::WorkLimit);
        }
        if self.clock.is_stop_expired() || self.stop_deadline.is_reached(now) {
            return Some(StopKind::WorkLimit);
        }
        if self.clock.is_budget_expired() || self.budget_deadline.is_reached(now) {
            return Some(StopKind::BudgetLimit);
        }
        if self
            .iteration_limit
            .is_some_and(|limit| self.tallies.iterations >= limit)
        {
            return Some(StopKind::IterationLimit);
        }
        None
    }

    /// Returns `true` when any stop condition is active.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.stop_reason().is_some()
    }

    /// Returns accumulated simplex tallies for this controller.
    #[must_use]
    pub const fn tallies(&self) -> &Tallies {
        &self.tallies
    }

    /// Resets accumulated tallies to [`Tallies::ZERO`].
    pub fn reset_tallies(&mut self) {
        self.tallies = Tallies::ZERO;
    }

    /// Folds tallies accumulated by a child controller back into this controller.
    pub fn merge_tallies(&mut self, other: &Tallies) {
        self.tallies.merge(other);
    }

    /// Returns the family pricing weights of the underlying clock.
    #[must_use]
    pub(crate) fn weights(&self) -> FamilyWeights {
        self.clock.weights()
    }

    /// Clones the clock's cancel token and all attached cancel tokens for cross-worker
    /// propagation.
    #[must_use]
    pub(crate) fn cloned_cancels(&self) -> Vec<CancelToken> {
        let clock_tok = self.clock.clock_cancel_token();
        let mut out = Vec::with_capacity(self.cancels.len() + usize::from(clock_tok.is_some()));
        if let Some(tok) = clock_tok {
            out.push(tok.clone());
        }
        out.extend(self.cancels.iter().map(|tok| (*tok).clone()));
        out
    }

    /// Returns the remaining iteration allowance, if capped.
    #[must_use]
    pub(crate) fn remaining_iterations(&self) -> Option<u64> {
        self.iteration_limit
            .map(|cap| cap.saturating_sub(self.tallies.iterations))
    }

    /// Returns the remaining hard stop allowance from local deadlines, if capped.
    #[must_use]
    pub(crate) fn remaining_stop(&self) -> Option<StopCap> {
        self.stop_deadline
            .remaining(self.clock.now())
            .map(StopCap::new)
    }

    /// Returns the remaining planning budget allowance, if capped.
    #[must_use]
    pub(crate) fn remaining_budget(&self) -> Option<BudgetCap> {
        self.budget_remaining().map(BudgetCap::new)
    }

    /// Consumes this controller and returns its accumulated [`Tallies`].
    #[must_use]
    pub fn finish(self) -> Tallies {
        self.tallies
    }
}

struct ScopeEnv<'a> {
    cancels: Vec<&'a CancelToken>,
    work_ceiling: Option<&'a AtomicU64>,
    start: WorkMark,
    stop_deadline: Deadline,
    budget_deadline: Deadline,
    iteration_limit: Option<u64>,
    weights: FamilyWeights,
}

fn run_clock_scope<R>(
    clock: &mut ClockHandle<'_>,
    mut env: ScopeEnv<'_>,
    budget: Option<BudgetCap>,
    stop: Option<StopCap>,
    f: impl FnOnce(&mut RunControl<'_>) -> R,
) -> (R, Tallies) {
    let run_child = |handle: ClockHandle<'_>,
                     env: ScopeEnv<'_>,
                     f: Box<dyn FnOnce(&mut RunControl<'_>) -> R>| {
        let mut child = RunControl {
            clock: handle,
            cancels: env.cancels,
            work_ceiling: env.work_ceiling,
            start: env.start,
            stop_deadline: env.stop_deadline,
            budget_deadline: env.budget_deadline,
            iteration_limit: env.iteration_limit,
            tallies: Tallies::ZERO,
        };
        let out = f(&mut child);
        (out, child.tallies)
    };
    let f = Box::new(f);
    let weights = env.weights;
    match (clock, budget, stop) {
        (ClockHandle::Root(root), Some(b_cap), Some(s_cap)) => {
            let probe = root.clone();
            let guard = root.push_budget_with_stop(b_cap, s_cap);
            let handle = ClockHandle::Budget {
                guard,
                weights,
                cancel_probe: &probe,
            };
            run_child(handle, env, f)
        }
        (ClockHandle::Root(root), Some(b_cap), None) => {
            let probe = root.clone();
            let guard = root.push_budget(b_cap);
            let handle = ClockHandle::Budget {
                guard,
                weights,
                cancel_probe: &probe,
            };
            run_child(handle, env, f)
        }
        (ClockHandle::Root(root), None, Some(s_cap)) => {
            let probe = root.clone();
            let guard = root.push_stop(s_cap);
            let handle = ClockHandle::Stop {
                guard,
                weights,
                cancel_probe: &probe,
            };
            run_child(handle, env, f)
        }
        (
            ClockHandle::Budget {
                guard,
                cancel_probe,
                ..
            },
            Some(b_cap),
            Some(s_cap),
        ) => {
            let handle = ClockHandle::Budget {
                guard: guard.push_budget_with_stop(b_cap, s_cap),
                weights,
                cancel_probe,
            };
            run_child(handle, env, f)
        }
        (
            ClockHandle::Budget {
                guard,
                cancel_probe,
                ..
            },
            Some(b_cap),
            None,
        ) => {
            let handle = ClockHandle::Budget {
                guard: guard.push_budget(b_cap),
                weights,
                cancel_probe,
            };
            run_child(handle, env, f)
        }
        (
            ClockHandle::Budget {
                guard,
                cancel_probe,
                ..
            },
            None,
            Some(s_cap),
        ) => {
            let handle = ClockHandle::Stop {
                guard: guard.push_stop(s_cap),
                weights,
                cancel_probe,
            };
            run_child(handle, env, f)
        }
        (
            ClockHandle::Stop {
                guard,
                cancel_probe,
                ..
            },
            Some(b_cap),
            Some(s_cap),
        ) => {
            env.budget_deadline = env
                .budget_deadline
                .tighten(Deadline::at(env.start.saturating_add(b_cap.get())));
            let handle = ClockHandle::Stop {
                guard: guard.push_stop(s_cap),
                weights,
                cancel_probe,
            };
            run_child(handle, env, f)
        }
        (
            ClockHandle::Stop {
                guard,
                cancel_probe,
                ..
            },
            Some(b_cap),
            None,
        ) => {
            let handle = ClockHandle::Budget {
                guard: guard.push_budget(b_cap),
                weights,
                cancel_probe,
            };
            run_child(handle, env, f)
        }
        (
            ClockHandle::Stop {
                guard,
                cancel_probe,
                ..
            },
            None,
            Some(s_cap),
        ) => {
            let handle = ClockHandle::Stop {
                guard: guard.push_stop(s_cap),
                weights,
                cancel_probe,
            };
            run_child(handle, env, f)
        }
        (_, None, None) => unreachable!("handled by RunControl::run_unbounded_scope"),
    }
}

#[cfg(test)]
mod tests;
