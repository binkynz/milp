//! Deterministic run control, cooperative stopping, and operation tallies.
//!
//! [`RunControl`] borrows a caller-owned [`DetClock`] directly and enforces optional
//! [`StopCap`], [`BudgetCap`], [`CancelToken`], and iteration limits without reading
//! wall-clock time or exposing remaining time on hard stop caps.

pub use milp_core::clock::StopCap;
use milp_core::clock::{
    BudgetCap, CancelToken, CounterFamily, Deadline, DetClock, Ops, SIMPLEX_PIVOT_OPS, Work,
    WorkMark,
};

/// Reason a [`RunControl`] stop check halted execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StopKind {
    /// A cooperative [`CancelToken`] signaled cancellation.
    Cancelled,
    /// An enclosing hard [`StopCap`] or clock deadline expired.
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

/// Single-owner deterministic execution control wrapping a [`DetClock`].
///
/// Hard [`StopCap`] deadlines are kept separate from planning [`BudgetCap`] deadlines
/// so hard limits are never leaked through [`RunControl::budget_remaining`].
#[derive(Debug)]
pub struct RunControl<'a> {
    clock: &'a mut DetClock,
    cancel: Option<&'a CancelToken>,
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
            clock,
            cancel: None,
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

    /// Attaches an additional cooperative [`CancelToken`] to poll on stop checks.
    #[must_use]
    pub fn with_cancel(mut self, cancel: &'a CancelToken) -> RunControl<'a> {
        self.cancel = Some(cancel);
        self
    }

    /// Applies a simplex iteration limit (`None` leaves iterations unlimited).
    #[must_use]
    pub fn with_iteration_limit(mut self, limit: Option<u64>) -> RunControl<'a> {
        self.iteration_limit = limit;
        self
    }

    /// Reborrows this controller for a nested phase with optional tighter caps.
    ///
    /// The returned child starts with zeroed [`Tallies`] that callers can fold back
    /// via [`Tallies::merge`] once the nested phase completes.
    pub fn child(&mut self, budget: Option<BudgetCap>, stop: Option<StopCap>) -> RunControl<'_> {
        let start = self.clock.now();
        let next_budget = Deadline::from_option(budget.map(|cap| start.saturating_add(cap.get())));
        let next_stop = Deadline::from_option(stop.map(|cap| start.saturating_add(cap.get())));
        RunControl {
            clock: self.clock,
            cancel: self.cancel,
            start,
            stop_deadline: self.stop_deadline.tighten(next_stop),
            budget_deadline: self.budget_deadline.tighten(next_budget),
            iteration_limit: self.iteration_limit,
            tallies: Tallies::ZERO,
        }
    }

    /// Reborrows this controller for a nested phase with an optional iteration limit.
    ///
    /// Combines the caller's remaining iteration allowance with `limit` via `min`,
    /// starts with zeroed [`Tallies`], and inherits active deadlines and cancellation.
    /// Callers must merge the child's tallies back via [`RunControl::merge_tallies`]
    /// on both `Ok` and `Err` paths.
    pub(crate) fn child_with_iteration_limit(&mut self, limit: Option<u64>) -> RunControl<'_> {
        let start = self.clock.now();
        let remaining = self
            .iteration_limit
            .map(|cap| cap.saturating_sub(self.tallies.iterations));
        let combined = match (remaining, limit) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        RunControl {
            clock: self.clock,
            cancel: self.cancel,
            start,
            stop_deadline: self.stop_deadline,
            budget_deadline: self.budget_deadline,
            iteration_limit: combined,
            tallies: Tallies::ZERO,
        }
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
    /// Hard [`StopCap`] deadlines are intentionally excluded to preserve prefix invariance.
    #[must_use]
    pub fn budget_remaining(&self) -> Option<Work> {
        self.budget_deadline.remaining(self.clock.now())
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

    /// Records one exact check with `ops` in [`CounterFamily::CorrectionWide`].
    pub fn record_exact_check(&mut self, ops: Ops) -> Work {
        self.tallies.exact_checks = self.tallies.exact_checks.saturating_add(1);
        self.clock.record(CounterFamily::CorrectionWide, ops)
    }

    /// Returns `true` if either the clock's cancel token or attached token is cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.clock.is_cancelled() || self.cancel.is_some_and(CancelToken::is_cancelled)
    }

    /// Evaluates cooperative cancellation, work/budget deadlines, and iteration limits.
    #[must_use]
    pub fn stop_reason(&self) -> Option<StopKind> {
        if self.is_cancelled() {
            return Some(StopKind::Cancelled);
        }
        let now = self.clock.now();
        if self.clock.is_expired() || self.stop_deadline.is_reached(now) {
            return Some(StopKind::WorkLimit);
        }
        if self.budget_deadline.is_reached(now) {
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

    /// Consumes this controller and returns its accumulated [`Tallies`].
    #[must_use]
    pub fn finish(self) -> Tallies {
        self.tallies
    }
}

#[cfg(test)]
mod tests;
