//! Cooperative deterministic run limits, stop reasons, tallies, and [`RunControl`].

use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    BudgetCap, CancelToken, ClockDelta, CounterFamily, Deadline, DetClock, Ops, Work, WorkMark,
};
use crate::units::{FiniteF64, NotFiniteError};

/// Normalizes `-0.0` to `+0.0`, leaving all other floating-point values unchanged.
#[inline]
#[must_use]
fn canonical_zero(v: f64) -> f64 {
    if v.total_cmp(&-0.0).is_eq() { 0.0 } else { v }
}

/// Reason execution stopped before reaching a terminal outcome.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopKind {
    /// Iteration count reached [`RunLimits::iter_limit`].
    IterLimit,
    /// Active clock reached [`RunLimits::budget_deadline`].
    WorkBudget,
    /// Active clock reached [`RunLimits::stop_deadline`] or clock frame expired.
    WorkStop,
    /// Objective value satisfied or exceeded [`RunLimits::cutoff`].
    Cutoff,
    /// Clock work reached the shared atomic race ceiling.
    RaceCeiling,
    /// External cooperative [`CancelToken`] fired.
    Cancelled,
}

/// Plain `Copy` execution limits evaluated cooperatively by [`RunControl`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RunLimits {
    iter_limit: Option<u64>,
    stop_deadline: Deadline,
    budget_deadline: Deadline,
    cutoff: Option<FiniteF64>,
}

impl RunLimits {
    /// Constructs unbounded execution limits.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            iter_limit: None,
            stop_deadline: Deadline::NONE,
            budget_deadline: Deadline::NONE,
            cutoff: None,
        }
    }

    /// Iteration limit, if set.
    #[must_use]
    pub const fn iter_limit(self) -> Option<u64> {
        self.iter_limit
    }

    /// Hard stop deadline.
    #[must_use]
    pub const fn stop_deadline(self) -> Deadline {
        self.stop_deadline
    }

    /// Planning budget deadline.
    #[must_use]
    pub const fn budget_deadline(self) -> Deadline {
        self.budget_deadline
    }

    /// Objective cutoff, if set (with `-0.0` normalized to `+0.0`).
    #[must_use]
    pub const fn cutoff(self) -> Option<FiniteF64> {
        self.cutoff
    }

    /// Returns a copy with `iter_limit` set.
    #[must_use]
    pub const fn with_iter_limit(mut self, limit: u64) -> Self {
        self.iter_limit = Some(limit);
        self
    }

    /// Returns a copy with `stop_deadline` tightened to `deadline`.
    #[must_use]
    pub fn with_stop_deadline(mut self, deadline: Deadline) -> Self {
        self.stop_deadline = self.stop_deadline.tighten(deadline);
        self
    }

    /// Returns a copy with `budget_deadline` tightened to `deadline`.
    #[must_use]
    pub fn with_budget_deadline(mut self, deadline: Deadline) -> Self {
        self.budget_deadline = self.budget_deadline.tighten(deadline);
        self
    }

    /// Returns a copy with validated finite `cutoff` set (`-0.0` normalized to `+0.0`).
    ///
    /// # Errors
    ///
    /// Returns [`NotFiniteError`] if `cutoff` is non-finite.
    pub fn with_cutoff(mut self, cutoff: f64) -> Result<Self, NotFiniteError> {
        let valid = FiniteF64::new(canonical_zero(cutoff))?;
        self.cutoff = Some(valid);
        Ok(self)
    }
}

/// Cumulative deterministic operation and iteration tallies for a solve call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Tallies {
    /// Total simplex or barrier iterations performed.
    pub iterations: u64,
    /// Total basis refactorizations performed.
    pub refactorizations: u64,
    /// Total exact linear solves performed.
    pub exact_solves: u64,
    /// Total unweighted operations recorded through [`RunControl`].
    pub ops: u64,
    /// Total priced deterministic [`Work`] recorded through [`RunControl`].
    pub work: Work,
}

impl Tallies {
    /// Merges `other` into `self` using saturating arithmetic.
    pub fn merge(&mut self, other: &Self) {
        self.iterations = self.iterations.saturating_add(other.iterations);
        self.refactorizations = self.refactorizations.saturating_add(other.refactorizations);
        self.exact_solves = self.exact_solves.saturating_add(other.exact_solves);
        self.ops = self.ops.saturating_add(other.ops);
        self.work = self.work.saturating_add(other.work);
    }
}

/// Scoped child execution limits derived exclusively from a parent [`RunControl::child_limits`].
///
/// Deadlines are shifted relative to [`WorkMark::ZERO`] after intersecting any active clock-stack
/// frames, iterations already consumed by the parent are subtracted, and the parent clock's single
/// [`CancelToken`] is cloned so callers never pass raw parent [`RunLimits`] to a child clock.
#[derive(Clone, Debug)]
pub struct ChildLimits {
    limits: RunLimits,
    cancel: Option<CancelToken>,
}

impl ChildLimits {
    /// Relative execution limits shifted to start at [`WorkMark::ZERO`].
    #[must_use]
    pub const fn limits(&self) -> RunLimits {
        self.limits
    }

    /// Cooperative cancellation token cloned from the parent [`DetClock`], if any.
    #[must_use]
    pub const fn cancel(&self) -> Option<&CancelToken> {
        self.cancel.as_ref()
    }

    /// Returns a copy without the inherited iteration limit (for single exact certification solves
    /// triggered after an iteration-limited loop stops).
    #[must_use]
    pub fn without_iter_limit(mut self) -> Self {
        self.limits.iter_limit = None;
        self
    }
}

/// Cooperative deterministic execution controller wrapping a mutable [`DetClock`].
///
/// [`DetClock`] is the sole owner of any cooperative [`CancelToken`].
#[derive(Debug)]
pub struct RunControl<'a> {
    clock: &'a mut DetClock,
    limits: RunLimits,
    ceiling: Option<&'a AtomicU64>,
    tallies: Tallies,
    stop: Option<StopKind>,
}

impl<'a> RunControl<'a> {
    /// Creates a controller borrowing `clock` under `limits`.
    pub fn new(clock: &'a mut DetClock, limits: RunLimits) -> Self {
        Self {
            clock,
            limits,
            ceiling: None,
            tallies: Tallies::default(),
            stop: None,
        }
    }

    /// Creates a child controller borrowing a fresh worker `clock` under scoped [`ChildLimits`].
    pub fn from_child(clock: &'a mut DetClock, child: &'a ChildLimits) -> Self {
        Self {
            clock,
            limits: child.limits,
            ceiling: None,
            tallies: Tallies::default(),
            stop: None,
        }
    }

    /// Derives relative [`ChildLimits`] from remaining limits, clock-stack frames, iteration
    /// budget, and the parent clock's [`CancelToken`].
    ///
    /// # Errors
    ///
    /// Propagates [`NotFiniteError`] if the parent cutoff fails validation.
    pub fn child_limits(&self) -> Result<ChildLimits, NotFiniteError> {
        let now = self.clock.now();
        let min_w = |a: Option<Work>, b: Option<Work>| match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        };
        let mut limits = RunLimits::unbounded();
        if let Some(iter_limit) = self.limits.iter_limit() {
            limits = limits.with_iter_limit(iter_limit.saturating_sub(self.tallies.iterations));
        }
        let stack = self.clock.stack();
        if let Some(rem) = min_w(
            self.limits.budget_deadline().remaining(now),
            stack.current_budget_remaining(),
        ) {
            limits = limits.with_budget_deadline(Deadline::at(WorkMark::ZERO.saturating_add(rem)));
        }
        let frame_stop = stack
            .current_stop_deadline()
            .map(|d| d.saturating_since(now));
        if let Some(rem) = min_w(self.limits.stop_deadline().remaining(now), frame_stop) {
            limits = limits.with_stop_deadline(Deadline::at(WorkMark::ZERO.saturating_add(rem)));
        }
        if let Some(cutoff) = self.limits.cutoff() {
            limits = limits.with_cutoff(cutoff.get())?;
        }
        let cancel = self.clock.cancel_token().cloned();
        Ok(ChildLimits { limits, cancel })
    }

    /// Attaches a shared atomic race ceiling compared against `clock.now().get()`.
    #[must_use]
    pub const fn with_ceiling(mut self, ceiling: &'a AtomicU64) -> Self {
        self.ceiling = Some(ceiling);
        self
    }

    /// Underlying deterministic clock.
    #[must_use]
    pub const fn clock(&self) -> &DetClock {
        self.clock
    }

    /// Configured execution limits.
    #[must_use]
    pub const fn limits(&self) -> RunLimits {
        self.limits
    }

    /// Cumulative tallies recorded so far.
    #[must_use]
    pub const fn tallies(&self) -> &Tallies {
        &self.tallies
    }

    /// Mutable cumulative tallies.
    pub const fn tallies_mut(&mut self) -> &mut Tallies {
        &mut self.tallies
    }

    /// Latched [`StopKind`], if any limit or cancellation already fired.
    #[must_use]
    pub const fn stop_reason(&self) -> Option<StopKind> {
        self.stop
    }

    /// Evaluates and latches any active stop condition.
    pub fn check_stop(&mut self) -> Option<StopKind> {
        if self.stop.is_some() {
            return self.stop;
        }
        let now = self.clock.now();
        let reason = if self.clock.is_cancelled() {
            Some(StopKind::Cancelled)
        } else if self
            .clock
            .stack()
            .current_stop_deadline()
            .is_some_and(|d| now >= d)
            || self.limits.stop_deadline.is_reached(now)
        {
            Some(StopKind::WorkStop)
        } else if self
            .clock
            .stack()
            .current_budget_deadline()
            .is_some_and(|d| now >= d)
            || self.limits.budget_deadline.is_reached(now)
        {
            Some(StopKind::WorkBudget)
        } else if self
            .ceiling
            .is_some_and(|cap| now.get() >= cap.load(Ordering::Acquire))
        {
            Some(StopKind::RaceCeiling)
        } else if self
            .limits
            .iter_limit
            .is_some_and(|limit| self.tallies.iterations >= limit)
        {
            Some(StopKind::IterLimit)
        } else {
            None
        };
        if reason.is_some() {
            self.stop = reason;
        }
        self.stop
    }

    /// Returns `true` when any stop condition has fired.
    pub fn is_stopped(&mut self) -> bool {
        self.check_stop().is_some()
    }

    /// Charges `ops` in `family` to both the clock and tallies, returning the priced [`Work`].
    pub fn record(&mut self, family: CounterFamily, ops: Ops) -> Work {
        let work = self.clock.record(family, ops);
        self.tallies.ops = self.tallies.ops.saturating_add(ops.get());
        self.tallies.work = self.tallies.work.saturating_add(work);
        work
    }

    /// Absorbs a worker [`ClockDelta`] preserving exact per-family operation statistics.
    pub fn absorb_delta(&mut self, delta: ClockDelta) {
        self.clock.absorb_delta(delta);
        self.tallies.ops = self.tallies.ops.saturating_add(delta.stats().total().get());
        self.tallies.work = self.tallies.work.saturating_add(delta.work());
    }

    /// Charges `ops` in `family` and returns `true` if execution may continue.
    pub fn charge_ops(&mut self, family: CounterFamily, ops: Ops) -> bool {
        let _ = self.record(family, ops);
        !self.is_stopped()
    }

    /// Charges `ops` in `family`, returning `Err(stop)` if a limit fired.
    ///
    /// # Errors
    ///
    /// Returns the exact active [`StopKind`] once stopped.
    pub fn charge_ops_or_stop(&mut self, family: CounterFamily, ops: Ops) -> Result<(), StopKind> {
        let _ = self.record(family, ops);
        match self.check_stop() {
            Some(stop) => Err(stop),
            None => Ok(()),
        }
    }

    /// Charges `work` in `family` by converting via the clock's configured family rate.
    pub fn charge_work(&mut self, family: CounterFamily, work: Work) -> Work {
        if work.is_zero() {
            return Work::ZERO;
        }
        let rate = u64::from(self.clock.weights().rate(family));
        let ops = if rate == 0 {
            work.get()
        } else {
            work.get().div_ceil(rate)
        };
        self.record(family, Ops::new(ops))
    }

    /// Runs `f` inside a nested [`ClockStack`](super::ClockStack) [`BudgetCap`] frame on the
    /// same [`DetClock`], preserving exact per-family statistics.
    ///
    /// When the inner slice expires on [`StopKind::WorkBudget`] while the outer clock and limits
    /// remain active, the latched budget stop is cleared after popping the frame.
    pub fn with_budget_slice<R>(&mut self, cap: BudgetCap, f: impl FnOnce(&mut Self) -> R) -> R {
        let saved_depth = self.clock.push_budget_raw(cap);
        let out = f(self);
        self.clock.pop_frame_raw(saved_depth);
        if self.stop == Some(StopKind::WorkBudget) {
            self.stop = None;
            let _ = self.check_stop();
        }
        out
    }

    /// Runs `f` on the same [`DetClock`] with `iter_limit` and `cutoff` temporarily lifted while
    /// keeping work deadlines and cancellation active.
    pub fn with_unbounded_iters<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let prev_limits = self.limits;
        let prev_stop = self.stop;
        self.limits.iter_limit = None;
        self.limits.cutoff = None;
        self.stop = None;
        let out = f(self);
        self.limits = prev_limits;
        self.stop = prev_stop;
        out
    }

    /// Runs `f` inside an isolated dummy lane with unbounded limits, then absorbs its
    /// accumulated per-family [`ClockDelta`] back onto the real lane.
    ///
    /// Intended for bounded cleanup/compaction work that must complete after a soft work stop
    /// while still accounting exact deterministic effort.
    pub fn with_unbounded_limits<R>(&mut self, f: impl FnOnce(&mut RunControl<'_>) -> R) -> R {
        let prev_limits = self.limits;
        let prev_stop = self.stop;
        let prev_ceiling = self.ceiling;
        self.limits = RunLimits::unbounded();
        self.stop = None;
        self.ceiling = None;
        let (out, delta) = self.clock.with_dummy_tracked(|clock| {
            let mut sub = RunControl {
                clock,
                limits: RunLimits::unbounded(),
                ceiling: None,
                tallies: self.tallies,
                stop: None,
            };
            let result = f(&mut sub);
            (result, sub.tallies)
        });
        let (result, sub_tallies) = out;
        self.limits = prev_limits;
        self.stop = prev_stop;
        self.ceiling = prev_ceiling;
        self.tallies.iterations = sub_tallies.iterations;
        self.tallies.refactorizations = sub_tallies.refactorizations;
        self.tallies.exact_solves = sub_tallies.exact_solves;
        self.absorb_delta(delta);
        result
    }

    /// Increments `tallies.iterations` **before** checking `iterations >= iter_limit`.
    ///
    /// # Errors
    ///
    /// Returns the active [`StopKind`] if any stop condition is triggered.
    pub fn record_iteration(&mut self) -> Result<(), StopKind> {
        self.tallies.iterations = self.tallies.iterations.saturating_add(1);
        match self.check_stop() {
            Some(kind) => Err(kind),
            None => Ok(()),
        }
    }

    /// Latches [`StopKind::Cutoff`] when a minimization objective value reaches or exceeds cutoff.
    /// Signed zero (`-0.0`) is normalized to `+0.0` before comparison.
    ///
    /// # Errors
    ///
    /// Returns the active [`StopKind`] when the cutoff triggers or another stop is active.
    pub fn check_min_cutoff(&mut self, min_obj: f64) -> Result<(), StopKind> {
        if let Some(cutoff) = self.limits.cutoff
            && min_obj.is_finite()
            && canonical_zero(min_obj).total_cmp(&cutoff.get()).is_ge()
            && self.stop.is_none()
        {
            self.stop = Some(StopKind::Cutoff);
        }
        match self.check_stop() {
            Some(kind) => Err(kind),
            None => Ok(()),
        }
    }

    /// Remaining planning [`Work`] until the tightest active [`BudgetCap`] / `budget_deadline`.
    ///
    /// Hard stop deadlines and race ceilings are intentionally excluded to preserve prefix
    /// invariance.
    #[must_use]
    pub fn remaining_budget(&self) -> Option<Work> {
        let now = self.clock.now();
        let limit_rem = self.limits.budget_deadline.remaining(now);
        let frame_rem = self.clock.stack().current_budget_remaining();
        match (limit_rem, frame_rem) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Remaining [`CounterFamily::Factorisation`] ops before the tightest deadline or race
    /// ceiling, or `None` when unbounded.
    #[must_use]
    pub fn remaining_factor_ops(&self) -> Option<u64> {
        self.remaining_ops(CounterFamily::Factorisation)
    }

    /// Remaining operations in `family` before the tightest deadline, frame, or race ceiling.
    #[must_use]
    pub fn remaining_ops(&self, family: CounterFamily) -> Option<u64> {
        let rate = u64::from(self.clock.weights().rate(family));
        if rate == 0 {
            return None;
        }
        let now = self.clock.now();
        let stack = self.clock.stack();
        [
            self.limits
                .budget_deadline
                .tighten(self.limits.stop_deadline)
                .remaining(now)
                .map(Work::get),
            stack.current_budget_remaining().map(Work::get),
            stack
                .current_stop_deadline()
                .map(|d| d.saturating_since(now).get()),
            self.ceiling
                .map(|cap| cap.load(Ordering::Acquire).saturating_sub(now.get())),
        ]
        .into_iter()
        .flatten()
        .min()
        .map(|w| w.div_ceil(rate))
    }

    /// Consumes the controller and returns accumulated [`Tallies`].
    #[must_use]
    pub const fn into_tallies(self) -> Tallies {
        self.tallies
    }
}
