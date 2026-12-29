//! Lean deterministic run limits, stop reasons, tallies, and [`RunControl`].

use std::sync::atomic::{AtomicU64, Ordering};

use milp_core::clock::{CancelToken, CounterFamily, Deadline, DetClock, Ops, Work, WorkMark};
use milp_core::units::FiniteF64;

use super::error::{Error, PolicyError};

/// Normalizes `-0.0` to `+0.0`, leaving all other floating-point values unchanged.
#[must_use]
#[expect(
    clippy::redundant_pub_crate,
    reason = "re-exported as pub(crate) from crate::types"
)]
pub(crate) fn canonical_zero(v: f64) -> f64 {
    if v.total_cmp(&-0.0).is_eq() { 0.0 } else { v }
}

/// Reason execution stopped before reaching a terminal LP outcome.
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
    /// # Errors
    /// Returns [`Error::InvalidPolicy`] if `cutoff` is non-finite.
    pub fn with_cutoff(mut self, cutoff: f64) -> Result<Self, Error> {
        let valid = FiniteF64::new(canonical_zero(cutoff))
            .map_err(|_| Error::InvalidPolicy(PolicyError::NonFiniteCutoff))?;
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
/// frames, iterations already consumed by the parent are subtracted, and parent/controller cancel
/// tokens are combined so callers cannot accidentally pass raw parent [`RunLimits`] to a child
/// clock starting at `0`.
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

    /// Combined cooperative cancellation token, if the parent clock or controller carried one.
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
#[derive(Debug)]
pub struct RunControl<'a> {
    clock: &'a mut DetClock,
    limits: RunLimits,
    ceiling: Option<&'a AtomicU64>,
    cancel: Option<&'a CancelToken>,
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
            cancel: None,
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
            cancel: child.cancel.as_ref(),
            tallies: Tallies::default(),
            stop: None,
        }
    }

    /// Derives relative [`ChildLimits`] from remaining limits, clock-stack frames, iteration
    /// budget, and combined cancellation token.
    ///
    /// # Errors
    /// Propagates [`Error::InvalidPolicy`] if the parent cutoff fails validation.
    pub fn child_limits(&self) -> Result<ChildLimits, Error> {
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
        let cancel = match (self.clock.cancel_token(), self.cancel) {
            (Some(a), Some(b)) => {
                let (a, b) = (a.clone(), b.clone());
                Some(CancelToken::with_hook(move || {
                    a.is_cancelled() || b.is_cancelled()
                }))
            }
            (a, b) => a.or(b).cloned(),
        };
        Ok(ChildLimits { limits, cancel })
    }

    /// Attaches a shared atomic race ceiling compared against `clock.now().get()`.
    #[must_use]
    pub const fn with_ceiling(mut self, ceiling: &'a AtomicU64) -> Self {
        self.ceiling = Some(ceiling);
        self
    }

    /// Attaches an additional cooperative cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: &'a CancelToken) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Extra cooperative cancellation token attached via [`RunControl::with_cancel`], if any.
    #[must_use]
    pub const fn cancel_token(&self) -> Option<&'a CancelToken> {
        self.cancel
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
        let reason =
            if self.clock.is_cancelled() || self.cancel.is_some_and(CancelToken::is_cancelled) {
                Some(StopKind::Cancelled)
            } else if self.clock.is_expired() || self.limits.stop_deadline.is_reached(now) {
                Some(StopKind::WorkStop)
            } else if self.limits.budget_deadline.is_reached(now) {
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

    /// Charges `ops` in `family` and returns `true` if execution may continue.
    pub fn charge_ops(&mut self, family: CounterFamily, ops: Ops) -> bool {
        let _ = self.record(family, ops);
        !self.is_stopped()
    }

    /// Charges `ops` in `family`, returning `Err(Error::LimitReached(stop))` if a limit fired.
    /// # Errors
    /// Returns [`Error::LimitReached`] with the exact active [`StopKind`] once stopped.
    pub fn charge_ops_or_stop(&mut self, family: CounterFamily, ops: Ops) -> Result<(), Error> {
        let _ = self.record(family, ops);
        match self.check_stop() {
            Some(stop) => Err(Error::LimitReached(stop)),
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

    /// Runs an exact-arithmetic closure with a step cap derived from `remaining_ops(family)` and
    /// unconditionally charges all accumulated operations before propagating any error.
    /// # Errors
    /// Returns [`Error::LimitReached`] if stopped before/after `run`, or delegates via `map_err`.
    pub fn with_exact_ops<T, E>(
        &mut self,
        family: CounterFamily,
        is_limit: impl FnOnce(&E) -> bool,
        run: impl FnOnce(Option<u64>, &mut dyn FnMut(u64)) -> Result<T, E>,
        map_err: impl FnOnce(E, StopKind) -> Error,
    ) -> Result<T, Error> {
        if let Some(stop) = self.check_stop() {
            return Err(Error::LimitReached(stop));
        }
        let rem_ops = self.remaining_ops(family);
        let mut ops = 0_u64;
        let mut counter = |delta: u64| ops = ops.saturating_add(delta);
        let res = run(rem_ops, &mut counter);
        let hit_limit = res.as_ref().err().is_some_and(is_limit);
        let charged = match (hit_limit, rem_ops) {
            (true, Some(limit)) => ops.max(limit),
            _ => ops,
        };
        let _ = self.record(family, Ops::new(charged));
        let stop = self.check_stop();
        match res {
            Ok(val) => match stop {
                Some(kind) => Err(Error::LimitReached(kind)),
                None => Ok(val),
            },
            Err(err) => Err(map_err(err, stop.unwrap_or(StopKind::WorkStop))),
        }
    }

    /// Increments `tallies.iterations` **before** checking `iterations >= iter_limit`.
    ///
    /// Call after completing an iteration (so `with_iter_limit(2)` returns `Ok(())` on call 1
    /// and `Err(Error::LimitReached)` on call 2; callers checking convergence on the `limit`-th
    /// iteration should check termination first).
    ///
    /// # Errors
    ///
    /// Returns [`Error::LimitReached`] if any stop condition is triggered.
    pub fn record_iteration(&mut self) -> Result<(), Error> {
        self.tallies.iterations = self.tallies.iterations.saturating_add(1);
        match self.check_stop() {
            Some(kind) => Err(Error::LimitReached(kind)),
            None => Ok(()),
        }
    }

    /// Latches [`StopKind::Cutoff`] when a minimization objective value reaches or exceeds cutoff.
    /// Signed zero (`-0.0`) is normalized to `+0.0` before comparison.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LimitReached`] when the cutoff triggers or another stop is active.
    pub fn check_min_cutoff(&mut self, min_obj: f64) -> Result<(), Error> {
        if let Some(cutoff) = self.limits.cutoff
            && min_obj.is_finite()
            && canonical_zero(min_obj).total_cmp(&cutoff.get()).is_ge()
            && self.stop.is_none()
        {
            self.stop = Some(StopKind::Cutoff);
        }
        match self.check_stop() {
            Some(kind) => Err(Error::LimitReached(kind)),
            None => Ok(()),
        }
    }

    /// Remaining planning [`Work`] until [`RunLimits::budget_deadline`].
    #[must_use]
    pub fn remaining_budget(&self) -> Option<Work> {
        self.limits.budget_deadline.remaining(self.clock.now())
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
