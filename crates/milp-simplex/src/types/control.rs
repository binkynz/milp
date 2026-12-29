//! Lean deterministic run limits, stop reasons, tallies, and [`RunControl`].

use std::sync::atomic::{AtomicU64, Ordering};

use milp_core::clock::{CancelToken, CounterFamily, Deadline, DetClock, Ops, Work};
use milp_core::units::FiniteF64;

use super::error::Error;

fn canonical_zero(v: f64) -> f64 {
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
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] if `cutoff` is non-finite.
    pub fn with_cutoff(mut self, cutoff: f64) -> Result<Self, Error> {
        let valid = FiniteF64::new(canonical_zero(cutoff))
            .map_err(|_| Error::InvalidPolicy("cutoff must be a finite f64"))?;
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
        if self.is_stopped() {
            Err(Error::LimitReached)
        } else {
            Ok(())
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
        if self.is_stopped() {
            Err(Error::LimitReached)
        } else {
            Ok(())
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
        let rate = u64::from(self.clock.weights().rate(CounterFamily::Factorisation));
        if rate == 0 {
            return None;
        }
        let now = self.clock.now();
        let mut rem = self
            .limits
            .budget_deadline
            .tighten(self.limits.stop_deadline)
            .remaining(now)
            .map(Work::get);
        if let Some(frame_budget) = self.clock.stack().current_budget_remaining() {
            let b_rem = frame_budget.get();
            rem = Some(rem.map_or(b_rem, |cur| cur.min(b_rem)));
        }
        if let Some(frame_stop) = self.clock.stack().current_stop_deadline() {
            let s_rem = frame_stop.saturating_since(now).get();
            rem = Some(rem.map_or(s_rem, |cur| cur.min(s_rem)));
        }
        if let Some(cap) = self.ceiling {
            let c_rem = cap.load(Ordering::Acquire).saturating_sub(now.get());
            rem = Some(rem.map_or(c_rem, |cur| cur.min(c_rem)));
        }
        rem.map(|w| w.div_ceil(rate))
    }

    /// Consumes the controller and returns accumulated [`Tallies`].
    #[must_use]
    pub const fn into_tallies(self) -> Tallies {
        self.tallies
    }
}
