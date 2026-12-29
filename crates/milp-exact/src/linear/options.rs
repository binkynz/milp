//! Settings of a solve: method, step limit, cancellation, and work reporting.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

use super::Error;

/// Bound on the steps of sparse elimination.
///
/// Lifting is bounded by the size of the solution instead and never counts against the limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Limit {
    /// Run to completion.
    #[default]
    Unlimited,
    /// Stop with [`Error::LimitReached`] before exceeding this many word operations.
    Steps(u64),
}

/// When to try *p*-adic lifting before elimination.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DixonPolicy {
    /// Lift only when elimination is [`Limit::Unlimited`].
    #[default]
    UnlimitedOnly,
    /// Always lift first.
    AlwaysFirst,
}

/// Concrete deterministic operation counter and optional step cap avoiding trait-object calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WorkCounter {
    ops: u64,
    limit: Option<u64>,
    hit_limit: bool,
}

impl WorkCounter {
    /// Creates an unbounded counter starting at zero operations.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ops: 0,
            limit: None,
            hit_limit: false,
        }
    }

    /// Creates a counter that trips once cumulative operations reach or exceed `limit`.
    #[must_use]
    pub const fn with_limit(limit: u64) -> Self {
        Self {
            ops: 0,
            limit: Some(limit),
            hit_limit: false,
        }
    }

    /// Total operations recorded so far (saturating at `u64::MAX`).
    #[must_use]
    pub const fn ops(&self) -> u64 {
        self.ops
    }

    /// Returns `true` once recorded operations have reached the configured limit.
    #[must_use]
    pub const fn limit_reached(&self) -> bool {
        self.hit_limit
    }

    /// Records `work` operations, returning `false` when the configured limit is reached.
    pub fn record(&mut self, work: u64) -> bool {
        self.ops = self.ops.saturating_add(work);
        if let Some(limit) = self.limit
            && self.ops >= limit
        {
            self.hit_limit = true;
            return false;
        }
        true
    }
}

/// Settings of one solve.
///
/// The work counter receives increments of a deterministic cost, roughly one unit per word
/// operation, that covers both methods. It is called before the work is done. The cancellation flag
/// is polled at the same points, first.
#[derive(Default)]
pub struct Options<'a> {
    dixon: DixonPolicy,
    limit: Limit,
    cancel: Option<&'a AtomicBool>,
    budget: Option<&'a mut WorkCounter>,
    counter: Option<&'a mut dyn FnMut(u64)>,
}

impl<'a> Options<'a> {
    /// An unlimited solve that tries lifting first.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets when lifting is tried.
    #[must_use]
    pub fn with_dixon(mut self, dixon: DixonPolicy) -> Self {
        self.dixon = dixon;
        self
    }

    /// Sets the step limit of elimination.
    #[must_use]
    pub fn with_limit(mut self, limit: Limit) -> Self {
        self.limit = limit;
        self
    }

    /// Sets a flag that cancels the solve once it is raised.
    #[must_use]
    pub fn with_cancel(mut self, cancel: &'a AtomicBool) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Attaches a concrete [`WorkCounter`] tracking operations and enforcing an optional cap.
    #[must_use]
    pub fn with_work_budget(mut self, budget: &'a mut WorkCounter) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Sets the callback that receives the work done.
    #[must_use]
    pub fn with_work_counter(mut self, counter: &'a mut dyn FnMut(u64)) -> Self {
        self.counter = Some(counter);
        self
    }

    /// Whether to try lifting.
    pub(super) fn lifts(&self) -> bool {
        self.dixon == DixonPolicy::AlwaysFirst || self.limit == Limit::Unlimited
    }

    /// Takes `steps` of elimination from the limit, so that several solves can share it.
    pub(super) fn charge(&mut self, steps: u64) -> Result<(), Error> {
        if let Limit::Steps(left) = &mut self.limit {
            *left = left.checked_sub(steps).ok_or(Error::LimitReached)?;
        }
        self.spend(steps)
    }

    /// Polls the cancellation flag, then reports `work` that is about to be done.
    pub(super) fn spend(&mut self, work: u64) -> Result<(), Error> {
        if self.cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(Error::Cancelled);
        }
        if let Some(budget) = self.budget.as_deref_mut()
            && work > 0
            && !budget.record(work)
        {
            return Err(Error::LimitReached);
        }
        if let Some(counter) = self.counter.as_mut().filter(|_| work > 0) {
            counter(work);
        }
        Ok(())
    }
}

impl fmt::Debug for Options<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Options")
            .field("dixon", &self.dixon)
            .field("limit", &self.limit)
            .field("cancel", &self.cancel)
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
}
