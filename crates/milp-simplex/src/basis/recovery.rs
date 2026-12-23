//! Deterministic cycle detection, tabu pivot suppression, and certificate retry state.
//!
//! Tracks recent basis Zobrist fingerprints over a fixed sliding window (`policy::CYCLE_WINDOW`),
//! maintains sorted forbidden `(position, entering)` exchanges across refactorisations and
//! backtracks, and bounds repeated certificate retries per row so deterministic simplex loops
//! cannot cycle indefinitely.
//!
//! # References
//!
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use crate::basis;
use crate::state::partition;
use crate::{policy, slot, solve};

/// A basis change: `entering` takes the basic position `position`. Ordered by position, then by
/// variable, so a sorted list of them is searched by binary search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Change {
    position: slot::Position,
    entering: slot::Var,
}

impl Change {
    pub(crate) fn new(position: slot::Position, entering: slot::Var) -> Change {
        Change { position, entering }
    }
}

/// Terminal condition signalled when a basis rebuild fails unrecoverably or is cancelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RebuildStop {
    Trouble(solve::Trouble),
    Cancelled,
}

impl RebuildStop {
    /// Why the solve stops with it.
    pub(crate) fn cause(self) -> solve::Cause {
        match self {
            RebuildStop::Trouble(trouble) => solve::Cause::Numerical(trouble),
            RebuildStop::Cancelled => solve::Cause::Cancelled,
        }
    }
}

/// What one solve has learnt to avoid: pivots that went wrong or led back to a recent basis, the
/// rows they block, and leaving rows whose rays failed certification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Recovery {
    tabu: Tabu,
    certificates: Certificates,
    cycle: Cycle,
    rule: policy::Window,
}

impl Recovery {
    pub(crate) fn new(rule: policy::Window) -> Recovery {
        Recovery {
            tabu: Tabu::default(),
            certificates: Certificates::default(),
            cycle: Cycle::new(),
            rule,
        }
    }

    pub(crate) fn begin(&mut self, partition: &partition::Partition) {
        self.tabu.begin();
        self.certificates.begin();
        self.cycle.rehash(partition);
    }

    /// A rebuild that changed the basis starts the cycle guard afresh from the basis it left, and
    /// one that backtracked out of a singular basis also forbids the change that led into it. A
    /// refactorisation of the same basis keeps the window under the kept rule: every pivot was
    /// recorded before its rebuild, so the window already ends at this basis, and forgetting it
    /// would hide any cycle longer than the refactorisation interval.
    pub(crate) fn rebuilt(
        &mut self,
        verified: basis::verify::Verified,
        partition: &partition::Partition,
    ) -> Option<RebuildStop> {
        let moved = match verified {
            basis::verify::Verified::Trouble(trouble) => {
                return Some(RebuildStop::Trouble(trouble));
            }
            basis::verify::Verified::Cancelled => return Some(RebuildStop::Cancelled),
            basis::verify::Verified::Trusted(moved) => moved,
            basis::verify::Verified::Carried => basis::verify::Moved::Refactored,
        };

        match (moved, self.rule) {
            (basis::verify::Moved::Kept, _)
            | (basis::verify::Moved::Refactored, policy::Window::Kept) => {}
            (basis::verify::Moved::Refactored, policy::Window::Reset)
            | (basis::verify::Moved::Repaired, _) => self.cycle.rehash(partition),
            (basis::verify::Moved::Backtracked(change), _) => {
                self.tabu.forbid(change);
                self.cycle.rehash(partition);
            }
        }
        None
    }

    pub(crate) fn forbid(&mut self, change: Change) {
        self.tabu.forbid(change);
    }

    pub(crate) fn tabu(&self, change: Change) -> bool {
        self.tabu.contains(change)
    }

    pub(crate) fn block(&mut self, position: slot::Position) {
        self.tabu.block(position);
    }

    pub(crate) fn clear_tabu_once(&mut self) -> bool {
        self.tabu.clear_once()
    }

    /// A pivot that returned to a recent basis is forbidden for the rest of the solve, so the
    /// deterministic iterations cannot go round the same circle again.
    pub(crate) fn pivoted(
        &mut self,
        position: slot::Position,
        entering: slot::Var,
        partition: &partition::Partition,
    ) -> Visit {
        self.tabu.pivoted();

        let visit = self.cycle.exchanged(partition);
        if visit == Visit::Repeated {
            self.tabu.forbid(Change::new(position, entering));
        }
        visit
    }

    pub(crate) fn blocked(&self) -> bool {
        self.tabu.blocked()
    }

    pub(crate) fn forbidden(&self) -> bool {
        self.certificates.forbidden()
    }

    pub(crate) fn excludes(&self, position: slot::Position) -> bool {
        self.certificates.excludes(position) || self.tabu.excludes(position)
    }

    /// An infeasible row nothing resolved: every entering choice it had was tabu, or its rays kept
    /// failing certification.
    pub(crate) fn trouble(&self) -> solve::Trouble {
        if self.blocked() || !self.forbidden() {
            solve::Trouble::PivotInstability
        } else {
            solve::Trouble::Certificate
        }
    }

    pub(crate) fn uncertified(
        &mut self,
        position: slot::Position,
        factor: FactorAge,
    ) -> Uncertified {
        self.certificates.uncertified(position, factor)
    }

    pub(crate) fn take_retry(&mut self) -> Option<slot::Position> {
        self.certificates.take_retry()
    }
}

/// Whether a leaving row is priced for the first time, or again after its ray failed certification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Attempt {
    First,
    Retry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Uncertified {
    /// Rebuild and price the row again, entering at the strongest passed group if the slope stays
    /// positive.
    Retry,
    /// The row failed again on an updated factor, whose own error or whose last pivot's
    /// cancellation may be all the violation there is: refactorise, and let it leave as any other
    /// row if it is still infeasible. A violation that stays is no rounding to pivot on.
    Refactor,
    /// The row failed every attempt: it may no longer leave in this solve.
    Forbid,
}

/// Whether the factor a ray was priced on is still the one its basis was factorised into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FactorAge {
    Fresh,
    Updated,
}

/// Whether a basis change led somewhere recently visited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Visit {
    New,
    Repeated,
}

/// Pivots that went wrong, and rows whose only eligible entering variables are such pivots.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Tabu {
    /// Sorted, so the ratio test looks a change up in logarithmic time.
    changes: Vec<Change>,
    blocked: Vec<slot::Position>,
    clearing: Clearing,
}

impl Tabu {
    fn begin(&mut self) {
        self.changes.clear();
        self.blocked.clear();
        self.clearing = Clearing::Available;
    }

    fn forbid(&mut self, change: Change) {
        if let Err(at) = self.changes.binary_search(&change) {
            self.changes.insert(at, change);
        }
    }

    fn contains(&self, change: Change) -> bool {
        self.changes.binary_search(&change).is_ok()
    }

    /// The row's only eligible entering variables are tabu, so it waits for the next basis change.
    fn block(&mut self, position: slot::Position) {
        self.blocked.push(position);
    }

    fn pivoted(&mut self) {
        self.blocked.clear();
    }

    fn blocked(&self) -> bool {
        !self.blocked.is_empty()
    }

    fn excludes(&self, position: slot::Position) -> bool {
        self.blocked.contains(&position)
    }

    /// Drops every change and block, at most once per solve; true when it did.
    fn clear_once(&mut self) -> bool {
        if self.clearing == Clearing::Spent {
            return false;
        }

        self.clearing = Clearing::Spent;
        self.changes.clear();
        self.blocked.clear();
        true
    }
}

/// The tabu list may be dropped once per solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Clearing {
    #[default]
    Available,
    Spent,
}

/// Leaving rows whose rays failed certification: the one to price again, the ones that failed
/// once, the ones that were then refactorised, and the ones that may no longer leave. Each row gets
/// two attempts of its own, and a third if the second was not on a fresh factor, so rows that fail
/// one after another do not use up a budget shared by the whole solve.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Certificates {
    retry: Option<slot::Position>,
    failed: Vec<slot::Position>,
    refactored: Vec<slot::Position>,
    forbidden: Vec<slot::Position>,
}

impl Certificates {
    fn begin(&mut self) {
        self.retry = None;
        self.failed.clear();
        self.refactored.clear();
        self.forbidden.clear();
    }

    fn take_retry(&mut self) -> Option<slot::Position> {
        self.retry.take()
    }

    fn forbidden(&self) -> bool {
        !self.forbidden.is_empty()
    }

    fn excludes(&self, position: slot::Position) -> bool {
        self.forbidden.contains(&position)
    }

    fn uncertified(&mut self, position: slot::Position, factor: FactorAge) -> Uncertified {
        if !self.failed.contains(&position) {
            self.failed.push(position);
            self.retry = Some(position);
            Uncertified::Retry
        } else if factor == FactorAge::Updated && !self.refactored.contains(&position) {
            self.refactored.push(position);
            Uncertified::Refactor
        } else {
            self.forbidden.push(position);
            Uncertified::Forbid
        }
    }
}

/// The cycle guard: the fingerprints of the last few bases. Returning to one of them means the
/// iterations are going round in a circle.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Cycle {
    recent: Vec<partition::Fingerprint>,
    next: usize,
}

impl Cycle {
    fn new() -> Cycle {
        Cycle {
            recent: Vec::with_capacity(policy::CYCLE_WINDOW),
            next: 0,
        }
    }

    /// Forgets every visit but the basis as it stands.
    fn rehash(&mut self, partition: &partition::Partition) {
        self.recent.clear();
        self.next = 0;
        self.visit(partition.fingerprint());
    }

    fn exchanged(&mut self, partition: &partition::Partition) -> Visit {
        self.visit(partition.fingerprint())
    }

    fn visit(&mut self, fingerprint: partition::Fingerprint) -> Visit {
        let visit = if self.recent.contains(&fingerprint) {
            Visit::Repeated
        } else {
            Visit::New
        };
        if self.recent.len() < policy::CYCLE_WINDOW {
            self.recent.push(fingerprint);
        } else if let Some(slot) = self.recent.get_mut(self.next) {
            *slot = fingerprint;
        }
        self.next = (self.next + 1) % policy::CYCLE_WINDOW;
        visit
    }
}
