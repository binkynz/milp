//! Anti-cycling by a basis-fingerprint window plus tabu pairs, because a deterministic engine would otherwise repeat a cycle exactly.

use crate::dual::{basis, iteration, pivot};
use crate::engine::{self, settings, tolerance};
use crate::state::{
    self, {domain, partition},
};
use crate::{slot, solve};

// What one solve has learnt to avoid: pivots that went wrong or led back to a recent basis, the
// rows they block, and leaving rows whose rays failed certification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Recovery {
    tabu: Tabu,
    certificates: Certificates,
    cycle: Cycle,
    rule: settings::Window,
}

impl Recovery {
    pub(crate) fn new(rule: settings::Window) -> Recovery {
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

    // A rebuild that changed the basis starts the cycle guard afresh from the basis it left, and
    // one that backtracked out of a singular basis also forbids the change that led into it. A
    // refactorisation of the same basis keeps the window under the kept rule: every pivot was
    // recorded before its rebuild, so the window already ends at this basis, and forgetting it
    // would hide any cycle longer than the refactorisation interval.
    pub(crate) fn rebuilt(
        &mut self,
        verified: basis::Verified,
        partition: &partition::Partition,
    ) -> Option<iteration::Exit> {
        let moved = match verified {
            basis::Verified::Trouble(trouble) => return Some(iteration::Exit::Trouble(trouble)),
            basis::Verified::Cancelled => return Some(iteration::Exit::Cancelled),
            basis::Verified::Trusted(moved) => moved,
            basis::Verified::Carried => basis::Moved::Refactored,
        };

        match (moved, self.rule) {
            (basis::Moved::Kept, _) | (basis::Moved::Refactored, settings::Window::Kept) => {}
            (basis::Moved::Refactored, settings::Window::Reset) | (basis::Moved::Repaired, _) => {
                self.cycle.rehash(partition)
            }
            (basis::Moved::Backtracked(change), _) => {
                self.tabu.forbid(change);
                self.cycle.rehash(partition);
            }
        }
        None
    }

    pub(crate) fn forbid(&mut self, change: pivot::Change) {
        self.tabu.forbid(change);
    }

    pub(crate) fn tabu(&self, change: pivot::Change) -> bool {
        self.tabu.contains(change)
    }

    pub(crate) fn block(&mut self, position: slot::Position) {
        self.tabu.block(position);
    }

    // A pivot that returned to a recent basis is forbidden for the rest of the solve, so the
    // deterministic iterations cannot go round the same circle again.
    pub(crate) fn pivoted(
        &mut self,
        position: slot::Position,
        entering: slot::Var,
        partition: &partition::Partition,
    ) -> Visit {
        self.tabu.pivoted();

        let visit = self.cycle.exchanged(partition);
        if visit == Visit::Repeated {
            self.tabu.forbid(pivot::Change::new(position, entering));
        }
        visit
    }

    pub(crate) fn blocked(&self) -> bool {
        self.tabu.blocked()
    }

    pub(crate) fn forbidden(&self) -> bool {
        self.certificates.forbidden()
    }

    // An infeasible row nothing resolved: every entering choice it had was tabu, or its rays
    // kept failing certification.
    pub(crate) fn trouble(&self) -> solve::Trouble {
        if self.blocked() || !self.forbidden() {
            solve::Trouble::PivotInstability
        } else {
            solve::Trouble::Certificate
        }
    }

    // A retried row that is feasible after its rebuild falls back to ordinary pricing. When every
    // infeasible row is blocked, the tabu pairs are dropped, once per solve, and pricing runs
    // again.
    pub(crate) fn next(
        &mut self,
        basis: &mut basis::Basis,
        state: &state::State,
        allowance: domain::Allowance,
    ) -> Result<Next, engine::InvariantError> {
        let retried = match self.certificates.take_retry() {
            Some(position) => basis.pricing().at(state, position, allowance)?,
            None => None,
        };
        if let Some(leaving) = retried {
            return Ok(Next::Leave {
                leaving,
                attempt: Attempt::Retry,
            });
        }

        let chosen = self.choose(basis, state, allowance)?;
        if chosen.is_some() || !self.tabu.blocked() || !self.tabu.clear_once() {
            return Ok(Next::first(chosen));
        }
        basis.clear_shortlist();

        Ok(Next::first(self.choose(basis, state, allowance)?))
    }

    pub(crate) fn uncertified(&mut self, position: slot::Position) -> Uncertified {
        self.certificates.uncertified(position)
    }

    pub(crate) fn choose(
        &self,
        basis: &mut basis::Basis,
        state: &state::State,
        allowance: domain::Allowance,
    ) -> Result<Option<pivot::Leaving>, engine::InvariantError> {
        // A deactivated row's logical stays listed but never leaves: its box is implied by the
        // column boxes, so it can only look infeasible by drift.
        basis.leaving(state, allowance, |position| {
            self.certificates.excludes(position)
                || self.tabu.excludes(position)
                || state.rows().excludes(state.partition(), position)
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Next {
    Leave {
        leaving: pivot::Leaving,
        attempt: Attempt,
    },
    // No row may leave: none is infeasible, or every infeasible one is excluded.
    Stop,
}

impl Next {
    fn first(chosen: Option<pivot::Leaving>) -> Next {
        chosen.map_or(Next::Stop, |leaving| Next::Leave {
            leaving,
            attempt: Attempt::First,
        })
    }
}

// Whether a leaving row is priced for the first time, or again after its ray failed
// certification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Attempt {
    First,
    Retry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Uncertified {
    // Rebuild and price the row again, entering at the strongest passed group if the slope
    // stays positive.
    Retry,
    // The row failed twice: it may no longer leave in this solve.
    Forbid,
}

// Whether a basis change led somewhere recently visited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Visit {
    New,
    Repeated,
}

// Pivots that went wrong, and rows whose only eligible entering variables are such pivots.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Tabu {
    // Sorted, so the ratio test looks a change up in logarithmic time.
    changes: Vec<pivot::Change>,
    blocked: Vec<slot::Position>,
    clearing: Clearing,
}

impl Tabu {
    fn begin(&mut self) {
        self.changes.clear();
        self.blocked.clear();
        self.clearing = Clearing::Available;
    }

    fn forbid(&mut self, change: pivot::Change) {
        if let Err(at) = self.changes.binary_search(&change) {
            self.changes.insert(at, change);
        }
    }

    fn contains(&self, change: pivot::Change) -> bool {
        self.changes.binary_search(&change).is_ok()
    }

    // The row's only eligible entering variables are tabu, so it waits for the next basis change.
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

    // Drops every change and block, at most once per solve; true when it did.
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

// The tabu list may be dropped once per solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Clearing {
    #[default]
    Available,
    Spent,
}

// Leaving rows whose rays failed certification: the one to price again, the ones that failed
// once, and the ones that may no longer leave. Each row gets two attempts of its own, so rows
// that fail one after another do not use up a budget shared by the whole solve.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Certificates {
    retry: Option<slot::Position>,
    failed: Vec<slot::Position>,
    forbidden: Vec<slot::Position>,
}

impl Certificates {
    fn begin(&mut self) {
        self.retry = None;
        self.failed.clear();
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

    fn uncertified(&mut self, position: slot::Position) -> Uncertified {
        if self.failed.contains(&position) {
            self.forbidden.push(position);
            return Uncertified::Forbid;
        }

        self.failed.push(position);
        self.retry = Some(position);
        Uncertified::Retry
    }
}

// The cycle guard: the fingerprints of the last few bases. Returning to one of them means the
// iterations are going round in a circle.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Cycle {
    recent: Vec<partition::Fingerprint>,
    next: usize,
}

impl Cycle {
    fn new() -> Cycle {
        Cycle {
            recent: Vec::with_capacity(tolerance::CYCLE_WINDOW),
            next: 0,
        }
    }

    // Forgets every visit but the basis as it stands.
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
        if self.recent.len() < tolerance::CYCLE_WINDOW {
            self.recent.push(fingerprint);
        } else if let Some(slot) = self.recent.get_mut(self.next) {
            *slot = fingerprint;
        }
        self.next = (self.next + 1) % tolerance::CYCLE_WINDOW;
        visit
    }
}
