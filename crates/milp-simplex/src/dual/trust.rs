//! Accept a warm child on its carried iterate for at most DRIFT_LIMIT incremental updates, because recomputing at every node costs more than the drift it catches.

use crate::dual::basis;

// How far the iterate can be trusted without recomputing it, and what that makes the current
// solve check. The check is fixed when a solve begins, from the standing it begins with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Trust {
    standing: Standing,
    check: Check,
    limit: u32,
}

impl Trust {
    pub(crate) fn new(limit: u32) -> Trust {
        Trust {
            standing: Standing::Unverified,
            check: Check::Every,
            limit,
        }
    }

    pub(crate) fn resume(&mut self, held: &Trust) {
        *self = *held;
    }

    pub(crate) fn begin(&mut self) {
        self.check = match self.standing {
            Standing::Verified(_) => Check::Guarded,
            Standing::Unverified | Standing::Priced => Check::Every,
        };
    }

    pub(crate) fn check(&self) -> Check {
        self.check
    }

    pub(crate) fn priced(&mut self) {
        self.standing = Standing::Priced;
    }

    pub(crate) fn standing(&self) -> Standing {
        self.standing
    }

    pub(crate) fn accept(&self) -> Accept {
        match self.check {
            Check::Guarded if !self.standing.due(self.limit) => Accept::Carry,
            Check::Guarded | Check::Every => Accept::Recheck,
        }
    }

    // An incremental update of x, y or d: a pivot, or x_B following moved bounds.
    pub(crate) fn updated(&mut self) {
        self.standing = self.standing.updated();
    }

    pub(crate) fn distrust(&mut self) {
        self.standing = Standing::Unverified;
    }

    pub(crate) fn verified(&mut self, verified: basis::Verified) {
        self.standing = match verified {
            basis::Verified::Trusted(_) => Standing::Verified(Drift::NONE),
            basis::Verified::Carried => self.standing,
            basis::Verified::Trouble(_) | basis::Verified::Cancelled => Standing::Unverified,
        };
    }
}

// How many incremental updates x, y and d have taken since they were last recomputed from
// scratch and checked: each pivot, and each update of x_B for bounds moved between solves.
// Each adds the rounding of its solves, so a verified iterate is trusted only for so many.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Drift(u32);

impl Drift {
    const NONE: Drift = Drift(0);

    pub(crate) fn reaches(self, limit: u32) -> bool {
        self.0 >= limit
    }

    fn updated(self) -> Drift {
        Drift(self.0.saturating_add(1))
    }
}

// What an acceptance does with the iterate: carry it as the pivots left it, or recompute it from
// scratch and check it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Accept {
    Carry,
    Recheck,
}

// Which acceptances and routine refactorisations of a solve recompute and check x, y and d. A
// solve that starts from a verified iterate carries it, checking only when the drift guard is
// due; any other solve checks at every one, as a cold solve must.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    Every,
    Guarded,
}

// How far the iterate can be trusted without recomputing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Standing {
    // Set by something the checks have not seen since: a new factor, a new basis, new costs, or
    // numerical trouble. The next acceptance recomputes x, y and d and checks them.
    Unverified,
    // y and d were freshly computed on the current factor under true costs (after an objective
    // switch), so the next solve's prologue need not reprice them again; x_B and acceptance still
    // run in full.
    Priced,
    // Recomputed from scratch and checked, then carried by incremental updates.
    Verified(Drift),
}

impl Standing {
    fn updated(self) -> Standing {
        match self {
            Standing::Unverified | Standing::Priced => Standing::Unverified,
            Standing::Verified(drift) => Standing::Verified(drift.updated()),
        }
    }

    // Whether an acceptance must recompute and check before it trusts the iterate.
    fn due(self, limit: u32) -> bool {
        match self {
            Standing::Unverified | Standing::Priced => true,
            Standing::Verified(drift) => drift.reaches(limit),
        }
    }
}
