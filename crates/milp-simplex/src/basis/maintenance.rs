//! Basis iterate maintenance: from-scratch recomputation, drift trust, and clean-basis fallback.
//!
//! Provides exact recomputation of `x_B`, `y`, and `d` from the factored basis with optional
//! Neumaier compensated right-hand-side accumulation when wide or steered columns mix extreme
//! magnitudes (`±2^53` stand-in bounds) with unit-scale entries, alongside copy-on-write clean
//! basis snapshots for singular backtrack and bounded carry trust across warm starts.
//!
//! # References
//!
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.
//! - Arnold Neumaier (1974). Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. Computing 12(1):69-81.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use std::sync::Arc;

use crate::basis::{self, recovery};
use crate::state::partition;
use crate::{session, state};

pub(crate) use super::recompute::Recompute;

/// Controls whether basis verification flips dual-infeasible nonbasic variables (`Dual`) or
/// strictly preserves nonbasic bound assignments (`Primal`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NonbasicAdjust {
    /// Dual mode: flip nonbasic variables whose recomputed reduced cost violates dual feasibility.
    FlipDualInfeasible,
    /// Primal mode: keep every nonbasic variable on its current bound and recompute `(x_B, y, d)` only.
    Preserve,
}

/// Tag identifying the statistical provenance of saved pricing weights in [`Fallback`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum WeightTag {
    #[default]
    Exact,
    Unweighed,
    Reference,
}

/// Coordinates basis maintenance state: from-scratch recomputation, clean fallback snapshot, and
/// carry-drift trust tracking.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Maintenance {
    pub(crate) recompute: Recompute,
    pub(crate) fallback: Fallback,
    pub(crate) trust: Trust,
}

impl Maintenance {
    pub(crate) fn new(rows: u32, drift_limit: u32) -> Maintenance {
        Maintenance {
            recompute: Recompute::new(rows),
            fallback: Fallback::Empty,
            trust: Trust::new(drift_limit),
        }
    }

    pub(crate) fn resume(&mut self, held: &Maintenance) {
        self.fallback.clone_from(&held.fallback);
        self.trust.resume(&held.trust);
    }

    #[cfg(test)]
    pub(crate) fn resumes_as(&self, other: &Maintenance) -> bool {
        (&self.fallback, self.trust) == (&other.fallback, other.trust)
    }

    pub(crate) fn grow(&mut self, rows: u32) {
        self.recompute.grow(rows);
    }
}

/// Keeps the last clean refactorisation's basis and pricing weights in a shared snapshot that updates
/// in place when unshared, avoiding repeated allocations across refactorisations while remaining
/// cheap to hold.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum Fallback {
    #[default]
    Empty,
    /// Saved, and not left yet: going back would rebuild the same singular basis.
    Saved(Arc<SavedFallback>),
    Left(Arc<SavedFallback>, recovery::Change),
}

impl Fallback {
    pub(crate) fn save(&mut self, partition: &partition::Partition, weights: (&[f64], WeightTag)) {
        let mut reused = match std::mem::replace(self, Fallback::Empty) {
            Fallback::Saved(arc) | Fallback::Left(arc, _) => Some(arc),
            Fallback::Empty => None,
        };
        if let Some(arc) = reused.as_mut()
            && let Some(saved) = Arc::get_mut(arc)
        {
            saved.update(partition, weights);
            if let Some(arc) = reused {
                *self = Fallback::Saved(arc);
            }
            return;
        }
        *self = Fallback::Saved(Arc::new(SavedFallback::new(partition, weights)));
    }

    pub(crate) fn changed(&mut self, change: recovery::Change) {
        *self = match std::mem::replace(self, Fallback::Empty) {
            Fallback::Saved(saved) => Fallback::Left(saved, change),
            kept @ (Fallback::Empty | Fallback::Left(..)) => kept,
        };
    }

    pub(crate) fn take(&mut self) -> Option<(SavedFallback, recovery::Change)> {
        match std::mem::replace(self, Fallback::Empty) {
            Fallback::Left(saved, change) => Some((Arc::unwrap_or_clone(saved), change)),
            Fallback::Empty | Fallback::Saved(_) => None,
        }
    }
}

/// A basis that factorised without repair, with its pricing weights and provenance tag.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SavedFallback {
    partition: partition::Partition,
    weights: Vec<f64>,
    tag: WeightTag,
}

impl SavedFallback {
    fn new(partition: &partition::Partition, (weights, tag): (&[f64], WeightTag)) -> SavedFallback {
        SavedFallback {
            partition: partition.clone(),
            weights: weights.to_vec(),
            tag,
        }
    }

    fn update(&mut self, partition: &partition::Partition, (weights, tag): (&[f64], WeightTag)) {
        self.partition.clone_from(partition);
        self.weights.clear();
        self.weights.extend_from_slice(weights);
        self.tag = tag;
    }

    /// Restores the partition into `state` and yields the saved weights and tag for the caller's
    /// pricing state; the factor is the caller's to rebuild.
    pub(crate) fn restore(
        self,
        state: &mut state::State,
    ) -> Result<(Vec<f64>, WeightTag), session::InvariantError> {
        state.placement().restore(self.partition)?;
        Ok((self.weights, self.tag))
    }
}

/// What a from-scratch recomputation found: `x`, `y` and `d` solve their systems and the factor
/// solves the all-ones test, or only the test fails, or the residuals themselves fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Health {
    Clean,
    SolveError,
    Residual,
}

impl Health {
    pub(crate) fn of(residuals: Residual, solve: Residual) -> Health {
        match (residuals, solve) {
            (Residual::Within, Residual::Within) => Health::Clean,
            (Residual::Within, Residual::Beyond) => Health::SolveError,
            (Residual::Beyond, _) => Health::Residual,
        }
    }
}

/// Whether a recomputed quantity is within its tolerance of the system it claims to solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Residual {
    Within,
    Beyond,
}

impl Residual {
    /// A NaN compares false, so it lands beyond.
    pub(crate) fn of(residual: f64, limit: f64) -> Residual {
        if residual <= limit {
            Residual::Within
        } else {
            Residual::Beyond
        }
    }

    pub(crate) fn and(self, other: Residual) -> Residual {
        match (self, other) {
            (Residual::Within, Residual::Within) => Residual::Within,
            _ => Residual::Beyond,
        }
    }
}

/// How far the iterate can be trusted without recomputing it, and what that makes the current solve
/// check. The check is fixed when a solve begins, from the standing it begins with.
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

    /// An incremental update of `x`, `y` or `d`: a pivot, or `x_B` following moved bounds.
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

/// How many incremental updates `x`, `y` and `d` have taken since they were last recomputed from
/// scratch and checked. Each adds the rounding of its solves, so a verified iterate is trusted only
/// for so many.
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

/// What an acceptance does with the iterate: carry it as the pivots left it, or recompute it from
/// scratch and check it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Accept {
    Carry,
    Recheck,
}

/// Which acceptances and routine refactorisations of a solve recompute and check `x`, `y` and `d`.
/// A solve that starts from a verified iterate carries it, checking only when the drift guard is
/// due; any other solve checks at every one, as a cold solve must.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    Every,
    Guarded,
}

/// How far the iterate can be trusted without recomputing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Standing {
    /// Set by something the checks have not seen since: a new factor, a new basis, new costs, or
    /// numerical trouble. The next acceptance recomputes `x`, `y` and `d` and checks them.
    Unverified,
    /// `y` and `d` were freshly computed on the current factor under true costs (after an objective
    /// switch), so the next solve's prologue need not reprice them again; `x_B` and acceptance still
    /// run in full.
    Priced,
    /// Recomputed from scratch and checked, then carried by incremental updates.
    Verified(Drift),
}

impl Standing {
    fn updated(self) -> Standing {
        match self {
            Standing::Unverified | Standing::Priced => Standing::Unverified,
            Standing::Verified(drift) => Standing::Verified(drift.updated()),
        }
    }

    /// Whether an acceptance must recompute and check before it trusts the iterate.
    fn due(self, limit: u32) -> bool {
        match self {
            Standing::Unverified | Standing::Priced => true,
            Standing::Verified(drift) => drift.reaches(limit),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super as maintenance;
    use crate::basis::recovery;
    use crate::index::Key as _;
    use crate::slot;
    use crate::state::partition;

    #[test]
    fn save_reuses_unique_snapshot_and_isolates_shared_hold() {
        let mut p1 = partition::Partition::slack(3, 2);
        let mut p2 = p1.clone();
        p2.exchange(
            slot::Position::from_slot(0),
            slot::Var::from_slot(0),
            partition::Status::Lower,
        )
        .unwrap();

        let mut fb = maintenance::Fallback::Empty;
        fb.save(&p1, (&[1.0, 1.0], maintenance::WeightTag::Exact));
        let ptr_before = match &fb {
            maintenance::Fallback::Saved(arc) => Arc::as_ptr(arc),
            _ => panic!("expected saved"),
        };
        let change = recovery::Change::new(slot::Position::from_slot(0), slot::Var::from_slot(0));
        fb.changed(change);

        // Unshared: `save` reuses the same Arc allocation in place.
        fb.save(&p2, (&[2.0, 3.0], maintenance::WeightTag::Unweighed));
        let ptr_reused = match &fb {
            maintenance::Fallback::Saved(arc) => Arc::as_ptr(arc),
            _ => panic!("expected saved"),
        };
        assert_eq!(ptr_before, ptr_reused);

        // Shared (held): `save` allocates a fresh snapshot and leaves the held snapshot untouched.
        let held = fb.clone();
        p1.exchange(
            slot::Position::from_slot(1),
            slot::Var::from_slot(1),
            partition::Status::Upper,
        )
        .unwrap();
        fb.save(&p1, (&[1.0, 1.0], maintenance::WeightTag::Exact));
        let ptr_fresh = match &fb {
            maintenance::Fallback::Saved(arc) => Arc::as_ptr(arc),
            _ => panic!("expected saved"),
        };
        assert_ne!(ptr_reused, ptr_fresh);
        assert_ne!(fb, held);
    }
}
