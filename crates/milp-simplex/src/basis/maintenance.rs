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

use crate::basis::{self, recompute, recovery};
use crate::state::partition;
use crate::{session, state};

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
    pub(crate) recompute: recompute::Recompute,
    pub(crate) fallback: Fallback,
    pub(crate) trust: Trust,
}

impl Maintenance {
    pub(crate) fn new(rows: u32, drift_limit: u32) -> Maintenance {
        Maintenance {
            recompute: recompute::Recompute::new(rows),
            fallback: Fallback::Empty,
            trust: Trust::new(drift_limit),
        }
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

/// Provenance of [`Check::Every`] or current basis standing so initial/loaded bases can defer
/// zero-update candidate-optimum rebuild counters until refactorization, and warm dual probes can
/// defer upfront perturbation safely.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CheckTrigger {
    #[default]
    FreshOrLoad,
    Cut,
    ResidualOrDrift,
}

/// How far the iterate can be trusted without recomputing it, and what that makes the current solve
/// check. The check is fixed when a solve begins, from the standing it begins with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Trust {
    standing: Standing,
    check: Check,
    trigger: CheckTrigger,
    limit: u32,
}

impl Trust {
    pub(crate) fn new(limit: u32) -> Trust {
        Trust {
            standing: Standing::Unverified,
            check: Check::Every,
            trigger: CheckTrigger::FreshOrLoad,
            limit,
        }
    }

    /// The buffers a computed iterate is checked against are no part of a hold.
    pub(crate) fn resume(&mut self, held: &Trust) {
        *self = Trust {
            standing: held.standing.settled(),
            ..*held
        };
    }

    pub(crate) fn begin(&mut self) {
        self.standing = self.standing.settled();
        self.check = match self.standing {
            Standing::Verified(_) => Check::Guarded,
            Standing::Unverified | Standing::Priced | Standing::Computed => Check::Every,
        };
        if self.check == Check::Guarded && self.standing.due(self.limit) {
            self.trigger = CheckTrigger::ResidualOrDrift;
        }
    }

    pub(crate) fn check(&self) -> Check {
        self.check
    }

    pub(crate) fn trigger(&self) -> CheckTrigger {
        self.trigger
    }

    pub(crate) fn priced(&mut self) {
        self.standing = Standing::Priced;
    }

    /// The prologue of the solve that just started left every part of the iterate computed.
    pub(crate) fn computed(&mut self) {
        self.standing = Standing::Computed;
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
        if self.standing.due(self.limit) && matches!(self.standing, Standing::Verified(_)) {
            self.trigger = CheckTrigger::ResidualOrDrift;
        }
    }

    pub(crate) fn distrust(&mut self) {
        self.standing = Standing::Unverified;
    }

    pub(crate) fn distrust_for_load(&mut self) {
        self.standing = Standing::Unverified;
        self.trigger = CheckTrigger::FreshOrLoad;
    }

    pub(crate) fn distrust_for_cut(&mut self) {
        self.standing = Standing::Unverified;
        self.trigger = CheckTrigger::Cut;
    }

    pub(crate) fn distrust_from_trouble(&mut self) {
        self.standing = Standing::Unverified;
        self.trigger = CheckTrigger::ResidualOrDrift;
    }

    pub(crate) fn verified(&mut self, verified: basis::verify::Verified) {
        match verified {
            basis::verify::Verified::Trusted(_) => {
                self.standing = Standing::Verified(Drift::NONE);
                self.trigger = CheckTrigger::FreshOrLoad;
            }
            basis::verify::Verified::Carried => {}
            basis::verify::Verified::Trouble(_) | basis::verify::Verified::Cancelled => {
                self.standing = Standing::Unverified;
                self.trigger = CheckTrigger::ResidualOrDrift;
            }
        }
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
    /// `x_B`, `y` and `d` were computed from scratch under true costs by this solve's prologue, on a
    /// factor without updates, but not checked. An acceptance before the first pivot checks them as
    /// they are; the next solve starts from them as unverified.
    Computed,
    /// Recomputed from scratch and checked, then carried by incremental updates.
    Verified(Drift),
}

impl Standing {
    fn updated(self) -> Standing {
        match self {
            Standing::Unverified | Standing::Priced | Standing::Computed => Standing::Unverified,
            Standing::Verified(drift) => Standing::Verified(drift.updated()),
        }
    }

    /// What is left of it once the solve that earned it is over.
    fn settled(self) -> Standing {
        match self {
            Standing::Computed => Standing::Unverified,
            Standing::Unverified | Standing::Priced | Standing::Verified(_) => self,
        }
    }

    /// Whether an acceptance must recompute and check before it trusts the iterate.
    fn due(self, limit: u32) -> bool {
        match self {
            Standing::Unverified | Standing::Priced | Standing::Computed => true,
            Standing::Verified(drift) => drift.reaches(limit),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::index::Key as _;

    use super as maintenance;
    use crate::basis::{inverse, recompute, recovery};
    use crate::model::{builder, column, fixture, row};
    use crate::sparse::scattered;
    use crate::state::partition;
    use crate::{policy, scale, slot, state};

    impl maintenance::Maintenance {
        pub(crate) fn resume(&mut self, held: &maintenance::Maintenance) {
            self.fallback.clone_from(&held.fallback);
            self.trust.resume(&held.trust);
        }

        pub(crate) fn resumes_as(&self, other: &maintenance::Maintenance) -> bool {
            (&self.fallback, self.trust) == (&other.fallback, other.trust)
        }
    }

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

    #[test]
    fn neumaier_rhs_preserves_unit_term_alongside_steered_magnitude() {
        // Row: x0 + x1 + x2 - s = 0 with x0, x2 near +-2^53 and x1 in [3, 10].
        // After wide column/row scaling (x0, x2 ~ 2^45 in row equation vs x1 = 3 * 2^-8),
        // plain f64 summation loses 3 * 2^-8 below 2^45's ULP (2^-7), while Neumaier
        // compensated summation preserves the exact model slack s = 3.0.
        let big = (1_i64 << 53) - 100;
        let mut b = builder::Builder::new();
        let x0 = b
            .column(column::Bounds::new(big, big + 100).unwrap())
            .unwrap();
        let x1 = b.column(column::Bounds::new(3, 10).unwrap()).unwrap();
        let x2 = b
            .column(column::Bounds::new(-big, -big + 100).unwrap())
            .unwrap();
        b.row(
            fixture::terms([(x0, 1), (x1, 1), (x2, 1)]),
            row::Range::AtLeast(-100),
        )
        .unwrap();
        let (b, _) = b.objective(fixture::terms([(x1, 1)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let mut inverse = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inverse.refactor(&mut state, &scaling, None).unwrap();

        let mut recompute = recompute::Recompute::new(model.rows());
        recompute
            .primal(&mut inverse, &scaling, &mut state)
            .unwrap();
        let row0 = slot::Row::from_slot(0);
        let s_var = scaling.logical_of(row0).unwrap();
        let s_model = state.primal().value(s_var).unwrap()
            * scale::Scaling::power(scaling.exponent(row0).unwrap());
        assert!(
            (s_model - 3.0).abs() < 1e-6,
            "expected compensated basic slack == 3.0, got {s_model}"
        );
        assert_eq!(
            recompute.primal_residual(&scaling, &state, 1e-9).unwrap(),
            maintenance::Residual::Within
        );
    }

    #[test]
    fn refine_primals_recovers_sub_zero_threshold_violation_on_near_zero_basic() {
        let mut b = builder::Builder::new();
        let x0 = b.column(column::Bounds::new(0, 1000).unwrap()).unwrap();
        let x1 = b.column(column::Bounds::new(0, 1000).unwrap()).unwrap();
        let r0 = b
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtLeast(0))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, 1), (x1, 1)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let mut inverse = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inverse.refactor(&mut state, &scaling, None).unwrap();

        let row0: slot::Row = r0.into();
        let s_var = scaling.logical_of(row0).unwrap();
        let x0_var: slot::Var = x0.into();
        let x1_var: slot::Var = x1.into();
        state.primal_mut().set(x0_var, 1.0 - 1.0e-15).unwrap();
        state.primal_mut().set(x1_var, -1.0).unwrap();
        state.primal_mut().set(s_var, 0.0).unwrap();

        let mut recompute = recompute::Recompute::new(model.rows());
        recompute
            .refine_primals(&mut inverse, &scaling, &mut state)
            .unwrap();
        let refined = state.primal().value(s_var).unwrap();
        assert!(
            refined < -5.0e-16,
            "power-of-2 scaled refine_primals must recover sub-1e-14 residual onto near-zero basic var, got {refined:.3e}"
        );
    }

    #[test]
    fn refine_primals_stops_when_any_residual_is_nan() {
        let mut b = builder::Builder::new();
        let x0 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
        let x1 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
        let r0 = b
            .row(fixture::terms([(x0, 1)]), row::Range::AtLeast(0))
            .unwrap();
        let r1 = b
            .row(fixture::terms([(x1, 1)]), row::Range::AtLeast(0))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, 1), (x1, 1)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let mut inverse = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inverse.refactor(&mut state, &scaling, None).unwrap();

        let s0 = scaling.logical_of(r0.into()).unwrap();
        let s1 = scaling.logical_of(r1.into()).unwrap();
        state.primal_mut().set(s0, 1.0).unwrap();
        state.primal_mut().set(s1, f64::NAN).unwrap();

        let mut recompute = recompute::Recompute::new(model.rows());
        recompute
            .refine_primals(&mut inverse, &scaling, &mut state)
            .unwrap();
        assert_eq!(state.primal().value(s0).unwrap(), 1.0);
        assert!(state.primal().value(s1).unwrap().is_nan());
    }

    #[test]
    fn refine_duals_recovers_compensated_residual_when_ill_conditioned() {
        // B has an upper-right link (1000) between two [[1000, 999], [999, 998]] blocks (det = -1).
        // Every coefficient is <= 1000, yet |y| reaches ~1e10 and |a_ij * y_i| reaches ~1e13.
        let mut b = builder::Builder::new();
        let x0 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
        let x1 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
        let x2 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
        let x3 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
        let r0 = b
            .row(
                fixture::terms([(x0, 1000), (x1, 999), (x2, 1000)]),
                row::Range::Equal(1),
            )
            .unwrap();
        let r1 = b
            .row(fixture::terms([(x0, 999), (x1, 998)]), row::Range::Equal(1))
            .unwrap();
        let r2 = b
            .row(
                fixture::terms([(x2, 1000), (x3, 999)]),
                row::Range::Equal(1),
            )
            .unwrap();
        let r3 = b
            .row(fixture::terms([(x2, 999), (x3, 998)]), row::Range::Equal(1))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, 1)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let rows = [r0, r1, r2, r3];
        let vars = [x0, x1, x2, x3];
        let mut p = state.partition().clone();
        for (row, var) in rows.into_iter().zip(vars) {
            let row: slot::Row = row.into();
            p.exchange(
                slot::Position::from_slot(row.slot() as u32),
                var.into(),
                partition::Status::Lower,
            )
            .unwrap();
        }
        state.placement().restore(p).unwrap();
        let mut inverse = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inverse.refactor(&mut state, &scaling, None).unwrap();

        // Seed an imprecise dual vector so dual residual initially fails, then confirm
        // `refine_duals` restores dual feasibility within the quantization-aware limit.
        let mut wrong_y = scattered::Scattered::new(model.rows());
        for (idx, row) in rows.into_iter().enumerate() {
            wrong_y
                .add(row.into(), (idx as f64) * 1.0, scattered::Mode::Sparse)
                .unwrap();
        }
        let initial_res = state
            .load_duals_scoped(
                &wrong_y,
                &scaling,
                crate::state::partition::scope::ColumnScope::All,
            )
            .unwrap();
        assert!(initial_res > 0.1, "expected nonzero initial dual residual");

        let mut recompute = recompute::Recompute::new(model.rows());
        let refined = recompute
            .refine_duals_scoped(
                &mut inverse,
                &scaling,
                &mut state,
                1e-9,
                crate::state::partition::scope::ColumnScope::All,
            )
            .unwrap();
        assert_eq!(refined, maintenance::Residual::Within);
    }
}
