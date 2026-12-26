//! Factored basis inverse wrapper, LU threshold escalation, mismatch tracking, and solve-error state.
//!
//! Wraps [`crate::factor::Factor`] alongside the dynamic Markowitz/LU threshold ladder
//! (`policy::Schedule`), pivot-mismatch escalation (`Distrust`), and solve-error test status so
//! that dual and primal simplex engines share identical factorization health and tolerance
//! progression.
//!
//! # References
//!
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.
//! - John J. Forrest, Jonathan A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use milp_core::clock;

use crate::counter::{delta, diagnostics as counter_diag};
use crate::factor::{self, policy as factor_policy, route};
use crate::sparse::scattered;
use crate::{policy, scale, session, slot, state};

/// The factored basis and how strictly the iterations trust it: the LU threshold inside the factor,
/// and the pivot mismatches that raised it and the ratio test's pivot tolerance.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Inverse {
    factor: factor::Factor,
    status: Status,
    tested: Tested,
    schedule: policy::Schedule,
    mismatch: policy::Mismatch,
    distrust: Distrust,
}

impl Inverse {
    pub(crate) fn new(scaling: &scale::Scaling, policy: policy::SimplexPolicy) -> Inverse {
        let pivoting = &policy.numerical.pivoting;
        Inverse {
            factor: factor::Factor::new(
                scaling.rows(),
                scaling.structurals(),
                policy.dispatch.hypersparsity,
                policy.refactor.trigger,
                policy.refactor.dense_bump,
            ),
            status: Status::Unfactored,
            tested: Tested::Untested,
            schedule: pivoting.schedule,
            mismatch: pivoting.mismatch,
            distrust: Distrust::new(pivoting.growth),
        }
    }

    /// Room for the scaling's rows, unfactored until the next refactorisation.
    pub(crate) fn grow(&mut self, scaling: &scale::Scaling) {
        self.factor.grow(scaling.rows());
        self.status = Status::Unfactored;
    }

    /// Unfactored until the next refactorisation, for a factor whose solves are not to be trusted.
    pub(crate) fn discard(&mut self) {
        self.status = Status::Unfactored;
    }

    /// What an engine rebuilt on fewer rows keeps of the old one's: the factor's schedule and the
    /// pivoting ladder. Its own factorisation follows.
    pub(crate) fn carry(&mut self, old: &Inverse) {
        self.factor.carry(&old.factor);
        self.schedule = old.schedule;
        self.mismatch = old.mismatch;
        self.distrust = old.distrust;
    }

    pub(crate) fn route_snapshot(&self) -> route::Snapshot {
        self.factor.route_snapshot()
    }

    pub(crate) fn restore_route(&mut self, snapshot: &route::Snapshot) {
        self.factor.restore_route(snapshot);
    }

    pub(crate) fn resume(&mut self, held: &Inverse) {
        self.factor.resume(&held.factor);
        self.status = held.status;
        self.tested = held.tested;
        self.schedule = held.schedule;
        self.mismatch = held.mismatch;
        self.distrust = held.distrust;
    }

    pub(crate) fn begin(&mut self) {
        self.distrust.begin();
        self.factor.begin();
    }

    pub(crate) fn status(&self) -> Status {
        self.status
    }

    pub(crate) fn refactor(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<factor::Factorised, session::InvariantError> {
        let factorised = state.factorise(&mut self.factor, scaling.by_column(), cancel)?;

        self.tested = Tested::Untested;
        self.status = match factorised {
            factor::Factorised::Complete | factor::Factorised::Repaired { .. } => Status::Factored,
            factor::Factorised::Cancelled => Status::Unfactored,
        };
        Ok(factorised)
    }

    pub(crate) fn set_verify_cost(&mut self, verify_cost: u64) {
        self.factor.set_verify_cost(verify_cost);
    }

    pub(crate) fn update(
        &mut self,
        position: slot::Position,
    ) -> Result<Option<factor_policy::Reason>, session::InvariantError> {
        self.tested = Tested::Untested;
        self.factor.update(position)
    }

    /// Whether the factor passed the solve-error test and has taken no update since.
    pub(crate) fn tested(&self) -> bool {
        self.tested == Tested::Passed
    }

    pub(crate) fn pass_test(&mut self) {
        self.tested = Tested::Passed;
    }

    /// The next LU threshold for the rest of the solve, for a fresh factor whose residuals failed.
    pub(crate) fn tighten(&mut self) -> factor_policy::Threshold {
        self.factor.raise_threshold()
    }

    /// The next LU threshold for the next factorisation alone, for a fresh factor whose test solve
    /// missed.
    pub(crate) fn tighten_once(&mut self) -> factor_policy::Threshold {
        self.factor.raise_threshold_once()
    }

    /// Back to the solve's base threshold before a routine refactorisation.
    pub(crate) fn settle(&mut self) {
        self.factor.settle_threshold();
    }

    /// A pivot whose two computations disagree: the next LU threshold, where one is left, and a
    /// larger ratio-test pivot tolerance, since small pivots are what amplify the disagreement.
    pub(crate) fn mismatched(&mut self) -> Escalation {
        let escalation = self.distrust.mismatched();

        if escalation == Escalation::Raised {
            self.factor.raise_threshold();
        }
        escalation
    }

    pub(crate) fn halve_limit(&mut self) -> factor_policy::Limit {
        self.factor.halve_limit()
    }

    pub(crate) fn record_clean_refactor(&mut self) {
        self.factor.record_clean_refactor();
    }

    pub(crate) fn reset_clean_streak(&mut self) {
        self.factor.reset_clean_streak();
    }

    /// How well `alpha_rq` from the pivot row and `alpha_q[r]` from the column solve agree.
    pub(crate) fn agreement(&self, priced: f64, solved: f64) -> policy::numerical::Agreement {
        self.mismatch.agreement(priced, solved)
    }

    /// Whether a refactorisation would lower the pivot tolerance, which is stricter the more updates
    /// the factor carries.
    pub(crate) fn stale(&self) -> bool {
        self.schedule.tolerance(self.factor.updates()) > self.schedule.tolerance(0)
    }

    /// Stricter the more updates the factor carries, since each one adds rounding error.
    pub(crate) fn pivot_tolerance(&self) -> f64 {
        self.schedule.tolerance(self.factor.updates()) * self.distrust.growth()
    }

    /// The solves count their work on `extent`'s rows from here on.
    pub(crate) fn count_as(&mut self, extent: route::Extent) {
        self.factor.count_as(extent);
    }

    pub(crate) fn scanned(&self) -> u64 {
        self.factor.scanned()
    }

    pub(crate) fn rescan(&mut self, scanned: u64) {
        self.factor.rescan(scanned);
    }

    pub(crate) fn record_cut_refactors(&mut self, count: u32) {
        self.factor.record_cut_refactors(count);
    }

    pub(crate) fn last_touched(&self) -> u64 {
        self.factor.last_touched()
    }

    pub(crate) fn factor_nonzeros(&self) -> usize {
        self.factor.factor_nonzeros()
    }

    pub(crate) fn updates(&self) -> u32 {
        self.factor.updates()
    }

    /// The entries a copy of the factor writes.
    pub(crate) fn footprint(&self) -> u64 {
        self.factor.footprint()
    }

    pub(crate) fn take_delta(&mut self) -> delta::WorkDelta {
        self.factor.take_delta()
    }

    /// A copy whose drains hold only the work done on the copy.
    pub(crate) fn fork(&self) -> Inverse {
        Inverse {
            factor: self.factor.fork(),
            status: self.status,
            tested: self.tested,
            schedule: self.schedule,
            mismatch: self.mismatch,
            distrust: self.distrust,
        }
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        self.factor.drain_into(diagnostics);
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn unobserved<T>(&mut self, solves: impl FnOnce(&mut Inverse) -> T) -> T {
        let observed = self.factor.observed();

        let result = solves(self);
        self.factor.restore(observed);
        result
    }

    pub(crate) fn ftran(
        &mut self,
        rhs: &scattered::Scattered<slot::Row>,
        result: &mut scattered::Scattered<slot::Position>,
        purpose: route::Purpose,
    ) -> Result<(), session::InvariantError> {
        self.factor.ftran(rhs, result, purpose)
    }

    pub(crate) fn ftran_entering(
        &mut self,
        entering: factor::EnteringColumn<'_>,
        result: &mut scattered::Scattered<slot::Position>,
    ) -> Result<(), session::InvariantError> {
        self.factor.ftran_entering(entering, result)
    }

    pub(crate) fn btran(
        &mut self,
        rhs: &scattered::Scattered<slot::Position>,
        result: &mut scattered::Scattered<slot::Row>,
        purpose: route::Purpose,
    ) -> Result<(), session::InvariantError> {
        self.factor.btran(rhs, result, purpose)
    }
}

/// Whether the basis has been factorised since the engine was built; after the first one, a solve
/// starts from whatever factor the last left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    Unfactored,
    Factored,
}

/// What a pivot mismatch did to the solve's trust in its factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Escalation {
    /// The LU threshold and the pivot tolerance rose one step.
    Raised,
    /// Every step was already spent on earlier mismatches: the pivots are unstable.
    Exhausted,
}

/// Whether the current factor passed the solve-error test since it last changed: a test it passed
/// says the same until a refactorisation or an update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tested {
    Untested,
    Passed,
}

/// The pivot mismatches one solve has met, and the growth they gave the ratio test's pivot
/// tolerance. They have their own budget, one per LU threshold: raises for solve errors and
/// residuals move the threshold too, but are no evidence of unstable pivots, so they never bring
/// the solve closer to stopping on one.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Distrust {
    mismatches: usize,
    growth: f64,
    step: f64,
}

impl Distrust {
    fn new(step: f64) -> Distrust {
        Distrust {
            mismatches: 0,
            growth: 1.0,
            step,
        }
    }

    fn begin(&mut self) {
        *self = Distrust::new(self.step);
    }

    fn growth(&self) -> f64 {
        self.growth
    }

    fn mismatched(&mut self) -> Escalation {
        self.mismatches = self.mismatches.saturating_add(1);
        if self.mismatches >= policy::LU_THRESHOLDS.len() {
            return Escalation::Exhausted;
        }

        self.growth *= self.step;
        Escalation::Raised
    }
}

#[cfg(test)]
mod tests {
    use crate::factor::policy as factor_policy;
    use crate::model::{builder, fixture, row};
    use crate::{policy, scale, session};

    impl super::Inverse {
        pub(crate) fn resumes_as(&self, other: &super::Inverse) -> bool {
            self.factor.resumes_as(&other.factor)
                && (self.status, self.tested, self.schedule, self.mismatch)
                    == (other.status, other.tested, other.schedule, other.mismatch)
                && self.distrust == other.distrust
        }

        pub(crate) fn set_update_limit(&mut self, limit: u32) {
            self.factor.set_update_limit(limit);
        }

        pub(crate) fn clear_amortised_cost(&mut self) {
            self.factor.clear_amortised_cost();
        }

        /// The LU threshold, the ratio test's pivot tolerance and the update limit.
        pub(crate) fn ladder(&self) -> (f64, f64, u32) {
            (
                self.factor.threshold(),
                self.pivot_tolerance(),
                self.factor.update_limit(),
            )
        }

        pub(crate) fn clean_streak(&self) -> u32 {
            self.factor.clean_streak()
        }

        pub(crate) fn base_threshold(&self) -> f64 {
            self.factor.base_threshold()
        }

        pub(crate) fn corrupt(&mut self, times: f64) -> Result<(), session::InvariantError> {
            self.tested = super::Tested::Untested;
            self.factor.corrupt(times)
        }
    }

    fn tiny_scaling() -> scale::Scaling {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x, 1)]), row::Range::AtLeast(1))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x, 1)])).unwrap();
        scale::Scaling::new(&b.build())
    }

    #[test]
    fn mismatch_and_solve_error_budgets_escalate_independently() {
        let scaling = tiny_scaling();
        let mut inv = super::Inverse::new(&scaling, policy::SimplexPolicy::default());
        inv.begin();

        let first_tol = inv.pivot_tolerance();
        assert_eq!(inv.ladder().0, policy::LU_THRESHOLDS[0]);
        assert_eq!(
            inv.agreement(1.0, 10.0),
            policy::numerical::Agreement::Reject
        );

        // `tighten_once` raises current threshold without spending mismatch budget or raising
        // pivot tolerance.
        assert_eq!(inv.tighten_once(), factor_policy::Threshold::Raised);
        assert!(inv.ladder().0 > policy::LU_THRESHOLDS[0]);
        assert_eq!(inv.base_threshold(), policy::LU_THRESHOLDS[0]);
        assert_eq!(inv.pivot_tolerance(), first_tol);

        // Reset via `settle` returns to base threshold.
        inv.settle();
        assert_eq!(inv.ladder().0, policy::LU_THRESHOLDS[0]);

        // Mismatch escalation spends one step per LU threshold and grows pivot tolerance.
        let steps = policy::LU_THRESHOLDS.len();
        for _ in 0..steps.saturating_sub(1) {
            assert_eq!(inv.mismatched(), super::Escalation::Raised);
        }
        assert!(inv.pivot_tolerance() > first_tol);
        assert_eq!(inv.mismatched(), super::Escalation::Exhausted);

        // `begin()` resets the ladder for the next solve.
        inv.begin();
        assert_eq!(inv.ladder().0, policy::LU_THRESHOLDS[0]);
        assert_eq!(inv.pivot_tolerance(), first_tol);
        assert_eq!(inv.mismatched(), super::Escalation::Raised);
    }
}
