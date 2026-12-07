//! Raise the LU threshold and pivot tolerance in a per-solve ladder driven by pivot mismatches, one per step, so a drifting factor is tightened without stalling the solve.

use std::sync::atomic::AtomicBool;

use crate::counter::{self, diagnostics as counter_diag};
#[cfg(test)]
use crate::dual::{fault, recompute};
use crate::engine::{self, settings, tolerance};
use crate::factor::{self, policy, route};
use crate::sparse::scattered;
use crate::{scale, slot, state};

// The factored basis and how strictly the iterations trust it: the LU threshold inside the
// factor, and the pivot mismatches that raised it and the ratio test's pivot tolerance.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Inverse {
    factor: factor::Factor,
    status: Status,
    tested: Tested,
    schedule: tolerance::Schedule,
    mismatch: tolerance::Mismatch,
    distrust: Distrust,
    #[cfg(test)]
    fault: fault::Fault,
}

impl Inverse {
    pub(crate) fn new(
        scaling: &scale::Scaling,
        pivoting: &tolerance::Pivoting,
        (hypersparsity, trigger): (settings::Hypersparsity, settings::Trigger),
    ) -> Inverse {
        Inverse {
            factor: factor::Factor::new(
                scaling.rows(),
                scaling.structurals(),
                hypersparsity,
                trigger,
                pivoting.dense_bump,
            ),
            status: Status::Unfactored,
            tested: Tested::Untested,
            schedule: pivoting.schedule,
            mismatch: pivoting.mismatch,
            distrust: Distrust::new(pivoting.growth),
            #[cfg(test)]
            fault: fault::Fault::default(),
        }
    }

    // Room for the scaling's rows, unfactored until the next refactorisation.
    pub(crate) fn grow(&mut self, scaling: &scale::Scaling) {
        self.factor.grow(scaling.rows());
        self.status = Status::Unfactored;
    }

    // What an engine rebuilt on fewer rows keeps of the old one's: the factor's schedule and the
    // pivoting ladder. Its own factorisation follows.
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
        #[cfg(test)]
        {
            self.fault = held.fault;
        }
    }

    #[cfg(test)]
    pub(crate) fn resumes_as(&self, other: &Inverse) -> bool {
        self.factor.resumes_as(&other.factor)
            && (self.status, self.tested, self.schedule, self.mismatch)
                == (other.status, other.tested, other.schedule, other.mismatch)
            && (self.distrust, self.fault) == (other.distrust, other.fault)
    }

    pub(crate) fn begin(&mut self) {
        self.distrust.begin();
        self.factor.begin();
    }

    #[cfg(test)]
    pub(crate) fn force_update_limit(&mut self, limit: u32) {
        self.factor.force_update_limit(limit);
    }

    #[cfg(test)]
    pub(crate) fn force_amortised(&mut self) {
        self.factor.force_amortised();
    }

    #[cfg(test)]
    pub(crate) fn fault_mut(&mut self) -> &mut fault::Fault {
        &mut self.fault
    }

    pub(crate) fn status(&self) -> Status {
        self.status
    }

    pub(crate) fn refactor(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        cancel: Option<&AtomicBool>,
    ) -> Result<factor::Factorised, engine::InvariantError> {
        #[cfg(test)]
        if let Some(matrix) = self.fault.matrix(state, scaling.by_column()) {
            let factorised = state.factorise(&mut self.factor, &matrix, cancel)?;
            self.tested = Tested::Untested;
            self.status = match factorised {
                factor::Factorised::Complete | factor::Factorised::Repaired { .. } => {
                    Status::Factored
                }
                factor::Factorised::Cancelled => Status::Unfactored,
            };
            return Ok(factorised);
        }

        let factorised = state.factorise(&mut self.factor, scaling.by_column(), cancel)?;

        #[cfg(test)]
        {
            self.fault.corruption = fault::Corruption::Clean;
        }
        self.tested = Tested::Untested;
        self.status = match factorised {
            factor::Factorised::Complete | factor::Factorised::Repaired { .. } => Status::Factored,
            factor::Factorised::Cancelled => Status::Unfactored,
        };
        Ok(factorised)
    }

    pub(crate) fn update(
        &mut self,
        position: slot::Position,
    ) -> Result<Option<policy::Reason>, engine::InvariantError> {
        self.tested = Tested::Untested;
        self.factor.update(position)
    }

    // Whether the factor passed the solve-error test and has taken no update since.
    pub(crate) fn tested(&self) -> bool {
        self.tested == Tested::Passed
    }

    pub(crate) fn pass_test(&mut self) {
        self.tested = Tested::Passed;
    }

    // The next LU threshold for the rest of the solve, for a fresh factor whose residuals
    // failed.
    pub(crate) fn tighten(&mut self) -> policy::Threshold {
        self.factor.raise_threshold()
    }

    // The next LU threshold for the next factorisation alone, for a fresh factor whose test
    // solve missed.
    pub(crate) fn tighten_once(&mut self) -> policy::Threshold {
        self.factor.raise_threshold_once()
    }

    // Back to the solve's base threshold before a routine refactorisation.
    pub(crate) fn settle(&mut self) {
        self.factor.settle_threshold();
    }

    // A pivot whose two computations disagree: the next LU threshold, where one is left, and a
    // larger ratio-test pivot tolerance, since small pivots are what amplify the disagreement.
    pub(crate) fn mismatched(&mut self) -> Escalation {
        let escalation = self.distrust.mismatched();

        if escalation == Escalation::Raised {
            self.factor.raise_threshold();
        }
        escalation
    }

    pub(crate) fn halve_limit(&mut self) -> policy::Limit {
        self.factor.halve_limit()
    }

    // How well α_rq from the pivot row and α_q[r] from the column solve agree.
    pub(crate) fn agreement(&self, priced: f64, solved: f64) -> tolerance::Agreement {
        let agreement = self.mismatch.agreement(priced, solved);

        #[cfg(test)]
        let agreement = self.fault.agreement(agreement);
        agreement
    }

    #[cfg(test)]
    pub(crate) fn health(&self, honest: recompute::Health) -> recompute::Health {
        self.fault.health(honest)
    }

    // The LU threshold, the ratio test's pivot tolerance and the update limit.
    #[cfg(test)]
    pub(crate) fn ladder(&self) -> (f64, f64, u32) {
        (
            self.factor.threshold(),
            self.pivot_tolerance(),
            self.factor.update_limit(),
        )
    }

    #[cfg(test)]
    pub(crate) fn inject(&mut self, fault: fault::Fault) {
        self.fault = fault;
    }

    #[cfg(test)]
    pub(crate) fn corrupt(&mut self, times: f64) -> Result<(), engine::InvariantError> {
        self.tested = Tested::Untested;
        self.fault.corruption = fault::Corruption::Injected;
        self.factor.corrupt(times)
    }

    #[cfg(test)]
    pub(crate) fn corruption(&self) -> fault::Corruption {
        self.fault.corruption
    }

    // Whether a refactorisation would lower the pivot tolerance, which is stricter the more
    // updates the factor carries.
    pub(crate) fn stale(&self) -> bool {
        self.schedule.tolerance(self.factor.updates()) > self.schedule.tolerance(0)
    }

    // Stricter the more updates the factor carries, since each one adds rounding error.
    pub(crate) fn pivot_tolerance(&self) -> f64 {
        self.schedule.tolerance(self.factor.updates()) * self.distrust.growth()
    }

    // The solves count their work on `extent`'s rows from here on.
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

    pub(crate) fn take_touched(&mut self) -> counter::Touched {
        self.factor.take_touched()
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
    ) -> Result<(), engine::InvariantError> {
        self.factor.ftran(rhs, result, purpose)
    }

    pub(crate) fn btran(
        &mut self,
        rhs: &scattered::Scattered<slot::Position>,
        result: &mut scattered::Scattered<slot::Row>,
        purpose: route::Purpose,
    ) -> Result<(), engine::InvariantError> {
        self.factor.btran(rhs, result, purpose)
    }
}

// Whether the basis has been factorised since the engine was built; after the first one, a
// solve starts from whatever factor the last left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    Unfactored,
    Factored,
}

// What a pivot mismatch did to the solve's trust in its factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Escalation {
    // The LU threshold and the pivot tolerance rose one step.
    Raised,
    // Every step was already spent on earlier mismatches: the pivots are unstable.
    Exhausted,
}

// Whether the current factor passed the solve-error test since it last changed: a test it
// passed says the same until a refactorisation or an update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tested {
    Untested,
    Passed,
}

// The pivot mismatches one solve has met, and the growth they gave the ratio test's pivot
// tolerance. They have their own budget, one per LU threshold: raises for solve errors and
// residuals move the threshold too, but are no evidence of unstable pivots, so they never bring
// the solve closer to stopping on one.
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
        if self.mismatches >= tolerance::LU_THRESHOLDS.len() {
            return Escalation::Exhausted;
        }

        self.growth *= self.step;
        Escalation::Raised
    }
}
