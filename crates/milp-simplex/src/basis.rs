//! Shared basis manager unifying LU factorization, workspace solves, maintenance, and recovery.
//!
//! Owned by [`crate::session::Session`] and borrowed mutably by both the dual and primal simplex
//! engines so basis factorisations, sparse/hypersparse FTRAN/BTRAN/PRICE operations, recomputation,
//! cycle/tabu recovery, and warm-start carry trust remain uniform without disturbing dual trajectories.
//!
//! # References
//!
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.
//! - John J. Forrest, Jonathan A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.

use milp_core::clock;

use crate::counter::{self, diagnostics as counter_diag};
use crate::factor::{self, policy as factor_policy, route};
use crate::sparse::scattered;
use crate::state::{partition, primal};
use crate::{policy, scale, session, slot, state};

pub(crate) mod inverse;
pub(crate) mod lifecycle;
pub(crate) mod maintenance;
pub(crate) mod price;
pub(crate) mod recompute;
pub(crate) mod recovery;
pub(crate) mod refine;
pub(crate) mod sharpness;
pub(crate) mod unscaled;
pub(crate) mod verification;
pub(crate) mod verify;
pub(crate) mod work;
pub(crate) mod workspace;

/// Callback bridge letting [`Basis`] synchronize engine-specific pricing weights on refactorisation,
/// basis repair, and fallback restore without coupling [`crate::basis`] to a specific solver.
pub(crate) trait BasisPricing {
    fn invalidate(&mut self);
    fn refactor_boundary(&mut self);
    fn weight_slice(&self) -> (&[f64], maintenance::WeightTag);
    fn restore_weights(
        &mut self,
        values: &[f64],
        tag: maintenance::WeightTag,
    ) -> Result<(), session::InvariantError>;
    fn reset_position(&mut self, position: slot::Position) -> Result<(), session::InvariantError>;
}

/// Provenance of an unfactored initial basis held by [`Basis`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum StartBasis {
    #[default]
    Slack,
    Crashed,
}

/// Whether the last solve's ending still describes the session iterate (`Factored`, `Stopped`,
/// `Troubled`, or `Lost`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Optimum {
    Factored,
    Stopped,
    Troubled,
    #[default]
    Lost,
}

/// Shared basis machinery owned by [`crate::session::Session`] and loaned to active simplex
/// engines.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Basis {
    pub(crate) inverse: inverse::Inverse,
    pub(crate) workspace: workspace::Workspace,
    pub(crate) maintenance: maintenance::Maintenance,
    pub(crate) recovery: recovery::Recovery,
    tolerances: sharpness::Tolerances,
    copied: u64,
    start_basis: StartBasis,
    #[cfg(any(test, debug_assertions))]
    audit: verification::Audit,
}

/// Lean snapshot of the factored basis and maintenance state restored by a hold, omitting
/// scratch workspace, cycle recovery, recompute buffers, copy debt, and debug audits.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeldBasis {
    inverse: inverse::Inverse,
    fallback: maintenance::Fallback,
    trust: maintenance::Trust,
    tolerances: sharpness::Tolerances,
}

impl HeldBasis {
    pub(crate) fn footprint(&self) -> u64 {
        self.inverse.footprint()
    }
}

impl Basis {
    pub(crate) fn new(scaling: &scale::Scaling, policy: policy::SimplexPolicy) -> Basis {
        Basis {
            inverse: inverse::Inverse::new(scaling, policy),
            workspace: workspace::Workspace::new(scaling),
            maintenance: maintenance::Maintenance::new(scaling.rows(), policy.acceptance.drift),
            recovery: recovery::Recovery::new(policy.refactor.cycle),
            tolerances: sharpness::Tolerances::new(policy),
            copied: 0,
            start_basis: StartBasis::Slack,
            #[cfg(any(test, debug_assertions))]
            audit: verification::Audit::new(scaling.rows()),
        }
    }

    pub(crate) fn footprint(&self) -> u64 {
        self.inverse.footprint()
    }

    /// Records copied-entry work from holds, resumes, loads, or renewals owed to the next solve.
    pub(crate) fn owe_copied(&mut self, entries: u64) {
        self.copied = self.copied.saturating_add(entries);
    }

    pub(crate) const fn pending_copied(&self) -> u64 {
        self.copied
    }

    /// Flushes any pending copied-entry debt onto `clock` once as `CounterFamily::Engine`.
    pub(crate) fn settle_copied(&mut self, clock: &mut clock::DetClock) {
        let copied = std::mem::take(&mut self.copied);
        if copied > 0 {
            clock.record(clock::CounterFamily::Engine, copied);
        }
    }

    pub(crate) fn mark_crashed(&mut self) {
        self.start_basis = StartBasis::Crashed;
    }

    pub(crate) fn clear_start_basis(&mut self) {
        self.start_basis = StartBasis::Slack;
    }

    pub(crate) fn start_basis(&self) -> StartBasis {
        self.start_basis
    }

    pub(crate) fn capture_hold(&self) -> HeldBasis {
        HeldBasis {
            inverse: self.inverse.clone(),
            fallback: self.maintenance.fallback.clone(),
            trust: self.maintenance.trust,
            tolerances: self.tolerances,
        }
    }

    pub(crate) fn overwrite_hold(&self, held: &mut HeldBasis) {
        held.inverse.resume(&self.inverse);
        held.fallback.clone_from(&self.maintenance.fallback);
        held.trust = self.maintenance.trust;
        held.tolerances = self.tolerances;
    }

    pub(crate) fn resume_hold(&mut self, held: &HeldBasis) {
        self.inverse.resume(&held.inverse);
        self.maintenance.fallback.clone_from(&held.fallback);
        self.maintenance.trust.resume(&held.trust);
        self.tolerances = held.tolerances;
        self.start_basis = StartBasis::Slack;
    }

    pub(crate) fn carry(&mut self, old: &Basis) {
        self.inverse.carry(&old.inverse);
    }

    pub(crate) fn begin(&mut self) {
        self.relax();
        self.maintenance.recompute.settle_on_bounds();
        self.inverse.begin();
        self.maintenance.trust.begin();
    }

    /// Until the next solve begins, the free nonbasics the dual simplex rests at zero stay there.
    pub(crate) fn keep_free(&mut self) {
        self.maintenance.recompute.settle_preserving_free();
    }

    pub(crate) fn keeps_free(&self) -> bool {
        self.maintenance.recompute.preserves_free()
    }

    pub(crate) fn trust(&self) -> maintenance::Trust {
        self.maintenance.trust
    }

    pub(crate) fn distrust(&mut self) {
        self.maintenance.trust.distrust();
    }

    /// Trusts neither the iterate nor the factor, so that the next start refactorises.
    pub(crate) fn distrust_factor(&mut self) {
        self.maintenance.trust.distrust();
        self.inverse.discard();
    }

    pub(crate) fn distrust_for_load(&mut self) {
        self.maintenance.trust.distrust_for_load();
    }

    pub(crate) fn distrust_for_cut(&mut self) {
        self.maintenance.trust.distrust_for_cut();
    }

    pub(crate) fn distrust_from_trouble(&mut self) {
        self.maintenance.trust.distrust_from_trouble();
    }

    pub(crate) fn priced(&mut self) {
        self.maintenance.trust.priced();
    }

    pub(crate) fn workspace(&self) -> &workspace::Workspace {
        &self.workspace
    }

    pub(crate) fn tolerances(&self) -> policy::SimplexPolicy {
        self.tolerances.policy
    }

    /// The ray of the row at `position` failed certification: why to rebuild before pricing the row
    /// again, or `None` once it may no longer leave.
    pub(crate) fn uncertified(
        &mut self,
        position: slot::Position,
    ) -> Option<factor_policy::Reason> {
        let factor = if self.inverse.updates() == 0 {
            recovery::FactorAge::Fresh
        } else {
            recovery::FactorAge::Updated
        };

        match self.recovery.uncertified(position, factor) {
            recovery::Uncertified::Retry => Some(factor_policy::Reason::PossiblyInfeasible),
            recovery::Uncertified::Refactor => Some(factor_policy::Reason::SolveError),
            recovery::Uncertified::Forbid => None,
        }
    }

    pub(crate) fn mismatched(&mut self) -> inverse::Escalation {
        self.inverse.mismatched()
    }

    pub(crate) fn inverse(&self) -> &inverse::Inverse {
        &self.inverse
    }

    pub(crate) fn inverse_mut(&mut self) -> &mut inverse::Inverse {
        &mut self.inverse
    }

    pub(crate) fn recovery(&self) -> &recovery::Recovery {
        &self.recovery
    }

    pub(crate) fn recovery_mut(&mut self) -> &mut recovery::Recovery {
        &mut self.recovery
    }

    /// Grows factor, scattered workspace, recomputation buffers, and audit buffers to match an
    /// extended scaling.
    pub(crate) fn grow(&mut self, scaling: &scale::Scaling) {
        self.inverse.grow(scaling);
        self.workspace = workspace::Workspace::new(scaling);
        self.maintenance.grow(scaling.rows());
        #[cfg(any(test, debug_assertions))]
        {
            self.audit = verification::Audit::new(scaling.rows());
        }
    }

    pub(crate) fn refactor(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        pricing: &mut impl BasisPricing,
        reason: Option<factor_policy::Reason>,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Option<work::Work>, session::InvariantError> {
        self.maintenance.trust.distrust();
        pricing.invalidate();
        self.inverse.settle();

        if self.factorise(state, scaling, counters, pricing, reason, cancel)?
            == factor::Factorised::Cancelled
        {
            return Ok(None);
        }
        Ok(Some(work::Work::refactor(scaling.rows())))
    }

    /// Factorises the basis matrix and synchronizes `pricing` and the clean fallback snapshot.
    pub(crate) fn factorise(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        pricing: &mut impl BasisPricing,
        reason: Option<factor_policy::Reason>,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<factor::Factorised, session::InvariantError> {
        let factorised = self.inverse.refactor(state, scaling, cancel)?;
        if factorised == factor::Factorised::Cancelled {
            return Ok(factor::Factorised::Cancelled);
        }
        let verify_cost = if self.maintenance.trust.check() == maintenance::Check::Every {
            let vars = u64::from(scaling.structurals()).saturating_add(u64::from(scaling.rows()));
            let nnz = u64::try_from(scaling.by_column().nonzeros()).unwrap_or(u64::MAX);
            vars.saturating_add(nnz).saturating_mul(2)
        } else {
            0
        };
        self.inverse.set_verify_cost(verify_cost);
        counters.rebuilds.refactored(reason);
        if reason != Some(factor_policy::Reason::Cut) {
            pricing.refactor_boundary();
        }

        let factor::Factorised::Repaired { replacements } = &factorised else {
            self.maintenance
                .fallback
                .save(state.partition(), pricing.weight_slice());
            return Ok(factorised);
        };
        counters.rebuilds.repaired();
        self.inverse.reset_clean_streak();
        for &(position, _) in replacements {
            pricing.reset_position(position)?;
        }
        Ok(factorised)
    }

    pub(crate) fn primal(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        pricing: &mut impl BasisPricing,
    ) -> Result<bool, session::InvariantError> {
        if state.moved().tracking() != primal::Tracking::Tracked {
            pricing.invalidate();
            self.maintenance
                .recompute
                .primal(&mut self.inverse, scaling, state)?;
            return Ok(false);
        }
        if state.moved().is_empty() {
            return Ok(true);
        }

        if state.moved().has_large_jump(1.0e4) {
            self.maintenance.trust.distrust();
            pricing.invalidate();
            state.lose_moved();
            self.maintenance
                .recompute
                .primal(&mut self.inverse, scaling, state)?;
            return Ok(false);
        }

        if state.moved().has_nonbasics() {
            self.workspace
                .ftran_moved(&mut self.inverse, scaling, state)?;
            state.placement().follow(self.workspace.flip())?;
        }
        Ok(true)
    }

    pub(crate) fn recompute_primals(
        &mut self,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        state.lose_moved();
        self.maintenance
            .recompute
            .primal_preserving_free(&mut self.inverse, scaling, state)
    }

    pub(crate) fn recompute_primals_shifted(
        &mut self,
        scaling: &scale::Scaling,
        state: &mut state::State,
        rhs_shift: &[f64],
    ) -> Result<(), session::InvariantError> {
        state.lose_moved();
        self.maintenance.recompute.primal_preserving_free_shifted(
            &mut self.inverse,
            scaling,
            state,
            rhs_shift,
        )
    }

    pub(crate) fn restore_carried(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<verify::Restored, session::InvariantError> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(verify::Restored::Fallback);
        }

        self.maintenance.recompute.restore_carried(
            state,
            scaling,
            self.tolerances.policy.numerical.feasibility.dual,
        )
    }

    /// [`Basis::reprice`], returning the residuals of the carried `x` and the fresh `y`.
    pub(crate) fn reprice_carried(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.maintenance.recompute.reprice_carried(
            &mut self.inverse,
            scaling,
            state,
            &self.tolerances.policy,
        )
    }

    pub(crate) fn reprice(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        self.maintenance.recompute.reprice(
            &mut self.inverse,
            scaling,
            state,
            &self.tolerances.policy,
        )
    }

    pub(crate) fn recompute_duals(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.recompute_duals_scoped(state, scaling, partition::scope::ColumnScope::All)
    }

    pub(crate) fn recompute_duals_scoped(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.maintenance.recompute.duals_scoped(
            &mut self.inverse,
            scaling,
            state,
            self.tolerances.policy.numerical.feasibility.dual,
            scope,
        )
    }

    pub(crate) fn set_tolerances(&mut self, tolerances: policy::SimplexPolicy) {
        self.tolerances = sharpness::Tolerances::new(tolerances);
    }

    /// Holds the solve to the strict tolerance on the side in doubt until [`Basis::relax`] or the
    /// next [`Basis::begin`]; false when it already is.
    pub(crate) fn sharpen(&mut self, doubt: sharpness::Doubt) -> bool {
        self.tolerances.sharpen(doubt)
    }

    /// Gives the strict tolerances up for the rest of the solve; false when it holds none.
    pub(crate) fn settle(&mut self) -> bool {
        self.tolerances.settle()
    }

    /// The gain under which a pivot is idle while the solve is held to a strict tolerance.
    pub(crate) fn idle_gain(
        &self,
        state: &state::State,
    ) -> Result<Option<f64>, session::InvariantError> {
        self.tolerances
            .strict()
            .then(|| sharpness::idle_gain(state))
            .transpose()
    }

    pub(crate) fn relax(&mut self) {
        self.tolerances.relax();
    }

    /// Refines `x_B` on the factored basis using compensated full-residual FTRAN steps.
    pub(crate) fn refine_primals(
        &mut self,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        self.maintenance
            .recompute
            .refine_primals(&mut self.inverse, scaling, state)
    }

    /// Refines `y` and `d` on the current factor, moving no nonbasic.
    pub(crate) fn refine_duals(
        &mut self,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.maintenance.recompute.refine_duals_scoped(
            &mut self.inverse,
            scaling,
            state,
            self.tolerances.policy.acceptance.residual,
            partition::scope::ColumnScope::All,
        )
    }

    pub(crate) fn test_factor(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.maintenance.recompute.solve_error(
            &mut self.inverse,
            scaling,
            state,
            self.tolerances.policy.acceptance.solve_error,
        )
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn audit(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        self.audit.carried(
            &mut self.inverse,
            &mut self.maintenance.recompute,
            scaling,
            state,
            &self.tolerances.policy,
        )
    }

    pub(crate) fn btran_unit(
        &mut self,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.workspace.btran_unit(&mut self.inverse, position)
    }

    pub(crate) fn btran_rhs(
        &mut self,
        rhs: &scattered::Scattered<slot::Position>,
        purpose: route::Purpose,
    ) -> Result<(), session::InvariantError> {
        self.workspace.btran_rhs(&mut self.inverse, rhs, purpose)
    }

    pub(crate) fn price_indexed_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        self.workspace.price_indexed_scoped(scaling, state, scope)
    }

    pub(crate) fn ftran_column(
        &mut self,
        scaling: &scale::Scaling,
        entering: slot::Var,
    ) -> Result<(), session::InvariantError> {
        self.workspace
            .ftran_entering(&mut self.inverse, scaling, entering)
    }

    pub(crate) fn btran_tau_for_pse(&mut self) -> Result<(), session::InvariantError> {
        self.workspace.btran_tau_for_pse(&mut self.inverse)
    }

    pub(crate) fn price_tau_for_pse_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        self.workspace
            .price_tau_for_pse_scoped(scaling, state, scope)
    }

    pub(crate) fn primal_exchange(
        &mut self,
        position: slot::Position,
        entering: slot::Var,
    ) -> Result<Option<factor_policy::Reason>, session::InvariantError> {
        self.maintenance
            .fallback
            .changed(recovery::Change::new(position, entering));
        self.maintenance.trust.updated();

        self.inverse.update(position)
    }

    pub(crate) fn take_touched(&mut self) -> counter::Touched {
        let mut touched = self.inverse.take_touched();
        touched.linear.price = self.workspace.take_priced();
        touched.passes.recomputed = self.maintenance.recompute.take_passed();
        touched
    }

    pub(crate) fn take_clock_work_deltas(&mut self) -> counter::touched::ClockWorkDeltas {
        let (factor, eliminated, replaced) = self.inverse.take_clock_work_deltas();
        counter::touched::ClockWorkDeltas {
            factor,
            eliminated,
            replaced,
            ..counter::touched::ClockWorkDeltas::default()
        }
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        self.inverse.drain_into(diagnostics);
    }
}

#[cfg(test)]
mod tests {
    use crate::{scale, session, slot, state};

    impl super::Basis {
        pub(crate) fn resume(&mut self, held: &super::Basis) {
            self.inverse.resume(&held.inverse);
            self.maintenance.resume(&held.maintenance);
            self.tolerances = held.tolerances;
            self.start_basis = super::StartBasis::Slack;
        }

        pub(crate) fn resumes_as(&self, other: &super::Basis) -> bool {
            self.inverse.resumes_as(&other.inverse)
                && self.maintenance.resumes_as(&other.maintenance)
                && self.tolerances == other.tolerances
        }

        pub(crate) fn ftran_flip(
            &mut self,
            scaling: &scale::Scaling,
            state: &state::State,
            flips: &[slot::Var],
        ) -> Result<(), session::InvariantError> {
            self.workspace
                .ftran_flips(&mut self.inverse, scaling, state, flips)
        }
    }
}
