//! Primal simplex basis factorization startup and resumable population stages.

use milp_core::clock;

use super::acceptance;
use super::phase;
use crate::basis::{self, inverse};
use crate::state::{self, partition};
use crate::{dual, session};

impl super::Primal {
    pub(crate) fn start(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: super::RunEnv<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        self.start_scoped(basis, state, env, partition::scope::ColumnScope::All, clock)
    }

    /// Initializes primal basis, weights, primal iterate, and initial Phase I/II duals restricted
    /// to `scope` so working-set sifting startup avoids scanning inactive columns.
    pub(crate) fn start_scoped(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        mut env: super::RunEnv<'_>,
        scope: partition::scope::ColumnScope<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        let factor_out = self.start_factor_only(basis, state, &mut env, clock)?;
        if factor_out != dual::StartOutcome::Started {
            return Ok(factor_out);
        }
        self.start_populate_scoped(basis, state, env, scope, clock)
    }

    /// Runs initial LU basis factorization for primal start before seeding edge weights and duals.
    pub(crate) fn start_factor_only(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut super::RunEnv<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        basis.settle_copied(clock);
        if clock::CancelToken::any_cancelled(env.cancel) {
            return Ok(dual::StartOutcome::Cancelled);
        }
        let _ = self.run.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            return Ok(dual::StartOutcome::Budget);
        }

        let vars = state.partition().vars();
        if basis.inverse().status() == inverse::Status::Unfactored {
            self.run.populate_stage = super::PopulateStage::SeedWeights { next_idx: 0 };
            basis.distrust();
            let mut adapter = acceptance::PricingAdapter::new(&mut self.core.pricing, vars);
            let Some(work) = basis.refactor(
                state,
                env.scaling,
                env.counters,
                &mut adapter,
                None,
                env.cancel,
            )?
            else {
                return Ok(dual::StartOutcome::Cancelled);
            };
            self.run.budget.charge(work);
            self.flush_touched_to_clock(basis, clock);
            let _ = self.run.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                basis.distrust();
                return Ok(dual::StartOutcome::Budget);
            }
        }
        Ok(dual::StartOutcome::Started)
    }

    /// Populates edge weights, primal iterate, and initial Phase I/II duals restricted to `scope`
    /// once `basis` is factored, resuming step-by-step on `Budget` without repeating completed work.
    pub(crate) fn start_populate_scoped(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: super::RunEnv<'_>,
        scope: partition::scope::ColumnScope<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        loop {
            if clock::CancelToken::any_cancelled(env.cancel) {
                return Ok(dual::StartOutcome::Cancelled);
            }
            match self.run.populate_stage {
                super::PopulateStage::SeedWeights { mut next_idx } => {
                    if next_idx == 0 {
                        basis.recovery_mut().begin(state.partition());
                    }
                    let done = self.core.pricing.seed_weights_chunk_scoped(
                        env.scaling,
                        state,
                        scope,
                        &mut next_idx,
                    )?;
                    self.run.populate_stage = if done {
                        super::PopulateStage::Primals
                    } else {
                        super::PopulateStage::SeedWeights { next_idx }
                    };
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.run.budget.poll_clock(clock);
                    if clock.is_frame_expired() {
                        basis.distrust();
                        return Ok(dual::StartOutcome::Budget);
                    }
                }
                super::PopulateStage::Primals => {
                    state.restore_costs();
                    basis.recompute_primals(env.scaling, state)?;
                    if basis.tolerances().numerical.feasibility.primal <= 1e-10 {
                        basis.refine_primals(env.scaling, state)?;
                    }
                    self.run.populate_stage = super::PopulateStage::PhaseAndDuals;
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.run.budget.poll_clock(clock);
                    if clock.is_frame_expired() {
                        basis.distrust();
                        return Ok(dual::StartOutcome::Budget);
                    }
                }
                super::PopulateStage::PhaseAndDuals => {
                    let allowance = self
                        .lifecycle
                        .strictness
                        .allowance(basis.tolerances().numerical.feasibility.primal);
                    let in_phase1 = self
                        .core
                        .phase
                        .rebuild_from_primal(env.model, state, allowance)?;
                    if in_phase1 {
                        self.core
                            .phase
                            .price_phase1(basis, env.scaling, state, scope)?;
                        self.run.populate_stage = super::PopulateStage::Complete;
                    } else {
                        let _ = basis.recompute_duals_scoped(state, env.scaling, scope)?;
                        self.run.populate_stage = super::PopulateStage::Perturbation;
                    }
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.run.budget.poll_clock(clock);
                    if clock.is_frame_expired() {
                        basis.distrust();
                        return Ok(dual::StartOutcome::Budget);
                    }
                }
                super::PopulateStage::Perturbation => {
                    let primal_tol = basis.tolerances().numerical.feasibility.primal;
                    if self
                        .core
                        .perturbation
                        .should_activate(phase::PhaseMode::PhaseII, primal_tol)
                    {
                        self.core.perturbation.apply_phase2(
                            env.model,
                            env.scaling,
                            state,
                            basis,
                            clock,
                        )?;
                    }
                    self.run.populate_stage = super::PopulateStage::Complete;
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.run.budget.poll_clock(clock);
                    if clock.is_frame_expired() {
                        basis.distrust();
                        return Ok(dual::StartOutcome::Budget);
                    }
                }
                super::PopulateStage::Complete => return Ok(dual::StartOutcome::Started),
            }
        }
    }
}
