//! Phase I / Phase II transition, primal violation scanning, and Farkas fallback helpers.

use milp_core::clock;
use milp_core::index::Key as _;

use crate::basis::recovery;
use crate::dual::iteration as dual_iter;
use crate::factor::policy as factor_policy;
use crate::primal::{self, acceptance, phase};
use crate::state::{self, domain, partition};
use crate::{basis, model, session, slot};

pub(super) enum Phase1Finish {
    Continue,
    Exit(dual_iter::Exit),
}

impl primal::Primal {
    pub(super) fn refresh_phase_duals(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &primal::RunEnv<'_>,
        (allowance, scope): (domain::Allowance, partition::scope::ColumnScope<'_>),
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        if self.core.phase.mode() == phase::PhaseMode::PhaseI {
            if self
                .core
                .phase
                .rebuild_from_primal(env.model, state, allowance)?
            {
                self.core
                    .phase
                    .price_phase1(basis, env.scaling, state, scope)?;
                return Ok(());
            }
            self.handoff_to_phase2(basis, state, (env, scope), clock)?;
            return Ok(());
        }
        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        let (max_viol, scan1) = max_owned_basic_violation(env.model, state)?;
        self.core.pricing.record_external_scans(scan1, clock);
        let exceeds = |v: f64| !v.is_finite() || v > 100.0 * primal_tol;
        if exceeds(max_viol) {
            let _ = self
                .core
                .perturbation
                .restore_temporary(basis, env.scaling, state, clock)?;
            let (max_viol_after, scan2) = max_owned_basic_violation(env.model, state)?;
            self.core.pricing.record_external_scans(scan2, clock);
            if exceeds(max_viol_after)
                && self
                    .core
                    .phase
                    .rebuild_from_primal(env.model, state, allowance)?
            {
                self.core
                    .phase
                    .price_phase1(basis, env.scaling, state, scope)?;
                self.core
                    .pricing
                    .invalidate_shortlist(state.partition().vars());
                return Ok(());
            }
        }
        basis.recompute_duals_scoped(state, env.scaling, scope)?;
        Ok(())
    }

    pub(super) fn handoff_to_phase2(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        (env, scope): (&primal::RunEnv<'_>, partition::scope::ColumnScope<'_>),
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        let allowance = self.verify.strictness.allowance(primal_tol);
        basis.recompute_primals(env.scaling, state)?;
        if self
            .core
            .phase
            .rebuild_from_primal(env.model, state, allowance)?
        {
            self.core
                .phase
                .price_phase1(basis, env.scaling, state, scope)?;
            self.core
                .pricing
                .invalidate_shortlist(state.partition().vars());
            return Ok(());
        }
        self.core.phase.set_phase_ii();
        self.stall.handoffs = self.stall.handoffs.saturating_add(1);
        self.stall.reset_phase_counters(phase::PhaseMode::PhaseII);
        self.core.expand.reset(primal_tol);
        let _ = basis.recompute_duals_scoped(state, env.scaling, scope)?;
        self.core
            .pricing
            .invalidate_shortlist(state.partition().vars());
        if self
            .core
            .perturbation
            .should_activate(phase::PhaseMode::PhaseII, primal_tol)
        {
            self.core
                .perturbation
                .apply_phase2(env.model, env.scaling, state, basis, clock)?;
        }
        Ok(())
    }

    pub(super) fn finish_phase1(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (allowance, scope): (domain::Allowance, partition::scope::ColumnScope<'_>),
        clock: &mut clock::DetClock,
    ) -> Result<Phase1Finish, session::InvariantError> {
        let vars = state.partition().vars();
        // Temporarily clear Phase I shifts without permanently locking perturbation into
        // polish-disabled so entering Phase II can still activate perturbation cleanly.
        let _ = self
            .core
            .perturbation
            .restore_temporary(basis, env.scaling, state, clock)?;
        if self.run.rebuilds_since_polish < 8
            && (basis.inverse().updates() > 0 || self.run.rebuilds_since_polish == 0)
        {
            self.run.rebuilds_since_polish = self.run.rebuilds_since_polish.saturating_add(1);
            basis.distrust();
            if let Some(exit) = self.verify_and_rebuild_primal(
                basis,
                state,
                env,
                (factor_policy::Reason::PossiblyInfeasible, scope),
            )? {
                return Ok(Phase1Finish::Exit(exit));
            }
        }

        if !self
            .core
            .phase
            .rebuild_from_primal(env.model, state, allowance)?
        {
            self.handoff_to_phase2(basis, state, (env, scope), clock)?;
            return Ok(Phase1Finish::Continue);
        }
        self.core
            .phase
            .price_phase1(basis, env.scaling, state, scope)?;
        let phase1_tol = (dual_tol_base(basis) * self.stall.phase1_dual_scale).max(1e-13);
        let (improving, scan_ops) = acceptance::has_improving_dual(
            state,
            (scope, env.scaling.structurals()),
            phase1_tol,
            None,
        )?;
        self.core.pricing.record_external_scans(scan_ops, clock);
        if improving {
            self.core.pricing.invalidate_shortlist(vars);
            self.stall.bland_remaining = primal::BLAND_BURST_LEN;
            return Ok(Phase1Finish::Continue);
        }

        while self.stall.phase1_dual_scale > 1e-5 {
            self.stall.phase1_dual_scale *= 0.01;
            let next_tol = (dual_tol_base(basis) * self.stall.phase1_dual_scale).max(1e-13);
            let (improving, scan_ops) = acceptance::has_improving_dual(
                state,
                (scope, env.scaling.structurals()),
                next_tol,
                None,
            )?;
            self.core.pricing.record_external_scans(scan_ops, clock);
            if improving {
                self.core.pricing.invalidate_shortlist(vars);
                self.stall.bland_remaining = primal::BLAND_BURST_LEN;
                return Ok(Phase1Finish::Continue);
            }
        }

        if self.core.phase.prepare_farkas_ray(basis)? {
            let pos = first_infeasible_pos(&self.core.phase, state)?;
            return Ok(Phase1Finish::Exit(dual_iter::Exit::Ray {
                position: pos,
                direction: 1.0,
            }));
        }

        self.handoff_to_phase2(basis, state, (env, scope), clock)?;
        Ok(Phase1Finish::Continue)
    }

    pub(super) fn verify_and_rebuild_primal(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (reason, scope): (factor_policy::Reason, partition::scope::ColumnScope<'_>),
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let vars = state.partition().vars();
        let mut adapter = acceptance::PricingAdapter::new(&mut self.core.pricing, vars);
        let verify_env = basis::verify::VerifyEnv {
            state,
            scaling: env.scaling,
            counters: env.counters,
            cancel: env.cancel,
        };
        let verified = basis.verify_primal_scoped(
            verify_env,
            &mut adapter,
            &mut self.run.budget,
            reason,
            scope,
        )?;
        if let Some(stop) = basis.recovery_mut().rebuilt(verified, state.partition()) {
            return Ok(Some(match stop {
                recovery::RebuildStop::Trouble(trouble) => dual_iter::Exit::Trouble(trouble),
                recovery::RebuildStop::Cancelled => dual_iter::Exit::Cancelled,
            }));
        }
        if matches!(
            verified,
            basis::verify::Verified::Trusted(moved) if moved != basis::verify::Moved::Kept
        ) {
            self.core.pricing.mark_weights_for_reset();
        }
        basis.refine_primals(env.scaling, state)?;
        self.core.perturbation.clear_after_unperturbed_rebuild();
        Ok(None)
    }
}

fn max_owned_basic_violation(
    model: &model::Model,
    state: &state::State,
) -> Result<(f64, u64), session::InvariantError> {
    let mut worst = 0.0_f64;
    let mut scanned = 0_u64;
    for &var in state.partition().basic_slice() {
        scanned = scanned.saturating_add(1);
        if state.rows().saved(var).is_some() {
            continue;
        }
        let x = state.primal().value(var)?;
        let (low, up) = state.domain().get(var)?;
        let steering = phase::effective_steering(model, state.domain(), var);
        if !steering.lower.is_steering() && low.is_finite() {
            let viol = low - x;
            if viol.is_nan() || viol > worst {
                worst = viol;
            }
        }
        if !steering.upper.is_steering() && up.is_finite() {
            let viol = x - up;
            if viol.is_nan() || viol > worst {
                worst = viol;
            }
        }
    }
    Ok((worst, scanned))
}

fn first_infeasible_pos(
    phase: &phase::PhaseState,
    state: &state::State,
) -> Result<slot::Position, session::InvariantError> {
    let rows = state.partition().rows();
    for slot in 0..rows {
        let pos = slot::Position::from_slot(slot);
        if phase.state_at(pos) != Some(phase::ViolateState::Feasible) {
            return Ok(pos);
        }
    }
    Ok(slot::Position::from_slot(0))
}

#[inline]
fn dual_tol_base(basis: &basis::Basis) -> f64 {
    basis.tolerances().numerical.feasibility.dual
}

#[cfg(test)]
mod tests {
    use crate::model::{builder, column, row, term};
    use crate::{scale, state};

    #[test]
    fn max_owned_basic_violation_propagates_nan() {
        let mut b = builder::Builder::new();
        let x0 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
        let x1 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
        let r0 = b
            .row(
                term::Terms::new([(x0, term::Coefficient::new(1).unwrap())]).unwrap(),
                row::Range::AtLeast(0),
            )
            .unwrap();
        let r1 = b
            .row(
                term::Terms::new([(x1, term::Coefficient::new(1).unwrap())]).unwrap(),
                row::Range::AtLeast(0),
            )
            .unwrap();
        let (b, _) = b
            .objective(term::Terms::new([(x0, term::Coefficient::new(1).unwrap())]).unwrap())
            .unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let s0 = scaling.logical_of(r0.into()).unwrap();
        let s1 = scaling.logical_of(r1.into()).unwrap();
        state.primal_mut().set(s0, 0.0).unwrap();
        state.primal_mut().set(s1, f64::NAN).unwrap();

        let (worst, _) = super::max_owned_basic_violation(&model, &state).unwrap();
        assert!(worst.is_nan(), "expected NaN violation, got {worst}");
    }

    #[test]
    fn verify_and_rebuild_primal_marks_weights_reset_when_basis_refactored() {
        let mut b = builder::Builder::new();
        let x0 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
        b.row(
            term::Terms::new([(x0, term::Coefficient::new(1).unwrap())]).unwrap(),
            row::Range::AtMost(5),
        )
        .unwrap();
        let (b, _) = b
            .objective(term::Terms::new([(x0, term::Coefficient::new(-1).unwrap())]).unwrap())
            .unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let policy = crate::policy::SimplexPolicy::default();
        let mut bs = crate::basis::Basis::new(&scaling, policy);
        let mut counters = crate::counter::Counters::default();
        let mut engine = crate::primal::Primal::new(&scaling, policy);
        engine.core.phase.set_phase_ii();
        assert!(!engine.core.pricing.has_pending_weight_reset());

        // Basis starts Unfactored so verify_primal_scoped refactors (Moved::Refactored != Kept).
        let mut env = crate::primal::RunEnv {
            model: &model,
            scaling: &scaling,
            counters: &mut counters,
            cancel: None,
        };
        let exit = engine
            .verify_and_rebuild_primal(
                &mut bs,
                &mut state,
                &mut env,
                (
                    crate::factor::policy::Reason::PivotMismatch,
                    crate::state::partition::scope::ColumnScope::All,
                ),
            )
            .unwrap();
        assert!(exit.is_none());
        assert!(engine.core.pricing.has_pending_weight_reset());
    }
}
