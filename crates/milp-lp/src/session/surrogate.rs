//! Surrogate zero-cost feasibility settlement and ray-shifted feasibility proofs for
//! [`super::ExactLpSession`].

use num_traits::{Signed as _, Zero as _};

use milp_core::{clock, domain, scale as core_scale};
use milp_exact::number;
use milp_simplex::{
    cert as simplex_cert, model as simplex_model, policy as simplex_policy,
    session as simplex_session, solve as simplex_solve,
};

use super::model;
use super::solve;
use crate::polish;
use crate::recession;
use crate::reconstruct;
use crate::verify;

/// Zero-cost session over one variant of the model's bounds and rows.
struct Feasibility {
    session: simplex_session::Session,
    col_ids: Vec<simplex_model::column::Id>,
    row_ids: Vec<Option<simplex_model::row::Id>>,
}

/// How a zero-cost feasibility solve ended.
enum FeasPhase {
    ConfirmedOptimal,
    Infeasible(simplex_cert::Farkas),
    Stopped(crate::StopReason),
}

impl super::ExactLpSession {
    /// Settles whether the LP is feasible, which `ray` then turns into unboundedness.
    pub(super) fn settle_surrogate_ray(
        &mut self,
        ray: crate::LpRay,
        mut call_budget: solve::CallBudget,
        cancel: Option<&clock::CancelToken>,
        clk: &mut clock::DetClock,
    ) -> Result<crate::LpSolution, crate::LpError> {
        let Some(budget) = call_budget.remaining_budget() else {
            return Ok(self.unsolved(crate::StopReason::WorkLimit, None));
        };
        let (mut feas, mut phase) = self.solve_feasibility(
            (self.model.prime_bounds(), self.model.rows()),
            budget,
            &mut call_budget,
            cancel,
            clk,
        )?;
        let mut feas_pivots = feas.session.counters().pivots;
        if matches!(
            phase,
            FeasPhase::ConfirmedOptimal | FeasPhase::Stopped(crate::StopReason::Aborted)
        ) {
            let (confirmed, pivots) =
                self.confirm_feasibility(&mut feas, phase, &mut call_budget, cancel, clk)?;
            phase = confirmed;
            feas_pivots = feas_pivots.saturating_add(pivots);
        }

        let stop = match phase {
            FeasPhase::Infeasible(farkas) => {
                let sol = self.infeasible_solution(&farkas, &feas.session, &feas.row_ids)?;
                self.pivots_offset = self.pivots_offset.saturating_add(feas_pivots);
                return Ok(sol);
            }
            FeasPhase::ConfirmedOptimal => None,
            FeasPhase::Stopped(reason) => Some(reason),
        };
        self.pivots_offset = self.pivots_offset.saturating_add(feas_pivots);
        let Some(reason) = stop else {
            return Ok(self.unbounded_solution(ray));
        };
        if reason == crate::StopReason::Aborted
            && let Some(shifted) =
                self.prove_lp_feasibility_along_ray(&ray, &mut call_budget, cancel, clk)?
        {
            return Ok(shifted);
        }
        Ok(self.unsolved(reason, None))
    }

    /// Solves `bounds` and `rows` at zero cost, charging the call for its work and pivots.
    fn solve_feasibility(
        &self,
        (bounds, rows): (&[recession::ScaledBounds], &[crate::MirrorRow]),
        budget: simplex_solve::Budget,
        call_budget: &mut solve::CallBudget,
        cancel: Option<&clock::CancelToken>,
        clk: &mut clock::DetClock,
    ) -> Result<(Feasibility, FeasPhase), crate::LpError> {
        let zero_obj = crate::MirrorObjective {
            sense: crate::LpSense::Minimize,
            terms: Vec::new(),
            rescale: core_scale::ObjectiveRescale::new(
                self.model.objective().rescale.sense(),
                number::Rational::one(),
                number::Rational::zero(),
            ),
        };
        let (mut session, col_ids, row_ids) =
            model::rebuild_simplex_session(bounds, rows, &zero_obj, self.policy)?;
        session.set_execution(self.nested_execution());
        let req = simplex_solve::Request::new(budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        let step_start = clk.spent_sub_ticks();
        let outcome = session
            .solve_with_clock(req, cancel, clk)
            .map_err(crate::map_simplex_solve_err)?;
        call_budget.record_work(clk.spent_sub_ticks().saturating_sub(step_start));
        let phase = match outcome {
            simplex_solve::Outcome::Infeasible(farkas) => FeasPhase::Infeasible(farkas),
            simplex_solve::Outcome::Optimal(view)
                if view.vertex_confirmation()
                    == simplex_solve::solution::VertexConfirmation::Confirmed =>
            {
                FeasPhase::ConfirmedOptimal
            }
            simplex_solve::Outcome::Unsolved(unsolved) => {
                FeasPhase::Stopped(crate::stop_reason(unsolved.cause))
            }
            _ => FeasPhase::Stopped(crate::StopReason::Aborted),
        };
        call_budget.record_pivots(session.counters().pivots);
        let feas = Feasibility {
            session,
            col_ids,
            row_ids,
        };
        Ok((feas, phase))
    }

    /// Verifies the feasible basis exactly, polishing it when it does not hold yet, and returns
    /// the pivots that took.
    fn confirm_feasibility(
        &self,
        feas: &mut Feasibility,
        phase: FeasPhase,
        call_budget: &mut solve::CallBudget,
        cancel: Option<&clock::CancelToken>,
        clk: &mut clock::DetClock,
    ) -> Result<(FeasPhase, u64), crate::LpError> {
        let costs_min = vec![0_i64; self.model.num_vars()];
        let target = reconstruct::VerifyTarget {
            prime_bounds: self.model.prime_bounds(),
            rows: self.model.rows(),
            col_ids: &feas.col_ids,
            row_ids: &feas.row_ids,
            costs_min: &costs_min,
            need_duals: verify::NeedDuals::ScaledOnly,
        };
        if matches!(phase, FeasPhase::ConfirmedOptimal) {
            let snap = feas.session.basis(simplex_session::snapshot::Weights::Drop);
            if reconstruct::reconstruct_basis_deferred(&target, &feas.session, &snap, cancel)
                .is_some()
            {
                return Ok((phase, 0));
            }
        }
        let polish_start = clk.spent_sub_ticks();
        let polished = polish::polish_feasibility_session(
            &target,
            &mut feas.session,
            cancel,
            call_budget.remaining_budget().or(Some(polish::ZERO_BUDGET)),
            clk,
        )?;
        call_budget.record_work(clk.spent_sub_ticks().saturating_sub(polish_start));
        let (phase, pivots) = match polished {
            polish::FeasPolishOutcome::Optimal { pivots } => (FeasPhase::ConfirmedOptimal, pivots),
            polish::FeasPolishOutcome::Infeasible { farkas, pivots } => {
                (FeasPhase::Infeasible(farkas), pivots)
            }
            polish::FeasPolishOutcome::Stopped { reason, pivots } => {
                (FeasPhase::Stopped(reason), pivots)
            }
        };
        call_budget.record_pivots(pivots);
        Ok((phase, pivots))
    }

    /// Looks for a feasible point far enough along `ray`, dropping every bound the ray leaves.
    fn prove_lp_feasibility_along_ray(
        &mut self,
        ray: &crate::LpRay,
        call_budget: &mut solve::CallBudget,
        cancel: Option<&clock::CancelToken>,
        clk: &mut clock::DetClock,
    ) -> Result<Option<crate::LpSolution>, crate::LpError> {
        let Some(budget) = call_budget.remaining_budget() else {
            return Ok(None);
        };
        let ray_scaled = self.scaled_steps(ray);
        let (rel_bounds, rel_rows) = self.relax_along(&ray_scaled);
        let (rel, phase) =
            self.solve_feasibility((&rel_bounds, &rel_rows), budget, call_budget, cancel, clk)?;
        self.pivots_offset = self
            .pivots_offset
            .saturating_add(rel.session.counters().pivots);

        match phase {
            FeasPhase::Infeasible(farkas) => {
                return self
                    .infeasible_solution(&farkas, &rel.session, &rel.row_ids)
                    .map(Some);
            }
            FeasPhase::Stopped(_) => return Ok(None),
            FeasPhase::ConfirmedOptimal => {}
        }
        let costs_min = vec![0_i64; self.model.num_vars()];
        let target = reconstruct::VerifyTarget {
            prime_bounds: &rel_bounds,
            rows: &rel_rows,
            col_ids: &rel.col_ids,
            row_ids: &rel.row_ids,
            costs_min: &costs_min,
            need_duals: verify::NeedDuals::ScaledOnly,
        };
        let snap = rel.session.basis(simplex_session::snapshot::Weights::Drop);
        let Some(recon) =
            reconstruct::reconstruct_basis_deferred(&target, &rel.session, &snap, cancel)
        else {
            return Ok(None);
        };
        let (base_vals, _) = recon.primal.into_scaled()?.into_big_rationals();
        let feasible = recession::shifted_point_feasible(
            self.model.prime_bounds(),
            self.model.rows(),
            &base_vals,
            &ray_scaled,
        );
        Ok(feasible.then(|| self.unbounded_solution(ray.clone())))
    }

    /// The step of `ray` in every scaled column.
    fn scaled_steps(&self, ray: &crate::LpRay) -> Vec<num_rational::BigRational> {
        let mut steps = Vec::with_capacity(self.model.num_vars());
        for (slot, cs) in self.model.col_scales().iter().enumerate() {
            let step = u32::try_from(slot)
                .ok()
                .map_or(0_i128, |idx| ray.step(crate::Var::from_slot(idx)));
            steps.push(number::Rational::from(step).to_big_rational() * cs.to_big_rational());
        }
        steps
    }

    /// Frees every column `steps` moves and opens the row side it moves away from.
    fn relax_along(&self, steps: &[num_rational::BigRational]) -> recession::RecessionModel {
        let bounds = self
            .model
            .prime_bounds()
            .iter()
            .zip(steps)
            .map(|(&(lo, hi), dr)| if dr.is_zero() { (lo, hi) } else { (None, None) })
            .collect();
        let mut rows = Vec::with_capacity(self.model.num_rows());
        for row in self.model.rows() {
            let Some(range) = row.range else {
                rows.push(row.clone());
                continue;
            };
            let mut drift = num_rational::BigRational::zero();
            for &(slot, coeff) in &row.terms {
                if coeff != 0
                    && let Some(dr) = steps.get(slot)
                {
                    drift += dr * num_bigint::BigInt::from(coeff);
                }
            }
            let (lo, hi) = range.bounds();
            let relaxed = if drift.is_zero() {
                Some(range)
            } else if drift.is_positive() {
                hi.map(domain::Range::AtMost)
            } else {
                lo.map(domain::Range::AtLeast)
            };
            rows.push(crate::MirrorRow {
                terms: row.terms.clone(),
                range: relaxed,
                scale: row.scale.clone(),
            });
        }
        (bounds, rows)
    }
}
