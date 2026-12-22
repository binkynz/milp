//! Surrogate zero-cost feasibility settlement and ray-shifted feasibility proofs for
//! [`super::ExactLpSession`].

use num_traits::{Signed as _, Zero as _};

use milp_core::{clock, domain, scale as core_scale};
use milp_exact::number;
use milp_simplex::{
    cert as simplex_cert, policy as simplex_policy, session as simplex_session,
    solve as simplex_solve,
};

use super::model;
use super::solve;
use crate::polish;
use crate::recession;
use crate::reconstruct;
use crate::verify;

impl super::ExactLpSession {
    pub(super) fn settle_surrogate_ray(
        &mut self,
        ray: crate::LpRay,
        mut call_budget: solve::CallBudget,
        cancel: Option<&clock::CancelToken>,
        clk: &mut clock::DetClock,
    ) -> Result<crate::LpSolution, crate::LpError> {
        let Some(budget) = call_budget.remaining_budget() else {
            return Ok(crate::LpSolution::unsolved_with_stop(
                crate::StopReason::WorkLimit,
                None,
                self.pivots(),
                self.work_units(),
            ));
        };
        let zero_obj = crate::MirrorObjective {
            sense: crate::LpSense::Minimize,
            terms: Vec::new(),
            rescale: core_scale::ObjectiveRescale::new(
                self.model.objective().rescale.sense(),
                number::Rational::one(),
                number::Rational::zero(),
            ),
        };
        let (mut feas_sess, feas_col_ids, feas_row_ids) = model::rebuild_simplex_session(
            self.model.prime_bounds(),
            self.model.rows(),
            &zero_obj,
            self.policy,
        )?;
        feas_sess.set_execution(self.nested_execution());
        let req = simplex_solve::Request::new(budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        let step_start = clk.spent_sub_ticks();
        let feas_out = feas_sess
            .solve_with_clock(req, cancel, clk)
            .map_err(crate::map_simplex_solve_err)?;
        call_budget.record_work(clk.spent_sub_ticks().saturating_sub(step_start));

        enum FeasPhase {
            ConfirmedOptimal,
            Infeasible(Box<crate::LpSolution>),
            Stopped(crate::StopReason),
        }
        let mut phase = match feas_out {
            simplex_solve::Outcome::Infeasible(farkas) => FeasPhase::Infeasible(Box::new(
                self.infeasible_solution_with_row_ids(&farkas, &feas_row_ids, self.work_units()),
            )),
            simplex_solve::Outcome::Optimal(feas_view) => {
                if feas_view.vertex_confirmation()
                    == simplex_solve::solution::VertexConfirmation::Confirmed
                {
                    FeasPhase::ConfirmedOptimal
                } else {
                    FeasPhase::Stopped(crate::StopReason::Aborted)
                }
            }
            simplex_solve::Outcome::Unsolved(unsolved) => {
                FeasPhase::Stopped(match unsolved.cause {
                    simplex_solve::Cause::Budget => crate::StopReason::WorkLimit,
                    simplex_solve::Cause::Cancelled => crate::StopReason::Cancelled,
                    _ => crate::StopReason::Aborted,
                })
            }
            _ => FeasPhase::Stopped(crate::StopReason::Aborted),
        };
        let mut feas_pivots = feas_sess.counters().pivots;
        call_budget.record_pivots(feas_pivots);

        if matches!(
            phase,
            FeasPhase::ConfirmedOptimal | FeasPhase::Stopped(crate::StopReason::Aborted)
        ) {
            let costs_min = vec![0_i64; self.model.num_vars()];
            let verify_target = reconstruct::VerifyTarget {
                prime_bounds: self.model.prime_bounds(),
                rows: self.model.rows(),
                col_ids: &feas_col_ids,
                row_ids: &feas_row_ids,
                costs_min: &costs_min,
                need_duals: verify::NeedDuals::ScaledOnly,
            };
            let needs_polish = !matches!(phase, FeasPhase::ConfirmedOptimal) || {
                let snap = feas_sess.basis(simplex_session::snapshot::Weights::Drop);
                reconstruct::reconstruct_basis_deferred(&verify_target, &feas_sess, &snap, cancel)
                    .is_none()
            };
            if needs_polish {
                let polish_start = clk.spent_sub_ticks();
                let res = polish::polish_feasibility_session(
                    &verify_target,
                    &mut feas_sess,
                    cancel,
                    call_budget.remaining_budget().or(Some(polish::ZERO_BUDGET)),
                    clk,
                )?;
                call_budget.record_work(clk.spent_sub_ticks().saturating_sub(polish_start));
                match res {
                    polish::FeasPolishOutcome::Optimal { pivots } => {
                        call_budget.record_pivots(pivots);
                        feas_pivots = feas_pivots.saturating_add(pivots);
                        phase = FeasPhase::ConfirmedOptimal;
                    }
                    polish::FeasPolishOutcome::Infeasible { farkas, pivots } => {
                        call_budget.record_pivots(pivots);
                        feas_pivots = feas_pivots.saturating_add(pivots);
                        phase =
                            FeasPhase::Infeasible(Box::new(self.infeasible_solution_with_row_ids(
                                &farkas,
                                &feas_row_ids,
                                self.work_units(),
                            )));
                    }
                    polish::FeasPolishOutcome::Stopped { reason, pivots } => {
                        call_budget.record_pivots(pivots);
                        feas_pivots = feas_pivots.saturating_add(pivots);
                        phase = FeasPhase::Stopped(reason);
                    }
                }
            }
        }

        self.pivots_offset = self.pivots_offset.saturating_add(feas_pivots);
        match phase {
            FeasPhase::Infeasible(sol) => Ok(*sol),
            FeasPhase::Stopped(crate::StopReason::Aborted) => {
                if let Some(shifted) =
                    self.prove_lp_feasibility_along_ray(&ray, &mut call_budget, cancel, clk)?
                {
                    return Ok(shifted);
                }
                Ok(crate::LpSolution::unsolved_with_stop(
                    crate::StopReason::Aborted,
                    None,
                    self.pivots(),
                    self.work_units(),
                ))
            }
            FeasPhase::Stopped(reason) => Ok(crate::LpSolution::unsolved_with_stop(
                reason,
                None,
                self.pivots(),
                self.work_units(),
            )),
            FeasPhase::ConfirmedOptimal => Ok(self.unbounded_solution(ray)),
        }
    }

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
        let n = self.model.num_vars();
        let mut ray_scaled = Vec::with_capacity(n);
        for (slot, cs) in self.model.col_scales().iter().enumerate() {
            let step = u32::try_from(slot)
                .ok()
                .map_or(0_i128, |idx| ray.step(crate::Var::from_slot(idx)));
            ray_scaled.push(number::Rational::from(step).to_big_rational() * cs.to_big_rational());
        }

        let rel_bounds: Vec<(Option<i64>, Option<i64>)> = self
            .model
            .prime_bounds()
            .iter()
            .zip(&ray_scaled)
            .map(|(&(lo, hi), dr)| if dr.is_zero() { (lo, hi) } else { (None, None) })
            .collect();
        let mut rel_rows = Vec::with_capacity(self.model.num_rows());
        for row in self.model.rows() {
            let Some(range) = row.range else {
                rel_rows.push(row.clone());
                continue;
            };
            let mut act_r = num_rational::BigRational::zero();
            for &(slot, coeff) in &row.terms {
                if coeff != 0
                    && let Some(dr) = ray_scaled.get(slot)
                {
                    act_r += dr * num_bigint::BigInt::from(coeff);
                }
            }
            let (r_lo, r_hi) = range.bounds();
            let next_range = if act_r.is_zero() {
                Some(range)
            } else if act_r.is_positive() {
                r_hi.map(domain::Range::AtMost)
            } else {
                r_lo.map(domain::Range::AtLeast)
            };
            rel_rows.push(crate::MirrorRow {
                terms: row.terms.clone(),
                range: next_range,
                scale: row.scale.clone(),
            });
        }

        let zero_obj = crate::MirrorObjective {
            sense: crate::LpSense::Minimize,
            terms: Vec::new(),
            rescale: core_scale::ObjectiveRescale::new(
                self.model.objective().rescale.sense(),
                number::Rational::one(),
                number::Rational::zero(),
            ),
        };
        let (mut rel_sess, rel_col_ids, rel_row_ids) =
            model::rebuild_simplex_session(&rel_bounds, &rel_rows, &zero_obj, self.policy)?;
        rel_sess.set_execution(self.nested_execution());
        let req = simplex_solve::Request::new(budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        let step_start = clk.spent_sub_ticks();
        let out = rel_sess
            .solve_with_clock(req, cancel, clk)
            .map_err(crate::map_simplex_solve_err)?;
        call_budget.record_work(clk.spent_sub_ticks().saturating_sub(step_start));

        enum RelOutcome {
            Infeasible(simplex_cert::Farkas),
            ConfirmedOptimal,
            Other,
        }
        let rel_res = match out {
            simplex_solve::Outcome::Infeasible(farkas) => RelOutcome::Infeasible(farkas),
            simplex_solve::Outcome::Optimal(view) => {
                if view.vertex_confirmation()
                    == simplex_solve::solution::VertexConfirmation::Confirmed
                {
                    RelOutcome::ConfirmedOptimal
                } else {
                    RelOutcome::Other
                }
            }
            _ => RelOutcome::Other,
        };
        let rel_pivots = rel_sess.counters().pivots;
        call_budget.record_pivots(rel_pivots);
        self.pivots_offset = self.pivots_offset.saturating_add(rel_pivots);

        match rel_res {
            RelOutcome::Infeasible(farkas) => Ok(Some(self.infeasible_solution_with_row_ids(
                &farkas,
                &rel_row_ids,
                self.work_units(),
            ))),
            RelOutcome::ConfirmedOptimal => {
                let costs_min = vec![0_i64; n];
                let target = reconstruct::VerifyTarget {
                    prime_bounds: &rel_bounds,
                    rows: &rel_rows,
                    col_ids: &rel_col_ids,
                    row_ids: &rel_row_ids,
                    costs_min: &costs_min,
                    need_duals: verify::NeedDuals::ScaledOnly,
                };
                let snap = rel_sess.basis(simplex_session::snapshot::Weights::Drop);
                let Some(recon) =
                    reconstruct::reconstruct_basis_deferred(&target, &rel_sess, &snap, cancel)
                else {
                    return Ok(None);
                };
                let base_vals: Vec<num_rational::BigRational> = match recon.primal.into_scaled()? {
                    verify::PrimalCheck::Exact { scaled_primals, .. } => scaled_primals
                        .into_iter()
                        .map(number::Rational::into_big_rational)
                        .collect(),
                    verify::PrimalCheck::Scaled {
                        primal_nums,
                        common_den,
                        ..
                    } => primal_nums
                        .into_iter()
                        .map(|num| num_rational::BigRational::new(num, common_den.clone()))
                        .collect(),
                };
                if recession::shifted_point_feasible(
                    self.model.prime_bounds(),
                    self.model.rows(),
                    &base_vals,
                    &ray_scaled,
                ) {
                    Ok(Some(self.unbounded_solution(ray.clone())))
                } else {
                    Ok(None)
                }
            }
            RelOutcome::Other => Ok(None),
        }
    }
}
