//! Threaded-`DetClock` solve driver for [`super::ExactLpSession`].

use num_traits::ToPrimitive as _;

use milp_core::{clock, scale as core_scale};
use milp_exact::number;
use milp_simplex::{
    bound as simplex_bound, cert as simplex_cert, model as simplex_model, policy as simplex_policy,
    session as simplex_session, solve as simplex_solve,
};

use crate::dyadic;
use crate::outcome;
use crate::polish;
use crate::presolve;
use crate::recession;
use crate::reconstruct;
use crate::verify;

impl super::ExactLpSession {
    pub(super) fn solve_inner(
        &mut self,
        opts: &crate::LpOptions,
        work_clock: &mut clock::DetClock,
    ) -> Result<crate::LpSolution, crate::LpError> {
        let cancel = opts.cancel.as_ref();
        let call_start_sub = work_clock.spent_sub_ticks();
        let solve_cap = opts
            .work_limit
            .map(clock::DetClock::work_units_to_sub_ticks)
            .unwrap_or(u64::MAX);
        let mut frame = work_clock.push_stop_frame_sub_ticks(solve_cap);
        let clk = frame.clock_mut();

        let method = opts.method.to_simplex();
        let scaling = opts.scaling.to_simplex();
        let seed = match opts.seed {
            0 => self.policy.perturbation.seed,
            seed => seed,
        };
        self.session
            .apply_config(method, scaling, seed)
            .map_err(crate::map_simplex_snapshot_err)?;
        self.policy.dispatch.method = method;
        self.policy.scaling.mode = scaling;
        self.policy.perturbation.seed = seed;
        let execution = self.nested_execution();
        self.session.set_execution(execution.clone());

        if clock::CancelToken::any_cancelled(cancel) {
            self.record_elapsed(clk, call_start_sub);
            return Ok(crate::LpSolution::unsolved_with_stop(
                crate::StopReason::Cancelled,
                None,
                self.pivots(),
                self.work_units(),
            ));
        }
        if opts.work_limit == Some(0) {
            self.record_elapsed(clk, call_start_sub);
            return Ok(crate::LpSolution::unsolved_with_stop(
                crate::StopReason::WorkLimit,
                None,
                self.pivots(),
                self.work_units(),
            ));
        }

        let clean_for_presolve = match opts.presolve {
            crate::LpPresolve::Off => false,
            crate::LpPresolve::Auto => {
                self.phase == super::SessionPhase::Clean
                    && self.trail.is_empty()
                    && self.pivots_offset == 0
                    && self.session.counters().pivots == 0
                    && opts.cutoff.is_none()
            }
            crate::LpPresolve::Force => opts.cutoff.is_none() && self.trail.is_empty(),
        };

        if clean_for_presolve {
            let input = presolve::PresolveInput {
                model: self.session.model(),
                policy: self.policy,
                execution: &execution,
                prime_bounds: self.model.prime_bounds(),
                rows: self.model.rows(),
                objective: self.model.objective(),
                col_scales: self.model.col_scales(),
            };
            match presolve::try_solve_presolved(
                &input,
                opts,
                cancel,
                clk,
                call_start_sub,
                self.pivots(),
            )? {
                presolve::PresolvedRun::Done {
                    solution,
                    extra_pivots,
                } => {
                    self.phase = super::SessionPhase::Modified;
                    self.pivots_offset = self.pivots_offset.saturating_add(extra_pivots);
                    self.record_elapsed(clk, call_start_sub);
                    let mut final_sol = *solution;
                    final_sol.set_work_units(self.work_units());
                    return Ok(final_sol);
                }
                presolve::PresolvedRun::Fallback { extra_pivots } => {
                    self.pivots_offset = self.pivots_offset.saturating_add(extra_pivots);
                }
            }
        }

        self.phase = super::SessionPhase::Modified;
        let mut call_budget = CallBudget::from_options(opts);
        call_budget.record_work(clk.spent_sub_ticks().saturating_sub(call_start_sub));
        let Some(budget) = call_budget.remaining_budget() else {
            self.record_elapsed(clk, call_start_sub);
            return Ok(crate::LpSolution::unsolved_with_stop(
                crate::StopReason::WorkLimit,
                None,
                self.pivots(),
                self.work_units(),
            ));
        };

        let mut req = simplex_solve::Request::new(budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        if let Some(ref cutoff) = opts.cutoff {
            let scaled = self.model.objective().rescale.scale(cutoff);
            let cutoff_i64 = scaled.ceil_bigint().to_i64();
            req = req.with_cutoff(cutoff_i64);
        }

        let pivots_before = self.session.counters().pivots;
        let anchor = self.session.mark();
        let step_start = clk.spent_sub_ticks();
        let outcome_raw = self
            .session
            .solve_with_clock(req, cancel, clk)
            .map_err(crate::map_simplex_solve_err)?;
        call_budget.record_work(clk.spent_sub_ticks().saturating_sub(step_start));

        let post = match outcome_raw {
            simplex_solve::Outcome::Optimal(view) => {
                let vertex_confirmation = view.vertex_confirmation();
                // A verified basis proves the exact optimum, so its safe bound is only worth
                // evaluating once verification has failed.
                let standing = view
                    .defer(anchor)
                    .map_err(crate::map_simplex_invariant_err)?;
                let has_steered_side = self
                    .model
                    .prime_bounds()
                    .iter()
                    .any(|&(lo, hi)| lo.is_none() || hi.is_none())
                    || view.row_ray_candidates().next().is_some();
                let mut recession_stop = None;
                let candidate_ray = if has_steered_side {
                    let mirror = self.model.as_view();
                    let ray_start = clk.spent_sub_ticks();
                    let direct_ray = recession::extract_unbounded_ray_mirror(&mirror, &view)?;
                    let needs_recession = direct_ray.is_none() && recession::rests_outward(&view);
                    let solve_pivots = self.session.counters().pivots.saturating_sub(pivots_before);
                    call_budget.record_pivots(solve_pivots);
                    let ray = match direct_ray {
                        Some(ray) => Some(ray),
                        None if needs_recession => match call_budget.remaining_budget() {
                            Some(ray_b) => {
                                let (verdict, rec_pivots) = recession::settle_with_pivots(
                                    &mirror,
                                    (self.policy, &execution),
                                    ray_b,
                                    cancel,
                                    clk,
                                )
                                .map_err(crate::map_engine_invariant_err)?;
                                self.pivots_offset = self.pivots_offset.saturating_add(rec_pivots);
                                call_budget.record_pivots(rec_pivots);
                                match verdict {
                                    recession::RecessionVerdict::Ray(ray) => Some(ray),
                                    recession::RecessionVerdict::Bounded => None,
                                    recession::RecessionVerdict::Undecided { reason } => {
                                        if matches!(
                                            reason,
                                            crate::StopReason::Cancelled
                                                | crate::StopReason::WorkLimit
                                        ) {
                                            recession_stop = Some(reason);
                                        }
                                        None
                                    }
                                }
                            }
                            None => None,
                        },
                        None => None,
                    };
                    call_budget.record_work(clk.spent_sub_ticks().saturating_sub(ray_start));
                    ray
                } else {
                    let solve_pivots = self.session.counters().pivots.saturating_sub(pivots_before);
                    call_budget.record_pivots(solve_pivots);
                    None
                };
                if let Some(reason) = recession_stop {
                    self.record_elapsed(clk, call_start_sub);
                    let safe_dual_bound = standing_bound(
                        &mut self.session,
                        &standing,
                        &self.model.objective().rescale,
                    )?;
                    return Ok(crate::LpSolution::unsolved_with_stop(
                        reason,
                        safe_dual_bound,
                        self.pivots(),
                        self.work_units(),
                    ));
                }
                if let Some(ray) = candidate_ray {
                    let costs_min = self.model.costs_min_vec();
                    let target = reconstruct::VerifyTarget {
                        prime_bounds: self.model.prime_bounds(),
                        rows: self.model.rows(),
                        col_ids: self.model.col_ids(),
                        row_ids: self.model.row_ids(),
                        costs_min: &costs_min,
                        need_duals: verify::NeedDuals::ScaledOnly,
                    };
                    let init_snap = self.session.basis(simplex_session::snapshot::Weights::Drop);
                    let confirmed_primal = vertex_confirmation
                        == simplex_solve::solution::VertexConfirmation::Confirmed
                        && reconstruct::reconstruct_basis_deferred(
                            &target,
                            &self.session,
                            &init_snap,
                            cancel,
                        )
                        .is_some();
                    if confirmed_primal {
                        PostOptimal::Unbounded(ray)
                    } else {
                        PostOptimal::Surrogate(ray)
                    }
                } else {
                    PostOptimal::Finish(Box::new(standing))
                }
            }
            simplex_solve::Outcome::Infeasible(farkas) => {
                self.record_elapsed(clk, call_start_sub);
                return Ok(self.infeasible_solution(&farkas, self.work_units()));
            }
            simplex_solve::Outcome::Cutoff(safe) => {
                self.record_elapsed(clk, call_start_sub);
                let bound = self
                    .model
                    .objective()
                    .rescale
                    .unscale(&number::Rational::from_value(safe.value()))
                    .map_err(|_| crate::LpError::Overflow)?;
                return Ok(crate::LpSolution::new(
                    crate::Status::Cutoff,
                    Some(crate::StopReason::Completed),
                    outcome::LpSolutionParts {
                        safe_dual_bound: Some(bound),
                        pivots: self.pivots(),
                        work_units: self.work_units(),
                        ..Default::default()
                    },
                ));
            }
            simplex_solve::Outcome::Unsolved(unsolved) => {
                let solve_pivots = self.session.counters().pivots.saturating_sub(pivots_before);
                call_budget.record_pivots(solve_pivots);
                let stop_reason = match unsolved.cause {
                    simplex_solve::Cause::Budget => crate::StopReason::WorkLimit,
                    simplex_solve::Cause::Cancelled => crate::StopReason::Cancelled,
                    _ => crate::StopReason::Aborted,
                };
                if stop_reason == crate::StopReason::Aborted
                    && self
                        .model
                        .prime_bounds()
                        .iter()
                        .any(|&(lo, hi)| lo.is_none() || hi.is_none())
                    && let Some(ray_b) = call_budget.remaining_budget()
                {
                    let mirror = self.model.as_view();
                    let ray_start = clk.spent_sub_ticks();
                    let (ray, rec_pivots) =
                        recession::ray(&mirror, (self.policy, &execution), ray_b, cancel, clk)
                            .map_err(crate::map_engine_invariant_err)?;
                    self.pivots_offset = self.pivots_offset.saturating_add(rec_pivots);
                    call_budget.record_pivots(rec_pivots);
                    call_budget.record_work(clk.spent_sub_ticks().saturating_sub(ray_start));
                    if let Some(ray) = ray {
                        let sol = self.settle_surrogate_ray(ray, call_budget, cancel, clk)?;
                        self.record_elapsed(clk, call_start_sub);
                        let mut out = sol;
                        out.set_work_units(self.work_units());
                        return Ok(out);
                    }
                }
                self.record_elapsed(clk, call_start_sub);
                let bound = unsolved
                    .bound
                    .map(|s| {
                        self.model
                            .objective()
                            .rescale
                            .unscale(&number::Rational::from_value(s.value()))
                    })
                    .transpose()
                    .map_err(|_| crate::LpError::Overflow)?;
                return Ok(crate::LpSolution::unsolved_with_stop(
                    stop_reason,
                    bound,
                    self.pivots(),
                    self.work_units(),
                ));
            }
            _ => {
                self.record_elapsed(clk, call_start_sub);
                return Ok(crate::LpSolution::unsolved_with_stop(
                    crate::StopReason::Aborted,
                    None,
                    self.pivots(),
                    self.work_units(),
                ));
            }
        };

        let mut sol = match post {
            PostOptimal::Unbounded(ray) => self.unbounded_solution(ray),
            PostOptimal::Surrogate(ray) => {
                self.settle_surrogate_ray(ray, call_budget, cancel, clk)?
            }
            PostOptimal::Finish(standing) => {
                let need_duals = match opts.duals {
                    crate::LpDuals::Report => verify::NeedDuals::Yes,
                    crate::LpDuals::Skip => verify::NeedDuals::ScaledOnly,
                };
                self.finish_optimal(call_budget, &standing, need_duals, cancel, clk)?
            }
        };
        self.record_elapsed(clk, call_start_sub);
        sol.set_work_units(self.work_units());
        Ok(sol)
    }

    fn record_elapsed(&mut self, clk: &clock::DetClock, call_start_sub: u64) {
        let elapsed = clk.spent_sub_ticks().saturating_sub(call_start_sub);
        self.work_sub_ticks = self.work_sub_ticks.saturating_add(elapsed);
    }

    pub(super) fn finish_optimal(
        &mut self,
        call_budget: CallBudget,
        standing: &simplex_bound::deferred::Deferred,
        need_duals: verify::NeedDuals,
        cancel: Option<&clock::CancelToken>,
        clk: &mut clock::DetClock,
    ) -> Result<crate::LpSolution, crate::LpError> {
        let costs_min = self.model.costs_min_vec();
        let mirror = self.model.as_view();
        let polish_ctx = polish::PolishContext {
            target: reconstruct::VerifyTarget {
                prime_bounds: self.model.prime_bounds(),
                rows: self.model.rows(),
                col_ids: self.model.col_ids(),
                row_ids: self.model.row_ids(),
                costs_min: &costs_min,
                need_duals,
            },
            mirror: Some(&mirror),
            budget: Some(
                call_budget
                    .remaining_budget()
                    .unwrap_or(polish::ZERO_BUDGET),
            ),
        };
        let (verified, fallback_safe_bound) =
            match polish::verify_optimal(&polish_ctx.target, &self.session, cancel) {
                Some(verified) => (verified, None),
                None => {
                    // Polishing moves the engine off the optimum this bound belongs to.
                    let bound = standing_bound(
                        &mut self.session,
                        standing,
                        &self.model.objective().rescale,
                    )?;
                    let polished =
                        polish::polish_optimal(&polish_ctx, &mut self.session, cancel, clk)?;
                    (polished, bound)
                }
            };
        let (reconstructed, basis_snap) = match verified {
            polish::VerifiedBasis::Unbounded { ray } => return Ok(self.unbounded_solution(ray)),
            polish::VerifiedBasis::Unsolved { reason } => {
                return Ok(crate::LpSolution::unsolved_with_stop(
                    reason,
                    fallback_safe_bound,
                    self.pivots(),
                    self.work_units(),
                ));
            }
            polish::VerifiedBasis::Optimal {
                reconstructed,
                basis_snap,
                ..
            } => (reconstructed, basis_snap),
        };

        let parts = verify::unscale::unscale_and_reduce_basis(
            reconstructed.primal,
            reconstructed.duals,
            self.model.objective().sense,
            &self.model.objective().rescale,
            self.model.rows(),
            self.model.col_scales(),
        )?;
        let safe_dual = Some(parts.objective.clone());

        let mut basis = Vec::with_capacity(self.model.num_vars());
        for &sid in self.model.col_ids() {
            let st = basis_snap
                .status(sid)
                .map(crate::BasisStatus::from_simplex)
                .ok_or_else(|| crate::LpError::Simplex {
                    detail: "basis snapshot missing structural column status".to_owned(),
                })?;
            basis.push(st);
        }

        Ok(crate::LpSolution::new(
            crate::Status::Optimal,
            Some(crate::StopReason::Completed),
            outcome::LpSolutionParts {
                objective: Some(parts.objective),
                safe_dual_bound: safe_dual,
                primals: parts.primals,
                duals: parts.duals,
                reduced_costs: parts.reduced_costs,
                basis,
                pivots: self.pivots(),
                work_units: self.work_units(),
                ..Default::default()
            },
        ))
    }

    pub(super) fn unbounded_solution(&self, ray: crate::LpRay) -> crate::LpSolution {
        crate::LpSolution::new(
            crate::Status::Unbounded,
            Some(crate::StopReason::Completed),
            outcome::LpSolutionParts {
                ray: Some(ray),
                pivots: self.pivots(),
                work_units: self.work_units(),
                ..Default::default()
            },
        )
    }

    pub(super) fn infeasible_solution(
        &self,
        farkas: &simplex_cert::Farkas,
        work_units: u64,
    ) -> crate::LpSolution {
        self.infeasible_solution_with_row_ids(farkas, self.model.row_ids(), work_units)
    }

    pub(super) fn infeasible_solution_with_row_ids(
        &self,
        farkas: &simplex_cert::Farkas,
        row_ids: &[Option<simplex_model::row::Id>],
        work_units: u64,
    ) -> crate::LpSolution {
        let (raw_mults, margin) = dyadic::multiplier_to_rational(farkas);
        let mut unscaled_mults = Vec::with_capacity(raw_mults.len());
        for (srow, mult) in raw_mults {
            if mult.is_zero() {
                continue;
            }
            if let Some(row_slot) = row_ids.iter().position(|opt| *opt == Some(srow))
                && let Ok(row_u32) = u32::try_from(row_slot)
                && let Some(row) = self.model.rows().get(row_slot)
            {
                unscaled_mults.push((crate::Row::from_slot(row_u32), mult * &row.scale));
            }
        }
        unscaled_mults.sort_by_key(|(r, _)| *r);
        crate::LpSolution::new(
            crate::Status::Infeasible,
            Some(crate::StopReason::Completed),
            outcome::LpSolutionParts {
                farkas: Some(crate::FarkasProof::new(unscaled_mults, margin)),
                pivots: self.pivots(),
                work_units,
                ..Default::default()
            },
        )
    }
}

enum PostOptimal {
    Unbounded(crate::LpRay),
    Surrogate(crate::LpRay),
    Finish(Box<simplex_bound::deferred::Deferred>),
}

// The exact safe bound of the optimum `standing` was captured at, in original objective units.
fn standing_bound(
    session: &mut simplex_session::Session,
    standing: &simplex_bound::deferred::Deferred,
    rescale: &core_scale::ObjectiveRescale,
) -> Result<Option<number::Rational>, crate::LpError> {
    session
        .evaluate_deferred(standing)
        .map_err(crate::map_simplex_solve_err)?
        .map(|safe| rescale.unscale(&number::Rational::from_value(safe.value())))
        .transpose()
        .map_err(|_| crate::LpError::Overflow)
}

#[derive(Clone, Copy)]
pub(super) struct CallBudget {
    work_cap_sub: Option<u64>,
    pivot_cap: Option<u64>,
    work_used_sub: u64,
    pivots_used: u64,
}

impl CallBudget {
    pub(super) fn from_options(opts: &crate::LpOptions) -> Self {
        Self {
            work_cap_sub: opts
                .work_limit
                .map(clock::DetClock::work_units_to_sub_ticks),
            pivot_cap: opts.pivot_limit.map(u64::from),
            work_used_sub: 0,
            pivots_used: 0,
        }
    }

    pub(super) fn record_work(&mut self, sub_ticks: u64) {
        self.work_used_sub = self.work_used_sub.saturating_add(sub_ticks);
    }

    pub(super) fn record_pivots(&mut self, pivots: u64) {
        self.pivots_used = self.pivots_used.saturating_add(pivots);
    }

    pub(super) fn remaining_budget(&self) -> Option<simplex_solve::Budget> {
        let pivots = match self.pivot_cap {
            Some(cap) => {
                let left = cap.saturating_sub(self.pivots_used);
                if left == 0 {
                    return None;
                }
                u32::try_from(left).unwrap_or(u32::MAX)
            }
            None => u32::MAX,
        };
        let mut budget = simplex_solve::Budget::new(simplex_solve::Pivots::new(pivots));
        if let Some(cap) = self.work_cap_sub {
            let left = cap.saturating_sub(self.work_used_sub);
            if left == 0 {
                return None;
            }
            budget = budget.with_work(clock::QuantizedCap::from_sub_ticks(left));
        }

        Some(budget)
    }
}
