//! Threaded-`DetClock` solve driver for [`super::ExactLpSession`].

use num_traits::ToPrimitive as _;

use milp_core::{clock, exec, invariant, scale as core_scale};
use milp_exact::number;
use milp_simplex::{
    bound as simplex_bound, policy as simplex_policy, session as simplex_session,
    solve as simplex_solve,
};

use super::model;
use crate::outcome;
use crate::polish;
use crate::presolve;
use crate::recession;
use crate::reconstruct;
use crate::verify;

/// Limits, clock origin, and engine wiring of one solve call.
struct Call<'a> {
    cancel: Option<&'a clock::CancelToken>,
    execution: exec::Execution,
    start_sub: u64,
    pivots_before: u64,
    budget: CallBudget,
}

impl super::ExactLpSession {
    pub(super) fn solve_inner(
        &mut self,
        opts: &crate::LpOptions,
        work_clock: &mut clock::DetClock,
    ) -> Result<crate::LpSolution, crate::LpError> {
        let cancel = opts.cancel.as_ref();
        let start_sub = work_clock.spent_sub_ticks();
        let solve_cap = opts
            .work_limit
            .map(clock::DetClock::work_units_to_sub_ticks)
            .unwrap_or(u64::MAX);
        let mut frame = work_clock.push_stop_frame_sub_ticks(solve_cap);
        let clk = frame.clock_mut();

        let execution = self.configure(opts)?;
        if clock::CancelToken::any_cancelled(cancel) {
            self.record_elapsed(clk, start_sub);
            return Ok(self.unsolved(crate::StopReason::Cancelled, None));
        }
        if opts.work_limit == Some(0) {
            self.record_elapsed(clk, start_sub);
            return Ok(self.unsolved(crate::StopReason::WorkLimit, None));
        }
        if self.may_presolve(opts)
            && let Some(sol) = self.solve_presolved(opts, &execution, start_sub, clk)?
        {
            return Ok(sol);
        }

        self.phase = super::SessionPhase::Modified;
        let mut call = Call {
            cancel,
            execution,
            start_sub,
            pivots_before: self.session.counters().pivots,
            budget: CallBudget::from_options(opts),
        };
        call.budget
            .record_work(clk.spent_sub_ticks().saturating_sub(start_sub));
        let Some(budget) = call.budget.remaining_budget() else {
            self.record_elapsed(clk, start_sub);
            return Ok(self.unsolved(crate::StopReason::WorkLimit, None));
        };

        let mut req = simplex_solve::Request::new(budget)
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        if let Some(ref cutoff) = opts.cutoff {
            let scaled = self.model.objective().rescale.scale(cutoff);
            req = req.with_cutoff(scaled.ceil_bigint().to_i64());
        }

        let anchor = self.session.mark();
        let step_start = clk.spent_sub_ticks();
        let outcome = self
            .session
            .solve_with_clock(req, cancel, clk)
            .map_err(crate::map_simplex_solve_err)?;
        call.budget
            .record_work(clk.spent_sub_ticks().saturating_sub(step_start));

        match outcome {
            simplex_solve::Outcome::Optimal(view) => {
                let optimum = Optimum::read(&view, &self.model, anchor)?;
                self.settle_optimum(optimum, call, opts.duals, clk)
            }
            simplex_solve::Outcome::Infeasible(farkas) => {
                self.record_elapsed(clk, start_sub);
                self.infeasible_solution(&farkas, &self.session, self.model.row_ids())
            }
            simplex_solve::Outcome::Cutoff(safe) => {
                self.record_elapsed(clk, start_sub);
                self.cutoff_solution(safe)
            }
            simplex_solve::Outcome::Unsolved(unsolved) => self.settle_unsolved(unsolved, call, clk),
            _ => {
                self.record_elapsed(clk, start_sub);
                Ok(self.unsolved(crate::StopReason::Aborted, None))
            }
        }
    }

    /// Applies the engine options and returns the executor nested solves run on.
    fn configure(&mut self, opts: &crate::LpOptions) -> Result<exec::Execution, crate::LpError> {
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
        Ok(execution)
    }

    fn may_presolve(&self, opts: &crate::LpOptions) -> bool {
        match opts.presolve {
            crate::LpPresolve::Off => false,
            crate::LpPresolve::Auto => {
                self.phase == super::SessionPhase::Clean
                    && self.trail.is_empty()
                    && self.pivots_offset == 0
                    && self.session.counters().pivots == 0
                    && opts.cutoff.is_none()
            }
            crate::LpPresolve::Force => opts.cutoff.is_none() && self.trail.is_empty(),
        }
    }

    /// Solves the presolved LP, or returns `None` when the original must be solved directly.
    fn solve_presolved(
        &mut self,
        opts: &crate::LpOptions,
        execution: &exec::Execution,
        start_sub: u64,
        clk: &mut clock::DetClock,
    ) -> Result<Option<crate::LpSolution>, crate::LpError> {
        let input = presolve::PresolveInput {
            model: self.session.model(),
            policy: self.policy,
            execution,
            prime_bounds: self.model.prime_bounds(),
            rows: self.model.rows(),
            objective: self.model.objective(),
            col_scales: self.model.col_scales(),
        };
        let run = presolve::try_solve_presolved(
            &input,
            opts,
            opts.cancel.as_ref(),
            clk,
            start_sub,
            self.pivots(),
        )?;
        match run {
            presolve::PresolvedRun::Done {
                solution,
                extra_pivots,
            } => {
                self.phase = super::SessionPhase::Modified;
                self.pivots_offset = self.pivots_offset.saturating_add(extra_pivots);
                Ok(Some(self.finished(*solution, start_sub, clk)))
            }
            presolve::PresolvedRun::Fallback { extra_pivots } => {
                self.pivots_offset = self.pivots_offset.saturating_add(extra_pivots);
                Ok(None)
            }
        }
    }

    /// Turns an engine optimum into a verified solution, ruling out unboundedness first.
    fn settle_optimum(
        &mut self,
        optimum: Optimum,
        mut call: Call<'_>,
        duals: crate::LpDuals,
        clk: &mut clock::DetClock,
    ) -> Result<crate::LpSolution, crate::LpError> {
        call.budget.record_pivots(self.pivots_since(&call));
        let verdict = match optimum.ray {
            Some(ray) => recession::RecessionVerdict::Ray(ray),
            None if optimum.rests_outward => self.settle_recession(&mut call, clk)?,
            None => recession::RecessionVerdict::Bounded,
        };
        let sol = match verdict {
            recession::RecessionVerdict::Undecided {
                reason: reason @ (crate::StopReason::Cancelled | crate::StopReason::WorkLimit),
            } => {
                self.record_elapsed(clk, call.start_sub);
                let bound = standing_bound(
                    &mut self.session,
                    &optimum.standing,
                    &self.model.objective().rescale,
                )?;
                return Ok(self.unsolved(reason, bound));
            }
            recession::RecessionVerdict::Ray(ray) => {
                if optimum.confirmed && self.basis_reconstructs(call.cancel) {
                    self.unbounded_solution(ray)
                } else {
                    self.settle_surrogate_ray(ray, call.budget, call.cancel, clk)?
                }
            }
            recession::RecessionVerdict::Bounded
            | recession::RecessionVerdict::Undecided { .. } => {
                let need_duals = match duals {
                    crate::LpDuals::Report => verify::NeedDuals::Yes,
                    crate::LpDuals::Skip => verify::NeedDuals::ScaledOnly,
                };
                self.finish_optimal(call.budget, &optimum.standing, need_duals, call.cancel, clk)?
            }
        };
        Ok(self.finished(sol, call.start_sub, clk))
    }

    /// Settles the recession LP on what the call has left.
    fn settle_recession(
        &mut self,
        call: &mut Call<'_>,
        clk: &mut clock::DetClock,
    ) -> Result<recession::RecessionVerdict, crate::LpError> {
        let Some(budget) = call.budget.remaining_budget() else {
            return Ok(recession::RecessionVerdict::Undecided {
                reason: crate::StopReason::Aborted,
            });
        };
        let ray_start = clk.spent_sub_ticks();
        let (verdict, pivots) = recession::settle_with_pivots(
            &self.model.as_view(),
            (self.policy, &call.execution),
            budget,
            call.cancel,
            clk,
        )?;
        self.pivots_offset = self.pivots_offset.saturating_add(pivots);
        call.budget.record_pivots(pivots);
        call.budget
            .record_work(clk.spent_sub_ticks().saturating_sub(ray_start));
        Ok(verdict)
    }

    /// Reports a stopped engine, first trying to prove unboundedness when it gave up unprompted.
    fn settle_unsolved(
        &mut self,
        unsolved: simplex_solve::Unsolved,
        mut call: Call<'_>,
        clk: &mut clock::DetClock,
    ) -> Result<crate::LpSolution, crate::LpError> {
        call.budget.record_pivots(self.pivots_since(&call));
        let reason = crate::stop_reason(unsolved.cause);
        if reason == crate::StopReason::Aborted
            && recession::has_open_side(self.model.prime_bounds())
            && let recession::RecessionVerdict::Ray(ray) = self.settle_recession(&mut call, clk)?
        {
            let sol = self.settle_surrogate_ray(ray, call.budget, call.cancel, clk)?;
            return Ok(self.finished(sol, call.start_sub, clk));
        }
        self.record_elapsed(clk, call.start_sub);
        let bound = unsolved
            .bound
            .map(|safe| unscale_safe(safe, &self.model.objective().rescale))
            .transpose()?;
        Ok(self.unsolved(reason, bound))
    }

    /// Whether the engine's current basis verifies exactly.
    fn basis_reconstructs(&self, cancel: Option<&clock::CancelToken>) -> bool {
        let costs_min = self.model.costs_min_vec();
        let target = reconstruct::VerifyTarget {
            prime_bounds: self.model.prime_bounds(),
            rows: self.model.rows(),
            col_ids: self.model.col_ids(),
            row_ids: self.model.row_ids(),
            costs_min: &costs_min,
            need_duals: verify::NeedDuals::ScaledOnly,
        };
        let snap = self.session.basis(simplex_session::snapshot::Weights::Drop);
        reconstruct::reconstruct_basis_deferred(&target, &self.session, &snap, cancel).is_some()
    }

    fn cutoff_solution(
        &self,
        safe: simplex_bound::Safe,
    ) -> Result<crate::LpSolution, crate::LpError> {
        let bound = unscale_safe(safe, &self.model.objective().rescale)?;
        Ok(crate::LpSolution::new(
            crate::Status::Cutoff,
            Some(crate::StopReason::Completed),
            outcome::LpSolutionParts {
                safe_dual_bound: Some(bound),
                pivots: self.pivots(),
                work_units: self.work_units(),
                ..Default::default()
            },
        ))
    }

    pub(super) fn unsolved(
        &self,
        reason: crate::StopReason,
        bound: Option<number::Rational>,
    ) -> crate::LpSolution {
        crate::LpSolution::unsolved_with_stop(reason, bound, self.pivots(), self.work_units())
    }

    /// Closes the call's work account and stamps it on `sol`.
    fn finished(
        &mut self,
        mut sol: crate::LpSolution,
        start_sub: u64,
        clk: &clock::DetClock,
    ) -> crate::LpSolution {
        self.record_elapsed(clk, start_sub);
        sol.set_work_units(self.work_units());
        sol
    }

    fn pivots_since(&self, call: &Call<'_>) -> u64 {
        self.session
            .counters()
            .pivots
            .saturating_sub(call.pivots_before)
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
                return Ok(self.unsolved(reason, fallback_safe_bound));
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
                .ok_or_else(|| invariant::Error::engine(&"solve::column_status"))?;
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
}

/// What an engine optimum shows before its view is released.
struct Optimum {
    /// A verified basis proves the exact optimum, so its safe bound is only worth evaluating once
    /// verification has failed.
    standing: Box<simplex_bound::deferred::Deferred>,
    confirmed: bool,
    ray: Option<crate::LpRay>,
    /// Whether the optimum may still hide a ray that no single edge carries.
    rests_outward: bool,
}

impl Optimum {
    fn read(
        view: &simplex_solve::solution::View<'_>,
        model: &model::SessionModel,
        anchor: simplex_session::trail::Mark,
    ) -> Result<Self, crate::LpError> {
        let standing = view
            .defer(anchor)
            .map_err(crate::map_simplex_invariant_err)?;
        let steered = recession::has_open_side(model.prime_bounds())
            || view.row_ray_candidates().next().is_some();
        let ray = if steered {
            recession::extract_unbounded_ray_mirror(&model.as_view(), view)?
        } else {
            None
        };
        Ok(Self {
            standing: Box::new(standing),
            confirmed: view.vertex_confirmation()
                == simplex_solve::solution::VertexConfirmation::Confirmed,
            rests_outward: steered && ray.is_none() && recession::rests_outward(view),
            ray,
        })
    }
}

fn unscale_safe(
    safe: simplex_bound::Safe,
    rescale: &core_scale::ObjectiveRescale,
) -> Result<number::Rational, crate::LpError> {
    rescale
        .unscale(&number::Rational::from_value(safe.value()))
        .map_err(|_| crate::LpError::Overflow)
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
        .map(|safe| unscale_safe(safe, rescale))
        .transpose()
}

#[derive(Clone, Copy)]
pub(crate) struct CallBudget {
    work_cap_sub: Option<u64>,
    pivot_cap: Option<u64>,
    work_used_sub: u64,
    pivots_used: u64,
}

impl CallBudget {
    pub(crate) fn from_options(opts: &crate::LpOptions) -> Self {
        Self {
            work_cap_sub: opts
                .work_limit
                .map(clock::DetClock::work_units_to_sub_ticks),
            pivot_cap: opts.pivot_limit.map(u64::from),
            work_used_sub: 0,
            pivots_used: 0,
        }
    }

    pub(crate) fn record_work(&mut self, sub_ticks: u64) {
        self.work_used_sub = self.work_used_sub.saturating_add(sub_ticks);
    }

    pub(crate) fn record_pivots(&mut self, pivots: u64) {
        self.pivots_used = self.pivots_used.saturating_add(pivots);
    }

    pub(crate) fn remaining_budget(&self) -> Option<simplex_solve::Budget> {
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
