//! Exact `i128` LP presolve, the reduced LP stage shared with MIP warm starts, and exact `BigInt`
//! postsolve verification.
//!
//! Technique: Andersen and Andersen (1995) exact linear presolve reductions with exact rational
//! postsolve verification and fail-closed direct fallback.

mod postsolve;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use num_traits::{One as _, Zero as _};

use milp_core::{clock, exec, raw, scale as core_scale};
use milp_exact::number;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{
    model as simplex_model, policy as simplex_policy, presolve as simplex_presolve,
    session as simplex_session, solve as simplex_solve,
};

use crate::polish;
use crate::recession;
use crate::reconstruct;
use crate::session::solve;
use crate::verify;

/// Presolved LP being solved in reduced space, with the stack that maps it back.
pub struct ReducedLp {
    /// Reductions mapping the reduced model back to the original.
    pub stack: simplex_presolve::PostsolveStack,
    /// Simplex session over the reduced model.
    pub session: simplex_session::Session,
}

impl ReducedLp {
    /// Opens an unsolved session over the reduced model of `presolved`.
    #[must_use]
    pub fn new(
        presolved: simplex_presolve::Presolved,
        policy: simplex_policy::SimplexPolicy,
        execution: exec::Execution,
    ) -> Self {
        let (model, stack) = presolved.into_parts();
        let mut session = simplex_session::Session::new(Arc::new(model), policy);
        session.set_execution(execution);
        Self { stack, session }
    }

    /// Uncrushes the session's basis, pricing weights, and any live iterate onto `original`.
    pub fn restore_basis(
        &self,
        original: &simplex_model::Model,
    ) -> Result<simplex_snapshot::Snapshot, simplex_presolve::PostsolveError> {
        let primals = self.session.iterate().map(|iterate| {
            let model = self.session.model();
            (0..model.columns())
                .map(|slot| {
                    model
                        .column_id(slot)
                        .and_then(|col| iterate.value(col))
                        .unwrap_or(0.0)
                })
                .collect::<Vec<_>>()
        });
        let basis = self.session.basis(simplex_snapshot::Weights::Keep);
        self.stack
            .restore_basis(original, &basis, primals.as_deref())
    }

    /// Uncrushes the live iterate into steering primals in original column order, or `None`
    /// without an optimal or budget-stopped iterate.
    #[must_use]
    pub fn uncrush_iterate(&self) -> Option<Vec<f64>> {
        self::postsolve::uncrush_iterate(&self.stack, &self.session.iterate()?)
    }

    /// Uncrushes the barrier's last nearly feasible interior point from a paused race into
    /// steering primals in original column order, or `None` when none is available or valid.
    ///
    /// Steering-only: this point is not a basis vertex and certifies no bound or optimum.
    #[must_use]
    pub fn uncrush_interior_primal(&self) -> Option<Vec<f64>> {
        self::postsolve::uncrush_interior_primal(&self.stack, self.session.best_interior_primal()?)
    }
}

/// Outcome of attempting an exact presolved solve before direct unpresolved fallback.
pub(crate) enum PresolvedRun {
    /// Presolved solve produced a certified terminal [`crate::LpSolution`].
    Done {
        /// Certified solution bundle.
        solution: Box<crate::LpSolution>,
        /// Simplex pivots executed on the reduced LP.
        extra_pivots: u64,
    },
    /// Presolve declined or failed postsolve verification; caller should solve directly.
    Fallback {
        /// Simplex pivots executed before falling back.
        extra_pivots: u64,
    },
}

/// Immutable original scaled model inputs needed to verify postsolved original coordinates.
pub(crate) struct PresolveInput<'a> {
    /// Original scaled simplex model.
    pub model: &'a simplex_model::Model,
    /// Simplex policy applied to the reduced session.
    pub policy: simplex_policy::SimplexPolicy,
    /// Executor the reduced session may race on.
    pub execution: &'a exec::Execution,
    /// Active scaled column bounds.
    pub prime_bounds: &'a [(Option<i64>, Option<i64>)],
    /// Active scaled mirror rows.
    pub rows: &'a [crate::MirrorRow],
    /// Active scaled mirror objective.
    pub objective: &'a crate::MirrorObjective,
    /// Original-to-scaled column scaling multipliers.
    pub col_scales: &'a [number::Rational],
}

/// Accounting shared by every way a presolved attempt can end.
struct Attempt<'a> {
    input: &'a PresolveInput<'a>,
    call_start_sub: u64,
    prior_pivots: u64,
}

impl Attempt<'_> {
    /// Wraps the solution `build` makes from total pivots and work units spent by the call.
    fn done(
        &self,
        red_pivots: u64,
        work_clock: &clock::DetClock,
        build: impl FnOnce(u64, u64) -> crate::LpSolution,
    ) -> PresolvedRun {
        let work_units = clock::DetClock::sub_ticks_to_work_units(
            work_clock
                .spent_sub_ticks()
                .saturating_sub(self.call_start_sub),
        );
        PresolvedRun::Done {
            solution: Box::new(build(
                self.prior_pivots.saturating_add(red_pivots),
                work_units,
            )),
            extra_pivots: red_pivots,
        }
    }

    fn stopped(
        &self,
        reason: crate::StopReason,
        red_pivots: u64,
        work_clock: &clock::DetClock,
    ) -> PresolvedRun {
        self.done(red_pivots, work_clock, |pivots, work| {
            crate::LpSolution::unsolved_with_stop(reason, None, pivots, work)
        })
    }

    /// Settles a verified reduced optimum, falling back when postsolve rejects it.
    fn optimal(
        &self,
        stack: &simplex_presolve::PostsolveStack,
        (primal_nums, obj_num, common_den): (
            &[num_bigint::BigInt],
            &num_bigint::BigInt,
            &num_bigint::BigInt,
        ),
        red_pivots: u64,
        work_clock: &clock::DetClock,
    ) -> Result<PresolvedRun, crate::LpError> {
        let Some((scaled_obj, scaled_primals)) = self::postsolve::postsolve_and_verify(
            self.input,
            stack,
            primal_nums,
            obj_num,
            common_den,
        ) else {
            return Ok(PresolvedRun::Fallback {
                extra_pivots: red_pivots,
            });
        };
        let (obj, primals) = unscale_point(self.input, &scaled_obj, &scaled_primals)?;
        Ok(self.done(red_pivots, work_clock, |pivots, work| {
            crate::LpSolution::optimal_primals_only(obj, primals, pivots, work)
        }))
    }

    /// Verifies the reduced optimum exactly, polishing its basis on what the call has left.
    fn settle_optimum(
        &self,
        view: &ReducedView,
        reduced: &mut ReducedLp,
        red_pivots: u64,
        opts: &crate::LpOptions,
        cancel: Option<&clock::CancelToken>,
        work_clock: &mut clock::DetClock,
    ) -> Result<PresolvedRun, crate::LpError> {
        let fallback = PresolvedRun::Fallback {
            extra_pivots: red_pivots,
        };
        let polish_budget = remaining_presolve_budget_after_pivots(
            opts,
            red_pivots,
            work_clock,
            self.call_start_sub,
        )
        .unwrap_or(polish::ZERO_BUDGET);
        let polish_ctx = polish::PolishContext {
            target: reconstruct::VerifyTarget {
                prime_bounds: &view.bounds,
                rows: &view.rows,
                col_ids: &view.col_ids,
                row_ids: &view.row_ids,
                costs_min: &view.costs,
                need_duals: verify::NeedDuals::ScaledOnly,
            },
            mirror: None,
            budget: Some(polish_budget),
        };
        let polished =
            polish::verify_or_polish_optimal(&polish_ctx, &mut reduced.session, cancel, work_clock);
        match crate::recoverable(polished)? {
            Some(polish::VerifiedBasis::Optimal {
                reconstructed,
                extra_pivots,
                ..
            }) => {
                let verify::PrimalCheck::Scaled {
                    primal_nums,
                    objective_min_num,
                    common_den,
                } = reconstructed.primal.into_scaled()?
                else {
                    return Ok(fallback);
                };
                self.optimal(
                    &reduced.stack,
                    (&primal_nums, &objective_min_num, &common_den),
                    red_pivots.saturating_add(extra_pivots),
                    work_clock,
                )
            }
            Some(polish::VerifiedBasis::Unsolved {
                reason: reason @ (crate::StopReason::WorkLimit | crate::StopReason::Cancelled),
            }) => Ok(self.stopped(reason, red_pivots, work_clock)),
            _ => Ok(fallback),
        }
    }
}

/// Attempts exact `i128` LP presolve, reduced-model solve with tight-tolerance polishing, and
/// exact `BigInt` postsolve verification against all original constraints.
pub(crate) fn try_solve_presolved(
    input: &PresolveInput<'_>,
    opts: &crate::LpOptions,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
    call_start_sub: u64,
    prior_pivots: u64,
) -> Result<PresolvedRun, crate::LpError> {
    let attempt = Attempt {
        input,
        call_start_sub,
        prior_pivots,
    };
    let presolved = match simplex_presolve::presolve_with_clock(
        input.model,
        simplex_presolve::PresolveConfig::default(),
        cancel,
        work_clock,
    ) {
        simplex_presolve::Outcome::Cancelled => {
            return Ok(attempt.stopped(crate::StopReason::Cancelled, 0, work_clock));
        }
        simplex_presolve::Outcome::Infeasible => {
            return Ok(attempt.done(0, work_clock, crate::LpSolution::infeasible_without_farkas));
        }
        simplex_presolve::Outcome::Presolved(p) => p,
        simplex_presolve::Outcome::Fault(fault) => {
            return Err(crate::map_simplex_invariant_err(fault));
        }
        _ => return Ok(PresolvedRun::Fallback { extra_pivots: 0 }),
    };

    let red_model = presolved.model();
    let no_size_drop =
        red_model.rows() >= input.model.rows() && red_model.columns() >= input.model.columns();
    if !presolved.stats().reduced() || (opts.presolve != crate::LpPresolve::Force && no_size_drop) {
        return Ok(PresolvedRun::Fallback { extra_pivots: 0 });
    }

    if red_model.columns() == 0 && red_model.rows() == 0 {
        let zero = num_bigint::BigInt::zero();
        let one = num_bigint::BigInt::one();
        return attempt.optimal(presolved.stack(), (&[], &zero, &one), 0, work_clock);
    }

    let Some(view) = extract_reduced_view(&presolved) else {
        return Ok(PresolvedRun::Fallback { extra_pivots: 0 });
    };

    let mut red_policy = input.policy;
    red_policy.scaling.mode = opts.scaling.to_simplex();
    red_policy.dispatch.method = opts.method.to_simplex();
    if opts.seed != 0 {
        red_policy.perturbation.seed = opts.seed;
    }
    let mut reduced = ReducedLp::new(*presolved, red_policy, input.execution.clone());
    let Some(budget) = remaining_presolve_budget_after_pivots(opts, 0, work_clock, call_start_sub)
    else {
        return Ok(attempt.stopped(crate::StopReason::WorkLimit, 0, work_clock));
    };

    let end = solve_reduced(&view, &mut reduced, budget, opts, cancel, work_clock)?;
    let red_pivots = reduced.session.counters().pivots;
    match end {
        ReducedEnd::Optimal => {
            attempt.settle_optimum(&view, &mut reduced, red_pivots, opts, cancel, work_clock)
        }
        ReducedEnd::Infeasible => Ok(attempt.done(
            red_pivots,
            work_clock,
            crate::LpSolution::infeasible_without_farkas,
        )),
        ReducedEnd::Stopped(reason) => Ok(attempt.stopped(reason, red_pivots, work_clock)),
        ReducedEnd::Undecided => Ok(PresolvedRun::Fallback {
            extra_pivots: red_pivots,
        }),
    }
}

/// How the engine left the reduced LP.
enum ReducedEnd {
    /// Optimal without a sign of unboundedness; still to be verified exactly.
    Optimal,
    Infeasible,
    Stopped(crate::StopReason),
    Undecided,
}

fn solve_reduced(
    view: &ReducedView,
    reduced: &mut ReducedLp,
    budget: simplex_solve::Budget,
    opts: &crate::LpOptions,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
) -> Result<ReducedEnd, crate::LpError> {
    let req = simplex_solve::Request::new(budget)
        .with_bound(simplex_policy::BoundEvaluationPolicy::Asked);
    let outcome = reduced
        .session
        .solve_with_clock(req, cancel, work_clock)
        .map_err(crate::map_simplex_solve_err)?;
    Ok(match outcome {
        simplex_solve::Outcome::Optimal(optimum) => {
            if recession::has_open_side(&view.bounds)
                && reduced_has_unbounded_indicator(view, &optimum)?
            {
                ReducedEnd::Undecided
            } else {
                ReducedEnd::Optimal
            }
        }
        simplex_solve::Outcome::Infeasible(_) => ReducedEnd::Infeasible,
        simplex_solve::Outcome::Unsolved(unsolved) => match unsolved.cause {
            simplex_solve::Cause::Cancelled => ReducedEnd::Stopped(crate::StopReason::Cancelled),
            simplex_solve::Cause::Budget
                if opts.work_limit.is_some() || opts.pivot_limit.is_some() =>
            {
                ReducedEnd::Stopped(crate::StopReason::WorkLimit)
            }
            simplex_solve::Cause::Budget => ReducedEnd::Stopped(crate::StopReason::Aborted),
            _ => ReducedEnd::Undecided,
        },
        _ => ReducedEnd::Undecided,
    })
}

struct ReducedView {
    bounds: Vec<(Option<i64>, Option<i64>)>,
    col_ids: Vec<simplex_model::column::Id>,
    costs: Vec<i64>,
    rows: Vec<crate::MirrorRow>,
    row_ids: Vec<Option<simplex_model::row::Id>>,
}

fn extract_reduced_view(presolved: &simplex_presolve::Presolved) -> Option<ReducedView> {
    let mut bounds = Vec::with_capacity(presolved.reduced_columns().len());
    let mut col_ids = Vec::with_capacity(presolved.reduced_columns().len());
    let mut costs = Vec::with_capacity(presolved.reduced_columns().len());
    for (slot, col) in presolved.reduced_columns().iter().enumerate() {
        if col.id.get() as usize != slot {
            return None;
        }
        let lo = (!col.steering.lower.is_steering()).then_some(col.bounds.lower());
        let hi = (!col.steering.upper.is_steering()).then_some(col.bounds.upper());
        bounds.push((lo, hi));
        col_ids.push(col.id);
        costs.push(col.cost.map_or(0, simplex_model::term::Coefficient::get));
    }

    let mut rows = Vec::with_capacity(presolved.reduced_rows().len());
    let mut row_ids = Vec::with_capacity(presolved.reduced_rows().len());
    for r in presolved.reduced_rows() {
        let mut terms = Vec::with_capacity(r.terms.len());
        for &(cid, c) in &r.terms {
            terms.push((cid.get() as usize, c.get()));
        }
        rows.push(crate::MirrorRow {
            terms,
            range: Some(r.range),
            scale: number::Rational::one(),
        });
        row_ids.push(Some(r.id));
    }

    Some(ReducedView {
        bounds,
        col_ids,
        costs,
        rows,
        row_ids,
    })
}

fn remaining_presolve_budget_after_pivots(
    opts: &crate::LpOptions,
    spent_pivots: u64,
    work_clock: &clock::DetClock,
    call_start_sub: u64,
) -> Option<simplex_solve::Budget> {
    let mut budget = solve::CallBudget::from_options(opts);
    budget.record_work(work_clock.spent_sub_ticks().saturating_sub(call_start_sub));
    budget.record_pivots(spent_pivots);
    budget.remaining_budget()
}

fn reduced_has_unbounded_indicator(
    reduced: &ReducedView,
    view: &simplex_solve::solution::View<'_>,
) -> Result<bool, crate::LpError> {
    let red_col_scales = vec![number::Rational::one(); reduced.bounds.len()];
    let red_obj_terms: Vec<(usize, i64)> = reduced
        .costs
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, c)| c != 0)
        .collect();
    let red_objective = crate::MirrorObjective {
        sense: crate::LpSense::Minimize,
        terms: red_obj_terms,
        rescale: core_scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            number::Rational::one(),
            number::Rational::zero(),
        ),
    };
    let red_mirror = crate::MirrorView {
        prime_bounds: &reduced.bounds,
        rows: &reduced.rows,
        objective: &red_objective,
        col_scales: &red_col_scales,
        col_ids: &reduced.col_ids,
    };

    Ok(
        recession::extract_unbounded_ray_mirror(&red_mirror, view)?.is_some()
            || recession::rests_outward(view),
    )
}

/// Maps a verified scaled objective and point back to the caller's units.
fn unscale_point(
    input: &PresolveInput<'_>,
    scaled_obj: &number::Rational,
    scaled_primals: &[number::Rational],
) -> Result<(number::Rational, Vec<number::Rational>), crate::LpError> {
    let mut primals = Vec::with_capacity(scaled_primals.len());
    for (x_s, cs) in scaled_primals.iter().zip(input.col_scales) {
        if cs.as_i128() == Some(1) {
            primals.push(x_s.clone());
        } else {
            primals.push(x_s.checked_div(cs).ok_or(crate::LpError::Overflow)?);
        }
    }
    let obj = input
        .objective
        .rescale
        .unscale(scaled_obj)
        .map_err(|_| crate::LpError::Overflow)?;
    Ok((obj, primals))
}
