//! Exact `i128` LP presolve, reduced-session solving, and exact `BigInt` postsolve verification.
//!
//! Technique: Andersen and Andersen (1995) exact linear presolve reductions with exact rational
//! postsolve verification and fail-closed direct fallback.

#[cfg(test)]
mod tests;

use std::num::NonZeroU64;
use std::sync::Arc;

use num_traits::{One as _, Signed as _, Zero as _};

use milp_core::{clock, exec, raw, scale as core_scale};
use milp_exact::{integer, number, rational};
use milp_simplex::{
    model as simplex_model, policy as simplex_policy, presolve as simplex_presolve,
    session as simplex_session, solve as simplex_solve,
};

use crate::polish;
use crate::recession;
use crate::reconstruct;
use crate::verify;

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

fn done_run(solution: crate::LpSolution, extra_pivots: u64) -> PresolvedRun {
    PresolvedRun::Done {
        solution: Box::new(solution),
        extra_pivots,
    }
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
    let elapsed_work = |clk: &clock::DetClock| {
        clock::DetClock::sub_ticks_to_work_units(
            clk.spent_sub_ticks().saturating_sub(call_start_sub),
        )
    };
    let mut red_policy = input.policy;
    red_policy.scaling.mode = opts.scaling.to_simplex();
    red_policy.dispatch.method = opts.method.to_simplex();
    if opts.seed != 0 {
        red_policy.perturbation.seed = opts.seed;
    }

    let presolved = match simplex_presolve::presolve_with_clock(
        input.model,
        simplex_presolve::PresolveConfig::default(),
        cancel,
        work_clock,
    ) {
        simplex_presolve::Outcome::Cancelled => {
            let work_units = elapsed_work(work_clock);
            return Ok(done_run(
                crate::LpSolution::unsolved_with_stop(
                    crate::StopReason::Cancelled,
                    None,
                    prior_pivots,
                    work_units,
                ),
                0,
            ));
        }
        simplex_presolve::Outcome::Infeasible => {
            let work_units = elapsed_work(work_clock);
            return Ok(done_run(
                crate::LpSolution::infeasible_without_farkas(prior_pivots, work_units),
                0,
            ));
        }
        simplex_presolve::Outcome::Presolved(p) => p,
        simplex_presolve::Outcome::Fault(fault) => {
            return Err(crate::map_simplex_invariant_err(fault));
        }
        _ => return Ok(PresolvedRun::Fallback { extra_pivots: 0 }),
    };

    let no_size_drop = presolved.model().rows() >= input.model.rows()
        && presolved.model().columns() >= input.model.columns();
    if !presolved.stats().reduced() || (opts.presolve != crate::LpPresolve::Force && no_size_drop) {
        return Ok(PresolvedRun::Fallback { extra_pivots: 0 });
    }

    if presolved.model().columns() == 0 && presolved.model().rows() == 0 {
        let one = num_bigint::BigInt::one();
        let zero = num_bigint::BigInt::zero();
        let Some((scaled_obj, scaled_primals)) =
            postsolve_and_verify(input, presolved.stack(), &[], &zero, &one)
        else {
            return Ok(PresolvedRun::Fallback { extra_pivots: 0 });
        };
        let work_units = elapsed_work(work_clock);
        return Ok(done_run(
            build_presolved_optimal_solution(
                input,
                &scaled_obj,
                &scaled_primals,
                prior_pivots,
                work_units,
            )?,
            0,
        ));
    }

    let Some(reduced) = extract_reduced_view(&presolved) else {
        return Ok(PresolvedRun::Fallback { extra_pivots: 0 });
    };

    let red_model = Arc::new(presolved.model().clone());
    let mut red_sess = simplex_session::Session::new(red_model, red_policy);
    red_sess.set_execution(input.execution.clone());
    let Some(budget) = remaining_presolve_budget(opts, work_clock, call_start_sub) else {
        let used = elapsed_work(work_clock);
        return Ok(done_run(
            crate::LpSolution::unsolved_with_stop(
                crate::StopReason::WorkLimit,
                None,
                prior_pivots,
                used,
            ),
            0,
        ));
    };

    let req = simplex_solve::Request::new(budget)
        .with_bound(simplex_policy::BoundEvaluationPolicy::Asked);
    let outcome_raw = red_sess
        .solve_with_clock(req, cancel, work_clock)
        .map_err(crate::map_simplex_solve_err)?;

    match outcome_raw {
        simplex_solve::Outcome::Infeasible(_) => {
            let red_pivots = red_sess.counters().pivots;
            let work_units = elapsed_work(work_clock);
            Ok(done_run(
                crate::LpSolution::infeasible_without_farkas(
                    prior_pivots.saturating_add(red_pivots),
                    work_units,
                ),
                red_pivots,
            ))
        }
        simplex_solve::Outcome::Unsolved(unsolved) => {
            let red_pivots = red_sess.counters().pivots;
            match unsolved.cause {
                simplex_solve::Cause::Cancelled => {
                    let work_units = elapsed_work(work_clock);
                    Ok(done_run(
                        crate::LpSolution::unsolved_with_stop(
                            crate::StopReason::Cancelled,
                            None,
                            prior_pivots.saturating_add(red_pivots),
                            work_units,
                        ),
                        red_pivots,
                    ))
                }
                simplex_solve::Cause::Budget => {
                    let stop = if opts.work_limit.is_some() || opts.pivot_limit.is_some() {
                        crate::StopReason::WorkLimit
                    } else {
                        crate::StopReason::Aborted
                    };
                    let work_units = elapsed_work(work_clock);
                    Ok(done_run(
                        crate::LpSolution::unsolved_with_stop(
                            stop,
                            None,
                            prior_pivots.saturating_add(red_pivots),
                            work_units,
                        ),
                        red_pivots,
                    ))
                }
                _ => Ok(PresolvedRun::Fallback {
                    extra_pivots: red_pivots,
                }),
            }
        }
        simplex_solve::Outcome::Optimal(view) => {
            let has_free_side = reduced
                .bounds
                .iter()
                .any(|&(lo, hi)| lo.is_none() || hi.is_none());
            if has_free_side && reduced_has_unbounded_indicator(&reduced, &view)? {
                return Ok(PresolvedRun::Fallback {
                    extra_pivots: red_sess.counters().pivots,
                });
            }
            let mut red_pivots = red_sess.counters().pivots;
            let polish_budget = remaining_presolve_budget_after_pivots(
                opts,
                red_pivots,
                work_clock,
                call_start_sub,
            )
            .unwrap_or(polish::ZERO_BUDGET);
            let polish_ctx = polish::PolishContext {
                target: reconstruct::VerifyTarget {
                    prime_bounds: &reduced.bounds,
                    rows: &reduced.rows,
                    col_ids: &reduced.col_ids,
                    row_ids: &reduced.row_ids,
                    costs_min: &reduced.costs,
                    need_duals: verify::NeedDuals::ScaledOnly,
                },
                mirror: None,
                budget: Some(polish_budget),
            };
            let (red_primal_nums, red_obj_num, common_den) = match polish::verify_or_polish_optimal(
                &polish_ctx,
                &mut red_sess,
                cancel,
                work_clock,
            ) {
                Ok(polish::VerifiedBasis::Optimal {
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
                        return Ok(PresolvedRun::Fallback {
                            extra_pivots: red_pivots,
                        });
                    };
                    red_pivots = red_pivots.saturating_add(extra_pivots);
                    (primal_nums, objective_min_num, common_den)
                }
                Ok(polish::VerifiedBasis::Unsolved {
                    reason: reason @ (crate::StopReason::WorkLimit | crate::StopReason::Cancelled),
                }) => {
                    let work_units = elapsed_work(work_clock);
                    return Ok(done_run(
                        crate::LpSolution::unsolved_with_stop(
                            reason,
                            None,
                            prior_pivots.saturating_add(red_pivots),
                            work_units,
                        ),
                        red_pivots,
                    ));
                }
                _ => {
                    return Ok(PresolvedRun::Fallback {
                        extra_pivots: red_pivots,
                    });
                }
            };

            let Some((orig_scaled_obj, orig_scaled_primals)) = postsolve_and_verify(
                input,
                presolved.stack(),
                &red_primal_nums,
                &red_obj_num,
                &common_den,
            ) else {
                return Ok(PresolvedRun::Fallback {
                    extra_pivots: red_pivots,
                });
            };
            let work_units = elapsed_work(work_clock);
            Ok(done_run(
                build_presolved_optimal_solution(
                    input,
                    &orig_scaled_obj,
                    &orig_scaled_primals,
                    prior_pivots.saturating_add(red_pivots),
                    work_units,
                )?,
                red_pivots,
            ))
        }
        _ => Ok(PresolvedRun::Fallback {
            extra_pivots: red_sess.counters().pivots,
        }),
    }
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

fn remaining_presolve_budget(
    opts: &crate::LpOptions,
    work_clock: &clock::DetClock,
    call_start_sub: u64,
) -> Option<simplex_solve::Budget> {
    remaining_presolve_budget_after_pivots(opts, 0, work_clock, call_start_sub)
}

fn remaining_presolve_budget_after_pivots(
    opts: &crate::LpOptions,
    spent_pivots: u64,
    work_clock: &clock::DetClock,
    call_start_sub: u64,
) -> Option<simplex_solve::Budget> {
    let mut budget = match opts.pivot_limit {
        Some(p) => {
            let rem = u64::from(p).saturating_sub(spent_pivots);
            if rem == 0 {
                return None;
            }
            let rem_u32 = u32::try_from(rem).unwrap_or(u32::MAX);
            simplex_solve::Budget::new(simplex_solve::Pivots::new(rem_u32))
        }
        None => simplex_solve::Budget::new(simplex_solve::Pivots::new(u32::MAX)),
    };
    if let Some(work_units) = opts.work_limit {
        let cap = clock::DetClock::work_units_to_sub_ticks(work_units);
        let elapsed = work_clock.spent_sub_ticks().saturating_sub(call_start_sub);
        let remaining = cap.saturating_sub(elapsed);
        if remaining == 0 {
            return None;
        }
        budget = budget.with_work(clock::QuantizedCap::from_sub_ticks(remaining));
    }
    Some(budget)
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

fn build_presolved_optimal_solution(
    input: &PresolveInput<'_>,
    scaled_obj: &number::Rational,
    scaled_primals: &[number::Rational],
    total_pivots: u64,
    work_units: u64,
) -> Result<crate::LpSolution, crate::LpError> {
    let mut unscaled_primals = Vec::with_capacity(scaled_primals.len());
    for (x_s, cs) in scaled_primals.iter().zip(input.col_scales) {
        if cs.as_i128() == Some(1) {
            unscaled_primals.push(x_s.clone());
        } else {
            unscaled_primals.push(x_s.checked_div(cs).ok_or(crate::LpError::Overflow)?);
        }
    }

    let orig_obj = input
        .objective
        .rescale
        .unscale(scaled_obj)
        .map_err(|_| crate::LpError::Overflow)?;
    Ok(crate::LpSolution::optimal_primals_only(
        orig_obj,
        unscaled_primals,
        total_pivots,
        work_units,
    ))
}

fn abs_rem_u64(val: &num_bigint::BigInt, divisor: NonZeroU64) -> u64 {
    let divisor = divisor.get();
    if divisor == 1 {
        return 0;
    }
    let d = u128::from(divisor);
    let mut rem = 0_u128;
    for limb in val.magnitude().iter_u64_digits().rev() {
        rem = ((rem << 64) | u128::from(limb)) % d;
    }
    u64::try_from(rem).unwrap_or(0)
}

fn reduce_quotient(num: num_bigint::BigInt, den: NonZeroU64) -> (num_bigint::BigInt, u64) {
    let den_u64 = den.get();
    let g = integer::gcd_u64(abs_rem_u64(&num, den), den_u64);
    let num_red = if g > 1 { num / g } else { num };
    (num_red, den_u64 / g)
}

/// Uncrushes reduced integer numerators through `stack` and verifies every original bound, row,
/// and objective identity in exact `i128`/`BigInt` arithmetic.
#[must_use]
pub(crate) fn postsolve_and_verify(
    input: &PresolveInput<'_>,
    stack: &simplex_presolve::PostsolveStack,
    red_primal_nums: &[num_bigint::BigInt],
    red_obj_num: &num_bigint::BigInt,
    common_den: &num_bigint::BigInt,
) -> Option<(number::Rational, Vec<number::Rational>)> {
    if !common_den.is_positive() {
        return None;
    }
    let n_orig = stack.orig_columns() as usize;
    if input.prime_bounds.len() != n_orig {
        return None;
    }
    let expected_red = stack.col_map().iter().filter(|m| m.is_some()).count();
    if red_primal_nums.len() != expected_red {
        return None;
    }

    let mut common_den = common_den.clone();
    let mut primals = vec![num_bigint::BigInt::zero(); n_orig];
    for (orig_slot, mapped) in stack.col_map().iter().enumerate() {
        if let Some(red_col) = mapped
            && let Some(val) = red_primal_nums.get(red_col.get() as usize)
            && let Some(dst) = primals.get_mut(orig_slot)
        {
            *dst = val.clone();
        }
    }

    let mut obj_scale = num_bigint::BigInt::one();
    let scaled_i64 = |v: i64, den: &num_bigint::BigInt| -> num_bigint::BigInt {
        if v == 0 {
            num_bigint::BigInt::zero()
        } else {
            num_bigint::BigInt::from(v) * den
        }
    };

    for step in stack.steps().iter().rev() {
        match step {
            simplex_presolve::Reduction::FixedVar { col, value }
            | simplex_presolve::Reduction::ParallelFixed { col, value, .. } => {
                *primals.get_mut(col.get() as usize)? = scaled_i64(*value, &common_den);
            }
            simplex_presolve::Reduction::SubstitutedCol {
                col,
                coeff,
                rhs,
                terms,
                ..
            } => {
                let mut acc = scaled_i64(*rhs, &common_den);
                for &(other, a) in terms {
                    let x_other = primals.get(other.get() as usize)?;
                    if !x_other.is_zero() {
                        acc -= x_other * a.get();
                    }
                }
                *primals.get_mut(col.get() as usize)? = acc * coeff.as_i64();
            }
            simplex_presolve::Reduction::SubstitutedScaledCol {
                col,
                coeff,
                rhs,
                terms,
                ..
            } => {
                let mut acc = scaled_i64(*rhs, &common_den);
                for &(other, a) in terms {
                    let x_other = primals.get(other.get() as usize)?;
                    if !x_other.is_zero() {
                        acc -= x_other * a.get();
                    }
                }
                if *coeff < 0 {
                    acc = -acc;
                }
                let k_u64 = NonZeroU64::new(coeff.unsigned_abs())?;
                let (acc_red, k_red) = reduce_quotient(acc, k_u64);
                let slot = col.get() as usize;
                if k_red > 1 {
                    for p in &mut primals {
                        if !p.is_zero() {
                            *p *= k_red;
                        }
                    }
                    common_den *= k_red;
                    obj_scale *= k_red;
                }
                *primals.get_mut(slot)? = acc_red;
            }
            simplex_presolve::Reduction::ParallelMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
            } => {
                let partner_slot = partner.get() as usize;
                let col_slot = col.get() as usize;
                let sum_val = primals.get(partner_slot)?.clone();
                let col_lo = scaled_i64(col_bounds.lower(), &common_den);
                let part_hi = scaled_i64(partner_bounds.upper(), &common_den);
                let cand = &sum_val - &col_lo;
                let x_partner = if cand <= part_hi { cand } else { part_hi };
                let x_col = &sum_val - &x_partner;
                *primals.get_mut(partner_slot)? = x_partner;
                *primals.get_mut(col_slot)? = x_col;
            }
            simplex_presolve::Reduction::ParallelScaledMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
                scale,
            } => {
                let partner_slot = partner.get() as usize;
                let col_slot = col.get() as usize;
                let sum_val = primals.get(partner_slot)?.clone();
                let k_u64 = scale.get();
                let col_lo = scaled_i64(col_bounds.lower(), &common_den) * k_u64;
                let part_hi = scaled_i64(partner_bounds.upper(), &common_den);
                let cand = &sum_val - &col_lo;
                let x_partner = if cand <= part_hi { cand } else { part_hi };
                let rem = &sum_val - &x_partner;
                let (rem_red, k_red) = reduce_quotient(rem, *scale);
                let partner_val = if k_red > 1 {
                    for p in &mut primals {
                        if !p.is_zero() {
                            *p *= k_red;
                        }
                    }
                    common_den *= k_red;
                    obj_scale *= k_red;
                    x_partner * k_red
                } else {
                    x_partner
                };
                *primals.get_mut(partner_slot)? = partner_val;
                *primals.get_mut(col_slot)? = rem_red;
            }
            simplex_presolve::Reduction::ParallelRowMerged { .. } => {}
            _ => return None,
        }
    }

    if !verify::primal::verify_orig_primals(input.prime_bounds, input.rows, &primals, &common_den) {
        return None;
    }

    let mut orig_obj_num = num_bigint::BigInt::zero();
    for &(c_idx, cost) in &input.objective.terms {
        let val = primals.get(c_idx)?;
        if cost != 0 && !val.is_zero() {
            orig_obj_num += val * cost;
        }
    }
    let expected = red_obj_num * obj_scale * num_bigint::BigInt::from(stack.objective_gcd())
        + num_bigint::BigInt::from(stack.objective_offset()) * &common_den;
    if orig_obj_num != expected {
        return None;
    }

    let mut fixed_gcd = rational::FixedDenomGcd::new(common_den.magnitude());
    let scaled_obj =
        number::Rational::from_bigint_parts_with_fixed_denom(orig_obj_num, false, &mut fixed_gcd)
            .ok()?;
    let scaled_primals = primals
        .into_iter()
        .map(|num| {
            number::Rational::from_bigint_parts_with_fixed_denom(num, false, &mut fixed_gcd).ok()
        })
        .collect::<Option<Vec<_>>>()?;

    Some((scaled_obj, scaled_primals))
}
