//! Exact `i128` LP presolve, reduced-model solving, and exact `BigInt` postsolve verification
//! for [`crate::lp::LpSolver`].

// Technique: Andersen and Andersen (1995) exact linear presolve reductions with exact rational
// postsolve verification and fail-closed direct fallback.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Zero as _};

use milp_core::{clock, raw, scale};
use milp_exact::{number, rational as exact_rational};
use milp_simplex::{
    model as simplex_model, policy as simplex_policy, presolve as simplex_presolve,
    session as simplex_session, solve as simplex_solve,
};

use crate::{exact, lp, model, outcome};

/// Outcome of attempting an exact presolved solve before direct unpresolved fallback.
pub(crate) enum PresolvedRun {
    Done {
        solution: Box<lp::LpSolution>,
        extra_pivots: u64,
    },
    Fallback {
        extra_pivots: u64,
    },
}

fn done_run(solution: lp::LpSolution, extra_pivots: u64) -> PresolvedRun {
    PresolvedRun::Done {
        solution: Box::new(solution),
        extra_pivots,
    }
}

/// Immutable original scaled model inputs needed to verify postsolved original coordinates.
pub(crate) struct PresolveInput<'a> {
    pub(crate) model: &'a simplex_model::Model,
    pub(crate) policy: simplex_policy::SimplexPolicy,
    pub(crate) prime_bounds: &'a [(Option<i64>, Option<i64>)],
    pub(crate) rows: &'a [lp::session::MirrorRow],
    pub(crate) objective: &'a lp::session::MirrorObjective,
    pub(crate) col_scales: &'a [number::Rational],
}

/// Attempts exact `i128` LP presolve, dual simplex on the reduced LP with tight-tolerance basis
/// polishing fallback, and exact `BigInt` postsolve verification against all original constraints.
pub(crate) fn try_solve_presolved(
    input: &PresolveInput<'_>,
    opts: &lp::LpOptions,
    cancel: Option<&AtomicBool>,
    work_clock: &mut clock::DetClock,
    prior_pivots: u64,
) -> Result<PresolvedRun, lp::LpError> {
    let presolved = match simplex_presolve::presolve_with_clock(
        input.model,
        simplex_presolve::PresolveConfig::default(),
        cancel,
        work_clock,
    ) {
        simplex_presolve::Outcome::Cancelled => {
            let work_units = clock::DetClock::sub_ticks_to_work_units(work_clock.spent_sub_ticks());
            return Ok(done_run(
                lp::LpSolution::unsolved_with_stop(
                    outcome::StopReason::Cancelled,
                    None,
                    prior_pivots,
                    work_units,
                ),
                0,
            ));
        }
        simplex_presolve::Outcome::Infeasible => {
            let work_units = clock::DetClock::sub_ticks_to_work_units(work_clock.spent_sub_ticks());
            return Ok(done_run(
                lp::LpSolution::infeasible_without_farkas(prior_pivots, work_units),
                0,
            ));
        }
        simplex_presolve::Outcome::Presolved(p) => p,
        _ => return Ok(PresolvedRun::Fallback { extra_pivots: 0 }),
    };

    if !presolved.stats().reduced()
        || (presolved.model().rows() >= input.model.rows()
            && presolved.model().columns() >= input.model.columns())
    {
        return Ok(PresolvedRun::Fallback { extra_pivots: 0 });
    }

    if presolved.model().columns() == 0 && presolved.model().rows() == 0 {
        let Some(scaled_primals) = postsolve_and_verify(input, presolved.stack(), &[], &[]) else {
            return Ok(PresolvedRun::Fallback { extra_pivots: 0 });
        };
        let work_units = clock::DetClock::sub_ticks_to_work_units(work_clock.spent_sub_ticks());
        return Ok(done_run(
            build_presolved_optimal_solution(input, &scaled_primals, prior_pivots, work_units),
            0,
        ));
    }

    let mut red_bounds = Vec::with_capacity(presolved.reduced_columns().len());
    let mut red_col_ids = Vec::with_capacity(presolved.reduced_columns().len());
    let mut red_costs = Vec::with_capacity(presolved.reduced_columns().len());
    for (slot, col) in presolved.reduced_columns().iter().enumerate() {
        if usize::try_from(col.id.get()).ok() != Some(slot) {
            return Ok(PresolvedRun::Fallback { extra_pivots: 0 });
        }
        let lo = (!col.steering.lower.is_steering()).then_some(col.bounds.lower());
        let hi = (!col.steering.upper.is_steering()).then_some(col.bounds.upper());
        red_bounds.push((lo, hi));
        red_col_ids.push(col.id);
        red_costs.push(col.cost.map_or(0, simplex_model::term::Coefficient::get));
    }

    let mut red_rows = Vec::with_capacity(presolved.reduced_rows().len());
    let mut red_row_ids = Vec::with_capacity(presolved.reduced_rows().len());
    for r in presolved.reduced_rows() {
        let mut terms = Vec::with_capacity(r.terms.len());
        for &(cid, c) in &r.terms {
            let Ok(idx) = usize::try_from(cid.get()) else {
                return Ok(PresolvedRun::Fallback { extra_pivots: 0 });
            };
            terms.push((idx, c.get()));
        }
        red_rows.push(lp::session::MirrorRow {
            terms,
            range: Some(r.range),
            scale: number::Rational::one(),
        });
        red_row_ids.push(Some(r.id));
    }

    let red_model = Arc::new(presolved.model().clone());
    let mut red_policy = input.policy;
    red_policy.refactor.trigger = if red_rows.len() > 4_000 {
        simplex_policy::RefactorTrigger::Amortised
    } else {
        simplex_policy::RefactorTrigger::UpdateLimit
    };
    let mut red_sess = simplex_session::Session::new(red_model, red_policy);
    let mut budget = match opts.pivot_limit {
        Some(p) => simplex_solve::Budget::new(simplex_solve::Pivots::new(p)),
        None => simplex_solve::Budget::new(simplex_solve::Pivots::new(u32::MAX)),
    };
    if let Some(work_units) = opts.work_limit {
        let cap = clock::DetClock::work_units_to_sub_ticks(work_units.get());
        let remaining = cap.saturating_sub(work_clock.spent_sub_ticks());
        if remaining == 0 {
            let used = clock::DetClock::sub_ticks_to_work_units(work_clock.spent_sub_ticks());
            return Ok(done_run(
                lp::LpSolution::unsolved_with_stop(
                    outcome::StopReason::WorkLimit,
                    None,
                    prior_pivots,
                    used,
                ),
                0,
            ));
        }
        budget = budget.with_work(clock::QuantizedCap::from_sub_ticks(remaining));
    }

    let req = simplex_solve::Request::new(budget)
        .with_bound(simplex_policy::BoundEvaluationPolicy::Asked);
    let outcome_raw = red_sess
        .solve_with_clock(req, cancel, work_clock)
        .map_err(lp::map_simplex_solve_err)?;

    match outcome_raw {
        simplex_solve::Outcome::Infeasible(_) => {
            let red_pivots = red_sess.counters().pivots;
            let work_units = clock::DetClock::sub_ticks_to_work_units(work_clock.spent_sub_ticks());
            Ok(done_run(
                lp::LpSolution::infeasible_without_farkas(
                    prior_pivots.saturating_add(red_pivots),
                    work_units,
                ),
                red_pivots,
            ))
        }
        simplex_solve::Outcome::Unsolved(unsolved) => {
            let cause = unsolved.cause;
            let red_pivots = red_sess.counters().pivots;
            match cause {
                simplex_solve::Cause::Cancelled => {
                    let work_units =
                        clock::DetClock::sub_ticks_to_work_units(work_clock.spent_sub_ticks());
                    Ok(done_run(
                        lp::LpSolution::unsolved_with_stop(
                            outcome::StopReason::Cancelled,
                            None,
                            prior_pivots.saturating_add(red_pivots),
                            work_units,
                        ),
                        red_pivots,
                    ))
                }
                simplex_solve::Cause::Budget => {
                    let stop = if opts.work_limit.is_some() {
                        outcome::StopReason::WorkLimit
                    } else {
                        outcome::StopReason::Aborted
                    };
                    let work_units =
                        clock::DetClock::sub_ticks_to_work_units(work_clock.spent_sub_ticks());
                    Ok(done_run(
                        lp::LpSolution::unsolved_with_stop(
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
            let has_free_side = red_bounds
                .iter()
                .any(|&(lo, hi)| lo.is_none() || hi.is_none());
            let mut found_unbounded_ray = false;
            if has_free_side && view.safe().ok().flatten().is_none() {
                let red_col_scales = vec![number::Rational::one(); red_bounds.len()];
                let red_obj_terms: Vec<(usize, i64)> = red_costs
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, c)| c != 0)
                    .collect();
                let red_objective = lp::session::MirrorObjective {
                    sense: model::Sense::Minimize,
                    terms: red_obj_terms,
                    rescale: scale::ObjectiveRescale::new(
                        raw::RawSense::Minimize,
                        number::Rational::one(),
                        number::Rational::zero(),
                    ),
                };
                let red_mirror = lp::session::MirrorView {
                    prime_bounds: &red_bounds,
                    rows: &red_rows,
                    objective: &red_objective,
                    col_scales: &red_col_scales,
                    col_ids: &red_col_ids,
                    row_ids: &red_row_ids,
                };
                found_unbounded_ray =
                    lp::session::extract_unbounded_ray_mirror(&red_mirror, &view).is_some();
            }
            let _ = view;
            if found_unbounded_ray {
                return Ok(PresolvedRun::Fallback {
                    extra_pivots: red_sess.counters().pivots,
                });
            }
            let mut red_pivots = red_sess.counters().pivots;

            let polish_ctx = lp::verify::PolishContext {
                target: lp::verify::VerifyTarget {
                    prime_bounds: &red_bounds,
                    rows: &red_rows,
                    col_ids: &red_col_ids,
                    row_ids: &red_row_ids,
                },
                mirror: None,
                base_policy: red_policy,
            };
            let verified = match lp::verify::verify_or_polish_optimal(
                &polish_ctx,
                &mut red_sess,
                None,
                cancel,
                work_clock,
            ) {
                Ok(lp::verify::VerifiedBasis::Optimal {
                    scaled_primals,
                    extra_pivots,
                    ..
                }) => {
                    red_pivots = red_pivots.saturating_add(extra_pivots);
                    scaled_primals
                }
                _ => {
                    return Ok(PresolvedRun::Fallback {
                        extra_pivots: red_pivots,
                    });
                }
            };

            let Some(orig_scaled_primals) =
                postsolve_and_verify(input, presolved.stack(), &red_costs, &verified)
            else {
                return Ok(PresolvedRun::Fallback {
                    extra_pivots: red_pivots,
                });
            };
            let work_units = clock::DetClock::sub_ticks_to_work_units(work_clock.spent_sub_ticks());
            Ok(done_run(
                build_presolved_optimal_solution(
                    input,
                    &orig_scaled_primals,
                    prior_pivots.saturating_add(red_pivots),
                    work_units,
                ),
                red_pivots,
            ))
        }
        _ => Ok(PresolvedRun::Fallback {
            extra_pivots: red_sess.counters().pivots,
        }),
    }
}

fn build_presolved_optimal_solution(
    input: &PresolveInput<'_>,
    scaled_primals: &[number::Rational],
    total_pivots: u64,
    work_units: u64,
) -> lp::LpSolution {
    let unscaled_primals: Vec<exact::Rational> = scaled_primals
        .iter()
        .zip(input.col_scales)
        .map(|(x_s, cs)| {
            let ratio = x_s.checked_div(cs).unwrap_or_else(number::Rational::zero);
            exact::Rational::from_number(ratio)
        })
        .collect();

    let mut scaled_obj = number::Rational::zero();
    for &(c_idx, coeff) in &input.objective.terms {
        if let Some(x) = scaled_primals.get(c_idx) {
            scaled_obj = scaled_obj + number::Rational::from(i128::from(coeff)) * x;
        }
    }
    let orig_obj = exact::Rational::from_number(input.objective.rescale.unscale(&scaled_obj));

    lp::LpSolution::optimal_primals_only(orig_obj, unscaled_primals, total_pivots, work_units)
}

fn postsolve_and_verify(
    input: &PresolveInput<'_>,
    stack: &simplex_presolve::PostsolveStack,
    red_costs: &[i64],
    red_primals: &[number::Rational],
) -> Option<Vec<number::Rational>> {
    let n_orig = usize::try_from(stack.orig_columns()).ok()?;
    if input.prime_bounds.len() != n_orig || red_costs.len() != red_primals.len() {
        return None;
    }
    let expected_red = stack.col_map().iter().filter(|m| m.is_some()).count();
    if red_primals.len() != expected_red {
        return None;
    }

    let red_big: Vec<BigRational> = red_primals
        .iter()
        .map(number::Rational::to_big_rational)
        .collect();
    let mut red_obj_rat = BigRational::zero();
    for (&cost, val) in red_costs.iter().zip(&red_big) {
        if cost != 0 && !val.is_zero() {
            red_obj_rat += val * BigInt::from(cost);
        }
    }
    let mut common_den = exact_rational::Rational::common_denom(red_big.iter());
    if common_den.is_zero() {
        return None;
    }
    let red_obj_num = exact_rational::Rational::scale_to(&red_obj_rat, &common_den);

    let mut primals = vec![BigInt::zero(); n_orig];
    for (orig_slot, mapped) in stack.col_map().iter().enumerate() {
        if let Some(red_col) = mapped
            && let Ok(red_slot) = usize::try_from(red_col.get())
            && let Some(val_big) = red_big.get(red_slot)
            && let Some(dst) = primals.get_mut(orig_slot)
        {
            *dst = exact_rational::Rational::scale_to(val_big, &common_den);
        }
    }

    let mut obj_scale = BigInt::one();
    let scaled_i64 = |v: i64, den: &BigInt| -> BigInt {
        if v == 0 {
            BigInt::zero()
        } else {
            BigInt::from(v) * den
        }
    };

    for step in stack.steps().iter().rev() {
        match step {
            simplex_presolve::Reduction::FixedVar { col, value }
            | simplex_presolve::Reduction::ParallelFixed { col, value, .. } => {
                let slot = usize::try_from(col.get()).ok()?;
                *primals.get_mut(slot)? = scaled_i64(*value, &common_den);
            }
            simplex_presolve::Reduction::SubstitutedCol {
                col,
                coeff,
                rhs,
                terms,
            } => {
                let mut acc = scaled_i64(*rhs, &common_den);
                for &(other, a) in terms {
                    let other_slot = usize::try_from(other.get()).ok()?;
                    let x_other = primals.get(other_slot)?;
                    if !x_other.is_zero() {
                        acc -= x_other * a.get();
                    }
                }
                let slot = usize::try_from(col.get()).ok()?;
                *primals.get_mut(slot)? = acc * coeff.as_i64();
            }
            simplex_presolve::Reduction::SubstitutedScaledCol {
                col,
                coeff,
                rhs,
                terms,
            } => {
                let mut acc = scaled_i64(*rhs, &common_den);
                for &(other, a) in terms {
                    let other_slot = usize::try_from(other.get()).ok()?;
                    let x_other = primals.get(other_slot)?;
                    if !x_other.is_zero() {
                        acc -= x_other * a.get();
                    }
                }
                if *coeff < 0 {
                    acc = -acc;
                }
                let k_big = BigInt::from(coeff.unsigned_abs());
                let slot = usize::try_from(col.get()).ok()?;
                if (&acc % &k_big).is_zero() {
                    *primals.get_mut(slot)? = acc / &k_big;
                } else {
                    for p in &mut primals {
                        if !p.is_zero() {
                            *p *= &k_big;
                        }
                    }
                    common_den *= &k_big;
                    obj_scale *= &k_big;
                    *primals.get_mut(slot)? = acc;
                }
            }
            simplex_presolve::Reduction::ParallelMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
            } => {
                let partner_slot = usize::try_from(partner.get()).ok()?;
                let col_slot = usize::try_from(col.get()).ok()?;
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
                let partner_slot = usize::try_from(partner.get()).ok()?;
                let col_slot = usize::try_from(col.get()).ok()?;
                let sum_val = primals.get(partner_slot)?.clone();
                let k_big = BigInt::from(scale.get());
                let col_lo = scaled_i64(col_bounds.lower(), &common_den) * &k_big;
                let part_hi = scaled_i64(partner_bounds.upper(), &common_den);
                let cand = &sum_val - &col_lo;
                let x_partner = if cand <= part_hi { cand } else { part_hi };
                let rem = &sum_val - &x_partner;
                if (&rem % &k_big).is_zero() {
                    *primals.get_mut(partner_slot)? = x_partner;
                    *primals.get_mut(col_slot)? = rem / &k_big;
                } else {
                    for p in &mut primals {
                        if !p.is_zero() {
                            *p *= &k_big;
                        }
                    }
                    common_den *= &k_big;
                    obj_scale *= &k_big;
                    *primals.get_mut(partner_slot)? = x_partner * &k_big;
                    *primals.get_mut(col_slot)? = rem;
                }
            }
            _ => return None,
        }
    }

    let mut orig_obj_num = BigInt::zero();
    for &(c_idx, cost) in &input.objective.terms {
        let val = primals.get(c_idx)?;
        if cost != 0 && !val.is_zero() {
            orig_obj_num += val * BigInt::from(cost);
        }
    }
    let expected = red_obj_num * obj_scale * BigInt::from(stack.objective_gcd())
        + BigInt::from(stack.objective_offset()) * &common_den;
    if orig_obj_num != expected {
        return None;
    }

    let scaled_primals = primals
        .into_iter()
        .map(|num| number::Rational::from_bigint_parts(num, common_den.clone()).ok())
        .collect::<Option<Vec<_>>>()?;

    if !lp::verify::verify_scaled_primals(input.prime_bounds, input.rows, &scaled_primals) {
        return None;
    }

    Some(scaled_primals)
}
