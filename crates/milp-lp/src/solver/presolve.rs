//! Exact `i128` LP presolve, postsolve reconstruction, and original-model verification.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_traits::{One as _, Zero as _};

use milp_core::{clock, scale};
use milp_exact::number;
use milp_simplex::model::{row as simplex_row, term as simplex_coeff};
use milp_simplex::{
    engine as simplex_engine, presolve as simplex_presolve, solve as simplex_solve,
};

use crate::solver;
use crate::solver::{direct, polish, verify};

pub(crate) enum PresolvedRun {
    Done(Box<solver::LpOutcome>),
    Fallback(u64),
}

pub(crate) fn try_solve_presolved(
    spec: &scale::ScaledSpec,
    lowered: &direct::LoweredScaled,
    options: &solver::LpOptions,
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> Result<PresolvedRun, solver::LpError> {
    let presolved = match simplex_presolve::presolve_with_cancel(&lowered.model, cancel) {
        simplex_presolve::Outcome::Cancelled => {
            return Ok(PresolvedRun::Done(Box::new(solver::LpOutcome::simple(
                solver::LpVerdict::Cancelled,
                0,
            ))));
        }
        simplex_presolve::Outcome::Infeasible => {
            return Ok(PresolvedRun::Done(Box::new(solver::LpOutcome::simple(
                solver::LpVerdict::Infeasible,
                0,
            ))));
        }
        simplex_presolve::Outcome::Presolved(p) => p,
        _ => return Ok(PresolvedRun::Fallback(0)),
    };

    if presolved.model().rows() >= lowered.model.rows()
        && presolved.model().columns() >= lowered.model.columns()
    {
        return Ok(PresolvedRun::Fallback(0));
    }

    if presolved.model().columns() == 0 && presolved.model().rows() == 0 {
        let Some((scaled_obj, scaled_primals)) = postsolve_and_verify(
            lowered,
            presolved.stack(),
            &[],
            &BigInt::zero(),
            &BigInt::one(),
        ) else {
            return Ok(PresolvedRun::Fallback(0));
        };
        return Ok(PresolvedRun::Done(Box::new(unscale_optimal_outcome(
            spec,
            scaled_obj,
            scaled_primals,
            0,
        )?)));
    }

    let mut red_cols = Vec::with_capacity(presolved.reduced_columns().len());
    let mut red_costs = Vec::with_capacity(presolved.reduced_columns().len());
    for (slot, col) in presolved.reduced_columns().iter().enumerate() {
        if usize::try_from(col.id.get()).ok() != Some(slot) {
            return Ok(PresolvedRun::Fallback(0));
        }
        red_cols.push(verify::ActiveCol {
            id: col.id,
            lower: col.bounds.lower(),
            upper: col.bounds.upper(),
            free_lower: verify::SideFreedom::from_free(col.steering.lower.is_steering()),
            free_upper: verify::SideFreedom::from_free(col.steering.upper.is_steering()),
        });
        red_costs.push(col.cost.map_or(0, simplex_coeff::Coefficient::get));
    }

    let mut red_term_vecs: Vec<Vec<(u32, i64)>> =
        Vec::with_capacity(presolved.reduced_rows().len());
    for r in presolved.reduced_rows() {
        red_term_vecs.push(
            r.terms
                .iter()
                .map(|&(cid, c)| (cid.get(), c.get()))
                .collect(),
        );
    }
    let Some(red_rows) = presolved
        .reduced_rows()
        .iter()
        .zip(&red_term_vecs)
        .map(|(r, terms)| verify::make_row_view(r.id, terms, r.range, &red_cols))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(PresolvedRun::Fallback(0));
    };

    let red_model = Arc::new(presolved.model().clone());
    let red_rows_usize = usize::try_from(red_model.rows()).unwrap_or(usize::MAX);
    let red_settings = polish::build_engine_settings(options, red_rows_usize);
    let mut red_eng = simplex_engine::Engine::new(Arc::clone(&red_model), red_settings);
    let before = red_eng.counters();
    let cap = options
        .pivot_limit
        .map_or(solver::PivotLimit::DEFAULT.get(), solver::PivotLimit::get);
    let req =
        simplex_solve::Request::new(simplex_solve::Budget::new(simplex_solve::Pivots::new(cap)))
            .with_bound(simplex_solve::Bound::Asked);
    enum PresolvedStop {
        Infeasible,
        Cancelled,
        Optimal(verify::BasisCheck),
        Fallback,
    }

    let stop = match red_eng.solve_with_cancel(req, cancel) {
        Err(_) => PresolvedStop::Fallback,
        Ok(simplex_solve::Outcome::Infeasible(_)) => PresolvedStop::Infeasible,
        Ok(simplex_solve::Outcome::Unsolved(u)) if u.cause == simplex_solve::Cause::Cancelled => {
            PresolvedStop::Cancelled
        }
        Ok(simplex_solve::Outcome::Optimal(view)) => {
            PresolvedStop::Optimal(verify::evaluate_basis(
                &view,
                &red_cols,
                &red_rows,
                &red_costs,
                0,
                verify::NeedDuals::ScaledOnly,
                cancel,
            ))
        }
        Ok(_) => PresolvedStop::Fallback,
    };
    let after = red_eng.counters();
    polish::record_counters(clock, before, after);
    let mut pivots = after.pivots;

    match stop {
        PresolvedStop::Infeasible => Ok(PresolvedRun::Done(Box::new(solver::LpOutcome::simple(
            solver::LpVerdict::Infeasible,
            pivots,
        )))),
        PresolvedStop::Cancelled => Ok(PresolvedRun::Done(Box::new(solver::LpOutcome::simple(
            solver::LpVerdict::Cancelled,
            pivots,
        )))),
        PresolvedStop::Fallback => Ok(PresolvedRun::Fallback(pivots)),
        PresolvedStop::Optimal(mut check) => {
            if matches!(check, verify::BasisCheck::InvalidBasis)
                && cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
            {
                return Ok(PresolvedRun::Done(Box::new(solver::LpOutcome::simple(
                    solver::LpVerdict::Cancelled,
                    pivots,
                ))));
            }
            if matches!(check, verify::BasisCheck::InvalidBasis)
                && options.polish == solver::PolishMode::Auto
            {
                let polished = polish::polish_basis(
                    polish::PolishContext {
                        model: &red_model,
                        base_settings: red_settings,
                        cols: &red_cols,
                        rows: &red_rows,
                        costs_min: &red_costs,
                        offset_min: 0,
                        need_duals: verify::NeedDuals::ScaledOnly,
                    },
                    &red_eng,
                    clock,
                    cancel,
                );
                pivots = pivots.saturating_add(polished.pivots);
                if polished.cancel_state == polish::PolishCancel::Cancelled {
                    return Ok(PresolvedRun::Done(Box::new(solver::LpOutcome::simple(
                        solver::LpVerdict::Cancelled,
                        pivots,
                    ))));
                }
                check = polished.check;
            }
            let verify::BasisCheck::Optimal(red_opt) = check else {
                if clock::CancelToken::flag_cancelled(cancel) {
                    return Ok(PresolvedRun::Done(Box::new(solver::LpOutcome::simple(
                        solver::LpVerdict::Cancelled,
                        pivots,
                    ))));
                }
                return Ok(PresolvedRun::Fallback(pivots));
            };
            let (red_primal_nums, red_obj_num, common_den) = match red_opt.scaled_parts {
                Some(parts) => (parts.primal_nums, parts.objective_min_num, parts.common_den),
                None => verify::rational_to_scaled_parts(&red_opt.primals, &red_opt.objective_min),
            };
            let Some((scaled_obj, scaled_primals)) = postsolve_and_verify(
                lowered,
                presolved.stack(),
                &red_primal_nums,
                &red_obj_num,
                &common_den,
            ) else {
                return Ok(PresolvedRun::Fallback(pivots));
            };
            Ok(PresolvedRun::Done(Box::new(unscale_optimal_outcome(
                spec,
                scaled_obj,
                scaled_primals,
                pivots,
            )?)))
        }
    }
}

fn unscale_optimal_outcome(
    spec: &scale::ScaledSpec,
    scaled_obj: number::Rational,
    scaled_primals: Vec<number::Rational>,
    pivots: u64,
) -> Result<solver::LpOutcome, solver::LpError> {
    let objective = if spec.rescale.objectives().is_empty() {
        scaled_obj.clone()
    } else {
        spec.rescale.unscale_objective(0, &scaled_obj)?
    };
    let primals = spec.rescale.unscale_primal(&scaled_primals)?;

    Ok(solver::LpOutcome {
        verdict: solver::LpVerdict::Optimal,
        exact: solver::ExactOutcome {
            objective: Some(objective.clone()),
            bound: Some(objective),
            primals: Some(primals),
            duals: None,
            reduced_costs: None,
        },
        scaled: solver::ScaledOutcome {
            objective: Some(scaled_obj.clone()),
            bound: Some(scaled_obj),
            primals: Some(scaled_primals),
        },
        proof: solver::FeasibilityProof::default(),
        pivots,
    })
}

fn postsolve_and_verify(
    orig: &direct::LoweredScaled,
    stack: &simplex_presolve::PostsolveStack,
    red_primal_nums: &[BigInt],
    red_obj_num: &BigInt,
    common_den: &BigInt,
) -> Option<(number::Rational, Vec<number::Rational>)> {
    let n_orig = usize::try_from(stack.orig_columns()).ok()?;
    if orig.cols.len() != n_orig || orig.costs_min.len() != n_orig {
        return None;
    }
    let expected_red = stack.col_map().iter().filter(|m| m.is_some()).count();
    if red_primal_nums.len() != expected_red {
        return None;
    }

    let mut primals = vec![BigInt::zero(); n_orig];
    for (orig_slot, mapped) in stack.col_map().iter().enumerate() {
        if let Some(red_col) = mapped
            && let Ok(red_slot) = usize::try_from(red_col.get())
            && let Some(val) = red_primal_nums.get(red_slot)
            && let Some(dst) = primals.get_mut(orig_slot)
        {
            *dst = val.clone();
        }
    }

    let mut common_den = common_den.clone();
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

    for (col, val) in orig.cols.iter().zip(&primals) {
        if !col.free_lower.is_free() && *val < scaled_i64(col.lower, &common_den) {
            return None;
        }
        if !col.free_upper.is_free() && *val > scaled_i64(col.upper, &common_den) {
            return None;
        }
    }
    for row in &orig.rows {
        let mut act = BigInt::zero();
        for &(slot, coeff) in &row.terms {
            let v = usize::try_from(slot).ok().and_then(|c| primals.get(c))?;
            if !v.is_zero() {
                act += v * coeff;
            }
        }
        let ok = match row.range {
            simplex_row::Range::Equal(v) => act == scaled_i64(v, &common_den),
            simplex_row::Range::AtLeast(v) => act >= scaled_i64(v, &common_den),
            simplex_row::Range::AtMost(v) => act <= scaled_i64(v, &common_den),
            simplex_row::Range::Between(b) => {
                act >= scaled_i64(b.lower(), &common_den)
                    && act <= scaled_i64(b.upper(), &common_den)
            }
        };
        if !ok {
            return None;
        }
    }

    let mut orig_obj_num = BigInt::zero();
    for (&cost, val) in orig.costs_min.iter().zip(&primals) {
        if cost != 0 && !val.is_zero() {
            orig_obj_num += val * cost;
        }
    }
    let expected = red_obj_num * obj_scale * BigInt::from(stack.objective_gcd())
        + BigInt::from(stack.objective_offset()) * &common_den;
    if orig_obj_num != expected {
        return None;
    }

    let scaled_obj = verify::rational_from_big_pair(&orig_obj_num, &common_den);
    let scaled_primals = primals
        .iter()
        .map(|num| verify::rational_from_big_pair(num, &common_den))
        .collect();

    Some((scaled_obj, scaled_primals))
}
