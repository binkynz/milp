//! Exact Dixon/Markowitz basis linear-system certification and primal/dual checks.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, Zero as _};

use milp_exact::{linear, number};
use milp_simplex::basis as simplex_basis;

use crate::completion::reduce;

pub(crate) fn reconstruct_exact_completion(
    reduced: &reduce::ReducedProblem,
    (col_statuses, row_statuses, sim_lines): (
        &[simplex_basis::Status],
        &[simplex_basis::Status],
        &[usize],
    ),
    priced: bool,
    limit: linear::Limit,
    cancel: Option<&AtomicBool>,
) -> Option<(Vec<number::Rational>, bool, u64)> {
    let mut fixed: Vec<Option<i64>> = Vec::with_capacity(reduced.continuous.len());
    let mut col_to_basic = vec![u32::MAX; reduced.continuous.len()];
    let mut basic_cols = Vec::new();
    for (idx, (col, &status)) in reduced.continuous.iter().zip(col_statuses).enumerate() {
        let val = match status {
            simplex_basis::Status::Basic => {
                let b_slot = u32::try_from(basic_cols.len()).ok()?;
                *col_to_basic.get_mut(idx)? = b_slot;
                basic_cols.push(idx);
                None
            }
            simplex_basis::Status::Lower => {
                if col.free_lower {
                    col.free_upper.then_some(0)
                } else {
                    Some(col.lower)
                }
            }
            simplex_basis::Status::Upper => {
                if col.free_upper {
                    col.free_lower.then_some(0)
                } else {
                    Some(col.upper)
                }
            }
        };
        if status != simplex_basis::Status::Basic && val.is_none() {
            return None;
        }
        fixed.push(val);
    }

    let mut nonbasic_lines = Vec::new();
    for (r_idx, &status) in row_statuses.iter().enumerate() {
        if status != simplex_basis::Status::Basic {
            nonbasic_lines.push((r_idx, status));
        }
    }

    let k = basic_cols.len();
    if k == 0 && nonbasic_lines.is_empty() {
        let vals = fixed
            .into_iter()
            .map(|v| number::Rational::from(v.unwrap_or(0)))
            .collect();
        return Some((vals, true, 0));
    }

    let mut primal_eqs: Vec<(BTreeMap<usize, BigRational>, BigRational)> =
        Vec::with_capacity(nonbasic_lines.len());
    for &(sim_r, status) in &nonbasic_lines {
        let line_idx = *sim_lines.get(sim_r)?;
        let line = reduced.lines.get(line_idx)?;
        let rhs_rat = match status {
            simplex_basis::Status::Lower => line.lower.as_ref()?.to_big_rational(),
            simplex_basis::Status::Upper => line.upper.as_ref()?.to_big_rational(),
            simplex_basis::Status::Basic => return None,
        };
        let mut rhs = rhs_rat;
        let mut terms = BTreeMap::new();
        for &(c_idx, coeff) in &line.terms {
            match fixed.get(c_idx).copied().flatten() {
                Some(v) => rhs -= BigRational::from_integer(BigInt::from(coeff) * BigInt::from(v)),
                None => {
                    let b_slot = usize::try_from(*col_to_basic.get(c_idx)?).ok()?;
                    terms.insert(b_slot, BigRational::from_integer(BigInt::from(coeff)));
                }
            }
        }
        primal_eqs.push((terms, rhs));
    }

    let primal_res = linear::solve_rational_scaled(primal_eqs, limit, cancel)?;
    let (x_map, x_den) = primal_res.solution;
    let mut ops = primal_res.markowitz_ops;
    if !x_den.is_positive() {
        return None;
    }

    let mut cont_vals = Vec::with_capacity(reduced.continuous.len());
    for (&b_slot, &nb) in col_to_basic.iter().zip(&fixed) {
        if b_slot == u32::MAX {
            cont_vals.push(number::Rational::from(nb?));
        } else {
            let b_idx = usize::try_from(b_slot).ok()?;
            let num = x_map.get(&b_idx)?;
            cont_vals.push(number::Rational::from_big(BigRational::new(
                num.clone(),
                x_den.clone(),
            )));
        }
    }

    let mut duals_ok = !priced;
    if priced {
        let mut by_basic: BTreeMap<usize, BTreeMap<usize, BigRational>> = BTreeMap::new();
        for (nb_idx, &(sim_r, _)) in nonbasic_lines.iter().enumerate() {
            let line_idx = *sim_lines.get(sim_r)?;
            let line = reduced.lines.get(line_idx)?;
            for &(c_idx, coeff) in &line.terms {
                let b_slot = *col_to_basic.get(c_idx)?;
                if b_slot != u32::MAX {
                    by_basic
                        .entry(usize::try_from(b_slot).ok()?)
                        .or_default()
                        .insert(nb_idx, BigRational::from_integer(BigInt::from(coeff)));
                }
            }
        }
        let dual_eqs: Vec<(BTreeMap<usize, BigRational>, BigRational)> = (0..k)
            .map(|b_idx| {
                let c_idx = *basic_cols.get(b_idx)?;
                let cost = *reduced.cont_costs.get(c_idx)?;
                let terms = by_basic.remove(&b_idx).unwrap_or_default();
                Some((terms, BigRational::from_integer(BigInt::from(cost))))
            })
            .collect::<Option<Vec<_>>>()?;
        let dual_limit = match limit {
            linear::Limit::Unlimited => linear::Limit::Unlimited,
            linear::Limit::Steps(cap) => linear::Limit::Steps(cap.saturating_sub(ops)),
            other => other,
        };
        if let Some(dual_res) = linear::solve_rational(dual_eqs, dual_limit, cancel) {
            ops = ops.saturating_add(dual_res.markowitz_ops);
            duals_ok = verify_dual_signs(
                reduced,
                (col_statuses, &nonbasic_lines, sim_lines),
                &dual_res.solution,
            );
        }
    }

    Some((cont_vals, duals_ok, ops))
}

fn verify_dual_signs(
    reduced: &reduce::ReducedProblem,
    (col_statuses, nonbasic_lines, sim_lines): (
        &[simplex_basis::Status],
        &[(usize, simplex_basis::Status)],
        &[usize],
    ),
    duals_map: &BTreeMap<usize, BigRational>,
) -> bool {
    let mut rcs: Vec<BigRational> = reduced
        .cont_costs
        .iter()
        .map(|&c| BigRational::from_integer(BigInt::from(c)))
        .collect();

    for (nb_idx, &(sim_r, status)) in nonbasic_lines.iter().enumerate() {
        let Some(&line_idx) = sim_lines.get(sim_r) else {
            return false;
        };
        let Some(line) = reduced.lines.get(line_idx) else {
            return false;
        };
        let Some(y) = duals_map.get(&nb_idx) else {
            return false;
        };
        let eq_row = line.lower.is_some() && line.lower == line.upper;
        let sign_ok = eq_row
            || match status {
                simplex_basis::Status::Lower => !y.is_negative(),
                simplex_basis::Status::Upper => !y.is_positive(),
                simplex_basis::Status::Basic => false,
            };
        if !sign_ok {
            return false;
        }
        if !y.is_zero() {
            for &(c_idx, coeff) in &line.terms {
                if let Some(rc) = rcs.get_mut(c_idx) {
                    *rc -= y * BigInt::from(coeff);
                }
            }
        }
    }

    for ((col, &status), rc) in reduced.continuous.iter().zip(col_statuses).zip(&rcs) {
        if !col.free_lower && !col.free_upper && col.lower == col.upper {
            continue;
        }
        let ok = match status {
            simplex_basis::Status::Basic => rc.is_zero(),
            simplex_basis::Status::Lower if col.free_lower => rc.is_zero(),
            simplex_basis::Status::Upper if col.free_upper => rc.is_zero(),
            simplex_basis::Status::Lower => !rc.is_negative(),
            simplex_basis::Status::Upper => !rc.is_positive(),
        };
        if !ok {
            return false;
        }
    }

    true
}

pub(crate) fn verify_continuous_feasibility(
    reduced: &reduce::ReducedProblem,
    cont_vals: &[number::Rational],
) -> bool {
    if cont_vals.len() != reduced.continuous.len() {
        return false;
    }
    for (col, val) in reduced.continuous.iter().zip(cont_vals) {
        if !col.free_lower && *val < number::Rational::from(col.lower) {
            return false;
        }
        if !col.free_upper && *val > number::Rational::from(col.upper) {
            return false;
        }
    }
    for line in &reduced.lines {
        let mut act = number::Rational::zero();
        for &(c_idx, coeff) in &line.terms {
            let Some(val) = cont_vals.get(c_idx) else {
                return false;
            };
            if coeff != 0 && !val.is_zero() {
                act = act + val * number::Rational::from(coeff);
            }
        }
        if line.lower.as_ref().is_some_and(|lo| act < *lo)
            || line.upper.as_ref().is_some_and(|hi| act > *hi)
        {
            return false;
        }
    }

    true
}
