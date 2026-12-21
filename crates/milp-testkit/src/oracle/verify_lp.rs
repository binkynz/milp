//! Exact rational verification of LP optimality, Farkas infeasibility, and recession rays.

use num_traits::{Signed as _, Zero as _};

use milp_core::domain;
use milp_core::problem::objective;

use super::spec;

/// Inputs for exact optimal LP verification independent of any solver facade types.
#[derive(Clone, Debug)]
pub struct OptimalLpWitness<'a> {
    /// Optimization sense.
    pub sense: objective::Sense,
    /// Column bounds.
    pub bounds: &'a [spec::LpBoundCheck],
    /// Linear rows.
    pub rows: &'a [spec::RowSpec],
    /// Objective coefficients in column order.
    pub costs: &'a [i64],
    /// Claimed optimal objective.
    pub objective: &'a num_rational::BigRational,
    /// Claimed safe dual bound.
    pub safe_dual_bound: &'a num_rational::BigRational,
    /// Exact primal values in column order.
    pub primals: &'a [num_rational::BigRational],
    /// Optional exact dual values in row order (`None` skips dual verification when absent).
    pub duals: Option<&'a [num_rational::BigRational]>,
    /// Optional per-column claimed reduced costs.
    pub reduced_costs: Option<&'a [Option<num_rational::BigRational>]>,
}

/// Independently verifies an optimal LP witness (primals, objective, safe bound, dual signs,
/// reduced costs, and complementary slackness) in exact [`num_rational::BigRational`] arithmetic.
pub fn verify_lp_optimal_exact(witness: &OptimalLpWitness<'_>) -> Result<(), String> {
    let bound_ok = match witness.sense {
        objective::Sense::Minimize => witness.safe_dual_bound <= witness.objective,
        objective::Sense::Maximize => witness.safe_dual_bound >= witness.objective,
    };
    if !bound_ok {
        return Err(format!(
            "optimal LP safe dual bound {} contradicts {:?} objective {}",
            witness.safe_dual_bound, witness.sense, witness.objective
        ));
    }

    if witness.primals.len() != witness.bounds.len() {
        return Err(format!(
            "primal count {} != bound count {}",
            witness.primals.len(),
            witness.bounds.len()
        ));
    }

    for (idx, (r, &b)) in witness.primals.iter().zip(witness.bounds).enumerate() {
        match b {
            spec::LpBoundCheck::Bounded { lower, upper } => {
                if *r < num_rational::BigRational::from_integer(num_bigint::BigInt::from(lower))
                    || *r > num_rational::BigRational::from_integer(num_bigint::BigInt::from(upper))
                {
                    return Err(format!("primal x[{idx}] = {r} outside [{lower}, {upper}]"));
                }
            }
            spec::LpBoundCheck::AtLeast(lo) => {
                if *r < num_rational::BigRational::from_integer(num_bigint::BigInt::from(lo)) {
                    return Err(format!("primal x[{idx}] = {r} < {lo}"));
                }
            }
            spec::LpBoundCheck::AtMost(hi) => {
                if *r > num_rational::BigRational::from_integer(num_bigint::BigInt::from(hi)) {
                    return Err(format!("primal x[{idx}] = {r} > {hi}"));
                }
            }
            spec::LpBoundCheck::Free => {}
        }
    }

    for (idx, row) in witness.rows.iter().enumerate() {
        let mut act = num_rational::BigRational::zero();
        for &(col, coeff) in &row.terms {
            if let Some(xv) = witness.primals.get(col) {
                act +=
                    xv * num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff));
            }
        }
        let ok = match row.range {
            domain::Range::Equal(v) => {
                act == num_rational::BigRational::from_integer(num_bigint::BigInt::from(v))
            }
            domain::Range::AtLeast(v) => {
                act >= num_rational::BigRational::from_integer(num_bigint::BigInt::from(v))
            }
            domain::Range::AtMost(v) => {
                act <= num_rational::BigRational::from_integer(num_bigint::BigInt::from(v))
            }
            domain::Range::Between(b) => {
                act >= num_rational::BigRational::from_integer(num_bigint::BigInt::from(b.lower()))
                    && act
                        <= num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                            b.upper(),
                        ))
            }
        };
        if !ok {
            return Err(format!("row {idx} activity {act} violates {:?}", row.range));
        }
    }

    let mut exact_obj = num_rational::BigRational::zero();
    for (xv, &cost) in witness.primals.iter().zip(witness.costs) {
        exact_obj += xv * num_rational::BigRational::from_integer(num_bigint::BigInt::from(cost));
    }
    if exact_obj != *witness.objective {
        return Err(format!(
            "exact c^T x = {exact_obj} != claimed objective {}",
            witness.objective
        ));
    }

    let Some(duals) = witness.duals else {
        return Ok(());
    };

    let sign = if witness.sense == objective::Sense::Maximize {
        num_bigint::BigInt::from(-1)
    } else {
        num_bigint::BigInt::from(1)
    };
    let mut y_min = Vec::with_capacity(duals.len());
    for (idx, (dv, row)) in duals.iter().zip(witness.rows).enumerate() {
        let y_i = dv * num_rational::BigRational::from_integer(sign.clone());
        let sign_ok = match row.range {
            domain::Range::AtLeast(_) => !y_i.is_negative(),
            domain::Range::AtMost(_) => !y_i.is_positive(),
            domain::Range::Equal(_) | domain::Range::Between(_) => true,
        };
        if !sign_ok {
            return Err(format!(
                "dual y[{idx}] = {y_i} has wrong sign for {:?}",
                row.range
            ));
        }
        y_min.push(y_i);
    }

    let mut d_exact: Vec<num_rational::BigRational> = witness
        .costs
        .iter()
        .map(|&c| num_rational::BigRational::from_integer(num_bigint::BigInt::from(c) * &sign))
        .collect();
    for (row, y_i) in witness.rows.iter().zip(&y_min) {
        if y_i.is_zero() {
            continue;
        }
        for &(col, coeff) in &row.terms {
            if let Some(slot) = d_exact.get_mut(col) {
                *slot -=
                    y_i * num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff));
            }
        }
    }

    for (col, (&b, xv)) in witness.bounds.iter().zip(witness.primals).enumerate() {
        let Some(d_calc) = d_exact.get(col) else {
            continue;
        };
        if let Some(rcs) = witness.reduced_costs
            && let Some(Some(rc)) = rcs.get(col)
        {
            let claimed_rc = rc * num_rational::BigRational::from_integer(sign.clone());
            if *d_calc != claimed_rc {
                return Err(format!(
                    "reduced cost mismatch on col {col}: computed {d_calc} != claimed {claimed_rc}"
                ));
            }
        }
        let (has_lo, lo_val, has_hi, hi_val) = match b {
            spec::LpBoundCheck::Bounded { lower, upper } => (true, lower, true, upper),
            spec::LpBoundCheck::AtLeast(lo) => (true, lo, false, 0),
            spec::LpBoundCheck::AtMost(hi) => (false, 0, true, hi),
            spec::LpBoundCheck::Free => (false, 0, false, 0),
        };
        if d_calc.is_positive()
            && (!has_lo
                || *xv != num_rational::BigRational::from_integer(num_bigint::BigInt::from(lo_val)))
        {
            return Err(format!(
                "col {col} has positive reduced cost {d_calc} away from lower bound"
            ));
        }
        if d_calc.is_negative()
            && (!has_hi
                || *xv != num_rational::BigRational::from_integer(num_bigint::BigInt::from(hi_val)))
        {
            return Err(format!(
                "col {col} has negative reduced cost {d_calc} away from upper bound"
            ));
        }
    }

    Ok(())
}

/// Independently verifies a Farkas infeasibility certificate in exact [`num_rational::BigRational`] arithmetic.
pub fn verify_lp_infeasible_exact(
    bounds: &[spec::LpBoundCheck],
    rows: &[spec::RowSpec],
    claimed_margin: &num_rational::BigRational,
    multipliers: &[num_rational::BigRational],
) -> Result<(), String> {
    if !claimed_margin.is_positive() {
        return Err(format!("Farkas margin is not positive: {claimed_margin}"));
    }

    let mut row_part = num_rational::BigRational::zero();
    for (idx, (row, v_i)) in rows.iter().zip(multipliers).enumerate() {
        if v_i.is_zero() {
            continue;
        }
        let side = if v_i.is_positive() {
            match row.range {
                domain::Range::Equal(b) | domain::Range::AtLeast(b) => b,
                domain::Range::Between(b) => b.lower(),
                domain::Range::AtMost(_) => {
                    return Err(format!(
                        "Farkas multiplier v[{idx}] > 0 uses missing lower bound"
                    ));
                }
            }
        } else {
            match row.range {
                domain::Range::Equal(b) | domain::Range::AtMost(b) => b,
                domain::Range::Between(b) => b.upper(),
                domain::Range::AtLeast(_) => {
                    return Err(format!(
                        "Farkas multiplier v[{idx}] < 0 uses missing upper bound"
                    ));
                }
            }
        };
        row_part += v_i * num_rational::BigRational::from_integer(num_bigint::BigInt::from(side));
    }

    let mut col_coeff = vec![num_rational::BigRational::zero(); bounds.len()];
    for (row, v_i) in rows.iter().zip(multipliers) {
        if v_i.is_zero() {
            continue;
        }
        for &(col, coeff) in &row.terms {
            if let Some(slot) = col_coeff.get_mut(col) {
                *slot -=
                    v_i * num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff));
            }
        }
    }

    let mut col_part = num_rational::BigRational::zero();
    for (col, (d_j, &b)) in col_coeff.iter().zip(bounds).enumerate() {
        if d_j.is_zero() {
            continue;
        }
        let side =
            if d_j.is_positive() {
                match b {
                    spec::LpBoundCheck::Bounded { lower, .. }
                    | spec::LpBoundCheck::AtLeast(lower) => lower,
                    spec::LpBoundCheck::AtMost(_) | spec::LpBoundCheck::Free => {
                        return Err(format!("Farkas col {col} uses free lower side"));
                    }
                }
            } else {
                match b {
                    spec::LpBoundCheck::Bounded { upper, .. }
                    | spec::LpBoundCheck::AtMost(upper) => upper,
                    spec::LpBoundCheck::AtLeast(_) | spec::LpBoundCheck::Free => {
                        return Err(format!("Farkas col {col} uses free upper side"));
                    }
                }
            };
        col_part += d_j * num_rational::BigRational::from_integer(num_bigint::BigInt::from(side));
    }

    let margin = row_part + col_part;
    if !margin.is_positive() {
        return Err(format!("exact Farkas evaluation {margin} is not positive"));
    }

    Ok(())
}

/// Independently verifies an unbounded LP recession ray in exact integer arithmetic.
pub fn verify_lp_ray_exact(
    sense: objective::Sense,
    bounds: &[spec::LpBoundCheck],
    rows: &[spec::RowSpec],
    costs: &[i64],
    steps: &[i128],
) -> Result<(), String> {
    if steps.iter().all(|&s| s == 0) {
        return Err("recession ray is identically zero".to_owned());
    }

    for (idx, (&step, &b)) in steps.iter().zip(bounds).enumerate() {
        match b {
            spec::LpBoundCheck::Bounded { .. } if step != 0 => {
                return Err(format!("ray moves bounded var {idx} by {step}"));
            }
            spec::LpBoundCheck::AtLeast(_) if step < 0 => {
                return Err(format!("ray violates lower bound on var {idx} ({step})"));
            }
            spec::LpBoundCheck::AtMost(_) if step > 0 => {
                return Err(format!("ray violates upper bound on var {idx} ({step})"));
            }
            _ => {}
        }
    }

    for (ridx, row) in rows.iter().enumerate() {
        let act: i128 = row
            .terms
            .iter()
            .map(|&(c, coeff)| i128::from(coeff) * steps.get(c).copied().unwrap_or(0))
            .sum();
        let ok = match row.range {
            domain::Range::Equal(_) => act == 0,
            domain::Range::AtLeast(_) => act >= 0,
            domain::Range::AtMost(_) => act <= 0,
            domain::Range::Between(_) => act == 0,
        };
        if !ok {
            return Err(format!(
                "ray row {ridx} activity {act} violates {:?}",
                row.range
            ));
        }
    }

    let obj_slope: i128 = costs
        .iter()
        .enumerate()
        .map(|(c, &cost)| i128::from(cost) * steps.get(c).copied().unwrap_or(0))
        .sum();
    let improves = match sense {
        objective::Sense::Minimize => obj_slope < 0,
        objective::Sense::Maximize => obj_slope > 0,
    };
    if !improves {
        return Err(format!(
            "ray objective slope {obj_slope} does not strictly improve {sense:?}"
        ));
    }

    Ok(())
}
