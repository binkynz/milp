//! Coupled continuous column and row scaling over bounded prime factors.

use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;

use num_traits::{One as _, Signed as _, Zero as _};

use milp_exact::integer;

use crate::scale::exact;
use crate::{domain, raw, scale};

/// Iterates over the term list of every row, then of every objective.
fn all_terms(
    matrix: &exact::MatrixScalingState,
) -> impl Iterator<Item = &Vec<(usize, num_bigint::BigInt)>> {
    let rows = matrix.rows.iter().map(|row| &row.terms);
    rows.chain(matrix.objs.iter().map(|obj| &obj.terms))
}

pub(super) fn matrix_exceeds_coeff_limit(matrix: &exact::MatrixScalingState) -> bool {
    let coeff_big = num_bigint::BigInt::from(domain::COEFFICIENT_LIMIT);
    all_terms(matrix)
        .flatten()
        .any(|(_, v)| v.abs() > coeff_big)
}

// Integer columns keep unit scale, so every representation of a row or objective multiplies its
// integer-column entries by one positive factor; the least that keeps them integral divides them
// by their gcd. Past the coefficient limit after that division, no row or column scaling can
// represent it, so it is refused before the coupled passes spend work on it.
pub(super) fn refute_integer_floor(
    model: &raw::RawModel,
    cols: &exact::ColumnScalingState,
    matrix: &exact::MatrixScalingState,
) -> Result<(), scale::ScaleError> {
    let rows = matrix
        .rows
        .iter()
        .zip(&model.rows)
        .map(|(row, raw_row)| ("coefficient", raw_row.name.as_str(), &row.terms));
    let objs = matrix
        .objs
        .iter()
        .zip(&model.objectives)
        .map(|(obj, raw_obj)| ("cost", raw_obj.name.as_str(), &obj.terms));
    let coeff_big = num_bigint::BigInt::from(domain::COEFFICIENT_LIMIT);

    for (what, name, terms) in rows.chain(objs) {
        let mut gcd = num_bigint::BigInt::zero();
        let mut widest: Option<&num_bigint::BigInt> = None;
        for (c, v) in terms {
            if !cols
                .entries
                .get(*c)
                .is_some_and(|entry| !entry.kind.is_continuous())
            {
                continue;
            }
            gcd = integer::gcd_bigint(&gcd, &v.abs());
            if widest.is_none_or(|w| v.abs() > w.abs()) {
                widest = Some(v);
            }
        }
        if let Some(v) = widest
            && !gcd.is_zero()
        {
            let floor = v / &gcd;
            if floor.abs() > coeff_big {
                return Err(scale::ScaleError::Unrepresentable {
                    what,
                    name: name.to_owned(),
                    value: floor.to_string(),
                });
            }
        }
    }

    Ok(())
}

/// Picks a divisor of `gcd` that brings `max_abs` within the coefficient limit without pushing the
/// column bound `max_b` past its own limit, preferring small prime factors.
fn column_divisor(
    max_abs: &num_bigint::BigInt,
    gcd: &num_bigint::BigInt,
    max_b: &num_bigint::BigInt,
) -> num_bigint::BigInt {
    let coeff_big = num_bigint::BigInt::from(domain::COEFFICIENT_LIMIT);
    let need = (max_abs + &coeff_big - num_bigint::BigInt::one()) / &coeff_big;
    let max_s = if max_b.is_zero() {
        gcd.clone()
    } else {
        num_bigint::BigInt::from(domain::BOUND_LIMIT) / max_b
    };
    let mut cur = num_bigint::BigInt::one();
    let mut rem = gcd.clone();
    for factor in [10_u32, 2, 5, 3, 7] {
        let bf = num_bigint::BigInt::from(factor);
        while cur < need && (&rem % &bf).is_zero() && (&cur * &bf) <= max_s {
            cur *= &bf;
            rem /= &bf;
        }
    }
    if cur < need && *gcd <= max_s {
        return gcd.clone();
    }

    cur
}

/// Divides each continuous column with an entry past the coefficient limit by a factor of its GCD.
fn divide_wide_columns(
    cols: &mut exact::ColumnScalingState,
    matrix: &mut exact::MatrixScalingState,
    abort: Option<&AtomicBool>,
) -> Result<(), scale::ScaleError> {
    let num_cols = cols.entries.len();
    let coeff_big = num_bigint::BigInt::from(domain::COEFFICIENT_LIMIT);

    let mut col_gcds = vec![num_bigint::BigInt::zero(); num_cols];
    let mut col_max = vec![num_bigint::BigInt::zero(); num_cols];
    for (idx, terms) in all_terms(matrix).enumerate() {
        if idx & 0x7F == 0 {
            exact::check_abort(abort)?;
        }
        for (c, val) in terms {
            let abs_v = val.abs();
            if let Some(g) = col_gcds.get_mut(*c) {
                *g = integer::gcd_bigint(g, &abs_v);
            }
            if let Some(m) = col_max.get_mut(*c)
                && abs_v > *m
            {
                *m = abs_v;
            }
        }
    }

    let mut col_divs = vec![num_bigint::BigInt::one(); num_cols];
    for (c, (g, max_abs)) in col_gcds.iter().zip(&col_max).enumerate() {
        if c & 0xFF == 0 {
            exact::check_abort(abort)?;
        }
        let is_cont = cols
            .entries
            .get(c)
            .is_some_and(|entry| entry.kind.is_continuous());
        if !is_cont || *max_abs <= coeff_big || *g <= num_bigint::BigInt::one() {
            continue;
        }
        let div = column_divisor(max_abs, g, &col_max_bound(cols, c));
        if div > num_bigint::BigInt::one() {
            if let Some(slot) = col_divs.get_mut(c) {
                *slot = div.clone();
            }
            apply_col_scale(cols, c, &div);
        }
    }
    for (idx, terms) in matrix
        .rows
        .iter_mut()
        .map(|row| &mut row.terms)
        .chain(matrix.objs.iter_mut().map(|obj| &mut obj.terms))
        .enumerate()
    {
        if idx & 0x7F == 0 {
            exact::check_abort(abort)?;
        }
        for (c, val) in terms {
            if let Some(d) = col_divs.get(*c)
                && *d > num_bigint::BigInt::one()
            {
                *val /= d;
            }
        }
    }

    Ok(())
}

/// Returns the continuous columns holding an entry past `limit`.
fn wide_continuous_columns(
    cols: &exact::ColumnScalingState,
    matrix: &exact::MatrixScalingState,
    limit: &num_bigint::BigInt,
) -> BTreeSet<usize> {
    all_terms(matrix)
        .flatten()
        .filter(|(c, val)| {
            val.abs() > *limit
                && cols
                    .entries
                    .get(*c)
                    .is_some_and(|entry| entry.kind.is_continuous())
        })
        .map(|(c, _)| *c)
        .collect()
}

pub(super) fn run_coupled_column_scaling(
    cols: &mut exact::ColumnScalingState,
    matrix: &mut exact::MatrixScalingState,
    abort: Option<&AtomicBool>,
) -> Result<(), scale::ScaleError> {
    let coeff_big = num_bigint::BigInt::from(domain::COEFFICIENT_LIMIT);
    let bound_big = num_bigint::BigInt::from(domain::BOUND_LIMIT);

    // Pass 1: column GCD reduction on continuous columns exceeding COEFFICIENT_LIMIT.
    divide_wide_columns(cols, matrix, abort)?;

    // Pass 2: exact row and objective GCD reduction.
    exact::reduce_rows_and_objectives(matrix, exact::GcdPolicy::Always, abort)?;

    // Pass 3: coupled (row-multiply, col-divide) relaxation over [10, 2, 5].
    for _ in 0..32 {
        exact::check_abort(abort)?;
        let offending_cols = wide_continuous_columns(cols, matrix, &coeff_big);
        if offending_cols.is_empty() {
            break;
        }

        let mut progress = false;
        for c in offending_cols {
            exact::check_abort(abort)?;
            for base in [10_u32, 2, 5] {
                let d = num_bigint::BigInt::from(base);
                loop {
                    exact::check_abort(abort)?;
                    let max_abs_c = max_col_entry(matrix, c);
                    if max_abs_c <= coeff_big {
                        break;
                    }
                    let max_b = col_max_bound(cols, c);
                    if !max_b.is_zero() && (&max_b * &d) > bound_big {
                        break;
                    }
                    if let Some(plan) = plan_coupled_step(matrix, c, &d, &coeff_big, &bound_big) {
                        apply_coupled_step(cols, matrix, c, &d, &plan);
                        progress = true;
                    } else {
                        break;
                    }
                }
            }
        }

        if !progress {
            break;
        }
        exact::reduce_rows_and_objectives(matrix, exact::GcdPolicy::Always, abort)?;
    }

    Ok(())
}

fn col_max_bound(cols: &exact::ColumnScalingState, c: usize) -> num_bigint::BigInt {
    let Some(entry) = cols.entries.get(c) else {
        return num_bigint::BigInt::zero();
    };
    entry
        .lower
        .as_ref()
        .map(num_bigint::BigInt::abs)
        .into_iter()
        .chain(entry.upper.as_ref().map(num_bigint::BigInt::abs))
        .max()
        .unwrap_or_else(num_bigint::BigInt::zero)
}

fn apply_col_scale(cols: &mut exact::ColumnScalingState, c: usize, factor: &num_bigint::BigInt) {
    let Some(entry) = cols.entries.get_mut(c) else {
        return;
    };
    entry.scale *= factor;
    if let Some(lo) = &mut entry.lower {
        *lo *= factor;
    }
    if let Some(hi) = &mut entry.upper {
        *hi *= factor;
    }
}

fn max_col_entry(matrix: &exact::MatrixScalingState, c: usize) -> num_bigint::BigInt {
    let row_max = matrix
        .col_rows
        .get(c)
        .into_iter()
        .flatten()
        .filter_map(|&(r, term_pos)| {
            matrix
                .rows
                .get(r)?
                .terms
                .get(term_pos)
                .map(|(_, v)| v.abs())
        });
    let obj_max = matrix
        .col_objs
        .get(c)
        .into_iter()
        .flatten()
        .filter_map(|&(o, term_pos)| {
            matrix
                .objs
                .get(o)?
                .terms
                .get(term_pos)
                .map(|(_, v)| v.abs())
        });

    row_max
        .chain(obj_max)
        .max()
        .unwrap_or_else(num_bigint::BigInt::zero)
}

struct CoupledPlan {
    rows: Vec<(usize, num_bigint::BigInt)>,
    objs: Vec<(usize, num_bigint::BigInt)>,
}

fn plan_coupled_step(
    matrix: &exact::MatrixScalingState,
    c: usize,
    d: &num_bigint::BigInt,
    coeff_big: &num_bigint::BigInt,
    bound_big: &num_bigint::BigInt,
) -> Option<CoupledPlan> {
    let mut row_plan = Vec::new();
    for &(r, term_pos) in matrix.col_rows.get(c)? {
        let row = matrix.rows.get(r)?;
        let Some((_, v_c)) = row.terms.get(term_pos) else {
            continue;
        };
        let g = integer::gcd_bigint(d, &v_c.abs());
        if g == *d {
            continue;
        }
        let r_mul = d / &g;
        let coeff_ok = row.terms.iter().all(|(col, v)| {
            if *col == c {
                (v.abs() * &r_mul) / d <= *coeff_big
            } else {
                v.abs() * &r_mul <= *coeff_big
            }
        });
        if !coeff_ok {
            return None;
        }
        let side_ok = match &row.shape {
            exact::RowShape::Equal(v)
            | exact::RowShape::AtLeast(v)
            | exact::RowShape::AtMost(v) => (v.abs() * &r_mul) <= *bound_big,
            exact::RowShape::Between { lower, upper } => {
                (lower.abs() * &r_mul) <= *bound_big && (upper.abs() * &r_mul) <= *bound_big
            }
        };
        if !side_ok {
            return None;
        }
        row_plan.push((r, r_mul));
    }

    let mut obj_plan = Vec::new();
    for &(o, term_pos) in matrix.col_objs.get(c)? {
        let obj = matrix.objs.get(o)?;
        let Some((_, v_c)) = obj.terms.get(term_pos) else {
            continue;
        };
        let g = integer::gcd_bigint(d, &v_c.abs());
        if g == *d {
            continue;
        }
        let o_mul = d / &g;
        let coeff_ok = obj.terms.iter().all(|(col, v)| {
            if *col == c {
                (v.abs() * &o_mul) / d <= *coeff_big
            } else {
                v.abs() * &o_mul <= *coeff_big
            }
        });
        if !coeff_ok {
            return None;
        }
        obj_plan.push((o, o_mul));
    }

    Some(CoupledPlan {
        rows: row_plan,
        objs: obj_plan,
    })
}

fn apply_coupled_step(
    cols: &mut exact::ColumnScalingState,
    matrix: &mut exact::MatrixScalingState,
    c: usize,
    d: &num_bigint::BigInt,
    plan: &CoupledPlan,
) {
    for (r, r_mul) in &plan.rows {
        if let Some(row) = matrix.rows.get_mut(*r) {
            for (_, v) in &mut row.terms {
                *v *= r_mul;
            }
            match &mut row.shape {
                exact::RowShape::Equal(v)
                | exact::RowShape::AtLeast(v)
                | exact::RowShape::AtMost(v) => *v *= r_mul,
                exact::RowShape::Between { lower, upper } => {
                    *lower *= r_mul;
                    *upper *= r_mul;
                }
            }
        }
    }
    for (o, o_mul) in &plan.objs {
        if let Some(obj) = matrix.objs.get_mut(*o) {
            for (_, v) in &mut obj.terms {
                *v *= o_mul;
            }
            obj.mul *= o_mul;
        }
    }
    if let Some(rows_of_c) = matrix.col_rows.get(c) {
        for &(r, term_pos) in rows_of_c {
            if let Some(row) = matrix.rows.get_mut(r)
                && let Some((_, v)) = row.terms.get_mut(term_pos)
            {
                *v /= d;
            }
        }
    }
    if let Some(objs_of_c) = matrix.col_objs.get(c) {
        for &(o, term_pos) in objs_of_c {
            if let Some(obj) = matrix.objs.get_mut(o)
                && let Some((_, v)) = obj.terms.get_mut(term_pos)
            {
                *v /= d;
            }
        }
    }
    apply_col_scale(cols, c, d);
}
