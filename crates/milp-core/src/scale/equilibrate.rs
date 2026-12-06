//! Coupled continuous column/row scaling, free-side steering, large-RHS constant splitting,
//! and slack/surplus normalization.

use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use milp_exact::{integer, number};

use crate::scale::exact;
use crate::{domain, raw, scale};

const CONST_SPLIT_MAG: i64 = 1_i64 << 28;

pub(super) fn matrix_exceeds_coeff_limit(matrix: &exact::MatrixScalingState) -> bool {
    let coeff_big = BigInt::from(domain::COEFFICIENT_LIMIT);
    matrix
        .rows
        .iter()
        .map(|row| &row.terms)
        .chain(matrix.objs.iter().map(|obj| &obj.terms))
        .flat_map(|terms| terms.iter())
        .any(|(_, v)| v.abs() > coeff_big)
}

pub(super) fn run_coupled_column_scaling(
    cols: &mut exact::ColumnScalingState,
    matrix: &mut exact::MatrixScalingState,
    abort: Option<&AtomicBool>,
) -> Result<(), scale::ScaleError> {
    let num_cols = cols.entries.len();
    let coeff_big = BigInt::from(domain::COEFFICIENT_LIMIT);
    let bound_big = BigInt::from(domain::BOUND_LIMIT);

    // Pass 1: column GCD reduction on continuous columns exceeding COEFFICIENT_LIMIT.
    let mut col_gcds = vec![BigInt::zero(); num_cols];
    let mut col_max = vec![BigInt::zero(); num_cols];
    for terms in matrix
        .rows
        .iter()
        .map(|row| &row.terms)
        .chain(matrix.objs.iter().map(|obj| &obj.terms))
    {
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

    let mut col_divs = vec![BigInt::one(); num_cols];
    for (c, (g, max_abs)) in col_gcds.iter().zip(&col_max).enumerate() {
        let is_cont = cols
            .entries
            .get(c)
            .is_some_and(|entry| entry.kind.is_continuous());
        if !is_cont || *max_abs <= coeff_big || *g <= BigInt::one() {
            continue;
        }
        let need = (max_abs + &coeff_big - BigInt::one()) / &coeff_big;
        let max_b = col_max_bound(cols, c);
        let max_s = if max_b.is_zero() {
            g.clone()
        } else {
            &bound_big / &max_b
        };
        let mut cur = BigInt::one();
        let mut rem = g.clone();
        for factor in [10_u32, 2, 5, 3, 7] {
            let bf = BigInt::from(factor);
            while cur < need && (&rem % &bf).is_zero() && (&cur * &bf) <= max_s {
                cur *= &bf;
                rem /= &bf;
            }
        }
        let div = if cur >= need {
            cur
        } else if *g <= max_s {
            g.clone()
        } else {
            cur
        };
        if div > BigInt::one() {
            if let Some(slot) = col_divs.get_mut(c) {
                *slot = div.clone();
            }
            apply_col_scale(cols, c, &div);
        }
    }
    for terms in matrix
        .rows
        .iter_mut()
        .map(|row| &mut row.terms)
        .chain(matrix.objs.iter_mut().map(|obj| &mut obj.terms))
    {
        for (c, val) in terms {
            if let Some(d) = col_divs.get(*c)
                && *d > BigInt::one()
            {
                *val /= d;
            }
        }
    }

    // Pass 2: exact row and objective GCD reduction.
    exact::reduce_rows_and_objectives(matrix, exact::GcdPolicy::Always);

    // Pass 3: coupled (row-multiply, col-divide) relaxation over [10, 2, 5].
    for _ in 0..32 {
        exact::check_abort(abort)?;
        let mut offending_cols = BTreeSet::new();
        for terms in matrix
            .rows
            .iter()
            .map(|row| &row.terms)
            .chain(matrix.objs.iter().map(|obj| &obj.terms))
        {
            for (c, val) in terms {
                if val.abs() > coeff_big
                    && cols
                        .entries
                        .get(*c)
                        .is_some_and(|entry| entry.kind.is_continuous())
                {
                    offending_cols.insert(*c);
                }
            }
        }
        if offending_cols.is_empty() {
            break;
        }

        let mut progress = false;
        for c in offending_cols {
            for base in [10_u32, 2, 5] {
                let d = BigInt::from(base);
                loop {
                    let max_abs_c = max_col_entry(matrix, c);
                    if max_abs_c <= coeff_big {
                        break;
                    }
                    let max_b = col_max_bound(cols, c);
                    if !max_b.is_zero() && (&max_b * &d) > bound_big {
                        break;
                    }
                    if let Some((row_plan, obj_plan)) =
                        plan_coupled_step(matrix, c, &d, &coeff_big, &bound_big)
                    {
                        apply_coupled_step(cols, matrix, c, &d, &row_plan, &obj_plan);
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
        exact::reduce_rows_and_objectives(matrix, exact::GcdPolicy::Always);
    }

    Ok(())
}

pub(super) fn finalize_spec(
    model: &raw::RawModel,
    cols: exact::ColumnScalingState,
    matrix: exact::MatrixScalingState,
) -> Result<scale::ScaledSpec, scale::ScaleError> {
    let mut columns = Vec::with_capacity(cols.entries.len());
    for (idx, col) in cols.entries.iter().enumerate() {
        let name = col.name.clone();
        let kind = col.kind;
        let lo_big = col.lower.as_ref();
        let hi_big = col.upper.as_ref();
        let lower_side = match lo_big {
            None => domain::Endpoint::Free,
            Some(v) => {
                let bound = exact::big_within_i64(v, domain::BOUND_LIMIT).ok_or_else(|| {
                    scale::ScaleError::Unrepresentable {
                        what: "column bound",
                        name: name.clone(),
                        value: v.to_string(),
                    }
                })?;
                domain::Endpoint::Finite(bound)
            }
        };
        let upper_side = match hi_big {
            None => domain::Endpoint::Free,
            Some(v) => {
                let bound = exact::big_within_i64(v, domain::BOUND_LIMIT).ok_or_else(|| {
                    scale::ScaleError::Unrepresentable {
                        what: "column bound",
                        name: name.clone(),
                        value: v.to_string(),
                    }
                })?;
                domain::Endpoint::Finite(bound)
            }
        };
        let bounds = domain::Bounds::steered(lower_side, upper_side)?;
        columns.push(scale::ScaledColumn {
            name,
            kind,
            bounds,
            lower_side,
            upper_side,
            role: scale::ColumnRole::Original(idx),
        });
    }

    let mut scaled_row_terms: Vec<Vec<(usize, i64)>> = Vec::with_capacity(matrix.rows.len());
    for (r_idx, row) in matrix.rows.iter().enumerate() {
        let row_name = model.rows.get(r_idx).map_or("", |r| r.name.as_str());
        let mut converted = Vec::with_capacity(row.terms.len());
        for (c, v) in &row.terms {
            if v.is_zero() {
                continue;
            }
            let val = exact::big_within_i64(v, domain::COEFFICIENT_LIMIT).ok_or_else(|| {
                scale::ScaleError::Unrepresentable {
                    what: "coefficient",
                    name: row_name.to_owned(),
                    value: v.to_string(),
                }
            })?;
            converted.push((*c, val));
        }
        scaled_row_terms.push(converted);
    }

    let mut objectives = Vec::with_capacity(matrix.objs.len());
    for (o_idx, obj) in matrix.objs.iter().enumerate() {
        let raw_obj = model.objectives.get(o_idx);
        let obj_name = raw_obj.map_or_else(String::new, |o| o.name.clone());
        let sense = raw_obj.map_or(raw::RawSense::Minimize, |o| o.sense);
        let mut converted = Vec::with_capacity(obj.terms.len());
        for (c, v) in &obj.terms {
            if v.is_zero() {
                continue;
            }
            let val = exact::big_within_i64(v, domain::COEFFICIENT_LIMIT).ok_or_else(|| {
                scale::ScaleError::Unrepresentable {
                    what: "cost",
                    name: obj_name.clone(),
                    value: v.to_string(),
                }
            })?;
            converted.push((*c, domain::Coefficient::new(val)?));
        }
        objectives.push(scale::ScaledObjective {
            name: obj_name,
            original_sense: sense,
            terms: converted,
        });
    }

    let mut const_col: Option<usize> = None;
    let mut rows = Vec::with_capacity(scaled_row_terms.len());
    for (r_idx, (mut terms, row_entry)) in scaled_row_terms.into_iter().zip(matrix.rows).enumerate()
    {
        let shape = row_entry.shape;
        let row_name = model
            .rows
            .get(r_idx)
            .map_or_else(String::new, |r| r.name.clone());
        let activity = compute_row_activity(&columns, &terms);
        let range = if row_needs_normalization(&shape, activity) {
            normalize_row(
                r_idx,
                &row_name,
                shape,
                &mut terms,
                &mut columns,
                &mut const_col,
            )?
        } else {
            shape_to_range(&row_name, shape)?
        };

        let checked_terms = terms
            .into_iter()
            .filter(|(_, v)| *v != 0)
            .map(|(c, v)| Ok((c, domain::Coefficient::new(v)?)))
            .collect::<Result<Vec<_>, scale::ScaleError>>()?;

        rows.push(scale::ScaledRow {
            name: row_name,
            terms: checked_terms,
            range,
        });
    }

    let column_scales = cols
        .entries
        .into_iter()
        .map(|entry| number::Rational::from_big(BigRational::from_integer(entry.scale)))
        .collect();
    let obj_rescales = matrix
        .objs
        .into_iter()
        .zip(&model.objectives)
        .map(|(obj, raw_obj)| {
            let sigma = number::Rational::from_big(BigRational::new(obj.mul, obj.div));
            let constant = number::Rational::from_decimal(&raw_obj.constant);
            scale::ObjectiveRescale::new(raw_obj.sense, sigma, constant)
        })
        .collect();

    Ok(scale::ScaledSpec {
        name: model.name.clone(),
        columns,
        rows,
        objectives,
        rescale: scale::Rescale::new(column_scales, obj_rescales),
    })
}

fn round_div_big(side: &BigInt, divisor: i64) -> BigInt {
    let div_big = BigInt::from(divisor);
    let half = BigInt::from(divisor / 2);
    if side.is_negative() {
        -(((-side) + &half) / &div_big)
    } else {
        (side + &half) / &div_big
    }
}

fn col_max_bound(cols: &exact::ColumnScalingState, c: usize) -> BigInt {
    let Some(entry) = cols.entries.get(c) else {
        return BigInt::zero();
    };
    entry
        .lower
        .as_ref()
        .map(BigInt::abs)
        .into_iter()
        .chain(entry.upper.as_ref().map(BigInt::abs))
        .max()
        .unwrap_or_else(BigInt::zero)
}

fn apply_col_scale(cols: &mut exact::ColumnScalingState, c: usize, factor: &BigInt) {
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

fn max_col_entry(matrix: &exact::MatrixScalingState, c: usize) -> BigInt {
    let row_max = matrix
        .col_rows
        .get(c)
        .into_iter()
        .flatten()
        .filter_map(|&r| {
            matrix
                .rows
                .get(r)?
                .terms
                .iter()
                .find(|(col, _)| *col == c)
                .map(|(_, v)| v.abs())
        });
    let obj_max = matrix
        .col_objs
        .get(c)
        .into_iter()
        .flatten()
        .filter_map(|&o| {
            matrix
                .objs
                .get(o)?
                .terms
                .iter()
                .find(|(col, _)| *col == c)
                .map(|(_, v)| v.abs())
        });

    row_max.chain(obj_max).max().unwrap_or_else(BigInt::zero)
}

fn plan_coupled_step(
    matrix: &exact::MatrixScalingState,
    c: usize,
    d: &BigInt,
    coeff_big: &BigInt,
    bound_big: &BigInt,
) -> Option<(Vec<(usize, BigInt)>, Vec<(usize, BigInt)>)> {
    let mut row_plan = Vec::new();
    for &r in matrix.col_rows.get(c)? {
        let row = matrix.rows.get(r)?;
        let Some((_, v_c)) = row.terms.iter().find(|(col, _)| *col == c) else {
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
    for &o in matrix.col_objs.get(c)? {
        let obj = matrix.objs.get(o)?;
        let Some((_, v_c)) = obj.terms.iter().find(|(col, _)| *col == c) else {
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

    Some((row_plan, obj_plan))
}

fn apply_coupled_step(
    cols: &mut exact::ColumnScalingState,
    matrix: &mut exact::MatrixScalingState,
    c: usize,
    d: &BigInt,
    row_plan: &[(usize, BigInt)],
    obj_plan: &[(usize, BigInt)],
) {
    for (r, r_mul) in row_plan {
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
    for (o, o_mul) in obj_plan {
        if let Some(obj) = matrix.objs.get_mut(*o) {
            for (_, v) in &mut obj.terms {
                *v *= o_mul;
            }
            obj.mul *= o_mul;
        }
    }
    if let Some(rows_of_c) = matrix.col_rows.get(c) {
        for &r in rows_of_c {
            if let Some(row) = matrix.rows.get_mut(r)
                && let Some((_, v)) = row.terms.iter_mut().find(|(col, _)| *col == c)
            {
                *v /= d;
            }
        }
    }
    if let Some(objs_of_c) = matrix.col_objs.get(c) {
        for &o in objs_of_c {
            if let Some(obj) = matrix.objs.get_mut(o)
                && let Some((_, v)) = obj.terms.iter_mut().find(|(col, _)| *col == c)
            {
                *v /= d;
            }
        }
    }
    apply_col_scale(cols, c, d);
}

#[derive(Clone, Copy)]
struct RowActivity {
    lower: i128,
    upper: i128,
    steers_lower: bool,
    steers_upper: bool,
}

fn compute_row_activity(
    columns: &[scale::ScaledColumn],
    terms: &[(usize, i64)],
) -> Option<RowActivity> {
    let mut lower = 0_i128;
    let mut upper = 0_i128;
    let mut steers_lower = false;
    let mut steers_upper = false;
    for &(col, value) in terms {
        let column = columns.get(col)?;
        let at_lo = i128::from(value).checked_mul(i128::from(column.bounds.lower()))?;
        let at_hi = i128::from(value).checked_mul(i128::from(column.bounds.upper()))?;
        lower = lower.checked_add(at_lo.min(at_hi))?;
        upper = upper.checked_add(at_lo.max(at_hi))?;
        let (to_lo, to_hi) = if value < 0 {
            (column.upper_side.is_free(), column.lower_side.is_free())
        } else {
            (column.lower_side.is_free(), column.upper_side.is_free())
        };
        steers_lower |= to_lo;
        steers_upper |= to_hi;
    }

    Some(RowActivity {
        lower,
        upper,
        steers_lower,
        steers_upper,
    })
}

fn row_needs_normalization(shape: &exact::RowShape, activity: Option<RowActivity>) -> bool {
    let Some(act) = activity else {
        return true;
    };
    let limit = i128::from(domain::BOUND_LIMIT);
    let to_steered_i64 =
        |v: &BigInt| -> Option<i64> { exact::big_within_i64(v, domain::BOUND_LIMIT) };
    let (own_lo, own_hi) = match shape {
        exact::RowShape::Equal(v) => {
            let Some(v) = to_steered_i64(v) else {
                return true;
            };
            (Some(v), Some(v))
        }
        exact::RowShape::AtLeast(v) => {
            let Some(v) = to_steered_i64(v) else {
                return true;
            };
            (Some(v), None)
        }
        exact::RowShape::AtMost(v) => {
            let Some(v) = to_steered_i64(v) else {
                return true;
            };
            (None, Some(v))
        }
        exact::RowShape::Between { lower, upper } => {
            let (Some(lo), Some(hi)) = (to_steered_i64(lower), to_steered_i64(upper)) else {
                return true;
            };
            (Some(lo), Some(hi))
        }
    };

    let req_lo = own_lo.map_or(act.lower, i128::from);
    let req_hi = own_hi.map_or(act.upper, i128::from);
    let mut lower = req_lo.max(act.lower);
    let mut upper = req_hi.min(act.upper);
    if lower > upper && req_lo > act.upper && act.steers_upper {
        upper = lower;
    } else if lower > upper && req_hi < act.lower && act.steers_lower {
        lower = upper;
    }
    if lower > upper {
        return false;
    }

    let st_lo = act.steers_lower && own_lo.is_none_or(|own| i128::from(own) < act.lower);
    let st_hi = act.steers_upper && own_hi.is_none_or(|own| i128::from(own) > act.upper);
    let sat_lo = if st_lo {
        lower.clamp(-limit, limit)
    } else {
        lower
    };
    let sat_hi = if st_hi {
        upper.clamp(-limit, limit)
    } else {
        upper
    };

    sat_lo.abs() > limit || sat_hi.abs() > limit
}

fn ensure_const_col(
    columns: &mut Vec<scale::ScaledColumn>,
    const_col: &mut Option<usize>,
) -> Result<usize, scale::ScaleError> {
    if let Some(idx) = *const_col {
        return Ok(idx);
    }
    let idx = columns.len();
    columns.push(scale::ScaledColumn {
        name: format!("__const_split_{idx}"),
        kind: raw::RawVarKind::Continuous,
        bounds: domain::Bounds::fixed(CONST_SPLIT_MAG)?,
        lower_side: domain::Endpoint::Finite(CONST_SPLIT_MAG),
        upper_side: domain::Endpoint::Finite(CONST_SPLIT_MAG),
        role: scale::ColumnRole::ConstSplit,
    });
    *const_col = Some(idx);

    Ok(idx)
}

fn alloc_slack_col(
    columns: &mut Vec<scale::ScaledColumn>,
    prefix: &str,
    row_idx: usize,
    role: scale::ColumnRole,
) -> Result<usize, scale::ScaleError> {
    let idx = columns.len();
    let lower_side = domain::Endpoint::Finite(0);
    let upper_side = domain::Endpoint::Free;
    columns.push(scale::ScaledColumn {
        name: format!("{prefix}_{row_idx}"),
        kind: raw::RawVarKind::Continuous,
        bounds: domain::Bounds::steered(lower_side, upper_side)?,
        lower_side,
        upper_side,
        role,
    });

    Ok(idx)
}

fn split_side(row_name: &str, side: &BigInt) -> Result<(i64, i64), scale::ScaleError> {
    let split_big = BigInt::from(CONST_SPLIT_MAG);
    let q = round_div_big(side, CONST_SPLIT_MAG);
    let q_i64 = exact::big_within_i64(&q, domain::COEFFICIENT_LIMIT).ok_or_else(|| {
        scale::ScaleError::Unrepresentable {
            what: "row side",
            name: row_name.to_owned(),
            value: side.to_string(),
        }
    })?;
    let rem = side - &q * &split_big;
    let rem_i64 = exact::big_within_i64(&rem, domain::BOUND_LIMIT).ok_or_else(|| {
        scale::ScaleError::Unrepresentable {
            what: "row side",
            name: row_name.to_owned(),
            value: side.to_string(),
        }
    })?;

    Ok((q_i64, rem_i64))
}

fn row_slack_scale(terms: &[(usize, i64)]) -> i64 {
    let mut min_mag: Option<u32> = None;
    for &(_, value) in terms {
        let abs = value.unsigned_abs();
        if abs == 0 {
            continue;
        }
        let mag = 63 - abs.leading_zeros();
        min_mag = Some(min_mag.map_or(mag, |m| m.min(mag)));
    }
    let shift = min_mag.unwrap_or(0).min(30);

    1_i64 << shift
}

fn normalize_row(
    r_idx: usize,
    row_name: &str,
    shape: exact::RowShape,
    terms: &mut Vec<(usize, i64)>,
    columns: &mut Vec<scale::ScaledColumn>,
    const_col: &mut Option<usize>,
) -> Result<domain::Range, scale::ScaleError> {
    let bound_big = BigInt::from(domain::BOUND_LIMIT);
    let two_bound_big = &bound_big * 2;
    let split_big = BigInt::from(CONST_SPLIT_MAG);

    match shape {
        exact::RowShape::Equal(side) => {
            let (q, rem) = split_side(row_name, &side)?;
            if q != 0 {
                let u_col = ensure_const_col(columns, const_col)?;
                terms.push((u_col, -q));
            }
            Ok(domain::Range::Equal(rem))
        }
        exact::RowShape::Between { lower, upper } => {
            let span = &upper - &lower;
            if span > two_bound_big {
                return Err(scale::ScaleError::Unrepresentable {
                    what: "row range",
                    name: row_name.to_owned(),
                    value: span.to_string(),
                });
            }
            let mid = (&lower + &upper) >> 1;
            let q = round_div_big(&mid, CONST_SPLIT_MAG);
            let q_i64 = exact::big_within_i64(&q, domain::COEFFICIENT_LIMIT).ok_or_else(|| {
                scale::ScaleError::Unrepresentable {
                    what: "row side",
                    name: row_name.to_owned(),
                    value: mid.to_string(),
                }
            })?;
            let shift = &q * &split_big;
            let new_lo = &lower - &shift;
            let new_hi = &upper - &shift;
            let lo_i64 = exact::big_within_i64(&new_lo, domain::BOUND_LIMIT).ok_or_else(|| {
                scale::ScaleError::Unrepresentable {
                    what: "row side",
                    name: row_name.to_owned(),
                    value: lower.to_string(),
                }
            })?;
            let hi_i64 = exact::big_within_i64(&new_hi, domain::BOUND_LIMIT).ok_or_else(|| {
                scale::ScaleError::Unrepresentable {
                    what: "row side",
                    name: row_name.to_owned(),
                    value: upper.to_string(),
                }
            })?;
            if q_i64 != 0 {
                let u_col = ensure_const_col(columns, const_col)?;
                terms.push((u_col, -q_i64));
            }

            Ok(domain::Range::between(lo_i64, hi_i64)?)
        }
        exact::RowShape::AtMost(hi) => {
            let split = hi.abs() > bound_big;
            let rem = if split {
                let (q, rem) = split_side(row_name, &hi)?;
                if q != 0 {
                    let u_col = ensure_const_col(columns, const_col)?;
                    terms.push((u_col, -q));
                }
                rem
            } else {
                exact::big_within_i64(&hi, domain::BOUND_LIMIT).ok_or_else(|| {
                    scale::ScaleError::Unrepresentable {
                        what: "row side",
                        name: row_name.to_owned(),
                        value: hi.to_string(),
                    }
                })?
            };
            let slack_coeff = if split { 1 } else { row_slack_scale(terms) };
            let s_col = alloc_slack_col(
                columns,
                "__slack",
                r_idx,
                scale::ColumnRole::Slack { row: r_idx },
            )?;
            terms.push((s_col, slack_coeff));

            Ok(domain::Range::Equal(rem))
        }
        exact::RowShape::AtLeast(lo) => {
            let split = lo.abs() > bound_big;
            let rem = if split {
                let (q, rem) = split_side(row_name, &lo)?;
                if q != 0 {
                    let u_col = ensure_const_col(columns, const_col)?;
                    terms.push((u_col, -q));
                }
                rem
            } else {
                exact::big_within_i64(&lo, domain::BOUND_LIMIT).ok_or_else(|| {
                    scale::ScaleError::Unrepresentable {
                        what: "row side",
                        name: row_name.to_owned(),
                        value: lo.to_string(),
                    }
                })?
            };
            let slack_coeff = if split { 1 } else { row_slack_scale(terms) };
            let s_col = alloc_slack_col(
                columns,
                "__surplus",
                r_idx,
                scale::ColumnRole::Surplus { row: r_idx },
            )?;
            terms.push((s_col, -slack_coeff));

            Ok(domain::Range::Equal(rem))
        }
    }
}

fn shape_to_range(
    row_name: &str,
    shape: exact::RowShape,
) -> Result<domain::Range, scale::ScaleError> {
    let check = |v: &BigInt| {
        v.to_i64()
            .ok_or_else(|| scale::ScaleError::Unrepresentable {
                what: "row side",
                name: row_name.to_owned(),
                value: v.to_string(),
            })
    };

    match shape {
        exact::RowShape::Equal(v) => Ok(domain::Range::Equal(check(&v)?)),
        exact::RowShape::AtLeast(v) => Ok(domain::Range::AtLeast(check(&v)?)),
        exact::RowShape::AtMost(v) => Ok(domain::Range::AtMost(check(&v)?)),
        exact::RowShape::Between { lower, upper } => {
            Ok(domain::Range::between(check(&lower)?, check(&upper)?)?)
        }
    }
}
