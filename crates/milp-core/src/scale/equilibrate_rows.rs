//! Spec finalization, free-side steering checks, large-RHS constant splitting, and slack/surplus
//! row normalization.

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_exact::number;

use crate::scale::exact;
use crate::{domain, raw, scale};

const CONST_SPLIT_MAG: i64 = 1_i64 << 28;

/// Narrows `value` to `i64` within `limit`, or refuses it by naming the original `reported` value.
fn fit_i64(
    value: &num_bigint::BigInt,
    limit: i64,
    what: &'static str,
    name: &str,
    reported: &num_bigint::BigInt,
) -> Result<i64, scale::ScaleError> {
    exact::big_within_i64(value, limit).ok_or_else(|| scale::ScaleError::Unrepresentable {
        what,
        name: name.to_owned(),
        value: reported.to_string(),
    })
}

fn fit_terms(
    terms: &[(usize, num_bigint::BigInt)],
    what: &'static str,
    name: &str,
) -> Result<Vec<(usize, domain::Coefficient)>, scale::ScaleError> {
    let mut converted = Vec::with_capacity(terms.len());
    for (c, v) in terms {
        if v.is_zero() {
            continue;
        }
        let val = fit_i64(v, domain::COEFFICIENT_LIMIT, what, name, v)?;
        converted.push((*c, domain::Coefficient::new(val)?));
    }

    Ok(converted)
}

pub(super) fn finalize_spec(
    model: &raw::RawModel,
    cols: exact::ColumnScalingState,
    matrix: exact::MatrixScalingState,
) -> Result<scale::ScaledSpec, scale::ScaleError> {
    let mut columns = Vec::with_capacity(cols.entries.len());
    for (idx, col) in cols.entries.iter().enumerate() {
        let side = |bound: &Option<num_bigint::BigInt>| match bound {
            None => Ok(domain::Endpoint::Free),
            Some(v) => fit_i64(v, domain::BOUND_LIMIT, "column bound", &col.name, v)
                .map(domain::Endpoint::Finite),
        };
        let lower_side = side(&col.lower)?;
        let upper_side = side(&col.upper)?;
        columns.push(scale::ScaledColumn {
            name: col.name.clone(),
            kind: col.kind,
            bounds: domain::Bounds::steered(lower_side, upper_side)?,
            lower_side,
            upper_side,
            role: scale::ColumnRole::Original(idx),
        });
    }

    let mut scaled_row_terms: Vec<Vec<(usize, domain::Coefficient)>> =
        Vec::with_capacity(matrix.rows.len());
    for (r_idx, row) in matrix.rows.iter().enumerate() {
        let row_name = model.rows.get(r_idx).map_or("", |r| r.name.as_str());
        scaled_row_terms.push(fit_terms(&row.terms, "coefficient", row_name)?);
    }

    let mut objectives = Vec::with_capacity(matrix.objs.len());
    for (o_idx, obj) in matrix.objs.iter().enumerate() {
        let raw_obj = model.objectives.get(o_idx);
        let obj_name = raw_obj.map_or("", |o| o.name.as_str());
        objectives.push(scale::ScaledObjective {
            name: obj_name.to_owned(),
            original_sense: raw_obj.map_or(raw::RawSense::Minimize, |o| o.sense),
            terms: fit_terms(&obj.terms, "cost", obj_name)?,
        });
    }

    let mut const_col: Option<usize> = None;
    let mut rows = Vec::with_capacity(scaled_row_terms.len());
    for (r_idx, (mut terms, row_entry)) in scaled_row_terms.into_iter().zip(matrix.rows).enumerate()
    {
        let shape = row_entry.shape;
        let row_name = model.rows.get(r_idx).map_or("", |r| r.name.as_str());
        let activity = compute_row_activity(&columns, &terms);
        let range = if row_needs_normalization(&shape, activity) {
            normalize_row(
                r_idx,
                row_name,
                shape,
                &mut terms,
                &mut columns,
                &mut const_col,
            )?
        } else {
            shape_to_range(row_name, shape)?
        };

        rows.push(scale::ScaledRow {
            name: row_name.to_owned(),
            terms,
            range,
        });
    }

    let column_scales = cols
        .entries
        .into_iter()
        .map(|entry| {
            if entry.scale.is_one() {
                number::Rational::one()
            } else if let Some(s) = entry.scale.to_i128() {
                number::Rational::from(s)
            } else {
                number::Rational::from_big(num_rational::BigRational::from_integer(entry.scale))
            }
        })
        .collect();
    let obj_rescales = matrix
        .objs
        .into_iter()
        .zip(&model.objectives)
        .map(|(obj, raw_obj)| {
            let sigma = if obj.mul.is_one() && obj.div.is_one() {
                number::Rational::one()
            } else {
                number::Rational::from_big(num_rational::BigRational::new(obj.mul, obj.div))
            };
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

fn round_div_big(side: &num_bigint::BigInt, divisor: i64) -> num_bigint::BigInt {
    let div_big = num_bigint::BigInt::from(divisor);
    let half = num_bigint::BigInt::from(divisor / 2);
    if side.is_negative() {
        -(((-side) + &half) / &div_big)
    } else {
        (side + &half) / &div_big
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SideSteering {
    Exact,
    Steered,
}

impl SideSteering {
    fn from_free(free: bool) -> SideSteering {
        if free {
            SideSteering::Steered
        } else {
            SideSteering::Exact
        }
    }

    fn is_steered(self) -> bool {
        matches!(self, SideSteering::Steered)
    }
}

#[derive(Clone, Copy)]
struct RowActivity {
    lower: i128,
    upper: i128,
    lower_steering: SideSteering,
    upper_steering: SideSteering,
}

fn compute_row_activity(
    columns: &[scale::ScaledColumn],
    terms: &[(usize, domain::Coefficient)],
) -> Option<RowActivity> {
    let mut lower = 0_i128;
    let mut upper = 0_i128;
    let mut lower_free = false;
    let mut upper_free = false;
    for &(col, coeff) in terms {
        let value = coeff.get();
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
        lower_free |= to_lo;
        upper_free |= to_hi;
    }

    Some(RowActivity {
        lower,
        upper,
        lower_steering: SideSteering::from_free(lower_free),
        upper_steering: SideSteering::from_free(upper_free),
    })
}

fn row_needs_normalization(shape: &exact::RowShape, activity: Option<RowActivity>) -> bool {
    let Some(act) = activity else {
        return true;
    };
    let limit = i128::from(domain::BOUND_LIMIT);
    let to_steered_i64 =
        |v: &num_bigint::BigInt| -> Option<i64> { exact::big_within_i64(v, domain::BOUND_LIMIT) };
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
    if lower > upper && req_lo > act.upper && act.upper_steering.is_steered() {
        upper = lower;
    } else if lower > upper && req_hi < act.lower && act.lower_steering.is_steered() {
        lower = upper;
    }
    if lower > upper {
        return false;
    }

    let st_lo =
        act.lower_steering.is_steered() && own_lo.is_none_or(|own| i128::from(own) < act.lower);
    let st_hi =
        act.upper_steering.is_steered() && own_hi.is_none_or(|own| i128::from(own) > act.upper);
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

fn split_side(row_name: &str, side: &num_bigint::BigInt) -> Result<(i64, i64), scale::ScaleError> {
    let split_big = num_bigint::BigInt::from(CONST_SPLIT_MAG);
    let q = round_div_big(side, CONST_SPLIT_MAG);
    let q_i64 = fit_i64(&q, domain::COEFFICIENT_LIMIT, "row side", row_name, side)?;
    let rem = side - &q * &split_big;
    let rem_i64 = fit_i64(&rem, domain::BOUND_LIMIT, "row side", row_name, side)?;

    Ok((q_i64, rem_i64))
}

fn row_slack_scale(terms: &[(usize, domain::Coefficient)]) -> i64 {
    let mut min_mag: Option<u32> = None;
    for &(_, coeff) in terms {
        let abs = coeff.get().unsigned_abs();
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
    terms: &mut Vec<(usize, domain::Coefficient)>,
    columns: &mut Vec<scale::ScaledColumn>,
    const_col: &mut Option<usize>,
) -> Result<domain::Range, scale::ScaleError> {
    let two_bound_big = num_bigint::BigInt::from(domain::BOUND_LIMIT) * 2;
    let split_big = num_bigint::BigInt::from(CONST_SPLIT_MAG);

    match shape {
        exact::RowShape::Equal(side) => {
            let (q, rem) = split_side(row_name, &side)?;
            push_const_term(-q, terms, columns, const_col)?;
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
            let q_i64 = fit_i64(&q, domain::COEFFICIENT_LIMIT, "row side", row_name, &mid)?;
            let shift = &q * &split_big;
            let fit_side = |side: &num_bigint::BigInt| {
                fit_i64(
                    &(side - &shift),
                    domain::BOUND_LIMIT,
                    "row side",
                    row_name,
                    side,
                )
            };
            let lo_i64 = fit_side(&lower)?;
            let hi_i64 = fit_side(&upper)?;
            push_const_term(-q_i64, terms, columns, const_col)?;

            Ok(domain::Range::between(lo_i64, hi_i64)?)
        }
        exact::RowShape::AtMost(hi) => {
            let (rem, magnitude) = fit_one_sided(row_name, &hi, terms, columns, const_col)?;
            let role = scale::ColumnRole::Slack { row: r_idx };
            let s_col = alloc_slack_col(columns, "__slack", r_idx, role)?;
            terms.push((s_col, domain::Coefficient::new(magnitude)?));

            Ok(domain::Range::Equal(rem))
        }
        exact::RowShape::AtLeast(lo) => {
            let (rem, magnitude) = fit_one_sided(row_name, &lo, terms, columns, const_col)?;
            let role = scale::ColumnRole::Surplus { row: r_idx };
            let s_col = alloc_slack_col(columns, "__surplus", r_idx, role)?;
            terms.push((s_col, domain::Coefficient::new(-magnitude)?));

            Ok(domain::Range::Equal(rem))
        }
    }
}

/// Appends `coeff` times the shared constant column to `terms`, unless `coeff` is zero.
fn push_const_term(
    coeff: i64,
    terms: &mut Vec<(usize, domain::Coefficient)>,
    columns: &mut Vec<scale::ScaledColumn>,
    const_col: &mut Option<usize>,
) -> Result<(), scale::ScaleError> {
    if coeff != 0 {
        let u_col = ensure_const_col(columns, const_col)?;
        terms.push((u_col, domain::Coefficient::new(coeff)?));
    }

    Ok(())
}

/// Fits the single `side` of a row, splitting it over the constant column when it is past the bound
/// limit, and returns it with the coefficient magnitude for the row's slack.
fn fit_one_sided(
    row_name: &str,
    side: &num_bigint::BigInt,
    terms: &mut Vec<(usize, domain::Coefficient)>,
    columns: &mut Vec<scale::ScaledColumn>,
    const_col: &mut Option<usize>,
) -> Result<(i64, i64), scale::ScaleError> {
    if side.abs() > num_bigint::BigInt::from(domain::BOUND_LIMIT) {
        let (q, rem) = split_side(row_name, side)?;
        push_const_term(-q, terms, columns, const_col)?;
        return Ok((rem, 1));
    }
    let fitted = fit_i64(side, domain::BOUND_LIMIT, "row side", row_name, side)?;

    Ok((fitted, row_slack_scale(terms)))
}

fn shape_to_range(
    row_name: &str,
    shape: exact::RowShape,
) -> Result<domain::Range, scale::ScaleError> {
    let check = |v: &num_bigint::BigInt| {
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
