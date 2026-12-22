//! Spec finalization, free-side steering checks, large-RHS constant splitting, and slack/surplus
//! row normalization.

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_exact::number;

use crate::scale::exact;
use crate::{domain, raw, scale};

const CONST_SPLIT_MAG: i64 = 1_i64 << 28;

pub(super) fn finalize_spec(
    model: &raw::RawModel,
    cols: exact::ColumnScalingState,
    matrix: exact::MatrixScalingState,
) -> Result<scale::ScaledSpec, scale::ScaleError> {
    let mut columns = Vec::with_capacity(cols.entries.len());
    for (idx, col) in cols.entries.iter().enumerate() {
        let name = col.name.as_str();
        let kind = col.kind;
        let lo_big = col.lower.as_ref();
        let hi_big = col.upper.as_ref();
        let lower_side = match lo_big {
            None => domain::Endpoint::Free,
            Some(v) => {
                let bound = exact::big_within_i64(v, domain::BOUND_LIMIT).ok_or_else(|| {
                    scale::ScaleError::Unrepresentable {
                        what: "column bound",
                        name: name.to_owned(),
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
                        name: name.to_owned(),
                        value: v.to_string(),
                    }
                })?;
                domain::Endpoint::Finite(bound)
            }
        };
        let bounds = domain::Bounds::steered(lower_side, upper_side)?;
        columns.push(scale::ScaledColumn {
            name: name.to_owned(),
            kind,
            bounds,
            lower_side,
            upper_side,
            role: scale::ColumnRole::Original(idx),
        });
    }

    let mut scaled_row_terms: Vec<Vec<(usize, domain::Coefficient)>> =
        Vec::with_capacity(matrix.rows.len());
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
            converted.push((*c, domain::Coefficient::new(val)?));
        }
        scaled_row_terms.push(converted);
    }

    let mut objectives = Vec::with_capacity(matrix.objs.len());
    for (o_idx, obj) in matrix.objs.iter().enumerate() {
        let raw_obj = model.objectives.get(o_idx);
        let obj_name = raw_obj.map_or("", |o| o.name.as_str());
        let sense = raw_obj.map_or(raw::RawSense::Minimize, |o| o.sense);
        let mut converted = Vec::with_capacity(obj.terms.len());
        for (c, v) in &obj.terms {
            if v.is_zero() {
                continue;
            }
            let val = exact::big_within_i64(v, domain::COEFFICIENT_LIMIT).ok_or_else(|| {
                scale::ScaleError::Unrepresentable {
                    what: "cost",
                    name: obj_name.to_owned(),
                    value: v.to_string(),
                }
            })?;
            converted.push((*c, domain::Coefficient::new(val)?));
        }
        objectives.push(scale::ScaledObjective {
            name: obj_name.to_owned(),
            original_sense: sense,
            terms: converted,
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
    let bound_big = num_bigint::BigInt::from(domain::BOUND_LIMIT);
    let two_bound_big = &bound_big * 2;
    let split_big = num_bigint::BigInt::from(CONST_SPLIT_MAG);

    match shape {
        exact::RowShape::Equal(side) => {
            let (q, rem) = split_side(row_name, &side)?;
            if q != 0 {
                let u_col = ensure_const_col(columns, const_col)?;
                terms.push((u_col, domain::Coefficient::new(-q)?));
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
                terms.push((u_col, domain::Coefficient::new(-q_i64)?));
            }

            Ok(domain::Range::between(lo_i64, hi_i64)?)
        }
        exact::RowShape::AtMost(hi) => {
            let split = hi.abs() > bound_big;
            let rem = if split {
                let (q, rem) = split_side(row_name, &hi)?;
                if q != 0 {
                    let u_col = ensure_const_col(columns, const_col)?;
                    terms.push((u_col, domain::Coefficient::new(-q)?));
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
            terms.push((s_col, domain::Coefficient::new(slack_coeff)?));

            Ok(domain::Range::Equal(rem))
        }
        exact::RowShape::AtLeast(lo) => {
            let split = lo.abs() > bound_big;
            let rem = if split {
                let (q, rem) = split_side(row_name, &lo)?;
                if q != 0 {
                    let u_col = ensure_const_col(columns, const_col)?;
                    terms.push((u_col, domain::Coefficient::new(-q)?));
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
            terms.push((s_col, domain::Coefficient::new(-slack_coeff)?));

            Ok(domain::Range::Equal(rem))
        }
    }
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
