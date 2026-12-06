//! Exact rational column-bound scaling, integer matrix construction, row/objective GCD
//! reduction, and row-relative decimal snapping.

use std::cmp::Ordering;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use milp_exact::{decimal, number};

use crate::{domain, raw, scale};

const SNAPPED_DROP_ORDER: i64 = -10;

#[derive(Clone)]
pub(super) struct ColumnScalingState {
    pub(super) scales: Vec<BigInt>,
    pub(super) lower: Vec<Option<BigInt>>,
    pub(super) upper: Vec<Option<BigInt>>,
    pub(super) kinds: Vec<raw::RawVarKind>,
    pub(super) names: Vec<String>,
}

#[derive(Clone)]
pub(super) enum RowShape {
    Equal(BigInt),
    AtLeast(BigInt),
    AtMost(BigInt),
    Between { lower: BigInt, upper: BigInt },
}

pub(super) struct MatrixScalingState {
    pub(super) row_terms: Vec<Vec<(usize, BigInt)>>,
    pub(super) row_shapes: Vec<RowShape>,
    pub(super) row_force_gcd: Vec<bool>,
    pub(super) obj_terms: Vec<Vec<(usize, BigInt)>>,
    pub(super) obj_mul: Vec<BigInt>,
    pub(super) obj_div: Vec<BigInt>,
    pub(super) obj_force_gcd: Vec<bool>,
    pub(super) col_rows: Vec<Vec<usize>>,
    pub(super) col_objs: Vec<Vec<usize>>,
}

pub(super) fn check_abort(abort: Option<&AtomicBool>) -> Result<(), scale::ScaleError> {
    if abort.is_some_and(|flag| flag.load(AtomicOrdering::Acquire)) {
        return Err(scale::ScaleError::Aborted);
    }

    Ok(())
}

pub(super) fn gcd_big(a: &BigInt, b: &BigInt) -> BigInt {
    let mut x = a.abs();
    let mut y = b.abs();
    while !y.is_zero() {
        let rem = x % &y;
        x = y;
        y = rem;
    }

    x
}

pub(super) fn lcm_big(a: &BigInt, b: &BigInt) -> BigInt {
    if a.is_zero() || b.is_zero() {
        return BigInt::zero();
    }
    let g = gcd_big(a, b);
    (a / &g).abs() * b.abs()
}

pub(super) fn big_within_i64(value: &BigInt, limit: i64) -> Option<i64> {
    value
        .to_i64()
        .filter(|v| v.unsigned_abs() <= limit.unsigned_abs())
}

pub(super) fn scale_columns(
    model: &raw::RawModel,
    compat: scale::CompatPolicy,
    abort: Option<&AtomicBool>,
) -> Result<ColumnScalingState, scale::ScaleError> {
    let num_cols = model.columns.len();
    let mut scales = Vec::with_capacity(num_cols);
    let mut lower = Vec::with_capacity(num_cols);
    let mut upper = Vec::with_capacity(num_cols);
    let mut kinds = Vec::with_capacity(num_cols);
    let mut names = Vec::with_capacity(num_cols);

    for (idx, col) in model.columns.iter().enumerate() {
        if idx & 0xFF == 0 {
            check_abort(abort)?;
        }

        let mut lo_dec = col.bounds.lower().cloned();
        let hi_dec = col.bounds.upper().cloned();
        if compat.zero_lower_neg_upper == scale::ZeroLowerNegUpper::FreeLower
            && lo_dec.as_ref().is_some_and(decimal::Decimal::is_zero)
            && hi_dec.as_ref().is_some_and(decimal::Decimal::is_negative)
        {
            lo_dec = None;
        }

        let lo_rat = lo_dec.as_ref().map(number::Rational::from_decimal);
        let hi_rat = hi_dec.as_ref().map(number::Rational::from_decimal);

        let (col_scale, scaled_lo, scaled_hi) = match col.kind {
            raw::RawVarKind::Integer => {
                let lo = lo_rat.as_ref().map(number::Rational::ceil_bigint);
                let hi = hi_rat.as_ref().map(number::Rational::floor_bigint);
                (BigInt::one(), lo, hi)
            }
            raw::RawVarKind::Continuous => {
                let mut col_denom_lcm = BigInt::one();
                for side in [&lo_rat, &hi_rat].into_iter().flatten() {
                    let big = side.to_big_rational();
                    if !big.denom().is_one() {
                        col_denom_lcm = lcm_big(&col_denom_lcm, big.denom());
                    }
                }
                let scale_rat = BigRational::from_integer(col_denom_lcm.clone());
                let lo = lo_rat.map(|r| (r.into_big_rational() * &scale_rat).to_integer());
                let hi = hi_rat.map(|r| (r.into_big_rational() * &scale_rat).to_integer());
                (col_denom_lcm, lo, hi)
            }
        };

        if let (Some(lo), Some(hi)) = (&scaled_lo, &scaled_hi)
            && lo > hi
        {
            return Err(scale::ScaleError::TriviallyInfeasible {
                column: col.name.clone(),
            });
        }

        scales.push(col_scale);
        lower.push(scaled_lo);
        upper.push(scaled_hi);
        kinds.push(col.kind);
        names.push(col.name.clone());
    }

    Ok(ColumnScalingState {
        scales,
        lower,
        upper,
        kinds,
        names,
    })
}

pub(super) fn build_integer_matrix(
    model: &raw::RawModel,
    cols: &ColumnScalingState,
    abort: Option<&AtomicBool>,
) -> Result<MatrixScalingState, scale::ScaleError> {
    let num_cols = model.columns.len();
    let num_rows = model.rows.len();
    let num_objs = model.objectives.len();

    let mut row_terms = Vec::with_capacity(num_rows);
    let mut row_shapes = Vec::with_capacity(num_rows);
    let mut row_force_gcd = Vec::with_capacity(num_rows);
    let mut col_rows = vec![Vec::new(); num_cols];

    for (r_idx, row) in model.rows.iter().enumerate() {
        if r_idx & 0x7F == 0 {
            check_abort(abort)?;
        }
        let mut lcm = BigInt::one();
        let mut rat_terms = Vec::with_capacity(row.terms.len());
        for (c, dec) in &row.terms {
            if dec.is_zero() {
                continue;
            }
            let Some(col_scale) = cols.scales.get(*c) else {
                continue;
            };
            let rat = number::Rational::from_decimal(dec).into_big_rational() / col_scale;
            if !rat.denom().is_one() {
                lcm = lcm_big(&lcm, rat.denom());
            }
            rat_terms.push((*c, rat));
        }
        let lo_rat = row
            .lower
            .as_ref()
            .map(|d| number::Rational::from_decimal(d).into_big_rational());
        let hi_rat = row
            .upper
            .as_ref()
            .map(|d| number::Rational::from_decimal(d).into_big_rational());
        for side in [&lo_rat, &hi_rat].into_iter().flatten() {
            if !side.denom().is_one() {
                lcm = lcm_big(&lcm, side.denom());
            }
        }

        let force_gcd = !lcm.is_one();
        let lcm_rat = BigRational::from_integer(lcm);
        let mut int_terms = Vec::with_capacity(rat_terms.len());
        for (c, rat) in rat_terms {
            let val = (rat * &lcm_rat).to_integer();
            if !val.is_zero() {
                int_terms.push((c, val));
                if let Some(list) = col_rows.get_mut(c) {
                    list.push(r_idx);
                }
            }
        }

        let lo_int = lo_rat.map(|r| (r * &lcm_rat).to_integer());
        let hi_int = hi_rat.map(|r| (r * &lcm_rat).to_integer());
        let shape = match (lo_int, hi_int) {
            (Some(lo), Some(hi)) if lo == hi => RowShape::Equal(lo),
            (Some(lo), Some(hi)) => RowShape::Between {
                lower: lo,
                upper: hi,
            },
            (Some(lo), None) => RowShape::AtLeast(lo),
            (None, Some(hi)) => RowShape::AtMost(hi),
            (None, None) => {
                return Err(scale::ScaleError::InvalidModel(
                    raw::RawError::InfiniteRow {
                        row: row.name.clone(),
                    },
                ));
            }
        };

        row_terms.push(int_terms);
        row_shapes.push(shape);
        row_force_gcd.push(force_gcd);
    }

    let mut obj_terms = Vec::with_capacity(num_objs);
    let mut obj_mul = Vec::with_capacity(num_objs);
    let mut obj_div = Vec::with_capacity(num_objs);
    let mut obj_force_gcd = Vec::with_capacity(num_objs);
    let mut col_objs = vec![Vec::new(); num_cols];

    for (o_idx, obj) in model.objectives.iter().enumerate() {
        check_abort(abort)?;
        let mut lcm = BigInt::one();
        let mut rat_terms = Vec::with_capacity(obj.terms.len());
        for (c, dec) in &obj.terms {
            if dec.is_zero() {
                continue;
            }
            let Some(col_scale) = cols.scales.get(*c) else {
                continue;
            };
            let mut rat = number::Rational::from_decimal(dec).into_big_rational() / col_scale;
            if obj.sense == raw::RawSense::Maximize {
                rat = -rat;
            }
            if !rat.denom().is_one() {
                lcm = lcm_big(&lcm, rat.denom());
            }
            rat_terms.push((*c, rat));
        }

        let force_gcd = !lcm.is_one();
        let lcm_rat = BigRational::from_integer(lcm.clone());
        let mut int_terms = Vec::with_capacity(rat_terms.len());
        for (c, rat) in rat_terms {
            let val = (rat * &lcm_rat).to_integer();
            if !val.is_zero() {
                int_terms.push((c, val));
                if let Some(list) = col_objs.get_mut(c) {
                    list.push(o_idx);
                }
            }
        }

        obj_terms.push(int_terms);
        obj_mul.push(lcm);
        obj_div.push(BigInt::one());
        obj_force_gcd.push(force_gcd);
    }

    Ok(MatrixScalingState {
        row_terms,
        row_shapes,
        row_force_gcd,
        obj_terms,
        obj_mul,
        obj_div,
        obj_force_gcd,
        col_rows,
        col_objs,
    })
}

pub(super) fn reduce_rows_and_objectives(matrix: &mut MatrixScalingState, reduce_all: bool) {
    let coeff_big = BigInt::from(domain::COEFFICIENT_LIMIT);
    let one = BigInt::one();

    for ((terms, shape), force) in matrix
        .row_terms
        .iter_mut()
        .zip(&mut matrix.row_shapes)
        .zip(&matrix.row_force_gcd)
    {
        let mut g = BigInt::zero();
        let mut max_abs = BigInt::zero();
        for (_, v) in terms.iter() {
            let av = v.abs();
            if av > max_abs {
                max_abs = av.clone();
            }
            if g != one {
                g = gcd_big(&g, &av);
            }
        }
        if !reduce_all && !*force && max_abs <= coeff_big {
            continue;
        }
        if g <= one {
            continue;
        }
        match shape {
            RowShape::Equal(v) | RowShape::AtLeast(v) | RowShape::AtMost(v) => {
                g = gcd_big(&g, v);
            }
            RowShape::Between { lower, upper } => {
                g = gcd_big(&g, lower);
                g = gcd_big(&g, upper);
            }
        }
        if g <= one {
            continue;
        }
        for (_, v) in terms.iter_mut() {
            *v /= &g;
        }
        match shape {
            RowShape::Equal(v) | RowShape::AtLeast(v) | RowShape::AtMost(v) => *v /= &g,
            RowShape::Between { lower, upper } => {
                *lower /= &g;
                *upper /= &g;
            }
        }
    }

    for (((terms, div), _mul), force) in matrix
        .obj_terms
        .iter_mut()
        .zip(&mut matrix.obj_div)
        .zip(&matrix.obj_mul)
        .zip(&matrix.obj_force_gcd)
    {
        let mut g = BigInt::zero();
        let mut max_abs = BigInt::zero();
        for (_, v) in terms.iter() {
            let av = v.abs();
            if av > max_abs {
                max_abs = av.clone();
            }
            if g != one {
                g = gcd_big(&g, &av);
            }
        }
        if !reduce_all && !*force && max_abs <= coeff_big {
            continue;
        }
        if g <= one {
            continue;
        }
        for (_, v) in terms.iter_mut() {
            *v /= &g;
        }
        *div *= &g;
    }
}

pub(super) fn snap_raw_model(
    model: &raw::RawModel,
    digits: scale::SnapDigits,
) -> Result<raw::RawModel, scale::ScaleError> {
    let columns = model
        .columns
        .iter()
        .map(|col| {
            let lo = col
                .bounds
                .lower()
                .map(|v| snap_own(v, digits))
                .transpose()?;
            let hi = col
                .bounds
                .upper()
                .map(|v| snap_own(v, digits))
                .transpose()?;
            Ok(raw::RawColumn::new(
                col.name.clone(),
                col.kind,
                raw::RawBounds::new(lo, hi),
            ))
        })
        .collect::<Result<Vec<_>, scale::ScaleError>>()?;

    let rows = model
        .rows
        .iter()
        .map(|row| {
            let max_order = row.terms.iter().filter_map(|(_, v)| decimal_order(v)).max();
            let quantum = max_order.map(|order| {
                order
                    .saturating_sub(i64::from(digits.get()))
                    .saturating_add(1)
            });
            let terms = row
                .terms
                .iter()
                .map(|(c, v)| Ok((*c, snap_with_quantum(v, quantum, digits)?)))
                .collect::<Result<Vec<_>, scale::ScaleError>>()?
                .into_iter()
                .filter(|(_, v)| !v.is_zero())
                .collect();
            let lo = row
                .lower
                .as_ref()
                .map(|v| snap_with_quantum(v, quantum, digits))
                .transpose()?;
            let hi = row
                .upper
                .as_ref()
                .map(|v| snap_with_quantum(v, quantum, digits))
                .transpose()?;
            Ok(raw::RawRow::new(row.name.clone(), terms, lo, hi)?)
        })
        .collect::<Result<Vec<_>, scale::ScaleError>>()?;

    let objectives = model
        .objectives
        .iter()
        .map(|obj| {
            let max_order = obj.terms.iter().filter_map(|(_, v)| decimal_order(v)).max();
            let quantum = max_order.map(|order| {
                order
                    .saturating_sub(i64::from(digits.get()))
                    .saturating_add(1)
            });
            let terms = obj
                .terms
                .iter()
                .map(|(c, v)| Ok((*c, snap_with_quantum(v, quantum, digits)?)))
                .collect::<Result<Vec<_>, scale::ScaleError>>()?
                .into_iter()
                .filter(|(_, v)| !v.is_zero())
                .collect();
            let constant = snap_own(&obj.constant, digits)?;
            Ok(raw::RawObjective::new(
                obj.name.clone(),
                obj.sense,
                terms,
                constant,
            ))
        })
        .collect::<Result<Vec<_>, scale::ScaleError>>()?;

    Ok(raw::RawModel::new(
        model.name.clone(),
        columns,
        rows,
        objectives,
    )?)
}

fn div_mod_floor_big(a: &BigInt, b: &BigInt) -> (BigInt, BigInt) {
    let q = a / b;
    let r = a % b;
    if !r.is_zero() && (r.is_negative() != b.is_negative()) {
        (q - BigInt::one(), r + b)
    } else {
        (q, r)
    }
}

fn decimal_order(value: &decimal::Decimal) -> Option<i64> {
    if value.is_zero() {
        return None;
    }
    let digits = i64::try_from(value.mantissa().abs().to_string().len()).ok()?;

    Some(
        digits
            .saturating_sub(1)
            .saturating_add(i64::from(value.exponent())),
    )
}

fn round_on_quantum(
    value: &decimal::Decimal,
    quantum_exp: i64,
) -> Result<decimal::Decimal, scale::ScaleError> {
    let places = quantum_exp.saturating_sub(i64::from(value.exponent()));
    if places <= 0 {
        return Ok(value.clone());
    }
    let length = value.mantissa().abs().to_string().len();
    let Some(places) = u32::try_from(places)
        .ok()
        .filter(|&p| usize::try_from(p).is_ok_and(|p| p <= length))
    else {
        return Ok(decimal::Decimal::integer(0));
    };
    let divisor = BigInt::from(10).pow(places);
    let (quotient, remainder) = div_mod_floor_big(&value.mantissa(), &divisor);
    let twice: BigInt = remainder * 2;
    let is_odd = !(&quotient % BigInt::from(2)).is_zero();
    let up = match twice.cmp(&divisor) {
        Ordering::Greater => true,
        Ordering::Equal => is_odd,
        Ordering::Less => false,
    };
    let multiple = if up { quotient + 1 } else { quotient };
    if multiple.is_zero() {
        return Ok(decimal::Decimal::integer(0));
    }

    decimal::Decimal::from_str(&format!("{multiple}e{quantum_exp}"))
        .map_err(|_| scale::ScaleError::ShiftOverflow)
}

fn snap_own(
    value: &decimal::Decimal,
    digits: scale::SnapDigits,
) -> Result<decimal::Decimal, scale::ScaleError> {
    let Some(order) = decimal_order(value) else {
        return Ok(value.clone());
    };
    if order <= SNAPPED_DROP_ORDER {
        return Ok(decimal::Decimal::integer(0));
    }
    let length = value.mantissa().abs().to_string().len();
    let short = u32::try_from(length).is_ok_and(|len| len <= digits.get());
    if value.exponent() >= 0 || short {
        return Ok(value.clone());
    }
    let quantum = order
        .saturating_sub(i64::from(digits.get()))
        .saturating_add(1);

    round_on_quantum(value, quantum)
}

fn snap_with_quantum(
    value: &decimal::Decimal,
    quantum: Option<i64>,
    digits: scale::SnapDigits,
) -> Result<decimal::Decimal, scale::ScaleError> {
    let Some(q) = quantum else {
        return snap_own(value, digits);
    };
    let rounded = round_on_quantum(value, q)?;
    if rounded == *value {
        return snap_own(value, digits);
    }

    match decimal_order(&rounded) {
        Some(order) if order <= SNAPPED_DROP_ORDER => Ok(decimal::Decimal::integer(0)),
        _ => Ok(rounded),
    }
}
