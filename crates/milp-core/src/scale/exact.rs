//! Exact rational column-bound scaling, integer matrix construction, row/objective GCD
//! reduction, and row-relative decimal snapping.

use std::cmp::Ordering;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_exact::{decimal, integer, number};

use crate::{domain, raw, scale};

const SNAPPED_DROP_ORDER: i64 = -10;

#[derive(Clone)]
pub(super) struct ColumnScalingEntry {
    pub(super) scale: num_bigint::BigInt,
    pub(super) lower: Option<num_bigint::BigInt>,
    pub(super) upper: Option<num_bigint::BigInt>,
    pub(super) kind: raw::RawVarKind,
    pub(super) name: String,
}

#[derive(Clone)]
pub(super) struct ColumnScalingState {
    pub(super) entries: Vec<ColumnScalingEntry>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GcdPolicy {
    OnOverflow,
    Always,
}

#[derive(Clone)]
pub(super) enum RowShape {
    Equal(num_bigint::BigInt),
    AtLeast(num_bigint::BigInt),
    AtMost(num_bigint::BigInt),
    Between {
        lower: num_bigint::BigInt,
        upper: num_bigint::BigInt,
    },
}

pub(super) struct RowScalingEntry {
    pub(super) terms: Vec<(usize, num_bigint::BigInt)>,
    pub(super) shape: RowShape,
    pub(super) gcd: GcdPolicy,
}

pub(super) struct ObjectiveScalingEntry {
    pub(super) terms: Vec<(usize, num_bigint::BigInt)>,
    pub(super) mul: num_bigint::BigInt,
    pub(super) div: num_bigint::BigInt,
    pub(super) gcd: GcdPolicy,
}

pub(super) struct MatrixScalingState {
    pub(super) rows: Vec<RowScalingEntry>,
    pub(super) objs: Vec<ObjectiveScalingEntry>,
    pub(super) col_rows: Vec<Vec<(usize, usize)>>,
    pub(super) col_objs: Vec<Vec<(usize, usize)>>,
}

pub(super) fn check_abort(abort: Option<&AtomicBool>) -> Result<(), scale::ScaleError> {
    if abort.is_some_and(|flag| flag.load(AtomicOrdering::Acquire)) {
        return Err(scale::ScaleError::Aborted);
    }

    Ok(())
}

pub(super) fn big_within_i64(value: &num_bigint::BigInt, limit: i64) -> Option<i64> {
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
    let mut entries = Vec::with_capacity(num_cols);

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
                (num_bigint::BigInt::one(), lo, hi)
            }
            raw::RawVarKind::Continuous => {
                let mut col_denom_lcm = num_bigint::BigInt::one();
                for side in [&lo_rat, &hi_rat].into_iter().flatten() {
                    let big = side.to_big_rational();
                    if !big.denom().is_one() {
                        col_denom_lcm = integer::lcm_bigint(&col_denom_lcm, big.denom());
                    }
                }
                let scale_rat = num_rational::BigRational::from_integer(col_denom_lcm.clone());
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

        entries.push(ColumnScalingEntry {
            scale: col_scale,
            lower: scaled_lo,
            upper: scaled_hi,
            kind: col.kind,
            name: col.name.clone(),
        });
    }

    Ok(ColumnScalingState { entries })
}

pub(super) fn build_integer_matrix(
    model: &raw::RawModel,
    cols: &ColumnScalingState,
    abort: Option<&AtomicBool>,
) -> Result<MatrixScalingState, scale::ScaleError> {
    let num_cols = model.columns.len();
    let num_rows = model.rows.len();
    let num_objs = model.objectives.len();

    let mut rows = Vec::with_capacity(num_rows);
    let mut col_rows = vec![Vec::new(); num_cols];

    for (r_idx, row) in model.rows.iter().enumerate() {
        if r_idx & 0x7F == 0 {
            check_abort(abort)?;
        }
        let mut lcm = num_bigint::BigInt::one();
        let mut rat_terms = Vec::with_capacity(row.terms.len());
        for (c, dec) in &row.terms {
            if dec.is_zero() {
                continue;
            }
            let Some(col_entry) = cols.entries.get(*c) else {
                return Err(scale::ScaleError::InvalidModel(
                    raw::RawError::ColumnOutOfRange {
                        context: row.name.clone(),
                        column: *c,
                        num_columns: num_cols,
                    },
                ));
            };
            let rat = number::Rational::from_decimal(dec).into_big_rational() / &col_entry.scale;
            if !rat.denom().is_one() {
                lcm = integer::lcm_bigint(&lcm, rat.denom());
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
                lcm = integer::lcm_bigint(&lcm, side.denom());
            }
        }

        let gcd = if lcm.is_one() {
            GcdPolicy::OnOverflow
        } else {
            GcdPolicy::Always
        };
        let lcm_rat = num_rational::BigRational::from_integer(lcm);
        let mut int_terms = Vec::with_capacity(rat_terms.len());
        for (c, rat) in rat_terms {
            let val = (rat * &lcm_rat).to_integer();
            if !val.is_zero() {
                let term_pos = int_terms.len();
                int_terms.push((c, val));
                let Some(list) = col_rows.get_mut(c) else {
                    return Err(scale::ScaleError::InvalidModel(
                        raw::RawError::ColumnOutOfRange {
                            context: row.name.clone(),
                            column: c,
                            num_columns: num_cols,
                        },
                    ));
                };
                list.push((r_idx, term_pos));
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

        rows.push(RowScalingEntry {
            terms: int_terms,
            shape,
            gcd,
        });
    }

    let mut objs = Vec::with_capacity(num_objs);
    let mut col_objs = vec![Vec::new(); num_cols];

    for (o_idx, obj) in model.objectives.iter().enumerate() {
        check_abort(abort)?;
        let mut lcm = num_bigint::BigInt::one();
        let mut rat_terms = Vec::with_capacity(obj.terms.len());
        for (c, dec) in &obj.terms {
            if dec.is_zero() {
                continue;
            }
            let Some(col_entry) = cols.entries.get(*c) else {
                return Err(scale::ScaleError::InvalidModel(
                    raw::RawError::ColumnOutOfRange {
                        context: obj.name.clone(),
                        column: *c,
                        num_columns: num_cols,
                    },
                ));
            };
            let mut rat =
                number::Rational::from_decimal(dec).into_big_rational() / &col_entry.scale;
            if obj.sense == raw::RawSense::Maximize {
                rat = -rat;
            }
            if !rat.denom().is_one() {
                lcm = integer::lcm_bigint(&lcm, rat.denom());
            }
            rat_terms.push((*c, rat));
        }

        let gcd = if lcm.is_one() {
            GcdPolicy::OnOverflow
        } else {
            GcdPolicy::Always
        };
        let lcm_rat = num_rational::BigRational::from_integer(lcm.clone());
        let mut int_terms = Vec::with_capacity(rat_terms.len());
        for (c, rat) in rat_terms {
            let val = (rat * &lcm_rat).to_integer();
            if !val.is_zero() {
                let term_pos = int_terms.len();
                int_terms.push((c, val));
                let Some(list) = col_objs.get_mut(c) else {
                    return Err(scale::ScaleError::InvalidModel(
                        raw::RawError::ColumnOutOfRange {
                            context: obj.name.clone(),
                            column: c,
                            num_columns: num_cols,
                        },
                    ));
                };
                list.push((o_idx, term_pos));
            }
        }

        objs.push(ObjectiveScalingEntry {
            terms: int_terms,
            mul: lcm,
            div: num_bigint::BigInt::one(),
            gcd,
        });
    }

    Ok(MatrixScalingState {
        rows,
        objs,
        col_rows,
        col_objs,
    })
}

pub(super) fn reduce_rows_and_objectives(
    matrix: &mut MatrixScalingState,
    policy: GcdPolicy,
    abort: Option<&AtomicBool>,
) -> Result<(), scale::ScaleError> {
    let coeff_big = num_bigint::BigInt::from(domain::COEFFICIENT_LIMIT);
    let one = num_bigint::BigInt::one();
    let reduce_all = policy == GcdPolicy::Always;

    for (r_idx, row) in matrix.rows.iter_mut().enumerate() {
        if r_idx & 0x7F == 0 {
            check_abort(abort)?;
        }
        let mut g = num_bigint::BigInt::zero();
        let mut max_abs = num_bigint::BigInt::zero();
        for (_, v) in row.terms.iter() {
            let av = v.abs();
            if av > max_abs {
                max_abs = av.clone();
            }
            if g != one {
                g = integer::gcd_bigint(&g, &av);
            }
        }
        if !reduce_all && row.gcd == GcdPolicy::OnOverflow && max_abs <= coeff_big {
            continue;
        }
        if g <= one {
            continue;
        }
        match &row.shape {
            RowShape::Equal(v) | RowShape::AtLeast(v) | RowShape::AtMost(v) => {
                g = integer::gcd_bigint(&g, v);
            }
            RowShape::Between { lower, upper } => {
                g = integer::gcd_bigint(&g, lower);
                g = integer::gcd_bigint(&g, upper);
            }
        }
        if g <= one {
            continue;
        }
        for (_, v) in row.terms.iter_mut() {
            *v /= &g;
        }
        match &mut row.shape {
            RowShape::Equal(v) | RowShape::AtLeast(v) | RowShape::AtMost(v) => *v /= &g,
            RowShape::Between { lower, upper } => {
                *lower /= &g;
                *upper /= &g;
            }
        }
    }

    for (o_idx, obj) in matrix.objs.iter_mut().enumerate() {
        if o_idx & 0x7F == 0 {
            check_abort(abort)?;
        }
        let mut g = num_bigint::BigInt::zero();
        let mut max_abs = num_bigint::BigInt::zero();
        for (_, v) in obj.terms.iter() {
            let av = v.abs();
            if av > max_abs {
                max_abs = av.clone();
            }
            if g != one {
                g = integer::gcd_bigint(&g, &av);
            }
        }
        if !reduce_all && obj.gcd == GcdPolicy::OnOverflow && max_abs <= coeff_big {
            continue;
        }
        if g <= one {
            continue;
        }
        for (_, v) in obj.terms.iter_mut() {
            *v /= &g;
        }
        obj.div *= &g;
    }

    Ok(())
}

pub(super) fn snap_raw_model(
    model: &raw::RawModel,
    digits: scale::SnapDigits,
    abort: Option<&AtomicBool>,
) -> Result<raw::RawModel, scale::ScaleError> {
    let mut columns = Vec::with_capacity(model.columns.len());
    for (idx, col) in model.columns.iter().enumerate() {
        if idx & 0xFF == 0 {
            check_abort(abort)?;
        }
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
        columns.push(raw::RawColumn::new(
            col.name.clone(),
            col.kind,
            raw::RawBounds::new(lo, hi),
        ));
    }

    let mut rows = Vec::with_capacity(model.rows.len());
    for (idx, row) in model.rows.iter().enumerate() {
        if idx & 0x7F == 0 {
            check_abort(abort)?;
        }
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
        rows.push(raw::RawRow::new(row.name.clone(), terms, lo, hi)?);
    }

    let mut objectives = Vec::with_capacity(model.objectives.len());
    for (idx, obj) in model.objectives.iter().enumerate() {
        if idx & 0x7F == 0 {
            check_abort(abort)?;
        }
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
        objectives.push(raw::RawObjective::new(
            obj.name.clone(),
            obj.sense,
            terms,
            constant,
        ));
    }

    Ok(raw::RawModel::new(
        model.name.clone(),
        columns,
        rows,
        objectives,
    )?)
}

fn div_mod_floor_big(
    a: &num_bigint::BigInt,
    b: &num_bigint::BigInt,
) -> (num_bigint::BigInt, num_bigint::BigInt) {
    let q = a / b;
    let r = a % b;
    if !r.is_zero() && (r.is_negative() != b.is_negative()) {
        (q - num_bigint::BigInt::one(), r + b)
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
    let divisor = num_bigint::BigInt::from(10).pow(places);
    let (quotient, remainder) = div_mod_floor_big(&value.mantissa(), &divisor);
    let twice: num_bigint::BigInt = remainder * 2;
    let is_odd = !(&quotient % num_bigint::BigInt::from(2)).is_zero();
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
