//! Row-relative decimal snapping for exact scaling.

use std::cmp::Ordering;
use std::str::FromStr;
use std::sync::atomic::AtomicBool;

use num_traits::{One as _, Signed as _, Zero as _};

use milp_exact::decimal;

use crate::scale::exact;
use crate::{raw, scale};

const SNAPPED_DROP_ORDER: i64 = -10;

type SnappedTerms = (Option<i64>, Vec<(usize, decimal::Decimal)>);

fn snap_terms(
    terms: &[(usize, decimal::Decimal)],
    digits: scale::SnapDigits,
) -> Result<SnappedTerms, scale::ScaleError> {
    let quantum = terms
        .iter()
        .filter_map(|(_, v)| decimal_order(v))
        .max()
        .map(|order| {
            order
                .saturating_sub(i64::from(digits.get()))
                .saturating_add(1)
        });
    let mut out = Vec::with_capacity(terms.len());
    for (c, v) in terms {
        let snapped = snap_with_quantum(v, quantum, digits)?;
        if !snapped.is_zero() {
            out.push((*c, snapped));
        }
    }
    Ok((quantum, out))
}

pub(crate) fn snap_raw_model(
    model: &raw::RawModel,
    digits: scale::SnapDigits,
    abort: Option<&AtomicBool>,
) -> Result<raw::RawModel, scale::ScaleError> {
    let mut columns = Vec::with_capacity(model.columns.len());
    for (idx, col) in model.columns.iter().enumerate() {
        if idx & 0xFF == 0 {
            exact::check_abort(abort)?;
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
            exact::check_abort(abort)?;
        }
        let (quantum, terms) = snap_terms(&row.terms, digits)?;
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
            exact::check_abort(abort)?;
        }
        let (_, terms) = snap_terms(&obj.terms, digits)?;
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
