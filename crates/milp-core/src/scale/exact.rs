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

fn decimal_to_i128_unit(dec: &decimal::Decimal) -> Option<i128> {
    let m = dec.mantissa_i128()?;
    if m == 0 {
        return Some(0);
    }
    let exp = dec.exponent();
    (exp >= 0)
        .then(|| 10_i128.checked_pow(exp.unsigned_abs()))
        .flatten()?
        .checked_mul(m)
}

fn try_build_unit_terms(
    terms: &[(usize, decimal::Decimal)],
    cols: &ColumnScalingState,
    negate: bool,
) -> Option<Vec<(usize, num_bigint::BigInt)>> {
    terms
        .iter()
        .filter(|(_, d)| !d.is_zero())
        .map(|&(c, ref dec)| {
            if !cols.entries.get(c)?.scale.is_one() {
                return None;
            }
            let raw = decimal_to_i128_unit(dec)?;
            let val = if negate { raw.checked_neg()? } else { raw };
            Some((c, num_bigint::BigInt::from(val)))
        })
        .collect()
}

fn shape_from_ints(
    lo: Option<num_bigint::BigInt>,
    hi: Option<num_bigint::BigInt>,
) -> Option<RowShape> {
    match (lo, hi) {
        (Some(l), Some(h)) if l == h => Some(RowShape::Equal(l)),
        (Some(l), Some(h)) => Some(RowShape::Between { lower: l, upper: h }),
        (Some(l), None) => Some(RowShape::AtLeast(l)),
        (None, Some(h)) => Some(RowShape::AtMost(h)),
        (None, None) => None,
    }
}

fn try_build_unit_row(row: &raw::RawRow, cols: &ColumnScalingState) -> Option<RowScalingEntry> {
    let parse_side = |s: &Option<decimal::Decimal>| match s {
        Some(d) => decimal_to_i128_unit(d).map(Some),
        None => Some(None),
    };
    let shape = shape_from_ints(
        parse_side(&row.lower)?.map(Into::into),
        parse_side(&row.upper)?.map(Into::into),
    )?;
    let terms = try_build_unit_terms(&row.terms, cols, false)?;
    Some(RowScalingEntry {
        terms,
        shape,
        gcd: GcdPolicy::OnOverflow,
    })
}

fn try_build_unit_obj(
    obj: &raw::RawObjective,
    cols: &ColumnScalingState,
) -> Option<ObjectiveScalingEntry> {
    let terms = try_build_unit_terms(&obj.terms, cols, obj.sense == raw::RawSense::Maximize)?;
    Some(ObjectiveScalingEntry {
        terms,
        mul: num_bigint::BigInt::one(),
        div: num_bigint::BigInt::one(),
        gcd: GcdPolicy::OnOverflow,
    })
}

fn scale_rat_terms(
    context: &str,
    terms: &[(usize, decimal::Decimal)],
    cols: &ColumnScalingState,
    negate: bool,
    lcm: &mut num_bigint::BigInt,
) -> Result<Vec<(usize, num_rational::BigRational)>, scale::ScaleError> {
    let num_cols = cols.entries.len();
    let mut rat_terms = Vec::with_capacity(terms.len());
    for (c, dec) in terms {
        if dec.is_zero() {
            continue;
        }
        let Some(col_entry) = cols.entries.get(*c) else {
            return Err(scale::ScaleError::InvalidModel(
                raw::RawError::ColumnOutOfRange {
                    context: context.to_owned(),
                    column: *c,
                    num_columns: num_cols,
                },
            ));
        };
        let mut rat = number::Rational::from_decimal(dec).into_big_rational() / &col_entry.scale;
        if negate {
            rat = -rat;
        }
        if !rat.denom().is_one() {
            *lcm = integer::lcm_bigint(lcm, rat.denom());
        }
        rat_terms.push((*c, rat));
    }
    Ok(rat_terms)
}

fn scale_rat_val(
    rat: num_rational::BigRational,
    lcm_rat: Option<&num_rational::BigRational>,
) -> num_bigint::BigInt {
    match lcm_rat {
        None => rat.into_raw().0,
        Some(scale) => (rat * scale).to_integer(),
    }
}

fn finalize_int_terms(
    rat_terms: Vec<(usize, num_rational::BigRational)>,
    lcm_rat: Option<&num_rational::BigRational>,
) -> Vec<(usize, num_bigint::BigInt)> {
    rat_terms
        .into_iter()
        .filter_map(|(c, rat)| {
            let val = scale_rat_val(rat, lcm_rat);
            (!val.is_zero()).then_some((c, val))
        })
        .collect()
}

pub(super) fn build_integer_matrix(
    model: &raw::RawModel,
    cols: &ColumnScalingState,
    abort: Option<&AtomicBool>,
) -> Result<MatrixScalingState, scale::ScaleError> {
    let mut rows = Vec::with_capacity(model.rows.len());
    for (r_idx, row) in model.rows.iter().enumerate() {
        if r_idx & 0x7F == 0 {
            check_abort(abort)?;
        }
        if let Some(entry) = try_build_unit_row(row, cols) {
            rows.push(entry);
            continue;
        }
        let mut lcm = num_bigint::BigInt::one();
        let rat_terms = scale_rat_terms(&row.name, &row.terms, cols, false, &mut lcm)?;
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
        let is_unit = lcm.is_one();
        let lcm_rat = (!is_unit).then(|| num_rational::BigRational::from_integer(lcm));
        let terms = finalize_int_terms(rat_terms, lcm_rat.as_ref());
        let lo_int = lo_rat.map(|r| scale_rat_val(r, lcm_rat.as_ref()));
        let hi_int = hi_rat.map(|r| scale_rat_val(r, lcm_rat.as_ref()));
        let shape = shape_from_ints(lo_int, hi_int).ok_or_else(|| {
            scale::ScaleError::InvalidModel(raw::RawError::InfiniteRow {
                row: row.name.clone(),
            })
        })?;
        rows.push(RowScalingEntry {
            terms,
            shape,
            gcd: if is_unit {
                GcdPolicy::OnOverflow
            } else {
                GcdPolicy::Always
            },
        });
    }

    let mut objs = Vec::with_capacity(model.objectives.len());
    for obj in &model.objectives {
        check_abort(abort)?;
        if let Some(entry) = try_build_unit_obj(obj, cols) {
            objs.push(entry);
            continue;
        }
        let mut lcm = num_bigint::BigInt::one();
        let is_max = obj.sense == raw::RawSense::Maximize;
        let rat_terms = scale_rat_terms(&obj.name, &obj.terms, cols, is_max, &mut lcm)?;
        let is_unit = lcm.is_one();
        let lcm_rat = (!is_unit).then(|| num_rational::BigRational::from_integer(lcm.clone()));
        let terms = finalize_int_terms(rat_terms, lcm_rat.as_ref());
        objs.push(ObjectiveScalingEntry {
            terms,
            mul: lcm,
            div: num_bigint::BigInt::one(),
            gcd: if is_unit {
                GcdPolicy::OnOverflow
            } else {
                GcdPolicy::Always
            },
        });
    }

    Ok(MatrixScalingState {
        rows,
        objs,
        col_rows: Vec::new(),
        col_objs: Vec::new(),
    })
}

fn build_incidence<'a>(
    num_cols: usize,
    label: &str,
    entries: impl Iterator<Item = (usize, &'a [(usize, num_bigint::BigInt)])>,
) -> Result<Vec<Vec<(usize, usize)>>, scale::ScaleError> {
    let mut lists = vec![Vec::new(); num_cols];
    for (idx, terms) in entries {
        for (term_pos, (c, _)) in terms.iter().enumerate() {
            let Some(list) = lists.get_mut(*c) else {
                return Err(scale::ScaleError::InvalidModel(
                    raw::RawError::ColumnOutOfRange {
                        context: format!("{label} {idx}"),
                        column: *c,
                        num_columns: num_cols,
                    },
                ));
            };
            list.push((idx, term_pos));
        }
    }
    Ok(lists)
}

pub(super) fn ensure_column_incidence(
    matrix: &mut MatrixScalingState,
    num_cols: usize,
) -> Result<(), scale::ScaleError> {
    if !matrix.col_rows.is_empty() || !matrix.col_objs.is_empty() {
        return Ok(());
    }
    matrix.col_rows = build_incidence(
        num_cols,
        "row",
        matrix
            .rows
            .iter()
            .enumerate()
            .map(|(i, r)| (i, r.terms.as_slice())),
    )?;
    matrix.col_objs = build_incidence(
        num_cols,
        "objective",
        matrix
            .objs
            .iter()
            .enumerate()
            .map(|(i, o)| (i, o.terms.as_slice())),
    )?;
    Ok(())
}

fn max_abs_exceeds(terms: &[(usize, num_bigint::BigInt)], limit: &num_bigint::BigInt) -> bool {
    let limit_mag = limit.magnitude();
    terms.iter().any(|(_, v)| v.magnitude() > limit_mag)
}

fn terms_gcd(
    terms: &[(usize, num_bigint::BigInt)],
    one: &num_bigint::BigInt,
) -> num_bigint::BigInt {
    let mut g = num_bigint::BigInt::zero();
    for (_, v) in terms {
        g = integer::gcd_bigint(&g, v);
        if g == *one {
            break;
        }
    }
    g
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
        if !reduce_all
            && row.gcd == GcdPolicy::OnOverflow
            && !max_abs_exceeds(&row.terms, &coeff_big)
        {
            continue;
        }
        let mut g = terms_gcd(&row.terms, &one);
        if g <= one {
            continue;
        }
        g = match &row.shape {
            RowShape::Equal(v) | RowShape::AtLeast(v) | RowShape::AtMost(v) => {
                integer::gcd_bigint(&g, v)
            }
            RowShape::Between { lower, upper } => {
                integer::gcd_bigint(&integer::gcd_bigint(&g, lower), upper)
            }
        };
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
        if !reduce_all
            && obj.gcd == GcdPolicy::OnOverflow
            && !max_abs_exceeds(&obj.terms, &coeff_big)
        {
            continue;
        }
        let g = terms_gcd(&obj.terms, &one);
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
            check_abort(abort)?;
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
