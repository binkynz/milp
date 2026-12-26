//! Exact rational column-bound scaling, integer matrix construction, and row/objective GCD
//! reduction.

mod ratio;
pub(super) mod snap;

use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_exact::{decimal, integer, number};

use crate::{domain, raw, scale};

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

fn opt_small_ratio(dec: Option<&decimal::Decimal>) -> Option<Option<(i128, u128)>> {
    match dec {
        Some(v) => ratio::decimal_to_small_ratio(v).map(Some),
        None => Some(None),
    }
}

fn opt_scale_i128(side: Option<(i128, u128)>, lcm: u128) -> Option<Option<num_bigint::BigInt>> {
    match side {
        Some((n, d)) => ratio::scale_i128_by_lcm(n, d, lcm)
            .map(num_bigint::BigInt::from)
            .map(Some),
        None => Some(None),
    }
}

fn try_scale_continuous_small(
    lo_dec: Option<&decimal::Decimal>,
    hi_dec: Option<&decimal::Decimal>,
) -> Option<(
    num_bigint::BigInt,
    Option<num_bigint::BigInt>,
    Option<num_bigint::BigInt>,
)> {
    let lo_pair = opt_small_ratio(lo_dec)?;
    let hi_pair = opt_small_ratio(hi_dec)?;
    let lo_d = lo_pair.map_or(1_u128, |(_, d)| d);
    let hi_d = hi_pair.map_or(1_u128, |(_, d)| d);
    let lcm = integer::lcm_u128(lo_d, hi_d)?;
    if lcm == 1 {
        return Some((
            num_bigint::BigInt::one(),
            lo_pair.map(|(n, _)| num_bigint::BigInt::from(n)),
            hi_pair.map(|(n, _)| num_bigint::BigInt::from(n)),
        ));
    }
    Some((
        num_bigint::BigInt::from(lcm),
        opt_scale_i128(lo_pair, lcm)?,
        opt_scale_i128(hi_pair, lcm)?,
    ))
}

fn scale_continuous_big(
    lo_dec: Option<&decimal::Decimal>,
    hi_dec: Option<&decimal::Decimal>,
) -> (
    num_bigint::BigInt,
    Option<num_bigint::BigInt>,
    Option<num_bigint::BigInt>,
) {
    let lo_raw = lo_dec.map(|d| {
        number::Rational::from_decimal(d)
            .into_big_rational()
            .into_raw()
    });
    let hi_raw = hi_dec.map(|d| {
        number::Rational::from_decimal(d)
            .into_big_rational()
            .into_raw()
    });
    let mut lcm = num_bigint::BigInt::one();
    for (_, d) in [&lo_raw, &hi_raw].into_iter().flatten() {
        if !d.is_one() {
            lcm = integer::lcm_bigint(&lcm, d);
        }
    }
    let lo = lo_raw.map(|(n, d)| ratio::scale_big_by_lcm(n, &d, &lcm));
    let hi = hi_raw.map(|(n, d)| ratio::scale_big_by_lcm(n, &d, &lcm));
    (lcm, lo, hi)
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

        let mut lo_dec = col.bounds.lower();
        let hi_dec = col.bounds.upper();
        if compat.zero_lower_neg_upper == scale::ZeroLowerNegUpper::FreeLower
            && lo_dec.is_some_and(decimal::Decimal::is_zero)
            && hi_dec.is_some_and(decimal::Decimal::is_negative)
        {
            lo_dec = None;
        }

        let (col_scale, scaled_lo, scaled_hi) = match col.kind {
            raw::RawVarKind::Integer => {
                let lo = lo_dec.map(|d| number::Rational::from_decimal(d).ceil_bigint());
                let hi = hi_dec.map(|d| number::Rational::from_decimal(d).floor_bigint());
                (num_bigint::BigInt::one(), lo, hi)
            }
            raw::RawVarKind::Continuous => try_scale_continuous_small(lo_dec, hi_dec)
                .unwrap_or_else(|| scale_continuous_big(lo_dec, hi_dec)),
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

struct SmallTerm {
    col: usize,
    numer: i128,
    denom: u128,
}

struct BigTerm {
    col: usize,
    numer: num_bigint::BigInt,
    denom: num_bigint::BigInt,
}

fn fill_small_terms(
    terms: &[(usize, decimal::Decimal)],
    cols: &ColumnScalingState,
    negate: bool,
    scratch: &mut Vec<SmallTerm>,
) -> Option<u128> {
    scratch.clear();
    let mut lcm = 1_u128;
    for (c, dec) in terms {
        if dec.is_zero() {
            continue;
        }
        let col_entry = cols.entries.get(*c)?;
        let (n, d) = ratio::decimal_to_small_ratio(dec)?;
        let (rn, rd) = if col_entry.scale.is_one() {
            let rn = if negate { n.checked_neg()? } else { n };
            (rn, d)
        } else {
            let s = col_entry.scale.to_u128().filter(|&v| v > 0)?;
            let n_abs = n.unsigned_abs();
            // gcd(n_abs, d) == 1 by construction, so gcd(n_abs, d * s) == gcd(n_abs, s).
            let g = if n_abs == 1 {
                1
            } else {
                integer::gcd_u128(n_abs, s)
            };
            let (rn_abs, rs) = if g == 1 {
                (n_abs, s)
            } else {
                (n_abs / g, s / g)
            };
            let rd = if d == 1 { rs } else { d.checked_mul(rs)? };
            let rn = ratio::signed_u128_to_i128(rn_abs, (n < 0) ^ negate)?;
            (rn, rd)
        };
        if rd != 1 {
            lcm = integer::lcm_u128(lcm, rd)?;
        }
        scratch.push(SmallTerm {
            col: *c,
            numer: rn,
            denom: rd,
        });
    }
    Some(lcm)
}

fn finalize_small_terms(
    scratch: &[SmallTerm],
    lcm: u128,
) -> Option<Vec<(usize, num_bigint::BigInt)>> {
    let mut out = Vec::with_capacity(scratch.len());
    for term in scratch {
        let val = ratio::scale_i128_by_lcm(term.numer, term.denom, lcm)?;
        if val != 0 {
            out.push((term.col, num_bigint::BigInt::from(val)));
        }
    }
    Some(out)
}

fn try_build_small_row(
    row: &raw::RawRow,
    cols: &ColumnScalingState,
    scratch: &mut Vec<SmallTerm>,
) -> Option<RowScalingEntry> {
    let mut lcm = fill_small_terms(&row.terms, cols, false, scratch)?;
    let lo_pair = opt_small_ratio(row.lower.as_ref())?;
    let hi_pair = opt_small_ratio(row.upper.as_ref())?;
    for &(_, d) in [&lo_pair, &hi_pair].into_iter().flatten() {
        if d != 1 {
            lcm = integer::lcm_u128(lcm, d)?;
        }
    }
    let lo_int = opt_scale_i128(lo_pair, lcm)?;
    let hi_int = opt_scale_i128(hi_pair, lcm)?;
    let shape = shape_from_ints(lo_int, hi_int)?;
    let terms = finalize_small_terms(scratch, lcm)?;
    Some(RowScalingEntry {
        terms,
        shape,
        gcd: if lcm == 1 {
            GcdPolicy::OnOverflow
        } else {
            GcdPolicy::Always
        },
    })
}

fn try_build_small_obj(
    obj: &raw::RawObjective,
    cols: &ColumnScalingState,
    scratch: &mut Vec<SmallTerm>,
) -> Option<ObjectiveScalingEntry> {
    let is_max = obj.sense == raw::RawSense::Maximize;
    let lcm = fill_small_terms(&obj.terms, cols, is_max, scratch)?;
    let terms = finalize_small_terms(scratch, lcm)?;
    Some(ObjectiveScalingEntry {
        terms,
        mul: num_bigint::BigInt::from(lcm),
        div: num_bigint::BigInt::one(),
        gcd: if lcm == 1 {
            GcdPolicy::OnOverflow
        } else {
            GcdPolicy::Always
        },
    })
}

fn scale_big_terms(
    context: &str,
    terms: &[(usize, decimal::Decimal)],
    cols: &ColumnScalingState,
    negate: bool,
    lcm: &mut num_bigint::BigInt,
) -> Result<Vec<BigTerm>, scale::ScaleError> {
    let num_cols = cols.entries.len();
    let mut big_terms = Vec::with_capacity(terms.len());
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
        let (mut numer, mut denom) = number::Rational::from_decimal(dec)
            .into_big_rational()
            .into_raw();
        if !col_entry.scale.is_one() {
            // gcd(|numer|, denom) == 1 by construction, so gcd(|numer|, denom * scale) == gcd(|numer|, scale).
            let g = integer::gcd_bigint(&numer, &col_entry.scale);
            if g.is_one() {
                denom *= &col_entry.scale;
            } else {
                numer /= &g;
                denom *= &col_entry.scale / &g;
            }
        }
        if negate {
            numer = -numer;
        }
        if !denom.is_one() {
            *lcm = integer::lcm_bigint(lcm, &denom);
        }
        big_terms.push(BigTerm {
            col: *c,
            numer,
            denom,
        });
    }
    Ok(big_terms)
}

fn finalize_big_terms(
    big_terms: Vec<BigTerm>,
    lcm: &num_bigint::BigInt,
) -> Vec<(usize, num_bigint::BigInt)> {
    big_terms
        .into_iter()
        .filter_map(|term| {
            let val = ratio::scale_big_by_lcm(term.numer, &term.denom, lcm);
            (!val.is_zero()).then_some((term.col, val))
        })
        .collect()
}

pub(super) fn build_integer_matrix(
    model: &raw::RawModel,
    cols: &ColumnScalingState,
    abort: Option<&AtomicBool>,
) -> Result<MatrixScalingState, scale::ScaleError> {
    let mut rows = Vec::with_capacity(model.rows.len());
    let mut scratch = Vec::new();
    for (r_idx, row) in model.rows.iter().enumerate() {
        if r_idx & 0x7F == 0 {
            check_abort(abort)?;
        }
        if let Some(entry) = try_build_unit_row(row, cols) {
            rows.push(entry);
            continue;
        }
        if let Some(entry) = try_build_small_row(row, cols, &mut scratch) {
            rows.push(entry);
            continue;
        }
        let mut lcm = num_bigint::BigInt::one();
        let big_terms = scale_big_terms(&row.name, &row.terms, cols, false, &mut lcm)?;
        let lo_raw = row.lower.as_ref().map(|d| {
            number::Rational::from_decimal(d)
                .into_big_rational()
                .into_raw()
        });
        let hi_raw = row.upper.as_ref().map(|d| {
            number::Rational::from_decimal(d)
                .into_big_rational()
                .into_raw()
        });
        for (_, d) in [&lo_raw, &hi_raw].into_iter().flatten() {
            if !d.is_one() {
                lcm = integer::lcm_bigint(&lcm, d);
            }
        }
        let is_unit = lcm.is_one();
        let terms = finalize_big_terms(big_terms, &lcm);
        let lo_int = lo_raw.map(|(n, d)| ratio::scale_big_by_lcm(n, &d, &lcm));
        let hi_int = hi_raw.map(|(n, d)| ratio::scale_big_by_lcm(n, &d, &lcm));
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
        if let Some(entry) = try_build_small_obj(obj, cols, &mut scratch) {
            objs.push(entry);
            continue;
        }
        let mut lcm = num_bigint::BigInt::one();
        let is_max = obj.sense == raw::RawSense::Maximize;
        let big_terms = scale_big_terms(&obj.name, &obj.terms, cols, is_max, &mut lcm)?;
        let is_unit = lcm.is_one();
        let terms = finalize_big_terms(big_terms, &lcm);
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
