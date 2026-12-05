//! Free-side published LP lowering and exact published-bound comparators for Netlib and MIPLIB
//! benchmarks.
//!
//! `PublishedMps` lowers a parsed MPS LP into exact scaled integers by powers of ten per row and
//! column while preserving every free column side as a steering bound at `±2^53`, so no artificial
//! finite box can ever alter the LP optimum.

use num_bigint::BigInt;
use num_integer::Integer as _;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_exact::decimal;
use milp_format::{instance, mps};

/// Structural shape metrics of a published LP file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PublishedShape {
    pub rows: usize,
    pub columns: usize,
    pub nonzeros: usize,
    pub free_lower: usize,
    pub free_both: usize,
    pub open_upper: usize,
    pub ranges: usize,
}

/// Errors returned when lowering a published LP file into integer coordinates.
#[derive(Debug, Error)]
pub enum PublishedError {
    #[error(transparent)]
    Mps(#[from] mps::Error),
    #[error("model has no objective row")]
    NoObjective,
    #[error("decimal shift overflow")]
    ShiftOverflow,
    #[error("unrepresentable: {what} of {name} is {value}, beyond engine limit")]
    Unrepresentable {
        what: &'static str,
        name: String,
        value: String,
    },
}

/// Published MPS LP lowered into exact integer coordinates with free sides flagged for steering.
#[derive(Clone, Debug)]
pub struct PublishedMps {
    pub instance: instance::Instance,
    /// Per column `(free_lower, free_upper)` flags.
    pub free: Vec<(bool, bool)>,
    /// Power of ten applied to the objective row.
    pub scale: i32,
    /// Additional rational factor `(obj_mul / obj_div)` applied to the objective row beyond `10^scale`.
    pub obj_factor: BigRational,
    pub sense: mps::Sense,
    pub constant: decimal::Decimal,
    pub shape: PublishedShape,
}

impl PublishedMps {
    /// Steering stand-in bound magnitude (`2^53`).
    pub const STEERING: i64 = 1 << 53;
    const COEFFICIENT: i64 = 1 << 46;

    /// Lowers a parsed [`mps::Mps`] into a steered integer [`PublishedMps`].
    pub fn read(original: &mps::Mps) -> Result<PublishedMps, PublishedError> {
        match Self::read_direct(original) {
            Ok(mps) => Ok(mps),
            Err(PublishedError::Unrepresentable { .. }) => Self::read_scaled(original),
            Err(err) => Err(err),
        }
    }

    fn read_direct(original: &mps::Mps) -> Result<PublishedMps, PublishedError> {
        let objective = original.objective().ok_or(PublishedError::NoObjective)?;
        let mut renumber: Vec<Option<usize>> = Vec::with_capacity(original.rows().len());
        let mut kept_rows: Vec<(usize, &mps::Row)> = Vec::with_capacity(original.rows().len());
        for (index, row) in original.rows().iter().enumerate() {
            if index == objective || row.kind != mps::Kind::Free {
                renumber.push(Some(kept_rows.len()));
                kept_rows.push((index, row));
            } else {
                renumber.push(None);
            }
        }
        let kept_objective = renumber
            .get(objective)
            .copied()
            .flatten()
            .ok_or(PublishedError::NoObjective)?;

        let boxes = original.boxes()?;
        let mut column_places: Vec<i32> = Vec::with_capacity(boxes.len());
        for (lower, upper) in &boxes {
            let places = lower
                .iter()
                .chain(upper)
                .map(decimal::Decimal::decimals)
                .max()
                .unwrap_or(0);
            column_places.push(i32::try_from(places).map_err(|_| PublishedError::ShiftOverflow)?);
        }

        let mut row_places = vec![0_u32; kept_rows.len()];
        let mut row_nnz = vec![0_usize; kept_rows.len()];
        for (column, &places) in original.columns().iter().zip(&column_places) {
            for entry in &column.entries {
                if entry.value.is_zero() {
                    continue;
                }
                let Some(kept) = renumber.get(entry.row).copied().flatten() else {
                    continue;
                };
                let decimals = if places == 0 {
                    entry.value.decimals()
                } else {
                    entry
                        .value
                        .shifted(-places)
                        .map_err(|_| PublishedError::ShiftOverflow)?
                        .decimals()
                };
                if let Some(slot) = row_places.get_mut(kept) {
                    *slot = (*slot).max(decimals);
                }
                if let Some(count) = row_nnz.get_mut(kept) {
                    *count += 1;
                }
            }
        }
        for entry in original.rhs().iter().chain(original.ranges()) {
            if entry.value.is_zero() {
                continue;
            }
            let Some(kept) = renumber.get(entry.row).copied().flatten() else {
                continue;
            };
            if let Some(slot) = row_places.get_mut(kept) {
                *slot = (*slot).max(entry.value.decimals());
            }
        }
        let row_places: Vec<i32> = row_places
            .into_iter()
            .map(|p| i32::try_from(p).map_err(|_| PublishedError::ShiftOverflow))
            .collect::<Result<_, _>>()?;
        let scale = row_places.get(kept_objective).copied().unwrap_or(0);

        let mut free = Vec::with_capacity(boxes.len());
        let mut column_bounds = Vec::with_capacity(boxes.len());
        for (((lower, upper), &places), column) in
            boxes.iter().zip(&column_places).zip(original.columns())
        {
            let mut scaled_lo = lower
                .as_ref()
                .map(|v| v.shifted(places))
                .transpose()
                .map_err(|_| PublishedError::ShiftOverflow)?;
            let scaled_hi = upper
                .as_ref()
                .map(|v| v.shifted(places))
                .transpose()
                .map_err(|_| PublishedError::ShiftOverflow)?;
            if scaled_hi
                .as_ref()
                .is_some_and(decimal::Decimal::is_negative)
                && scaled_lo.as_ref().is_some_and(decimal::Decimal::is_zero)
            {
                scaled_lo = None;
            }
            free.push((scaled_lo.is_none(), scaled_hi.is_none()));
            let lo = match &scaled_lo {
                None => -Self::STEERING,
                Some(v) => Self::within(v, Self::STEERING)
                    .ok_or_else(|| Self::unrep("column bound", &column.name, v))?,
            };
            let hi = match &scaled_hi {
                None => Self::STEERING,
                Some(v) => Self::within(v, Self::STEERING)
                    .ok_or_else(|| Self::unrep("column bound", &column.name, v))?,
            };
            column_bounds.push((lo, hi));
        }

        let maximise = original.sense() == mps::Sense::Maximise;
        let mut terms: Vec<Vec<instance::Term>> =
            row_nnz.into_iter().map(Vec::with_capacity).collect();
        for (col_idx, (column, &col_places)) in
            original.columns().iter().zip(&column_places).enumerate()
        {
            let col_u32 = u32::try_from(col_idx).map_err(|_| mps::Error::TooLarge)?;
            for entry in &column.entries {
                if entry.value.is_zero() {
                    continue;
                }
                let Some(kept) = renumber.get(entry.row).copied().flatten() else {
                    continue;
                };
                let r_places = row_places.get(kept).copied().unwrap_or(0);
                let what = if kept == kept_objective {
                    "cost"
                } else {
                    "coefficient"
                };
                let negated = maximise && entry.row == objective;
                let value = if col_places == 0 && r_places == 0 && !negated {
                    Self::within(&entry.value, Self::COEFFICIENT)
                        .ok_or_else(|| Self::unrep(what, &column.name, &entry.value))?
                } else {
                    let mut scaled = if col_places == 0 {
                        entry.value.clone()
                    } else {
                        entry
                            .value
                            .shifted(-col_places)
                            .map_err(|_| PublishedError::ShiftOverflow)?
                    };
                    if negated {
                        scaled = scaled.negated();
                    }
                    if r_places != 0 {
                        scaled = scaled
                            .shifted(r_places)
                            .map_err(|_| PublishedError::ShiftOverflow)?;
                    }
                    Self::within(&scaled, Self::COEFFICIENT)
                        .ok_or_else(|| Self::unrep(what, &column.name, &scaled))?
                };
                let row_terms = terms.get_mut(kept).ok_or(mps::Error::Malformed {
                    line: 0,
                    reason: "entry on unknown row",
                })?;
                if row_terms.last().is_some_and(|t| t.column == col_u32) {
                    return Err(mps::Error::DuplicateEntry {
                        column: column.name.clone(),
                    }
                    .into());
                }
                row_terms.push(instance::Term {
                    column: col_u32,
                    value,
                });
            }
        }

        let mut rhs_by_row: Vec<Option<decimal::Decimal>> = vec![None; kept_rows.len()];
        for entry in original.rhs() {
            if entry.value.is_zero() || entry.row == objective {
                continue;
            }
            if let Some(kept) = renumber.get(entry.row).copied().flatten()
                && let Some(slot) = rhs_by_row.get_mut(kept)
            {
                let r_places = row_places.get(kept).copied().unwrap_or(0);
                *slot = Some(
                    entry
                        .value
                        .shifted(r_places)
                        .map_err(|_| PublishedError::ShiftOverflow)?,
                );
            }
        }
        let mut range_by_row: Vec<Option<decimal::Decimal>> = vec![None; kept_rows.len()];
        for entry in original.ranges() {
            if entry.value.is_zero() {
                continue;
            }
            if let Some(kept) = renumber.get(entry.row).copied().flatten()
                && let Some(slot) = range_by_row.get_mut(kept)
            {
                let r_places = row_places.get(kept).copied().unwrap_or(0);
                *slot = Some(
                    entry
                        .value
                        .shifted(r_places)
                        .map_err(|_| PublishedError::ShiftOverflow)?,
                );
            }
        }

        let mut row_ranges: Vec<RowSpec> = Vec::with_capacity(kept_rows.len());
        for (((_, row), rhs), range) in kept_rows.iter().zip(rhs_by_row).zip(range_by_row) {
            if row.kind == mps::Kind::Free {
                row_ranges.push(RowSpec::Objective);
                continue;
            }
            let rhs = rhs.unwrap_or_else(|| decimal::Decimal::integer(0));
            let ranged = range.is_some();
            let (lower, upper) = match (row.kind, range) {
                (mps::Kind::Equal, None) => (Some(rhs.clone()), Some(rhs)),
                (mps::Kind::Equal, Some(r)) if r.is_negative() => {
                    (Some(rhs.add(&r).map_err(mps::Error::from)?), Some(rhs))
                }
                (mps::Kind::Equal, Some(r)) => (
                    Some(rhs.clone()),
                    Some(rhs.add(&r).map_err(mps::Error::from)?),
                ),
                (mps::Kind::Less, None) => (None, Some(rhs)),
                (mps::Kind::Less, Some(r)) => (
                    Some(rhs.add(&r.abs().negated()).map_err(mps::Error::from)?),
                    Some(rhs),
                ),
                (mps::Kind::Greater, None) => (Some(rhs), None),
                (mps::Kind::Greater, Some(r)) => (
                    Some(rhs.clone()),
                    Some(rhs.add(&r.abs()).map_err(mps::Error::from)?),
                ),
                (mps::Kind::Free, _) => (None, None),
            };
            let check = |side: &decimal::Decimal| {
                Self::within(side, i64::MAX).ok_or_else(|| Self::unrep("row side", &row.name, side))
            };
            let built_range = match (row.kind, lower.as_ref(), upper.as_ref()) {
                (mps::Kind::Equal, Some(lo), Some(hi)) if !ranged => {
                    let lo = check(lo)?;
                    let _ = check(hi)?;
                    RowSpec::Equal(BigInt::from(lo))
                }
                (_, Some(lo), Some(hi)) => RowSpec::Between {
                    lower: BigInt::from(check(lo)?),
                    upper: BigInt::from(check(hi)?),
                },
                (_, Some(lo), None) if !ranged => RowSpec::AtLeast(BigInt::from(check(lo)?)),
                (_, None, Some(hi)) if !ranged => RowSpec::AtMost(BigInt::from(check(hi)?)),
                _ => {
                    return Err(mps::Error::InfiniteRow {
                        row: row.name.clone(),
                    }
                    .into());
                }
            };
            row_ranges.push(built_range);
        }

        for (row_idx, ((_, row), spec)) in kept_rows.iter().zip(&row_ranges).enumerate() {
            let row_terms = terms.get(row_idx).map_or(&[][..], Vec::as_slice);
            let activity = compute_row_activity(&column_bounds, &free, row_terms);
            if row_needs_normalization(spec, activity) {
                return Err(PublishedError::Unrepresentable {
                    what: "row activity or side",
                    name: row.name.clone(),
                    value: String::new(),
                });
            }
        }

        Self::build_published_instance(
            original,
            column_bounds,
            free,
            terms,
            kept_rows,
            row_ranges,
            (scale, BigRational::one()),
        )
    }

    fn read_scaled(original: &mps::Mps) -> Result<PublishedMps, PublishedError> {
        let objective = original.objective().ok_or(PublishedError::NoObjective)?;
        let mut renumber: Vec<Option<usize>> = Vec::with_capacity(original.rows().len());
        let mut kept_rows: Vec<(usize, &mps::Row)> = Vec::with_capacity(original.rows().len());
        for (index, row) in original.rows().iter().enumerate() {
            if index == objective || row.kind != mps::Kind::Free {
                renumber.push(Some(kept_rows.len()));
                kept_rows.push((index, row));
            } else {
                renumber.push(None);
            }
        }
        let kept_objective = renumber
            .get(objective)
            .copied()
            .flatten()
            .ok_or(PublishedError::NoObjective)?;

        let boxes = original.boxes()?;
        let mut column_places: Vec<i32> = Vec::with_capacity(boxes.len());
        for (lower, upper) in &boxes {
            let places = lower
                .iter()
                .chain(upper)
                .map(decimal::Decimal::decimals)
                .max()
                .unwrap_or(0);
            column_places.push(i32::try_from(places).map_err(|_| PublishedError::ShiftOverflow)?);
        }

        let mut row_places = vec![0_u32; kept_rows.len()];
        for (column, &places) in original.columns().iter().zip(&column_places) {
            for entry in &column.entries {
                if entry.value.is_zero() {
                    continue;
                }
                let Some(kept) = renumber.get(entry.row).copied().flatten() else {
                    continue;
                };
                let decimals = if places == 0 {
                    entry.value.decimals()
                } else {
                    entry
                        .value
                        .shifted(-places)
                        .map_err(|_| PublishedError::ShiftOverflow)?
                        .decimals()
                };
                if let Some(slot) = row_places.get_mut(kept) {
                    *slot = (*slot).max(decimals);
                }
            }
        }
        for entry in original.rhs().iter().chain(original.ranges()) {
            if entry.value.is_zero() {
                continue;
            }
            let Some(kept) = renumber.get(entry.row).copied().flatten() else {
                continue;
            };
            if let Some(slot) = row_places.get_mut(kept) {
                *slot = (*slot).max(entry.value.decimals());
            }
        }
        let row_places: Vec<i32> = row_places
            .into_iter()
            .map(|p| i32::try_from(p).map_err(|_| PublishedError::ShiftOverflow))
            .collect::<Result<_, _>>()?;
        let scale = row_places.get(kept_objective).copied().unwrap_or(0);

        let dec_to_big = |d: &decimal::Decimal| -> Result<BigInt, PublishedError> {
            if d.is_zero() {
                return Ok(BigInt::zero());
            }
            if d.exponent() < 0 {
                return Err(PublishedError::ShiftOverflow);
            }
            Ok(d.mantissa() * BigInt::from(10_u32).pow(d.exponent().unsigned_abs()))
        };

        let mut free = Vec::with_capacity(boxes.len());
        let mut col_lo: Vec<Option<BigInt>> = Vec::with_capacity(boxes.len());
        let mut col_hi: Vec<Option<BigInt>> = Vec::with_capacity(boxes.len());
        for ((lower, upper), &places) in boxes.iter().zip(&column_places) {
            let mut scaled_lo = lower
                .as_ref()
                .map(|v| v.shifted(places))
                .transpose()
                .map_err(|_| PublishedError::ShiftOverflow)?;
            let scaled_hi = upper
                .as_ref()
                .map(|v| v.shifted(places))
                .transpose()
                .map_err(|_| PublishedError::ShiftOverflow)?;
            if scaled_hi
                .as_ref()
                .is_some_and(decimal::Decimal::is_negative)
                && scaled_lo.as_ref().is_some_and(decimal::Decimal::is_zero)
            {
                scaled_lo = None;
            }
            free.push((scaled_lo.is_none(), scaled_hi.is_none()));
            col_lo.push(scaled_lo.as_ref().map(dec_to_big).transpose()?);
            col_hi.push(scaled_hi.as_ref().map(dec_to_big).transpose()?);
        }

        let maximise = original.sense() == mps::Sense::Maximise;
        let num_cols = original.columns().len();
        let num_rows = kept_rows.len();
        let mut row_terms: Vec<Vec<(usize, BigInt)>> = vec![Vec::new(); num_rows];
        let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); num_cols];
        for (col_idx, (column, &col_places)) in
            original.columns().iter().zip(&column_places).enumerate()
        {
            for entry in &column.entries {
                if entry.value.is_zero() {
                    continue;
                }
                let Some(kept) = renumber.get(entry.row).copied().flatten() else {
                    continue;
                };
                let r_places = row_places.get(kept).copied().unwrap_or(0);
                let mut scaled = if col_places == 0 {
                    entry.value.clone()
                } else {
                    entry
                        .value
                        .shifted(-col_places)
                        .map_err(|_| PublishedError::ShiftOverflow)?
                };
                if maximise && entry.row == objective {
                    scaled = scaled.negated();
                }
                if r_places != 0 {
                    scaled = scaled
                        .shifted(r_places)
                        .map_err(|_| PublishedError::ShiftOverflow)?;
                }
                let value = dec_to_big(&scaled)?;
                let terms = row_terms.get_mut(kept).ok_or(mps::Error::Malformed {
                    line: 0,
                    reason: "entry on unknown row",
                })?;
                if terms.last().is_some_and(|(c, _)| *c == col_idx) {
                    return Err(mps::Error::DuplicateEntry {
                        column: column.name.clone(),
                    }
                    .into());
                }
                terms.push((col_idx, value));
                if let Some(list) = col_rows.get_mut(col_idx) {
                    list.push(kept);
                }
            }
        }

        let mut rhs_by_row: Vec<Option<decimal::Decimal>> = vec![None; num_rows];
        for entry in original.rhs() {
            if entry.value.is_zero() || entry.row == objective {
                continue;
            }
            if let Some(kept) = renumber.get(entry.row).copied().flatten()
                && let Some(slot) = rhs_by_row.get_mut(kept)
            {
                let r_places = row_places.get(kept).copied().unwrap_or(0);
                *slot = Some(
                    entry
                        .value
                        .shifted(r_places)
                        .map_err(|_| PublishedError::ShiftOverflow)?,
                );
            }
        }
        let mut range_by_row: Vec<Option<decimal::Decimal>> = vec![None; num_rows];
        for entry in original.ranges() {
            if entry.value.is_zero() {
                continue;
            }
            if let Some(kept) = renumber.get(entry.row).copied().flatten()
                && let Some(slot) = range_by_row.get_mut(kept)
            {
                let r_places = row_places.get(kept).copied().unwrap_or(0);
                *slot = Some(
                    entry
                        .value
                        .shifted(r_places)
                        .map_err(|_| PublishedError::ShiftOverflow)?,
                );
            }
        }

        let mut row_bounds: Vec<Option<ScaledRowBounds>> = Vec::with_capacity(num_rows);
        for (((_, row), rhs), range) in kept_rows.iter().zip(rhs_by_row).zip(range_by_row) {
            if row.kind == mps::Kind::Free {
                row_bounds.push(None);
                continue;
            }
            let rhs = rhs.unwrap_or_else(|| decimal::Decimal::integer(0));
            let form = match range {
                Some(_) => ScaledRowForm::Ranged,
                None => ScaledRowForm::Single,
            };
            let (lower, upper) = match (row.kind, range) {
                (mps::Kind::Equal, None) => (Some(rhs.clone()), Some(rhs)),
                (mps::Kind::Equal, Some(r)) if r.is_negative() => {
                    (Some(rhs.add(&r).map_err(mps::Error::from)?), Some(rhs))
                }
                (mps::Kind::Equal, Some(r)) => (
                    Some(rhs.clone()),
                    Some(rhs.add(&r).map_err(mps::Error::from)?),
                ),
                (mps::Kind::Less, None) => (None, Some(rhs)),
                (mps::Kind::Less, Some(r)) => (
                    Some(rhs.add(&r.abs().negated()).map_err(mps::Error::from)?),
                    Some(rhs),
                ),
                (mps::Kind::Greater, None) => (Some(rhs), None),
                (mps::Kind::Greater, Some(r)) => (
                    Some(rhs.clone()),
                    Some(rhs.add(&r.abs()).map_err(mps::Error::from)?),
                ),
                (mps::Kind::Free, _) => (None, None),
            };
            let lo_big = lower.as_ref().map(dec_to_big).transpose()?;
            let hi_big = upper.as_ref().map(dec_to_big).transpose()?;
            row_bounds.push(Some(ScaledRowBounds {
                lower: lo_big,
                upper: hi_big,
                form,
            }));
        }

        let steering_big = BigInt::from(Self::STEERING);
        let coeff_big = BigInt::from(Self::COEFFICIENT);
        let mut obj_mul = BigInt::one();
        let mut obj_div = BigInt::one();

        // Pass 1: column GCD reduction ONLY on columns exceeding COEFFICIENT, by the minimum
        // factor needed to bring their entries under COEFFICIENT without inflating matrix spread.
        let mut col_gcds = vec![BigInt::zero(); num_cols];
        let mut col_max = vec![BigInt::zero(); num_cols];
        for terms in &row_terms {
            for (c, val) in terms {
                let abs_v = val.abs();
                if let Some(g) = col_gcds.get_mut(*c) {
                    *g = g.gcd(&abs_v);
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
            if *max_abs <= coeff_big || *g <= BigInt::one() {
                continue;
            }
            let need = (max_abs + &coeff_big - BigInt::one()) / &coeff_big;
            let max_b = col_lo
                .get(c)
                .and_then(Option::as_ref)
                .map(BigInt::abs)
                .into_iter()
                .chain(col_hi.get(c).and_then(Option::as_ref).map(BigInt::abs))
                .max()
                .unwrap_or_else(BigInt::zero);
            let max_s = if max_b.is_zero() {
                g.clone()
            } else {
                &steering_big / &max_b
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
                if let Some(Some(lo)) = col_lo.get_mut(c) {
                    *lo *= &div;
                }
                if let Some(Some(hi)) = col_hi.get_mut(c) {
                    *hi *= &div;
                }
            }
        }
        for terms in &mut row_terms {
            for (c, val) in terms {
                if let Some(d) = col_divs.get(*c)
                    && *d > BigInt::one()
                {
                    *val /= d;
                }
            }
        }

        // Pass 2: exact row GCD reduction.
        Self::reduce_row_gcds(
            &mut row_terms,
            &mut row_bounds,
            kept_objective,
            &mut obj_div,
        );

        // Pass 3: coupled (row-multiply, col-divide) relaxation for coefficients > COEFFICIENT.
        for _ in 0..32 {
            let mut offending_cols: Vec<usize> = Vec::new();
            for terms in &row_terms {
                for (c, val) in terms {
                    if val.abs() > coeff_big && !offending_cols.contains(c) {
                        offending_cols.push(*c);
                    }
                }
            }
            if offending_cols.is_empty() {
                break;
            }
            let mut progress = false;
            for c in offending_cols {
                let Some(rows_of_c) = col_rows.get(c) else {
                    continue;
                };
                for base in [10_u32, 2, 5] {
                    let d = BigInt::from(base);
                    loop {
                        let max_abs_c = rows_of_c
                            .iter()
                            .filter_map(|&k| {
                                row_terms
                                    .get(k)?
                                    .iter()
                                    .find(|(col, _)| *col == c)
                                    .map(|(_, v)| v.abs())
                            })
                            .max()
                            .unwrap_or_else(BigInt::zero);
                        if max_abs_c <= coeff_big {
                            break;
                        }
                        let max_b = col_lo
                            .get(c)
                            .and_then(Option::as_ref)
                            .map(BigInt::abs)
                            .into_iter()
                            .chain(col_hi.get(c).and_then(Option::as_ref).map(BigInt::abs))
                            .max()
                            .unwrap_or_else(BigInt::zero);
                        if !max_b.is_zero() && (&max_b * &d) > steering_big {
                            break;
                        }

                        // Check if multiplying non-divisible rows of `c` by `r_mul` keeps all
                        // other entries <= COEFFICIENT and row sides <= STEERING.
                        let mut plan: Vec<(usize, BigInt)> = Vec::new();
                        let mut feasible = true;
                        for &k in rows_of_c {
                            let Some(terms) = row_terms.get(k) else {
                                feasible = false;
                                break;
                            };
                            let Some((_, v_c)) = terms.iter().find(|(col, _)| *col == c) else {
                                continue;
                            };
                            let g = d.gcd(&v_c.abs());
                            if g == d {
                                continue;
                            }
                            let r_mul = &d / g;
                            if terms.iter().any(|(col, v)| {
                                if *col == c {
                                    (v.abs() * &r_mul) / &d > coeff_big
                                } else {
                                    v.abs() * &r_mul > coeff_big
                                }
                            }) {
                                feasible = false;
                                break;
                            }
                            if let Some(Some(bounds)) = row_bounds.get(k) {
                                let side_ok = |s: &Option<BigInt>| {
                                    s.as_ref()
                                        .is_none_or(|b| (b.abs() * &r_mul) <= steering_big)
                                };
                                if !side_ok(&bounds.lower) || !side_ok(&bounds.upper) {
                                    feasible = false;
                                    break;
                                }
                            }
                            plan.push((k, r_mul));
                        }
                        if !feasible {
                            break;
                        }

                        for (k, r_mul) in plan {
                            if let Some(terms) = row_terms.get_mut(k) {
                                for (_, val) in terms {
                                    *val *= &r_mul;
                                }
                            }
                            if k == kept_objective {
                                obj_mul *= &r_mul;
                            } else if let Some(Some(bounds)) = row_bounds.get_mut(k) {
                                if let Some(b) = &mut bounds.lower {
                                    *b *= &r_mul;
                                }
                                if let Some(b) = &mut bounds.upper {
                                    *b *= &r_mul;
                                }
                            }
                        }
                        for &k in rows_of_c {
                            if let Some(terms) = row_terms.get_mut(k)
                                && let Some((_, v)) = terms.iter_mut().find(|(col, _)| *col == c)
                            {
                                *v /= &d;
                            }
                        }
                        if let Some(Some(lo)) = col_lo.get_mut(c) {
                            *lo *= &d;
                        }
                        if let Some(Some(hi)) = col_hi.get_mut(c) {
                            *hi *= &d;
                        }
                        progress = true;
                    }
                }
            }
            if !progress {
                break;
            }
            Self::reduce_row_gcds(
                &mut row_terms,
                &mut row_bounds,
                kept_objective,
                &mut obj_div,
            );
        }

        let mut column_bounds = Vec::with_capacity(num_cols);
        for (c, column) in original.columns().iter().enumerate() {
            let lo = match col_lo.get(c).and_then(Option::as_ref) {
                None => -Self::STEERING,
                Some(v) => Self::big_within(v, Self::STEERING)
                    .ok_or_else(|| Self::unrep_big("column bound", &column.name, v))?,
            };
            let hi = match col_hi.get(c).and_then(Option::as_ref) {
                None => Self::STEERING,
                Some(v) => Self::big_within(v, Self::STEERING)
                    .ok_or_else(|| Self::unrep_big("column bound", &column.name, v))?,
            };
            column_bounds.push((lo, hi));
        }

        let mut terms: Vec<Vec<instance::Term>> = Vec::with_capacity(num_rows);
        for (k, r_terms) in row_terms.iter().enumerate() {
            let what = if k == kept_objective {
                "cost"
            } else {
                "coefficient"
            };
            let mut converted = Vec::with_capacity(r_terms.len());
            for (c, val) in r_terms {
                let col_u32 = u32::try_from(*c).map_err(|_| mps::Error::TooLarge)?;
                let col_name = original
                    .columns()
                    .get(*c)
                    .map_or("", |col| col.name.as_str());
                let i64_val = Self::big_within(val, Self::COEFFICIENT)
                    .ok_or_else(|| Self::unrep_big(what, col_name, val))?;
                converted.push(instance::Term {
                    column: col_u32,
                    value: i64_val,
                });
            }
            terms.push(converted);
        }

        let mut row_ranges: Vec<RowSpec> = Vec::with_capacity(num_rows);
        for ((_, row), bounds) in kept_rows.iter().zip(row_bounds) {
            let Some(ScaledRowBounds {
                lower: lo,
                upper: hi,
                form,
            }) = bounds
            else {
                row_ranges.push(RowSpec::Objective);
                continue;
            };
            let built_range = match (row.kind, form, lo, hi) {
                (mps::Kind::Equal, ScaledRowForm::Single, Some(l), Some(_)) => RowSpec::Equal(l),
                (_, _, Some(l), Some(h)) => RowSpec::Between { lower: l, upper: h },
                (_, ScaledRowForm::Single, Some(l), None) => RowSpec::AtLeast(l),
                (_, ScaledRowForm::Single, None, Some(h)) => RowSpec::AtMost(h),
                _ => {
                    return Err(mps::Error::InfiniteRow {
                        row: row.name.clone(),
                    }
                    .into());
                }
            };
            row_ranges.push(built_range);
        }

        Self::build_published_instance(
            original,
            column_bounds,
            free,
            terms,
            kept_rows,
            row_ranges,
            (scale, BigRational::new(obj_mul, obj_div)),
        )
    }

    fn build_published_instance(
        original: &mps::Mps,
        mut column_bounds: Vec<(i64, i64)>,
        mut free: Vec<(bool, bool)>,
        mut terms: Vec<Vec<instance::Term>>,
        kept_rows: Vec<(usize, &mps::Row)>,
        mut row_specs: Vec<RowSpec>,
        (scale, obj_factor): (i32, BigRational),
    ) -> Result<PublishedMps, PublishedError> {
        const SPLIT_MAG: i64 = 1 << 28;
        let mut col_names: Vec<String> = original
            .columns()
            .iter()
            .map(|col| col.name.clone())
            .collect();
        let mut kinds = original.kinds();
        let mut const_col: Option<u32> = None;
        let steering_big = BigInt::from(Self::STEERING);
        let two_steering_big = &steering_big * 2;
        let split_big = BigInt::from(SPLIT_MAG);

        for (r_idx, ((_, row), (row_terms, spec))) in kept_rows
            .iter()
            .zip(terms.iter_mut().zip(&mut row_specs))
            .enumerate()
        {
            if matches!(spec, RowSpec::Objective) {
                continue;
            }
            let activity = compute_row_activity(&column_bounds, &free, row_terms);
            if !row_needs_normalization(spec, activity) {
                continue;
            }

            let ensure_const_col = |const_col: &mut Option<u32>,
                                    col_names: &mut Vec<String>,
                                    column_bounds: &mut Vec<(i64, i64)>,
                                    free: &mut Vec<(bool, bool)>,
                                    kinds: &mut Vec<instance::Kind>|
             -> Result<u32, PublishedError> {
                if let Some(c) = *const_col {
                    return Ok(c);
                }
                let idx = u32::try_from(col_names.len()).map_err(|_| mps::Error::TooLarge)?;
                col_names.push(format!("__const_split_{idx}"));
                column_bounds.push((SPLIT_MAG, SPLIT_MAG));
                free.push((false, false));
                kinds.push(instance::Kind::Continuous);
                *const_col = Some(idx);
                Ok(idx)
            };

            let split_side = |side: &BigInt| -> Result<(i64, i64), PublishedError> {
                let q = round_div_big(side, SPLIT_MAG);
                let q_i64 = Self::big_within(&q, Self::COEFFICIENT)
                    .ok_or_else(|| Self::unrep_big("row side", &row.name, side))?;
                let rem = side - &q * &split_big;
                let rem_i64 = Self::big_within(&rem, Self::STEERING)
                    .ok_or_else(|| Self::unrep_big("row side", &row.name, side))?;
                Ok((q_i64, rem_i64))
            };

            let alloc_slack = |prefix: &str,
                               col_names: &mut Vec<String>,
                               column_bounds: &mut Vec<(i64, i64)>,
                               free: &mut Vec<(bool, bool)>,
                               kinds: &mut Vec<instance::Kind>|
             -> Result<u32, PublishedError> {
                let idx = u32::try_from(col_names.len()).map_err(|_| mps::Error::TooLarge)?;
                col_names.push(format!("{prefix}_{r_idx}"));
                column_bounds.push((0, Self::STEERING));
                free.push((false, true));
                kinds.push(instance::Kind::Continuous);
                Ok(idx)
            };

            match spec {
                RowSpec::Objective => {}
                RowSpec::Equal(side) => {
                    let (q, rem) = split_side(side)?;
                    if q != 0 {
                        let u_col = ensure_const_col(
                            &mut const_col,
                            &mut col_names,
                            &mut column_bounds,
                            &mut free,
                            &mut kinds,
                        )?;
                        row_terms.push(instance::Term {
                            column: u_col,
                            value: -q,
                        });
                    }
                    *spec = RowSpec::Equal(BigInt::from(rem));
                }
                RowSpec::Between { lower, upper } => {
                    let span = &*upper - &*lower;
                    if span > two_steering_big {
                        return Err(Self::unrep_big("row range", &row.name, &span));
                    }
                    let mid = (&*lower + &*upper) >> 1;
                    let q = round_div_big(&mid, SPLIT_MAG);
                    let q_i64 = Self::big_within(&q, Self::COEFFICIENT)
                        .ok_or_else(|| Self::unrep_big("row side", &row.name, &mid))?;
                    let shift = &q * &split_big;
                    let new_lo = &*lower - &shift;
                    let new_hi = &*upper - &shift;
                    let lo_i64 = Self::big_within(&new_lo, Self::STEERING)
                        .ok_or_else(|| Self::unrep_big("row side", &row.name, lower))?;
                    let hi_i64 = Self::big_within(&new_hi, Self::STEERING)
                        .ok_or_else(|| Self::unrep_big("row side", &row.name, upper))?;
                    if q_i64 != 0 {
                        let u_col = ensure_const_col(
                            &mut const_col,
                            &mut col_names,
                            &mut column_bounds,
                            &mut free,
                            &mut kinds,
                        )?;
                        row_terms.push(instance::Term {
                            column: u_col,
                            value: -q_i64,
                        });
                    }
                    *spec = RowSpec::Between {
                        lower: BigInt::from(lo_i64),
                        upper: BigInt::from(hi_i64),
                    };
                }
                RowSpec::AtMost(hi) => {
                    let split = hi.abs() > steering_big;
                    let rem = if split {
                        let (q, rem) = split_side(hi)?;
                        if q != 0 {
                            let u_col = ensure_const_col(
                                &mut const_col,
                                &mut col_names,
                                &mut column_bounds,
                                &mut free,
                                &mut kinds,
                            )?;
                            row_terms.push(instance::Term {
                                column: u_col,
                                value: -q,
                            });
                        }
                        rem
                    } else {
                        Self::big_within(hi, Self::STEERING)
                            .ok_or_else(|| Self::unrep_big("row side", &row.name, hi))?
                    };
                    let slack_coeff = if split { 1 } else { row_slack_scale(row_terms) };
                    let s_col = alloc_slack(
                        "__slack",
                        &mut col_names,
                        &mut column_bounds,
                        &mut free,
                        &mut kinds,
                    )?;
                    row_terms.push(instance::Term {
                        column: s_col,
                        value: slack_coeff,
                    });
                    *spec = RowSpec::Equal(BigInt::from(rem));
                }
                RowSpec::AtLeast(lo) => {
                    let split = lo.abs() > steering_big;
                    let rem = if split {
                        let (q, rem) = split_side(lo)?;
                        if q != 0 {
                            let u_col = ensure_const_col(
                                &mut const_col,
                                &mut col_names,
                                &mut column_bounds,
                                &mut free,
                                &mut kinds,
                            )?;
                            row_terms.push(instance::Term {
                                column: u_col,
                                value: -q,
                            });
                        }
                        rem
                    } else {
                        Self::big_within(lo, Self::STEERING)
                            .ok_or_else(|| Self::unrep_big("row side", &row.name, lo))?
                    };
                    let slack_coeff = if split { 1 } else { row_slack_scale(row_terms) };
                    let s_col = alloc_slack(
                        "__surplus",
                        &mut col_names,
                        &mut column_bounds,
                        &mut free,
                        &mut kinds,
                    )?;
                    row_terms.push(instance::Term {
                        column: s_col,
                        value: -slack_coeff,
                    });
                    *spec = RowSpec::Equal(BigInt::from(rem));
                }
            }
        }

        let mut row_ranges: Vec<Option<instance::Range>> = Vec::with_capacity(row_specs.len());
        for ((_, row), spec) in kept_rows.iter().zip(row_specs) {
            let check = |side: &BigInt| {
                Self::big_within(side, i64::MAX)
                    .ok_or_else(|| Self::unrep_big("row side", &row.name, side))
            };
            let range = match spec {
                RowSpec::Objective => None,
                RowSpec::Equal(v) => Some(instance::Range::Equal(check(&v)?)),
                RowSpec::AtLeast(v) => Some(instance::Range::AtLeast(check(&v)?)),
                RowSpec::AtMost(v) => Some(instance::Range::AtMost(check(&v)?)),
                RowSpec::Between { lower, upper } => Some(instance::Range::Between {
                    lower: check(&lower)?,
                    upper: check(&upper)?,
                }),
            };
            row_ranges.push(range);
        }

        let mut instance = instance::Instance::new(original.name().to_owned());
        instance.columns.reserve(col_names.len());
        for ((name, &(lo, hi)), kind) in col_names.into_iter().zip(&column_bounds).zip(kinds) {
            instance.column(name, lo, hi, kind);
        }
        instance.rows.reserve(kept_rows.len());
        for (((_, row), row_terms), range) in kept_rows.into_iter().zip(terms).zip(row_ranges) {
            match range {
                None => instance.objective(row.name.clone(), row_terms),
                Some(range) => instance.row(row.name.clone(), row_terms, range),
            }
        }

        let shape = PublishedShape {
            rows: instance.rows.len(),
            columns: instance.columns.len(),
            nonzeros: instance.nonzeros(),
            free_lower: free.iter().filter(|(lo, _)| *lo).count(),
            free_both: free.iter().filter(|(lo, hi)| *lo && *hi).count(),
            open_upper: free.iter().filter(|(lo, hi)| !*lo && *hi).count(),
            ranges: original.ranges().len(),
        };

        Ok(PublishedMps {
            instance,
            free,
            scale,
            obj_factor,
            sense: original.sense(),
            constant: original.constant(),
            shape,
        })
    }

    fn reduce_row_gcds(
        row_terms: &mut [Vec<(usize, BigInt)>],
        row_bounds: &mut [Option<ScaledRowBounds>],
        kept_objective: usize,
        obj_div: &mut BigInt,
    ) {
        let one = BigInt::one();
        for (k, (terms, bounds)) in row_terms.iter_mut().zip(row_bounds.iter_mut()).enumerate() {
            let mut g = BigInt::zero();
            for (_, v) in terms.iter() {
                g = g.gcd(&v.abs());
                if g == one {
                    break;
                }
            }
            if g <= one {
                continue;
            }
            if let Some(ScaledRowBounds {
                lower: lo,
                upper: hi,
                ..
            }) = bounds
            {
                if let Some(l) = lo {
                    g = g.gcd(&l.abs());
                }
                if let Some(h) = hi {
                    g = g.gcd(&h.abs());
                }
                if g <= one {
                    continue;
                }
                if let Some(l) = lo {
                    *l /= &g;
                }
                if let Some(h) = hi {
                    *h /= &g;
                }
            }
            for (_, v) in terms.iter_mut() {
                *v /= &g;
            }
            if k == kept_objective {
                *obj_div *= g;
            }
        }
    }

    /// Converts an objective value of the scaled integer instance back into original file units
    /// and sense (excluding the MPS objective constant).
    pub fn unscale_objective(&self, integral: &BigRational) -> BigRational {
        let power = BigRational::from_integer(BigInt::from(10).pow(self.scale.unsigned_abs()));
        let mut unscaled = if self.scale >= 0 {
            integral / power
        } else {
            integral * power
        };
        if !self.obj_factor.is_one() {
            unscaled /= &self.obj_factor;
        }
        match self.sense {
            mps::Sense::Minimise => unscaled,
            mps::Sense::Maximise => -unscaled,
        }
    }

    /// Converts an objective value in original file units and sense into scaled integer units.
    pub fn scale_objective(&self, value: &BigRational) -> BigRational {
        let signed = match self.sense {
            mps::Sense::Minimise => value.clone(),
            mps::Sense::Maximise => -value,
        };
        let power = BigRational::from_integer(BigInt::from(10).pow(self.scale.unsigned_abs()));
        let mut scaled = if self.scale >= 0 {
            signed * power
        } else {
            signed / power
        };
        if !self.obj_factor.is_one() {
            scaled *= &self.obj_factor;
        }
        scaled
    }

    fn within(value: &decimal::Decimal, limit: i64) -> Option<i64> {
        value
            .to_i64()
            .filter(|v| v.unsigned_abs() <= limit.unsigned_abs())
    }

    fn big_within(value: &BigInt, limit: i64) -> Option<i64> {
        value
            .to_i64()
            .filter(|v| v.unsigned_abs() <= limit.unsigned_abs())
    }

    fn unrep(what: &'static str, name: &str, value: &decimal::Decimal) -> PublishedError {
        PublishedError::Unrepresentable {
            what,
            name: name.to_owned(),
            value: value.to_string(),
        }
    }

    fn unrep_big(what: &'static str, name: &str, value: &BigInt) -> PublishedError {
        PublishedError::Unrepresentable {
            what,
            name: name.to_owned(),
            value: value.to_string(),
        }
    }
}

/// Published Netlib/Kennington optimal objective value (32 significant digits or exact).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KochReference {
    pub printed: String,
}

/// Verdict comparing an exact LP optimum against a [`KochReference`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KochVerdict {
    Exact { digits: u32 },
    Wrong { digits: u32, reason: String },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScaledRowForm {
    Single,
    Ranged,
}

#[derive(Clone)]
struct ScaledRowBounds {
    lower: Option<BigInt>,
    upper: Option<BigInt>,
    form: ScaledRowForm,
}

impl KochReference {
    const REQUIRED_DIGITS: u32 = 30;

    /// Parses the published decimal string as an exact [`BigRational`].
    pub fn value(&self) -> BigRational {
        self.printed
            .parse::<decimal::Decimal>()
            .map(|d| d.rational())
            .unwrap_or_else(|_| BigRational::zero())
    }

    /// Compares `exact` against this published value under the 30-significant-digit rule
    /// (exact equality when fewer than 30 significant digits are published).
    pub fn compare(&self, exact: &BigRational) -> KochVerdict {
        let printed = self.value();
        let (significant, power) = Self::digits(&self.printed);
        let diff = (exact - &printed).abs();
        let unit = |digit: u32| {
            let exp = power - i64::from(digit);
            let ten = BigInt::from(10).pow(u32::try_from(exp.unsigned_abs()).unwrap_or(0));
            if exp >= 0 {
                BigRational::from_integer(ten)
            } else {
                BigRational::new(BigInt::from(1), ten)
            }
        };
        let digits = (0..=40).rev().find(|&d| diff <= unit(d)).unwrap_or(0);
        let meets = if significant < Self::REQUIRED_DIGITS {
            diff.is_zero()
        } else {
            diff <= unit(Self::REQUIRED_DIGITS)
        };
        if meets {
            KochVerdict::Exact { digits }
        } else {
            KochVerdict::Wrong {
                digits,
                reason: format!(
                    "exact {} disagrees with published {} ({digits} digits agree)",
                    format_significant_decimal(exact, 32),
                    self.printed
                ),
            }
        }
    }

    fn digits(printed: &str) -> (u32, i64) {
        let mantissa = printed.split(['e', 'E']).next().unwrap_or("");
        let significant = mantissa
            .chars()
            .filter(char::is_ascii_digit)
            .skip_while(|&c| c == '0')
            .count();
        let power = printed.parse::<decimal::Decimal>().map_or(0, |d| {
            let len = d.mantissa().abs().to_string().len();
            i64::try_from(len).unwrap_or(0) + i64::from(d.exponent())
        });
        (u32::try_from(significant).unwrap_or(0), power)
    }
}

/// Formats `value` to `digits` significant decimal digits as `0.d...e<power>`.
pub fn format_significant_decimal(value: &BigRational, digits: u32) -> String {
    if value.is_zero() {
        return "0".to_owned();
    }
    let sign = if value.is_negative() { "-" } else { "" };
    let mut scaled = value.abs();
    let mut power = 0_i64;
    let one = BigRational::from_integer(BigInt::from(1));
    let ten = BigRational::from_integer(BigInt::from(10));
    let tenth = BigRational::new(BigInt::from(1), BigInt::from(10));
    while scaled >= one {
        scaled /= &ten;
        power += 1;
    }
    while scaled < tenth {
        scaled *= &ten;
        power -= 1;
    }
    let shifted = scaled * BigRational::from_integer(BigInt::from(10).pow(digits));
    format!("{sign}0.{}e{power}", shifted.to_integer())
}

/// Published MIPLIB 2017 reference status and value in the file's sense.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PublishedBound {
    Optimal(BigRational),
    Best(BigRational),
    Infeasible,
    Unbounded,
    Unknown,
}

/// Verdict comparing a MIPLIB run's exact checked claim against a [`PublishedBound`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MiplibVerdict {
    Pass,
    Open,
    Refused,
    Wrong(String),
}

impl PublishedBound {
    /// Parses a MIPLIB status code (`opt`, `best`, `inf`, `unbd`, `unkn`) and decimal value.
    pub fn parse(status: &str, value: &str) -> Option<PublishedBound> {
        let parse_val = || value.parse::<decimal::Decimal>().ok().map(|d| d.rational());
        match (status, value.is_empty()) {
            ("opt", false) => parse_val().map(PublishedBound::Optimal),
            ("best", false) => parse_val().map(PublishedBound::Best),
            ("inf", true) => Some(PublishedBound::Infeasible),
            ("unbd", true) => Some(PublishedBound::Unbounded),
            ("unkn", true) => Some(PublishedBound::Unknown),
            _ => None,
        }
    }

    /// Reference objective value if published.
    pub fn value(&self) -> Option<&BigRational> {
        match self {
            PublishedBound::Optimal(v) | PublishedBound::Best(v) => Some(v),
            PublishedBound::Infeasible | PublishedBound::Unbounded | PublishedBound::Unknown => {
                None
            }
        }
    }

    /// Relative `1e-6` tolerance matching floating-point published tables (`max(|v|, 1) / 10^6`).
    pub fn tolerance(&self) -> Option<BigRational> {
        let one = BigRational::from_integer(BigInt::from(1));
        let million = BigRational::from_integer(BigInt::from(1_000_000));
        self.value().map(|v| v.abs().max(one) / million)
    }

    /// Judges an exact checked MIPLIB claim (`status`, `objective`, `bound`) in `sense`.
    pub fn judge(
        &self,
        sense: mps::Sense,
        status: &str,
        objective: Option<&BigRational>,
        bound: Option<&BigRational>,
    ) -> MiplibVerdict {
        let orient = |v: &BigRational| match sense {
            mps::Sense::Minimise => v.clone(),
            mps::Sense::Maximise => -v,
        };
        let obj = objective.map(orient);
        let bnd = bound.map(orient);

        match status {
            "unbounded" => match self {
                PublishedBound::Unbounded => MiplibVerdict::Pass,
                PublishedBound::Unknown => MiplibVerdict::Open,
                _ => MiplibVerdict::Wrong(
                    "claimed unbounded against finite/infeasible instance".to_owned(),
                ),
            },
            "infeasible" => match self {
                PublishedBound::Infeasible => MiplibVerdict::Pass,
                PublishedBound::Unknown => MiplibVerdict::Open,
                _ => MiplibVerdict::Wrong(
                    "claimed infeasible against feasible/unbounded instance".to_owned(),
                ),
            },
            "optimal" | "feasible" | "unknown" | "unproven" => {
                let is_opt = status == "optimal";
                let (Some(pub_val), Some(tol)) = (self.value(), self.tolerance()) else {
                    return match (self, obj.is_some() || is_opt) {
                        (PublishedBound::Infeasible, true) => MiplibVerdict::Wrong(
                            "claimed feasible point on infeasible instance".to_owned(),
                        ),
                        (PublishedBound::Unbounded, _) if is_opt || bnd.is_some() => {
                            MiplibVerdict::Wrong(
                                "claimed finite bound on unbounded instance".to_owned(),
                            )
                        }
                        _ => MiplibVerdict::Open,
                    };
                };
                let target = orient(pub_val);
                let above = &target + &tol;
                let below = &target - &tol;
                if let Some(b) = &bnd
                    && *b > above
                {
                    return MiplibVerdict::Wrong(format!(
                        "proven bound {} lies above published {}",
                        b.to_f64().unwrap_or(f64::NAN),
                        target.to_f64().unwrap_or(f64::NAN)
                    ));
                }
                if is_opt
                    && let Some(v) = &obj
                    && (*v > above || *v < below)
                {
                    return MiplibVerdict::Wrong(format!(
                        "claimed optimum {} disagrees with published {}",
                        v.to_f64().unwrap_or(f64::NAN),
                        target.to_f64().unwrap_or(f64::NAN)
                    ));
                }
                if is_opt {
                    MiplibVerdict::Pass
                } else {
                    MiplibVerdict::Open
                }
            }
            _ => MiplibVerdict::Refused,
        }
    }
}

enum RowSpec {
    Objective,
    Equal(BigInt),
    AtLeast(BigInt),
    AtMost(BigInt),
    Between { lower: BigInt, upper: BigInt },
}

#[derive(Clone, Copy)]
struct RowActivity {
    lower: i128,
    upper: i128,
    steers_lower: bool,
    steers_upper: bool,
}

fn compute_row_activity(
    column_bounds: &[(i64, i64)],
    free: &[(bool, bool)],
    terms: &[instance::Term],
) -> Option<RowActivity> {
    let mut lower = 0_i128;
    let mut upper = 0_i128;
    let mut steers_lower = false;
    let mut steers_upper = false;
    for term in terms {
        let col = usize::try_from(term.column).ok()?;
        let &(c_lo, c_hi) = column_bounds.get(col)?;
        let &(f_lo, f_hi) = free.get(col)?;
        let at_lo = i128::from(term.value).checked_mul(i128::from(c_lo))?;
        let at_hi = i128::from(term.value).checked_mul(i128::from(c_hi))?;
        lower = lower.checked_add(at_lo.min(at_hi))?;
        upper = upper.checked_add(at_lo.max(at_hi))?;
        let (to_lo, to_hi) = if term.value < 0 {
            (f_hi, f_lo)
        } else {
            (f_lo, f_hi)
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

fn row_needs_normalization(spec: &RowSpec, activity: Option<RowActivity>) -> bool {
    let Some(act) = activity else {
        return true;
    };
    let limit = i128::from(PublishedMps::STEERING);
    let to_steered_i64 = |v: &BigInt| -> Option<i64> {
        let i = v.to_i64()?;
        (i.abs() <= PublishedMps::STEERING).then_some(i)
    };
    let (own_lo, own_hi) = match spec {
        RowSpec::Objective => return false,
        RowSpec::Equal(v) => {
            let Some(v) = to_steered_i64(v) else {
                return true;
            };
            (Some(v), Some(v))
        }
        RowSpec::AtLeast(v) => {
            let Some(v) = to_steered_i64(v) else {
                return true;
            };
            (Some(v), None)
        }
        RowSpec::AtMost(v) => {
            let Some(v) = to_steered_i64(v) else {
                return true;
            };
            (None, Some(v))
        }
        RowSpec::Between { lower, upper } => {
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

fn row_slack_scale(terms: &[instance::Term]) -> i64 {
    let mut min_mag: Option<u32> = None;
    for term in terms {
        let abs = term.value.unsigned_abs();
        if abs == 0 {
            continue;
        }
        let mag = 63 - abs.leading_zeros();
        min_mag = Some(min_mag.map_or(mag, |m| m.min(mag)));
    }
    let shift = min_mag.unwrap_or(0).min(30);
    1_i64 << shift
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_format::{instance, mps};
    use milp_simplex::engine::{self, settings};
    use milp_simplex::model::builder;
    use milp_simplex::{outcome, solve, term};

    use super::PublishedMps;
    use crate::checker;

    fn solve_and_check_exact(lowered: &PublishedMps) -> BigRational {
        let mut b = builder::Builder::new();
        let mut cols = Vec::with_capacity(lowered.instance.columns.len());
        for (col, &(free_lo, free_hi)) in lowered.instance.columns.iter().zip(&lowered.free) {
            let bounds = milp_simplex::column::Bounds::new(col.lower, col.upper).unwrap();
            let steering = milp_simplex::column::Steering {
                lower: free_lo,
                upper: free_hi,
            };
            let id = if free_lo || free_hi {
                b.steered(bounds, steering).unwrap()
            } else {
                b.column(bounds).unwrap()
            };
            cols.push(id);
        }
        let mut rows = Vec::with_capacity(lowered.instance.rows.len());
        for r in &lowered.instance.rows {
            let terms = term::Terms::from_values(
                r.terms
                    .iter()
                    .map(|t| (*cols.get(t.column as usize).unwrap(), t.value)),
            )
            .unwrap();
            let range = match r.range {
                instance::Range::Equal(v) => milp_simplex::row::Range::Equal(v),
                instance::Range::AtLeast(v) => milp_simplex::row::Range::AtLeast(v),
                instance::Range::AtMost(v) => milp_simplex::row::Range::AtMost(v),
                instance::Range::Between { lower, upper } => {
                    milp_simplex::row::Range::between(lower, upper).unwrap()
                }
            };
            rows.push(b.row(terms, range).unwrap());
        }
        let obj_terms = term::Terms::from_values(
            lowered
                .instance
                .objectives
                .first()
                .into_iter()
                .flat_map(|o| &o.terms)
                .map(|t| (*cols.get(t.column as usize).unwrap(), t.value)),
        )
        .unwrap();
        let (b, _) = b.lp_objective(obj_terms).unwrap();
        let model = Arc::new(b.build());
        let mut eng = engine::Engine::new(model, settings::Settings::default());
        let req = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(10_000),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let res = eng.solve(req).unwrap();
        let outcome::Outcome::Optimal(view) = res else {
            panic!("expected optimal outcome, got {res:?}");
        };
        let chk = checker::LpChecker::steered(&lowered.instance, 0, &lowered.free).unwrap();
        let claim = checker::claim_from_view(&cols, &rows, &view).unwrap();
        let raw_opt = chk.optimum(&claim).unwrap().unwrap();
        lowered.unscale_objective(&raw_opt)
    }

    #[test]
    fn read_scaled_recovers_exact_optimum_when_coefficient_exceeds_limit() {
        // Row R1 has 10 decimals (1e-10) alongside 10000: clearing decimals pushes 10000*1e10 = 1e14
        // above COEFFICIENT (2^46 = 7.03e13). R1 forces X1 + 1e-14*X2 = 1 + 2e-14 and R2 is
        // X1 + 3*X2 <= 7 with X2 in [0, 4], minimized uniquely at X1 = 1, X2 = 2 -> obj = 10006.
        let text = "\
NAME          SCALEDTEST
ROWS
 N  OBJ
 E  R1
 L  R2
COLUMNS
    X1        OBJ       10000
    X1        R1        10000
    X1        R2        20000
    X2        OBJ       3
    X2        R1        0.0000000001
    X2        R2        6
RHS
    RHS1      R1        10000.0000000002
    RHS1      R2        20012
BOUNDS
 LO BND       X2        2
 UP BND       X2        4
ENDATA
";
        let parsed = mps::Mps::parse(text).unwrap();
        assert!(PublishedMps::read_direct(&parsed).is_err());

        let lowered = PublishedMps::read(&parsed).unwrap();
        assert_eq!(lowered.instance.rows.len(), 2);
        assert_eq!(lowered.instance.columns.len(), 2);

        let expected = BigRational::from_integer(BigInt::from(10006));
        assert_eq!(solve_and_check_exact(&lowered), expected);
        assert_eq!(
            lowered.unscale_objective(&lowered.scale_objective(&expected)),
            expected
        );
    }

    #[test]
    fn read_scaled_handles_coupled_relaxation_and_maximise_sense() {
        let text = "\
NAME          COUPLED
OBJSENSE
 MAX
ROWS
 N  OBJ
 E  R1
 E  R2
COLUMNS
    X1        OBJ       7
    X1        R1        1000000
    X1        R2        3000000
    X2        OBJ       5
    X2        R1        0.00000001
    X2        R2        0.00000003
RHS
    RHS1      R1        2000000.00000003
    RHS1      R2        6000000.00000009
BOUNDS
 UP BND       X2        3
ENDATA
";
        let parsed = mps::Mps::parse(text).unwrap();
        assert!(PublishedMps::read_direct(&parsed).is_err());

        let lowered = PublishedMps::read(&parsed).unwrap();
        assert_eq!(lowered.sense, mps::Sense::Maximise);
        // X1 = 2, X2 = 3 -> Maximize 7*2 + 5*3 = 29; internal min obj = -29.
        let expected = BigRational::from_integer(BigInt::from(29));
        assert_eq!(solve_and_check_exact(&lowered), expected);
        assert_eq!(
            lowered.unscale_objective(&lowered.scale_objective(&expected)),
            expected
        );
    }

    #[test]
    fn normalizes_over_limit_rhs_and_open_side_activity_losslessly() {
        // Row R1: 1e8 * X1 + 1e7 * X2 >= 2e16 + 1e7 (RHS > 2^53).
        // Row R2: -1e8 * X1 + 1e7 * X2 <= 1e15 (open lower act < -2^53).
        // Minimized at X1 = 200_000_000.1, X2 = 0 -> obj = 200_000_000.1 = 2_000_000_001 / 10.
        let text = "\
NAME          OVERLIMIT
ROWS
 N  OBJ
 G  R1
 L  R2
COLUMNS
    X1        OBJ       1
    X1        R1        100000000
    X1        R2        -100000000
    X2        OBJ       1
    X2        R1        10000000
    X2        R2        10000000
RHS
    RHS1      R1        20000000010000000
    RHS1      R2        1000000000000000
BOUNDS
 LO BND       X1        0
 UP BND       X1        300000000
 LO BND       X2        0
 UP BND       X2        300000000
ENDATA
";
        let parsed = mps::Mps::parse(text).unwrap();
        let lowered = PublishedMps::read(&parsed).unwrap();
        let expected = BigRational::new(BigInt::from(2_000_000_001_i64), BigInt::from(10));
        assert_eq!(solve_and_check_exact(&lowered), expected);
    }

    #[test]
    fn normalizes_over_limit_equal_and_ranged_rows_losslessly() {
        let text = "\
NAME          OVERRANGE
ROWS
 N  OBJ
 E  RE
 L  RL
RANGES
    RNG1      RL        1000000000
COLUMNS
    X1        OBJ       1
    X1        RE        100000000
    X1        RL        100000000
    X2        OBJ       2
    X2        RE        10000000
RHS
    RHS1      RE        20000000010000000
    RHS1      RL        20000001000000000
BOUNDS
 UP BND       X1        300000000
 UP BND       X2        300000000
ENDATA
";
        let parsed = mps::Mps::parse(text).unwrap();
        let lowered = PublishedMps::read(&parsed).unwrap();
        // RE: 1e8*X1 + 1e7*X2 = 2e16 + 1e7, RL: 2e16 <= 1e8*X1 <= 2e16 + 1e9.
        // Minimized at X1 = 200_000_000.1, X2 = 0 -> obj = 2_000_000_001 / 10.
        let expected = BigRational::new(BigInt::from(2_000_000_001_i64), BigInt::from(10));
        assert_eq!(solve_and_check_exact(&lowered), expected);
    }
}
