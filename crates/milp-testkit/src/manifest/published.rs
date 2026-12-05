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

        let mut row_ranges: Vec<Option<instance::Range>> = Vec::with_capacity(kept_rows.len());
        for (((_, row), rhs), range) in kept_rows.iter().zip(rhs_by_row).zip(range_by_row) {
            if row.kind == mps::Kind::Free {
                row_ranges.push(None);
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
                    instance::Range::Equal(lo)
                }
                (_, Some(lo), Some(hi)) => instance::Range::Between {
                    lower: check(lo)?,
                    upper: check(hi)?,
                },
                (_, Some(lo), None) if !ranged => instance::Range::AtLeast(check(lo)?),
                (_, None, Some(hi)) if !ranged => instance::Range::AtMost(check(hi)?),
                _ => {
                    return Err(mps::Error::InfiniteRow {
                        row: row.name.clone(),
                    }
                    .into());
                }
            };
            row_ranges.push(Some(built_range));
        }

        let kinds = original.kinds();
        let mut instance = instance::Instance::new(original.name().to_owned());
        instance.columns.reserve(original.columns().len());
        for ((column, &(lo, hi)), kind) in original.columns().iter().zip(&column_bounds).zip(kinds)
        {
            instance.column(column.name.clone(), lo, hi, kind);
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
            obj_factor: BigRational::one(),
            sense: original.sense(),
            constant: original.constant(),
            shape,
        })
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

        let mut row_ranges: Vec<Option<instance::Range>> = Vec::with_capacity(num_rows);
        for ((_, row), bounds) in kept_rows.iter().zip(row_bounds) {
            let Some(ScaledRowBounds {
                lower: lo,
                upper: hi,
                form,
            }) = bounds
            else {
                row_ranges.push(None);
                continue;
            };
            let check = |side: &BigInt| {
                Self::big_within(side, i64::MAX)
                    .ok_or_else(|| Self::unrep_big("row side", &row.name, side))
            };
            let built_range = match (row.kind, form, lo.as_ref(), hi.as_ref()) {
                (mps::Kind::Equal, ScaledRowForm::Single, Some(l), Some(h)) => {
                    let l = check(l)?;
                    let _ = check(h)?;
                    instance::Range::Equal(l)
                }
                (_, _, Some(l), Some(h)) => instance::Range::Between {
                    lower: check(l)?,
                    upper: check(h)?,
                },
                (_, ScaledRowForm::Single, Some(l), None) => instance::Range::AtLeast(check(l)?),
                (_, ScaledRowForm::Single, None, Some(h)) => instance::Range::AtMost(check(h)?),
                _ => {
                    return Err(mps::Error::InfiniteRow {
                        row: row.name.clone(),
                    }
                    .into());
                }
            };
            row_ranges.push(Some(built_range));
        }

        let kinds = original.kinds();
        let mut instance = instance::Instance::new(original.name().to_owned());
        instance.columns.reserve(num_cols);
        for ((column, &(lo, hi)), kind) in original.columns().iter().zip(&column_bounds).zip(kinds)
        {
            instance.column(column.name.clone(), lo, hi, kind);
        }
        instance.rows.reserve(num_rows);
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
            obj_factor: BigRational::new(obj_mul, obj_div),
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
        let outcome::Outcome::Optimal(view) = eng.solve(req).unwrap() else {
            panic!("expected optimal outcome");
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
}
