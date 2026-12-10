//! Sequential MPS `BOUNDS` resolution, per-column decimal boxing, exact infinity-threshold
//! classification, and direct [`problem::Problem`] IR lowering.
//!
//! Evaluates bound records in file order and validates infinite-magnitude sides only after the
//! final line, so later overrides on the same side supersede earlier ones cleanly. Lowering to
//! [`problem::Problem`] preserves parsed `INDICATORS` as native
//! [`constraint::ConstraintKind::Indicator`] and binary `SOS` `S1` sets (and optionally matching
//! unit-weight binary linear rows) as native [`constraint::ConstraintKind::Cardinality`].

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::problem::{self, builder, column, constraint, metadata, objective, scalar};
use milp_core::{domain, raw as core_raw, scale};
use milp_exact::{decimal, number};

use crate::mps::{self, permute, raw};

/// Evaluates sequential MPS `BOUNDS` resolution into per-column decimal boxes and integrality kinds.
#[derive(Clone, Copy, Debug)]
pub(in crate::mps) struct Boxing<'m> {
    mps: &'m mps::Mps,
}

impl<'m> Boxing<'m> {
    pub(in crate::mps) fn new(mps: &'m mps::Mps) -> Boxing<'m> {
        Boxing { mps }
    }

    pub(in crate::mps) fn boxes(&self) -> Result<Vec<mps::DecimalBounds>, mps::Error> {
        let threshold = Threshold::new(self.mps.infinity());
        // Each side's value, and the line whose infinite value on that side is still to refuse.
        let mut boxes: Vec<[(Option<decimal::Decimal>, Option<mps::Limit>); 2]> = self
            .mps
            .columns()
            .iter()
            .map(|_| [(Some(decimal::Decimal::integer(0)), None), (None, None)])
            .collect();

        for bound in self.mps.bounds() {
            let Some([lower, upper]) = boxes.get_mut(bound.column) else {
                continue;
            };
            let kind = bound.kind;
            let set = |side: Option<Option<decimal::Decimal>>| {
                side.map_or((None, Some(kind)), |side| (side, None))
            };
            match (kind, &bound.value) {
                (mps::Limit::Upper | mps::Limit::IntegerUpper, Some(value)) => {
                    if value.is_negative()
                        && lower.0.as_ref().is_some_and(decimal::Decimal::is_zero)
                    {
                        *lower = (None, None);
                    }
                    *upper = set(threshold.upper(value));
                }
                (mps::Limit::Lower | mps::Limit::IntegerLower, Some(value)) => {
                    *lower = set(threshold.lower(value));
                }
                (mps::Limit::Fixed, Some(value)) if threshold.reaches(value) => {
                    *lower = (None, Some(kind));
                    *upper = (None, Some(kind));
                }
                (mps::Limit::Fixed, Some(value)) => {
                    *lower = (Some(value.clone()), None);
                    *upper = (Some(value.clone()), None);
                }
                (mps::Limit::Free, _) => {
                    *lower = (None, None);
                    *upper = (None, None);
                }
                (mps::Limit::Minus, _) => *lower = (None, None),
                (mps::Limit::Plus, _) => *upper = (None, None),
                (mps::Limit::Binary, _) => {
                    *lower = (Some(decimal::Decimal::integer(0)), None);
                    *upper = (Some(decimal::Decimal::integer(1)), None);
                }
                (
                    mps::Limit::Upper
                    | mps::Limit::Lower
                    | mps::Limit::Fixed
                    | mps::Limit::IntegerLower
                    | mps::Limit::IntegerUpper,
                    None,
                ) => {}
            }
        }

        self.mps
            .columns()
            .iter()
            .zip(boxes)
            .map(|(column, [(lower, low), (upper, up)])| match low.or(up) {
                Some(limit) => Err(mps::Error::InfiniteBound {
                    column: column.name.clone(),
                    limit,
                }),
                None => Ok((lower, upper)),
            })
            .collect()
    }

    pub(in crate::mps) fn kinds(&self) -> Vec<core_raw::RawVarKind> {
        let mut kinds: Vec<core_raw::RawVarKind> = self
            .mps
            .columns()
            .iter()
            .map(|column| column.kind)
            .collect();

        for bound in self
            .mps
            .bounds()
            .iter()
            .filter(|bound| bound.kind.integral())
        {
            if let Some(kind) = kinds.get_mut(bound.column) {
                *kind = core_raw::RawVarKind::Integer;
            }
        }

        kinds
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZeroThreshold {
    WithinLimit,
    ReachesLimit,
}

// A file's infinity, compared exactly: a lower side at or below its negation is free, and an
// upper side at or above it; a lower side at or above it, or an upper side at or below its
// negation, is no limit anything can meet, and the caller refuses it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::mps) struct Threshold {
    infinity: BigRational,
    zero: ZeroThreshold,
    limit_u128: Option<u128>,
}

impl Threshold {
    pub(in crate::mps) fn new(infinity: &decimal::Decimal) -> Threshold {
        let rational = infinity.rational();
        let zero = if rational.is_positive() {
            ZeroThreshold::WithinLimit
        } else {
            ZeroThreshold::ReachesLimit
        };
        let limit_u128 = if !rational.is_negative() && rational.is_integer() {
            rational.numer().to_u128()
        } else {
            None
        };

        Threshold {
            infinity: rational,
            zero,
            limit_u128,
        }
    }

    pub(in crate::mps) fn reaches(&self, value: &decimal::Decimal) -> bool {
        if value.is_zero() {
            return self.zero == ZeroThreshold::ReachesLimit;
        }
        if let Some(limit) = self.limit_u128
            && let Some(mantissa) = value.mantissa_i128()
        {
            let mag = mantissa.unsigned_abs();
            let exponent = value.exponent();
            if exponent == 0 {
                return mag >= limit;
            }
            if exponent < 0 {
                return match 10_u128.checked_pow(exponent.unsigned_abs()) {
                    Some(pow) => mag / pow >= limit,
                    None => limit == 0,
                };
            }
            if let Some(scaled) = 10_u128
                .checked_pow(exponent.unsigned_abs())
                .and_then(|pow| mag.checked_mul(pow))
            {
                return scaled >= limit;
            }
        }

        value.rational().abs() >= self.infinity
    }

    // The lower side a value gives: Some(None) where it is no limit, None where it is refused.
    pub(in crate::mps) fn lower(
        &self,
        value: &decimal::Decimal,
    ) -> Option<Option<decimal::Decimal>> {
        match (self.reaches(value), value.is_negative()) {
            (false, _) => Some(Some(value.clone())),
            (true, true) => Some(None),
            (true, false) => None,
        }
    }

    // The upper side a value gives: Some(None) where it is no limit, None where it is refused.
    pub(in crate::mps) fn upper(
        &self,
        value: &decimal::Decimal,
    ) -> Option<Option<decimal::Decimal>> {
        match (self.reaches(value), value.is_negative()) {
            (false, _) => Some(Some(value.clone())),
            (true, false) => Some(None),
            (true, true) => None,
        }
    }
}

impl mps::Mps {
    /// Returns a continuous relaxation copy of this MPS problem with all integer markers and
    /// `LI`/`UI`/`BV` bounds converted to continuous `LO`/`UP` bounds.
    pub fn relax_integrality(&self) -> mps::Mps {
        let columns: Vec<mps::Column> = self
            .columns()
            .iter()
            .map(|col| mps::Column {
                name: col.name.clone(),
                kind: core_raw::RawVarKind::Continuous,
                entries: col.entries.clone(),
            })
            .collect();

        let mut bounds = Vec::with_capacity(self.bounds().len());
        for b in self.bounds() {
            match b.kind {
                mps::Limit::IntegerLower => bounds.push(mps::Bound {
                    column: b.column,
                    kind: mps::Limit::Lower,
                    value: b.value.clone(),
                }),
                mps::Limit::IntegerUpper => bounds.push(mps::Bound {
                    column: b.column,
                    kind: mps::Limit::Upper,
                    value: b.value.clone(),
                }),
                mps::Limit::Binary => {
                    bounds.push(mps::Bound {
                        column: b.column,
                        kind: mps::Limit::Lower,
                        value: Some(decimal::Decimal::integer(0)),
                    });
                    bounds.push(mps::Bound {
                        column: b.column,
                        kind: mps::Limit::Upper,
                        value: Some(decimal::Decimal::integer(1)),
                    });
                }
                other => bounds.push(mps::Bound {
                    column: b.column,
                    kind: other,
                    value: b.value.clone(),
                }),
            }
        }

        let sections = mps::Sections::new(
            self.rows().to_vec(),
            columns,
            self.rhs().to_vec(),
            self.ranges().to_vec(),
            bounds,
        )
        .with_indicators(self.indicators().to_vec())
        .with_sos(self.sos().to_vec());
        mps::Mps::new(self.name().to_owned(), self.sense(), sections)
            .with_objname(self.objname().map(ToOwned::to_owned))
            .with_infinity(self.infinity().clone())
    }

    /// Returns the objective's constant offset in the file's sense (the negated last `RHS` entry
    /// on the primary objective row, unaffected by `infinity`).
    pub fn constant(&self) -> decimal::Decimal {
        self.objective()
            .and_then(|objective| self.rhs().iter().rev().find(|entry| entry.row == objective))
            .map_or_else(
                || decimal::Decimal::integer(0),
                |entry| entry.value.negated(),
            )
    }

    /// Resolves each row's `(lower, upper)` decimal right-hand sides (`None` for an open side).
    pub fn sides(&self) -> Result<Vec<mps::DecimalBounds>, mps::Error> {
        let threshold = Threshold::new(self.infinity());
        let rhs = mps::Mps::by_row(self.rhs(), self.rows().len());
        let ranges = mps::Mps::by_row(self.ranges(), self.rows().len());
        let far = |rhs: &decimal::Decimal,
                   step: &decimal::Decimal|
         -> Result<Option<decimal::Decimal>, mps::Error> {
            if threshold.reaches(step) {
                return Ok(None);
            }

            Ok(Some(rhs.add(step)?))
        };

        self.rows()
            .iter()
            .zip(rhs)
            .zip(ranges)
            .map(|((row, rhs), range)| {
                let rhs = rhs.unwrap_or_else(|| decimal::Decimal::integer(0));
                let refused = || mps::Error::InfiniteSide {
                    row: row.name.clone(),
                };
                if row.kind != mps::Kind::Free && range.is_some() && threshold.reaches(&rhs) {
                    return Err(refused());
                }
                let (lower, upper) = match (row.kind, range) {
                    (mps::Kind::Free, _) => return Ok((None, None)),
                    (mps::Kind::Equal, None) => (Some(rhs.clone()), Some(rhs)),
                    (mps::Kind::Equal, Some(range)) if range.is_negative() => {
                        (far(&rhs, &range)?, Some(rhs))
                    }
                    (mps::Kind::Equal, Some(range)) => (Some(rhs.clone()), far(&rhs, &range)?),
                    (mps::Kind::Less, None) => (None, Some(rhs)),
                    (mps::Kind::Less, Some(range)) => {
                        (far(&rhs, &range.abs().negated())?, Some(rhs))
                    }
                    (mps::Kind::Greater, None) => (Some(rhs), None),
                    (mps::Kind::Greater, Some(range)) => {
                        (Some(rhs.clone()), far(&rhs, &range.abs())?)
                    }
                };

                Ok((
                    lower
                        .map(|lower| threshold.lower(&lower).ok_or_else(refused))
                        .transpose()?
                        .flatten(),
                    upper
                        .map(|upper| threshold.upper(&upper).ok_or_else(refused))
                        .transpose()?
                        .flatten(),
                ))
            })
            .collect()
    }

    /// Lowers this parsed MPS model into an unscaled exact-decimal [`core_raw::RawModel`].
    pub fn to_raw(&self) -> Result<core_raw::RawModel, mps::MpsRawError> {
        raw::to_raw(self)
    }

    /// Lowers this parsed MPS model into a deterministically permuted [`core_raw::RawModel`].
    pub fn to_raw_permuted(&self, seed: u64) -> Result<core_raw::RawModel, mps::MpsRawError> {
        raw::to_raw_permuted(self, seed)
    }

    /// Reconstructs a canonical `Mps` model from an unscaled [`core_raw::RawModel`].
    pub fn from_raw(model: &core_raw::RawModel) -> Result<mps::Mps, mps::MpsRawError> {
        raw::from_raw(model)
    }

    /// Returns a copy with constraint rows and variable columns deterministically permuted via
    /// Fisher-Yates using `seed`, preserving primary objective row identity and exact semantics.
    pub fn permute(&self, seed: mps::PermuteSeed) -> mps::Mps {
        permute::apply(self, seed)
    }

    /// Lowers this parsed MPS model directly into a canonical [`problem::Problem`].
    pub fn to_problem(&self) -> Result<problem::Problem, mps::MpsProblemError> {
        self.to_problem_with(mps::LoweringOptions::default())
    }

    /// Lowers this parsed MPS model directly into a canonical [`problem::Problem`] with explicit
    /// [`mps::LoweringOptions`].
    pub fn to_problem_with(
        &self,
        options: mps::LoweringOptions,
    ) -> Result<problem::Problem, mps::MpsProblemError> {
        let (problem, _, _) = lower_to_problem(self, options)?;

        Ok(problem)
    }

    /// Lowers this parsed MPS model into a deterministically permuted [`problem::Problem`].
    pub fn to_problem_permuted(&self, seed: u64) -> Result<problem::Problem, mps::MpsProblemError> {
        permute::apply_deterministic(self, seed).to_problem()
    }

    /// Lowers this parsed MPS model directly into a [`metadata::Labelled`] problem retaining
    /// original MPS column and constraint names.
    pub fn to_labelled_problem(
        &self,
        options: mps::LoweringOptions,
    ) -> Result<metadata::Labelled<String, String>, mps::MpsProblemError> {
        let (problem, col_labels, constraint_labels) = lower_to_problem(self, options)?;

        Ok(metadata::Labelled::new(
            problem,
            col_labels,
            constraint_labels,
        )?)
    }

    /// Reconstructs a canonical [`mps::Mps`] model from a [`problem::Problem`].
    pub fn from_problem(problem: &problem::Problem) -> Result<mps::Mps, mps::MpsProblemError> {
        raw::from_problem_with_labels(problem, None, None)
    }

    /// Reconstructs a canonical [`mps::Mps`] model from a [`metadata::Labelled`] problem.
    pub fn from_labelled_problem(
        labelled: &metadata::Labelled<String, String>,
    ) -> Result<mps::Mps, mps::MpsProblemError> {
        raw::from_labelled_problem(labelled)
    }

    fn by_row(entries: &[mps::Entry], rows: usize) -> Vec<Option<decimal::Decimal>> {
        let mut values = vec![None; rows];

        for entry in entries {
            if let Some(value) = values.get_mut(entry.row) {
                *value = Some(entry.value.clone());
            }
        }

        values
    }
}

pub(super) fn resolve_boxes(model: &mps::Mps) -> Result<Vec<mps::DecimalBounds>, mps::Error> {
    let mut boxes = model.boxes()?;
    let mut has_explicit_zero_lo = vec![false; model.columns().len()];
    let mut has_neg_up_after_explicit_zero = vec![false; model.columns().len()];

    // Detect columns where an explicit `LO 0` / `LI 0` was cleared by a subsequent negative
    // `UP` / `UI` in `Mps::boxes()`, and restore `Some(0)` unless overridden by `FR`/`MI`/`FX`/etc.
    for bound in model.bounds() {
        let Some(exp_zero) = has_explicit_zero_lo.get_mut(bound.column) else {
            continue;
        };
        let Some(cleared) = has_neg_up_after_explicit_zero.get_mut(bound.column) else {
            continue;
        };
        match (bound.kind, &bound.value) {
            (mps::Limit::Lower | mps::Limit::IntegerLower, Some(val)) => {
                *exp_zero = val.is_zero() && val.rational() < model.infinity().rational();
                *cleared = false;
            }
            (mps::Limit::Upper | mps::Limit::IntegerUpper, Some(val)) => {
                if val.is_negative() && *exp_zero {
                    *cleared = true;
                }
            }
            (mps::Limit::Fixed | mps::Limit::Free | mps::Limit::Minus | mps::Limit::Binary, _) => {
                *exp_zero = false;
                *cleared = false;
            }
            (mps::Limit::Plus, _) | (_, None) => {}
        }
    }

    for (slot, restored) in boxes.iter_mut().zip(has_neg_up_after_explicit_zero) {
        if restored && slot.0.is_none() {
            slot.0 = Some(decimal::Decimal::integer(0));
        }
    }

    Ok(boxes)
}

pub(super) fn validate_column_entries(model: &mps::Mps) -> Result<(), (String, usize, bool)> {
    let row_count = model.rows().len();
    for column in model.columns() {
        let mut seen_rows = BTreeSet::new();
        for entry in &column.entries {
            if entry.row >= row_count {
                return Err((column.name.clone(), entry.row, true));
            }
            if !entry.value.is_zero() && !seen_rows.insert(entry.row) {
                return Err((column.name.clone(), entry.row, false));
            }
        }
    }

    Ok(())
}

fn lower_to_problem(
    model: &mps::Mps,
    options: mps::LoweringOptions,
) -> Result<(problem::Problem, Vec<String>, Vec<String>), mps::MpsProblemError> {
    let linear_only = model.indicators().is_empty() && model.sos().is_empty();
    if matches!(options.scale, scale::ScalePolicy::Snap) && linear_only {
        return lower_via_scaler(model, options.scale);
    }

    match try_direct_problem(model, options) {
        Ok(result) => Ok(result),
        Err(err) if linear_only && is_direct_scaling_overflow(&err) => {
            lower_via_scaler(model, options.scale)
        }
        Err(err) => Err(err),
    }
}

fn is_direct_scaling_overflow(err: &mps::MpsProblemError) -> bool {
    matches!(
        err,
        mps::MpsProblemError::Build(
            builder::Error::BoundOutOfRange
                | builder::Error::CoefficientOutOfRange
                | builder::Error::Overflow
                | builder::Error::Scalar(
                    scalar::ScalarError::Overflow
                        | scalar::ScalarError::CoefficientLimitExceeded { .. }
                )
        )
    )
}

fn lower_via_scaler(
    model: &mps::Mps,
    scale_policy: scale::ScalePolicy,
) -> Result<(problem::Problem, Vec<String>, Vec<String>), mps::MpsProblemError> {
    let raw_model = raw::to_raw(model).map_err(map_raw_err)?;
    let spec = scale::ExactScaler::new(scale_policy).scale(&raw_model, None)?;
    let problem = problem::Problem::from_scaled_spec(&spec)?;
    let col_labels = spec.columns.iter().map(|col| col.name.clone()).collect();
    let constraint_labels = spec.rows.iter().map(|row| row.name.clone()).collect();

    Ok((problem, col_labels, constraint_labels))
}

fn map_raw_err(err: mps::MpsRawError) -> mps::MpsProblemError {
    match err {
        mps::MpsRawError::Mps(e) => mps::MpsProblemError::Mps(e),
        mps::MpsRawError::Raw(e) => mps::MpsProblemError::Raw(e),
        mps::MpsRawError::MultipleObjectives { count } => {
            mps::MpsProblemError::MultipleObjectives { count }
        }
        mps::MpsRawError::Decimal(e) => mps::MpsProblemError::Decimal(e),
        mps::MpsRawError::InfiniteRow { row } => mps::MpsProblemError::InfiniteRow { row },
        mps::MpsRawError::DuplicateEntry { column } => {
            mps::MpsProblemError::DuplicateEntry { column }
        }
        mps::MpsRawError::Dangling { what, index } => {
            mps::MpsProblemError::Dangling { what, index }
        }
        mps::MpsRawError::UnsupportedConstruct { what } => mps::MpsProblemError::InvalidIndicator {
            row: String::from(what),
            reason: "construct cannot be lowered via RawModel",
        },
    }
}

fn try_direct_problem(
    model: &mps::Mps,
    options: mps::LoweringOptions,
) -> Result<(problem::Problem, Vec<String>, Vec<String>), mps::MpsProblemError> {
    if let Err((col_name, row_idx, dangling)) = validate_column_entries(model) {
        return Err(if dangling {
            mps::MpsProblemError::Dangling {
                what: "row",
                index: row_idx,
            }
        } else {
            mps::MpsProblemError::DuplicateEntry { column: col_name }
        });
    }
    if u32::try_from(model.columns().len()).is_err() {
        return Err(mps::MpsProblemError::TooLarge);
    }

    let mut boxes = resolve_boxes(model)?;
    if let scale::ScalePolicy::Compat(compat) = options.scale
        && compat.zero_lower_neg_upper == scale::ZeroLowerNegUpper::FreeLower
    {
        for (lower, upper) in &mut boxes {
            if lower.as_ref().is_some_and(decimal::Decimal::is_zero)
                && upper.as_ref().is_some_and(decimal::Decimal::is_negative)
            {
                *lower = None;
            }
        }
    }

    let kinds = model.kinds();
    let sides = model.sides()?;
    let row_count = model.rows().len();
    let col_count = model.columns().len();

    let mut row_indicators: Vec<Vec<&mps::Indicator>> = vec![Vec::new(); row_count];
    for ind in model.indicators() {
        if ind.column >= col_count {
            return Err(mps::MpsProblemError::Dangling {
                what: "column",
                index: ind.column,
            });
        }
        let Some(row) = model.rows().get(ind.row) else {
            return Err(mps::MpsProblemError::Dangling {
                what: "row",
                index: ind.row,
            });
        };
        if row.kind == mps::Kind::Free {
            return Err(mps::MpsProblemError::InvalidIndicator {
                row: row.name.clone(),
                reason: "indicator cannot target an N (free) row",
            });
        }
        if let Some(list) = row_indicators.get_mut(ind.row) {
            list.push(ind);
        }
    }

    for sos in model.sos() {
        for entry in &sos.entries {
            if entry.column >= col_count {
                return Err(mps::MpsProblemError::Dangling {
                    what: "column",
                    index: entry.column,
                });
            }
        }
    }

    let mut builder = builder::Builder::new();
    let mut col_ids = Vec::with_capacity(col_count);
    let mut is_binary = Vec::with_capacity(col_count);
    let mut col_labels = Vec::with_capacity(col_count);

    for ((col, (lower, upper)), kind) in model.columns().iter().zip(boxes).zip(kinds) {
        let integrality = match kind {
            core_raw::RawVarKind::Integer => column::Integrality::Integer,
            core_raw::RawVarKind::Continuous => column::Integrality::Continuous,
        };
        let bounds =
            scalar::Bounds::new(lower.clone(), upper.clone()).map_err(builder::Error::from)?;
        let col_binary = is_binary_box(lower.as_ref(), upper.as_ref(), integrality);
        let id = builder.add_var(bounds, integrality)?;
        col_ids.push(id);
        is_binary.push(col_binary);
        col_labels.push(col.name.clone());
    }

    let objective_row = model.objective();
    let ranged: BTreeSet<usize> = model.ranges().iter().map(|entry| entry.row).collect();
    let mut row_slot: Vec<Option<usize>> = vec![None; row_count];
    let mut constraint_meta = Vec::new();

    for (index, (row, (lower, upper))) in model.rows().iter().zip(sides).enumerate() {
        if row.kind == mps::Kind::Free {
            continue;
        }
        let is_ranged = ranged.contains(&index);
        let finite = match (&lower, &upper) {
            (Some(_), Some(_)) => true,
            (Some(_), None) | (None, Some(_)) => !is_ranged,
            (None, None) => false,
        };
        if !finite {
            return Err(mps::MpsProblemError::InfiniteRow {
                row: row.name.clone(),
            });
        }
        if let Some(slot) = row_slot.get_mut(index) {
            *slot = Some(constraint_meta.len());
        }
        constraint_meta.push((index, row.name.as_str(), lower, upper));
    }

    let mut row_terms: Vec<Vec<(column::Id, decimal::Decimal)>> =
        vec![Vec::new(); constraint_meta.len()];
    let mut obj_terms: Vec<(column::Id, decimal::Decimal)> = Vec::new();

    for (col_idx, column) in model.columns().iter().enumerate() {
        let Some(&col_id) = col_ids.get(col_idx) else {
            continue;
        };
        for entry in column.entries.iter().filter(|entry| !entry.value.is_zero()) {
            if Some(entry.row) == objective_row {
                obj_terms.push((col_id, entry.value.clone()));
            } else if let Some(Some(slot)) = row_slot.get(entry.row)
                && let Some(terms) = row_terms.get_mut(*slot)
            {
                terms.push((col_id, entry.value.clone()));
            }
        }
    }

    let mut constraint_labels = Vec::with_capacity(constraint_meta.len() + model.sos().len());
    let mut tag_counter = 0_u32;

    for ((row_idx, row_name, lower, upper), terms) in constraint_meta.into_iter().zip(row_terms) {
        let range = decimal_bounds_to_range(lower, upper).ok_or_else(|| {
            mps::MpsProblemError::InfiniteRow {
                row: row_name.to_owned(),
            }
        })?;
        let indicators_for_row = row_indicators.get(row_idx).map_or(&[][..], Vec::as_slice);
        if !indicators_for_row.is_empty() {
            for ind in indicators_for_row {
                let Some(&lit) = col_ids.get(ind.column) else {
                    return Err(mps::MpsProblemError::Dangling {
                        what: "column",
                        index: ind.column,
                    });
                };
                let origin = next_origin(&mut tag_counter)?;
                builder
                    .add_indicator(
                        lit,
                        ind.active_on,
                        constraint::IndicatorMode::If,
                        terms.clone(),
                        range.clone(),
                        origin,
                    )
                    .map_err(|err| match err {
                        builder::Error::InvalidIndicator { reason } => {
                            mps::MpsProblemError::InvalidIndicator {
                                row: row_name.to_owned(),
                                reason,
                            }
                        }
                        other => mps::MpsProblemError::Build(other),
                    })?;
                constraint_labels.push(row_name.to_owned());
            }
            continue;
        }

        let origin = next_origin(&mut tag_counter)?;
        let promoted = if options.cardinality == mps::CardinalityLowering::SosAndLinear {
            try_cardinality_from_linear(&terms, &range, &is_binary)?
        } else {
            None
        };
        if let Some((cols, sense, rhs)) = promoted {
            builder.add_cardinality(cols, sense, rhs, origin)?;
        } else {
            builder.add_linear(terms, range, origin)?;
        }
        constraint_labels.push(row_name.to_owned());
    }

    for (sos_idx, sos) in model.sos().iter().enumerate() {
        if sos.kind == mps::SosKind::S2 {
            return Err(mps::MpsProblemError::UnsupportedSos {
                name: sos.name.clone(),
                kind: mps::SosKind::S2,
                reason: "SOS2 constraints cannot be represented natively as Cardinality",
            });
        }
        let mut member_cols = Vec::with_capacity(sos.entries.len());
        for entry in &sos.entries {
            if is_binary.get(entry.column).copied() != Some(true) {
                return Err(mps::MpsProblemError::UnsupportedSos {
                    name: sos.name.clone(),
                    kind: mps::SosKind::S1,
                    reason: "SOS1 requires binary [0, 1] integer columns for native Cardinality lowering",
                });
            }
            let Some(&col_id) = col_ids.get(entry.column) else {
                return Err(mps::MpsProblemError::Dangling {
                    what: "column",
                    index: entry.column,
                });
            };
            member_cols.push(col_id);
        }
        let origin = next_origin(&mut tag_counter)?;
        builder
            .add_cardinality(member_cols, constraint::CardinalitySense::AtMost, 1, origin)
            .map_err(|err| match err {
                builder::Error::InvalidCardinality { reason } => {
                    mps::MpsProblemError::UnsupportedSos {
                        name: sos.name.clone(),
                        kind: mps::SosKind::S1,
                        reason,
                    }
                }
                other => mps::MpsProblemError::Build(other),
            })?;
        constraint_labels.push(if sos.name.is_empty() {
            format!("sos_{sos_idx}")
        } else {
            sos.name.clone()
        });
    }

    if objective_row.is_some() {
        let sense = match model.sense() {
            mps::Sense::Minimise => objective::Sense::Minimize,
            mps::Sense::Maximise => objective::Sense::Maximize,
        };
        builder.add_level(
            sense,
            obj_terms,
            model.constant(),
            objective::HoldRule::Exact,
        )?;
    }

    Ok((builder.build()?, col_labels, constraint_labels))
}

fn next_origin(tag_counter: &mut u32) -> Result<constraint::Origin, mps::MpsProblemError> {
    let origin = constraint::Origin::Model(constraint::Tag::new(*tag_counter));
    *tag_counter = tag_counter
        .checked_add(1)
        .ok_or(mps::MpsProblemError::TooLarge)?;

    Ok(origin)
}

fn decimal_bounds_to_range(
    lower: Option<decimal::Decimal>,
    upper: Option<decimal::Decimal>,
) -> Option<scalar::LinearRange<decimal::Decimal>> {
    match (lower, upper) {
        (Some(lo), Some(hi)) if lo == hi => Some(scalar::LinearRange::eq(lo)),
        (Some(lo), Some(hi)) => scalar::LinearRange::between(lo, hi).ok(),
        (Some(lo), None) => Some(scalar::LinearRange::ge(lo)),
        (None, Some(hi)) => Some(scalar::LinearRange::le(hi)),
        (None, None) => None,
    }
}

fn is_binary_box(
    lower: Option<&decimal::Decimal>,
    upper: Option<&decimal::Decimal>,
    integrality: column::Integrality,
) -> bool {
    if integrality != column::Integrality::Integer {
        return false;
    }
    let (Some(lo), Some(hi)) = (lower, upper) else {
        return false;
    };
    let lo_int = number::Rational::from_decimal(lo).ceil_bigint();
    let hi_int = number::Rational::from_decimal(hi).floor_bigint();

    lo_int >= BigInt::from(0) && hi_int <= BigInt::from(1) && lo_int <= hi_int
}

fn try_cardinality_from_linear(
    terms: &[(column::Id, decimal::Decimal)],
    range: &scalar::LinearRange<decimal::Decimal>,
    is_binary: &[bool],
) -> Result<Option<(Vec<column::Id>, constraint::CardinalitySense, u32)>, mps::MpsProblemError> {
    if terms.len() < 2
        || !terms
            .iter()
            .all(|&(id, _)| is_binary.get(id.slot()).copied() == Some(true))
    {
        return Ok(None);
    }

    let (lo_rat, hi_rat) = range
        .clone()
        .into_rationals()
        .map_err(builder::Error::from)?;
    let rat_terms: Vec<(column::Id, number::Rational)> = terms
        .iter()
        .filter(|(_, val)| !val.is_zero())
        .map(|(id, val)| (*id, number::Rational::from_decimal(val)))
        .collect();
    let cleared =
        scalar::clear_rational_linear(rat_terms, lo_rat, hi_rat).map_err(builder::Error::from)?;
    if cleared.terms.len() < 2 {
        return Ok(None);
    }
    let all_pos_one = cleared.terms.iter().all(|&(_, coeff)| coeff == 1);
    let all_neg_one = !all_pos_one && cleared.terms.iter().all(|&(_, coeff)| coeff == -1);
    if !all_pos_one && !all_neg_one {
        return Ok(None);
    }

    let (sense, raw_k) = match (all_pos_one, cleared.range) {
        (true, domain::Range::AtMost(k)) => (constraint::CardinalitySense::AtMost, k),
        (true, domain::Range::AtLeast(k)) => (constraint::CardinalitySense::AtLeast, k),
        (true, domain::Range::Equal(k)) => (constraint::CardinalitySense::Equal, k),
        (false, domain::Range::AtMost(k)) => (
            constraint::CardinalitySense::AtLeast,
            k.checked_neg().unwrap_or(-1),
        ),
        (false, domain::Range::AtLeast(k)) => (
            constraint::CardinalitySense::AtMost,
            k.checked_neg().unwrap_or(-1),
        ),
        (false, domain::Range::Equal(k)) => (
            constraint::CardinalitySense::Equal,
            k.checked_neg().unwrap_or(-1),
        ),
        (_, domain::Range::Between(_)) => return Ok(None),
    };

    let Ok(rhs) = u32::try_from(raw_k) else {
        return Ok(None);
    };
    let cols = cleared.terms.into_iter().map(|(id, _)| id).collect();

    Ok(Some((cols, sense, rhs)))
}

#[cfg(test)]
mod tests {
    use milp_exact::decimal;

    use crate::mps::lowering;

    #[test]
    fn fast_path_threshold_agrees_with_exact_rationals() {
        let cases = ["1e20", "0", "-1", "100.5", "1e40"];
        let values = [
            "0",
            "1",
            "-1",
            "99.5",
            "100.5",
            "-100.5",
            "99999999999999999999",
            "100000000000000000000",
            "-100000000000000000000",
            "100000000000000000000.5",
            "99999999999999999999.999999",
            "1e20",
            "-1e20",
            "1e39",
            "1e-50",
            "-1e50",
        ];
        for inf_str in cases {
            let inf: decimal::Decimal = inf_str.parse().unwrap();
            let threshold = lowering::Threshold::new(&inf);
            let exact_inf = inf.rational();
            for val_str in values {
                let val: decimal::Decimal = val_str.parse().unwrap();
                let expected = num_traits::Signed::abs(&val.rational()) >= exact_inf;
                assert_eq!(
                    threshold.reaches(&val),
                    expected,
                    "inf={inf_str}, val={val_str}"
                );
                assert_eq!(
                    threshold.lower(&val),
                    if !expected {
                        Some(Some(val.clone()))
                    } else if val.is_negative() {
                        Some(None)
                    } else {
                        None
                    }
                );
                assert_eq!(
                    threshold.upper(&val),
                    if !expected {
                        Some(Some(val.clone()))
                    } else if !val.is_negative() {
                        Some(None)
                    } else {
                        None
                    }
                );
            }
        }
    }
}
