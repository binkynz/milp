//! Sequential MPS `BOUNDS` resolution, per-column decimal boxing, exact infinity-threshold
//! classification, and direct [`problem::Problem`] IR lowering.
//!
//! Evaluates bound records in file order and validates infinite-magnitude sides only after the
//! final line, so later overrides on the same side supersede earlier ones cleanly. Lowering to
//! [`problem::Problem`] preserves parsed `INDICATORS` as native
//! [`constraint::ConstraintKind::Indicator`] and binary `SOS` `S1` sets (and optionally matching
//! unit-weight binary linear rows) as native [`constraint::ConstraintKind::Cardinality`].

mod problem;

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::problem::{self as core_problem, metadata};
use milp_core::raw as core_raw;
use milp_exact::decimal;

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

    /// Lowers this parsed MPS model directly into a canonical [`core_problem::Problem`].
    pub fn to_problem(&self) -> Result<core_problem::Problem, mps::MpsProblemError> {
        self.to_problem_with(mps::LoweringOptions::default())
    }

    /// Lowers this parsed MPS model directly into a canonical [`core_problem::Problem`] with explicit
    /// [`mps::LoweringOptions`].
    pub fn to_problem_with(
        &self,
        options: mps::LoweringOptions,
    ) -> Result<core_problem::Problem, mps::MpsProblemError> {
        let (problem, _, _) = problem::lower_to_problem(self, options)?;

        Ok(problem)
    }

    /// Lowers this parsed MPS model into a deterministically permuted [`core_problem::Problem`].
    pub fn to_problem_permuted(
        &self,
        seed: u64,
    ) -> Result<core_problem::Problem, mps::MpsProblemError> {
        permute::apply_deterministic(self, seed).to_problem()
    }

    /// Lowers this parsed MPS model directly into a [`metadata::Labelled`] problem retaining
    /// original MPS column and constraint names.
    pub fn to_labelled_problem(
        &self,
        options: mps::LoweringOptions,
    ) -> Result<metadata::Labelled<String, String>, mps::MpsProblemError> {
        let (problem, col_labels, constraint_labels) = problem::lower_to_problem(self, options)?;

        Ok(metadata::Labelled::new(
            problem,
            col_labels,
            constraint_labels,
        )?)
    }

    /// Reconstructs a canonical [`mps::Mps`] model from a [`core_problem::Problem`].
    pub fn from_problem(problem: &core_problem::Problem) -> Result<mps::Mps, mps::MpsProblemError> {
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
