//! Sequential MPS `BOUNDS` resolution, per-column decimal boxing, exact infinity-threshold
//! classification, and direct [`core_problem::Problem`] IR lowering.
//!
//! Evaluates bound records in file order and validates infinite-magnitude sides only after the
//! final line, so later overrides on the same side supersede earlier ones cleanly. Lowering to
//! [`core_problem::Problem`] preserves parsed `INDICATORS` as native
//! [`core_problem::constraint::ConstraintKind::Indicator`] and binary `SOS` `S1` sets (and optionally matching
//! unit-weight binary linear rows) as native [`core_problem::constraint::ConstraintKind::Cardinality`].

mod problem;

use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::problem::{self as core_problem, metadata};
use milp_core::raw as core_raw;
use milp_exact::decimal;

use crate::mps::{self, permute, raw};

/// Evaluates sequential MPS `BOUNDS` resolution into per-column decimal boxes and integrality kinds.
#[derive(Clone, Copy, Debug)]
pub(super) struct Boxing<'m> {
    mps: &'m mps::Mps,
}

impl<'m> Boxing<'m> {
    pub(super) fn new(mps: &'m mps::Mps) -> Boxing<'m> {
        Boxing { mps }
    }

    pub(super) fn boxes(&self) -> Result<Vec<mps::DecimalBounds>, mps::Error> {
        let threshold = Threshold::new(self.mps.infinity());
        type SideSlot = (Option<decimal::Decimal>, Option<mps::Limit>);
        // Each side's value, the line whose infinite value on that side is still to refuse,
        // and whether a `0` lower bound is implicit (unset by any lower/fixed/binary/free card).
        let mut boxes: Vec<(SideSlot, SideSlot, bool)> = self
            .mps
            .columns()
            .iter()
            .map(|_| {
                (
                    (Some(decimal::Decimal::integer(0)), None),
                    (None, None),
                    true,
                )
            })
            .collect();

        for bound in self.mps.bounds() {
            let Some((lower, upper, implicit_zero)) = boxes.get_mut(bound.column) else {
                continue;
            };
            let kind = bound.kind;
            let set = |side: LoweredBound| match side {
                LoweredBound::Finite(value) => (Some(value), None),
                LoweredBound::Free => (None, None),
                LoweredBound::Refused => (None, Some(kind)),
            };
            match (kind, &bound.value) {
                (mps::Limit::Upper | mps::Limit::IntegerUpper, Some(value)) => {
                    if value.is_negative()
                        && *implicit_zero
                        && lower.0.as_ref().is_some_and(decimal::Decimal::is_zero)
                    {
                        *lower = (None, None);
                        *implicit_zero = false;
                    }
                    *upper = set(threshold.upper(value));
                }
                (mps::Limit::Lower | mps::Limit::IntegerLower, Some(value)) => {
                    *lower = set(threshold.lower(value));
                    *implicit_zero = false;
                }
                (mps::Limit::Fixed, Some(value)) if threshold.reaches(value) => {
                    *lower = (None, Some(kind));
                    *upper = (None, Some(kind));
                    *implicit_zero = false;
                }
                (mps::Limit::Fixed, Some(value)) => {
                    *lower = (Some(value.clone()), None);
                    *upper = (Some(value.clone()), None);
                    *implicit_zero = false;
                }
                (mps::Limit::Free, _) => {
                    *lower = (None, None);
                    *upper = (None, None);
                    *implicit_zero = false;
                }
                (mps::Limit::Minus, _) => {
                    *lower = (None, None);
                    *implicit_zero = false;
                }
                (mps::Limit::Plus, _) => *upper = (None, None),
                (mps::Limit::Binary, _) => {
                    *lower = (Some(decimal::Decimal::integer(0)), None);
                    *upper = (Some(decimal::Decimal::integer(1)), None);
                    *implicit_zero = false;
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
            .map(
                |(column, ((lower, low), (upper, up), _))| match low.or(up) {
                    Some(limit) => Err(mps::Error::InfiniteBound {
                        column: column.name.clone(),
                        limit,
                    }),
                    None => Ok((lower, upper)),
                },
            )
            .collect()
    }

    pub(super) fn kinds(&self) -> Vec<core_raw::RawVarKind> {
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

/// Outcome of classifying a decimal bound value against an MPS infinity threshold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum LoweredBound {
    /// Value lies strictly within the infinity threshold and sets a finite bound.
    Finite(decimal::Decimal),
    /// Value reaches the infinity threshold on the unbounded side and clears the bound.
    Free,
    /// Value reaches the infinity threshold on the infeasible side and must be refused.
    Refused,
}

// A file's infinity, compared exactly: a lower side at or below its negation is free, and an
// upper side at or above it; a lower side at or above it, or an upper side at or below its
// negation, is no limit anything can meet, and the caller refuses it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Threshold {
    infinity: num_rational::BigRational,
    zero: ZeroThreshold,
    limit_u128: Option<u128>,
}

impl Threshold {
    pub(super) fn new(infinity: &decimal::Decimal) -> Threshold {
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

    pub(super) fn reaches(&self, value: &decimal::Decimal) -> bool {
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

    /// Classifies a lower bound value against this infinity threshold.
    pub(super) fn lower(&self, value: &decimal::Decimal) -> LoweredBound {
        match (self.reaches(value), value.is_negative()) {
            (false, _) => LoweredBound::Finite(value.clone()),
            (true, true) => LoweredBound::Free,
            (true, false) => LoweredBound::Refused,
        }
    }

    /// Classifies an upper bound value against this infinity threshold.
    pub(super) fn upper(&self, value: &decimal::Decimal) -> LoweredBound {
        match (self.reaches(value), value.is_negative()) {
            (false, _) => LoweredBound::Finite(value.clone()),
            (true, false) => LoweredBound::Free,
            (true, true) => LoweredBound::Refused,
        }
    }
}

impl mps::Mps {
    /// Returns a continuous relaxation copy of this MPS problem with all integer markers and
    /// `LI`/`UI`/`BV` bounds converted to continuous `LO`/`UP` bounds.
    #[must_use]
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
    #[must_use]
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

                let lower = match lower.map(|value| threshold.lower(&value)) {
                    None | Some(LoweredBound::Free) => None,
                    Some(LoweredBound::Finite(value)) => Some(value),
                    Some(LoweredBound::Refused) => return Err(refused()),
                };
                let upper = match upper.map(|value| threshold.upper(&value)) {
                    None | Some(LoweredBound::Free) => None,
                    Some(LoweredBound::Finite(value)) => Some(value),
                    Some(LoweredBound::Refused) => return Err(refused()),
                };

                Ok((lower, upper))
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
    #[must_use]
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
        raw::problem::from_problem_with_labels(problem, None, None)
    }

    /// Reconstructs a canonical [`mps::Mps`] model from a [`metadata::Labelled`] problem.
    pub fn from_labelled_problem(
        labelled: &metadata::Labelled<String, String>,
    ) -> Result<mps::Mps, mps::MpsProblemError> {
        raw::problem::from_labelled_problem(labelled)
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
    model.boxes()
}

fn advance_stamp(seen: &mut [u32], stamp: &mut u32) {
    if *stamp == u32::MAX {
        seen.fill(0);
        *stamp = 1;
    } else {
        *stamp += 1;
    }
}

pub(super) fn validate_column_entries(model: &mps::Mps) -> Result<(), (String, usize, bool)> {
    let row_count = model.rows().len();
    let mut seen = vec![0_u32; row_count];
    let mut stamp = 0_u32;
    for column in model.columns() {
        advance_stamp(&mut seen, &mut stamp);
        for entry in &column.entries {
            let Some(slot) = seen.get_mut(entry.row) else {
                return Err((column.name.clone(), entry.row, true));
            };
            if !entry.value.is_zero() {
                if *slot == stamp {
                    return Err((column.name.clone(), entry.row, false));
                }
                *slot = stamp;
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
                        lowering::LoweredBound::Finite(val.clone())
                    } else if val.is_negative() {
                        lowering::LoweredBound::Free
                    } else {
                        lowering::LoweredBound::Refused
                    }
                );
                assert_eq!(
                    threshold.upper(&val),
                    if !expected {
                        lowering::LoweredBound::Finite(val.clone())
                    } else if !val.is_negative() {
                        lowering::LoweredBound::Free
                    } else {
                        lowering::LoweredBound::Refused
                    }
                );
            }
        }
    }

    #[test]
    fn explicit_zero_lower_preserved_against_negative_upper_across_kinds() {
        let cases = [
            " LO BND X 0\n UP BND X -5\n",
            " LI BND X 0\n UI BND X -5\n",
            " FX BND X 0\n UP BND X -5\n",
            " BV BND X\n UP BND X -5\n",
        ];
        for bounds in cases {
            let text = format!("NAME T\nROWS\n N OBJ\nCOLUMNS\n X OBJ 1\nBOUNDS\n{bounds}ENDATA\n");
            let model = crate::mps::Mps::parse(&text).unwrap();
            let expected = vec![(
                Some(decimal::Decimal::integer(0)),
                Some(decimal::Decimal::integer(-5)),
            )];
            assert_eq!(model.boxes().unwrap(), expected, "{bounds}");
            assert_eq!(
                lowering::resolve_boxes(&model).unwrap(),
                expected,
                "{bounds}"
            );
            assert_eq!(
                model.relax_integrality().boxes().unwrap(),
                expected,
                "relaxed {bounds}"
            );
        }
        // Implicit default lower bound still clears to -inf on negative UP.
        let implicit = crate::mps::Mps::parse(
            "NAME T\nROWS\n N OBJ\nCOLUMNS\n X OBJ 1\nBOUNDS\n UP BND X -5\nENDATA\n",
        )
        .unwrap();
        assert_eq!(
            implicit.boxes().unwrap(),
            vec![(None, Some(decimal::Decimal::integer(-5)))]
        );
    }

    #[test]
    fn validate_column_entries_stamp_wraps_and_reports_first_duplicate() {
        let mut seen = vec![u32::MAX, 42, 0];
        let mut stamp = u32::MAX;
        lowering::advance_stamp(&mut seen, &mut stamp);
        assert_eq!(stamp, 1);
        assert_eq!(seen, vec![0, 0, 0]);
        lowering::advance_stamp(&mut seen, &mut stamp);
        assert_eq!(stamp, 2);

        let text = "\
NAME DUP
ROWS
 E R0
 E R1
COLUMNS
 C0 R0 1
 C0 R1 2
 C1 R0 0
 C1 R0 1
 C1 R1 3
 C1 R1 4
 C1 R0 5
 C2 R0 1
 C2 R0 2
ENDATA
";
        let model = crate::mps::Mps::parse(text).unwrap();
        assert_eq!(
            lowering::validate_column_entries(&model),
            Err((String::from("C1"), 1, false))
        );
    }
}
