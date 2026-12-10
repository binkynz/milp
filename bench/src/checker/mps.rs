//! Independent exact MPS and MILP solution, duality, ray, and unreachability checking.
//!
//! Evaluates row activities and objectives using a fast checked `i128` path whenever operands are
//! integral and fit without overflow, falling back seamlessly to arbitrary-precision
//! [`num_bigint::BigInt`] / [`num_rational::BigRational`] arithmetic so no rounding error can ever
//! accept an infeasible solution or reject a valid one.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::raw;
use milp_format::mps;

use crate::checker;

/// Exact row lower and upper sides derived directly from a parsed [`mps::Mps`] file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowSides {
    lower: Option<BigRational>,
    upper: Option<BigRational>,
}

impl RowSides {
    /// Computes exact `(lower, upper)` sides for every row of `file`.
    pub fn of(file: &mps::Mps) -> Vec<RowSides> {
        let rhs = RowSides::by_row(file.rhs(), file.rows().len());
        let ranges = RowSides::by_row(file.ranges(), file.rows().len());

        file.rows()
            .iter()
            .zip(rhs)
            .zip(ranges)
            .map(|((row, rhs), range)| {
                let rhs = rhs.unwrap_or_else(BigRational::zero);
                let (lower, upper) = match (row.kind, range) {
                    (mps::Kind::Free, _) => (None, None),
                    (mps::Kind::Equal, None) => (Some(rhs.clone()), Some(rhs)),
                    (mps::Kind::Equal, Some(range)) if range.is_negative() => {
                        (Some(&rhs + range), Some(rhs))
                    }
                    (mps::Kind::Equal, Some(range)) => (Some(rhs.clone()), Some(rhs + range)),
                    (mps::Kind::Less, None) => (None, Some(rhs)),
                    (mps::Kind::Less, Some(range)) => (Some(&rhs - range.abs()), Some(rhs)),
                    (mps::Kind::Greater, None) => (Some(rhs), None),
                    (mps::Kind::Greater, Some(range)) => {
                        (Some(rhs.clone()), Some(rhs + range.abs()))
                    }
                };

                RowSides { lower, upper }
            })
            .collect()
    }

    /// Lower side of the row, or `None` if unbounded below.
    pub fn lower(&self) -> Option<&BigRational> {
        self.lower.as_ref()
    }

    /// Upper side of the row, or `None` if unbounded above.
    pub fn upper(&self) -> Option<&BigRational> {
        self.upper.as_ref()
    }

    /// Verifies that `activity` lies within `[lower, upper]`.
    pub fn holds(&self, activity: &BigRational) -> Result<(), String> {
        if let Some(lower) = &self.lower
            && activity < lower
        {
            return Err(format!("below lower side {lower}"));
        }
        if let Some(upper) = &self.upper
            && activity > upper
        {
            return Err(format!("above upper side {upper}"));
        }

        Ok(())
    }

    fn by_row(entries: &[mps::Entry], rows: usize) -> Vec<Option<BigRational>> {
        let last: BTreeMap<usize, BigRational> = entries
            .iter()
            .map(|entry| (entry.row, entry.value.rational()))
            .collect();

        (0..rows).map(|row| last.get(&row).cloned()).collect()
    }
}

/// Independent exact checker operating directly on a parsed [`mps::Mps`] file.
#[derive(Clone, Copy, Debug)]
pub struct MpsChecker<'m> {
    file: &'m mps::Mps,
}

impl<'m> MpsChecker<'m> {
    /// Creates an exact checker for `file`.
    pub fn new(file: &'m mps::Mps) -> MpsChecker<'m> {
        MpsChecker { file }
    }

    /// Verifies that `values` satisfies every bound, integrality constraint, and row of the MPS
    /// file, and that its exact objective equals `claimed` in the file's own sense.
    pub fn check_point(
        &self,
        values: &[BigRational],
        claimed: &BigRational,
    ) -> Result<(), checker::Rejection> {
        let value = self.check_feasible(values)?;
        if value != *claimed {
            return Err(checker::Rejection::Value {
                claimed: claimed.to_string(),
                recomputed: value.to_string(),
            });
        }

        Ok(())
    }

    /// Verifies exact feasibility and integrality of `values` and returns its exact objective value
    /// in the file's own sense (including the negated objective RHS constant).
    pub fn check_feasible(
        &self,
        values: &[BigRational],
    ) -> Result<BigRational, checker::Rejection> {
        self.check_feasible_with_integrality(values, checker::Integrality::Kept)
    }

    /// Verifies exact feasibility of `values` (optionally relaxing integrality for pure-LP mode)
    /// and returns its exact objective value in the file's own sense.
    pub fn check_feasible_with_integrality(
        &self,
        values: &[BigRational],
        integrality: checker::Integrality,
    ) -> Result<BigRational, checker::Rejection> {
        let columns = self.file.columns();
        if values.len() != columns.len() {
            return Err(checker::Rejection::Count {
                columns: columns.len(),
                values: values.len(),
            });
        }

        let limits = ColumnLimits::of(self.file);
        for ((column, value), limit) in columns.iter().zip(values).zip(&limits) {
            limit
                .holds(value, integrality)
                .map_err(|reason| checker::Rejection::Column {
                    column: column.name.clone(),
                    value: value.to_string(),
                    reason,
                })?;
        }

        let activities = self.activities(values);
        let sides = RowSides::of(self.file);
        for ((row, activity), side) in self.file.rows().iter().zip(&activities).zip(&sides) {
            side.holds(activity)
                .map_err(|reason| checker::Rejection::Row {
                    row: row.name.clone(),
                    activity: activity.to_string(),
                    reason,
                })?;
        }

        Ok(self.objective_from_activities(&activities))
    }

    /// Verifies weak duality between an exact feasible `objective` and a proven dual `bound`
    /// in the file's optimization sense.
    pub fn check_duality(
        &self,
        objective: &BigRational,
        bound: &BigRational,
    ) -> Result<(), checker::Rejection> {
        let ok = match self.file.sense() {
            mps::Sense::Minimise => bound <= objective,
            mps::Sense::Maximise => bound >= objective,
        };
        if !ok {
            return Err(checker::Rejection::Duality {
                bound: bound.to_string(),
                objective: objective.to_string(),
                sense: match self.file.sense() {
                    mps::Sense::Minimise => "min",
                    mps::Sense::Maximise => "max",
                },
            });
        }

        Ok(())
    }

    /// Verifies an exact improving recession ray `(column_slot, direction)` in file coordinates.
    pub fn check_ray(
        &self,
        entries: &[(usize, BigRational)],
        integrality: checker::Integrality,
    ) -> Result<(), checker::Rejection> {
        let refused = |reason: String| checker::Rejection::Certificate {
            certificate: "ray".to_owned(),
            reason,
        };
        let columns = self.file.columns();
        let mut direction = vec![BigRational::zero(); columns.len()];
        for (slot, delta) in entries {
            *direction
                .get_mut(*slot)
                .ok_or_else(|| refused(format!("no column {slot}")))? = delta.clone();
        }
        if direction.iter().all(BigRational::is_zero) {
            return Err(refused("ray moves no column".to_owned()));
        }

        let limits = ColumnLimits::of(self.file);
        for ((column, delta), limit) in columns.iter().zip(&direction).zip(&limits) {
            let finite = if delta.is_positive() {
                limit.upper.is_some()
            } else {
                delta.is_negative() && limit.lower.is_some()
            };
            let fractional = integrality == checker::Integrality::Kept
                && limit.kind == raw::RawVarKind::Integer
                && !delta.is_integer();
            if finite || fractional {
                return Err(refused(format!(
                    "column {} moves by {delta} against its bounds",
                    column.name
                )));
            }
        }

        let activities = self.activities(&direction);
        let sides = RowSides::of(self.file);
        for ((row, moved), side) in self.file.rows().iter().zip(&activities).zip(&sides) {
            let below = side.lower().is_some() && moved.is_negative();
            let above = side.upper().is_some() && moved.is_positive();
            if below || above {
                return Err(refused(format!("row {} moves by {moved}", row.name)));
            }
        }

        let obj_delta = self
            .file
            .rows()
            .iter()
            .position(|row| row.kind == mps::Kind::Free)
            .and_then(|row| activities.get(row))
            .cloned()
            .unwrap_or_else(BigRational::zero);
        let improves = match self.file.sense() {
            mps::Sense::Minimise => obj_delta.is_negative(),
            mps::Sense::Maximise => obj_delta.is_positive(),
        };
        if !improves {
            return Err(refused(format!(
                "objective moves by {obj_delta} (does not improve)"
            )));
        }

        Ok(())
    }

    fn activities(&self, values: &[BigRational]) -> Vec<BigRational> {
        // Fast i128 path when all column values and matrix entries are exact i64 integers.
        let int_values: Option<Vec<i64>> = values
            .iter()
            .map(|v| v.is_integer().then(|| v.numer().to_i64()).flatten())
            .collect();

        if let Some(xs) = int_values
            && let Some(fast) = self.activities_i128(&xs)
        {
            return fast;
        }

        let mut sums: Vec<BigRational> = vec![BigRational::zero(); self.file.rows().len()];
        for (column, value) in self.file.columns().iter().zip(values) {
            if value.is_zero() {
                continue;
            }
            for entry in &column.entries {
                if let Some(slot) = sums.get_mut(entry.row) {
                    *slot += entry.value.rational() * value;
                }
            }
        }

        sums
    }

    fn activities_i128(&self, xs: &[i64]) -> Option<Vec<BigRational>> {
        let mut sums = vec![0_i128; self.file.rows().len()];
        for (column, &x) in self.file.columns().iter().zip(xs) {
            if x == 0 {
                continue;
            }
            for entry in &column.entries {
                let coeff = entry.value.to_i64()?;
                let prod = i128::from(coeff).checked_mul(i128::from(x))?;
                let slot = sums.get_mut(entry.row)?;
                *slot = slot.checked_add(prod)?;
            }
        }

        Some(
            sums.into_iter()
                .map(|v| BigRational::from_integer(BigInt::from(v)))
                .collect(),
        )
    }

    fn objective_from_activities(&self, activities: &[BigRational]) -> BigRational {
        let Some(objective) = self
            .file
            .rows()
            .iter()
            .position(|row| row.kind == mps::Kind::Free)
        else {
            return BigRational::zero();
        };
        let constant = self
            .file
            .rhs()
            .iter()
            .rev()
            .find(|entry| entry.row == objective)
            .map_or_else(BigRational::zero, |entry| entry.value.rational());

        activities
            .get(objective)
            .map_or_else(BigRational::zero, |activity| activity - constant)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ColumnLimits {
    lower: Option<BigRational>,
    upper: Option<BigRational>,
    kind: raw::RawVarKind,
}

impl ColumnLimits {
    fn of(file: &mps::Mps) -> Vec<ColumnLimits> {
        let mut by_col: BTreeMap<usize, Vec<&mps::Bound>> = BTreeMap::new();
        for bound in file.bounds() {
            by_col.entry(bound.column).or_default().push(bound);
        }

        file.columns()
            .iter()
            .enumerate()
            .map(|(slot, column)| {
                let start = ColumnLimits {
                    lower: Some(BigRational::zero()),
                    upper: None,
                    kind: column.kind,
                };
                by_col
                    .get(&slot)
                    .into_iter()
                    .flatten()
                    .fold(start, |limits, bound| {
                        limits.apply(bound.kind, bound.value.as_ref().map(|v| v.rational()))
                    })
            })
            .collect()
    }

    fn holds(&self, value: &BigRational, integrality: checker::Integrality) -> Result<(), String> {
        if let Some(lower) = &self.lower
            && value < lower
        {
            return Err(format!("below lower bound {lower}"));
        }
        if let Some(upper) = &self.upper
            && value > upper
        {
            return Err(format!("above upper bound {upper}"));
        }
        if integrality == checker::Integrality::Kept
            && self.kind == raw::RawVarKind::Integer
            && !value.is_integer()
        {
            return Err("not whole on an integer column".to_owned());
        }

        Ok(())
    }

    fn apply(self, kind: mps::Limit, value: Option<BigRational>) -> ColumnLimits {
        match (kind, value) {
            (mps::Limit::IntegerUpper, value) => ColumnLimits {
                kind: raw::RawVarKind::Integer,
                ..self.apply(mps::Limit::Upper, value)
            },
            (mps::Limit::IntegerLower, value) => ColumnLimits {
                kind: raw::RawVarKind::Integer,
                ..self.apply(mps::Limit::Lower, value)
            },
            (mps::Limit::Upper, Some(value)) => ColumnLimits {
                lower: match self.lower {
                    Some(lower) if lower.is_zero() && value < BigRational::zero() => None,
                    lower => lower,
                },
                upper: Some(value),
                ..self
            },
            (mps::Limit::Lower, Some(value)) => ColumnLimits {
                lower: Some(value),
                ..self
            },
            (mps::Limit::Fixed, Some(value)) => ColumnLimits {
                lower: Some(value.clone()),
                upper: Some(value),
                ..self
            },
            (mps::Limit::Free, _) => ColumnLimits {
                lower: None,
                upper: None,
                ..self
            },
            (mps::Limit::Minus, _) => ColumnLimits {
                lower: None,
                ..self
            },
            (mps::Limit::Plus, _) => ColumnLimits {
                upper: None,
                ..self
            },
            (mps::Limit::Binary, _) => ColumnLimits {
                lower: Some(BigRational::zero()),
                upper: Some(BigRational::from_integer(BigInt::from(1))),
                kind: raw::RawVarKind::Integer,
            },
            (mps::Limit::Upper | mps::Limit::Lower | mps::Limit::Fixed, None) => self,
        }
    }
}
