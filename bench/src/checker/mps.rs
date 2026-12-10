//! Independent exact MPS and MILP solution, duality, ray, and unreachability checking.
//!
//! Evaluates row activities and objectives using a fast checked `i128` path whenever operands are
//! integral and fit without overflow, falling back seamlessly to arbitrary-precision
//! [`num_bigint::BigInt`] / [`num_rational::BigRational`] arithmetic so no rounding error can ever
//! accept an infeasible solution or reject a valid one.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_core::raw;
use milp_exact::{decimal, rational};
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

    fn holds_scaled(&self, sum: &BigInt, den: &BigInt) -> Result<(), String> {
        if let Some(lower) = &self.lower
            && sum * lower.denom() < lower.numer() * den
        {
            return Err(format!("below lower side {lower}"));
        }
        if let Some(upper) = &self.upper
            && sum * upper.denom() > upper.numer() * den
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

        let sides = RowSides::of(self.file);
        if let Some((sums, row_shifts, common_den)) = self.activities_scaled_bigint(values) {
            for (((row, sum), &shift), side) in self
                .file
                .rows()
                .iter()
                .zip(&sums)
                .zip(&row_shifts)
                .zip(&sides)
            {
                let row_den = scaled_denom(&common_den, shift);
                side.holds_scaled(sum, row_den.as_ref()).map_err(|reason| {
                    let activity = BigRational::new(sum.clone(), row_den.into_owned());
                    checker::Rejection::Row {
                        row: row.name.clone(),
                        activity: activity.to_string(),
                        reason,
                    }
                })?;
            }

            let obj_act = self
                .file
                .rows()
                .iter()
                .position(|row| row.kind == mps::Kind::Free)
                .and_then(|idx| {
                    let sum = sums.get(idx)?;
                    let shift = *row_shifts.get(idx)?;
                    let row_den = scaled_denom(&common_den, shift);

                    Some(BigRational::new(sum.clone(), row_den.into_owned()))
                });

            return Ok(self.objective_from_single_activity(obj_act.as_ref()));
        }

        let activities = self.activities(values);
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

        if let Some((sums, row_shifts, common_den)) = self.activities_scaled_bigint(values) {
            return sums
                .into_iter()
                .zip(row_shifts)
                .map(|(sum, shift)| {
                    let row_den = scaled_denom(&common_den, shift);

                    BigRational::new(sum, row_den.into_owned())
                })
                .collect();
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

    fn activities_scaled_bigint(
        &self,
        values: &[BigRational],
    ) -> Option<(Vec<BigInt>, Vec<u32>, BigInt)> {
        let mut common_den = BigInt::one();
        for v in values {
            if v.is_zero() || v.is_integer() {
                continue;
            }
            let d = v.denom();
            if !(&common_den % d).is_zero() {
                common_den = rational::Rational::lcm(&common_den, d);
            }
        }

        let scaled_values: Vec<BigInt> = values
            .iter()
            .map(|v| {
                if v.is_zero() {
                    BigInt::zero()
                } else if v.is_integer() {
                    v.numer() * &common_den
                } else {
                    (&common_den / v.denom()) * v.numer()
                }
            })
            .collect();

        let n_rows = self.file.rows().len();
        let mut min_exps = vec![0_i32; n_rows];
        for (column, sx) in self.file.columns().iter().zip(&scaled_values) {
            if sx.is_zero() {
                continue;
            }
            for entry in &column.entries {
                if entry.value.is_zero() {
                    continue;
                }
                if let Some(slot) = min_exps.get_mut(entry.row) {
                    *slot = (*slot).min(entry.value.exponent());
                }
            }
        }

        let mut row_shifts = Vec::with_capacity(n_rows);
        for exp in min_exps {
            let shift = u32::try_from((-exp).max(0)).ok()?;
            if shift > 64 {
                return None;
            }
            row_shifts.push(shift);
        }

        let mut sums = vec![BigInt::zero(); n_rows];
        for (column, sx) in self.file.columns().iter().zip(&scaled_values) {
            if sx.is_zero() {
                continue;
            }
            for entry in &column.entries {
                if entry.value.is_zero() {
                    continue;
                }
                let shift = *row_shifts.get(entry.row)?;
                let scaled_c = decimal_scaled_pow10(&entry.value, shift)?;
                let slot = sums.get_mut(entry.row)?;
                if let Some(c_i64) = scaled_c.to_i64() {
                    *slot += sx * c_i64;
                } else {
                    *slot += sx * scaled_c;
                }
            }
        }

        Some((sums, row_shifts, common_den))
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

        self.objective_from_single_activity(activities.get(objective))
    }

    fn objective_from_single_activity(&self, activity: Option<&BigRational>) -> BigRational {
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

        activity.map_or_else(BigRational::zero, |act| act - constant)
    }
}

fn decimal_scaled_pow10(dec: &decimal::Decimal, shift: u32) -> Option<BigInt> {
    if dec.is_zero() {
        return Some(BigInt::zero());
    }
    let shift_i32 = i32::try_from(shift).ok()?;
    let total_exp = dec.exponent().checked_add(shift_i32)?;
    let exp_u32 = u32::try_from(total_exp).ok()?;
    if exp_u32 <= 18
        && let Some(m) = dec.mantissa_i128()
        && let Some(pow) = 10_i128.checked_pow(exp_u32)
        && let Some(prod) = m.checked_mul(pow)
    {
        return Some(BigInt::from(prod));
    }

    Some(dec.mantissa() * BigInt::from(10_u32).pow(exp_u32))
}

fn scaled_denom(common_den: &BigInt, shift: u32) -> std::borrow::Cow<'_, BigInt> {
    if shift == 0 {
        return std::borrow::Cow::Borrowed(common_den);
    }
    if shift <= 19
        && let Some(pow) = 10_u64.checked_pow(shift)
    {
        return std::borrow::Cow::Owned(common_den * pow);
    }

    std::borrow::Cow::Owned(common_den * BigInt::from(10_u32).pow(shift))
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
