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
use thiserror::Error;

use milp_core::model::column as core_column;
use milp_core::model::problem;
use milp_format::entry;
use milp_format::{instance, mps};
use milp_simplex::row as simplex_row;

/// Reason why a candidate solution, bound, or certificate failed exact verification.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum Rejection {
    /// Solution vector length did not match the model's column count.
    #[error("{values} values provided for {columns} columns")]
    Count { columns: usize, values: usize },
    /// A column violated its lower/upper bound or integrality requirement.
    #[error("column {column} at {value}: {reason}")]
    Column {
        column: String,
        value: String,
        reason: String,
    },
    /// A constraint row activity fell outside its lower/upper side.
    #[error("row {row} at {activity}: {reason}")]
    Row {
        row: String,
        activity: String,
        reason: String,
    },
    /// Claimed objective value disagreed with the exact recomputed value.
    #[error("claimed objective {claimed} differs from recomputed {recomputed}")]
    Value { claimed: String, recomputed: String },
    /// Claimed dual bound contradicted an exact feasible primal objective.
    #[error("claimed dual bound {bound} exceeds primal objective {objective} (sense {sense})")]
    Duality {
        bound: String,
        objective: String,
        sense: &'static str,
    },
    /// An unboundedness ray or unreachability certificate failed exact verification.
    #[error("certificate {certificate}: {reason}")]
    Certificate { certificate: String, reason: String },
}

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
    ) -> Result<(), Rejection> {
        let value = self.check_feasible(values)?;
        if value != *claimed {
            return Err(Rejection::Value {
                claimed: claimed.to_string(),
                recomputed: value.to_string(),
            });
        }

        Ok(())
    }

    /// Verifies exact feasibility and integrality of `values` and returns its exact objective value
    /// in the file's own sense (including the negated objective RHS constant).
    pub fn check_feasible(&self, values: &[BigRational]) -> Result<BigRational, Rejection> {
        self.check_feasible_with_integrality(values, entry::Integrality::Kept)
    }

    /// Verifies exact feasibility of `values` (optionally relaxing integrality for pure-LP mode)
    /// and returns its exact objective value in the file's own sense.
    pub fn check_feasible_with_integrality(
        &self,
        values: &[BigRational],
        integrality: entry::Integrality,
    ) -> Result<BigRational, Rejection> {
        let columns = self.file.columns();
        if values.len() != columns.len() {
            return Err(Rejection::Count {
                columns: columns.len(),
                values: values.len(),
            });
        }

        let limits = ColumnLimits::of(self.file);
        for ((column, value), limit) in columns.iter().zip(values).zip(&limits) {
            limit
                .holds(value, integrality)
                .map_err(|reason| Rejection::Column {
                    column: column.name.clone(),
                    value: value.to_string(),
                    reason,
                })?;
        }

        let activities = self.activities(values);
        let sides = RowSides::of(self.file);
        for ((row, activity), side) in self.file.rows().iter().zip(&activities).zip(&sides) {
            side.holds(activity).map_err(|reason| Rejection::Row {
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
    ) -> Result<(), Rejection> {
        let ok = match self.file.sense() {
            mps::Sense::Minimise => bound <= objective,
            mps::Sense::Maximise => bound >= objective,
        };
        if !ok {
            return Err(Rejection::Duality {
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
        integrality: entry::Integrality,
    ) -> Result<(), Rejection> {
        let refused = |reason: String| Rejection::Certificate {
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
            let fractional = integrality == entry::Integrality::Kept
                && limit.kind == instance::Kind::Integer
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

    /// Independently verifies an entry-detected unreachability proof (either an empty rounded
    /// integer column box or an unreachable row activity) after re-proving every adopted free-side
    /// bound from its row.
    pub fn check_unreachable(
        &self,
        unreachable: &entry::Unreachable,
        adopted: &[entry::Adopted],
        integrality: entry::Integrality,
    ) -> Result<(), Rejection> {
        let refused = |reason: &str| Rejection::Certificate {
            certificate: format!("{unreachable:?}"),
            reason: reason.to_owned(),
        };
        let proven =
            ProvenBoxes::of(self.file, adopted, integrality).map_err(|reason| refused(&reason))?;
        let rounded = proven.rounded();

        match unreachable {
            entry::Unreachable::Column(name) => {
                let slot = self
                    .file
                    .columns()
                    .iter()
                    .position(|column| column.name == *name)
                    .ok_or_else(|| refused("no such column"))?;
                let empty = matches!(rounded.get(slot), Some((Some(lo), Some(hi))) if lo > hi);
                match (proven.is_integer(slot), empty) {
                    (true, true) => Ok(()),
                    (true, false) => Err(refused("column box holds an integer")),
                    (false, _) => Err(refused("column is not read as integer")),
                }
            }
            entry::Unreachable::Row(name) => {
                let row = self
                    .file
                    .rows()
                    .iter()
                    .position(|row| row.name == *name)
                    .ok_or_else(|| refused("no such row"))?;
                let mut least = Some(BigRational::zero());
                let mut most = Some(BigRational::zero());
                for (column, (lower, upper)) in self.file.columns().iter().zip(&rounded) {
                    for entry in column.entries.iter().filter(|entry| entry.row == row) {
                        let coeff = entry.value.rational();
                        let (lo, hi) = if coeff.is_negative() {
                            (upper, lower)
                        } else {
                            (lower, upper)
                        };
                        least = least
                            .zip(lo.as_ref())
                            .map(|(sum, side)| sum + &coeff * side);
                        most = most.zip(hi.as_ref()).map(|(sum, side)| sum + &coeff * side);
                    }
                }
                let sides = RowSides::of(self.file);
                let side = sides.get(row).ok_or_else(|| refused("no such row"))?;
                let below = matches!((&most, side.lower()), (Some(m), Some(lo)) if m < lo);
                let above = matches!((&least, side.upper()), (Some(l), Some(hi)) if l > hi);
                if below || above {
                    Ok(())
                } else {
                    Err(refused("row activity meets its sides"))
                }
            }
        }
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

/// Independent exact checker for lowered [`problem::MipProblem`] and [`instance::Instance`] MILP
/// models.
///
/// Uses checked `i128` accumulation with [`BigInt`]/[`BigRational`] overflow fallback for row
/// activities and objective evaluation.
pub struct MilpChecker;

impl MilpChecker {
    /// Verifies exact feasibility, integrality, objective value, and optional dual bound on a
    /// [`problem::MipProblem`] for rational solution `values` (in canonical column order).
    pub fn check_problem(
        prob: &problem::MipProblem,
        values: &[BigRational],
        claimed_objective: Option<&BigRational>,
        proven_bound: Option<&BigRational>,
    ) -> Result<BigRational, Rejection> {
        let n = prob.columns().len();
        if values.len() != n {
            return Err(Rejection::Count {
                columns: n,
                values: values.len(),
            });
        }

        for ((id, col), value) in prob.columns().iter().zip(values) {
            if let Some(lower) = col.lower().finite() {
                let lo = BigRational::from_integer(BigInt::from(lower));
                if *value < lo {
                    return Err(Rejection::Column {
                        column: format!("c{}", id.slot()),
                        value: value.to_string(),
                        reason: format!("below lower bound {lo}"),
                    });
                }
            }
            if let Some(upper) = col.upper().finite() {
                let hi = BigRational::from_integer(BigInt::from(upper));
                if *value > hi {
                    return Err(Rejection::Column {
                        column: format!("c{}", id.slot()),
                        value: value.to_string(),
                        reason: format!("above upper bound {hi}"),
                    });
                }
            }
            if col.integrality() == core_column::Integrality::Integer && !value.is_integer() {
                return Err(Rejection::Column {
                    column: format!("c{}", id.slot()),
                    value: value.to_string(),
                    reason: "not whole on an integer column".to_owned(),
                });
            }
        }

        for (id, row) in prob.rows().iter() {
            let activity = eval_linear_terms(
                row.terms().iter().map(|&(col, coeff)| (col.slot(), coeff)),
                values,
            );
            let range = row.range();
            let (lo, hi) = match range {
                simplex_row::Range::Equal(v) => (Some(v), Some(v)),
                simplex_row::Range::AtLeast(v) => (Some(v), None),
                simplex_row::Range::AtMost(v) => (None, Some(v)),
                simplex_row::Range::Between(b) => (Some(b.lower()), Some(b.upper())),
            };
            if let Some(lower) = lo {
                let lower_rat = BigRational::from_integer(BigInt::from(lower));
                if activity < lower_rat {
                    return Err(Rejection::Row {
                        row: format!("r{}", id.slot()),
                        activity: activity.to_string(),
                        reason: format!("below lower side {lower_rat}"),
                    });
                }
            }
            if let Some(upper) = hi {
                let upper_rat = BigRational::from_integer(BigInt::from(upper));
                if activity > upper_rat {
                    return Err(Rejection::Row {
                        row: format!("r{}", id.slot()),
                        activity: activity.to_string(),
                        reason: format!("above upper side {upper_rat}"),
                    });
                }
            }
        }

        let level = prob.objectives().levels().next().map(|(_, lvl)| lvl);
        let offset = level.map_or(0_i128, |lvl| lvl.offset());
        let terms = level
            .and_then(|lvl| prob.objectives().objective(lvl.objective()))
            .map_or(&[][..], |obj| obj.terms());
        let obj = eval_linear_terms(
            terms.iter().map(|&(col, coeff)| (col.slot(), coeff)),
            values,
        ) + BigRational::from_integer(BigInt::from(offset));

        if let Some(claimed) = claimed_objective
            && obj != *claimed
        {
            return Err(Rejection::Value {
                claimed: claimed.to_string(),
                recomputed: obj.to_string(),
            });
        }
        if let Some(bound) = proven_bound
            && *bound > obj
        {
            return Err(Rejection::Duality {
                bound: bound.to_string(),
                objective: obj.to_string(),
                sense: "min",
            });
        }

        Ok(obj)
    }

    /// Verifies exact feasibility, integrality, objective value, and optional dual bound on an
    /// [`instance::Instance`] for rational solution `values` (minimized primary objective `0`).
    pub fn check_instance(
        inst: &instance::Instance,
        values: &[BigRational],
        claimed_objective: Option<&BigRational>,
        proven_bound: Option<&BigRational>,
    ) -> Result<BigRational, Rejection> {
        let n = inst.columns.len();
        if values.len() != n {
            return Err(Rejection::Count {
                columns: n,
                values: values.len(),
            });
        }

        for (col, value) in inst.columns.iter().zip(values) {
            let lo = BigRational::from_integer(BigInt::from(col.lower));
            let hi = BigRational::from_integer(BigInt::from(col.upper));
            if *value < lo {
                return Err(Rejection::Column {
                    column: col.name.clone(),
                    value: value.to_string(),
                    reason: format!("below lower bound {lo}"),
                });
            }
            if *value > hi {
                return Err(Rejection::Column {
                    column: col.name.clone(),
                    value: value.to_string(),
                    reason: format!("above upper bound {hi}"),
                });
            }
            if col.kind == instance::Kind::Integer && !value.is_integer() {
                return Err(Rejection::Column {
                    column: col.name.clone(),
                    value: value.to_string(),
                    reason: "not whole on an integer column".to_owned(),
                });
            }
        }

        for row in &inst.rows {
            let activity = eval_linear_terms(
                row.terms.iter().map(|t| (t.column as usize, t.value)),
                values,
            );
            let (lo, hi) = match row.range {
                instance::Range::Equal(v) => (Some(v), Some(v)),
                instance::Range::AtLeast(v) => (Some(v), None),
                instance::Range::AtMost(v) => (None, Some(v)),
                instance::Range::Between { lower, upper } => (Some(lower), Some(upper)),
            };
            if let Some(lower) = lo {
                let lower_rat = BigRational::from_integer(BigInt::from(lower));
                if activity < lower_rat {
                    return Err(Rejection::Row {
                        row: row.name.clone(),
                        activity: activity.to_string(),
                        reason: format!("below lower side {lower_rat}"),
                    });
                }
            }
            if let Some(upper) = hi {
                let upper_rat = BigRational::from_integer(BigInt::from(upper));
                if activity > upper_rat {
                    return Err(Rejection::Row {
                        row: row.name.clone(),
                        activity: activity.to_string(),
                        reason: format!("above upper side {upper_rat}"),
                    });
                }
            }
        }

        let terms = inst
            .objectives
            .first()
            .map_or(&[][..], |obj| obj.terms.as_slice());
        let obj = eval_linear_terms(terms.iter().map(|t| (t.column as usize, t.value)), values);

        if let Some(claimed) = claimed_objective
            && obj != *claimed
        {
            return Err(Rejection::Value {
                claimed: claimed.to_string(),
                recomputed: obj.to_string(),
            });
        }
        if let Some(bound) = proven_bound
            && *bound > obj
        {
            return Err(Rejection::Duality {
                bound: bound.to_string(),
                objective: obj.to_string(),
                sense: "min",
            });
        }

        Ok(obj)
    }
}

/// Evaluates `sum_k coeff_k * values[col_k]` using a fast checked `i128` path for integral
/// coordinates with exact `BigRational` fallback on fractional values or `i128` overflow.
fn eval_linear_terms(
    terms: impl Iterator<Item = (usize, i64)> + Clone,
    values: &[BigRational],
) -> BigRational {
    let mut small = 0_i128;
    let mut exact = true;
    for (slot, coeff) in terms.clone() {
        if coeff == 0 {
            continue;
        }
        let Some(val) = values.get(slot) else {
            continue;
        };
        if val.is_integer()
            && let Some(v_i64) = val.numer().to_i64()
            && let Some(prod) = i128::from(coeff).checked_mul(i128::from(v_i64))
            && let Some(next) = small.checked_add(prod)
        {
            small = next;
        } else {
            exact = false;
            break;
        }
    }
    if exact {
        return BigRational::from_integer(BigInt::from(small));
    }

    let mut total = BigRational::zero();
    for (slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        if let Some(val) = values.get(slot)
            && !val.is_zero()
        {
            total += BigRational::from_integer(BigInt::from(coeff)) * val;
        }
    }

    total
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ColumnLimits {
    lower: Option<BigRational>,
    upper: Option<BigRational>,
    kind: instance::Kind,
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

    fn holds(&self, value: &BigRational, integrality: entry::Integrality) -> Result<(), String> {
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
        if integrality == entry::Integrality::Kept
            && self.kind == instance::Kind::Integer
            && !value.is_integer()
        {
            return Err("not whole on an integer column".to_owned());
        }

        Ok(())
    }

    fn apply(self, kind: mps::Limit, value: Option<BigRational>) -> ColumnLimits {
        match (kind, value) {
            (mps::Limit::IntegerUpper, value) => ColumnLimits {
                kind: instance::Kind::Integer,
                ..self.apply(mps::Limit::Upper, value)
            },
            (mps::Limit::IntegerLower, value) => ColumnLimits {
                kind: instance::Kind::Integer,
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
                kind: instance::Kind::Integer,
            },
            (mps::Limit::Upper | mps::Limit::Lower | mps::Limit::Fixed, None) => self,
        }
    }
}

struct ProvenBoxes {
    lower: Vec<Option<BigRational>>,
    upper: Vec<Option<BigRational>>,
    integer: Vec<bool>,
}

impl ProvenBoxes {
    fn of(
        file: &mps::Mps,
        adopted: &[entry::Adopted],
        integrality: entry::Integrality,
    ) -> Result<ProvenBoxes, String> {
        let limits = ColumnLimits::of(file);
        let mut proven = ProvenBoxes {
            lower: limits.iter().map(|l| l.lower.clone()).collect(),
            upper: limits.iter().map(|l| l.upper.clone()).collect(),
            integer: limits
                .iter()
                .map(|l| {
                    integrality == entry::Integrality::Kept && l.kind == instance::Kind::Integer
                })
                .collect(),
        };
        let sides = RowSides::of(file);
        let mut pending: Vec<&entry::Adopted> = adopted.iter().collect();
        while let Some(first) = pending.first().copied() {
            let before = pending.len();
            let mut left = Vec::new();
            for item in pending {
                let col = file
                    .columns()
                    .iter()
                    .position(|c| c.name == item.column())
                    .ok_or_else(|| format!("no column {}", item.column()))?;
                if proven.proves(file, &sides, item, col)? {
                    let val = BigRational::from_integer(BigInt::from(item.value()));
                    proven.take(col, item.side(), val);
                } else {
                    left.push(item);
                }
            }
            if left.len() == before {
                return Err(format!(
                    "row {} does not prove {:?} side {} of column {}",
                    first.row(),
                    first.side(),
                    first.value(),
                    first.column()
                ));
            }
            pending = left;
        }

        Ok(proven)
    }

    fn rounded(&self) -> Vec<(Option<BigRational>, Option<BigRational>)> {
        (0..self.integer.len()).map(|c| self.extremes(c)).collect()
    }

    fn is_integer(&self, col: usize) -> bool {
        self.integer.get(col).copied().unwrap_or(false)
    }

    fn proves(
        &self,
        file: &mps::Mps,
        sides: &[RowSides],
        item: &entry::Adopted,
        col: usize,
    ) -> Result<bool, String> {
        let row = file
            .rows()
            .iter()
            .position(|r| r.name == item.row())
            .ok_or_else(|| format!("no row {}", item.row()))?;
        let stated = match item.side() {
            entry::Side::Lower => self.lower.get(col),
            entry::Side::Upper => self.upper.get(col),
        };
        if stated.is_some_and(Option::is_some) {
            return Ok(true);
        }
        let Some(row_sides) = sides.get(row) else {
            return Ok(false);
        };
        let terms: Vec<BigRational> = file
            .columns()
            .iter()
            .map(|column| {
                column
                    .entries
                    .iter()
                    .filter(|e| e.row == row)
                    .fold(BigRational::zero(), |sum, e| sum + e.value.rational())
            })
            .collect();
        let own = terms.get(col).cloned().unwrap_or_else(BigRational::zero);
        if own.is_zero() {
            return Ok(false);
        }
        let mut least = Some(BigRational::zero());
        let mut most = Some(BigRational::zero());
        for (other, coeff) in terms.iter().enumerate() {
            if other == col || coeff.is_zero() {
                continue;
            }
            let (lower, upper) = self.extremes(other);
            let (lo, hi) = if coeff.is_negative() {
                (upper, lower)
            } else {
                (lower, upper)
            };
            least = least.zip(lo).map(|(sum, side)| sum + coeff * side);
            most = most.zip(hi).map(|(sum, side)| sum + coeff * side);
        }
        let from_upper = row_sides
            .upper()
            .zip(least)
            .map(|(side, rest)| ((side - rest) / &own, own.is_positive()));
        let from_lower = row_sides
            .lower()
            .zip(most)
            .map(|(side, rest)| ((side - rest) / &own, own.is_negative()));
        let value = BigRational::from_integer(BigInt::from(item.value()));
        let is_int = self.is_integer(col);

        Ok([from_upper, from_lower]
            .into_iter()
            .flatten()
            .any(|(bound, upward)| match (item.side(), upward) {
                (entry::Side::Upper, true) if is_int => value >= bound.floor(),
                (entry::Side::Upper, true) => value >= bound,
                (entry::Side::Lower, false) if is_int => value <= bound.ceil(),
                (entry::Side::Lower, false) => value <= bound,
                _ => false,
            }))
    }

    fn take(&mut self, col: usize, side: entry::Side, value: BigRational) {
        let slot = match side {
            entry::Side::Lower => self.lower.get_mut(col),
            entry::Side::Upper => self.upper.get_mut(col),
        };
        if let Some(slot @ None) = slot {
            *slot = Some(value);
        }
    }

    fn extremes(&self, col: usize) -> (Option<BigRational>, Option<BigRational>) {
        let lower = self.lower.get(col).cloned().flatten();
        let upper = self.upper.get(col).cloned().flatten();
        if self.is_integer(col) {
            (
                lower.as_ref().map(BigRational::ceil),
                upper.as_ref().map(BigRational::floor),
            )
        } else {
            (lower, upper)
        }
    }
}
