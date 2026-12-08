//! Bidirectional postsolve mapping between original and presolved MIP problems.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

pub mod lazy;
pub(crate) mod map;

use std::borrow::Cow;

use num_traits::ToPrimitive as _;

use milp_core::domain;
use milp_core::model::{column, row};
use milp_core::space::{self, point, solution};
use milp_exact::number;

use crate::record;

/// Bidirectional mapping between an original problem and its presolved form.
///
/// Maps reduced points (integral, scaled rational, exact rational, or relaxed) back to original
/// columns by restoring fixed values, splitting merged runs in tie order, and evaluating
/// substituted columns in reverse (LIFO) order. Also crushes original points, linear rows, row
/// multipliers, and lexicographic ranks onto the reduced problem.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Postsolve {
    map: Option<map::Map>,
    records: Vec<record::Record>,
}

/// Fate of an original column in the reduced problem.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fate {
    /// Column survived presolve under this reduced column identifier (possibly with equal bounds).
    Kept(column::Id),
    /// Column was removed at a single value for the recorded [`record::Fixing`] reason.
    Fixed {
        /// Value taken by the removed column.
        value: i64,
        /// Justification under which the column was fixed.
        fixing: record::Fixing,
    },
    /// Column was merged into a parallel run stood for by reduced column `into`.
    Merged {
        /// Reduced column holding the merged run's sum.
        into: column::Id,
        /// This original column's own upper bound (its lower bound is `0`).
        upper: i64,
    },
    /// Column was eliminated via an exact defining equality (`denom * column = rhs + sum c_j x_j`)
    /// stored at this index in the postsolve substitution list.
    Substituted(u32),
}

/// Fate of an original row in the reduced problem.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RowFate {
    /// Row survived presolve under reduced identifier `row`, with `constant` shifted from fixed
    /// columns into its sides.
    Kept {
        /// Reduced row identifier.
        row: row::Id,
        /// Sum of fixed column contributions subtracted from the row's sides.
        constant: i128,
    },
    /// Row was removed because active variable bounds already satisfied its range.
    Removed,
    /// Merged column's gate row was folded into the surviving reduced row `into`.
    Joined {
        /// Reduced row carrying the combined constraint.
        into: row::Id,
    },
}

impl Postsolve {
    /// Creates an identity postsolve representing an unreduced problem.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            map: None,
            records: Vec::new(),
        }
    }

    /// Returns `true` when no reductions were applied and this mapping is the identity.
    #[must_use]
    pub const fn is_identity(&self) -> bool {
        self.map.is_none()
    }

    /// Returns all reduction records applied during presolve, in application order.
    #[must_use]
    pub fn records(&self) -> &[record::Record] {
        &self.records
    }

    /// Returns the fate of original `column`, or `None` if `column` is out of range.
    #[must_use]
    pub fn status(&self, col: column::Id) -> Option<Fate> {
        match &self.map {
            None => Some(Fate::Kept(col)),
            Some(map) => map.columns().get(col.slot()).copied(),
        }
    }

    /// Returns the original column identifier corresponding to reduced `column`, or `None` if
    /// out of range.
    #[must_use]
    pub fn original(&self, col: column::Id) -> Option<column::Id> {
        match &self.map {
            None => Some(col),
            Some(map) => map.originals().get(col.slot()).copied(),
        }
    }

    /// Returns the original columns represented by reduced `column`, paired with each member's
    /// upper bound when `column` stands for a merged run (in uncrush fill order), or a single
    /// `(original, None)` entry otherwise.
    #[must_use]
    pub fn members(&self, col: column::Id) -> Vec<(column::Id, Option<i64>)> {
        match self.map.as_ref().and_then(|map| map.run(col)) {
            Some(run) => run
                .members()
                .iter()
                .map(|(member, upper)| (*member, Some(*upper)))
                .collect(),
            None => self
                .original(col)
                .map(|original| (original, None))
                .into_iter()
                .collect(),
        }
    }

    /// Returns the fate of original `row`, or `None` if `row` is out of range.
    #[must_use]
    pub fn row(&self, r: row::Id) -> Option<RowFate> {
        match &self.map {
            None => Some(RowFate::Kept {
                row: r,
                constant: 0,
            }),
            Some(map) => map.rows().get(r.slot()).copied(),
        }
    }

    /// Lifts a reduced integral `point` back to original column order, restoring fixed values,
    /// splitting merged runs, and evaluating substituted columns in reverse (LIFO) order.
    #[must_use]
    pub fn uncrush<'p>(&self, pt: &'p point::Point) -> Cow<'p, point::Point> {
        let Some(map) = &self.map else {
            return Cow::Borrowed(pt);
        };

        let mut values: Vec<i64> = map
            .columns()
            .iter()
            .map(|listed| match listed {
                Fate::Kept(id) => pt.value(*id).unwrap_or(0),
                Fate::Fixed { value, .. } => *value,
                Fate::Merged { .. } | Fate::Substituted(_) => 0,
            })
            .collect();
        for run in map.runs() {
            for (col, taken) in run.split(pt.value(run.head()).unwrap_or(0)) {
                if let Some(value) = values.get_mut(col.slot()) {
                    *value = taken;
                }
            }
        }
        for sub in map.substitutions().iter().rev() {
            let evaluated = sub.evaluate_i64(&values);
            if let Some(slot) = values.get_mut(sub.column().slot()) {
                *slot = evaluated;
            }
        }

        Cow::Owned(point::Point::new(values))
    }

    /// Lifts a reduced integral `point` back to original column order, returning `None` if a kept
    /// column is missing or any substituted column's exact LIFO recovery overflows `i64`.
    #[must_use]
    pub fn try_uncrush<'p>(&self, pt: &'p point::Point) -> Option<Cow<'p, point::Point>> {
        let Some(map) = &self.map else {
            return Some(Cow::Borrowed(pt));
        };

        let mut values: Vec<i64> = map
            .columns()
            .iter()
            .map(|listed| match listed {
                Fate::Kept(id) => pt.value(*id),
                Fate::Fixed { value, .. } => Some(*value),
                Fate::Merged { .. } | Fate::Substituted(_) => Some(0),
            })
            .collect::<Option<Vec<i64>>>()?;
        for run in map.runs() {
            for (col, taken) in run.split(pt.value(run.head())?) {
                if let Some(value) = values.get_mut(col.slot()) {
                    *value = taken;
                }
            }
        }
        for sub in map.substitutions().iter().rev() {
            let evaluated = sub.try_evaluate_i64(&values)?;
            if let Some(slot) = values.get_mut(sub.column().slot()) {
                *slot = evaluated;
            }
        }

        Some(Cow::Owned(point::Point::new(values)))
    }

    /// Evaluates substituted columns selected by `should_settle` in reverse (LIFO) order over an
    /// original point's `values` slice.
    pub fn settle_substituted(
        &self,
        values: &mut [i64],
        should_settle: impl Fn(column::Id) -> bool,
    ) {
        let Some(map) = &self.map else {
            return;
        };
        for sub in map.substitutions().iter().rev() {
            if should_settle(sub.column()) {
                let evaluated = sub.evaluate_i64(values);
                if let Some(slot) = values.get_mut(sub.column().slot()) {
                    *slot = evaluated;
                }
            }
        }
    }

    /// Lifts a scaled rational point `values[j] / scale` (`scale > 0`) from reduced columns back
    /// to original columns via exact LIFO substitution evaluation, returning `None` if `scale <= 0`,
    /// merged runs are present, a column is missing, or any lifted numerator overflows `i64`.
    #[must_use]
    pub fn uncrush_scaled(&self, values: &[i64], scale: i64) -> Option<Vec<i64>> {
        if scale <= 0 {
            return None;
        }
        let Some(map) = &self.map else {
            return Some(values.to_vec());
        };
        if !map.runs().is_empty() {
            return None;
        }
        let scale_i128 = i128::from(scale);
        let mut lifted: Vec<i128> = map
            .columns()
            .iter()
            .map(|listed| match listed {
                Fate::Kept(id) => Some(i128::from(*values.get(id.slot())?)),
                Fate::Fixed { value, .. } => i128::from(*value).checked_mul(scale_i128),
                Fate::Substituted(_) => Some(0),
                Fate::Merged { .. } => None,
            })
            .collect::<Option<Vec<_>>>()?;
        for sub in map.substitutions().iter().rev() {
            let evaluated = sub.evaluate_scaled(&lifted, scale_i128)?;
            if let Some(slot) = lifted.get_mut(sub.column().slot()) {
                *slot = evaluated;
            }
        }

        lifted.into_iter().map(|v| i64::try_from(v).ok()).collect()
    }

    /// Lifts a reduced exact rational point `values` back to original column coordinates using
    /// exact [`number::Rational`] arithmetic (handling fixed values, merged runs, and arbitrary-
    /// precision LIFO substitutions without integer overflow).
    ///
    /// Returns `None` if any kept reduced column index is missing from `values`.
    #[must_use]
    pub fn uncrush_rational(&self, values: &[number::Rational]) -> Option<Vec<number::Rational>> {
        let Some(map) = &self.map else {
            return Some(values.to_vec());
        };

        let mut lifted: Vec<number::Rational> = map
            .columns()
            .iter()
            .map(|listed| match listed {
                Fate::Kept(id) => values.get(id.slot()).cloned(),
                Fate::Fixed { value, .. } => Some(number::Rational::from(*value)),
                Fate::Merged { .. } | Fate::Substituted(_) => Some(number::Rational::zero()),
            })
            .collect::<Option<Vec<_>>>()?;
        for run in map.runs() {
            let head_val = values.get(run.head().slot())?.clone();
            for (col, taken) in run.split_rational(head_val) {
                if let Some(slot) = lifted.get_mut(col.slot()) {
                    *slot = taken;
                }
            }
        }
        for sub in map.substitutions().iter().rev() {
            let evaluated = sub.evaluate_rational(&lifted)?;
            if let Some(slot) = lifted.get_mut(sub.column().slot()) {
                *slot = evaluated;
            }
        }

        Some(lifted)
    }

    /// Returns `true` when every original feasible point admits a reduced representation (false
    /// after any dominated fixing, dual fixing, or parallel column merge).
    #[must_use]
    pub fn keeps_every_point(&self) -> bool {
        self.map.as_ref().is_none_or(|map| {
            map.runs().is_empty()
                && !map.columns().iter().any(|listed| {
                    matches!(
                        listed,
                        Fate::Fixed {
                            fixing: record::Fixing::Dominated | record::Fixing::Dual,
                            ..
                        }
                    )
                })
                && !self.records.iter().any(|listed| {
                    matches!(
                        listed,
                        record::Record::SlackFolded { .. }
                            | record::Record::Fixed {
                                fixing: record::Fixing::Dominated | record::Fixing::Dual,
                                ..
                            }
                    )
                })
        })
    }

    /// Returns `true` when reduced `column` carries the sum of a merged column run.
    #[must_use]
    pub fn stands(&self, col: column::Id) -> bool {
        self.map.as_ref().is_some_and(|map| map.run(col).is_some())
    }

    /// Lifts a reduced floating-point `point` back to original column order.
    #[must_use]
    pub fn uncrush_relaxed(&self, pt: point::Relaxed) -> point::Relaxed {
        let Some(map) = &self.map else {
            return pt;
        };

        let mut values: Vec<f64> = map
            .columns()
            .iter()
            .map(|listed| match listed {
                Fate::Kept(id) => pt.value(*id).unwrap_or(0.0),
                Fate::Fixed { value, .. } => value.to_f64().unwrap_or(0.0),
                Fate::Merged { .. } | Fate::Substituted(_) => 0.0,
            })
            .collect();
        for run in map.runs() {
            for (col, taken) in run.split_relaxed(pt.value(run.head()).unwrap_or(0.0)) {
                if let Some(value) = values.get_mut(col.slot()) {
                    *value = taken;
                }
            }
        }
        for sub in map.substitutions().iter().rev() {
            let evaluated = sub.evaluate_f64(&values);
            if let Some(slot) = values.get_mut(sub.column().slot()) {
                *slot = evaluated;
            }
        }

        point::Relaxed::new(values)
    }

    /// Projects an original integral `point` onto the reduced columns, summing merged runs and
    /// returning `None` if `point` violates a forced/probed/dominated/dual fixing, breaks a
    /// defining substitution equality, or overflows `i64`.
    #[must_use]
    pub fn crush(&self, pt: point::Point) -> Option<point::Point> {
        let Some(map) = &self.map else {
            return Some(pt);
        };
        let broken = (0_u32..)
            .zip(map.columns())
            .any(|(slot, listed)| match listed {
                Fate::Fixed {
                    value,
                    fixing:
                        record::Fixing::Forced
                        | record::Fixing::Probed
                        | record::Fixing::Dominated
                        | record::Fixing::Dual,
                } => pt.value(column::Id::new(slot)) != Some(*value),
                Fate::Fixed {
                    fixing: record::Fixing::Chosen,
                    ..
                }
                | Fate::Kept(_)
                | Fate::Merged { .. }
                | Fate::Substituted(_) => false,
            })
            || self.records.iter().any(|listed| match listed {
                record::Record::Fixed {
                    column,
                    value,
                    fixing: record::Fixing::Dominated | record::Fixing::Dual,
                } => pt.value(*column) != Some(*value),
                _ => false,
            });
        if broken {
            return None;
        }
        for sub in map.substitutions() {
            let expected = sub.evaluate_checked(&pt)?;
            let actual = i128::from(pt.value(sub.column())?);
            if actual != expected {
                return None;
            }
        }

        let mut values = map
            .originals()
            .iter()
            .map(|id| pt.value(*id))
            .collect::<Option<Vec<i64>>>()?;
        for run in map.runs() {
            let total = run
                .members()
                .iter()
                .try_fold(0_i64, |total, (col, _)| total.checked_add(pt.value(*col)?))?;
            *values.get_mut(run.head().slot())? = total;
        }

        Some(point::Point::new(values))
    }

    /// Rewrites an original linear row `(terms, range)` over the reduced columns, expanding
    /// substitutions in forward order, folding fixed columns into the sides, and collapsing merged
    /// runs; returns `None` if any coefficient or side leaves `i64` or a merged run has unequal
    /// coefficients in `terms`.
    #[must_use]
    pub fn crush_row(
        &self,
        terms: &[(column::Id, i64)],
        range: domain::Range,
    ) -> Option<(Vec<(column::Id, i64)>, domain::Range)> {
        let Some(map) = &self.map else {
            return Some((terms.to_vec(), range));
        };
        if !map.substitutions().is_empty() {
            return map.crush_row_substituted(terms, range);
        }
        let coefficient = |col: column::Id| {
            terms
                .iter()
                .find(|(listed, _)| *listed == col)
                .map_or(0, |(_, a)| *a)
        };
        let mut constant = 0_i128;
        let mut kept = Vec::with_capacity(terms.len());
        for (col, a) in terms {
            match map.columns().get(col.slot())? {
                Fate::Kept(id) => kept.push((*id, *a)),
                Fate::Fixed { value, .. } => {
                    constant =
                        constant.checked_add(i128::from(*a).checked_mul(i128::from(*value))?)?;
                }
                Fate::Merged { .. } => {}
                Fate::Substituted(_) => return None,
            }
        }
        for run in map.runs() {
            let mut members = run.members().iter().map(|(col, _)| coefficient(*col));
            let first = members.next()?;
            if members.any(|a| a != first) {
                return None;
            }
            let standing = kept.iter().any(|(id, _)| *id == run.head());
            if first != 0 && !standing {
                kept.push((run.head(), first));
            }
        }

        Some((kept, Self::shifted(range, constant)?))
    }

    /// Projects a per-original-row slice of values onto the surviving reduced rows.
    #[must_use]
    pub fn crush_multipliers<T: Clone>(&self, values: &[T]) -> Vec<T> {
        let Some(map) = &self.map else {
            return values.to_vec();
        };

        map.rows()
            .iter()
            .zip(values)
            .filter_map(|(listed, value)| match listed {
                RowFate::Kept { .. } => Some(value.clone()),
                RowFate::Removed | RowFate::Joined { .. } => None,
            })
            .collect()
    }

    /// Projects an original lexicographic `rank` onto the reduced problem, folding merged run tie
    /// coordinates to match the reduced problem's tie representation.
    #[must_use]
    pub fn crush_rank(&self, rank: &solution::Rank) -> solution::Rank {
        let Some(map) = &self.map else {
            return rank.clone();
        };
        if map.runs().is_empty() {
            return rank.clone();
        }
        let mut tie = rank.tie().to_vec();
        for listed in map.runs() {
            listed.fold(&mut tie);
        }

        solution::Rank::new(rank.levels().to_vec(), tie)
    }

    pub(crate) fn new(map: map::Map, records: Vec<record::Record>) -> Self {
        Self {
            map: Some(map),
            records,
        }
    }

    pub(crate) fn shifted(range: domain::Range, constant: i128) -> Option<domain::Range> {
        Self::scaled_shifted(range, 1, constant)
    }

    pub(crate) fn scaled_shifted(
        range: domain::Range,
        scale: i128,
        constant: i128,
    ) -> Option<domain::Range> {
        let less = |side: i64| {
            i64::try_from(i128::from(side).checked_mul(scale)?.checked_sub(constant)?).ok()
        };

        match range {
            domain::Range::Equal(value) => Some(domain::Range::Equal(less(value)?)),
            domain::Range::AtLeast(value) => Some(domain::Range::AtLeast(less(value)?)),
            domain::Range::AtMost(value) => Some(domain::Range::AtMost(less(value)?)),
            domain::Range::Between(between) => {
                domain::Range::between(less(between.lower())?, less(between.upper())?).ok()
            }
        }
    }
}

impl space::Uncrush for Postsolve {
    fn uncrush(&self, pt: &point::Point) -> point::Point {
        Self::uncrush(self, pt).into_owned()
    }
}
