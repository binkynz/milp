//! Canonical linear expression summation and column-bound activity reachability checks.

use crate::domain;
use crate::problem::column;

/// Canonicalized linear expression: duplicate columns summed in `i128`, zeros dropped, sorted by
/// column [`column::Id`], and checked to fit in `i64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sum {
    terms: Vec<(column::Id, i64)>,
    taken: u64,
}

impl Sum {
    /// Sums `terms` by column in input order, returning `None` if any running sum overflows `i128`
    /// or any non-zero final coefficient exceeds `i64`.
    pub fn new(terms: impl IntoIterator<Item = (column::Id, i128)>) -> Option<Sum> {
        let mut listed: Vec<(column::Id, i128)> = terms.into_iter().collect();
        let taken = u64::try_from(listed.len()).unwrap_or(u64::MAX);
        listed.sort_by_key(|(id, _)| *id);
        let mut summed: Vec<(column::Id, i64)> = Vec::with_capacity(listed.len());
        let mut open: Option<(column::Id, i128)> = None;
        for (id, value) in listed {
            open = match open {
                Some((last, sum)) if last == id => Some((last, sum.checked_add(value)?)),
                Some((last, sum)) => {
                    Sum::close(&mut summed, last, sum)?;
                    Some((id, value))
                }
                None => Some((id, value)),
            };
        }
        if let Some((last, sum)) = open {
            Sum::close(&mut summed, last, sum)?;
        }

        Some(Sum {
            terms: summed,
            taken,
        })
    }

    /// Sums `terms` and additionally checks every non-zero output coefficient fits within
    /// `±domain::COEFFICIENT_LIMIT`.
    pub fn checked_coefficients(
        terms: impl IntoIterator<Item = (column::Id, i128)>,
    ) -> Option<Sum> {
        let sum = Sum::new(terms)?;
        if sum
            .terms
            .iter()
            .all(|&(_, coeff)| domain::Coefficient::admits(i128::from(coeff)))
        {
            Some(sum)
        } else {
            None
        }
    }

    /// Returns the canonicalized `(column::Id, i64)` terms.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns how many raw input terms were supplied before summation.
    pub const fn taken(&self) -> u64 {
        self.taken
    }

    /// Consumes this sum and returns the canonicalized terms vector.
    pub fn into_terms(self) -> Vec<(column::Id, i64)> {
        self.terms
    }

    fn close(summed: &mut Vec<(column::Id, i64)>, id: column::Id, sum: i128) -> Option<()> {
        if sum != 0 {
            summed.push((id, i64::try_from(sum).ok()?));
        }

        Some(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Activity {
    pub(crate) lower: Option<i128>,
    pub(crate) upper: Option<i128>,
}

impl Activity {
    pub(crate) fn of(terms: &[(column::Id, i64)], columns: &[column::Column]) -> Option<Activity> {
        let start = Activity {
            lower: Some(0),
            upper: Some(0),
        };

        terms.iter().try_fold(start, |activity, (id, value)| {
            let listed = columns.get(id.slot())?;
            let at = |side: column::Side| {
                side.finite()
                    .map(|bound| i128::from(*value) * i128::from(bound))
            };
            let (at_lower, at_upper) = (at(listed.lower()), at(listed.upper()));
            let (least, most) = match (*value == 0, at_lower, at_upper) {
                (true, _, _) => (Some(0), Some(0)),
                (false, Some(low), Some(high)) => (Some(low.min(high)), Some(low.max(high))),
                (false, low, high) if *value > 0 => (low, high),
                (false, low, high) => (high, low),
            };
            let add = |sum: Option<i128>, term: Option<i128>| match (sum, term) {
                (Some(sum), Some(term)) => sum.checked_add(term).map(Some),
                _ => Some(None),
            };

            Some(Activity {
                lower: add(activity.lower, least)?,
                upper: add(activity.upper, most)?,
            })
        })
    }

    pub(crate) fn of_cardinality(
        columns_ids: &[column::Id],
        columns: &[column::Column],
    ) -> Option<Activity> {
        let mut lo = 0_i128;
        let mut hi = 0_i128;
        for &id in columns_ids {
            let col = columns.get(id.slot())?;
            let bounds = col.finite()?;
            lo = lo.checked_add(i128::from(bounds.lower()))?;
            hi = hi.checked_add(i128::from(bounds.upper()))?;
        }

        Some(Activity {
            lower: Some(lo),
            upper: Some(hi),
        })
    }

    pub(crate) fn meets(self, range: domain::Range) -> bool {
        let (lower, upper) = match range {
            domain::Range::Equal(value) => (Some(i128::from(value)), Some(i128::from(value))),
            domain::Range::AtLeast(value) => (Some(i128::from(value)), self.upper),
            domain::Range::AtMost(value) => (self.lower, Some(i128::from(value))),
            domain::Range::Between(between) => (
                Some(i128::from(between.lower())),
                Some(i128::from(between.upper())),
            ),
        };
        let lower = match (lower, self.lower) {
            (Some(range), Some(activity)) => Some(range.max(activity)),
            (one, other) => one.or(other),
        };
        let upper = match (upper, self.upper) {
            (Some(range), Some(activity)) => Some(range.min(activity)),
            (one, other) => one.or(other),
        };

        match (lower, upper) {
            (Some(lower), Some(upper)) => lower <= upper,
            _ => true,
        }
    }
}
