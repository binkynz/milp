//! Linear constraint rows, canonical term summation, origins, tags, and dense row storage.

use milp_simplex::{coefficient, row};

use crate::domain;
use crate::model::{column, level};

/// A linear constraint row with integer coefficients in canonical column order, a range, and an
/// origin tag.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Row {
    terms: Vec<(column::Id, i64)>,
    range: row::Range,
    origin: Origin,
}

impl Row {
    /// Maximum allowed absolute value (`2^46`) for any row or objective coefficient.
    pub const COEFFICIENT_LIMIT: i64 = coefficient::Coefficient::LIMIT;

    /// Creates a row from canonical `terms`, `range`, and `origin`.
    pub fn new(terms: Vec<(column::Id, i64)>, range: row::Range, origin: Origin) -> Row {
        Row {
            terms,
            range,
            origin,
        }
    }

    /// Creates a row from canonical `terms`, a [`domain::Range`], and `origin`.
    pub fn from_domain(terms: Vec<(column::Id, i64)>, range: domain::Range, origin: Origin) -> Row {
        let engine_range = match range {
            domain::Range::Equal(value) => row::Range::Equal(value),
            domain::Range::AtLeast(value) => row::Range::AtLeast(value),
            domain::Range::AtMost(value) => row::Range::AtMost(value),
            domain::Range::Between(between) => {
                row::Range::between(between.lower(), between.upper())
                    .unwrap_or_else(|_| row::Range::Equal(between.lower()))
            }
        };

        Row::new(terms, engine_range, origin)
    }

    /// Creates a lower-bounded linear row `a^T x >= lower`.
    pub fn at_least(terms: Vec<(column::Id, i64)>, lower: i64, origin: Origin) -> Row {
        Row::new(terms, row::Range::AtLeast(lower), origin)
    }

    /// Creates an upper-bounded linear row `a^T x <= upper`.
    pub fn at_most(terms: Vec<(column::Id, i64)>, upper: i64, origin: Origin) -> Row {
        Row::new(terms, row::Range::AtMost(upper), origin)
    }

    /// Creates an equality linear row `a^T x = value`.
    pub fn equal(terms: Vec<(column::Id, i64)>, value: i64, origin: Origin) -> Row {
        Row::new(terms, row::Range::Equal(value), origin)
    }

    /// Creates a two-sided linear row `lower <= a^T x <= upper`.
    ///
    /// Returns [`RangeError::Inverted`] if `lower > upper`.
    pub fn between(
        terms: Vec<(column::Id, i64)>,
        lower: i64,
        upper: i64,
        origin: Origin,
    ) -> Result<Row, RangeError> {
        let range =
            row::Range::between(lower, upper).map_err(|_| RangeError::Inverted { lower, upper })?;

        Ok(Row::new(terms, range, origin))
    }

    /// Returns the row's `(column::Id, coefficient)` terms.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns the row's linear activity range.
    pub fn range(&self) -> row::Range {
        self.range
    }

    /// Returns the row's linear activity range as a [`domain::Range`].
    pub fn domain_range(&self) -> domain::Range {
        match self.range {
            row::Range::Equal(value) => domain::Range::Equal(value),
            row::Range::AtLeast(value) => domain::Range::AtLeast(value),
            row::Range::AtMost(value) => domain::Range::AtMost(value),
            row::Range::Between(between) => {
                domain::Range::between(between.lower(), between.upper())
                    .unwrap_or_else(|_| domain::Range::Equal(between.lower()))
            }
        }
    }

    /// Returns the row's `(lower, upper)` activity bounds, with `None` on any unbounded side.
    pub fn bounds(&self) -> (Option<i64>, Option<i64>) {
        match self.range {
            row::Range::Equal(value) => (Some(value), Some(value)),
            row::Range::AtLeast(lower) => (Some(lower), None),
            row::Range::AtMost(upper) => (None, Some(upper)),
            row::Range::Between(between) => (Some(between.lower()), Some(between.upper())),
        }
    }

    /// Returns where this row originated.
    pub fn origin(&self) -> Origin {
        self.origin
    }
}

/// Dense table of a problem's rows in canonical [`Id`] order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rows {
    rows: Vec<Row>,
}

impl Rows {
    /// Builds a row table from rows in insertion order.
    pub fn new(rows: Vec<Row>) -> Rows {
        Rows { rows }
    }

    /// Looks up a row by its [`Id`].
    pub fn get(&self, id: Id) -> Option<&Row> {
        self.rows.get(id.slot())
    }

    /// Iterates over all `(Id, &Row)` pairs in canonical insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (Id, &Row)> + '_ {
        (0_u32..)
            .zip(&self.rows)
            .map(|(slot, row)| (Id::new(slot), row))
    }

    /// Returns the number of rows.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` if there are no rows.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// Dense row identifier assigned in insertion order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    /// Wraps a zero-based row slot index.
    pub fn new(slot: u32) -> Id {
        Id(slot)
    }

    /// Returns the raw `u32` slot index.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize` for slice lookup.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// Provenance of a problem row: either a caller model constraint or a level-holding row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Origin {
    /// Constraint lowered from the caller's model with an opaque [`Tag`].
    Model(Tag),
    /// Row encoding the objective of the named lexicographic level for later holds.
    Level(level::Id),
}

/// Opaque caller tag identifying a model row; never read by solver decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tag(u32);

impl Tag {
    /// Wraps an opaque `u32` tag value.
    pub fn new(value: u32) -> Tag {
        Tag(value)
    }

    /// Returns the underlying `u32` tag value.
    pub fn get(self) -> u32 {
        self.0
    }
}

/// Canonicalized linear expression: duplicate columns summed in `i128`, zeros dropped, sorted by
/// column [`Id`], and checked to fit in `i64`.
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

    /// Returns the canonicalized `(column::Id, i64)` terms.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns how many raw input terms were supplied before summation.
    pub fn taken(&self) -> u64 {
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

/// Errors returned when constructing a two-sided [`Row`] range.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RangeError {
    /// The requested lower bound exceeded the upper bound, leaving an empty interval.
    #[error("row range lower {lower} is above upper {upper}")]
    Inverted {
        /// The requested inclusive lower bound.
        lower: i64,
        /// The requested inclusive upper bound.
        upper: i64,
    },
}

// Exact activity span of a row over column sides; `None` marks an unbounded end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Activity {
    lower: Option<i128>,
    upper: Option<i128>,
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
            // A zero coefficient takes nothing from a free side.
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

    pub(crate) fn meets(self, range: row::Range) -> bool {
        let (lower, upper) = match range {
            row::Range::Equal(value) => (Some(i128::from(value)), Some(i128::from(value))),
            row::Range::AtLeast(value) => (Some(i128::from(value)), self.upper),
            row::Range::AtMost(value) => (self.lower, Some(i128::from(value))),
            row::Range::Between(between) => (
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

#[cfg(test)]
mod tests {
    use milp_simplex::{coefficient, column as engine_column, row as engine_row};

    use crate::domain;
    use crate::model::{column, row};

    fn id(slot: u32) -> column::Id {
        column::Id::new(slot)
    }

    #[test]
    fn terms_over_one_column_are_summed_in_column_order_and_zeros_dropped() {
        let summed =
            row::Sum::new([(id(3), 2), (id(1), 5), (id(3), -2), (id(2), 0), (id(1), 1)]).unwrap();

        assert_eq!(summed.terms(), &[(id(1), 6)]);
        assert_eq!(summed.taken(), 5);
    }

    #[test]
    fn no_terms_sum_to_no_terms() {
        let summed = row::Sum::new([]).unwrap();

        assert!(summed.terms().is_empty());
        assert_eq!(summed.taken(), 0);
    }

    #[test]
    fn only_the_finished_sum_is_narrowed() {
        let big = i128::from(i64::MAX);
        let summed =
            row::Sum::new([(id(0), big), (id(1), 1), (id(0), big), (id(0), -big)]).unwrap();

        assert_eq!(summed.into_terms(), vec![(id(0), i64::MAX), (id(1), 1)]);
    }

    #[test]
    fn a_sum_past_i64_is_refused() {
        let big = i128::from(i64::MAX);

        assert_eq!(row::Sum::new([(id(0), big), (id(0), 1)]), None);
        assert_eq!(row::Sum::new([(id(0), i128::from(i64::MIN) - 1)]), None);
    }

    #[test]
    fn a_sum_past_i128_is_refused_rather_than_wrapped() {
        let summed = row::Sum::new([(id(0), i128::MAX), (id(0), i128::MAX), (id(0), 2)]);

        assert_eq!(summed, None);
    }

    fn columns() -> Vec<column::Column> {
        let continuous = column::Integrality::Continuous;

        vec![
            column::Column::new(engine_column::Bounds::new(0, 4).unwrap(), continuous),
            column::Column::sided(column::Side::Free, column::Side::Finite(2), continuous).unwrap(),
            column::Column::sided(column::Side::Free, column::Side::Free, continuous).unwrap(),
        ]
    }

    #[test]
    fn a_finite_box_gives_the_span_it_did() {
        let activity = row::Activity::of(&[(id(0), -3)], &columns()).unwrap();

        assert_eq!(
            activity,
            row::Activity {
                lower: Some(-12),
                upper: Some(0)
            }
        );
        assert!(activity.meets(engine_row::Range::AtMost(-12)));
        assert!(!activity.meets(engine_row::Range::AtMost(-13)));
        assert!(!activity.meets(engine_row::Range::AtLeast(1)));
    }

    #[test]
    fn a_free_side_leaves_the_span_unbounded_where_its_coefficient_points() {
        let cols = columns();
        let up = row::Activity::of(&[(id(1), 1)], &cols).unwrap();
        let down = row::Activity::of(&[(id(1), -2)], &cols).unwrap();

        assert_eq!(
            up,
            row::Activity {
                lower: None,
                upper: Some(2)
            }
        );
        assert_eq!(
            down,
            row::Activity {
                lower: Some(-4),
                upper: None
            }
        );
        assert!(up.meets(engine_row::Range::AtMost(-(1 << 60))));
        assert!(!up.meets(engine_row::Range::AtLeast(3)));
        assert!(down.meets(engine_row::Range::Equal(1 << 60)));
    }

    #[test]
    fn a_zero_coefficient_on_a_free_column_takes_nothing() {
        let activity = row::Activity::of(&[(id(2), 0)], &columns()).unwrap();

        assert_eq!(
            activity,
            row::Activity {
                lower: Some(0),
                upper: Some(0)
            }
        );
    }

    #[test]
    fn coefficient_limit_matches_engine_limit() {
        assert_eq!(row::Row::COEFFICIENT_LIMIT, coefficient::Coefficient::LIMIT);
        assert_eq!(row::Row::COEFFICIENT_LIMIT, 1_i64 << 46);
    }

    #[test]
    fn row_constructors_and_bounds_cover_all_range_forms() {
        let origin = row::Origin::Model(row::Tag::new(7));
        let terms = vec![(id(0), 2), (id(1), -1)];

        let lower = row::Row::at_least(terms.clone(), 3, origin);
        assert_eq!(lower.terms(), terms.as_slice());
        assert_eq!(lower.origin(), origin);
        assert_eq!(lower.range(), engine_row::Range::AtLeast(3));
        assert_eq!(lower.bounds(), (Some(3), None));

        let upper = row::Row::at_most(terms.clone(), -5, origin);
        assert_eq!(upper.range(), engine_row::Range::AtMost(-5));
        assert_eq!(upper.bounds(), (None, Some(-5)));

        let equal = row::Row::equal(terms.clone(), 0, origin);
        assert_eq!(equal.range(), engine_row::Range::Equal(0));
        assert_eq!(equal.bounds(), (Some(0), Some(0)));

        let between = row::Row::between(terms.clone(), -2, 4, origin).unwrap();
        assert_eq!(between.range(), engine_row::Range::between(-2, 4).unwrap());
        assert_eq!(between.bounds(), (Some(-2), Some(4)));

        let point = row::Row::between(terms.clone(), 6, 6, origin).unwrap();
        assert_eq!(point.bounds(), (Some(6), Some(6)));

        let inverted = row::Row::between(terms, 5, 4, origin);
        assert_eq!(
            inverted,
            Err(row::RangeError::Inverted { lower: 5, upper: 4 })
        );
    }

    #[test]
    fn domain_range_and_from_domain_round_trip_all_variants() {
        let origin = row::Origin::Model(row::Tag::new(3));
        let terms = vec![(id(0), 2), (id(1), -5)];
        for range in [
            domain::Range::Equal(7),
            domain::Range::AtLeast(-4),
            domain::Range::AtMost(9),
            domain::Range::between(-3, 8).unwrap(),
        ] {
            let built = row::Row::from_domain(terms.clone(), range, origin);
            assert_eq!(built.terms(), terms.as_slice());
            assert_eq!(built.origin(), origin);
            assert_eq!(built.domain_range(), range);
        }
    }
}
