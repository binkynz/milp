//! Column definitions, finite/free sides, integrality, identifiers, and dense column storage.

use milp_simplex::column;

use crate::domain;

/// A structural column of a MIP problem: lower/upper sides and integrality.
///
/// Finite bounds are stored directly; a free side has no finite bound and is represented at
/// `±milp_simplex::column::Bounds::LIMIT` only for readers that have already checked `finite()` or
/// `MipProblem::boxed()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Column {
    lower: Side,
    upper: Side,
    bounds: column::Bounds,
    integrality: Integrality,
}

impl Column {
    /// Maximum allowed absolute value (`2^53`) for any finite column bound.
    pub const BOUND_LIMIT: i64 = column::Bounds::LIMIT;

    /// Creates a column with finite `bounds` and `integrality`.
    pub fn new(bounds: column::Bounds, integrality: Integrality) -> Column {
        Column {
            lower: Side::Finite(bounds.lower()),
            upper: Side::Finite(bounds.upper()),
            bounds,
            integrality,
        }
    }

    /// Creates a column with finite [`domain::Bounds`] and `integrality`.
    pub fn from_domain(bounds: domain::Bounds, integrality: Integrality) -> Column {
        let engine_bounds =
            column::Bounds::new(bounds.lower(), bounds.upper()).unwrap_or(column::Bounds::ZERO);

        Column::new(engine_bounds, integrality)
    }

    /// Creates a column with finite integer bounds `[lower, upper]` and `integrality`.
    ///
    /// Returns [`Error::Bounds`] if either endpoint exceeds [`Column::BOUND_LIMIT`] in magnitude
    /// or if `lower > upper`.
    pub fn bounded(lower: i64, upper: i64, integrality: Integrality) -> Result<Column, Error> {
        let bounds = column::Bounds::new(lower, upper)?;

        Ok(Column::new(bounds, integrality))
    }

    /// Creates a binary integer column with bounds `[0, 1]`.
    ///
    /// Equivalent to [`Column::bounded`] with `(0, 1, Integrality::Integer)`; succeeds because
    /// `[0, 1]` lies within [`Column::BOUND_LIMIT`].
    pub fn binary() -> Result<Column, Error> {
        Column::bounded(0, 1, Integrality::Integer)
    }

    /// Creates a column fixed to `value` (`[value, value]`) with `integrality`.
    ///
    /// Returns [`Error::Bounds`] if `value` exceeds [`Column::BOUND_LIMIT`] in magnitude.
    pub fn fixed(value: i64, integrality: Integrality) -> Result<Column, Error> {
        Column::bounded(value, value, integrality)
    }

    /// Creates a column whose sides may be finite or [`Side::Free`].
    ///
    /// Returns [`Error::Bounds`] if any finite side exceeds [`Column::BOUND_LIMIT`] or
    /// if `lower > upper`.
    pub fn sided(lower: Side, upper: Side, integrality: Integrality) -> Result<Column, Error> {
        let bounds = column::Bounds::new(
            lower.finite().unwrap_or(-column::Bounds::LIMIT),
            upper.finite().unwrap_or(column::Bounds::LIMIT),
        )?;

        Ok(Column {
            lower,
            upper,
            bounds,
            integrality,
        })
    }

    /// Returns the column's lower side.
    pub fn lower(&self) -> Side {
        self.lower
    }

    /// Returns the column's upper side.
    pub fn upper(&self) -> Side {
        self.upper
    }

    /// Returns the finite box when both sides are finite, or `None` if either side is free.
    pub fn finite(&self) -> Option<column::Bounds> {
        match (self.lower, self.upper) {
            (Side::Finite(_), Side::Finite(_)) => Some(self.bounds),
            _ => None,
        }
    }

    /// Returns the column's box with any free side placed at the engine magnitude limit.
    pub fn bounds(&self) -> column::Bounds {
        self.bounds
    }

    /// Returns the column's box as [`domain::Bounds`], with any free side placed at the
    /// magnitude limit.
    pub fn domain_bounds(&self) -> domain::Bounds {
        domain::Bounds::new(self.bounds.lower(), self.bounds.upper())
            .unwrap_or(domain::Bounds::ZERO)
    }

    /// Returns whether the column is integer or continuous.
    pub fn integrality(&self) -> Integrality {
        self.integrality
    }
}

/// Dense table of a problem's columns in canonical [`Id`] order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Columns {
    columns: Vec<Column>,
    free: usize,
}

impl Columns {
    /// Builds a column table and precomputes the count of free sides.
    pub fn new(columns: Vec<Column>) -> Columns {
        let free = columns
            .iter()
            .map(|column| {
                usize::from(column.lower().is_free()) + usize::from(column.upper().is_free())
            })
            .sum();

        Columns { columns, free }
    }

    /// Returns the total number of free column sides across the table.
    pub fn free(&self) -> usize {
        self.free
    }

    /// Looks up a column by its [`Id`].
    pub fn get(&self, id: Id) -> Option<&Column> {
        self.columns.get(id.slot())
    }

    /// Iterates over all `(Id, &Column)` pairs in canonical insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (Id, &Column)> + '_ {
        (0_u32..)
            .zip(&self.columns)
            .map(|(slot, column)| (Id::new(slot), column))
    }

    /// Returns the number of columns.
    pub fn len(&self) -> usize {
        self.columns.len()
    }

    /// Returns `true` if there are no columns.
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }
}

/// Dense column identifier assigned in insertion order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    /// Wraps a zero-based column slot index.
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

/// Integrality domain of a structural column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Integrality {
    /// Column must take an integer value.
    Integer,
    /// Column may take any real/rational value within its bounds.
    Continuous,
}

/// One side (lower or upper) of a column's domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    /// Bounded at this exact integer value.
    Finite(i64),
    /// Unbounded on this side.
    Free,
}

impl Side {
    /// Returns the finite bound value, or `None` if [`Side::Free`].
    pub fn finite(self) -> Option<i64> {
        match self {
            Side::Finite(value) => Some(value),
            Side::Free => None,
        }
    }

    /// Returns `true` if this side is [`Side::Free`].
    pub fn is_free(self) -> bool {
        self == Side::Free
    }
}

/// Errors returned when constructing a [`Column`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The finite sides violate box ordering or engine magnitude limits.
    #[error("the column's finite sides are not a box: {0}")]
    Bounds(#[from] column::BoundsError),
}

#[cfg(test)]
mod tests {
    use milp_simplex::column as engine_column;

    use crate::domain;
    use crate::model::column;

    #[test]
    fn a_finite_side_reads_its_value_and_a_free_one_none() {
        assert_eq!(column::Side::Finite(-3).finite(), Some(-3));
        assert_eq!(column::Side::Free.finite(), None);
        assert!(column::Side::Free.is_free());
        assert!(!column::Side::Finite(0).is_free());
    }

    #[test]
    fn a_finite_column_reads_its_box_whole() {
        let bounds = engine_column::Bounds::new(-2, 5).unwrap();
        let col = column::Column::new(bounds, column::Integrality::Integer);

        assert_eq!(col.finite(), Some(bounds));
        assert_eq!(col.bounds(), bounds);
        assert_eq!(col.lower(), column::Side::Finite(-2));
        assert_eq!(col.upper(), column::Side::Finite(5));
        assert_eq!(
            column::Column::sided(
                column::Side::Finite(-2),
                column::Side::Finite(5),
                column::Integrality::Integer
            ),
            Ok(col)
        );
    }

    #[test]
    fn a_free_side_has_no_finite_box_and_reads_at_the_limit() {
        let col = column::Column::sided(
            column::Side::Free,
            column::Side::Finite(3),
            column::Integrality::Continuous,
        )
        .unwrap();

        assert_eq!(col.finite(), None);
        assert_eq!(col.bounds().lower(), -engine_column::Bounds::LIMIT);
        assert_eq!(col.bounds().upper(), 3);
        assert_eq!(col.lower(), column::Side::Free);
    }

    #[test]
    fn sides_past_the_limit_or_out_of_order_are_refused() {
        let continuous = column::Integrality::Continuous;

        assert!(
            column::Column::sided(
                column::Side::Finite(engine_column::Bounds::LIMIT + 1),
                column::Side::Free,
                continuous
            )
            .is_err()
        );
        assert!(
            column::Column::sided(column::Side::Finite(4), column::Side::Finite(3), continuous)
                .is_err()
        );
        assert!(
            column::Column::sided(
                column::Side::Free,
                column::Side::Finite(-engine_column::Bounds::LIMIT - 1),
                continuous
            )
            .is_err()
        );
    }

    #[test]
    fn bound_limit_matches_engine_limit() {
        assert_eq!(column::Column::BOUND_LIMIT, engine_column::Bounds::LIMIT);
        assert_eq!(column::Column::BOUND_LIMIT, 1_i64 << 53);
    }

    #[test]
    fn bounded_binary_and_fixed_build_finite_columns_and_reject_invalid_bounds() {
        let bounded = column::Column::bounded(-4, 7, column::Integrality::Continuous).unwrap();
        assert_eq!(bounded.lower(), column::Side::Finite(-4));
        assert_eq!(bounded.upper(), column::Side::Finite(7));
        assert_eq!(bounded.integrality(), column::Integrality::Continuous);
        assert_eq!(
            bounded,
            column::Column::new(
                engine_column::Bounds::new(-4, 7).unwrap(),
                column::Integrality::Continuous,
            )
        );

        let binary = column::Column::binary().unwrap();
        assert_eq!(binary.lower(), column::Side::Finite(0));
        assert_eq!(binary.upper(), column::Side::Finite(1));
        assert_eq!(binary.integrality(), column::Integrality::Integer);
        assert_eq!(
            binary,
            column::Column::bounded(0, 1, column::Integrality::Integer).unwrap()
        );

        let fixed = column::Column::fixed(5, column::Integrality::Integer).unwrap();
        assert_eq!(fixed.lower(), column::Side::Finite(5));
        assert_eq!(fixed.upper(), column::Side::Finite(5));
        assert_eq!(fixed.integrality(), column::Integrality::Integer);

        let at_limit = column::Column::bounded(
            -column::Column::BOUND_LIMIT,
            column::Column::BOUND_LIMIT,
            column::Integrality::Continuous,
        )
        .unwrap();
        assert_eq!(
            at_limit.lower(),
            column::Side::Finite(-column::Column::BOUND_LIMIT)
        );
        assert_eq!(
            at_limit.upper(),
            column::Side::Finite(column::Column::BOUND_LIMIT)
        );

        assert!(column::Column::bounded(3, 2, column::Integrality::Integer).is_err());
        assert!(
            column::Column::bounded(
                0,
                column::Column::BOUND_LIMIT + 1,
                column::Integrality::Integer,
            )
            .is_err()
        );
        assert!(
            column::Column::fixed(
                column::Column::BOUND_LIMIT + 1,
                column::Integrality::Continuous,
            )
            .is_err()
        );
        assert!(
            column::Column::fixed(
                -column::Column::BOUND_LIMIT - 1,
                column::Integrality::Integer,
            )
            .is_err()
        );
    }

    #[test]
    fn domain_bounds_and_from_domain_round_trip_finite_and_steered_boxes() {
        let bounds = domain::Bounds::new(-7, 19).unwrap();
        let col = column::Column::from_domain(bounds, column::Integrality::Integer);
        assert_eq!(col.domain_bounds(), bounds);
        assert_eq!(col.lower(), column::Side::Finite(-7));
        assert_eq!(col.upper(), column::Side::Finite(19));
        assert_eq!(col.integrality(), column::Integrality::Integer);

        let free_col = column::Column::sided(
            column::Side::Free,
            column::Side::Finite(12),
            column::Integrality::Continuous,
        )
        .unwrap();
        assert_eq!(
            free_col.domain_bounds(),
            domain::Bounds::new(-domain::BOUND_LIMIT, 12).unwrap()
        );
    }
}
