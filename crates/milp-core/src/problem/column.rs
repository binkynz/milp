//! Column definitions, finite/free sides, integrality, identifiers, and dense column storage.

use crate::{domain, index};

/// A structural column of a MIP problem: lower/upper sides and integrality.
///
/// Finite bounds are stored directly; a free side has no finite bound and is represented at
/// `±domain::Bounds::LIMIT` only for readers that have already checked `finite()` or
/// `Problem::boxed()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Column {
    lower: Side,
    upper: Side,
    bounds: domain::Bounds,
    integrality: Integrality,
}

impl Column {
    /// Maximum allowed absolute value (`2^53`) for any finite column bound.
    pub const BOUND_LIMIT: i64 = domain::Bounds::LIMIT;

    /// Creates a column with finite `bounds` and `integrality`.
    pub fn new(bounds: domain::Bounds, integrality: Integrality) -> Column {
        Column {
            lower: Side::Finite(bounds.lower()),
            upper: Side::Finite(bounds.upper()),
            bounds,
            integrality,
        }
    }

    /// Creates a column with finite [`domain::Bounds`] and `integrality`.
    pub fn from_domain(bounds: domain::Bounds, integrality: Integrality) -> Column {
        Column::new(bounds, integrality)
    }

    /// Creates a column with finite integer bounds `[lower, upper]` and `integrality`.
    ///
    /// Returns [`Error::Bounds`] if either endpoint exceeds [`Column::BOUND_LIMIT`] in magnitude
    /// or if `lower > upper`.
    pub fn bounded(lower: i64, upper: i64, integrality: Integrality) -> Result<Column, Error> {
        let bounds = domain::Bounds::new(lower, upper)?;

        Ok(Column::new(bounds, integrality))
    }

    /// Creates a binary integer column with bounds `[0, 1]`.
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
        let bounds = domain::Bounds::new(
            lower.finite().unwrap_or(-domain::Bounds::LIMIT),
            upper.finite().unwrap_or(domain::Bounds::LIMIT),
        )?;

        Ok(Column {
            lower,
            upper,
            bounds,
            integrality,
        })
    }

    /// Returns the column's lower side.
    pub const fn lower(&self) -> Side {
        self.lower
    }

    /// Returns the column's upper side.
    pub const fn upper(&self) -> Side {
        self.upper
    }

    /// Returns the finite box when both sides are finite, or `None` if either side is free.
    pub const fn finite(&self) -> Option<domain::Bounds> {
        match (self.lower, self.upper) {
            (Side::Finite(_), Side::Finite(_)) => Some(self.bounds),
            _ => None,
        }
    }

    /// Returns the column's box with any free side placed at the domain magnitude limit.
    pub const fn bounds(&self) -> domain::Bounds {
        self.bounds
    }

    /// Returns the column's box as [`domain::Bounds`], with any free side placed at the
    /// magnitude limit.
    pub const fn domain_bounds(&self) -> domain::Bounds {
        self.bounds
    }

    /// Returns whether the column is integer or continuous.
    pub const fn integrality(&self) -> Integrality {
        self.integrality
    }

    /// Returns `true` iff this column is integer with exact bounds `[0, 1]`.
    pub const fn is_binary(&self) -> bool {
        matches!(
            (self.integrality, self.lower, self.upper),
            (Integrality::Integer, Side::Finite(0), Side::Finite(1))
        )
    }

    /// Returns `true` iff this column is integer with finite bounds contained in `[0, 1]`.
    pub const fn is_binary_domain(&self) -> bool {
        matches!(
            (self.integrality, self.lower, self.upper),
            (Integrality::Integer, Side::Finite(lo), Side::Finite(hi)) if lo >= 0 && hi <= 1
        )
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
    pub const fn free(&self) -> usize {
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
    pub const fn new(slot: u32) -> Id {
        Id(slot)
    }

    /// Returns the raw `u32` slot index.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize` for slice lookup.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

impl index::Key for Id {
    fn slot(self) -> usize {
        Id::slot(self)
    }

    fn from_slot(slot: u32) -> Self {
        Id::new(slot)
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
    pub const fn finite(self) -> Option<i64> {
        match self {
            Side::Finite(value) => Some(value),
            Side::Free => None,
        }
    }

    /// Returns `true` if this side is [`Side::Free`].
    pub const fn is_free(self) -> bool {
        matches!(self, Side::Free)
    }
}

/// Errors returned when constructing a [`Column`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The finite sides violate box ordering or domain magnitude limits.
    #[error("the column's finite sides are not a box: {0}")]
    Bounds(#[from] domain::DomainError),
}
