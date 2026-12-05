//! Row identifiers, constraint ranges, row-set versions, deactivation errors, and renumbering.

use std::fmt;

use crate::{column, identity, invariant};

/// Identifier of a linear constraint row in a [`crate::model::Model`].
///
/// Assigned densely from `0` in insertion order; appended cuts receive consecutive ids after
/// the model's initial rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    pub(crate) fn new(value: u32) -> Id {
        Id(value)
    }

    /// Returns the zero-based row index.
    pub fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Id {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "row {}", self.0)
    }
}

impl From<Id> for u32 {
    fn from(id: Id) -> u32 {
        id.0
    }
}

/// Allowed activity range for a linear row `a^T x`.
///
/// One-sided ranges (`AtLeast`, `AtMost`) have their missing side clipped to the row's
/// activity range over the column boxes when the row is constructed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Range {
    /// Equality constraint `a^T x = value`.
    Equal(i64),
    /// Lower-bounded inequality `a^T x >= value`.
    AtLeast(i64),
    /// Upper-bounded inequality `a^T x <= value`.
    AtMost(i64),
    /// Two-sided ranged constraint `lower <= a^T x <= upper`.
    Between(Between),
}

impl Range {
    /// Constructs a validated two-sided [`Range::Between`] from `[lower, upper]`.
    ///
    /// Fails with [`BetweenError::Empty`] if `lower > upper`.
    pub fn between(lower: i64, upper: i64) -> Result<Range, BetweenError> {
        Between::new(lower, upper).map(Range::Between)
    }

    // The sides this range asks for, with a missing side taken from the activity range.
    pub(crate) fn sides(self, activity_lower: i128, activity_upper: i128) -> (i128, i128) {
        match self {
            Range::Equal(value) => (i128::from(value), i128::from(value)),
            Range::AtLeast(value) => (i128::from(value), activity_upper),
            Range::AtMost(value) => (activity_lower, i128::from(value)),
            Range::Between(between) => (i128::from(between.lower()), i128::from(between.upper())),
        }
    }

    // The sides this range itself sets, none where it leaves the side to the activity range.
    pub(crate) fn requested(self) -> (Option<i64>, Option<i64>) {
        match self {
            Range::Equal(value) => (Some(value), Some(value)),
            Range::AtLeast(value) => (Some(value), None),
            Range::AtMost(value) => (None, Some(value)),
            Range::Between(between) => (Some(between.lower()), Some(between.upper())),
        }
    }
}

/// A validated two-sided row range `[lower, upper]` guaranteeing `lower <= upper`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Between {
    lower: i64,
    upper: i64,
}

impl Between {
    /// Constructs a two-sided range `[lower, upper]`.
    ///
    /// Fails with [`BetweenError::Empty`] if `lower > upper`.
    pub fn new(lower: i64, upper: i64) -> Result<Between, BetweenError> {
        if lower > upper {
            return Err(BetweenError::Empty { lower, upper });
        }

        Ok(Between { lower, upper })
    }

    /// Returns the inclusive lower bound of the row range.
    pub fn lower(self) -> i64 {
        self.lower
    }

    /// Returns the inclusive upper bound of the row range.
    pub fn upper(self) -> i64 {
        self.upper
    }
}

/// Errors returned when constructing a [`Between`] range.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BetweenError {
    /// The lower bound exceeded the upper bound, leaving an empty interval.
    #[error("range lower {lower} is above upper {upper}")]
    Empty {
        /// The requested lower bound.
        lower: i64,
        /// The requested upper bound.
        upper: i64,
    },
}

/// Errors returned by [`crate::engine::Engine::deactivate`] and
/// [`crate::engine::Engine::reactivate`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DeactivationError {
    /// The specified row does not exist in the engine's model.
    #[error("{0} is not in the model")]
    UnknownRow(Id),
    /// The row's implied activity range exceeds [`crate::column::Bounds::LIMIT`];
    /// remove it with [`crate::engine::Engine::rebuild`] instead of deactivating it.
    #[error("{row}'s activity range is beyond the model's magnitude limit; drop it by rebuild")]
    Unrepresentable {
        /// The row whose activity range cannot be boxed.
        row: Id,
    },
    /// An internal engine invariant failed while updating row activation state.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// Maps each row identifier from a source engine to its identifier in a rebuilt engine.
///
/// Returned inside [`crate::engine::rebuilt::Rebuilt`] by [`crate::engine::Engine::rebuild`].
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Renumbering {
    kept: Vec<Option<Id>>,
}

impl Renumbering {
    pub(crate) fn new(kept: &[bool]) -> Renumbering {
        let mut next = 0_u32;
        let kept = kept
            .iter()
            .map(|&kept| {
                kept.then(|| {
                    let id = Id::new(next);
                    next = next.saturating_add(1);
                    id
                })
            })
            .collect();

        Renumbering { kept }
    }

    /// Returns the new [`Id`] for `old`, or `None` if `old` was dropped or did not exist
    /// in the source engine.
    pub fn get(&self, old: Id) -> Option<Id> {
        self.kept.get(old.get() as usize).copied().flatten()
    }
}

/// Identifies the active row set of a specific [`crate::engine::Engine`].
///
/// Advances whenever a row is appended, deactivated, or reactivated, ensuring that proofs
/// created under an earlier row set are rejected as stale by [`crate::engine::Engine::confirm`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Version {
    engine: identity::Identity,
    count: u64,
}

impl Version {
    pub(crate) fn new(engine: identity::Identity) -> Version {
        Version { engine, count: 0 }
    }

    pub(crate) fn following(self) -> Version {
        Version {
            count: self.count.saturating_add(1),
            ..self
        }
    }
}

// Original requested bounds retained for steering sides that `Activity::clip` clipped onto a
// column-steering activity stand-in, so presolve never mistakes a clipped finite constraint for an
// open side.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct Written {
    pub(crate) lower: Option<i64>,
    pub(crate) upper: Option<i64>,
}

// A row's range once clipped to its activity range: ordered, and within the model's magnitude
// limit on both sides, which makes it the box of the row's logical. A side taken from an
// activity that a steering side contributes to steers only, and is saturated at the limit.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Clipped {
    bounds: column::Bounds,
    steering: column::Steering,
    written: Written,
}

impl Clipped {
    pub(crate) fn new(lower: i128, upper: i128, steering: column::Steering) -> Option<Clipped> {
        Clipped::with_written(lower, upper, steering, Written::default())
    }

    pub(crate) fn with_written(
        lower: i128,
        upper: i128,
        steering: column::Steering,
        written: Written,
    ) -> Option<Clipped> {
        let lower = i64::try_from(lower).ok()?;
        let upper = i64::try_from(upper).ok()?;

        column::Bounds::new(lower, upper)
            .ok()
            .map(|bounds| Clipped {
                bounds,
                steering,
                written,
            })
    }

    pub(crate) fn lower(self) -> i64 {
        self.bounds.lower()
    }

    pub(crate) fn upper(self) -> i64 {
        self.bounds.upper()
    }

    pub(crate) fn bounds(self) -> column::Bounds {
        self.bounds
    }

    pub(crate) fn steering(self) -> column::Steering {
        self.steering
    }

    pub(crate) fn written(self) -> Written {
        self.written
    }
}

// A range with no steering side prints as it did before steering sides existed, since a
// consumer digests a model's printed form.
impl fmt::Debug for Clipped {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.steering.any() {
            formatter
                .debug_struct("Clipped")
                .field("bounds", &self.bounds)
                .field("steering", &self.steering)
                .finish()
        } else {
            formatter
                .debug_tuple("Clipped")
                .field(&self.bounds)
                .finish()
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::row;

    #[test]
    fn empty_range() {
        assert_eq!(
            row::Range::between(3, 2),
            Err(row::BetweenError::Empty { lower: 3, upper: 2 })
        );
    }

    #[test]
    fn equal_sides_are_a_range() {
        let between = row::Between::new(i64::MIN, i64::MIN).unwrap();

        assert_eq!((between.lower(), between.upper()), (i64::MIN, i64::MIN));
        assert_eq!(
            row::Range::between(i64::MIN, i64::MIN),
            Ok(row::Range::Between(between))
        );
    }
}
