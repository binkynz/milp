//! Structural column identifiers, finite box bounds, and steering-side flags.
//!
//! Mark which sides of a box only steer the pivots, because a free side needs a finite box for the engine's mechanics but must never enter a proof.

use std::cmp::Ordering;
use std::fmt;

use crate::bound;

/// Identifier of a structural column in a [`crate::model::Model`].
///
/// Assigned densely from `0` in insertion order; tie-breaking across columns follows this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    pub(crate) fn new(value: u32) -> Id {
        Id(value)
    }

    /// Returns the zero-based column index.
    pub fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Id {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "column {}", self.0)
    }
}

impl From<Id> for u32 {
    fn from(id: Id) -> u32 {
        id.0
    }
}

/// A finite, non-empty integer interval `[lower, upper]` for a column or row logical.
///
/// Guarantees `lower <= upper` and `|lower|, |upper| <= Bounds::LIMIT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bounds {
    lower: i64,
    upper: i64,
}

impl Bounds {
    /// Maximum allowed absolute value (`2^53`) for either endpoint of a box.
    pub const LIMIT: i64 = 1 << 53;

    /// Zero singleton box `[0, 0]`.
    pub const ZERO: Bounds = Bounds { lower: 0, upper: 0 };

    /// Constructs a validated finite box `[lower, upper]`.
    ///
    /// Fails with [`BoundsError::OutOfRange`] if either endpoint exceeds [`Bounds::LIMIT`] in
    /// magnitude, or [`BoundsError::Inverted`] if `lower > upper`.
    pub fn new(lower: i64, upper: i64) -> Result<Bounds, BoundsError> {
        if let Some(value) = [lower, upper]
            .into_iter()
            .find(|&value| !Bounds::admits(i128::from(value)))
        {
            return Err(BoundsError::OutOfRange { value });
        }
        if lower > upper {
            return Err(BoundsError::Inverted { lower, upper });
        }

        Ok(Bounds { lower, upper })
    }

    /// Returns the inclusive lower bound.
    pub fn lower(self) -> i64 {
        self.lower
    }

    /// Returns the inclusive upper bound.
    pub fn upper(self) -> i64 {
        self.upper
    }

    pub(crate) fn side(self, side: bound::Side) -> i64 {
        match side {
            bound::Side::Lower => self.lower,
            bound::Side::Upper => self.upper,
        }
    }

    pub(crate) fn fixed(self) -> bool {
        self.lower == self.upper
    }

    // A value outside the box on the other side empties it, which is reported rather than
    // built: no box can hold it.
    pub(crate) fn tighten(
        self,
        side: bound::Side,
        value: i64,
    ) -> Result<bound::Tightening, bound::Error> {
        let current = self.side(side);
        let (widens, empties) = match side {
            bound::Side::Lower => (value < current, value > self.upper),
            bound::Side::Upper => (value > current, value < self.lower),
        };

        if widens {
            return Err(bound::Error::Widens {
                side,
                current,
                requested: value,
            });
        }
        Ok(if value == current {
            bound::Tightening::Unchanged
        } else if empties {
            bound::Tightening::Empty
        } else {
            bound::Tightening::Narrowed(self.with(side, value))
        })
    }

    // None when the value is already the bound; never beyond `model`, the box as built.
    pub(crate) fn relax(
        self,
        side: bound::Side,
        value: i64,
        model: Bounds,
    ) -> Result<Option<Bounds>, bound::Error> {
        let current = self.side(side);
        let limit = model.side(side);
        let (narrows, beyond) = match side {
            bound::Side::Lower => (value > current, value < limit),
            bound::Side::Upper => (value < current, value > limit),
        };

        if narrows {
            return Err(bound::Error::Narrows {
                side,
                current,
                requested: value,
            });
        }
        if beyond {
            return Err(bound::Error::BeyondModel {
                side,
                model: limit,
                requested: value,
            });
        }
        Ok((value != current).then(|| self.with(side, value)))
    }

    // Whether a value derived from the model, such as a clipped row range, fits the same limit.
    pub(crate) fn admits(value: i128) -> bool {
        value.unsigned_abs() <= Bounds::LIMIT.unsigned_abs().into()
    }

    // Callers keep the box ordered and within the limit: the value lies between the current
    // box and the model's.
    fn with(self, side: bound::Side, value: i64) -> Bounds {
        match side {
            bound::Side::Lower => Bounds {
                lower: value,
                ..self
            },
            bound::Side::Upper => Bounds {
                upper: value,
                ..self
            },
        }
    }
}

/// Errors returned when constructing [`Bounds`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BoundsError {
    /// An endpoint exceeded [`Bounds::LIMIT`] in magnitude.
    #[error("bound {value} is beyond the model's magnitude limit")]
    OutOfRange {
        /// The out-of-range endpoint.
        value: i64,
    },
    /// The lower bound was strictly greater than the upper bound.
    #[error("lower bound {lower} is above upper bound {upper}")]
    Inverted {
        /// The requested lower bound.
        lower: i64,
        /// The requested upper bound.
        upper: i64,
    },
}

/// Marks which sides of a column's box are finite stand-ins for unbounded sides.
///
/// A steering side keeps iterates finite during pivoting, but no exact safe dual bound,
/// exact reduced cost, or Farkas certificate may rely on it while the column's box still holds
/// its built value on that side. Once a caller tightens or changes a steering side away from its
/// built value, that side becomes an ordinary bound of the active LP until restored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Steering {
    /// Whether the column's built lower bound is a steering stand-in.
    pub lower: bool,
    /// Whether the column's built upper bound is a steering stand-in.
    pub upper: bool,
}

impl Steering {
    /// Neither side is a steering stand-in; both bounds belong to the LP.
    pub const NONE: Steering = Steering {
        lower: false,
        upper: false,
    };

    /// Returns whether `side` is marked as a steering stand-in.
    pub fn side(self, side: bound::Side) -> bool {
        match side {
            bound::Side::Lower => self.lower,
            bound::Side::Upper => self.upper,
        }
    }

    /// Returns `true` if either the lower or upper side is marked as steering.
    pub fn any(self) -> bool {
        self.lower || self.upper
    }

    // The sides that still steer once the box `built` was built with is `now`: a side keeps its
    // flag only while it holds its built value. Any other value was set by a caller, and the
    // engine never moves a box past the built one, so it is a side of the reading's LP.
    pub(crate) fn in_force(self, built: Bounds, now: Bounds) -> Steering {
        Steering {
            lower: self.lower && now.lower() == built.lower(),
            upper: self.upper && now.upper() == built.upper(),
        }
    }

    // Whether a weight of this sign picks a steering side in min(v·lower, v·upper): a positive
    // one picks the lower side and a negative one the upper; zero picks nothing that counts.
    pub(crate) fn picked(self, sign: Ordering) -> bool {
        match sign {
            Ordering::Greater => self.lower,
            Ordering::Less => self.upper,
            Ordering::Equal => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{bound, column};

    const LIMIT: i64 = column::Bounds::LIMIT;

    #[test]
    fn inverted_bounds() {
        assert_eq!(
            column::Bounds::new(3, 2),
            Err(column::BoundsError::Inverted { lower: 3, upper: 2 })
        );
        assert_eq!(
            column::Bounds::new(2, 2).map(|bounds| (bounds.lower(), bounds.upper())),
            Ok((2, 2))
        );
    }

    #[test]
    fn out_of_range_bound() {
        assert!(column::Bounds::new(-LIMIT, LIMIT).is_ok());
        assert_eq!(
            column::Bounds::new(0, LIMIT + 1),
            Err(column::BoundsError::OutOfRange { value: LIMIT + 1 })
        );
        assert_eq!(
            column::Bounds::new(i64::MIN, 0),
            Err(column::BoundsError::OutOfRange { value: i64::MIN })
        );
    }

    #[test]
    fn magnitude_is_checked_before_order() {
        assert_eq!(
            column::Bounds::new(LIMIT + 1, 0),
            Err(column::BoundsError::OutOfRange { value: LIMIT + 1 })
        );
    }

    #[test]
    fn tightening_narrows_reports_an_empty_box_and_refuses_to_widen() {
        let current = column::Bounds::new(2, 5).unwrap();

        assert_eq!(
            current.tighten(bound::Side::Lower, 3),
            Ok(bound::Tightening::Narrowed(
                column::Bounds::new(3, 5).unwrap()
            ))
        );
        assert_eq!(
            current.tighten(bound::Side::Upper, 5),
            Ok(bound::Tightening::Unchanged)
        );
        assert_eq!(
            current.tighten(bound::Side::Lower, 6),
            Ok(bound::Tightening::Empty)
        );
        assert_eq!(
            current.tighten(bound::Side::Upper, 1),
            Ok(bound::Tightening::Empty)
        );
        assert_eq!(
            current.tighten(bound::Side::Upper, 6),
            Err(bound::Error::Widens {
                side: bound::Side::Upper,
                current: 5,
                requested: 6
            })
        );
    }

    #[test]
    fn relaxing_widens_up_to_the_model_and_refuses_to_narrow() {
        let model = column::Bounds::new(0, 10).unwrap();
        let current = column::Bounds::new(2, 5).unwrap();

        assert_eq!(
            current.relax(bound::Side::Upper, 10, model),
            Ok(Some(column::Bounds::new(2, 10).unwrap()))
        );
        assert_eq!(current.relax(bound::Side::Lower, 2, model), Ok(None));
        assert_eq!(
            current.relax(bound::Side::Lower, 3, model),
            Err(bound::Error::Narrows {
                side: bound::Side::Lower,
                current: 2,
                requested: 3
            })
        );
        assert_eq!(
            current.relax(bound::Side::Lower, -1, model),
            Err(bound::Error::BeyondModel {
                side: bound::Side::Lower,
                model: 0,
                requested: -1
            })
        );
    }
}
