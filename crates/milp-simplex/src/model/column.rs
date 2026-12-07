//! Structural column identifiers, finite box bounds, and steering-side flags.
//!
//! Mark which sides of a box only steer the pivots, because a free side needs a finite box for the engine's mechanics but must never enter a proof.

use std::cmp::Ordering;
use std::fmt;

use milp_core::domain;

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
pub type Bounds = domain::Bounds;

/// Errors returned when constructing [`Bounds`].
pub type BoundsError = domain::DomainError;

pub(crate) fn tighten_bounds(
    bounds: Bounds,
    side: bound::Side,
    value: i64,
) -> Result<bound::Tightening, bound::Error> {
    let current = bounds.side(side);
    let (widens, empties) = match side {
        bound::Side::Lower => (value < current, value > bounds.upper()),
        bound::Side::Upper => (value > current, value < bounds.lower()),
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
        bound::Tightening::Narrowed(bounds_with(bounds, side, value))
    })
}

pub(crate) fn relax_bounds(
    bounds: Bounds,
    side: bound::Side,
    value: i64,
    model: Bounds,
) -> Result<Option<Bounds>, bound::Error> {
    let current = bounds.side(side);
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
    Ok((value != current).then(|| bounds_with(bounds, side, value)))
}

fn bounds_with(bounds: Bounds, side: bound::Side, value: i64) -> Bounds {
    let (lower, upper) = match side {
        bound::Side::Lower => (value, bounds.upper()),
        bound::Side::Upper => (bounds.lower(), value),
    };

    Bounds::new(lower, upper).unwrap_or(bounds)
}

/// Whether a column or row bound side belongs to the LP model or acts as a steering stand-in.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SideRole {
    /// Bound side belongs directly to the modeled LP.
    #[default]
    Owned,
    /// Finite stand-in kept so iterates remain bounded while exact checks treat it as open.
    Steering,
}

impl SideRole {
    /// Returns `true` if this side is a steering stand-in.
    pub const fn is_steering(self) -> bool {
        matches!(self, SideRole::Steering)
    }

    /// Maps a steering flag to the corresponding [`SideRole`].
    pub const fn from_steering(steered: bool) -> SideRole {
        if steered {
            SideRole::Steering
        } else {
            SideRole::Owned
        }
    }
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
    pub lower: SideRole,
    /// Whether the column's built upper bound is a steering stand-in.
    pub upper: SideRole,
}

impl Steering {
    /// Neither side is a steering stand-in; both bounds belong to the LP.
    pub const NONE: Steering = Steering {
        lower: SideRole::Owned,
        upper: SideRole::Owned,
    };

    /// Both lower and upper sides are steering stand-ins.
    pub const BOTH: Steering = Steering {
        lower: SideRole::Steering,
        upper: SideRole::Steering,
    };

    /// Constructs a [`Steering`] pair from explicit lower and upper roles.
    pub const fn of(lower: SideRole, upper: SideRole) -> Steering {
        Steering { lower, upper }
    }

    /// Returns the role of `side`.
    pub fn side(self, side: bound::Side) -> SideRole {
        match side {
            bound::Side::Lower => self.lower,
            bound::Side::Upper => self.upper,
        }
    }

    /// Returns `true` if either the lower or upper side is marked as steering.
    pub fn any(self) -> bool {
        self.lower.is_steering() || self.upper.is_steering()
    }

    // The sides that still steer once the box `built` was built with is `now`: a side keeps its
    // flag only while it holds its built value. Any other value was set by a caller, and the
    // engine never moves a box past the built one, so it is a side of the reading's LP.
    pub(crate) fn in_force(self, built: Bounds, now: Bounds) -> Steering {
        Steering {
            lower: SideRole::from_steering(
                self.lower.is_steering() && now.lower() == built.lower(),
            ),
            upper: SideRole::from_steering(
                self.upper.is_steering() && now.upper() == built.upper(),
            ),
        }
    }

    // Whether a weight of this sign picks a steering side in min(v·lower, v·upper): a positive
    // one picks the lower side and a negative one the upper; zero picks nothing that counts.
    pub(crate) fn picked(self, sign: Ordering) -> bool {
        match sign {
            Ordering::Greater => self.lower.is_steering(),
            Ordering::Less => self.upper.is_steering(),
            Ordering::Equal => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::bound;
    use crate::model::column;

    const LIMIT: i64 = column::Bounds::LIMIT;

    #[test]
    fn inverted_bounds() {
        assert_eq!(
            column::Bounds::new(3, 2),
            Err(column::BoundsError::InvertedBounds { lower: 3, upper: 2 })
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
            Err(column::BoundsError::BoundOutOfRange { value: LIMIT + 1 })
        );
        assert_eq!(
            column::Bounds::new(i64::MIN, 0),
            Err(column::BoundsError::BoundOutOfRange { value: i64::MIN })
        );
    }

    #[test]
    fn magnitude_is_checked_before_order() {
        assert_eq!(
            column::Bounds::new(LIMIT + 1, 0),
            Err(column::BoundsError::BoundOutOfRange { value: LIMIT + 1 })
        );
    }

    #[test]
    fn tightening_narrows_reports_an_empty_box_and_refuses_to_widen() {
        let current = column::Bounds::new(2, 5).unwrap();

        assert_eq!(
            column::tighten_bounds(current, bound::Side::Lower, 3),
            Ok(bound::Tightening::Narrowed(
                column::Bounds::new(3, 5).unwrap()
            ))
        );
        assert_eq!(
            column::tighten_bounds(current, bound::Side::Upper, 5),
            Ok(bound::Tightening::Unchanged)
        );
        assert_eq!(
            column::tighten_bounds(current, bound::Side::Lower, 6),
            Ok(bound::Tightening::Empty)
        );
        assert_eq!(
            column::tighten_bounds(current, bound::Side::Upper, 1),
            Ok(bound::Tightening::Empty)
        );
        assert_eq!(
            column::tighten_bounds(current, bound::Side::Upper, 6),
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
            column::relax_bounds(current, bound::Side::Upper, 10, model),
            Ok(Some(column::Bounds::new(2, 10).unwrap()))
        );
        assert_eq!(
            column::relax_bounds(current, bound::Side::Lower, 2, model),
            Ok(None)
        );
        assert_eq!(
            column::relax_bounds(current, bound::Side::Lower, 3, model),
            Err(bound::Error::Narrows {
                side: bound::Side::Lower,
                current: 2,
                requested: 3
            })
        );
        assert_eq!(
            column::relax_bounds(current, bound::Side::Lower, -1, model),
            Err(bound::Error::BeyondModel {
                side: bound::Side::Lower,
                model: 0,
                requested: -1
            })
        );
    }
}
