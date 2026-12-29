//! Unambiguous domain vocabulary shared across modeling, presolve, LP, and search.
//!
//! Defines [`BoundSide`], [`Endpoint<T>`], validated [`Interval<T>`], [`ObjSense`],
//! [`RelSense`], and [`VarKind`].
//!
//! [`Endpoint<T>`] intentionally does not derive `Ord` because [`Endpoint::Unbounded`]
//! represents `-∞` on a lower side and `+∞` on an upper side. Side-aware comparisons
//! live on [`Interval<T>`] and [`Endpoint::cmp_lower`] / [`Endpoint::cmp_upper`].

mod coeff;

use std::cmp::Ordering;
use std::fmt;

pub use self::coeff::{Coeff, MinIntError, NonZeroCoeff};
#[doc(inline)]
pub use crate::units::Sign;

/// Errors returned when constructing or tightening an [`Interval`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum Error {
    /// Lower bound exceeded upper bound (`lower > upper`).
    #[error("interval lower bound exceeds upper bound")]
    InvertedBounds,
    /// Tightening or intersection produced an empty interval.
    #[error("interval tightening produced an empty domain")]
    EmptyIntersection,
}

/// Which side of a variable or constraint interval is referenced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BoundSide {
    /// Lower bound side (`x >= l`).
    Lower,
    /// Upper bound side (`x <= u`).
    Upper,
}

impl BoundSide {
    /// Returns the opposite bound side.
    #[must_use]
    pub const fn other(self) -> BoundSide {
        match self {
            BoundSide::Lower => BoundSide::Upper,
            BoundSide::Upper => BoundSide::Lower,
        }
    }

    /// Returns `"lower"` or `"upper"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            BoundSide::Lower => "lower",
            BoundSide::Upper => "upper",
        }
    }

    /// Returns the side that bounds a product with a scalar of the given sign on `self`.
    #[cfg(feature = "bigint")]
    #[must_use]
    pub(crate) const fn supporting(self, is_negative: bool) -> BoundSide {
        if is_negative { self.other() } else { self }
    }
}

impl fmt::Display for BoundSide {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One side of an interval: either a finite bound value or unbounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Endpoint<T> {
    /// Finite bound value.
    Finite(T),
    /// Unbounded (`-∞` as a lower endpoint, `+∞` as an upper endpoint).
    Unbounded,
}

impl<T> Endpoint<T> {
    /// Returns `true` if this endpoint is [`Endpoint::Finite`].
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        matches!(self, Endpoint::Finite(_))
    }

    /// Returns `true` if this endpoint is [`Endpoint::Unbounded`].
    #[must_use]
    pub const fn is_unbounded(&self) -> bool {
        matches!(self, Endpoint::Unbounded)
    }

    /// Extracts the finite value by move, or `None` if unbounded.
    #[must_use]
    pub fn finite(self) -> Option<T> {
        match self {
            Endpoint::Finite(value) => Some(value),
            Endpoint::Unbounded => None,
        }
    }

    /// Borrows the finite value, or `None` if unbounded.
    #[must_use]
    pub const fn as_finite(&self) -> Option<&T> {
        match self {
            Endpoint::Finite(value) => Some(value),
            Endpoint::Unbounded => None,
        }
    }

    /// Converts `&Endpoint<T>` to `Endpoint<&T>`.
    #[must_use]
    pub const fn as_ref(&self) -> Endpoint<&T> {
        match self {
            Endpoint::Finite(value) => Endpoint::Finite(value),
            Endpoint::Unbounded => Endpoint::Unbounded,
        }
    }

    /// Applies `f` to the finite value while leaving [`Endpoint::Unbounded`] unchanged.
    #[must_use]
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Endpoint<U> {
        match self {
            Endpoint::Finite(value) => Endpoint::Finite(f(value)),
            Endpoint::Unbounded => Endpoint::Unbounded,
        }
    }

    /// Compares two lower endpoints where [`Endpoint::Unbounded`] represents `-∞`.
    #[must_use]
    pub fn cmp_lower(&self, other: &Endpoint<T>) -> Ordering
    where
        T: Ord,
    {
        match (self, other) {
            (Endpoint::Unbounded, Endpoint::Unbounded) => Ordering::Equal,
            (Endpoint::Unbounded, Endpoint::Finite(_)) => Ordering::Less,
            (Endpoint::Finite(_), Endpoint::Unbounded) => Ordering::Greater,
            (Endpoint::Finite(a), Endpoint::Finite(b)) => a.cmp(b),
        }
    }

    /// Compares two upper endpoints where [`Endpoint::Unbounded`] represents `+∞`.
    #[must_use]
    pub fn cmp_upper(&self, other: &Endpoint<T>) -> Ordering
    where
        T: Ord,
    {
        match (self, other) {
            (Endpoint::Unbounded, Endpoint::Unbounded) => Ordering::Equal,
            (Endpoint::Unbounded, Endpoint::Finite(_)) => Ordering::Greater,
            (Endpoint::Finite(_), Endpoint::Unbounded) => Ordering::Less,
            (Endpoint::Finite(a), Endpoint::Finite(b)) => a.cmp(b),
        }
    }
}

impl Endpoint<i64> {
    /// Shifts a finite `i64` endpoint by `delta` in `i128` and narrows back via
    /// [`crate::util::narrow_model_i64`], leaving [`Endpoint::Unbounded`] unchanged.
    #[inline]
    #[must_use]
    pub fn shift_i128(self, delta: i128) -> Option<Endpoint<i64>> {
        match self {
            Endpoint::Unbounded => Some(Endpoint::Unbounded),
            Endpoint::Finite(bound) => i128::from(bound)
                .checked_add(delta)
                .and_then(crate::util::narrow_model_i64)
                .map(Endpoint::Finite),
        }
    }
}

/// Validated non-empty closed interval `[lower, upper]` over ordered scalar `T`.
///
/// The invariant `lower <= upper` holds for every constructed instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Interval<T> {
    lower: Endpoint<T>,
    upper: Endpoint<T>,
}

impl<T> Interval<T> {
    /// Creates an unbounded interval `(-∞, +∞)`.
    #[must_use]
    pub const fn unbounded() -> Interval<T> {
        Interval {
            lower: Endpoint::Unbounded,
            upper: Endpoint::Unbounded,
        }
    }

    /// Ergonomic alias for [`Interval::unbounded`].
    #[must_use]
    pub const fn free() -> Interval<T> {
        Self::unbounded()
    }

    /// Creates a lower-bounded interval `[lower, +∞)`.
    #[must_use]
    pub const fn at_least(lower: T) -> Interval<T> {
        Interval {
            lower: Endpoint::Finite(lower),
            upper: Endpoint::Unbounded,
        }
    }

    /// Creates an upper-bounded interval `(-∞, upper]`.
    #[must_use]
    pub const fn at_most(upper: T) -> Interval<T> {
        Interval {
            lower: Endpoint::Unbounded,
            upper: Endpoint::Finite(upper),
        }
    }

    /// Returns a reference to the lower endpoint.
    #[must_use]
    pub const fn lower(&self) -> &Endpoint<T> {
        &self.lower
    }

    /// Returns a reference to the upper endpoint.
    #[must_use]
    pub const fn upper(&self) -> &Endpoint<T> {
        &self.upper
    }

    /// Returns the endpoint on `side`.
    #[must_use]
    pub const fn side(&self, side: BoundSide) -> &Endpoint<T> {
        match side {
            BoundSide::Lower => &self.lower,
            BoundSide::Upper => &self.upper,
        }
    }

    /// Returns `true` when both endpoints are finite and equal.
    #[must_use]
    pub fn is_fixed(&self) -> bool
    where
        T: PartialEq,
    {
        matches!(
            (&self.lower, &self.upper),
            (Endpoint::Finite(lo), Endpoint::Finite(hi)) if lo == hi
        )
    }

    /// Returns `true` when both endpoints are finite.
    #[must_use]
    pub const fn is_bounded(&self) -> bool {
        self.lower.is_finite() && self.upper.is_finite()
    }

    /// Returns `true` if `value` satisfies both interval endpoints.
    #[must_use]
    pub fn contains(&self, value: &T) -> bool
    where
        T: PartialOrd,
    {
        let lo_ok = match &self.lower {
            Endpoint::Finite(lo) => value >= lo,
            Endpoint::Unbounded => true,
        };
        let hi_ok = match &self.upper {
            Endpoint::Finite(hi) => value <= hi,
            Endpoint::Unbounded => true,
        };
        lo_ok && hi_ok
    }

    /// Constructs a validated interval `[lower, upper]`, rejecting `lower > upper`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvertedBounds`] if both endpoints are finite and `lower > upper`.
    pub fn new(lower: Endpoint<T>, upper: Endpoint<T>) -> Result<Interval<T>, Error>
    where
        T: Ord,
    {
        if matches!((&lower, &upper), (Endpoint::Finite(lo), Endpoint::Finite(hi)) if lo > hi) {
            return Err(Error::InvertedBounds);
        }
        Ok(Interval { lower, upper })
    }

    /// Constructs a validated closed finite interval `[lower, upper]`, rejecting `lower > upper`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvertedBounds`] if `lower > upper`.
    pub fn between(lower: T, upper: T) -> Result<Interval<T>, Error>
    where
        T: Ord,
    {
        Self::new(Endpoint::Finite(lower), Endpoint::Finite(upper))
    }

    /// Constructs a singleton fixed interval `[value, value]`.
    #[must_use]
    pub fn point(value: T) -> Interval<T>
    where
        T: Clone,
    {
        Interval {
            lower: Endpoint::Finite(value.clone()),
            upper: Endpoint::Finite(value),
        }
    }

    /// Ergonomic alias for [`Interval::point`].
    #[must_use]
    pub fn fixed(value: T) -> Interval<T>
    where
        T: Clone,
    {
        Self::point(value)
    }

    /// Returns the interval tightened on `side` by `bound`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyIntersection`] if the tightened bound crosses the opposite endpoint.
    pub fn tighten(&self, side: BoundSide, bound: Endpoint<T>) -> Result<Interval<T>, Error>
    where
        T: Ord + Clone,
    {
        let (lower, upper) = match side {
            BoundSide::Lower => {
                let next_lower = if bound.cmp_lower(&self.lower).is_gt() {
                    bound
                } else {
                    self.lower.clone()
                };
                (next_lower, self.upper.clone())
            }
            BoundSide::Upper => {
                let next_upper = if bound.cmp_upper(&self.upper).is_lt() {
                    bound
                } else {
                    self.upper.clone()
                };
                (self.lower.clone(), next_upper)
            }
        };
        Interval::new(lower, upper).map_err(|_| Error::EmptyIntersection)
    }

    /// Returns the intersection of `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyIntersection`] if `self` and `other` are disjoint.
    pub fn intersect(&self, other: &Interval<T>) -> Result<Interval<T>, Error>
    where
        T: Ord + Clone,
    {
        let lower = if other.lower.cmp_lower(&self.lower).is_gt() {
            other.lower.clone()
        } else {
            self.lower.clone()
        };
        let upper = if other.upper.cmp_upper(&self.upper).is_lt() {
            other.upper.clone()
        } else {
            self.upper.clone()
        };
        Interval::new(lower, upper).map_err(|_| Error::EmptyIntersection)
    }
}

/// Optimization direction of an objective function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ObjSense {
    /// Minimize the objective value.
    Minimize,
    /// Maximize the objective value.
    Maximize,
}

impl ObjSense {
    /// Returns `"minimize"` or `"maximize"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            ObjSense::Minimize => "minimize",
            ObjSense::Maximize => "maximize",
        }
    }

    /// Returns `1` for [`ObjSense::Minimize`] and `-1` for [`ObjSense::Maximize`].
    #[must_use]
    pub const fn sign(self) -> i8 {
        match self {
            ObjSense::Minimize => 1,
            ObjSense::Maximize => -1,
        }
    }

    /// Returns the side on which a dual proof bounds an objective of this sense.
    #[cfg(feature = "bigint")]
    #[must_use]
    pub(crate) const fn dual_side(self) -> BoundSide {
        match self {
            ObjSense::Minimize => BoundSide::Lower,
            ObjSense::Maximize => BoundSide::Upper,
        }
    }
}

impl fmt::Display for ObjSense {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Relational sense of a linear constraint (`lhs <sense> rhs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RelSense {
    /// Less than or equal (`<=`).
    Le,
    /// Equal (`=`).
    Eq,
    /// Greater than or equal (`>=`).
    Ge,
}

impl RelSense {
    /// Returns `"<="`, `"="`, or `">="`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            RelSense::Le => "<=",
            RelSense::Eq => "=",
            RelSense::Ge => ">=",
        }
    }

    /// Returns the sense obtained after negating both sides of the relation.
    #[must_use]
    pub const fn flipped(self) -> RelSense {
        match self {
            RelSense::Le => RelSense::Ge,
            RelSense::Eq => RelSense::Eq,
            RelSense::Ge => RelSense::Le,
        }
    }
}

impl fmt::Display for RelSense {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Integrality domain kind of a decision variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VarKind {
    /// Real-valued continuous decision variable.
    Continuous,
    /// General integer decision variable.
    Integer,
    /// Binary (`{0, 1}`) decision variable.
    Binary,
}

impl VarKind {
    /// Returns `true` for [`VarKind::Integer`] and [`VarKind::Binary`].
    #[must_use]
    pub const fn is_integral(self) -> bool {
        matches!(self, VarKind::Integer | VarKind::Binary)
    }

    /// Returns `"continuous"`, `"integer"`, or `"binary"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            VarKind::Continuous => "continuous",
            VarKind::Integer => "integer",
            VarKind::Binary => "binary",
        }
    }
}

impl fmt::Display for VarKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}
