//! Validated integer variable bounds, constraint ranges, and indicator linear ranges.

use thiserror::Error;

use milp_core::domain;

use crate::exact;

/// Error returned when constructing invalid [`Bounds`] or [`Range`] values.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum BoundsError {
    /// Lower bound exceeded upper bound.
    #[error("invalid bounds: lower {lower} exceeds upper {upper}")]
    Crossed {
        /// Lower bound.
        lower: i64,
        /// Upper bound.
        upper: i64,
    },
    /// Fractional lower bound exceeded upper bound.
    #[error("invalid bounds: lower bound exceeds upper bound")]
    CrossedRange,
    /// Finite bound exceeded `Bounds::MIN..=Bounds::MAX`.
    #[error("bound {bound} exceeds the exact engine limit")]
    LimitExceeded {
        /// Out-of-range bound value.
        bound: i64,
    },
}

/// Validated finite or half-infinite variable bounds over any [`exact::Scalar`] (`i64`,
/// [`exact::Rational`], or [`exact::Decimal`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bounds<T = i64> {
    lower: Option<T>,
    upper: Option<T>,
}

impl Bounds<i64> {
    /// Minimum representable finite integer variable bound.
    pub const MIN: i64 = -domain::BOUND_LIMIT;
    /// Maximum representable finite integer variable bound.
    pub const MAX: i64 = domain::BOUND_LIMIT;

    /// Binary variable bounds `[0, 1]`.
    #[must_use]
    pub const fn binary() -> Self {
        Self {
            lower: Some(0),
            upper: Some(1),
        }
    }

    /// Non-negative bounds `[0, +infinity)`.
    #[must_use]
    pub const fn nonnegative() -> Self {
        Self {
            lower: Some(0),
            upper: None,
        }
    }

    /// Unbounded free variable `(-infinity, +infinity)`.
    #[must_use]
    pub const fn free() -> Self {
        Self {
            lower: None,
            upper: None,
        }
    }
}

impl<T: exact::Scalar> Bounds<T> {
    /// Constructs validated bounds from optional lower and upper endpoints.
    ///
    /// Fails if an `i64` endpoint lies outside `Bounds::MIN..=Bounds::MAX`, or if `lower > upper`.
    pub fn new(lower: Option<T>, upper: Option<T>) -> Result<Self, BoundsError> {
        let lo_val = lower.clone().map(exact::into_scalar_value);
        let hi_val = upper.clone().map(exact::into_scalar_value);
        match (lo_val, hi_val) {
            (None, None) => {}
            (Some(exact::ScalarValue::Int(lo)), None) => {
                if !(Bounds::MIN..=Bounds::MAX).contains(&lo) {
                    return Err(BoundsError::LimitExceeded { bound: lo });
                }
            }
            (None, Some(exact::ScalarValue::Int(hi))) => {
                if !(Bounds::MIN..=Bounds::MAX).contains(&hi) {
                    return Err(BoundsError::LimitExceeded { bound: hi });
                }
            }
            (Some(exact::ScalarValue::Int(lo)), Some(exact::ScalarValue::Int(hi))) => {
                if !(Bounds::MIN..=Bounds::MAX).contains(&lo) {
                    return Err(BoundsError::LimitExceeded { bound: lo });
                }
                if !(Bounds::MIN..=Bounds::MAX).contains(&hi) {
                    return Err(BoundsError::LimitExceeded { bound: hi });
                }
                if lo > hi {
                    return Err(BoundsError::Crossed {
                        lower: lo,
                        upper: hi,
                    });
                }
            }
            (Some(lo), Some(hi)) => {
                if lo.into_rational() > hi.into_rational() {
                    return Err(BoundsError::CrossedRange);
                }
            }
            _ => {}
        }

        Ok(Self { lower, upper })
    }

    /// Constructs closed finite bounds `[lower, upper]`.
    pub fn between(lower: T, upper: T) -> Result<Self, BoundsError> {
        Self::new(Some(lower), Some(upper))
    }

    /// Constructs lower-bounded `[lower, +infinity)`.
    pub fn at_least(lower: T) -> Result<Self, BoundsError> {
        Self::new(Some(lower), None)
    }

    /// Constructs upper-bounded `(-infinity, upper]`.
    pub fn at_most(upper: T) -> Result<Self, BoundsError> {
        Self::new(None, Some(upper))
    }

    /// Constructs fixed bounds `[value, value]`.
    pub fn fixed(value: T) -> Result<Self, BoundsError> {
        Self::new(Some(value.clone()), Some(value))
    }
}

impl<T: Clone> Bounds<T> {
    /// Returns the finite lower bound, if any.
    #[must_use]
    pub fn lower(&self) -> Option<T> {
        self.lower.clone()
    }

    /// Returns the finite upper bound, if any.
    #[must_use]
    pub fn upper(&self) -> Option<T> {
        self.upper.clone()
    }
}

impl<T> Bounds<T> {
    /// Returns a reference to the finite lower bound, if any.
    #[must_use]
    pub const fn lower_ref(&self) -> Option<&T> {
        self.lower.as_ref()
    }

    /// Returns a reference to the finite upper bound, if any.
    #[must_use]
    pub const fn upper_ref(&self) -> Option<&T> {
        self.upper.as_ref()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RangeKind {
    AtMost(i64),
    AtLeast(i64),
    Equal(i64),
    Between { lower: i64, upper: i64 },
}

/// Validated exact integer row range (`lower <= upper`, with at least one finite side).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Range {
    kind: RangeKind,
}

impl Range {
    /// Upper-bounded range `(-infinity, upper]`.
    #[must_use]
    pub const fn at_most(upper: i64) -> Self {
        Self {
            kind: RangeKind::AtMost(upper),
        }
    }

    /// Lower-bounded range `[lower, +infinity)`.
    #[must_use]
    pub const fn at_least(lower: i64) -> Self {
        Self {
            kind: RangeKind::AtLeast(lower),
        }
    }

    /// Equality range `[value, value]`.
    #[must_use]
    pub const fn equal(value: i64) -> Self {
        Self {
            kind: RangeKind::Equal(value),
        }
    }

    /// Two-sided range `[lower, upper]`. Fails with [`BoundsError::Crossed`] if `lower > upper`.
    pub const fn between(lower: i64, upper: i64) -> Result<Self, BoundsError> {
        if lower > upper {
            return Err(BoundsError::Crossed { lower, upper });
        }
        if lower == upper {
            return Ok(Self::equal(lower));
        }

        Ok(Self {
            kind: RangeKind::Between { lower, upper },
        })
    }

    /// Returns the finite lower bound of the range, if any.
    #[must_use]
    pub const fn lower(self) -> Option<i64> {
        match self.kind {
            RangeKind::AtMost(_) => None,
            RangeKind::AtLeast(lo)
            | RangeKind::Equal(lo)
            | RangeKind::Between { lower: lo, .. } => Some(lo),
        }
    }

    /// Returns the finite upper bound of the range, if any.
    #[must_use]
    pub const fn upper(self) -> Option<i64> {
        match self.kind {
            RangeKind::AtLeast(_) => None,
            RangeKind::AtMost(hi) | RangeKind::Equal(hi) | RangeKind::Between { upper: hi, .. } => {
                Some(hi)
            }
        }
    }

    pub(crate) const fn to_domain(self) -> Option<domain::Range> {
        match self.kind {
            RangeKind::AtMost(hi) => Some(domain::Range::AtMost(hi)),
            RangeKind::AtLeast(lo) => Some(domain::Range::AtLeast(lo)),
            RangeKind::Equal(v) => Some(domain::Range::Equal(v)),
            RangeKind::Between { lower, upper } => match domain::Range::between(lower, upper) {
                Ok(r) => Some(r),
                Err(_) => None,
            },
        }
    }
}

/// Relational constraint kind and right-hand side(s) passed to [`crate::model::Builder::add_indicator`]
/// over any [`exact::Scalar`] (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LinearRange<T> {
    /// Upper-bounded inequality `sum(a_i * x_i) <= rhs`.
    Le(T),
    /// Lower-bounded inequality `sum(a_i * x_i) >= rhs`.
    Ge(T),
    /// Equality constraint `sum(a_i * x_i) == rhs`.
    Eq(T),
    /// Two-sided range `lower <= sum(a_i * x_i) <= upper`.
    Range {
        /// Inclusive lower bound.
        lower: T,
        /// Inclusive upper bound.
        upper: T,
    },
}

impl<T> LinearRange<T> {
    /// Constructs an upper-bounded inequality `sum(a_i * x_i) <= upper`.
    #[must_use]
    pub const fn le(upper: T) -> Self {
        Self::Le(upper)
    }

    /// Constructs a lower-bounded inequality `sum(a_i * x_i) >= lower`.
    #[must_use]
    pub const fn ge(lower: T) -> Self {
        Self::Ge(lower)
    }

    /// Constructs an equality constraint `sum(a_i * x_i) == value`.
    #[must_use]
    pub const fn eq(value: T) -> Self {
        Self::Eq(value)
    }

    /// Constructs a two-sided range `lower <= sum(a_i * x_i) <= upper`, rejecting `lower > upper`
    /// with [`exact::ScalingError::CrossedRange`].
    pub fn between(lower: T, upper: T) -> Result<Self, exact::ScalingError>
    where
        T: PartialOrd,
    {
        if lower > upper {
            return Err(exact::ScalingError::CrossedRange);
        }

        Ok(Self::Range { lower, upper })
    }
}
