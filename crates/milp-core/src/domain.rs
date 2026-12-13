//! Pure exact integer domain bounds, row activity ranges, and matrix coefficients.
//!
//! Defines fixed-width exact limits (`BOUND_LIMIT = 2^53` for finite variable bounds and
//! `COEFFICIENT_LIMIT = 2^46` for matrix and objective coefficients) with checked, `Copy`
//! value types independent of any LP solver backend.

use std::fmt;

use thiserror::Error;

/// Maximum allowed magnitude (`2^53`) for any finite column bound or steering box endpoint.
pub const BOUND_LIMIT: i64 = 1_i64 << 53;

/// Maximum allowed magnitude (`2^46`) for any non-zero constraint or objective coefficient.
pub const COEFFICIENT_LIMIT: i64 = 1_i64 << 46;

/// Which side of a variable box or constraint interval is referenced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    /// Lower bound side (`x >= l`).
    Lower,
    /// Upper bound side (`x <= u`).
    Upper,
}

impl Side {
    /// Returns the opposite bound side.
    pub const fn other(self) -> Side {
        match self {
            Side::Lower => Side::Upper,
            Side::Upper => Side::Lower,
        }
    }

    /// Returns `"lower"` or `"upper"`.
    pub const fn name(self) -> &'static str {
        match self {
            Side::Lower => "lower",
            Side::Upper => "upper",
        }
    }
}

/// Finiteness and integer value of one endpoint of a variable's domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Endpoint {
    /// Bounded at an exact integer within `[-BOUND_LIMIT, BOUND_LIMIT]`.
    Finite(i64),
    /// Unbounded on this side.
    Free,
}

impl Endpoint {
    /// Constructs a checked finite endpoint, returning [`DomainError::BoundOutOfRange`] if
    /// `|value| > BOUND_LIMIT`.
    pub fn finite_checked(value: i64) -> Result<Endpoint, DomainError> {
        if !Bounds::admits(i128::from(value)) {
            return Err(DomainError::BoundOutOfRange { value });
        }

        Ok(Endpoint::Finite(value))
    }

    /// Returns the finite integer bound, or `None` if [`Endpoint::Free`].
    pub const fn finite(self) -> Option<i64> {
        match self {
            Endpoint::Finite(value) => Some(value),
            Endpoint::Free => None,
        }
    }

    /// Returns `true` if this endpoint is [`Endpoint::Free`].
    pub const fn is_free(self) -> bool {
        matches!(self, Endpoint::Free)
    }
}

/// A finite, non-empty integer interval `[lower, upper]` within `[-BOUND_LIMIT, BOUND_LIMIT]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bounds {
    lower: i64,
    upper: i64,
}

impl Bounds {
    /// Maximum allowed absolute value (`2^53`) for either endpoint.
    pub const LIMIT: i64 = BOUND_LIMIT;

    /// Zero singleton interval `[0, 0]`.
    pub const ZERO: Bounds = Bounds { lower: 0, upper: 0 };

    /// Constructs a validated finite interval `[lower, upper]`.
    ///
    /// Fails with [`DomainError::BoundOutOfRange`] if either endpoint exceeds [`BOUND_LIMIT`] in
    /// magnitude, or [`DomainError::InvertedBounds`] if `lower > upper`.
    pub fn new(lower: i64, upper: i64) -> Result<Bounds, DomainError> {
        if !Bounds::admits(i128::from(lower)) {
            return Err(DomainError::BoundOutOfRange { value: lower });
        }
        if !Bounds::admits(i128::from(upper)) {
            return Err(DomainError::BoundOutOfRange { value: upper });
        }
        if lower > upper {
            return Err(DomainError::InvertedBounds { lower, upper });
        }

        Ok(Bounds { lower, upper })
    }

    /// Constructs a fixed singleton box `[value, value]`.
    pub fn fixed(value: i64) -> Result<Bounds, DomainError> {
        Bounds::new(value, value)
    }

    /// Constructs a steered box from potentially free endpoints, placing free sides at
    /// `±BOUND_LIMIT`.
    pub fn steered(lower: Endpoint, upper: Endpoint) -> Result<Bounds, DomainError> {
        let lo = lower.finite().unwrap_or(-BOUND_LIMIT);
        let hi = upper.finite().unwrap_or(BOUND_LIMIT);

        Bounds::new(lo, hi)
    }

    /// Returns `true` if `value` lies within `[-BOUND_LIMIT, BOUND_LIMIT]`.
    pub const fn admits(value: i128) -> bool {
        let limit = BOUND_LIMIT as i128;
        value >= -limit && value <= limit
    }

    /// Returns the inclusive lower bound.
    pub const fn lower(self) -> i64 {
        self.lower
    }

    /// Returns the inclusive upper bound.
    pub const fn upper(self) -> i64 {
        self.upper
    }

    /// Returns the endpoint on `side`.
    pub const fn side(self, side: Side) -> i64 {
        match side {
            Side::Lower => self.lower,
            Side::Upper => self.upper,
        }
    }

    /// Returns `true` when `lower == upper`.
    pub const fn is_fixed(self) -> bool {
        self.lower == self.upper
    }

    /// Returns `true` if `lower <= value <= upper`.
    pub const fn contains(self, value: i64) -> bool {
        value >= self.lower && value <= self.upper
    }
}

/// A validated two-sided row range `[lower, upper]` guaranteeing `lower <= upper`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Between {
    lower: i64,
    upper: i64,
}

impl Between {
    /// Constructs `[lower, upper]`, returning [`DomainError::EmptyRange`] if `lower > upper`.
    pub const fn new(lower: i64, upper: i64) -> Result<Between, DomainError> {
        if lower > upper {
            return Err(DomainError::EmptyRange { lower, upper });
        }

        Ok(Between { lower, upper })
    }

    /// Returns the inclusive lower bound.
    pub const fn lower(self) -> i64 {
        self.lower
    }

    /// Returns the inclusive upper bound.
    pub const fn upper(self) -> i64 {
        self.upper
    }
}

/// Allowed activity range for a linear constraint row `a^T x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Range {
    /// Equality constraint `a^T x = value`.
    Equal(i64),
    /// Lower-bounded inequality `a^T x >= lower`.
    AtLeast(i64),
    /// Upper-bounded inequality `a^T x <= upper`.
    AtMost(i64),
    /// Two-sided range `lower <= a^T x <= upper`.
    Between(Between),
}

impl Range {
    /// Constructs a validated two-sided [`Range::Between`] from `[lower, upper]`.
    pub const fn between(lower: i64, upper: i64) -> Result<Range, DomainError> {
        match Between::new(lower, upper) {
            Ok(interval) => Ok(Range::Between(interval)),
            Err(err) => Err(err),
        }
    }

    /// Returns `(lower, upper)` activity limits with `None` for any unbounded side.
    pub const fn bounds(self) -> (Option<i64>, Option<i64>) {
        match self {
            Range::Equal(value) => (Some(value), Some(value)),
            Range::AtLeast(lower) => (Some(lower), None),
            Range::AtMost(upper) => (None, Some(upper)),
            Range::Between(between) => (Some(between.lower), Some(between.upper)),
        }
    }

    /// Returns `true` if `activity` satisfies this range.
    pub fn contains(self, activity: i128) -> bool {
        match self {
            Range::Equal(value) => activity == i128::from(value),
            Range::AtLeast(lower) => activity >= i128::from(lower),
            Range::AtMost(upper) => activity <= i128::from(upper),
            Range::Between(between) => {
                activity >= i128::from(between.lower) && activity <= i128::from(between.upper)
            }
        }
    }

    /// Returns the recession-cone range of `self`: each finite endpoint becomes `0`, while open
    /// sides stay open.
    pub const fn recession(self) -> Range {
        match self {
            Range::Equal(_) | Range::Between(_) => Range::Equal(0),
            Range::AtLeast(_) => Range::AtLeast(0),
            Range::AtMost(_) => Range::AtMost(0),
        }
    }
}

/// Validated non-zero integer coefficient within `[-COEFFICIENT_LIMIT, COEFFICIENT_LIMIT]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Coefficient(i64);

impl Coefficient {
    /// Maximum allowed absolute value (`2^46`) for a non-zero coefficient.
    pub const LIMIT: i64 = COEFFICIENT_LIMIT;

    /// Constructs a validated non-zero coefficient.
    ///
    /// Fails with [`DomainError::ZeroCoefficient`] on `0` or
    /// [`DomainError::CoefficientOutOfRange`] when `|value| > COEFFICIENT_LIMIT`.
    pub const fn new(value: i64) -> Result<Coefficient, DomainError> {
        if value == 0 {
            return Err(DomainError::ZeroCoefficient);
        }
        if !Coefficient::admits(value as i128) {
            return Err(DomainError::CoefficientOutOfRange { value });
        }

        Ok(Coefficient(value))
    }

    /// Returns `true` if `value != 0` and `|value| <= COEFFICIENT_LIMIT`.
    pub const fn admits(value: i128) -> bool {
        let limit = COEFFICIENT_LIMIT as i128;
        value != 0 && value >= -limit && value <= limit
    }

    /// Returns the underlying non-zero `i64` value.
    pub const fn get(self) -> i64 {
        self.0
    }

    /// Returns `-self`, which is guaranteed to remain within `[-COEFFICIENT_LIMIT, COEFFICIENT_LIMIT]`.
    pub const fn negated(self) -> Coefficient {
        Coefficient(-self.0)
    }
}

impl TryFrom<i64> for Coefficient {
    type Error = DomainError;

    fn try_from(value: i64) -> Result<Coefficient, DomainError> {
        Coefficient::new(value)
    }
}

impl From<Coefficient> for i64 {
    fn from(coeff: Coefficient) -> i64 {
        coeff.0
    }
}

impl fmt::Display for Coefficient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Errors returned when constructing checked [`domain`](crate::domain) values.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum DomainError {
    /// A finite bound endpoint exceeded `BOUND_LIMIT` in magnitude.
    #[error("bound {value} exceeds magnitude limit {BOUND_LIMIT}")]
    BoundOutOfRange {
        /// The rejected bound value.
        value: i64,
    },
    /// Lower bound exceeded upper bound (`lower > upper`).
    #[error("lower bound {lower} exceeds upper bound {upper}")]
    InvertedBounds {
        /// Requested lower bound.
        lower: i64,
        /// Requested upper bound.
        upper: i64,
    },
    /// Two-sided row range had `lower > upper`.
    #[error("range lower {lower} exceeds upper {upper}")]
    EmptyRange {
        /// Requested lower limit.
        lower: i64,
        /// Requested upper limit.
        upper: i64,
    },
    /// Coefficient was zero.
    #[error("coefficient cannot be zero")]
    ZeroCoefficient,
    /// Coefficient exceeded `COEFFICIENT_LIMIT` in magnitude.
    #[error("coefficient {value} exceeds magnitude limit {COEFFICIENT_LIMIT}")]
    CoefficientOutOfRange {
        /// The rejected coefficient value.
        value: i64,
    },
}

#[cfg(test)]
mod tests {
    use crate::domain;

    #[test]
    fn bounds_enforce_limits_and_order() {
        let valid = domain::Bounds::new(-domain::BOUND_LIMIT, domain::BOUND_LIMIT).unwrap();
        assert_eq!(valid.lower(), -domain::BOUND_LIMIT);
        assert_eq!(valid.upper(), domain::BOUND_LIMIT);
        assert_eq!(valid.side(domain::Side::Lower), -domain::BOUND_LIMIT);
        assert_eq!(valid.side(domain::Side::Upper), domain::BOUND_LIMIT);
        assert!(!valid.is_fixed());
        assert!(valid.contains(0));

        let fixed = domain::Bounds::fixed(7).unwrap();
        assert!(fixed.is_fixed());
        assert!(fixed.contains(7));
        assert!(!fixed.contains(8));

        assert_eq!(
            domain::Bounds::new(domain::BOUND_LIMIT + 1, domain::BOUND_LIMIT + 1),
            Err(domain::DomainError::BoundOutOfRange {
                value: domain::BOUND_LIMIT + 1
            })
        );
        assert_eq!(
            domain::Bounds::new(-domain::BOUND_LIMIT - 1, 0),
            Err(domain::DomainError::BoundOutOfRange {
                value: -domain::BOUND_LIMIT - 1
            })
        );
        assert_eq!(
            domain::Bounds::new(5, 4),
            Err(domain::DomainError::InvertedBounds { lower: 5, upper: 4 })
        );
    }

    #[test]
    fn endpoints_and_steered_boxes_handle_free_sides() {
        let free = domain::Endpoint::Free;
        assert!(free.is_free());
        assert_eq!(free.finite(), None);

        let finite = domain::Endpoint::finite_checked(42).unwrap();
        assert_eq!(finite.finite(), Some(42));
        assert!(!finite.is_free());

        let steered =
            domain::Bounds::steered(domain::Endpoint::Free, domain::Endpoint::Finite(10)).unwrap();
        assert_eq!(steered.lower(), -domain::BOUND_LIMIT);
        assert_eq!(steered.upper(), 10);

        assert_eq!(
            domain::Endpoint::finite_checked(domain::BOUND_LIMIT + 1),
            Err(domain::DomainError::BoundOutOfRange {
                value: domain::BOUND_LIMIT + 1
            })
        );
        assert_eq!(domain::Side::Lower.other(), domain::Side::Upper);
        assert_eq!(domain::Side::Upper.other().name(), "lower");
    }

    #[test]
    fn ranges_and_coefficients_validate_invariants() {
        let r = domain::Range::between(-3, 5).unwrap();
        assert_eq!(r.bounds(), (Some(-3), Some(5)));
        assert!(r.contains(-3));
        assert!(r.contains(5));
        assert!(!r.contains(6));

        assert_eq!(
            domain::Range::between(6, 5),
            Err(domain::DomainError::EmptyRange { lower: 6, upper: 5 })
        );
        assert!(domain::Range::Equal(4).contains(4));
        assert!(!domain::Range::Equal(4).contains(3));
        assert!(domain::Range::AtLeast(2).contains(2));
        assert!(domain::Range::AtMost(2).contains(2));

        assert_eq!(
            domain::Coefficient::new(0),
            Err(domain::DomainError::ZeroCoefficient)
        );
        assert_eq!(
            domain::Coefficient::new(domain::COEFFICIENT_LIMIT + 1),
            Err(domain::DomainError::CoefficientOutOfRange {
                value: domain::COEFFICIENT_LIMIT + 1
            })
        );
        let c = domain::Coefficient::try_from(-domain::COEFFICIENT_LIMIT).unwrap();
        assert_eq!(c.get(), -domain::COEFFICIENT_LIMIT);
        assert_eq!(c.negated().get(), domain::COEFFICIENT_LIMIT);
    }
}
