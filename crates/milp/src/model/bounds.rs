//! Range and interval adapters mapping idiomatic Rust ranges onto exact model bounds.

use std::ops::{Bound, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};

use milp_core::problem::scalar as core_scalar;
use milp_exact::number;

use crate::{exact, model};

/// Exact finite or unbounded endpoints extracted from a variable domain specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawVarBounds {
    pub(crate) lower: Option<exact::Rational>,
    pub(crate) upper: Option<exact::Rational>,
}

impl RawVarBounds {
    pub(crate) fn from_pair(
        (lower, upper): (Option<exact::Rational>, Option<exact::Rational>),
    ) -> Self {
        Self { lower, upper }
    }
}

/// Validated variable interval `(lower, upper)` over an exact numeric boundary type `T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bounds<T = i64> {
    lower: Option<T>,
    upper: Option<T>,
}

impl<T> Bounds<T> {
    /// Constructs a validated interval `[lower, upper]` (`None` encodes free/unbounded).
    pub fn new(lower: Option<T>, upper: Option<T>) -> Result<Self, model::BuildError>
    where
        T: PartialOrd,
    {
        if let (Some(lo), Some(hi)) = (&lower, &upper)
            && lo > hi
        {
            return Err(model::BuildError::EmptyBounds);
        }

        Ok(Self { lower, upper })
    }

    /// Bounded interval `[lower, upper]`.
    pub fn between(lower: T, upper: T) -> Result<Self, model::BuildError>
    where
        T: PartialOrd,
    {
        Self::new(Some(lower), Some(upper))
    }

    /// Fixed singleton `[value, value]`.
    pub fn fixed(value: T) -> Self
    where
        T: Clone,
    {
        Self {
            lower: Some(value.clone()),
            upper: Some(value),
        }
    }

    /// Unbounded interval `(-∞, +∞)`.
    #[must_use]
    pub const fn free() -> Self {
        Self {
            lower: None,
            upper: None,
        }
    }

    /// Lower-bounded interval `[lower, +∞)`.
    #[must_use]
    pub const fn at_least(lower: T) -> Self {
        Self {
            lower: Some(lower),
            upper: None,
        }
    }

    /// Upper-bounded interval `(-∞, upper]`.
    #[must_use]
    pub const fn at_most(upper: T) -> Self {
        Self {
            lower: None,
            upper: Some(upper),
        }
    }

    /// Non-negative interval `[0, +∞)`.
    #[must_use]
    pub fn nonnegative() -> Self
    where
        T: exact::Scalar,
    {
        Self {
            lower: Some(exact::zero_scalar()),
            upper: None,
        }
    }

    /// Returns a reference to the inclusive lower bound, if any.
    #[must_use]
    pub const fn lower_ref(&self) -> Option<&T> {
        self.lower.as_ref()
    }

    /// Returns a reference to the inclusive upper bound, if any.
    #[must_use]
    pub const fn upper_ref(&self) -> Option<&T> {
        self.upper.as_ref()
    }
}

impl Bounds<i64> {
    /// Binary domain `[0, 1]`.
    pub const BINARY: Self = Self {
        lower: Some(0),
        upper: Some(1),
    };

    /// Returns the inclusive `i64` lower bound, if bounded below.
    #[must_use]
    pub const fn lower(self) -> Option<i64> {
        self.lower
    }

    /// Returns the inclusive `i64` upper bound, if bounded above.
    #[must_use]
    pub const fn upper(self) -> Option<i64> {
        self.upper
    }
}

/// Sealed trait accepted by [`model::Model::int_var`] (`0..=10`, `0..10`, `0..`, `..=10`, `..`, [`Bounds<i64>`]).
pub trait IntBounds: sealed_int::Sealed {}

mod sealed_int {
    use std::ops::{Bound, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};

    use crate::{exact, model};

    pub type RawPair = (Option<exact::Rational>, Option<exact::Rational>);

    pub trait Sealed {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError>;
    }

    fn int_range_pair(start: Bound<&i64>, end: Bound<&i64>) -> Result<RawPair, model::BuildError> {
        let lower = match start {
            Bound::Included(&v) => Some(exact::Rational::from_i64(v)),
            Bound::Excluded(&v) => {
                let next = v.checked_add(1).ok_or(model::BuildError::Overflow)?;
                Some(exact::Rational::from_i64(next))
            }
            Bound::Unbounded => None,
        };
        let upper = match end {
            Bound::Included(&v) => Some(exact::Rational::from_i64(v)),
            Bound::Excluded(&v) => {
                let prev = v.checked_sub(1).ok_or(model::BuildError::Overflow)?;
                Some(exact::Rational::from_i64(prev))
            }
            Bound::Unbounded => None,
        };
        if let (Some(lo), Some(hi)) = (&lower, &upper)
            && lo > hi
        {
            return Err(model::BuildError::EmptyBounds);
        }

        Ok((lower, upper))
    }

    impl Sealed for RangeFull {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((None, None))
        }
    }

    impl Sealed for RangeInclusive<i64> {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError> {
            int_range_pair(Bound::Included(self.start()), Bound::Included(self.end()))
        }
    }

    impl Sealed for Range<i64> {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError> {
            int_range_pair(Bound::Included(&self.start), Bound::Excluded(&self.end))
        }
    }

    impl Sealed for RangeFrom<i64> {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError> {
            int_range_pair(Bound::Included(&self.start), Bound::Unbounded)
        }
    }

    impl Sealed for RangeToInclusive<i64> {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError> {
            int_range_pair(Bound::Unbounded, Bound::Included(&self.end))
        }
    }

    impl Sealed for RangeTo<i64> {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError> {
            int_range_pair(Bound::Unbounded, Bound::Excluded(&self.end))
        }
    }

    impl Sealed for (Bound<i64>, Bound<i64>) {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError> {
            int_range_pair(self.0.as_ref(), self.1.as_ref())
        }
    }

    impl Sealed for super::Bounds<i64> {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((
                self.lower.map(exact::Rational::from_i64),
                self.upper.map(exact::Rational::from_i64),
            ))
        }
    }

    impl Sealed for super::Bounds<exact::Rational> {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((self.lower, self.upper))
        }
    }

    impl Sealed for super::Bounds<exact::Decimal> {
        fn into_raw_int_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((
                self.lower.as_ref().map(exact::Rational::from_decimal),
                self.upper.as_ref().map(exact::Rational::from_decimal),
            ))
        }
    }
}

impl IntBounds for RangeFull {}
impl IntBounds for RangeInclusive<i64> {}
impl IntBounds for Range<i64> {}
impl IntBounds for RangeFrom<i64> {}
impl IntBounds for RangeToInclusive<i64> {}
impl IntBounds for RangeTo<i64> {}
impl IntBounds for (Bound<i64>, Bound<i64>) {}
impl IntBounds for Bounds<i64> {}
impl IntBounds for Bounds<exact::Rational> {}
impl IntBounds for Bounds<exact::Decimal> {}

/// Sealed trait accepted by [`model::Model::real_var`] (`0.0..=10.0`, `0.0..`, `0..=10`, `..`,
/// exact [`exact::Rational`] / [`exact::Decimal`] ranges, or [`Bounds`]).
///
/// Floating-point endpoints (for example `0.1..=0.3`) are converted via their shortest roundtrip
/// decimal representation ([`exact::Rational::from_f64_literal`]), so `0.1` represents exact
/// `1/10`. Pass [`exact::Rational`] for non-terminating fractions such as `1/3`.
pub trait RealBounds: sealed_real::Sealed {}

mod sealed_real {
    use std::ops::{Bound, RangeFrom, RangeFull, RangeInclusive, RangeToInclusive};

    use crate::{exact, model};

    pub type RawPair = (Option<exact::Rational>, Option<exact::Rational>);

    pub trait Sealed {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError>;
    }

    fn checked_order(
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> Result<RawPair, model::BuildError> {
        if let (Some(lo), Some(hi)) = (&lower, &upper)
            && lo > hi
        {
            return Err(model::BuildError::EmptyBounds);
        }

        Ok((lower, upper))
    }

    fn f64_to_rat(value: f64) -> Result<exact::Rational, model::BuildError> {
        exact::Rational::from_f64_literal(value).map_err(|_| model::BuildError::NonFiniteFloat)
    }

    impl Sealed for RangeFull {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((None, None))
        }
    }

    impl Sealed for RangeInclusive<i64> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            checked_order(
                Some(exact::Rational::from_i64(*self.start())),
                Some(exact::Rational::from_i64(*self.end())),
            )
        }
    }

    impl Sealed for RangeFrom<i64> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((Some(exact::Rational::from_i64(self.start)), None))
        }
    }

    impl Sealed for RangeToInclusive<i64> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((None, Some(exact::Rational::from_i64(self.end))))
        }
    }

    impl Sealed for RangeInclusive<f64> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            checked_order(
                Some(f64_to_rat(*self.start())?),
                Some(f64_to_rat(*self.end())?),
            )
        }
    }

    impl Sealed for RangeFrom<f64> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((Some(f64_to_rat(self.start)?), None))
        }
    }

    impl Sealed for RangeToInclusive<f64> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((None, Some(f64_to_rat(self.end)?)))
        }
    }

    impl Sealed for RangeInclusive<exact::Rational> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            let (start, end) = self.into_inner();
            checked_order(Some(start), Some(end))
        }
    }

    impl Sealed for RangeFrom<exact::Rational> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((Some(self.start), None))
        }
    }

    impl Sealed for RangeToInclusive<exact::Rational> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((None, Some(self.end)))
        }
    }

    impl Sealed for RangeInclusive<exact::Decimal> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            let (start, end) = self.into_inner();
            checked_order(Some(start.to_rational()), Some(end.to_rational()))
        }
    }

    impl Sealed for RangeFrom<exact::Decimal> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((Some(self.start.to_rational()), None))
        }
    }

    impl Sealed for RangeToInclusive<exact::Decimal> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((None, Some(self.end.to_rational())))
        }
    }

    impl Sealed for (Bound<f64>, Bound<f64>) {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            let lower = match self.0 {
                Bound::Included(v) => Some(f64_to_rat(v)?),
                Bound::Excluded(_) => return Err(model::BuildError::OpenContinuousBound),
                Bound::Unbounded => None,
            };
            let upper = match self.1 {
                Bound::Included(v) => Some(f64_to_rat(v)?),
                Bound::Excluded(_) => return Err(model::BuildError::OpenContinuousBound),
                Bound::Unbounded => None,
            };

            checked_order(lower, upper)
        }
    }

    impl Sealed for super::Bounds<i64> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((
                self.lower.map(exact::Rational::from_i64),
                self.upper.map(exact::Rational::from_i64),
            ))
        }
    }

    impl Sealed for super::Bounds<exact::Rational> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((self.lower, self.upper))
        }
    }

    impl Sealed for super::Bounds<exact::Decimal> {
        fn into_raw_real_bounds(self) -> Result<RawPair, model::BuildError> {
            Ok((
                self.lower.as_ref().map(exact::Rational::from_decimal),
                self.upper.as_ref().map(exact::Rational::from_decimal),
            ))
        }
    }
}

impl RealBounds for RangeFull {}
impl RealBounds for RangeInclusive<i64> {}
impl RealBounds for RangeFrom<i64> {}
impl RealBounds for RangeToInclusive<i64> {}
impl RealBounds for RangeInclusive<f64> {}
impl RealBounds for RangeFrom<f64> {}
impl RealBounds for RangeToInclusive<f64> {}
impl RealBounds for RangeInclusive<exact::Rational> {}
impl RealBounds for RangeFrom<exact::Rational> {}
impl RealBounds for RangeToInclusive<exact::Rational> {}
impl RealBounds for RangeInclusive<exact::Decimal> {}
impl RealBounds for RangeFrom<exact::Decimal> {}
impl RealBounds for RangeToInclusive<exact::Decimal> {}
impl RealBounds for (Bound<f64>, Bound<f64>) {}
impl RealBounds for Bounds<i64> {}
impl RealBounds for Bounds<exact::Rational> {}
impl RealBounds for Bounds<exact::Decimal> {}

/// Sealed trait accepted by [`model::LinearExpr::between`] / [`model::range`] (`0..=10`, `0.0..=5.0`,
/// `..=14`, `3..`, etc.).
pub trait ConstraintRange: sealed_range::Sealed {}

mod sealed_range {
    use std::ops::{RangeFrom, RangeInclusive, RangeToInclusive};

    use crate::{exact, model};

    pub type RawPair = (Option<exact::Rational>, Option<exact::Rational>);

    pub trait Sealed {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError>;
    }

    fn checked_order(
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> Result<RawPair, model::BuildError> {
        if let (Some(lo), Some(hi)) = (&lower, &upper)
            && lo > hi
        {
            return Err(model::BuildError::EmptyBounds);
        }

        Ok((lower, upper))
    }

    fn f64_to_rat(value: f64) -> Result<exact::Rational, model::BuildError> {
        exact::Rational::from_f64_literal(value).map_err(|_| model::BuildError::NonFiniteFloat)
    }

    impl Sealed for RangeInclusive<i64> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            checked_order(
                Some(exact::Rational::from_i64(*self.start())),
                Some(exact::Rational::from_i64(*self.end())),
            )
        }
    }

    impl Sealed for RangeFrom<i64> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            Ok((Some(exact::Rational::from_i64(self.start)), None))
        }
    }

    impl Sealed for RangeToInclusive<i64> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            Ok((None, Some(exact::Rational::from_i64(self.end))))
        }
    }

    impl Sealed for RangeInclusive<f64> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            checked_order(
                Some(f64_to_rat(*self.start())?),
                Some(f64_to_rat(*self.end())?),
            )
        }
    }

    impl Sealed for RangeFrom<f64> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            Ok((Some(f64_to_rat(self.start)?), None))
        }
    }

    impl Sealed for RangeToInclusive<f64> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            Ok((None, Some(f64_to_rat(self.end)?)))
        }
    }

    impl Sealed for RangeInclusive<exact::Rational> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            let (start, end) = self.into_inner();
            checked_order(Some(start), Some(end))
        }
    }

    impl Sealed for RangeFrom<exact::Rational> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            Ok((Some(self.start), None))
        }
    }

    impl Sealed for RangeToInclusive<exact::Rational> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            Ok((None, Some(self.end)))
        }
    }

    impl Sealed for RangeInclusive<exact::Decimal> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            let (start, end) = self.into_inner();
            checked_order(Some(start.to_rational()), Some(end.to_rational()))
        }
    }

    impl Sealed for RangeFrom<exact::Decimal> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            Ok((Some(self.start.to_rational()), None))
        }
    }

    impl Sealed for RangeToInclusive<exact::Decimal> {
        fn into_raw_linear_range(self) -> Result<RawPair, model::BuildError> {
            Ok((None, Some(self.end.to_rational())))
        }
    }
}

impl ConstraintRange for RangeInclusive<i64> {}
impl ConstraintRange for RangeFrom<i64> {}
impl ConstraintRange for RangeToInclusive<i64> {}
impl ConstraintRange for RangeInclusive<f64> {}
impl ConstraintRange for RangeFrom<f64> {}
impl ConstraintRange for RangeToInclusive<f64> {}
impl ConstraintRange for RangeInclusive<exact::Rational> {}
impl ConstraintRange for RangeFrom<exact::Rational> {}
impl ConstraintRange for RangeToInclusive<exact::Rational> {}
impl ConstraintRange for RangeInclusive<exact::Decimal> {}
impl ConstraintRange for RangeFrom<exact::Decimal> {}
impl ConstraintRange for RangeToInclusive<exact::Decimal> {}

pub(crate) fn raw_bounds_to_core(
    bounds: RawVarBounds,
) -> Result<core_scalar::Bounds<number::Rational>, model::BuildError> {
    let lo = bounds.lower.map(exact::Rational::into_number);
    let hi = bounds.upper.map(exact::Rational::into_number);
    if let (Some(l), Some(h)) = (&lo, &hi)
        && l > h
    {
        return Err(model::BuildError::EmptyBounds);
    }

    core_scalar::Bounds::new(lo, hi).map_err(|_| model::BuildError::BoundOutOfRange)
}
