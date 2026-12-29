//! Exact integer-scaled ratio units and validated totally ordered floating-point scalars.
//!
//! Provides:
//! - [`ScaledRatio<DENOM>`] with [`PerMille`] (`DENOM = 1_000`) and [`Ppm`]
//!   (`DENOM = 1_000_000`) aliases and overflow-safe `u128` scaling helpers.
//! - [`FiniteF64`], a validated finite (non-NaN, non-infinite) `f64` implementing
//!   `Eq`, `Ord`, `PartialEq`, `PartialOrd`, and `Hash` consistently via [`f64::total_cmp`],
//!   plus refined domain wrappers [`PositiveFiniteF64`], [`OpenUnitF64`],
//!   [`UnitHalfOpenF64`], and [`GeOneF64`].

mod sign;

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;

pub use self::sign::Sign;
#[doc(inline)]
pub use crate::{finite_f64, ge_one_f64, non_neg_finite_f64, open_unit_f64, positive_finite_f64};

/// Error returned when constructing a [`FiniteF64`] from NaN or infinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("expected a finite floating-point value")]
pub struct NotFiniteError;

/// Error returned when a floating-point value lies outside a refined type's domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("expected a floating-point value in {range}")]
pub struct FloatRangeError {
    /// Human-readable description of the required interval.
    pub range: &'static str,
}

/// Exact integer-scaled ratio (`value / DENOM`) with overflow-safe `u128` scaling.
///
/// `DENOM` must be strictly positive; constructing [`ScaledRatio<0>`] fails at compile time:
///
/// ```compile_fail
/// use milp_core::units::ScaledRatio;
///
/// let _invalid = ScaledRatio::<0>::new(1);
/// ```
///
/// ```compile_fail
/// use milp_core::units::ScaledRatio;
///
/// let _invalid = ScaledRatio::<0>::default();
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ScaledRatio<const DENOM: u32>(u32);

impl<const DENOM: u32> ScaledRatio<DENOM> {
    /// Denominator representing `1.0`.
    pub const DENOM: u32 = DENOM;

    /// Zero ratio (`0 / DENOM`).
    pub const ZERO: ScaledRatio<DENOM> = {
        const {
            assert!(DENOM > 0, "ScaledRatio denominator must be non-zero");
        }
        ScaledRatio(0)
    };

    /// Unit ratio (`DENOM / DENOM`).
    pub const ONE: ScaledRatio<DENOM> = {
        const {
            assert!(DENOM > 0, "ScaledRatio denominator must be non-zero");
        }
        ScaledRatio(DENOM)
    };

    /// Wraps a raw scaled numerator.
    #[must_use]
    pub const fn new(value: u32) -> ScaledRatio<DENOM> {
        const {
            assert!(DENOM > 0, "ScaledRatio denominator must be non-zero");
        }
        ScaledRatio(value)
    }

    /// Returns the raw scaled numerator.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Computes `floor(value * self / DENOM)` using exact `u128` intermediate math,
    /// saturating to `u64::MAX`.
    #[must_use]
    pub fn scale_u64(self, value: u64) -> u64 {
        const {
            assert!(DENOM > 0, "ScaledRatio denominator must be non-zero");
        }
        let numerator = u128::from(value) * u128::from(self.0);
        let quotient = numerator / u128::from(DENOM);
        Self::saturate_u64(quotient)
    }

    /// Computes `ceil(value * self / DENOM)` using exact `u128` intermediate math,
    /// saturating to `u64::MAX`.
    #[must_use]
    pub fn scale_u64_ceil(self, value: u64) -> u64 {
        const {
            assert!(DENOM > 0, "ScaledRatio denominator must be non-zero");
        }
        let denom = u128::from(DENOM);
        let numerator = u128::from(value) * u128::from(self.0);
        let quotient = numerator.saturating_add(denom - 1) / denom;
        Self::saturate_u64(quotient)
    }

    const fn saturate_u64(value: u128) -> u64 {
        if (value >> 64) != 0 {
            return u64::MAX;
        }
        let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = value.to_le_bytes();
        u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
    }

    /// Converts this ratio to a floating-point value.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        const {
            assert!(DENOM > 0, "ScaledRatio denominator must be non-zero");
        }
        f64::from(self.0) / f64::from(DENOM)
    }
}

impl<const DENOM: u32> Default for ScaledRatio<DENOM> {
    fn default() -> ScaledRatio<DENOM> {
        ScaledRatio::ZERO
    }
}

impl<const DENOM: u32> fmt::Display for ScaledRatio<DENOM> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/{DENOM}", self.0)
    }
}

/// Exact integer-scaled ratio in parts per thousand (`value / 1_000`).
pub type PerMille = ScaledRatio<1_000>;

/// Exact integer-scaled ratio in parts per million (`value / 1_000_000`).
pub type Ppm = ScaledRatio<1_000_000>;

impl PerMille {
    /// Converts this ratio to [`Ppm`], saturating at `u32::MAX`.
    #[must_use]
    pub const fn to_ppm(self) -> Ppm {
        Ppm::new(self.0.saturating_mul(1_000))
    }
}

impl Ppm {
    /// Non-zero 64-bit denominator representing `1.0` (`1_000_000`).
    pub const DENOM_NONZERO: NonZeroU64 = NonZeroU64::MIN.saturating_add(999_999);
}

impl From<PerMille> for Ppm {
    fn from(value: PerMille) -> Ppm {
        value.to_ppm()
    }
}

/// Validated finite (non-NaN, non-infinite) `f64` with total ordering via [`f64::total_cmp`].
///
/// Equality, ordering, and hashing all agree with [`f64::total_cmp`] (so `-0.0` compares
/// strictly less than `+0.0`).
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct FiniteF64(f64);

impl FiniteF64 {
    /// Positive zero (`0.0`).
    pub const ZERO: FiniteF64 = FiniteF64(0.0);

    /// Unit value (`1.0`).
    pub const ONE: FiniteF64 = FiniteF64(1.0);

    /// Validates that `value` is finite (neither NaN nor infinite).
    ///
    /// # Errors
    ///
    /// Returns [`NotFiniteError`] if `value` is NaN or infinite.
    pub const fn new(value: f64) -> Result<FiniteF64, NotFiniteError> {
        if value.is_finite() {
            Ok(FiniteF64(value))
        } else {
            Err(NotFiniteError)
        }
    }

    /// Returns the wrapped finite `f64`.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl Default for FiniteF64 {
    fn default() -> FiniteF64 {
        FiniteF64::ZERO
    }
}

impl PartialEq for FiniteF64 {
    fn eq(&self, other: &FiniteF64) -> bool {
        self.0.total_cmp(&other.0).is_eq()
    }
}

impl Eq for FiniteF64 {}

impl PartialOrd for FiniteF64 {
    fn partial_cmp(&self, other: &FiniteF64) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FiniteF64 {
    fn cmp(&self, other: &FiniteF64) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl Hash for FiniteF64 {
    #[expect(
        clippy::disallowed_methods,
        reason = "FiniteF64 Hash must match total_cmp canonical bit equality"
    )]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl TryFrom<f64> for FiniteF64 {
    type Error = NotFiniteError;

    fn try_from(value: f64) -> Result<FiniteF64, NotFiniteError> {
        FiniteF64::new(value)
    }
}

impl From<FiniteF64> for f64 {
    fn from(value: FiniteF64) -> f64 {
        value.0
    }
}

impl fmt::Display for FiniteF64 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

macro_rules! define_refined_f64 {
    (
        $(#[$meta:meta])*
        pub struct $name:ident,
        range = $range:literal,
        check = |$val:ident| $pred:expr
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(transparent)]
        pub struct $name(FiniteF64);

        impl $name {
            /// Validates `value` against this type's domain.
            ///
            /// # Errors
            ///
            /// Returns [`FloatRangeError`] if `value` is outside `$range`.
            pub const fn new($val: f64) -> Result<$name, FloatRangeError> {
                if $pred {
                    Ok($name(FiniteF64($val)))
                } else {
                    Err(FloatRangeError { range: $range })
                }
            }

            /// Returns the wrapped `f64`.
            #[must_use]
            pub const fn get(self) -> f64 {
                self.0.get()
            }

            /// Widens this value into [`FiniteF64`].
            #[must_use]
            pub const fn as_finite(self) -> FiniteF64 {
                self.0
            }
        }

        impl TryFrom<f64> for $name {
            type Error = FloatRangeError;

            fn try_from(value: f64) -> Result<$name, FloatRangeError> {
                $name::new(value)
            }
        }

        impl From<$name> for FiniteF64 {
            fn from(value: $name) -> FiniteF64 {
                value.0
            }
        }

        impl From<$name> for f64 {
            fn from(value: $name) -> f64 {
                value.0.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&self.0, formatter)
            }
        }
    };
}

define_refined_f64! {
    /// Validated strictly positive finite `f64` in `(0.0, +inf)`.
    pub struct PositiveFiniteF64,
    range = "(0, +inf)",
    check = |value| value.is_finite() && value > 0.0
}

define_refined_f64! {
    /// Validated non-negative finite `f64` in `[+0.0, +inf)`.
    pub struct NonNegFiniteF64,
    range = "[+0, +inf)",
    check = |value| value.is_finite() && value >= 0.0 && !value.is_sign_negative()
}

define_refined_f64! {
    /// Validated finite `f64` in the open unit interval `(0.0, 1.0)`.
    pub struct OpenUnitF64,
    range = "(0, 1)",
    check = |value| value.is_finite() && value > 0.0 && value < 1.0
}

define_refined_f64! {
    /// Validated finite `f64` in the half-open unit interval `[+0.0, 1.0)`.
    pub struct UnitHalfOpenF64,
    range = "[+0, 1)",
    check = |value| value.is_finite() && value >= 0.0 && !value.is_sign_negative() && value < 1.0
}

define_refined_f64! {
    /// Validated finite `f64` in `[1.0, +inf)`.
    pub struct GeOneF64,
    range = "[1, +inf)",
    check = |value| value.is_finite() && value >= 1.0
}

impl NonNegFiniteF64 {
    /// Positive zero (`0.0`).
    pub const ZERO: NonNegFiniteF64 = NonNegFiniteF64(FiniteF64::ZERO);
}

impl Default for NonNegFiniteF64 {
    fn default() -> NonNegFiniteF64 {
        NonNegFiniteF64::ZERO
    }
}

impl OpenUnitF64 {
    /// Widens this value into [`PositiveFiniteF64`].
    #[must_use]
    pub const fn as_positive(self) -> PositiveFiniteF64 {
        PositiveFiniteF64(self.0)
    }

    /// Widens this value into [`UnitHalfOpenF64`].
    #[must_use]
    pub const fn as_unit_half_open(self) -> UnitHalfOpenF64 {
        UnitHalfOpenF64(self.0)
    }
}

impl UnitHalfOpenF64 {
    /// Positive zero (`0.0`).
    pub const ZERO: UnitHalfOpenF64 = UnitHalfOpenF64(FiniteF64::ZERO);
}

impl Default for UnitHalfOpenF64 {
    fn default() -> UnitHalfOpenF64 {
        UnitHalfOpenF64::ZERO
    }
}

impl GeOneF64 {
    /// Unit value (`1.0`).
    pub const ONE: GeOneF64 = GeOneF64(FiniteF64::ONE);

    /// Widens this value into [`PositiveFiniteF64`].
    #[must_use]
    pub const fn as_positive(self) -> PositiveFiniteF64 {
        PositiveFiniteF64(self.0)
    }
}

impl Default for GeOneF64 {
    fn default() -> GeOneF64 {
        GeOneF64::ONE
    }
}

/// Running maximum of nonnegative magnitudes that retains `NaN` once observed.
///
/// Unlike [`f64::max`] (which discards `NaN`) or [`f64::total_cmp`] alone (which orders
/// negative `NaN` below finite numbers), [`Peak`] guarantees `NaN` propagates reliably.
#[derive(Clone, Copy, Debug)]
pub struct Peak(f64);

impl Peak {
    /// Initial peak before any positive value is seen.
    pub const ZERO: Peak = Peak(0.0);

    /// Raises the peak to `value` when larger, or poisons to positive `NaN` when `value` is `NaN`.
    pub fn raise(&mut self, value: f64) {
        if value.is_nan() {
            self.0 = f64::NAN;
        } else if value.total_cmp(&self.0).is_gt() {
            self.0 = value;
        }
    }

    /// Raises the peak to `value.abs()`, preserving `NaN`.
    pub fn raise_abs(&mut self, value: f64) {
        self.raise(value.abs());
    }

    /// Returns the largest value observed, `0.0` if none was positive, or `NaN`.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl Default for Peak {
    fn default() -> Peak {
        Peak::ZERO
    }
}

/// Constructs a compile-time-checked [`FiniteF64`] constant, failing compilation on `NaN` or
/// infinity rather than falling back silently.
#[macro_export]
macro_rules! finite_f64 {
    ($value:expr) => {{
        const VALUE: $crate::units::FiniteF64 = {
            let raw: f64 = $value;
            assert!(
                raw.is_finite(),
                "finite_f64! requires a finite f64 constant"
            );
            match $crate::units::FiniteF64::new(raw) {
                Ok(valid) => valid,
                Err(_) => $crate::units::FiniteF64::ZERO,
            }
        };
        VALUE
    }};
}

/// Constructs a compile-time-checked [`OpenUnitF64`] constant in `(0.0, 1.0)`.
#[macro_export]
macro_rules! open_unit_f64 {
    ($value:expr) => {{
        const VALUE: $crate::units::OpenUnitF64 = match $crate::units::OpenUnitF64::new($value) {
            Ok(valid) => valid,
            Err(_) => panic!("open_unit_f64! requires a finite f64 constant in (0, 1)"),
        };
        VALUE
    }};
}

/// Constructs a compile-time-checked [`PositiveFiniteF64`] constant in `(0.0, +inf)`.
#[macro_export]
macro_rules! positive_finite_f64 {
    ($value:expr) => {{
        const VALUE: $crate::units::PositiveFiniteF64 =
            match $crate::units::PositiveFiniteF64::new($value) {
                Ok(valid) => valid,
                Err(_) => {
                    panic!("positive_finite_f64! requires a finite f64 constant in (0, +inf)")
                }
            };
        VALUE
    }};
}

/// Constructs a compile-time-checked [`NonNegFiniteF64`] constant in `[+0.0, +inf)`.
#[macro_export]
macro_rules! non_neg_finite_f64 {
    ($value:expr) => {{
        const VALUE: $crate::units::NonNegFiniteF64 =
            match $crate::units::NonNegFiniteF64::new($value) {
                Ok(valid) => valid,
                Err(_) => {
                    panic!("non_neg_finite_f64! requires a finite f64 constant in [+0, +inf)")
                }
            };
        VALUE
    }};
}

/// Constructs a compile-time-checked [`GeOneF64`] constant in `[1.0, +inf)`.
#[macro_export]
macro_rules! ge_one_f64 {
    ($value:expr) => {{
        const VALUE: $crate::units::GeOneF64 = match $crate::units::GeOneF64::new($value) {
            Ok(valid) => valid,
            Err(_) => panic!("ge_one_f64! requires a finite f64 constant in [1, +inf)"),
        };
        VALUE
    }};
}
