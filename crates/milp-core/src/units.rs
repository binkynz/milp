//! Exact integer-scaled ratio units and validated totally ordered floating-point scalars.
//!
//! Provides:
//! - [`PerMille`] (parts per thousand) and [`Ppm`] (parts per million) with overflow-safe
//!   `u128` scaling helpers.
//! - [`FiniteF64`], a validated finite (non-NaN, non-infinite) `f64` implementing
//!   `Eq`, `Ord`, `PartialEq`, `PartialOrd`, and `Hash` consistently via [`f64::total_cmp`].

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;

#[doc(inline)]
pub use crate::finite_f64;

/// Error returned when constructing a [`FiniteF64`] from NaN or infinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("expected a finite floating-point value")]
pub struct NotFiniteError;

/// Exact integer-scaled ratio in parts per thousand (`value / 1_000`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PerMille(u32);

impl PerMille {
    /// Denominator representing `1.0` (`1_000`).
    pub const DENOM: u32 = 1_000;

    /// Zero ratio (`0 / 1_000`).
    pub const ZERO: PerMille = PerMille(0);

    /// Unit ratio (`1_000 / 1_000`).
    pub const ONE: PerMille = PerMille(PerMille::DENOM);

    /// Wraps a raw parts-per-thousand numerator.
    #[must_use]
    pub const fn new(value: u32) -> PerMille {
        PerMille(value)
    }

    /// Returns the raw parts-per-thousand numerator.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Computes `floor(value * self / 1_000)` using exact `u128` intermediate math,
    /// saturating to `u64::MAX`.
    #[must_use]
    pub fn scale_u64(self, value: u64) -> u64 {
        let numerator = u128::from(value) * u128::from(self.0);
        let quotient = numerator / u128::from(PerMille::DENOM);
        crate::util::saturating_u64(quotient)
    }

    /// Computes `ceil(value * self / 1_000)` using exact `u128` intermediate math,
    /// saturating to `u64::MAX`.
    #[must_use]
    pub fn scale_u64_ceil(self, value: u64) -> u64 {
        let denom = u128::from(PerMille::DENOM);
        let numerator = u128::from(value) * u128::from(self.0);
        let quotient = numerator.saturating_add(denom - 1) / denom;
        crate::util::saturating_u64(quotient)
    }

    /// Converts this ratio to [`Ppm`], saturating at `u32::MAX`.
    #[must_use]
    pub const fn to_ppm(self) -> Ppm {
        Ppm::new(self.0.saturating_mul(1_000))
    }

    /// Converts this ratio to a floating-point value.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        f64::from(self.0) / f64::from(PerMille::DENOM)
    }
}

impl fmt::Display for PerMille {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/{}", self.0, PerMille::DENOM)
    }
}

/// Exact integer-scaled ratio in parts per million (`value / 1_000_000`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Ppm(u32);

impl Ppm {
    /// Denominator representing `1.0` (`1_000_000`).
    pub const DENOM: u32 = 1_000_000;

    /// Non-zero 64-bit denominator representing `1.0` (`1_000_000`).
    pub const DENOM_NONZERO: NonZeroU64 = NonZeroU64::MIN.saturating_add(999_999);

    /// Zero ratio (`0 / 1_000_000`).
    pub const ZERO: Ppm = Ppm(0);

    /// Unit ratio (`1_000_000 / 1_000_000`).
    pub const ONE: Ppm = Ppm(Ppm::DENOM);

    /// Wraps a raw parts-per-million numerator.
    #[must_use]
    pub const fn new(value: u32) -> Ppm {
        Ppm(value)
    }

    /// Returns the raw parts-per-million numerator.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Computes `floor(value * self / 1_000_000)` using exact `u128` intermediate math,
    /// saturating to `u64::MAX`.
    #[must_use]
    pub fn scale_u64(self, value: u64) -> u64 {
        let numerator = u128::from(value) * u128::from(self.0);
        let quotient = numerator / u128::from(Ppm::DENOM);
        crate::util::saturating_u64(quotient)
    }

    /// Computes `ceil(value * self / 1_000_000)` using exact `u128` intermediate math,
    /// saturating to `u64::MAX`.
    #[must_use]
    pub fn scale_u64_ceil(self, value: u64) -> u64 {
        let denom = u128::from(Ppm::DENOM);
        let numerator = u128::from(value) * u128::from(self.0);
        let quotient = numerator.saturating_add(denom - 1) / denom;
        crate::util::saturating_u64(quotient)
    }

    /// Converts this ratio to a floating-point value.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        f64::from(self.0) / f64::from(Ppm::DENOM)
    }
}

impl From<PerMille> for Ppm {
    fn from(value: PerMille) -> Ppm {
        value.to_ppm()
    }
}

impl fmt::Display for Ppm {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} ppm", self.0)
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
