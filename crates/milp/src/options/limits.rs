//! Checked constructors, bounds validation, and formatting for resource limit and tolerance
//! option values.

use std::fmt;
use std::num::{NonZeroU32, NonZeroU64, NonZeroU128};
use std::time::Duration;

use crate::{exact, options};

impl Default for options::Limits {
    fn default() -> Self {
        Self {
            budget: options::Budget::Unlimited,
            time_limit: None,
            tree_memory: options::TreeMemoryLimit::DEFAULT,
        }
    }
}

impl options::Limits {
    /// Creates default limits (`Unlimited` work budget, no time limit, default tree memory).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            budget: options::Budget::Unlimited,
            time_limit: None,
            tree_memory: options::TreeMemoryLimit::DEFAULT,
        }
    }

    /// Returns these limits with the deterministic work `budget` set.
    #[must_use]
    pub const fn with_budget(mut self, budget: options::Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Returns these limits with a wall-clock safety-net `limit`.
    #[must_use]
    pub const fn with_time_limit(mut self, limit: options::TimeLimit) -> Self {
        self.time_limit = Some(limit);
        self
    }

    /// Returns these limits with the wall-clock safety-net limit cleared.
    #[must_use]
    pub const fn without_time_limit(mut self) -> Self {
        self.time_limit = None;
        self
    }

    /// Returns these limits with the branch-and-bound tree memory `limit` set.
    #[must_use]
    pub const fn with_tree_memory(mut self, limit: options::TreeMemoryLimit) -> Self {
        self.tree_memory = limit;
        self
    }
}

impl options::WorkUnits {
    /// Minimum allowed work units (`1`).
    pub const MIN: Self = Self(NonZeroU64::MIN);
    /// Maximum allowed work units (`i64::MAX as u64`).
    pub const MAX: Self = match NonZeroU64::new(i64::MAX as u64) {
        Some(value) => Self(value),
        None => panic!("WorkUnits::MAX is non-zero"),
    };

    /// Constructs a checked `WorkUnits` in `MIN..=MAX`.
    ///
    /// Fails with [`options::WorkUnitsError::Zero`] if `units == 0` or
    /// [`options::WorkUnitsError::TooLarge`] if `units > Self::MAX.get()`.
    pub const fn new(units: u64) -> Result<Self, options::WorkUnitsError> {
        if units > i64::MAX as u64 {
            return Err(options::WorkUnitsError::TooLarge(units));
        }
        match NonZeroU64::new(units) {
            Some(value) => Ok(Self(value)),
            None => Err(options::WorkUnitsError::Zero),
        }
    }

    /// Returns the raw work-unit count.
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl TryFrom<u64> for options::WorkUnits {
    type Error = options::WorkUnitsError;

    fn try_from(units: u64) -> Result<Self, Self::Error> {
        Self::new(units)
    }
}

impl fmt::Display for options::WorkUnits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} units", self.0)
    }
}

impl options::TimeLimit {
    /// Minimum allowed wall-clock limit (`1 ms`).
    pub const MIN: Self = Self(Duration::from_millis(1));
    /// Maximum allowed wall-clock limit (`86_400 s` / 24 hours).
    pub const MAX: Self = Self(Duration::from_secs(86_400));

    /// Constructs a `TimeLimit` from milliseconds (`1 ..= 86_400_000`).
    pub const fn from_millis(ms: u64) -> Result<Self, options::TimeLimitError> {
        let duration = Duration::from_millis(ms);
        if ms < 1 {
            return Err(options::TimeLimitError::TooShort(duration));
        }
        if ms > 86_400_000 {
            return Err(options::TimeLimitError::TooLong(duration));
        }

        Ok(Self(duration))
    }

    /// Constructs a `TimeLimit` from whole seconds (`1 ..= 86_400`).
    pub const fn from_secs(secs: u64) -> Result<Self, options::TimeLimitError> {
        let duration = Duration::from_secs(secs);
        if secs < 1 {
            return Err(options::TimeLimitError::TooShort(duration));
        }
        if secs > 86_400 {
            return Err(options::TimeLimitError::TooLong(duration));
        }

        Ok(Self(duration))
    }

    /// Constructs a `TimeLimit` from a [`Duration`] in `MIN..=MAX`.
    pub const fn from_duration(duration: Duration) -> Result<Self, options::TimeLimitError> {
        if duration.as_secs() == 0 && duration.subsec_millis() == 0 {
            return Err(options::TimeLimitError::TooShort(duration));
        }
        if duration.as_secs() > 86_400
            || (duration.as_secs() == 86_400 && duration.subsec_nanos() > 0)
        {
            return Err(options::TimeLimitError::TooLong(duration));
        }

        Ok(Self(duration))
    }

    /// Returns the underlying [`Duration`].
    pub const fn as_duration(self) -> Duration {
        self.0
    }
}

impl From<options::TimeLimit> for Duration {
    fn from(limit: options::TimeLimit) -> Self {
        limit.0
    }
}

impl TryFrom<Duration> for options::TimeLimit {
    type Error = options::TimeLimitError;

    fn try_from(duration: Duration) -> Result<Self, Self::Error> {
        Self::from_duration(duration)
    }
}

impl fmt::Display for options::TimeLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.subsec_nanos() == 0 {
            write!(f, "{} s", self.0.as_secs())
        } else {
            write!(f, "{} ms", self.0.as_millis())
        }
    }
}

impl options::TreeMemoryLimit {
    /// Minimum tree memory limit (`16 MiB`).
    pub const MIN: Self = Self(16 << 20);
    /// Maximum tree memory limit (`256 GiB`).
    pub const MAX: Self = Self(256 << 30);
    /// Default tree memory limit (`4 GiB`).
    pub const DEFAULT: Self = Self(4 << 30);

    /// Constructs a `TreeMemoryLimit` from a byte count.
    pub const fn from_bytes(bytes: u64) -> Result<Self, options::MemoryLimitError> {
        if bytes < Self::MIN.0 {
            return Err(options::MemoryLimitError::TooSmall {
                requested: bytes,
                min: Self::MIN.0,
            });
        }
        if bytes > Self::MAX.0 {
            return Err(options::MemoryLimitError::TooLarge {
                requested: bytes,
                max: Self::MAX.0,
            });
        }

        Ok(Self(bytes))
    }

    /// Constructs a `TreeMemoryLimit` from mebibytes (`16 ..= 262_144`).
    pub const fn from_mib(mib: u64) -> Result<Self, options::MemoryLimitError> {
        match mib.checked_mul(1 << 20) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(options::MemoryLimitError::TooLarge {
                requested: u64::MAX,
                max: Self::MAX.0,
            }),
        }
    }

    /// Constructs a `TreeMemoryLimit` from gibibytes (`1 ..= 256`).
    pub const fn from_gib(gib: u64) -> Result<Self, options::MemoryLimitError> {
        match gib.checked_mul(1 << 30) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(options::MemoryLimitError::TooLarge {
                requested: u64::MAX,
                max: Self::MAX.0,
            }),
        }
    }

    /// Returns the limit in bytes.
    pub const fn as_bytes(self) -> u64 {
        self.0
    }
}

impl Default for options::TreeMemoryLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<u64> for options::TreeMemoryLimit {
    type Error = options::MemoryLimitError;

    fn try_from(bytes: u64) -> Result<Self, Self::Error> {
        Self::from_bytes(bytes)
    }
}

impl fmt::Display for options::TreeMemoryLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_bytes(self.0, f)
    }
}

impl options::ProofMemoryLimit {
    /// Minimum proof memory limit (`1 MiB`).
    pub const MIN: Self = Self(1 << 20);
    /// Maximum proof memory limit (`64 GiB`).
    pub const MAX: Self = Self(64 << 30);
    /// Default proof memory limit (`64 MiB`).
    pub const DEFAULT: Self = Self(64 << 20);

    /// Constructs a `ProofMemoryLimit` from a byte count.
    pub const fn from_bytes(bytes: u64) -> Result<Self, options::MemoryLimitError> {
        if bytes < Self::MIN.0 {
            return Err(options::MemoryLimitError::TooSmall {
                requested: bytes,
                min: Self::MIN.0,
            });
        }
        if bytes > Self::MAX.0 {
            return Err(options::MemoryLimitError::TooLarge {
                requested: bytes,
                max: Self::MAX.0,
            });
        }

        Ok(Self(bytes))
    }

    /// Constructs a `ProofMemoryLimit` from mebibytes (`1 ..= 65_536`).
    pub const fn from_mib(mib: u64) -> Result<Self, options::MemoryLimitError> {
        match mib.checked_mul(1 << 20) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(options::MemoryLimitError::TooLarge {
                requested: u64::MAX,
                max: Self::MAX.0,
            }),
        }
    }

    /// Constructs a `ProofMemoryLimit` from gibibytes (`1 ..= 64`).
    pub const fn from_gib(gib: u64) -> Result<Self, options::MemoryLimitError> {
        match gib.checked_mul(1 << 30) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(options::MemoryLimitError::TooLarge {
                requested: u64::MAX,
                max: Self::MAX.0,
            }),
        }
    }

    /// Returns the limit in bytes.
    pub const fn as_bytes(self) -> u64 {
        self.0
    }
}

impl Default for options::ProofMemoryLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<u64> for options::ProofMemoryLimit {
    type Error = options::MemoryLimitError;

    fn try_from(bytes: u64) -> Result<Self, Self::Error> {
        Self::from_bytes(bytes)
    }
}

impl fmt::Display for options::ProofMemoryLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_bytes(self.0, f)
    }
}

impl options::ToleranceRatio {
    /// Exact zero tolerance (`0 / 1`).
    pub const ZERO: Self = Self {
        numerator: 0,
        denominator: NonZeroU32::MIN,
    };

    /// Constructs a checked ratio `numerator / denominator` in `[0, 1]`, reduced to lowest terms.
    pub const fn new(numerator: u32, denominator: u32) -> Result<Self, options::ToleranceError> {
        if denominator == 0 {
            return Err(options::ToleranceError::ZeroDenominator);
        }
        if numerator > denominator {
            return Err(options::ToleranceError::ExceedsOne {
                numerator,
                denominator,
            });
        }
        let g = gcd_u32_const(numerator, denominator);
        let red_num = numerator / g;
        let red_den = denominator / g;
        let Some(den) = NonZeroU32::new(red_den) else {
            return Err(options::ToleranceError::ZeroDenominator);
        };

        Ok(Self {
            numerator: red_num,
            denominator: den,
        })
    }

    /// Returns the reduced tolerance numerator.
    pub const fn numerator(self) -> u32 {
        self.numerator
    }

    /// Returns the reduced positive tolerance denominator.
    pub const fn denominator(self) -> NonZeroU32 {
        self.denominator
    }
}

impl fmt::Display for options::ToleranceRatio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.numerator, self.denominator)
    }
}

impl options::AbsoluteTolerance {
    /// Exact zero absolute tolerance (`0`).
    pub const ZERO: Self = Self {
        numerator: 0,
        denominator: NonZeroU128::MIN,
    };

    /// Constructs an exact integer [`options::AbsoluteTolerance`] from `amount`.
    #[must_use]
    pub const fn from_integer(amount: u64) -> Self {
        Self {
            numerator: amount as u128,
            denominator: NonZeroU128::MIN,
        }
    }

    /// Constructs a checked exact rational tolerance `numerator / denominator`, reduced to lowest
    /// terms.
    ///
    /// Fails with [`options::ToleranceError::ZeroDenominator`] if `denominator == 0`, or
    /// [`options::ToleranceError::OutOfRange`] if the reduced numerator or denominator exceeds
    /// `i128::MAX`.
    pub const fn new(numerator: u128, denominator: u128) -> Result<Self, options::ToleranceError> {
        if denominator == 0 {
            return Err(options::ToleranceError::ZeroDenominator);
        }
        let g = gcd_u128_const(numerator, denominator);
        let red_num = numerator / g;
        let red_den = denominator / g;
        if red_num > i128::MAX as u128 || red_den > i128::MAX as u128 {
            return Err(options::ToleranceError::OutOfRange);
        }
        let Some(den) = NonZeroU128::new(red_den) else {
            return Err(options::ToleranceError::ZeroDenominator);
        };

        Ok(Self {
            numerator: red_num,
            denominator: den,
        })
    }

    /// Constructs an [`options::AbsoluteTolerance`] from any non-negative exact [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fails with [`options::ToleranceError::Negative`] if `value < 0` or
    /// [`options::ToleranceError::OutOfRange`] if the reduced numerator or denominator exceeds
    /// `i128::MAX`.
    pub fn from_scalar<T: exact::Scalar>(value: T) -> Result<Self, options::ToleranceError> {
        match exact::into_scalar_value(value) {
            exact::ScalarValue::Int(amount) => {
                let Ok(non_neg) = u64::try_from(amount) else {
                    return Err(options::ToleranceError::Negative);
                };

                Ok(Self::from_integer(non_neg))
            }
            exact::ScalarValue::Rational(rational) => Self::try_from(rational),
        }
    }

    /// Returns the reduced non-negative numerator.
    #[must_use]
    pub const fn numerator(self) -> u128 {
        self.numerator
    }

    /// Returns the reduced positive denominator (`1` for integers).
    #[must_use]
    pub const fn denominator(self) -> NonZeroU128 {
        self.denominator
    }

    /// Returns `true` when this tolerance is exactly zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.numerator == 0
    }

    /// Converts this tolerance to an exact [`exact::Rational`].
    #[must_use]
    pub fn to_rational(self) -> exact::Rational {
        exact::Rational::from_u128_ratio(self.numerator, self.denominator.get())
    }
}

impl From<u64> for options::AbsoluteTolerance {
    fn from(amount: u64) -> Self {
        Self::from_integer(amount)
    }
}

impl TryFrom<i64> for options::AbsoluteTolerance {
    type Error = options::ToleranceError;

    fn try_from(amount: i64) -> Result<Self, Self::Error> {
        let Ok(non_neg) = u64::try_from(amount) else {
            return Err(options::ToleranceError::Negative);
        };

        Ok(Self::from_integer(non_neg))
    }
}

impl TryFrom<exact::Rational> for options::AbsoluteTolerance {
    type Error = options::ToleranceError;

    fn try_from(value: exact::Rational) -> Result<Self, Self::Error> {
        if value.is_negative() {
            return Err(options::ToleranceError::Negative);
        }
        if value.is_zero() {
            return Ok(Self::ZERO);
        }
        let Some((num, den)) = value.non_negative_u128_parts() else {
            return Err(options::ToleranceError::OutOfRange);
        };

        Self::new(num, den)
    }
}

impl TryFrom<exact::Decimal> for options::AbsoluteTolerance {
    type Error = options::ToleranceError;

    fn try_from(value: exact::Decimal) -> Result<Self, Self::Error> {
        Self::try_from(value.to_rational())
    }
}

impl fmt::Display for options::AbsoluteTolerance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.denominator.get() == 1 {
            write!(f, "{}", self.numerator)
        } else {
            write!(f, "{}/{}", self.numerator, self.denominator)
        }
    }
}

const fn gcd_u32_const(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn gcd_u128_const(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn format_bytes(bytes: u64, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    if bytes.is_multiple_of(GIB) {
        write!(f, "{} GiB", bytes / GIB)
    } else if bytes.is_multiple_of(MIB) {
        write!(f, "{} MiB", bytes / MIB)
    } else {
        write!(f, "{bytes} B")
    }
}
