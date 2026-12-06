//! Checked positive work-tick, wall-clock, memory, and relative-tolerance value types.

use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};
use std::time::Duration;

use thiserror::Error;

/// Error returned when constructing an out-of-range [`WorkTicks`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum WorkTicksError {
    /// Tick count was zero.
    #[error("work ticks must be at least 1")]
    Zero,
    /// Tick count exceeded [`WorkTicks::MAX`].
    #[error("work ticks {0} exceeds WorkTicks::MAX")]
    TooLarge(u64),
}

/// Checked positive deterministic work budget (`1 ..= i64::MAX`), counted 1:1 in raw
/// deterministic work units matching [`crate::solve::WorkStats::work_units`] and
/// [`crate::solve::ProgressEvent`] `work_units`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkTicks(NonZeroU64);

impl WorkTicks {
    /// Minimum allowed work ticks (`1`).
    pub const MIN: Self = Self(NonZeroU64::MIN);
    /// Maximum allowed work ticks (`i64::MAX as u64`).
    pub const MAX: Self = match NonZeroU64::new(i64::MAX as u64) {
        Some(value) => Self(value),
        None => panic!("WorkTicks::MAX is non-zero"),
    };

    /// Constructs a checked `WorkTicks` in `MIN..=MAX`.
    ///
    /// Fails with [`WorkTicksError::Zero`] if `ticks == 0` or [`WorkTicksError::TooLarge`] if
    /// `ticks > Self::MAX.get()`.
    pub const fn new(ticks: u64) -> Result<Self, WorkTicksError> {
        if ticks > i64::MAX as u64 {
            return Err(WorkTicksError::TooLarge(ticks));
        }
        match NonZeroU64::new(ticks) {
            Some(value) => Ok(Self(value)),
            None => Err(WorkTicksError::Zero),
        }
    }

    /// Returns the raw tick count.
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl TryFrom<u64> for WorkTicks {
    type Error = WorkTicksError;

    fn try_from(ticks: u64) -> Result<Self, Self::Error> {
        Self::new(ticks)
    }
}

impl fmt::Display for WorkTicks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ticks", self.0)
    }
}

/// Error returned when constructing an out-of-range [`TimeLimit`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum TimeLimitError {
    /// Duration is shorter than [`TimeLimit::MIN`] (1 ms).
    #[error("time limit {0:?} is below the 1 ms minimum")]
    TooShort(Duration),
    /// Duration exceeds [`TimeLimit::MAX`] (24 hours).
    #[error("time limit {0:?} exceeds the 24 hour maximum")]
    TooLong(Duration),
}

/// Checked wall-clock safety-net limit (`1 ms ..= 24 h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TimeLimit(Duration);

impl TimeLimit {
    /// Minimum allowed wall-clock limit (`1 ms`).
    pub const MIN: Self = Self(Duration::from_millis(1));
    /// Maximum allowed wall-clock limit (`86_400 s` / 24 hours).
    pub const MAX: Self = Self(Duration::from_secs(86_400));

    /// Constructs a `TimeLimit` from milliseconds (`1 ..= 86_400_000`).
    pub const fn from_millis(ms: u64) -> Result<Self, TimeLimitError> {
        let duration = Duration::from_millis(ms);
        if ms < 1 {
            return Err(TimeLimitError::TooShort(duration));
        }
        if ms > 86_400_000 {
            return Err(TimeLimitError::TooLong(duration));
        }

        Ok(Self(duration))
    }

    /// Constructs a `TimeLimit` from whole seconds (`1 ..= 86_400`).
    pub const fn from_secs(secs: u64) -> Result<Self, TimeLimitError> {
        let duration = Duration::from_secs(secs);
        if secs < 1 {
            return Err(TimeLimitError::TooShort(duration));
        }
        if secs > 86_400 {
            return Err(TimeLimitError::TooLong(duration));
        }

        Ok(Self(duration))
    }

    /// Constructs a `TimeLimit` from a [`Duration`] in `MIN..=MAX`.
    pub const fn from_duration(duration: Duration) -> Result<Self, TimeLimitError> {
        if duration.as_secs() == 0 && duration.subsec_millis() == 0 {
            return Err(TimeLimitError::TooShort(duration));
        }
        if duration.as_secs() > 86_400
            || (duration.as_secs() == 86_400 && duration.subsec_nanos() > 0)
        {
            return Err(TimeLimitError::TooLong(duration));
        }

        Ok(Self(duration))
    }

    /// Returns the underlying [`Duration`].
    pub const fn as_duration(self) -> Duration {
        self.0
    }
}

impl From<TimeLimit> for Duration {
    fn from(limit: TimeLimit) -> Self {
        limit.0
    }
}

impl TryFrom<Duration> for TimeLimit {
    type Error = TimeLimitError;

    fn try_from(duration: Duration) -> Result<Self, Self::Error> {
        Self::from_duration(duration)
    }
}

impl fmt::Display for TimeLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.subsec_nanos() == 0 {
            write!(f, "{} s", self.0.as_secs())
        } else {
            write!(f, "{} ms", self.0.as_millis())
        }
    }
}

/// Error returned when constructing an out-of-range [`TreeMemoryLimit`] or [`ProofMemoryLimit`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum MemoryLimitError {
    /// Requested size is below the type's minimum.
    #[error("memory limit {requested} bytes is below the {min} byte minimum")]
    TooSmall {
        /// Requested size in bytes.
        requested: u64,
        /// Minimum allowed size in bytes.
        min: u64,
    },
    /// Requested size exceeds the type's maximum.
    #[error("memory limit {requested} bytes exceeds the {max} byte maximum")]
    TooLarge {
        /// Requested size in bytes.
        requested: u64,
        /// Maximum allowed size in bytes.
        max: u64,
    },
}

/// Checked memory limit for branch-and-bound tree storage (`16 MiB ..= 256 GiB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TreeMemoryLimit(u64);

impl TreeMemoryLimit {
    /// Minimum tree memory limit (`16 MiB`).
    pub const MIN: Self = Self(16 << 20);
    /// Maximum tree memory limit (`256 GiB`).
    pub const MAX: Self = Self(256 << 30);
    /// Default tree memory limit (`4 GiB`).
    pub const DEFAULT: Self = Self(4 << 30);

    /// Constructs a `TreeMemoryLimit` from a byte count.
    pub const fn from_bytes(bytes: u64) -> Result<Self, MemoryLimitError> {
        if bytes < Self::MIN.0 {
            return Err(MemoryLimitError::TooSmall {
                requested: bytes,
                min: Self::MIN.0,
            });
        }
        if bytes > Self::MAX.0 {
            return Err(MemoryLimitError::TooLarge {
                requested: bytes,
                max: Self::MAX.0,
            });
        }

        Ok(Self(bytes))
    }

    /// Constructs a `TreeMemoryLimit` from mebibytes (`16 ..= 262_144`).
    pub const fn from_mib(mib: u64) -> Result<Self, MemoryLimitError> {
        match mib.checked_mul(1 << 20) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(MemoryLimitError::TooLarge {
                requested: u64::MAX,
                max: Self::MAX.0,
            }),
        }
    }

    /// Constructs a `TreeMemoryLimit` from gibibytes (`1 ..= 256`).
    pub const fn from_gib(gib: u64) -> Result<Self, MemoryLimitError> {
        match gib.checked_mul(1 << 30) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(MemoryLimitError::TooLarge {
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

impl Default for TreeMemoryLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<u64> for TreeMemoryLimit {
    type Error = MemoryLimitError;

    fn try_from(bytes: u64) -> Result<Self, Self::Error> {
        Self::from_bytes(bytes)
    }
}

impl fmt::Display for TreeMemoryLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_bytes(self.0, f)
    }
}

/// Checked memory limit for per-level proof storage (`1 MiB ..= 64 GiB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProofMemoryLimit(u64);

impl ProofMemoryLimit {
    /// Minimum proof memory limit (`1 MiB`).
    pub const MIN: Self = Self(1 << 20);
    /// Maximum proof memory limit (`64 GiB`).
    pub const MAX: Self = Self(64 << 30);
    /// Default proof memory limit (`64 MiB`).
    pub const DEFAULT: Self = Self(64 << 20);

    /// Constructs a `ProofMemoryLimit` from a byte count.
    pub const fn from_bytes(bytes: u64) -> Result<Self, MemoryLimitError> {
        if bytes < Self::MIN.0 {
            return Err(MemoryLimitError::TooSmall {
                requested: bytes,
                min: Self::MIN.0,
            });
        }
        if bytes > Self::MAX.0 {
            return Err(MemoryLimitError::TooLarge {
                requested: bytes,
                max: Self::MAX.0,
            });
        }

        Ok(Self(bytes))
    }

    /// Constructs a `ProofMemoryLimit` from mebibytes (`1 ..= 65_536`).
    pub const fn from_mib(mib: u64) -> Result<Self, MemoryLimitError> {
        match mib.checked_mul(1 << 20) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(MemoryLimitError::TooLarge {
                requested: u64::MAX,
                max: Self::MAX.0,
            }),
        }
    }

    /// Constructs a `ProofMemoryLimit` from gibibytes (`1 ..= 64`).
    pub const fn from_gib(gib: u64) -> Result<Self, MemoryLimitError> {
        match gib.checked_mul(1 << 30) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(MemoryLimitError::TooLarge {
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

impl Default for ProofMemoryLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<u64> for ProofMemoryLimit {
    type Error = MemoryLimitError;

    fn try_from(bytes: u64) -> Result<Self, Self::Error> {
        Self::from_bytes(bytes)
    }
}

impl fmt::Display for ProofMemoryLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_bytes(self.0, f)
    }
}

/// Error returned when constructing an invalid [`ToleranceRatio`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ToleranceError {
    /// Denominator was zero.
    #[error("tolerance denominator must be non-zero")]
    ZeroDenominator,
    /// Numerator exceeded denominator (ratio outside `[0, 1]`).
    #[error("tolerance ratio {numerator}/{denominator} exceeds 1")]
    ExceedsOne {
        /// Numerator that exceeded the denominator.
        numerator: u32,
        /// Denominator.
        denominator: u32,
    },
}

/// Checked exact rational tolerance in `[0, 1]` for [`crate::model::HoldRule::RelativeTolerance`].
///
/// Stored in lowest terms using 32-bit unsigned numerator and positive denominator (`u32::MAX` max)
/// so equivalent ratios such as `2 / 100` and `1 / 50` compare equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ToleranceRatio {
    numerator: u32,
    denominator: NonZeroU32,
}

impl ToleranceRatio {
    /// Exact zero tolerance (`0 / 1`).
    pub const ZERO: Self = Self {
        numerator: 0,
        denominator: NonZeroU32::MIN,
    };

    /// Constructs a checked ratio `numerator / denominator` in `[0, 1]`, reduced to lowest terms.
    pub const fn new(numerator: u32, denominator: u32) -> Result<Self, ToleranceError> {
        if denominator == 0 {
            return Err(ToleranceError::ZeroDenominator);
        }
        if numerator > denominator {
            return Err(ToleranceError::ExceedsOne {
                numerator,
                denominator,
            });
        }
        let g = gcd_u32_const(numerator, denominator);
        let red_num = numerator / g;
        let red_den = denominator / g;
        let Some(den) = NonZeroU32::new(red_den) else {
            return Err(ToleranceError::ZeroDenominator);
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

impl fmt::Display for ToleranceRatio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.numerator, self.denominator)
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

#[cfg(test)]
mod tests {
    use crate::options;

    #[test]
    fn work_ticks_new_returns_typed_range_errors() {
        assert_eq!(
            options::WorkTicks::new(0),
            Err(options::WorkTicksError::Zero)
        );
        assert_eq!(options::WorkTicks::new(1), Ok(options::WorkTicks::MIN));
        assert_eq!(
            options::WorkTicks::new(options::WorkTicks::MAX.get()),
            Ok(options::WorkTicks::MAX)
        );
        let over = options::WorkTicks::MAX.get() + 1;
        assert_eq!(
            options::WorkTicks::new(over),
            Err(options::WorkTicksError::TooLarge(over))
        );
        assert_eq!(
            options::WorkTicks::try_from(0),
            Err(options::WorkTicksError::Zero)
        );
        assert_eq!(
            options::WorkTicks::try_from(over),
            Err(options::WorkTicksError::TooLarge(over))
        );
    }
}
