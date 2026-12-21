//! Checked bounded scalar newtypes and quantized deterministic work budgets.

use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};

use milp_core::clock;

/// Checked per-mille fraction bounded to `0..=1_000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PerMille(u32);

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for PerMille {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = <u32 as serde::Deserialize<'de>>::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

impl PerMille {
    /// Zero per mille (`0`).
    pub const ZERO: Self = Self(0);
    /// Full scale (`1_000`).
    pub const ONE_THOUSAND: Self = Self(1_000);
    /// Minimum allowed value (`0`).
    pub const MIN: u32 = 0;
    /// Maximum allowed value (`1_000`).
    pub const MAX: u32 = 1_000;

    /// Constructs a checked per-mille fraction in `0..=1_000`.
    pub const fn new(value: u32) -> Result<Self, super::PolicyError> {
        if value > Self::MAX {
            return Err(super::PolicyError::PerMilleOutOfRange { value });
        }
        Ok(Self(value))
    }

    /// Clamping compile-time helper for valid per-mille defaults.
    #[must_use]
    pub const fn const_clamped(value: u32) -> Self {
        if value > Self::MAX {
            Self::ONE_THOUSAND
        } else {
            Self(value)
        }
    }

    /// Returns the underlying integer value in `0..=1_000`.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for PerMille {
    fn default() -> Self {
        Self(500)
    }
}

impl fmt::Display for PerMille {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}‰", self.0)
    }
}

/// Checked parts-per-million ratio bounded to `0..=1_000_000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RatioPpm(u32);

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for RatioPpm {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = <u32 as serde::Deserialize<'de>>::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

impl RatioPpm {
    /// Zero parts per million (`0`).
    pub const ZERO: Self = Self(0);
    /// Full scale (`1_000_000`).
    pub const ONE: Self = Self(1_000_000);
    /// Minimum allowed value (`0`).
    pub const MIN: u32 = 0;
    /// Maximum allowed value (`1_000_000`).
    pub const MAX: u32 = 1_000_000;

    /// Constructs a checked parts-per-million value in `0..=1_000_000`.
    pub const fn new(value: u32) -> Result<Self, super::PolicyError> {
        if value > Self::MAX {
            return Err(super::PolicyError::PpmOutOfRange { value });
        }
        Ok(Self(value))
    }

    /// Clamping compile-time helper for valid PPM defaults.
    #[must_use]
    pub const fn const_clamped(value: u32) -> Self {
        if value > Self::MAX {
            Self::ONE
        } else {
            Self(value)
        }
    }

    /// Returns the underlying integer value in `0..=1_000_000`.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for RatioPpm {
    fn default() -> Self {
        Self::ONE
    }
}

/// Strictly positive `u32` count backed by [`NonZeroU32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PositiveCount(NonZeroU32);

impl PositiveCount {
    /// Minimum valid positive count (`1`).
    pub const ONE: Self = Self(NonZeroU32::MIN);

    /// Constructs a [`PositiveCount`], failing when `value == 0`.
    pub const fn new(value: u32, field: &'static str) -> Result<Self, super::PolicyError> {
        match NonZeroU32::new(value) {
            Some(non_zero) => Ok(Self(non_zero)),
            None => Err(super::PolicyError::ZeroCount { field }),
        }
    }

    /// Clamping compile-time helper converting `0` to `1`.
    #[must_use]
    pub const fn const_new(value: u32) -> Self {
        match NonZeroU32::new(value) {
            Some(non_zero) => Self(non_zero),
            None => Self::ONE,
        }
    }

    /// Returns the underlying `u32` value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }

    /// Returns the value as `usize` on 32-bit and 64-bit targets.
    #[must_use]
    pub fn as_usize(self) -> usize {
        usize::try_from(self.0.get()).unwrap_or(usize::MAX)
    }
}

/// Strictly positive `u64` parameter backed by [`NonZeroU64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PositiveU64(NonZeroU64);

impl PositiveU64 {
    /// Minimum valid positive value (`1`).
    pub const ONE: Self = Self(NonZeroU64::MIN);

    /// Constructs a [`PositiveU64`], failing when `value == 0`.
    pub const fn new(value: u64, field: &'static str) -> Result<Self, super::PolicyError> {
        match NonZeroU64::new(value) {
            Some(non_zero) => Ok(Self(non_zero)),
            None => Err(super::PolicyError::ZeroCount { field }),
        }
    }

    /// Clamping compile-time helper converting `0` to `1`.
    #[must_use]
    pub const fn const_new(value: u64) -> Self {
        match NonZeroU64::new(value) {
            Some(non_zero) => Self(non_zero),
            None => Self::ONE,
        }
    }

    /// Returns the underlying `u64` value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

/// Bounded non-negative counter capped at `1_000_000_000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BoundCount(u32);

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for BoundCount {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = <u32 as serde::Deserialize<'de>>::deserialize(deserializer)?;
        Self::new(value, "bound_count").map_err(serde::de::Error::custom)
    }
}

impl BoundCount {
    /// Zero count (`0`).
    pub const ZERO: Self = Self(0);
    /// Maximum supported bound (`1_000_000_000`).
    pub const MAX: u32 = 1_000_000_000;

    /// Constructs a [`BoundCount`] within `0..=MAX`.
    pub const fn new(value: u32, field: &'static str) -> Result<Self, super::PolicyError> {
        if value > Self::MAX {
            return Err(super::PolicyError::CountOutOfRange {
                field,
                value,
                min: 0,
                max: Self::MAX,
            });
        }
        Ok(Self(value))
    }

    /// Clamping compile-time helper for defaults.
    #[must_use]
    pub const fn const_new(value: u32) -> Self {
        if value > Self::MAX {
            Self(Self::MAX)
        } else {
            Self(value)
        }
    }

    /// Returns the underlying `u32` value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Checked binary shift exponent bounded to `0..=30`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ShiftCap(u8);

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ShiftCap {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = <u8 as serde::Deserialize<'de>>::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

impl ShiftCap {
    /// Zero shift (`0`).
    pub const ZERO: Self = Self(0);
    /// Maximum allowed shift (`30`).
    pub const MAX: u8 = 30;

    /// Constructs a checked shift cap in `0..=30`.
    pub const fn new(value: u8) -> Result<Self, super::PolicyError> {
        if value > Self::MAX {
            return Err(super::PolicyError::ShiftOutOfRange {
                value,
                max: Self::MAX,
            });
        }
        Ok(Self(value))
    }

    /// Clamping compile-time helper for defaults.
    #[must_use]
    pub const fn const_clamped(value: u8) -> Self {
        if value > Self::MAX {
            Self(Self::MAX)
        } else {
            Self(value)
        }
    }

    /// Returns the underlying shift amount.
    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }
}

/// Checked worker concurrency count bounded to `1..=1024`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct WorkerCount(u16);

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for WorkerCount {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let count = <u16 as serde::Deserialize<'de>>::deserialize(deserializer)?;
        Self::new(count).map_err(serde::de::Error::custom)
    }
}

impl WorkerCount {
    /// Single worker execution (`1`).
    pub const ONE: Self = Self(1);
    /// Minimum allowed worker count (`1`).
    pub const MIN: u16 = 1;
    /// Maximum allowed worker count (`1_024`).
    pub const MAX: u16 = 1_024;

    /// Constructs a checked worker count in `1..=1024`.
    pub const fn new(count: u16) -> Result<Self, super::PolicyError> {
        if count < Self::MIN || count > Self::MAX {
            return Err(super::PolicyError::WorkerCountOutOfRange {
                count,
                max: Self::MAX,
            });
        }

        Ok(Self(count))
    }

    /// Clamping compile-time helper for logical worker defaults.
    #[must_use]
    pub const fn const_clamped(count: u16) -> Self {
        if count < Self::MIN {
            Self::ONE
        } else if count > Self::MAX {
            Self(Self::MAX)
        } else {
            Self(count)
        }
    }

    /// Returns the underlying worker count.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }
}

impl Default for WorkerCount {
    fn default() -> Self {
        Self::ONE
    }
}

/// Bounded tree storage soft memory limit in bytes (`16 MiB..=256 GiB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TreeMemoryBytes(u64);

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for TreeMemoryBytes {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let bytes = <u64 as serde::Deserialize<'de>>::deserialize(deserializer)?;
        Self::new(bytes).map_err(serde::de::Error::custom)
    }
}

impl TreeMemoryBytes {
    /// Minimum supported soft memory limit (`16 MiB`).
    pub const MIN: u64 = 16 * 1024 * 1024;
    /// Default soft memory limit (`4 GiB`).
    pub const DEFAULT_4_GIB: Self = Self(4 * 1024 * 1024 * 1024);
    /// Maximum supported soft memory limit (`256 GiB`).
    pub const MAX: u64 = 256 * 1024 * 1024 * 1024;

    /// Constructs a checked tree memory limit within `16 MiB..=256 GiB`.
    pub const fn new(bytes: u64) -> Result<Self, super::PolicyError> {
        if bytes < Self::MIN || bytes > Self::MAX {
            return Err(super::PolicyError::U64OutOfRange {
                field: "search.epoch.tree_memory_limit",
                value: bytes,
                min: Self::MIN,
                max: Self::MAX,
            });
        }

        Ok(Self(bytes))
    }

    /// Clamping compile-time helper for tree memory defaults.
    #[must_use]
    pub const fn const_clamped(bytes: u64) -> Self {
        if bytes < Self::MIN {
            Self(Self::MIN)
        } else if bytes > Self::MAX {
            Self(Self::MAX)
        } else {
            Self(bytes)
        }
    }

    /// Returns the limit in bytes.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Default for TreeMemoryBytes {
    fn default() -> Self {
        Self::DEFAULT_4_GIB
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum BudgetUnit {
    Ticks(u64),
    SubTicks(u64),
}

/// Quantized deterministic [`clock::DetClock`] work budget wrapper.
///
/// Preserves exact [`clock::QuantizedCap::from_ticks`] and
/// [`clock::QuantizedCap::from_sub_ticks`] quantization semantics while
/// providing `Ord`, `Hash`, and optional `serde` serialization.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DetBudget(BudgetUnit);

impl DetBudget {
    /// Zero work budget.
    pub const ZERO: Self = Self(BudgetUnit::SubTicks(0));

    /// Quantizes a whole-tick limit via [`clock::QuantizedCap::from_ticks`].
    #[must_use]
    pub const fn from_ticks(ticks: u64) -> Self {
        Self(BudgetUnit::Ticks(
            clock::QuantizedCap::from_ticks(ticks).ticks_floor(),
        ))
    }

    /// Quantizes a sub-tick limit via [`clock::QuantizedCap::from_sub_ticks`].
    #[must_use]
    pub const fn from_sub_ticks(sub_ticks: u64) -> Self {
        Self(BudgetUnit::SubTicks(
            clock::QuantizedCap::from_sub_ticks(sub_ticks).sub_ticks(),
        ))
    }

    /// Returns the quantized [`clock::QuantizedCap`].
    #[must_use]
    pub const fn as_cap(self) -> clock::QuantizedCap {
        match self.0 {
            BudgetUnit::Ticks(t) => clock::QuantizedCap::from_ticks(t),
            BudgetUnit::SubTicks(s) => clock::QuantizedCap::from_sub_ticks(s),
        }
    }

    /// Returns quantized sub-ticks.
    #[must_use]
    pub const fn sub_ticks(self) -> u64 {
        self.as_cap().sub_ticks()
    }

    /// Returns whole ticks rounded up.
    #[must_use]
    pub const fn ticks_ceil(self) -> u64 {
        self.as_cap().ticks_ceil()
    }
}

impl PartialEq for DetBudget {
    fn eq(&self, other: &Self) -> bool {
        self.sub_ticks() == other.sub_ticks()
    }
}

impl Eq for DetBudget {}

impl PartialOrd for DetBudget {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DetBudget {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.sub_ticks().cmp(&other.sub_ticks())
    }
}

impl std::hash::Hash for DetBudget {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.sub_ticks().hash(state);
    }
}
