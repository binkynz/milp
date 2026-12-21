//! Checked numeric limits, composable [`Limits`], hold tolerances, and deterministic [`Seed`].

use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};
use std::time::Duration;

use milp_core::clock;
use milp_exact::integer;

use crate::exact;
use crate::options;

const MAX_WORK_UNITS: u64 = (i64::MAX as u64) >> clock::DetClock::WORK_UNIT_SHIFT;
const BYTES_PER_MIB: u64 = 1024 * 1024;
const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;

/// Checked positive deterministic work-unit cap (`1 ..= WorkUnits::MAX`), where `1` work unit
/// equals `1,024` solver sub-ticks (`1,024` work units equal `1` coarse work tick).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkUnits(NonZeroU64);

impl WorkUnits {
    /// Minimum work budget (`1`).
    pub const MIN: Self = Self(NonZeroU64::MIN);
    /// Maximum work budget (`i64::MAX >> 10`, guaranteeing `units * 1_024 <= i64::MAX` sub-ticks).
    pub const MAX: Self = match NonZeroU64::new(MAX_WORK_UNITS) {
        Some(v) => Self(v),
        None => panic!("WorkUnits::MAX is non-zero"),
    };

    /// Constructs checked [`WorkUnits`] within `MIN..=MAX`.
    pub const fn new(units: u64) -> Result<Self, options::OptionsError> {
        match Self::const_new(units) {
            Some(v) => Ok(v),
            None => Err(options::OptionsError::InvalidWorkUnits(units)),
        }
    }

    pub(crate) const fn const_new(units: u64) -> Option<Self> {
        if units > MAX_WORK_UNITS {
            return None;
        }
        match NonZeroU64::new(units) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Returns the raw work-unit count.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl TryFrom<u64> for WorkUnits {
    type Error = options::OptionsError;

    fn try_from(value: u64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl fmt::Display for WorkUnits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} units", self.get())
    }
}

/// Checked wall-clock safety-net time limit (`1 ms ..= 24 h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TimeLimit(Duration);

impl TimeLimit {
    /// Minimum allowed time limit (`1 ms`).
    pub const MIN: Duration = Duration::from_millis(1);
    /// Maximum allowed time limit (`24 hours`).
    pub const MAX: Duration = Duration::from_secs(24 * 60 * 60);

    /// Constructs a checked [`TimeLimit`] within `MIN..=MAX`.
    pub const fn new(duration: Duration) -> Result<Self, options::OptionsError> {
        match Self::const_new(duration) {
            Some(tl) => Ok(tl),
            None => Err(options::OptionsError::InvalidTimeLimit(duration)),
        }
    }

    pub(crate) const fn const_new(duration: Duration) -> Option<Self> {
        let nanos = duration.as_nanos();
        if nanos < Self::MIN.as_nanos() || nanos > Self::MAX.as_nanos() {
            return None;
        }

        Some(Self(duration))
    }

    /// Constructs a [`TimeLimit`] from milliseconds.
    pub const fn from_millis(ms: u64) -> Result<Self, options::OptionsError> {
        Self::new(Duration::from_millis(ms))
    }

    pub(crate) const fn const_from_millis(ms: u64) -> Option<Self> {
        Self::const_new(Duration::from_millis(ms))
    }

    /// Constructs a [`TimeLimit`] from whole seconds.
    pub const fn from_secs(secs: u64) -> Result<Self, options::OptionsError> {
        Self::new(Duration::from_secs(secs))
    }

    pub(crate) const fn const_from_secs(secs: u64) -> Option<Self> {
        Self::const_new(Duration::from_secs(secs))
    }

    /// Returns the validated [`Duration`].
    #[must_use]
    pub const fn as_duration(self) -> Duration {
        self.0
    }
}

/// Checked byte limit used for branch-and-bound tree memory and proof buffer caps
/// (`1 MiB ..= 256 GiB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteLimit(u64);

impl ByteLimit {
    /// Minimum allowed byte limit (`1 MiB`).
    pub const MIN: u64 = BYTES_PER_MIB;
    /// Maximum allowed byte limit (`256 GiB`).
    pub const MAX: u64 = 256 * BYTES_PER_GIB;
    /// Default soft branch-and-bound tree memory limit (`4 GiB`).
    pub const DEFAULT_TREE: Self = Self(4 * BYTES_PER_GIB);
    /// Default per-level proof buffer limit (`256 MiB`).
    pub const DEFAULT_PROOF: Self = Self(256 * BYTES_PER_MIB);

    /// Validates `bytes` within `MIN..=MAX`.
    pub const fn from_bytes(bytes: u64) -> Result<Self, options::OptionsError> {
        match Self::const_from_bytes(bytes) {
            Some(v) => Ok(v),
            None => Err(options::OptionsError::InvalidMemoryLimit {
                requested: bytes,
                min: Self::MIN,
                max: Self::MAX,
            }),
        }
    }

    pub(crate) const fn const_from_bytes(bytes: u64) -> Option<Self> {
        if bytes < Self::MIN || bytes > Self::MAX {
            return None;
        }

        Some(Self(bytes))
    }

    /// Constructs from mebibytes (`1..=262_144`).
    pub const fn from_mib(mib: u64) -> Result<Self, options::OptionsError> {
        match mib.checked_mul(BYTES_PER_MIB) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(options::OptionsError::InvalidMemoryLimit {
                requested: u64::MAX,
                min: Self::MIN,
                max: Self::MAX,
            }),
        }
    }

    pub(crate) const fn const_from_mib(mib: u64) -> Option<Self> {
        match mib.checked_mul(BYTES_PER_MIB) {
            Some(bytes) => Self::const_from_bytes(bytes),
            None => None,
        }
    }

    /// Constructs from gibibytes (`1..=256`).
    pub const fn from_gib(gib: u64) -> Result<Self, options::OptionsError> {
        match gib.checked_mul(BYTES_PER_GIB) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(options::OptionsError::InvalidMemoryLimit {
                requested: u64::MAX,
                min: Self::MIN,
                max: Self::MAX,
            }),
        }
    }

    pub(crate) const fn const_from_gib(gib: u64) -> Option<Self> {
        match gib.checked_mul(BYTES_PER_GIB) {
            Some(bytes) => Self::const_from_bytes(bytes),
            None => None,
        }
    }

    /// Returns the memory limit in bytes.
    #[must_use]
    pub const fn as_bytes(self) -> u64 {
        self.0
    }
}

impl Default for ByteLimit {
    fn default() -> Self {
        Self::DEFAULT_TREE
    }
}

/// Alias for branch-and-bound tree memory [`ByteLimit`].
pub type TreeMemoryLimit = ByteLimit;

/// Alias for proof buffer [`ByteLimit`].
pub type ProofMemoryLimit = ByteLimit;

/// Composable deterministic and wall-clock resource limits applied to a solve or priority level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Limits {
    /// Optional deterministic work-unit limit (`1` work unit = `1,024` sub-ticks).
    pub work: Option<WorkUnits>,
    /// Optional branch-and-bound node limit.
    pub nodes: Option<NonZeroU64>,
    /// Optional accepted incumbent solution limit.
    pub solutions: Option<NonZeroU32>,
    /// Optional wall-clock safety-net time limit.
    pub time: Option<TimeLimit>,
    /// Soft branch-and-bound tree memory limit.
    pub tree_memory: ByteLimit,
}

impl Limits {
    /// Creates unlimited resource caps with [`ByteLimit::DEFAULT_TREE`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            work: None,
            nodes: None,
            solutions: None,
            time: None,
            tree_memory: ByteLimit::DEFAULT_TREE,
        }
    }

    /// Creates limits with only a deterministic work-unit cap.
    #[must_use]
    pub const fn work(units: WorkUnits) -> Self {
        Self::new().with_work(units)
    }

    /// Creates limits with only a branch-and-bound node cap.
    #[must_use]
    pub const fn nodes(nodes: NonZeroU64) -> Self {
        Self::new().with_nodes(nodes)
    }

    /// Creates limits with only an incumbent solution cap.
    #[must_use]
    pub const fn solutions(solutions: NonZeroU32) -> Self {
        Self::new().with_solutions(solutions)
    }

    /// Creates limits with only a wall-clock safety-net time limit.
    #[must_use]
    pub const fn time(limit: TimeLimit) -> Self {
        Self::new().with_time(limit)
    }

    /// Sets the deterministic [`WorkUnits`] cap.
    #[must_use]
    pub const fn with_work(mut self, units: WorkUnits) -> Self {
        self.work = Some(units);
        self
    }

    /// Sets the branch-and-bound node cap.
    #[must_use]
    pub const fn with_nodes(mut self, nodes: NonZeroU64) -> Self {
        self.nodes = Some(nodes);
        self
    }

    /// Sets the incumbent solution cap.
    #[must_use]
    pub const fn with_solutions(mut self, solutions: NonZeroU32) -> Self {
        self.solutions = Some(solutions);
        self
    }

    /// Sets the wall-clock safety-net [`TimeLimit`].
    #[must_use]
    pub const fn with_time(mut self, limit: TimeLimit) -> Self {
        self.time = Some(limit);
        self
    }

    /// Sets the soft branch-and-bound tree memory [`ByteLimit`].
    #[must_use]
    pub const fn with_tree_memory(mut self, limit: ByteLimit) -> Self {
        self.tree_memory = limit;
        self
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self::new()
    }
}

/// Checked rational hold tolerance ratio in `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ToleranceRatio {
    numerator: u32,
    denominator: NonZeroU32,
}

impl ToleranceRatio {
    /// Zero relative tolerance (`0/1`).
    pub const ZERO: Self = Self {
        numerator: 0,
        denominator: NonZeroU32::MIN,
    };

    /// Constructs a checked ratio `numerator / denominator` with `denominator > 0` and
    /// `numerator <= denominator`.
    pub const fn new(numerator: u32, denominator: u32) -> Result<Self, options::OptionsError> {
        if denominator == 0 {
            return Err(options::OptionsError::InvalidTolerance {
                reason: "tolerance ratio denominator cannot be zero",
            });
        }
        if numerator > denominator {
            return Err(options::OptionsError::InvalidTolerance {
                reason: "tolerance ratio numerator exceeds denominator (> 1)",
            });
        }
        match Self::const_new(numerator, denominator) {
            Some(r) => Ok(r),
            None => Err(options::OptionsError::InvalidTolerance {
                reason: "invalid tolerance ratio",
            }),
        }
    }

    pub(crate) const fn const_new(numerator: u32, denominator: u32) -> Option<Self> {
        let Some(den) = NonZeroU32::new(denominator) else {
            return None;
        };
        if numerator > denominator {
            return None;
        }
        let raw_g = integer::gcd_u32(numerator, den.get());
        let g = if raw_g == 0 { 1 } else { raw_g };
        let reduced_den = match NonZeroU32::new(den.get() / g) {
            Some(v) => v,
            None => den,
        };

        Some(Self {
            numerator: numerator / g,
            denominator: reduced_den,
        })
    }

    /// Returns the reduced numerator.
    #[must_use]
    pub const fn numerator(self) -> u32 {
        self.numerator
    }

    /// Returns the reduced non-zero denominator.
    #[must_use]
    pub const fn denominator(self) -> NonZeroU32 {
        self.denominator
    }
}

impl Default for ToleranceRatio {
    fn default() -> Self {
        Self::ZERO
    }
}

/// Checked non-negative exact rational hold tolerance.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AbsoluteTolerance(exact::Rational);

impl AbsoluteTolerance {
    /// Zero absolute tolerance (`0`).
    pub const ZERO: Self = Self(exact::Rational::ZERO);

    /// Validates a non-negative rational tolerance amount.
    pub fn new(value: exact::Rational) -> Result<Self, options::OptionsError> {
        if value.is_negative() {
            return Err(options::OptionsError::InvalidTolerance {
                reason: "absolute hold tolerance cannot be negative",
            });
        }

        Ok(Self(value))
    }

    /// Validates a non-negative [`exact::Decimal`] tolerance amount.
    pub fn from_decimal(value: &exact::Decimal) -> Result<Self, options::OptionsError> {
        Self::new(value.to_rational())
    }

    /// Returns a reference to the underlying non-negative [`exact::Rational`].
    #[must_use]
    pub const fn value(&self) -> &exact::Rational {
        &self.0
    }
}

/// Deterministic PRNG seed controlling reproducible tie perturbation and search diversification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Seed(u64);

impl Seed {
    /// Canonical default zero seed (`0`).
    pub const ZERO: Self = Self(0);

    /// Wraps a raw 64-bit deterministic seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Returns the raw 64-bit seed value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl From<u64> for Seed {
    fn from(value: u64) -> Self {
        Self::new(value)
    }
}
