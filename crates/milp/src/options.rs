//! Solver options, checked budgets/limits/tolerances, execution parallelism, per-level overrides,
//! certified proof settings, compile-time literal macros, and pure policy derivation.

#![deny(dead_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};
use std::time::Duration;

use thiserror::Error;

use milp_core::{clock, problem};
use milp_mip::policy as mip_policy;
use milp_simplex::policy as simplex_policy;

use crate::{exact, exec, model};

#[doc(inline)]
pub use crate::{proof_memory, time_limit, tolerance_ratio, tree_memory, work_units};

/// Errors returned when validating numeric limits or option combinations.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum OptionsError {
    /// Work-unit budget was zero or exceeded `WorkUnits::MAX`.
    #[error("work units {0} must lie in valid range")]
    InvalidWorkUnits(u64),
    /// Wall-clock duration fell outside `1 ms ..= 24 h`.
    #[error("time limit {0:?} must lie in 1 ms ..= 24 h")]
    InvalidTimeLimit(Duration),
    /// Tree or proof memory limit fell outside allowed byte bounds.
    #[error("memory limit {requested} bytes lies outside supported range {min}..={max}")]
    InvalidMemoryLimit {
        /// Requested bytes.
        requested: u64,
        /// Inclusive minimum bytes.
        min: u64,
        /// Inclusive maximum bytes.
        max: u64,
    },
    /// Hold tolerance ratio denominator was zero or ratio exceeded `1`.
    #[error("invalid tolerance: {reason}")]
    InvalidTolerance {
        /// Diagnostic message.
        reason: &'static str,
    },
    /// Derived engine policy failed internal consistency validation.
    #[error("derived solver policy rejected: {detail}")]
    InvalidPolicy {
        /// Diagnostic message.
        detail: String,
    },
}

const MAX_WORK_UNITS: u64 = (i64::MAX as u64) >> clock::DetClock::WORK_UNIT_SHIFT;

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
    pub const fn new(units: u64) -> Result<Self, OptionsError> {
        match Self::const_new(units) {
            Some(v) => Ok(v),
            None => Err(OptionsError::InvalidWorkUnits(units)),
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
    type Error = OptionsError;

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
    pub const fn new(duration: Duration) -> Result<Self, OptionsError> {
        match Self::const_new(duration) {
            Some(tl) => Ok(tl),
            None => Err(OptionsError::InvalidTimeLimit(duration)),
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
    pub const fn from_millis(ms: u64) -> Result<Self, OptionsError> {
        Self::new(Duration::from_millis(ms))
    }

    pub(crate) const fn const_from_millis(ms: u64) -> Option<Self> {
        Self::const_new(Duration::from_millis(ms))
    }

    /// Constructs a [`TimeLimit`] from whole seconds.
    pub const fn from_secs(secs: u64) -> Result<Self, OptionsError> {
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

/// Checked soft memory limit for branch-and-bound tree node storage (`16 MiB ..= 256 GiB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TreeMemoryLimit(u64);

impl TreeMemoryLimit {
    /// Minimum allowed tree memory (`16 MiB`).
    pub const MIN: u64 = 16 * 1024 * 1024;
    /// Maximum allowed tree memory (`256 GiB`).
    pub const MAX: u64 = 256 * 1024 * 1024 * 1024;
    /// Default tree memory limit (`4 GiB`).
    pub const DEFAULT: Self = Self(4 * 1024 * 1024 * 1024);

    /// Validates `bytes` within `MIN..=MAX`.
    pub const fn from_bytes(bytes: u64) -> Result<Self, OptionsError> {
        match Self::const_from_bytes(bytes) {
            Some(v) => Ok(v),
            None => Err(OptionsError::InvalidMemoryLimit {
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

    /// Constructs from mebibytes (`16..=262_144`).
    pub const fn from_mib(mib: u64) -> Result<Self, OptionsError> {
        match mib.checked_mul(1024 * 1024) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(OptionsError::InvalidMemoryLimit {
                requested: u64::MAX,
                min: Self::MIN,
                max: Self::MAX,
            }),
        }
    }

    pub(crate) const fn const_from_mib(mib: u64) -> Option<Self> {
        match mib.checked_mul(1024 * 1024) {
            Some(bytes) => Self::const_from_bytes(bytes),
            None => None,
        }
    }

    /// Constructs from gibibytes (`1..=256`).
    pub const fn from_gib(gib: u64) -> Result<Self, OptionsError> {
        match gib.checked_mul(1024 * 1024 * 1024) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(OptionsError::InvalidMemoryLimit {
                requested: u64::MAX,
                min: Self::MIN,
                max: Self::MAX,
            }),
        }
    }

    pub(crate) const fn const_from_gib(gib: u64) -> Option<Self> {
        match gib.checked_mul(1024 * 1024 * 1024) {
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

impl Default for TreeMemoryLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Checked per-level proof buffer cap for certified solves (`1 MiB ..= 64 GiB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProofMemoryLimit(u64);

impl ProofMemoryLimit {
    /// Minimum proof buffer limit (`1 MiB`).
    pub const MIN: u64 = 1024 * 1024;
    /// Maximum proof buffer limit (`64 GiB`).
    pub const MAX: u64 = 64 * 1024 * 1024 * 1024;
    /// Default proof buffer limit (`256 MiB`).
    pub const DEFAULT: Self = Self(256 * 1024 * 1024);

    /// Validates `bytes` within `MIN..=MAX`.
    pub const fn from_bytes(bytes: u64) -> Result<Self, OptionsError> {
        match Self::const_from_bytes(bytes) {
            Some(v) => Ok(v),
            None => Err(OptionsError::InvalidMemoryLimit {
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

    /// Constructs from mebibytes (`1..=65_536`).
    pub const fn from_mib(mib: u64) -> Result<Self, OptionsError> {
        match mib.checked_mul(1024 * 1024) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(OptionsError::InvalidMemoryLimit {
                requested: u64::MAX,
                min: Self::MIN,
                max: Self::MAX,
            }),
        }
    }

    pub(crate) const fn const_from_mib(mib: u64) -> Option<Self> {
        match mib.checked_mul(1024 * 1024) {
            Some(bytes) => Self::const_from_bytes(bytes),
            None => None,
        }
    }

    /// Constructs from gibibytes (`1..=64`).
    pub const fn from_gib(gib: u64) -> Result<Self, OptionsError> {
        match gib.checked_mul(1024 * 1024 * 1024) {
            Some(bytes) => Self::from_bytes(bytes),
            None => Err(OptionsError::InvalidMemoryLimit {
                requested: u64::MAX,
                min: Self::MIN,
                max: Self::MAX,
            }),
        }
    }

    pub(crate) const fn const_from_gib(gib: u64) -> Option<Self> {
        match gib.checked_mul(1024 * 1024 * 1024) {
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

impl Default for ProofMemoryLimit {
    fn default() -> Self {
        Self::DEFAULT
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
    pub const fn new(numerator: u32, denominator: u32) -> Result<Self, OptionsError> {
        if denominator == 0 {
            return Err(OptionsError::InvalidTolerance {
                reason: "tolerance ratio denominator cannot be zero",
            });
        }
        if numerator > denominator {
            return Err(OptionsError::InvalidTolerance {
                reason: "tolerance ratio numerator exceeds denominator (> 1)",
            });
        }
        match Self::const_new(numerator, denominator) {
            Some(r) => Ok(r),
            None => Err(OptionsError::InvalidTolerance {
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
        let g = gcd_u32(numerator, den.get());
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
    pub fn new(value: exact::Rational) -> Result<Self, OptionsError> {
        if value.is_negative() {
            return Err(OptionsError::InvalidTolerance {
                reason: "absolute hold tolerance cannot be negative",
            });
        }

        Ok(Self(value))
    }

    /// Validates a non-negative [`exact::Decimal`] tolerance amount.
    pub fn from_decimal(value: &exact::Decimal) -> Result<Self, OptionsError> {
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

/// Deterministic termination budget applied to a solve or individual priority level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Budget {
    /// Solve without a deterministic work, node, or solution cap (default).
    #[default]
    Unlimited,
    /// Stop deterministically once cumulative solver work reaches `WorkUnits`
    /// (`1` work unit = `1,024` sub-ticks).
    Work(WorkUnits),
    /// Stop after exploring at most `NonZeroU64` branch-and-bound nodes.
    Nodes(NonZeroU64),
    /// Stop after accepting at most `NonZeroU32` incumbent solutions.
    Solutions(NonZeroU32),
}

/// Primal presolve intensity setting.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Presolve {
    /// Disable presolve reductions.
    Off,
    /// Run balanced multi-phase presolve reductions (default).
    #[default]
    Enabled,
}

/// Cutting-plane generation intensity setting.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Cuts {
    /// Disable cutting-plane separation.
    Off,
    /// Conservative cut filtering and pass limits.
    Conservative,
    /// Balanced canonical cut separation (default).
    #[default]
    Standard,
    /// Aggressive root and tree separation.
    Aggressive,
}

/// Primal heuristic pipeline intensity setting.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Heuristics {
    /// Disable all primal heuristics (pure exact branch-and-cut).
    Off,
    /// Lightweight rounding and diving heuristics only.
    Light,
    /// Balanced calibrated heuristic suite and ROI ledger (default).
    #[default]
    Standard,
    /// Aggressive heuristic intensification and polishing.
    Aggressive,
}

/// High-level search effort regime mapping onto presolve, cuts, symmetry, branching, and
/// heuristics.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Effort {
    /// Light presolve and conservative cuts for fast exploratory runs.
    Fast,
    /// Calibrated balanced search effort (default).
    #[default]
    Standard,
    /// Aggressive presolve, cuts, strong-branching probes, and heuristics.
    Thorough,
    /// Pure exact branch-and-cut with all primal heuristics disabled.
    SearchOnly,
    /// Minimal simplex-only relaxation effort (no presolve, cuts, symmetry, or heuristics).
    Minimal,
    /// Explicit custom combination of presolve, cuts, and heuristic regimes.
    Custom {
        /// Primal presolve setting.
        presolve: Presolve,
        /// Cutting-plane intensity.
        cuts: Cuts,
        /// Primal heuristic intensity.
        heuristics: Heuristics,
    },
}

impl Effort {
    /// Constructs [`Effort::Custom`] with explicit component settings.
    #[must_use]
    pub const fn custom(presolve: Presolve, cuts: Cuts, heuristics: Heuristics) -> Self {
        Self::Custom {
            presolve,
            cuts,
            heuristics,
        }
    }
}

/// Worker execution topology controlling single- or multi-worker determinism.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum Parallelism {
    /// Single-threaded inline execution on the caller's thread (default).
    #[default]
    Sequential,
    /// Dedicated scoped worker threads (`workers >= 1`).
    Workers(exec::WorkerCount),
    /// Reuse a caller-owned bounded [`exec::ThreadPool`].
    Pool {
        /// Persistent thread pool handle.
        pool: exec::ThreadPool,
        /// Logical workers scheduled per synchronization epoch.
        workers: exec::WorkerCount,
    },
}

impl Parallelism {
    /// Single-threaded sequential execution.
    #[must_use]
    pub const fn sequential() -> Self {
        Self::Sequential
    }

    /// Dedicated multi-worker execution with `workers` logical workers.
    #[must_use]
    pub const fn workers(workers: exec::WorkerCount) -> Self {
        Self::Workers(workers)
    }

    /// Shared pool execution on `pool` with `workers` logical workers per epoch.
    #[must_use]
    pub const fn pool(pool: exec::ThreadPool, workers: exec::WorkerCount) -> Self {
        Self::Pool { pool, workers }
    }

    /// Converts an [`exec::Execution`] directly into [`Parallelism`].
    #[must_use]
    pub fn from_execution(execution: &exec::Execution) -> Self {
        match execution {
            exec::Execution::Inline => Self::Sequential,
            exec::Execution::Dedicated(w) => Self::Workers(*w),
            exec::Execution::Pool { pool, workers } => Self::Pool {
                pool: pool.clone(),
                workers: *workers,
            },
        }
    }

    /// Returns the logical worker count configured by this mode.
    #[must_use]
    pub const fn worker_count(&self) -> exec::WorkerCount {
        match self {
            Self::Sequential => exec::WorkerCount::ONE,
            Self::Workers(w) | Self::Pool { workers: w, .. } => *w,
        }
    }

    /// Lowers this parallelism mode into an [`exec::Execution`].
    #[must_use]
    pub fn to_execution(&self) -> exec::Execution {
        match self {
            Self::Sequential => exec::Execution::Inline,
            Self::Workers(w) => exec::Execution::Dedicated(*w),
            Self::Pool { pool, workers } => exec::Execution::Pool {
                pool: pool.clone(),
                workers: *workers,
            },
        }
    }
}

/// Lexicographic progression rule when an earlier objective level ends unsettled (without proving
/// optimality or infeasibility).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UnsettledPolicy {
    /// Halt remaining lower-priority levels immediately to preserve exact held guarantees (default).
    #[default]
    Stop,
    /// Drop remaining held bounds after an unsettled level so lower levels can continue and report
    /// downgraded non-exact status.
    DropHold,
}

/// Per-level option overrides indexed by [`model::LevelId`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LevelOptions {
    /// Optional deterministic budget override for this priority level.
    pub budget: Option<Budget>,
    /// Optional search effort override.
    pub effort: Option<Effort>,
    /// Lexicographic unsettled progression policy associated with this level.
    pub unsettled: UnsettledPolicy,
}

impl LevelOptions {
    /// Creates default per-level overrides (`budget = None`, `effort = None`, `Stop`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the level-specific deterministic [`Budget`].
    #[must_use]
    pub const fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Sets the level-specific [`Effort`].
    #[must_use]
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = Some(effort);
        self
    }

    /// Sets the [`UnsettledPolicy`] rule for this level.
    #[must_use]
    pub const fn with_unsettled(mut self, unsettled: UnsettledPolicy) -> Self {
        self.unsettled = unsettled;
        self
    }
}

/// Minimal user-intent configuration for solving models via [`model::BuiltModel::solve`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Global deterministic budget across the solve.
    pub budget: Budget,
    /// Search intensification preset.
    pub effort: Effort,
    /// Execution parallelism topology.
    pub parallelism: Parallelism,
    /// Deterministic PRNG seed.
    pub seed: Seed,
    /// Global unsettled policy across lexicographic levels.
    pub unsettled: UnsettledPolicy,
    /// Optional wall-clock safety net.
    pub time_limit: Option<TimeLimit>,
    /// Soft branch-and-bound tree memory cap.
    pub tree_memory: TreeMemoryLimit,
    /// Optional per-level option overrides keyed by [`model::LevelId`].
    pub level_overrides: BTreeMap<model::LevelId, LevelOptions>,
    /// Optional cooperative cancellation signal.
    pub cancel: Option<exec::CancelToken>,
}

impl Options {
    /// Creates default calibrated solver options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Preset running pure exact branch-and-cut with all primal heuristics disabled.
    #[must_use]
    pub fn search_only() -> Self {
        Self::default().with_effort(Effort::SearchOnly)
    }

    /// Sets the deterministic [`Budget`].
    #[must_use]
    pub const fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Sets the [`Effort`] preset or custom configuration.
    #[must_use]
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Sets execution [`Parallelism`] (`Sequential`, `Workers`, or `Pool`).
    #[must_use]
    pub fn with_parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;
        self
    }

    /// Convenience setter converting an [`exec::Execution`] into [`Parallelism`].
    #[must_use]
    pub fn with_execution(mut self, execution: &exec::Execution) -> Self {
        self.parallelism = Parallelism::from_execution(execution);
        self
    }

    /// Sets the deterministic [`Seed`].
    #[must_use]
    pub fn with_seed(mut self, seed: impl Into<Seed>) -> Self {
        self.seed = seed.into();
        self
    }

    /// Sets the [`UnsettledPolicy`] for lexicographic levels.
    #[must_use]
    pub const fn with_unsettled(mut self, unsettled: UnsettledPolicy) -> Self {
        self.unsettled = unsettled;
        self
    }

    /// Attaches a wall-clock safety-net [`TimeLimit`].
    #[must_use]
    pub const fn with_time_limit(mut self, limit: TimeLimit) -> Self {
        self.time_limit = Some(limit);
        self
    }

    /// Sets the branch-and-bound [`TreeMemoryLimit`].
    #[must_use]
    pub const fn with_tree_memory(mut self, limit: TreeMemoryLimit) -> Self {
        self.tree_memory = limit;
        self
    }

    /// Attaches a [`LevelOptions`] override for `level`.
    #[must_use]
    pub fn with_level_override(mut self, level: model::LevelId, opts: LevelOptions) -> Self {
        self.level_overrides.insert(level, opts);
        self
    }

    /// Attaches a cooperative [`exec::CancelToken`].
    #[must_use]
    pub fn with_cancel(mut self, token: exec::CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }
}

/// Configuration for certified proof-checked solves via [`model::BuiltModel::solve_certified`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct CertifiedOptions {
    /// Maximum per-level proof buffer size retained in bytes.
    pub proof_memory: ProofMemoryLimit,
    /// Soft branch-and-bound tree memory cap.
    pub tree_memory: TreeMemoryLimit,
    /// Deterministic termination budget.
    pub budget: Budget,
    /// Optional wall-clock safety net.
    pub time_limit: Option<TimeLimit>,
    /// Execution parallelism topology.
    pub parallelism: Parallelism,
    /// Deterministic PRNG seed.
    pub seed: Seed,
    /// Lexicographic progression policy on unsettled levels.
    pub unsettled: UnsettledPolicy,
    /// Optional cooperative cancellation signal.
    pub cancel: Option<exec::CancelToken>,
}

impl CertifiedOptions {
    /// Creates default certified solver settings (`ProofMemoryLimit::DEFAULT`,
    /// `TreeMemoryLimit::DEFAULT`, `Budget::Unlimited`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the per-level [`ProofMemoryLimit`].
    #[must_use]
    pub const fn with_proof_memory(mut self, limit: ProofMemoryLimit) -> Self {
        self.proof_memory = limit;
        self
    }

    /// Sets the branch-and-bound [`TreeMemoryLimit`].
    #[must_use]
    pub const fn with_tree_memory(mut self, limit: TreeMemoryLimit) -> Self {
        self.tree_memory = limit;
        self
    }

    /// Sets the deterministic [`Budget`].
    #[must_use]
    pub const fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Attaches a wall-clock safety-net [`TimeLimit`].
    #[must_use]
    pub const fn with_time_limit(mut self, limit: TimeLimit) -> Self {
        self.time_limit = Some(limit);
        self
    }

    /// Sets execution [`Parallelism`].
    #[must_use]
    pub fn with_parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;
        self
    }

    /// Sets the deterministic [`Seed`].
    #[must_use]
    pub fn with_seed(mut self, seed: impl Into<Seed>) -> Self {
        self.seed = seed.into();
        self
    }

    /// Sets the [`UnsettledPolicy`] rule.
    #[must_use]
    pub const fn with_unsettled(mut self, unsettled: UnsettledPolicy) -> Self {
        self.unsettled = unsettled;
        self
    }

    /// Attaches a cooperative [`exec::CancelToken`].
    #[must_use]
    pub fn with_cancel(mut self, token: exec::CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }
}

/// Complete low-level policies derived purely from user [`Options`] / [`CertifiedOptions`].
#[derive(Clone, Debug)]
pub(crate) struct DerivedPolicies {
    pub(crate) mip: mip_policy::MipPolicy,
    pub(crate) simplex: simplex_policy::SimplexPolicy,
    pub(crate) level_policies: Vec<(problem::objective::LevelId, mip_policy::MipPolicy)>,
}

struct MipDerivationParams<'a> {
    budget: Budget,
    tree_memory: TreeMemoryLimit,
    parallelism: &'a Parallelism,
    seed: Seed,
    unsettled: UnsettledPolicy,
    effort: Effort,
    cert_requested: bool,
}

fn build_mip_policy(
    params: &MipDerivationParams<'_>,
    level_budget: Option<Budget>,
) -> Result<mip_policy::MipPolicy, OptionsError> {
    let mut mip = mip_policy::MipPolicy::default();
    apply_effort(&mut mip, params.effort);
    apply_budget(&mut mip, params.budget, level_budget);

    mip.execution.seed = params.seed.get();
    mip.execution.workers = mip_policy::WorkerCount::new(params.parallelism.worker_count().get())
        .map_err(|e| OptionsError::InvalidPolicy {
        detail: e.to_string(),
    })?;
    mip.search.epoch.tree_memory_limit =
        mip_policy::TreeMemoryBytes::new(params.tree_memory.as_bytes()).map_err(|e| {
            OptionsError::InvalidPolicy {
                detail: e.to_string(),
            }
        })?;
    mip.search.lex_hold.unsettled_exact = match params.unsettled {
        UnsettledPolicy::Stop => mip_policy::UnsettledExactMode::Stop,
        UnsettledPolicy::DropHold => mip_policy::UnsettledExactMode::DropHold,
    };

    if params.cert_requested {
        mip.cert.mode = if cfg!(feature = "vipr") {
            mip_policy::CertifiedMode::Vipr
        } else {
            mip_policy::CertifiedMode::Checked
        };
        mip.cert.verify_closed_leaves = mip_policy::Switch::On;
        mip.cert.verify_incumbents = mip_policy::Switch::On;
        mip.cert.farkas_conflict_proofs = mip_policy::Switch::On;
        mip.lp_bridge.bound_evaluation = mip_policy::BoundEvalMode::Each;
        if cfg!(feature = "vipr") {
            mip.kernel.conflict_clauses = mip_policy::Switch::Off;
            mip.presolve.enabled = mip_policy::Switch::Off;
            mip.cuts.enabled = mip_policy::Switch::Off;
            mip.symmetry.enabled = mip_policy::Switch::Off;
        }
    }

    mip.validate().map_err(|e| OptionsError::InvalidPolicy {
        detail: e.to_string(),
    })?;

    Ok(mip)
}

/// Maps public user-intent [`Options`] (and optional [`CertifiedOptions`]) in one pure function
/// onto validated exhaustive [`mip_policy::MipPolicy`], per-level policy overrides, and
/// [`simplex_policy::SimplexPolicy`].
pub(crate) fn derive_policies(
    options: &Options,
    certified: Option<&CertifiedOptions>,
) -> Result<DerivedPolicies, OptionsError> {
    let (base_params, seed, has_certified) = match certified {
        Some(cert) => {
            let _ = cert.time_limit;
            (
                MipDerivationParams {
                    budget: cert.budget,
                    tree_memory: cert.tree_memory,
                    parallelism: &cert.parallelism,
                    seed: cert.seed,
                    unsettled: cert.unsettled,
                    effort: Effort::Standard,
                    cert_requested: true,
                },
                cert.seed,
                true,
            )
        }
        None => {
            let _ = options.time_limit;
            (
                MipDerivationParams {
                    budget: options.budget,
                    tree_memory: options.tree_memory,
                    parallelism: &options.parallelism,
                    seed: options.seed,
                    unsettled: options.unsettled,
                    effort: options.effort,
                    cert_requested: false,
                },
                options.seed,
                false,
            )
        }
    };

    let mip = build_mip_policy(&base_params, None)?;
    let mut level_policies = Vec::new();
    if !has_certified {
        level_policies.reserve(options.level_overrides.len());
        for (&level_id, ov) in &options.level_overrides {
            let level_unsettled = if ov.unsettled == UnsettledPolicy::DropHold {
                UnsettledPolicy::DropHold
            } else {
                options.unsettled
            };
            let level_params = MipDerivationParams {
                effort: ov.effort.unwrap_or(options.effort),
                unsettled: level_unsettled,
                ..base_params
            };
            let level_mip = build_mip_policy(&level_params, ov.budget)?;
            level_policies.push((level_id.to_core(), level_mip));
        }
    }

    let mut simplex = mip.lp_bridge.to_simplex_policy();
    simplex.perturbation.seed = seed.get();

    Ok(DerivedPolicies {
        mip,
        simplex,
        level_policies,
    })
}

fn apply_effort(mip: &mut mip_policy::MipPolicy, effort: Effort) {
    match effort {
        Effort::Fast => {
            mip.presolve.enabled = mip_policy::Switch::On;
            mip.presolve.rounds = mip_policy::PositiveCount::const_new(3);
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Conservative;
            mip.cuts.root_rounds = mip_policy::BoundCount::const_new(6);
            mip.heur.enabled = mip_policy::Switch::On;
            mip.heur.dive_and_pump.dive_max_depth = Some(mip_policy::PositiveCount::const_new(4));
        }
        Effort::Standard => {}
        Effort::Thorough => {
            mip.presolve.enabled = mip_policy::Switch::On;
            mip.presolve.rounds = mip_policy::PositiveCount::const_new(16);
            mip.presolve.strengthen = mip_policy::Switch::On;
            mip.presolve.structure = mip_policy::Switch::On;
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Aggressive;
            mip.cuts.root_rounds = mip_policy::BoundCount::const_new(24);
            mip.cuts.node_rounds = mip_policy::BoundCount::const_new(2);
            mip.heur.enabled = mip_policy::Switch::On;
            mip.heur.polish_submip_enabled = mip_policy::Switch::On;
            mip.search.epoch.polish_mode = mip_policy::PolishMode::On;
        }
        Effort::SearchOnly => {
            mip.heur.enabled = mip_policy::Switch::Off;
            mip.heur.pre_lp_enabled = mip_policy::Switch::Off;
            mip.heur.polish_submip_enabled = mip_policy::Switch::Off;
            mip.search.before_lp_gate.enabled = mip_policy::Switch::Off;
            mip.search.epoch.polish_mode = mip_policy::PolishMode::Off;
        }
        Effort::Minimal => {
            mip.presolve.enabled = mip_policy::Switch::Off;
            mip.symmetry.enabled = mip_policy::Switch::Off;
            mip.cuts.enabled = mip_policy::Switch::Off;
            mip.heur.enabled = mip_policy::Switch::Off;
            mip.heur.pre_lp_enabled = mip_policy::Switch::Off;
            mip.heur.polish_submip_enabled = mip_policy::Switch::Off;
            mip.search.before_lp_gate.enabled = mip_policy::Switch::Off;
            mip.search.par_root.enabled = mip_policy::Switch::Off;
            mip.search.epoch.polish_mode = mip_policy::PolishMode::Off;
        }
        Effort::Custom {
            presolve,
            cuts,
            heuristics,
        } => {
            apply_presolve(mip, presolve);
            apply_cuts(mip, cuts);
            apply_heuristics(mip, heuristics);
        }
    }
}

fn apply_presolve(mip: &mut mip_policy::MipPolicy, presolve: Presolve) {
    match presolve {
        Presolve::Off => mip.presolve.enabled = mip_policy::Switch::Off,
        Presolve::Enabled => mip.presolve.enabled = mip_policy::Switch::On,
    }
}

fn apply_cuts(mip: &mut mip_policy::MipPolicy, cuts: Cuts) {
    match cuts {
        Cuts::Off => mip.cuts.enabled = mip_policy::Switch::Off,
        Cuts::Conservative => {
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Conservative;
        }
        Cuts::Standard => {
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Balanced;
        }
        Cuts::Aggressive => {
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Aggressive;
        }
    }
}

fn apply_heuristics(mip: &mut mip_policy::MipPolicy, heuristics: Heuristics) {
    match heuristics {
        Heuristics::Off => {
            mip.heur.enabled = mip_policy::Switch::Off;
            mip.heur.pre_lp_enabled = mip_policy::Switch::Off;
            mip.heur.polish_submip_enabled = mip_policy::Switch::Off;
            mip.search.before_lp_gate.enabled = mip_policy::Switch::Off;
            mip.search.epoch.polish_mode = mip_policy::PolishMode::Off;
        }
        Heuristics::Light => {
            mip.heur.enabled = mip_policy::Switch::On;
            mip.heur.polish_submip_enabled = mip_policy::Switch::Off;
            mip.heur.dive_and_pump.dive_max_depth = Some(mip_policy::PositiveCount::const_new(2));
            mip.search.epoch.polish_mode = mip_policy::PolishMode::Off;
        }
        Heuristics::Standard => {
            mip.heur.enabled = mip_policy::Switch::On;
        }
        Heuristics::Aggressive => {
            mip.heur.enabled = mip_policy::Switch::On;
            mip.heur.polish_submip_enabled = mip_policy::Switch::On;
            mip.search.epoch.polish_mode = mip_policy::PolishMode::On;
        }
    }
}

fn apply_budget(
    mip: &mut mip_policy::MipPolicy,
    global_budget: Budget,
    level_budget: Option<Budget>,
) {
    match global_budget {
        Budget::Unlimited => {
            mip.execution.work_limit = None;
            mip.search.budgets.node_limit = None;
            mip.search.budgets.solution_limit = None;
        }
        Budget::Work(units) => {
            mip.execution.work_limit = Some(mip_policy::DetBudget::from_sub_ticks(
                clock::DetClock::work_units_to_sub_ticks(units.get()),
            ));
        }
        Budget::Nodes(nodes) => {
            mip.search.budgets.node_limit =
                mip_policy::PositiveU64::new(nodes.get(), "node_limit").ok();
        }
        Budget::Solutions(sols) => {
            mip.search.budgets.solution_limit =
                mip_policy::PositiveCount::new(sols.get(), "solution_limit").ok();
        }
    }

    if let Some(lvl_budget) = level_budget {
        match lvl_budget {
            Budget::Unlimited => {
                mip.search.budgets.level_work_limit = None;
                mip.search.budgets.node_limit = None;
                mip.search.budgets.solution_limit = None;
            }
            Budget::Work(units) => {
                mip.search.budgets.level_work_limit = Some(mip_policy::DetBudget::from_sub_ticks(
                    clock::DetClock::work_units_to_sub_ticks(units.get()),
                ));
                mip.search.budgets.node_limit = None;
                mip.search.budgets.solution_limit = None;
            }
            Budget::Nodes(nodes) => {
                mip.search.budgets.node_limit =
                    mip_policy::PositiveU64::new(nodes.get(), "node_limit").ok();
                mip.search.budgets.level_work_limit = None;
                mip.search.budgets.solution_limit = None;
            }
            Budget::Solutions(sols) => {
                mip.search.budgets.solution_limit =
                    mip_policy::PositiveCount::new(sols.get(), "solution_limit").ok();
                mip.search.budgets.level_work_limit = None;
                mip.search.budgets.node_limit = None;
            }
        }
    }
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    if a == 0 { 1 } else { a }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};

    use milp_core::clock;
    use milp_mip::policy as mip_policy;

    use crate::{exact, exec, model, options};

    #[test]
    fn options_derive_policies_validates_all_presets() {
        let w2 = exec::WorkerCount::new(2).expect("2 workers");
        let opts = options::Options::new()
            .with_budget(options::Budget::Work(
                options::WorkUnits::new(50_000).expect("50k"),
            ))
            .with_effort(options::Effort::custom(
                options::Presolve::Enabled,
                options::Cuts::Aggressive,
                options::Heuristics::Light,
            ))
            .with_parallelism(options::Parallelism::workers(w2))
            .with_seed(42_u64)
            .with_unsettled(options::UnsettledPolicy::DropHold)
            .with_tree_memory(options::TreeMemoryLimit::from_mib(64).expect("64 MiB"))
            .with_level_override(
                model::LevelId::from_slot(0),
                options::LevelOptions::new()
                    .with_budget(options::Budget::Nodes(NonZeroU64::new(100).expect("100"))),
            );

        let derived = options::derive_policies(&opts, None).expect("derives");
        assert_eq!(derived.mip.execution.seed, 42);
        assert_eq!(derived.mip.execution.workers.get(), 2);
        assert_eq!(
            derived.mip.cuts.strategy,
            mip_policy::CutStrategy::Aggressive
        );
        assert_eq!(
            derived.mip.search.lex_hold.unsettled_exact,
            mip_policy::UnsettledExactMode::DropHold
        );
        assert_eq!(derived.simplex.perturbation.seed, 42);

        let sol_opts = options::Options::search_only()
            .with_budget(options::Budget::Solutions(NonZeroU32::new(3).expect("3")));
        let sol_derived = options::derive_policies(&sol_opts, None).expect("sol derives");
        assert!(sol_derived.mip.heur.enabled.is_off());

        let cert = options::CertifiedOptions::new()
            .with_proof_memory(options::ProofMemoryLimit::from_mib(32).expect("32 MiB"));
        let cert_derived = options::derive_policies(&opts, Some(&cert)).expect("cert derives");
        assert!(cert_derived.mip.cert.verify_closed_leaves.is_on());

        let abs =
            options::AbsoluteTolerance::from_decimal(&exact::Decimal::from_i64(2)).expect("abs");
        assert_eq!(abs.value(), &exact::Rational::from_i64(2));
        let ratio = options::ToleranceRatio::new(2, 100).expect("ratio");
        assert_eq!((ratio.numerator(), ratio.denominator().get()), (1, 50));

        assert_eq!(
            derived
                .mip
                .execution
                .work_limit
                .map(mip_policy::DetBudget::sub_ticks),
            Some(
                mip_policy::DetBudget::from_sub_ticks(
                    50_000 * clock::DetClock::SUB_TICKS_PER_WORK_UNIT
                )
                .sub_ticks()
            ),
        );
        assert!(
            options::WorkUnits::MAX
                .get()
                .checked_mul(clock::DetClock::SUB_TICKS_PER_WORK_UNIT)
                .is_some_and(|sub| i64::try_from(sub).is_ok())
        );
        assert!(matches!(
            options::WorkUnits::new(options::WorkUnits::MAX.get().saturating_add(1)),
            Err(options::OptionsError::InvalidWorkUnits(_))
        ));

        let level_opts = options::Options::new().with_level_override(
            model::LevelId::from_slot(0),
            options::LevelOptions::new().with_budget(options::Budget::Work(
                options::WorkUnits::new(500_000).expect("500k"),
            )),
        );
        let level_derived = options::derive_policies(&level_opts, None).expect("level derives");
        assert!(
            level_derived.mip.search.budgets.level_work_limit.is_none(),
            "level overrides must not squash into global base policy"
        );
        let lvl0_pol = level_derived
            .level_policies
            .iter()
            .find(|(id, _)| *id == model::LevelId::from_slot(0).to_core())
            .map(|(_, pol)| pol)
            .expect("level 0 policy");
        assert_eq!(
            lvl0_pol
                .search
                .budgets
                .level_work_limit
                .map(mip_policy::DetBudget::sub_ticks),
            Some(512_000_000),
        );
    }

    #[test]
    fn per_level_overrides_resolve_independently_without_cross_level_squashing() {
        let l0 = model::LevelId::from_slot(0);
        let l1 = model::LevelId::from_slot(1);
        let l2 = model::LevelId::from_slot(2);
        let opts = options::Options::new()
            .with_budget(options::Budget::Work(
                options::WorkUnits::new(1_000_000).expect("1M"),
            ))
            .with_level_override(
                l0,
                options::LevelOptions::new()
                    .with_effort(options::Effort::Thorough)
                    .with_budget(options::Budget::Nodes(NonZeroU64::new(500).expect("500"))),
            )
            .with_level_override(
                l1,
                options::LevelOptions::new()
                    .with_effort(options::Effort::Fast)
                    .with_budget(options::Budget::Work(
                        options::WorkUnits::new(200_000).expect("200k"),
                    ))
                    .with_unsettled(options::UnsettledPolicy::DropHold),
            )
            .with_level_override(
                l2,
                options::LevelOptions::new()
                    .with_effort(options::Effort::SearchOnly)
                    .with_budget(options::Budget::Solutions(NonZeroU32::new(3).expect("3"))),
            );

        let derived = options::derive_policies(&opts, None).expect("derives");
        assert_eq!(
            derived.mip.search.lex_hold.unsettled_exact,
            mip_policy::UnsettledExactMode::Stop
        );
        assert!(derived.mip.search.budgets.level_work_limit.is_none());
        assert!(derived.mip.search.budgets.node_limit.is_none());
        assert!(derived.mip.search.budgets.solution_limit.is_none());
        assert_eq!(derived.level_policies.len(), 3);

        let p0 = derived
            .level_policies
            .iter()
            .find(|(id, _)| *id == l0.to_core())
            .map(|(_, p)| p)
            .expect("l0");
        let p1 = derived
            .level_policies
            .iter()
            .find(|(id, _)| *id == l1.to_core())
            .map(|(_, p)| p)
            .expect("l1");
        let p2 = derived
            .level_policies
            .iter()
            .find(|(id, _)| *id == l2.to_core())
            .map(|(_, p)| p)
            .expect("l2");

        assert_eq!(p0.cuts.strategy, mip_policy::CutStrategy::Aggressive);
        assert_eq!(
            p0.search
                .budgets
                .node_limit
                .map(mip_policy::PositiveU64::get),
            Some(500)
        );
        assert!(p0.search.budgets.level_work_limit.is_none());
        assert!(p0.search.budgets.solution_limit.is_none());
        assert_eq!(
            p0.search.lex_hold.unsettled_exact,
            mip_policy::UnsettledExactMode::Stop
        );

        assert_eq!(p1.cuts.strategy, mip_policy::CutStrategy::Conservative);
        assert_eq!(
            p1.search
                .budgets
                .level_work_limit
                .map(mip_policy::DetBudget::sub_ticks),
            Some(200_000 * clock::DetClock::SUB_TICKS_PER_WORK_UNIT)
        );
        assert!(p1.search.budgets.node_limit.is_none());
        assert_eq!(
            p1.search.lex_hold.unsettled_exact,
            mip_policy::UnsettledExactMode::DropHold
        );

        assert!(p2.heur.enabled.is_off());
        assert_eq!(
            p2.search
                .budgets
                .solution_limit
                .map(mip_policy::PositiveCount::get),
            Some(3)
        );
        assert!(p2.search.budgets.level_work_limit.is_none());
        assert!(p2.search.budgets.node_limit.is_none());
        assert_eq!(
            p2.search.lex_hold.unsettled_exact,
            mip_policy::UnsettledExactMode::Stop
        );
    }
}
