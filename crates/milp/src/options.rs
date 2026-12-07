//! Solver configuration, checked value types, execution policies, presets, and compile-time
//! literal macros.
//!
//! Configuration structs expose transparent, checked public fields organized by role
//! ([`Limits`], [`Strategy`], [`Runtime`], and per-level overrides) so every option is directly
//! inspectable and invalid ranges are rejected at construction time (or at compile time via the
//! literal macros).
//!
//! Use [`Options::default()`] for calibrated general-purpose solving, [`Options::search_only()`]
//! for pure branch-and-cut without heuristics, or [`CertifiedOptions::new`] /
//! [`Options::certified`] for independently checkable VIPR proof runs.

mod builders;
mod limits;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroU64, NonZeroU128};
use std::time::Duration;

use thiserror::Error;

use crate::{exec, model};

/// Error returned when constructing an out-of-range [`WorkUnits`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum WorkUnitsError {
    /// Unit count was zero.
    #[error("work units must be at least 1")]
    Zero,
    /// Unit count exceeded [`WorkUnits::MAX`].
    #[error("work units {0} exceeds WorkUnits::MAX")]
    TooLarge(u64),
}

/// Checked positive deterministic work budget (`1 ..= i64::MAX`), counted 1:1 in raw
/// deterministic work units matching [`crate::solve::WorkStats::work_units`] and
/// [`crate::solve::ProgressEvent`] `work_units`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkUnits(pub(super) NonZeroU64);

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
pub struct TimeLimit(pub(super) Duration);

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
pub struct TreeMemoryLimit(pub(super) u64);

/// Checked memory limit for per-level proof storage (`1 MiB ..= 64 GiB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProofMemoryLimit(pub(super) u64);

/// Error returned when constructing an invalid [`ToleranceRatio`] or [`AbsoluteTolerance`].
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
    /// Tolerance value was negative.
    #[error("tolerance must be non-negative")]
    Negative,
    /// Reduced numerator or denominator exceeded `i128::MAX`.
    #[error("tolerance exceeds the exact i128 range")]
    OutOfRange,
}

/// Checked exact rational tolerance in `[0, 1]` for [`crate::model::HoldRule::RelativeTolerance`].
///
/// Stored in lowest terms using 32-bit unsigned numerator and positive denominator (`u32::MAX` max)
/// so equivalent ratios such as `2 / 100` and `1 / 50` compare equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ToleranceRatio {
    pub(super) numerator: u32,
    pub(super) denominator: NonZeroU32,
}

/// Checked non-negative exact rational tolerance for [`crate::model::HoldRule::AbsoluteTolerance`].
///
/// Stored in lowest terms with positive denominator (`denominator == 1` for integers) and both
/// reduced numerator and denominator within `0..=i128::MAX`, so equivalent tolerances such as
/// `1/4` and `0.25` compare equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AbsoluteTolerance {
    pub(super) numerator: u128,
    pub(super) denominator: NonZeroU128,
}

/// Deterministic work, wall-clock, and tree-memory limits for [`Options`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Deterministic work budget for the solve.
    pub budget: Budget,
    /// Optional wall-clock safety-net limit (`None` preserves strict machine-independent determinism).
    pub time_limit: Option<TimeLimit>,
    /// Memory cap for branch-and-bound tree storage.
    pub tree_memory: TreeMemoryLimit,
}

/// Algorithmic presolve, cutting-plane, heuristic, warm-start, and pure-LP dispatch settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Strategy {
    /// Exact primal presolve configuration.
    pub presolve: Presolve,
    /// Cutting-plane family configuration.
    pub cuts: Cuts,
    /// Primal heuristic pipeline configuration.
    pub heuristics: Heuristics,
    /// How caller-supplied warm starts are validated before search.
    pub warm_start_policy: WarmStartPolicy,
    /// Dispatch policy for pure-continuous single-level problems.
    pub pure_lp_dispatch: PureLpDispatch,
}

/// Worker execution backend, deterministic seed, and cooperative cancellation configuration.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct Runtime {
    /// Worker execution policy (`Inline`, `Dedicated`, or caller-owned `ThreadPool`).
    pub execution: exec::Execution,
    /// Deterministic pseudo-random steering seed.
    pub seed: u64,
    /// Optional cooperative cancellation token.
    pub cancel: Option<exec::CancelToken>,
}

/// Standard solver options with transparent, checked public fields grouped into four cohesive
/// records: [`Options::limits`], [`Options::strategy`], [`Options::runtime`], and
/// [`Options::level_overrides`].
///
/// Setting `limits.time_limit` adds a wall-clock safety net that can make stopping points
/// machine-dependent; with `limits.time_limit = None` and `runtime.cancel = None`, solving is
/// strictly deterministic for a given `runtime.seed` and worker count.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Deterministic work, time, and tree-memory limits.
    pub limits: Limits,
    /// Presolve, cuts, heuristics, warm-start, and pure-LP dispatch strategy.
    pub strategy: Strategy,
    /// Execution backend, deterministic seed, and cooperative cancellation token.
    pub runtime: Runtime,
    /// Per-level option overrides keyed by [`model::LevelId`].
    ///
    /// Unknown keys fail fast with [`crate::solve::SolveError::UnknownLevelOverride`]. Overrides
    /// apply cleanly to both single-level and multi-level lexicographic models.
    pub level_overrides: BTreeMap<model::LevelId, LevelOptions>,
}

/// Dispatch policy for pure-continuous single-level models.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PureLpDispatch {
    /// Dispatch pure-continuous single-level models directly to exact dual simplex (default).
    #[default]
    Auto,
    /// Force execution through the full branch-and-cut solver even on pure LPs.
    Off,
}

/// Policy when a lexicographic level with [`crate::model::HoldRule::Exact`] stops at a
/// per-level work budget before proving optimality.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UnsettledExactPolicy {
    /// Stop the lexicographic solve at the unsettled `Exact` level instead of advancing (default).
    #[default]
    Stop,
    /// Explicitly drop the `Exact` level's hold ([`crate::solve::HoldKind::Drop`]) and advance to
    /// subsequent levels.
    DropHold,
}

/// Per-level overrides applied on top of [`Options`] for a specific lexicographic level.
///
/// Any unknown [`model::LevelId`] key in [`Options::level_overrides`] is rejected before search
/// starts with [`crate::solve::SolveError::UnknownLevelOverride`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LevelOptions {
    /// Optional work budget override for this level.
    pub budget: Option<Budget>,
    /// Optional presolve override for this level.
    pub presolve: Option<Presolve>,
    /// Optional cutting-plane override for this level.
    pub cuts: Option<Cuts>,
    /// Optional heuristic override for this level.
    pub heuristics: Option<Heuristics>,
    /// Policy when an [`crate::model::HoldRule::Exact`] level stops unsettled at a per-level work
    /// budget.
    pub unsettled_exact: UnsettledExactPolicy,
}

/// Options for an independently checkable proof run (`Model::solve_certified`).
///
/// Supports both single-worker inline execution and deterministic parallel execution via
/// [`CertifiedOptions::execution`] (`Dedicated` or `Pool`). Algorithmic modes that cannot emit
/// checkable derivations (presolve, non-tableau cuts, and heuristics) are unrepresentable on this
/// type by construction.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CertifiedOptions {
    /// Maximum memory/size budget per level for proof recording and writing.
    pub proof_memory: ProofMemoryLimit,
    /// Deterministic work budget for the certified solve.
    pub budget: Budget,
    /// Optional wall-clock safety-net limit.
    pub time_limit: Option<TimeLimit>,
    /// Memory cap for branch-and-bound tree storage.
    pub tree_memory: TreeMemoryLimit,
    /// Worker execution policy (`Inline`, `Dedicated`, or caller-owned `ThreadPool`).
    pub execution: exec::Execution,
    /// Deterministic pseudo-random steering seed.
    pub seed: u64,
    /// Optional cooperative cancellation token.
    pub cancel: Option<exec::CancelToken>,
}

/// Deterministic work budget controlling how much work a solve may perform.
///
/// Identical budgets produce identical solve trajectories independent of CPU speed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Budget {
    /// No deterministic work cap; solves until proven or another limit fires.
    #[default]
    Unlimited,
    /// Single deterministic work limit specified in checked [`WorkUnits`] (1:1 raw work units
    /// matching [`crate::solve::WorkStats::work_units`]).
    Units(WorkUnits),
}

/// Exact primal presolve mode.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Presolve {
    /// Run exact primal presolve before search.
    #[default]
    Enabled,
    /// Disable presolve and search on the original formulation.
    Disabled,
}

/// Cutting-plane separation mode.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Cuts {
    /// Disable all cutting planes.
    Off,
    /// Standard calibrated cutting planes (covers, MIR, cliques, `{0, 1/2}`, and stall-gated tableau cuts).
    #[default]
    Standard,
    /// Standard cutting planes plus implied-bound cuts.
    Aggressive,
}

/// Primal heuristic pipeline mode.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Heuristics {
    /// Disable primal heuristics and post-member heuristic passes.
    Off,
    /// Standard calibrated primal heuristic pipeline.
    #[default]
    Standard,
}

/// Policy for handling caller-supplied warm starts that violate constraints or bounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WarmStartPolicy {
    /// Return [`crate::solve::SolveError::InvalidWarmStart`] if any warm start is malformed or infeasible.
    #[default]
    Strict,
    /// Skip infeasible warm starts cleanly while still rejecting unknown variables.
    IgnoreInvalid,
}

/// Compile-time checked [`WorkUnits`] literal.
///
/// Fails compilation if the work-unit count is zero or exceeds [`WorkUnits::MAX`].
///
/// ```
/// use milp::options;
///
/// const BUDGET: options::WorkUnits = options::work_units!(10_000);
/// assert_eq!(BUDGET.get(), 10_000);
/// ```
///
/// ```compile_fail
/// let _zero = milp::options::work_units!(0);
/// ```
#[macro_export]
macro_rules! work_units {
    ($units:expr) => {{
        const VALUE: $crate::options::WorkUnits = $crate::__private::work_units($units);
        VALUE
    }};
}

/// Compile-time checked [`TimeLimit`] literal (`ms`, `s`, `min`, or `h`).
///
/// Fails compilation if the duration lies outside `1 ms ..= 24 h`.
///
/// ```
/// use std::time::Duration;
/// use milp::options;
///
/// assert_eq!(options::time_limit!(500 ms).as_duration(), Duration::from_millis(500));
/// assert_eq!(options::time_limit!(10 s).as_duration(), Duration::from_secs(10));
/// assert_eq!(options::time_limit!(2 min).as_duration(), Duration::from_secs(120));
/// assert_eq!(options::time_limit!(24 h), options::TimeLimit::MAX);
/// ```
///
/// ```compile_fail
/// let _zero = milp::options::time_limit!(0 ms);
/// ```
///
/// ```compile_fail
/// let _too_long = milp::options::time_limit!(25 h);
/// ```
#[macro_export]
macro_rules! time_limit {
    ($ms:literal ms) => {{
        const VALUE: $crate::options::TimeLimit = $crate::__private::time_limit_millis($ms);
        VALUE
    }};
    ($secs:literal s) => {{
        const VALUE: $crate::options::TimeLimit = $crate::__private::time_limit_secs($secs);
        VALUE
    }};
    ($mins:literal min) => {{
        const VALUE: $crate::options::TimeLimit = $crate::__private::time_limit_mins($mins);
        VALUE
    }};
    ($hours:literal h) => {{
        const VALUE: $crate::options::TimeLimit = $crate::__private::time_limit_hours($hours);
        VALUE
    }};
}

/// Compile-time checked [`ProofMemoryLimit`] literal (`MiB` or `GiB`).
///
/// Fails compilation if the limit lies outside `1 MiB ..= 64 GiB`.
///
/// ```
/// use milp::options;
///
/// assert_eq!(options::memory_limit!(64 MiB).as_bytes(), 64 << 20);
/// assert_eq!(options::memory_limit!(1 GiB).as_bytes(), 1 << 30);
/// ```
///
/// ```compile_fail
/// let _zero = milp::options::memory_limit!(0 MiB);
/// ```
///
/// ```compile_fail
/// let _too_big = milp::options::memory_limit!(65 GiB);
/// ```
#[macro_export]
macro_rules! memory_limit {
    ($mib:literal MiB) => {{
        const VALUE: $crate::options::ProofMemoryLimit = $crate::__private::proof_memory_mib($mib);
        VALUE
    }};
    ($gib:literal GiB) => {{
        const VALUE: $crate::options::ProofMemoryLimit = $crate::__private::proof_memory_gib($gib);
        VALUE
    }};
}

/// Compile-time checked [`TreeMemoryLimit`] literal (`MiB` or `GiB`).
///
/// Fails compilation if the limit lies outside `16 MiB ..= 256 GiB`.
///
/// ```
/// use milp::options;
///
/// assert_eq!(options::tree_memory_limit!(64 MiB).as_bytes(), 64 << 20);
/// assert_eq!(options::tree_memory_limit!(4 GiB), options::TreeMemoryLimit::DEFAULT);
/// ```
///
/// ```compile_fail
/// let _too_small = milp::options::tree_memory_limit!(8 MiB);
/// ```
///
/// ```compile_fail
/// let _too_big = milp::options::tree_memory_limit!(257 GiB);
/// ```
#[macro_export]
macro_rules! tree_memory_limit {
    ($mib:literal MiB) => {{
        const VALUE: $crate::options::TreeMemoryLimit = $crate::__private::tree_memory_mib($mib);
        VALUE
    }};
    ($gib:literal GiB) => {{
        const VALUE: $crate::options::TreeMemoryLimit = $crate::__private::tree_memory_gib($gib);
        VALUE
    }};
}

/// Compile-time checked [`ToleranceRatio`] literal (`numerator / denominator`).
///
/// Fails compilation if `denominator == 0` or `numerator > denominator`.
///
/// ```
/// use milp::options;
///
/// assert_eq!(options::tolerance_ratio!(2 / 100), options::tolerance_ratio!(1 / 50));
/// ```
///
/// ```compile_fail
/// let _div_zero = milp::options::tolerance_ratio!(1 / 0);
/// ```
///
/// ```compile_fail
/// let _gt_one = milp::options::tolerance_ratio!(3 / 2);
/// ```
#[macro_export]
macro_rules! tolerance_ratio {
    ($num:literal / $den:literal) => {{
        const VALUE: $crate::options::ToleranceRatio =
            $crate::__private::tolerance_ratio($num, $den);
        VALUE
    }};
}

#[doc(inline)]
pub use crate::{memory_limit, time_limit, tolerance_ratio, tree_memory_limit, work_units};
