//! Checked newtypes, bounded configuration values, and domain switches for [`crate::config`].
//!
//! Every numeric bound and toggle is validated at construction time so downstream search,
//! cutting-plane, presolve, and heuristic components operate exclusively over valid parameters.

use std::fmt;

use thiserror::Error;

use milp_core::exec;

/// Errors returned when constructing validated configuration primitives in [`crate::config`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ConfigError {
    /// A per-mille value exceeded `1_000`.
    #[error("per-mille value {value} exceeds maximum 1000")]
    PerMilleOutOfRange {
        /// Supplied value.
        value: u32,
    },
    /// A parts-per-million value exceeded `1_000_000`.
    #[error("parts-per-million value {value} exceeds maximum 1000000")]
    PpmOutOfRange {
        /// Supplied value.
        value: u32,
    },
    /// A positive count fell below `min` or above `max`.
    #[error("{field} value {value} is outside supported range {min}..={max}")]
    CountOutOfRange {
        /// Configuration field name.
        field: &'static str,
        /// Supplied value.
        value: u64,
        /// Inclusive lower limit.
        min: u64,
        /// Inclusive upper limit.
        max: u64,
    },
    /// A fractional ratio had a zero denominator or numerator exceeding denominator.
    #[error("invalid unit ratio {numerator}/{denominator}")]
    InvalidRatio {
        /// Supplied numerator.
        numerator: u32,
        /// Supplied denominator.
        denominator: u32,
    },
    /// The supplied worker count lay outside `1..=1024`.
    #[error("worker count {count} is outside supported range 1..=1024")]
    InvalidWorkerCount {
        /// Supplied worker count.
        count: u16,
    },
}

/// Generic two-state feature switch replacing raw `bool` flags in solver configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FeatureSwitch {
    /// Feature disabled.
    Off,
    /// Feature enabled.
    #[default]
    On,
}

impl FeatureSwitch {
    /// Returns `true` when [`FeatureSwitch::On`].
    #[must_use]
    pub const fn is_on(self) -> bool {
        matches!(self, Self::On)
    }

    /// Returns `true` when [`FeatureSwitch::Off`].
    #[must_use]
    pub const fn is_off(self) -> bool {
        matches!(self, Self::Off)
    }
}

/// Checked per-mille fraction bounded to `0..=1_000`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PerMille(u32);

impl PerMille {
    /// Zero per mille (`0`).
    pub const ZERO: Self = Self(0);
    /// Minimum permitted value (`0`).
    pub const MIN: u32 = 0;
    /// Maximum permitted value (`1_000`).
    pub const MAX: u32 = 1_000;

    /// Constructs a checked per-mille value in `0..=1_000`.
    pub const fn new(value: u32) -> Result<Self, ConfigError> {
        if value > Self::MAX {
            return Err(ConfigError::PerMilleOutOfRange { value });
        }

        Ok(Self(value))
    }

    pub(crate) const fn const_or_zero(value: u32) -> Self {
        match Self::new(value) {
            Ok(v) => v,
            Err(_) => Self::ZERO,
        }
    }

    /// Returns the raw `u32` value in `0..=1_000`.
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

/// Checked parts-per-million fraction bounded to `0..=1_000_000`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RatioPpm(u32);

impl RatioPpm {
    /// Zero parts per million (`0`).
    pub const ZERO: Self = Self(0);
    /// Full scale (`1_000_000` = `1.0`).
    pub const ONE: Self = Self(1_000_000);
    /// Maximum permitted value (`1_000_000`).
    pub const MAX: u32 = 1_000_000;

    /// Constructs a checked parts-per-million value in `0..=1_000_000`.
    pub const fn new(value: u32) -> Result<Self, ConfigError> {
        if value > Self::MAX {
            return Err(ConfigError::PpmOutOfRange { value });
        }

        Ok(Self(value))
    }

    pub(crate) const fn const_or_one(value: u32) -> Self {
        match Self::new(value) {
            Ok(v) => v,
            Err(_) => Self::ONE,
        }
    }

    /// Returns the raw `u32` value in `0..=1_000_000`.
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

/// Checked logical worker count bounded to `1..=1024`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WorkerCount(u16);

impl WorkerCount {
    /// Minimum permitted worker count (`1`).
    pub const MIN: u16 = 1;
    /// Maximum permitted worker count (`1_024`).
    pub const MAX: u16 = 1_024;
    /// Single inline worker (`1`).
    pub const ONE: Self = Self(1);

    /// Constructs a checked worker count in `1..=1024`.
    pub const fn new(count: u16) -> Result<Self, ConfigError> {
        if count < Self::MIN || count > Self::MAX {
            return Err(ConfigError::InvalidWorkerCount { count });
        }

        Ok(Self(count))
    }

    /// Returns the raw `u16` worker count.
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

/// Checked deterministic tree memory limit in declared bytes (`>= 1_024` bytes).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TreeMemoryLimit(u64);

impl TreeMemoryLimit {
    /// Minimum tree memory cap (`1_024` bytes).
    pub const MIN: u64 = 1_024;
    /// Maximum tree memory cap (`1_u64 << 48`).
    pub const MAX: u64 = 1_u64 << 48;
    /// Default tree memory cap (`2 GiB`).
    pub const DEFAULT: Self = Self(2_u64 << 30);

    /// Constructs a checked tree memory byte limit within `MIN..=MAX`.
    pub const fn new(bytes: u64) -> Result<Self, ConfigError> {
        if bytes < Self::MIN || bytes > Self::MAX {
            return Err(ConfigError::CountOutOfRange {
                field: "tree_memory_limit",
                value: bytes,
                min: Self::MIN,
                max: Self::MAX,
            });
        }

        Ok(Self(bytes))
    }

    /// Returns the byte limit.
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.0
    }
}

impl Default for TreeMemoryLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Checked deterministic work-unit slice/budget quantity (`>= 1`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PositiveWork(u64);

impl PositiveWork {
    /// Minimum permitted work count (`1`).
    pub const MIN: u64 = 1;
    /// Maximum permitted work count (`u64::MAX`).
    pub const MAX: u64 = u64::MAX;

    /// Constructs a checked positive work quantity.
    pub const fn new(units: u64) -> Result<Self, ConfigError> {
        if units < Self::MIN {
            return Err(ConfigError::CountOutOfRange {
                field: "positive_work",
                value: units,
                min: Self::MIN,
                max: Self::MAX,
            });
        }

        Ok(Self(units))
    }

    /// Returns the raw `u64` work units.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

macro_rules! checked_bounded_int {
    (
        $(#[$meta:meta])*
        pub struct $Name:ident($ty:ty), field = $field:literal, min = $min:expr, max = $max:expr;
    ) => {
        $(#[$meta])*
        #[non_exhaustive]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        pub struct $Name($ty);

        impl $Name {
            /// Minimum permitted value.
            pub const MIN: $ty = $min;
            /// Maximum permitted value.
            pub const MAX: $ty = $max;

            /// Constructs a checked value bounded to `MIN..=MAX`.
            pub const fn new(value: $ty) -> Result<Self, ConfigError> {
                if value < Self::MIN || value > Self::MAX {
                    return Err(ConfigError::CountOutOfRange {
                        field: $field,
                        value: value as u64,
                        min: Self::MIN as u64,
                        max: Self::MAX as u64,
                    });
                }

                Ok(Self(value))
            }

            /// Returns the validated inner value.
            #[must_use]
            pub const fn get(self) -> $ty {
                self.0
            }
        }
    };
    (
        $(#[$meta:meta])*
        pub struct $Name:ident($ty:ty), field = $field:literal, min = $min:expr, max = $max:expr, default = $default:expr;
    ) => {
        checked_bounded_int! {
            $(#[$meta])*
            pub struct $Name($ty), field = $field, min = $min, max = $max;
        }

        impl $Name {
            /// Default calibrated value.
            pub const DEFAULT: Self = Self($default);
        }

        impl Default for $Name {
            fn default() -> Self {
                Self::DEFAULT
            }
        }
    };
}

checked_bounded_int! {
    /// Checked non-negative deterministic work-unit quantity (`0..=u64::MAX / 2`).
    pub struct WorkUnits(u64), field = "work_units", min = 0, max = u64::MAX / 2;
}

impl WorkUnits {
    /// Zero deterministic work units (`0`).
    pub const ZERO: Self = Self(0);
}

checked_bounded_int! {
    /// Checked tree depth bound (`0..=1_000_000`).
    pub struct DepthBound(u32), field = "depth_bound", min = 0, max = 1_000_000;
}

checked_bounded_int! {
    /// Checked positive depth half-life (`1..=1_024`) for adaptive strong-branching scaling.
    pub struct DepthHalfLife(u32), field = "depth_half_life", min = 1, max = 1_024;
}

checked_bounded_int! {
    /// Checked round/run limit (`0..=1_000_000`).
    pub struct RoundCap(u32), field = "round_cap", min = 0, max = 1_000_000;
}

impl RoundCap {
    /// Zero rounds/runs (`0`).
    pub const ZERO: Self = Self(0);
}

checked_bounded_int! {
    /// Checked per-node base strong-branching probe count (`1..=10_000`).
    pub struct ProbeCount(u32), field = "probe_count", min = 1, max = 10_000;
}

checked_bounded_int! {
    /// Checked tree-node count or cadence threshold (`0..=1_000_000_000_000`).
    pub struct NodeCount(u64), field = "node_count", min = 0, max = 1_000_000_000_000;
}

checked_bounded_int! {
    /// Checked `u64` scaling factor over base work or grain budgets (`0..=1_000_000`).
    pub struct WorkFactor(u64), field = "work_factor", min = 0, max = 1_000_000;
}

checked_bounded_int! {
    /// Checked `u32` scaling multiplier over row or LP work limits (`0..=1_000_000`).
    pub struct ScaleMultiple(u32), field = "scale_multiple", min = 0, max = 1_000_000;
}

checked_bounded_int! {
    /// Checked non-negative queue/clause/pool/radius capacity (`0..=10_000_000`).
    pub struct CapacityCount(u32), field = "capacity_count", min = 0, max = 10_000_000;
}

checked_bounded_int! {
    /// Checked strictly positive row/table capacity (`1..=10_000_000`).
    pub struct PositiveCapacity(u32), field = "positive_capacity", min = 1, max = 10_000_000;
}

checked_bounded_int! {
    /// Checked exponential backoff bit-shift limit (`0..=30`).
    pub struct ShiftCap(u32), field = "shift_cap", min = 0, max = 30;
}

checked_bounded_int! {
    /// Checked positive observation threshold (`0..=1_000`) for pseudocost reliability.
    pub struct ReliabilityThreshold(u32), field = "reliability", min = 0, max = 1_000, default = 4;
}

checked_bounded_int! {
    /// Checked non-negative candidate count for branching lookahead (`0..=1_024`).
    pub struct LookaheadCap(u32), field = "lookahead", min = 0, max = 1_024, default = 8;
}

impl LookaheadCap {
    /// Zero lookahead (`0`, disabling strong-branching lookahead).
    pub const ZERO: Self = Self(0);
}

checked_bounded_int! {
    /// Checked simplex pivot cap (`0..=10_000_000`).
    pub struct PivotCap(u32), field = "pivot_cap", min = 0, max = 10_000_000;
}

checked_bounded_int! {
    /// Checked non-negative score or objective floor in picounits of `1e-12` (`0..=1_000_000_000`).
    pub struct ScoreImprovementFloor(u32), field = "score_improvement_floor", min = 0, max = 1_000_000_000;
}

impl ScoreImprovementFloor {
    /// Zero score/objective improvement floor (`0.0`).
    pub const ZERO: Self = Self(0);

    /// Returns the floor converted to floating-point units (`value * 1e-12`).
    #[must_use]
    pub fn as_f64(self) -> f64 {
        f64::from(self.0) * 1.0e-12
    }
}

checked_bounded_int! {
    /// Checked presolve round cap (`1..=1_024`).
    pub struct PresolveRounds(u32), field = "presolve_rounds", min = 1, max = 1_024, default = 32;
}

checked_bounded_int! {
    /// Checked presolve nonzero effort multiplier (`1..=1_024`).
    pub struct PresolveEffort(u32), field = "presolve_effort", min = 1, max = 1_024, default = 24;
}

/// Policy controlling hybrid branching signals when combining pseudocosts with conflict/closure scores.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HybridBranchMode {
    /// Blend conflict, closure, and inference tie-breakers only when a side lacks observations.
    #[default]
    UnobservedOnly,
    /// Always apply auxiliary conflict/closure/inference tie-breakers on weak pseudocosts.
    Always,
}

/// Policy controlling strong-branching lookahead scaling across search depths.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LookaheadSchedule {
    /// Keep lookahead constant across all depths.
    #[default]
    Fixed,
    /// Decay lookahead exponentially with depth and node work pressure.
    DepthDecayed,
}

/// Policy controlling per-node strong-branching work ceilings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NodeProbeCapMode {
    /// Rely on adaptive effort scaling and per-slice yield limits without a fixed depth cap.
    #[default]
    Off,
    /// Cap probes to `2 * grain` (dropping to `1 * grain` under high probe share) below root.
    DepthScaled,
}

/// Initial seed strategy set for LP-free shift-and-propagate searches.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RapidStartSet {
    /// Four standard starting points (`LpNearest`, `Zero`, `LpConfidence`, `LpCeil`).
    Standard,
    /// Six extended starting points adding `Lock` and `LpFloor` with wider repair allowance.
    #[default]
    Extended,
}

/// Operating mode of the root feasibility pump.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PumpMode {
    /// Feasibility pump disabled.
    Off,
    /// Pure distance-minimization feasibility pump (default when start fails).
    #[default]
    Feasibility,
    /// Objective-blended feasibility pump following Fischetti-Salvagnin decay schedule.
    Objective,
}

/// Frontier node selection switching policy under memory pressure.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DfsSwitchPolicy {
    /// Always use best-bound node selection.
    #[default]
    Off,
    /// Switch to depth-first once live memory exceeds the soft threshold and stay there.
    OneWay,
    /// Switch to depth-first above soft threshold and return to best-bound below half soft.
    Hysteretic,
}

/// Warm-start basis snapshot retention policy for queued open nodes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WarmBasisPolicy {
    /// Always keep basis snapshots on open nodes.
    Always,
    /// Keep basis snapshots while live memory stays below the soft limit.
    #[default]
    BelowSoft,
    /// Discard basis snapshots on open nodes to minimize node memory footprint.
    Never,
}

/// Search tree restart strategy on global bound fixings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RestartRule {
    /// Never restart the search tree.
    Off,
    /// Restart up to `max_restarts` times after `cooldown_nodes` when new global fixings exist.
    Bounded {
        /// Maximum formulation restart generations per lexicographic level.
        max_restarts: u16,
        /// Minimum processed nodes between restarts.
        cooldown_nodes: u64,
        /// Minimum new global fixings required to trigger a restart.
        min_fixings: u32,
    },
}

impl Default for RestartRule {
    fn default() -> Self {
        Self::Bounded {
            max_restarts: 4,
            cooldown_nodes: 256,
            min_fixings: 1,
        }
    }
}

/// Action taken on open frontier nodes when a bounded restart fires.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RestartScope {
    /// Retain surviving open nodes and re-tighten them with newly learned global fixings.
    #[default]
    CleanFrontier,
    /// Subsume all open nodes into a fresh presolved root node at the conserved global bound.
    RestartRoot,
}

/// Execution backend mode stored in [`crate::config::EngineConfig`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ExecutionMode {
    /// Execute single-threaded inline on the caller thread with zero thread-pool overhead.
    #[default]
    Inline,
    /// Spawn scoped dedicated OS threads for `workers - 1` helpers alongside inline main worker.
    Dedicated(WorkerCount),
}

impl ExecutionMode {
    /// Converts this serializable mode into a [`exec::Execution`] policy.
    ///
    /// Returns [`ConfigError::InvalidWorkerCount`] only if the underlying count fails core validation.
    pub fn to_core_execution(self) -> Result<exec::Execution, ConfigError> {
        match self {
            Self::Inline => Ok(exec::Execution::Inline),
            Self::Dedicated(count) => {
                let core_count = exec::WorkerCount::new(count.get())
                    .map_err(|_| ConfigError::InvalidWorkerCount { count: count.get() })?;

                Ok(exec::Execution::Dedicated(core_count))
            }
        }
    }
}

/// Exact proof certification / VIPR output mode.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CertifiedMode {
    /// Normal exact-verified solve without external proof-transcript emission.
    #[default]
    Off,
    /// Emit exact VIPR derivation steps up to `proof_cap` bytes/records, disabling uncertified paths.
    On {
        /// Deterministic upper bound on emitted proof entries.
        proof_cap: u64,
    },
}

impl CertifiedMode {
    /// Default proof cap (`1 << 30`).
    pub const DEFAULT_CAP: u64 = 1_u64 << 30;

    /// Returns `true` when certification mode is active.
    #[must_use]
    pub const fn is_on(self) -> bool {
        matches!(self, Self::On { .. })
    }
}

/// Policy governing dimension-adaptive cutting-plane family augmentation at the root and in
/// search nodes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CutFamilyBoost {
    /// Augment enabled cut families by matrix shape when cutting planes are active:
    /// - enable `StrongCg` and `Implied` at the root when working row count is `<= compact_row_limit`;
    /// - enable `StrongCg` at the root when `cols >= wide_col_min && rows <= wide_row_limit`;
    /// - enable `Flow` at the root when `rows <= flow_row_limit && cols <= flow_col_limit`;
    /// - enable `Implied` at the root when `cols <= implied_col_limit`;
    /// - enable `Cglp` for stall recovery when `rows <= cglp_row_limit && cols <= cglp_col_limit`
    ///   after `cglp_root_stall_rounds` stalled root rounds or on stalled tree nodes up to depth
    ///   `cglp_node_max_depth`.
    Adaptive {
        /// Maximum working-problem row count enabling root `StrongCg` and `Implied` (default `512`).
        compact_row_limit: usize,
        /// Minimum working-problem column count enabling root `StrongCg` (default `10_000`).
        wide_col_min: usize,
        /// Maximum working-problem row count paired with `wide_col_min` (default `2_000`).
        wide_row_limit: usize,
        /// Maximum working-problem row count enabling root `Flow` cuts (`0` disables, default `2_500`).
        flow_row_limit: usize,
        /// Maximum working-problem column count enabling root `Flow` cuts (`0` disables, default `10_000`).
        flow_col_limit: usize,
        /// Maximum working-problem column count enabling root `Implied` cuts (`0` disables, default `20_000`).
        implied_col_limit: usize,
        /// Maximum working-problem row count enabling stall-recovery `Cglp` (`0` disables, default `0`).
        cglp_row_limit: usize,
        /// Maximum working-problem column count enabling stall-recovery `Cglp` (`0` disables, default `0`).
        cglp_col_limit: usize,
        /// Minimum consecutive non-improving root cut rounds before `Cglp` engages (default `1`).
        cglp_root_stall_rounds: u32,
        /// Maximum tree depth eligible for stalled-node `Cglp` recovery (default `4`).
        cglp_node_max_depth: u32,
    },
    /// Respect configured `family_bits` verbatim with zero dimension-based overrides.
    Fixed,
}

impl Default for CutFamilyBoost {
    fn default() -> Self {
        Self::Adaptive {
            compact_row_limit: 512,
            wide_col_min: 10_000,
            wide_row_limit: 2_000,
            flow_row_limit: 2_500,
            flow_col_limit: 10_000,
            implied_col_limit: 20_000,
            cglp_row_limit: 0,
            cglp_col_limit: 0,
            cglp_root_stall_rounds: 1,
            cglp_node_max_depth: 4,
        }
    }
}

impl CutFamilyBoost {
    /// Returns `true` when stall-recovery `Cglp` should augment root cut families.
    #[must_use]
    pub const fn allows_cglp_root(self, rows: usize, cols: usize, stall_rounds: u32) -> bool {
        match self {
            Self::Adaptive {
                cglp_row_limit,
                cglp_col_limit,
                cglp_root_stall_rounds,
                ..
            } => {
                cglp_row_limit > 0
                    && cglp_col_limit > 0
                    && rows <= cglp_row_limit
                    && cols <= cglp_col_limit
                    && stall_rounds >= cglp_root_stall_rounds
            }
            Self::Fixed => false,
        }
    }

    /// Returns `true` when stall-recovery `Cglp` should augment tree-node cut families.
    #[must_use]
    pub const fn allows_cglp_node(
        self,
        rows: usize,
        cols: usize,
        depth: u32,
        initial_lp_stalled: bool,
    ) -> bool {
        match self {
            Self::Adaptive {
                cglp_row_limit,
                cglp_col_limit,
                cglp_node_max_depth,
                ..
            } => {
                initial_lp_stalled
                    && cglp_row_limit > 0
                    && cglp_col_limit > 0
                    && rows <= cglp_row_limit
                    && cols <= cglp_col_limit
                    && depth <= cglp_node_max_depth
            }
            Self::Fixed => false,
        }
    }
}

/// Minimum problem dimensions required before dispatching worker threads under multi-worker modes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ParallelThreshold {
    /// Execute trivial lazy-free models (`cols <= max_cols && rows <= max_rows`) inline to avoid
    /// thread wakeup overhead even when `ExecutionMode::Dedicated` or `Execution::Pool` is requested.
    InlineBelow {
        /// Maximum original column count eligible for inline fast-path (default `2`).
        max_cols: usize,
        /// Maximum original row count eligible for inline fast-path (default `2`).
        max_rows: usize,
    },
    /// Always honor the configured multi-worker execution policy regardless of model dimensions.
    AlwaysParallel,
}

impl Default for ParallelThreshold {
    fn default() -> Self {
        Self::InlineBelow {
            max_cols: 2,
            max_rows: 2,
        }
    }
}

/// Batch size policy for LP-guided diving rounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiveBatchPolicy {
    /// Candidate dive batch cap for standard problem widths (default `16`).
    pub base_cap: u32,
    /// Reduced batch cap when working column count exceeds `wide_col_threshold` (default `8`).
    pub wide_cap: u32,
    /// Column-count threshold above which `wide_cap` applies (default `20_000`).
    pub wide_col_threshold: usize,
}

impl Default for DiveBatchPolicy {
    fn default() -> Self {
        Self {
            base_cap: 16,
            wide_cap: 8,
            wide_col_threshold: 20_000,
        }
    }
}

impl DiveBatchPolicy {
    /// Resolves the deterministic dive candidate batch limit for `num_cols`.
    #[must_use]
    pub fn cap_for_columns(self, num_cols: usize) -> usize {
        let cap = if num_cols > self.wide_col_threshold {
            self.wide_cap
        } else {
            self.base_cap
        };

        usize::try_from(cap).unwrap_or(usize::MAX)
    }
}

/// Trigger point for lazy exact symmetry detection within a level solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SymmetryDetectionPoint {
    /// Detect lazily once branching begins (`depth >= 1`) so root-solved instances pay zero cost.
    #[default]
    FirstBranch,
    /// Detect eagerly before branching begins (root node).
    Root,
}
