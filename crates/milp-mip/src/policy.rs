//! Validated solver policies, typed bounded newtypes, domain enums, and smooth
//! deterministic work budgets for mixed-integer search.
//!
//! All numeric parameters and domain switches are validated at construction
//! time so downstream search, presolve, symmetry breaking, cutting planes, and
//! LP bridging operate strictly over valid policies without shape blacklists or
//! arbitrary row-count discontinuities.

#![deny(dead_code)]

use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};

use thiserror::Error;

use milp_core::clock;
use milp_simplex::policy as simplex_policy;

/// Errors returned when constructing or validating solver policy values.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PolicyError {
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
    /// A bit-shift ceiling exceeded the permitted limit.
    #[error("shift value {value} exceeds maximum {max}")]
    ShiftOutOfRange {
        /// Supplied shift.
        value: u8,
        /// Inclusive upper bound.
        max: u8,
    },
    /// A logical worker count lay outside `1..=1024`.
    #[error("worker count {count} is outside supported range 1..={max}")]
    WorkerCountOutOfRange {
        /// Supplied worker count.
        count: u16,
        /// Inclusive upper bound.
        max: u16,
    },
    /// A positive parameter received zero.
    #[error("{field} must be strictly positive")]
    ZeroCount {
        /// Policy field name.
        field: &'static str,
    },
    /// A bounded parameter fell outside its valid interval.
    #[error("{field} value {value} is outside range {min}..={max}")]
    CountOutOfRange {
        /// Policy field name.
        field: &'static str,
        /// Supplied value.
        value: u32,
        /// Inclusive lower bound.
        min: u32,
        /// Inclusive upper bound.
        max: u32,
    },
    /// A lower bound exceeded its matching upper bound.
    #[error("inconsistent {field} bounds: min {min} exceeds max {max}")]
    InconsistentRange {
        /// Policy field pair description.
        field: &'static str,
        /// Lower bound value.
        min: u64,
        /// Upper bound value.
        max: u64,
    },
}

/// Two-variant domain toggle replacing bare `bool` flags across policies.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Switch {
    /// Feature disabled.
    Off,
    /// Feature enabled.
    #[default]
    On,
}

impl Switch {
    /// Returns `true` when [`Switch::On`].
    #[must_use]
    pub const fn is_on(self) -> bool {
        matches!(self, Self::On)
    }

    /// Returns `true` when [`Switch::Off`].
    #[must_use]
    pub const fn is_off(self) -> bool {
        matches!(self, Self::Off)
    }
}

/// Strategy governing indicator constraint normalization during presolve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IndicatorPresolveMode {
    /// Leave indicator constraints untouched during presolve.
    Off,
    /// Normalize trivial fixed indicators only.
    Basic,
    /// Run full multi-phase implication compression, global lock accounting,
    /// residual activity tightening, and conditional Big-M dual shadowing.
    #[default]
    SixPhase,
}

/// Global aggressiveness profile for cutting-plane separation and pool management.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CutStrategy {
    /// Favor tight orthogonality filtering and conservative cut pass limits.
    Conservative,
    /// Balanced generation over the full canonical separator suite.
    #[default]
    Balanced,
    /// Escalated generation when dual bound progress stagnates.
    Aggressive,
}

/// Tail-off stopping rule controlling when root cutting-plane rounds conclude.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CutTailOffMode {
    /// Compare dual bound improvement directly against a fixed relative floor.
    FixedRelative,
    /// Scale gap-closure expectation smoothly by model difficulty and recent
    /// stagnation without rectangular row cutoffs.
    #[default]
    ScaleAwareRelative,
}

/// Matrix scaling mode configured on the underlying dual simplex engine.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ScalingMode {
    /// Box-row scaling without iterative equilibration.
    BoxRow,
    /// Iterative Ruiz/geometric equilibration.
    #[default]
    Equilibrated,
}

/// Crash basis construction mode used when starting fresh LP solves.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CrashMode {
    /// Start from the canonical slack/artificial basis.
    Off,
    /// Construct a triangular crash basis when beneficial.
    Triangular,
    /// Automatically select crash behavior from matrix structure.
    #[default]
    Auto,
}

/// Basis LU refactorization cadence strategy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RefactorMode {
    /// Refactorize at fixed update limits.
    UpdateLimit,
    /// Smoothly adapt refactorization intervals using amortized update cost.
    #[default]
    Amortised,
}

/// Exactness policy requested from the simplex bound evaluator.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundEvalMode {
    /// Compute exact safe bounds at every dual step.
    Each,
    /// Compute safe bounds directly at solution extraction via exact row/basis checks.
    #[default]
    Direct,
    /// Compute safe bounds only when explicitly requested by caller.
    Asked,
    /// Skip exact safe bound reconstruction during steering probes and dives;
    /// full `Farkas` and safe leaf bounds still verify closed nodes.
    SteeringOnly,
}

/// Proof-checking and certificate emission level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CertifiedMode {
    /// Run standard exact search checks without full proof logging.
    #[default]
    Off,
    /// Enforce leaf and completion exactness verification on every closure.
    Checked,
    /// Record an exact proof log suitable for independent VIPR verification.
    Vipr,
}

/// Trigger point for automorphism group detection during branch-and-bound.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SymmetryTrigger {
    /// Detect symmetry immediately after root presolve.
    Root,
    /// Detect symmetry once branching actually opens the search tree.
    #[default]
    FirstBranch,
    /// Re-evaluate symmetry periodically across restarts.
    Periodic,
}

/// Activation gate governing dynamic orbital domain propagation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SymmetryGate {
    /// Run orbital propagation at every eligible node.
    Always,
    /// Run once processed node count or search depth exceeds smooth floors.
    AnyOf {
        /// Minimum processed nodes.
        min_nodes: BoundCount,
        /// Minimum tree depth.
        min_depth: BoundCount,
    },
}

impl Default for SymmetryGate {
    fn default() -> Self {
        Self::AnyOf {
            min_nodes: BoundCount::const_new(16),
            min_depth: BoundCount::const_new(4),
        }
    }
}

/// Search restart policy after global domain or conflict tightenings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RestartRule {
    /// Disable mid-tree restarts.
    Off,
    /// Trigger restarts based on accumulated deterministic work and global fixings.
    #[default]
    WorkAndFixings,
}

/// Variable branching scoring rule.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HybridBranchMode {
    /// Rank candidates purely by historical pseudocost estimates.
    Pseudocost,
    /// Blend reliability branching, conflict scores, and inference lookahead.
    #[default]
    ReliabilityConflictInference,
}

/// Checked per-mille fraction bounded to `0..=1_000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PerMille(u32);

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
    pub const fn new(value: u32) -> Result<Self, PolicyError> {
        if value > Self::MAX {
            return Err(PolicyError::PerMilleOutOfRange { value });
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RatioPpm(u32);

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
    pub const fn new(value: u32) -> Result<Self, PolicyError> {
        if value > Self::MAX {
            return Err(PolicyError::PpmOutOfRange { value });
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
    pub const fn new(value: u32, field: &'static str) -> Result<Self, PolicyError> {
        match NonZeroU32::new(value) {
            Some(non_zero) => Ok(Self(non_zero)),
            None => Err(PolicyError::ZeroCount { field }),
        }
    }

    /// Wraps an already validated [`NonZeroU32`].
    #[must_use]
    pub const fn from_non_zero(value: NonZeroU32) -> Self {
        Self(value)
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

    /// Returns the underlying [`NonZeroU32`].
    #[must_use]
    pub const fn as_non_zero(self) -> NonZeroU32 {
        self.0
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
    pub const fn new(value: u64, field: &'static str) -> Result<Self, PolicyError> {
        match NonZeroU64::new(value) {
            Some(non_zero) => Ok(Self(non_zero)),
            None => Err(PolicyError::ZeroCount { field }),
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BoundCount(u32);

impl BoundCount {
    /// Zero count (`0`).
    pub const ZERO: Self = Self(0);
    /// Maximum supported bound (`1_000_000_000`).
    pub const MAX: u32 = 1_000_000_000;

    /// Constructs a [`BoundCount`] within `0..=MAX`.
    pub const fn new(value: u32, field: &'static str) -> Result<Self, PolicyError> {
        if value > Self::MAX {
            return Err(PolicyError::CountOutOfRange {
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShiftCap(u8);

impl ShiftCap {
    /// Zero shift (`0`).
    pub const ZERO: Self = Self(0);
    /// Maximum allowed shift (`30`).
    pub const MAX: u8 = 30;

    /// Constructs a checked shift cap in `0..=30`.
    pub const fn new(value: u8) -> Result<Self, PolicyError> {
        if value > Self::MAX {
            return Err(PolicyError::ShiftOutOfRange {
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WorkerCount(u16);

impl WorkerCount {
    /// Single worker execution (`1`).
    pub const ONE: Self = Self(1);
    /// Minimum allowed worker count (`1`).
    pub const MIN: u16 = 1;
    /// Maximum allowed worker count (`1_024`).
    pub const MAX: u16 = 1_024;

    /// Constructs a checked worker count in `1..=1024`.
    pub const fn new(count: u16) -> Result<Self, PolicyError> {
        if count < Self::MIN || count > Self::MAX {
            return Err(PolicyError::WorkerCountOutOfRange {
                count,
                max: Self::MAX,
            });
        }

        Ok(Self(count))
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

/// Primal presolve and constraint-normalization policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PresolvePolicy {
    /// Master switch for presolve execution prior to LP solving.
    pub enabled: Switch,
    /// Maximum reduction passes per presolve cycle.
    pub rounds: PositiveCount,
    /// Multiplicative effort budget relative to problem nonzeros.
    pub effort_factor: PositiveCount,
    /// Smooth per-round effort decay threshold controlling extra passes without
    /// hard matrix-dimension discontinuities.
    pub effort_decay_per_mille: PerMille,
    /// Minimum nonzero reduction per mille treated as substantial progress.
    pub least_removed_per_mille: PerMille,
    /// Coefficient tightening and probing domain strengthening toggle.
    pub strengthen: Switch,
    /// Clique, GUB, and implication graph extraction toggle.
    pub structure: Switch,
    /// Indicator normalization and multi-phase tightening strategy.
    pub indicator: IndicatorPresolveMode,
    /// Numeric Big-M conditioning cap permitting optional linear shadow rows.
    pub big_m_numeric_limit: PositiveU64,
    /// Retain partial reductions cleanly without destructive rollbacks.
    pub partial_crush_no_rollback: Switch,
}

impl Default for PresolvePolicy {
    fn default() -> Self {
        Self {
            enabled: Switch::On,
            rounds: PositiveCount::const_new(32),
            effort_factor: PositiveCount::const_new(16),
            effort_decay_per_mille: PerMille::const_clamped(500),
            least_removed_per_mille: PerMille::const_clamped(100),
            strengthen: Switch::On,
            structure: Switch::On,
            indicator: IndicatorPresolveMode::SixPhase,
            big_m_numeric_limit: PositiveU64::const_new(1_000_000),
            partial_crush_no_rollback: Switch::On,
        }
    }
}

/// Symmetry detection and symmetry-breaking propagation policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SymmetryPolicy {
    /// Master switch enabling symmetry detection and breaking.
    pub enabled: Switch,
    /// Deterministic trigger point for automorphism group detection.
    pub trigger: SymmetryTrigger,
    /// Deterministic work budget allocated to generator discovery.
    pub detection_budget: DetBudget,
    /// Node exploration limit for backtracking group search.
    pub detection_nodes: PositiveCount,
    /// Maximum generating permutations retained per generation.
    pub max_generators: PositiveCount,
    /// Enable orbitopal fixing over symmetric variable blocks.
    pub orbitopal: Switch,
    /// Enable static lexicographic propagation constraints.
    pub lex: Switch,
    /// Enable dynamic orbital domain fixing during search.
    pub orbital: Switch,
    /// Depth/node activation gate governing dynamic orbital propagation.
    pub orbital_gate: SymmetryGate,
    /// Consecutive zero-yield calls before entering orbital cooldown.
    pub backoff_trigger_rounds: BoundCount,
    /// Base cooldown calls skipped after triggering backoff.
    pub backoff_base_calls: BoundCount,
    /// Maximum exponential doubling shift for orbital cooldowns.
    pub backoff_max_shift: ShiftCap,
}

impl Default for SymmetryPolicy {
    fn default() -> Self {
        Self {
            enabled: Switch::On,
            trigger: SymmetryTrigger::FirstBranch,
            detection_budget: DetBudget::from_ticks(1),
            detection_nodes: PositiveCount::const_new(4_096),
            max_generators: PositiveCount::const_new(128),
            orbitopal: Switch::On,
            lex: Switch::Off,
            orbital: Switch::On,
            orbital_gate: SymmetryGate::default(),
            backoff_trigger_rounds: BoundCount::const_new(8),
            backoff_base_calls: BoundCount::const_new(2),
            backoff_max_shift: ShiftCap::const_clamped(4),
        }
    }
}

/// Cutting-plane generation, orthogonality filtering, and smooth tail-off policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CutsPolicy {
    /// Master switch enabling cutting-plane separation.
    pub enabled: Switch,
    /// Overall separation intensity mode.
    pub strategy: CutStrategy,
    /// Bitmask enabling active separator families across the canonical pipeline.
    pub family_bits: u32,
    /// Enable exact dual/reduced-cost fixing during root separation passes.
    pub root_fixing: Switch,
    /// Maximum root cutting-plane rounds.
    pub root_rounds: BoundCount,
    /// Maximum tree-node cutting-plane rounds at eligible nodes.
    pub node_rounds: BoundCount,
    /// Maximum search depth eligible for node separation.
    pub node_max_depth: BoundCount,
    /// Minimum cosine orthogonality threshold in per mille.
    pub min_ortho_per_mille: PerMille,
    /// Scale-aware stopping strategy preventing root stalls without row cliffs.
    pub tail_off_mode: CutTailOffMode,
    /// Minimum relative dual gap closure per pass (in PPM) before tail-off.
    pub tail_off_rel_ppm: RatioPpm,
    /// Consecutive stagnant rounds escalating strategy or concluding cleanly.
    pub stagnation_rounds: PositiveCount,
    /// Maximum cuts admitted per separation pass.
    pub budget_cuts_cap: PositiveCount,
    /// Nonzero budget multiplier bounding cumulative cut density.
    pub budget_nnz_mult: PositiveCount,
    /// Root LP work multiplier bounding cutting-plane deterministic budget.
    pub work_cap_multiple: PositiveCount,
    /// Minimum deterministic work floor granted to root cutting planes.
    pub work_cap_floor: DetBudget,
    /// Numeric coefficient trigger for two-pass rational coefficient tightening.
    pub tighten_pass_trigger_coeff: PositiveU64,
    /// Numeric matrix dynamism threshold protecting parallel root solves.
    pub wide_dynamism_guard: PositiveU64,
    /// Maximum active and pooled inequalities retained simultaneously.
    pub pool_capacity: PositiveCount,
}

impl Default for CutsPolicy {
    fn default() -> Self {
        Self {
            enabled: Switch::On,
            strategy: CutStrategy::Balanced,
            family_bits: 0x1_ffff,
            root_fixing: Switch::On,
            root_rounds: BoundCount::const_new(16),
            node_rounds: BoundCount::const_new(1),
            node_max_depth: BoundCount::const_new(64),
            min_ortho_per_mille: PerMille::const_clamped(500),
            tail_off_mode: CutTailOffMode::ScaleAwareRelative,
            tail_off_rel_ppm: RatioPpm::const_clamped(1_000),
            stagnation_rounds: PositiveCount::const_new(4),
            budget_cuts_cap: PositiveCount::const_new(256),
            budget_nnz_mult: PositiveCount::const_new(8),
            work_cap_multiple: PositiveCount::const_new(4),
            work_cap_floor: DetBudget::from_sub_ticks(65_536),
            tighten_pass_trigger_coeff: PositiveU64::const_new(10_000),
            wide_dynamism_guard: PositiveU64::const_new(1_000),
            pool_capacity: PositiveCount::const_new(4_096),
        }
    }
}

/// Incremental dual simplex bridge and exact bound verification policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LpBridgePolicy {
    /// Matrix scaling algorithm applied to LP relaxations.
    pub scaling: ScalingMode,
    /// Initial basis crash heuristic mode.
    pub crash: CrashMode,
    /// LU basis refactorization cadence strategy.
    pub refactor: RefactorMode,
    /// Fixed update limit when [`RefactorMode::UpdateLimit`] is selected.
    pub refactor_update_limit: PositiveCount,
    /// Enable root LP presolve inside the dual simplex solver.
    pub simplex_presolve: Switch,
    /// Enable sparse/hypersparse linear-algebra solves.
    pub hypersparsity: Switch,
    /// Default exactness contract for primary relaxation bound reconstruction.
    pub bound_evaluation: BoundEvalMode,
    /// Row multiplier bounding simplex pivots (`factor * rows + floor`).
    pub pivot_factor: PositiveCount,
    /// Baseline simplex pivot floor per LP solve.
    pub pivot_floor: PositiveCount,
    /// Maximum pivots per individual node relaxation solve.
    pub max_node_pivots: PositiveCount,
    /// Quantized [`clock::DetClock`] work cap per node relaxation solve.
    pub node_work_cap: DetBudget,
    /// Retain settled auxiliary LP optimal/infeasible/cutoff outcomes without
    /// discarding them if primary synchronization hits a partial pivot cap.
    pub aux_settle_adopt_settled: Switch,
    /// Maximum binary shift exponent applied when integerizing rational cut rows.
    pub row_scale_max_shift: ShiftCap,
}

impl LpBridgePolicy {
    /// Converts LP relaxation controls into [`simplex_policy::SimplexPolicy`].
    #[must_use]
    pub fn to_simplex_policy(&self) -> simplex_policy::SimplexPolicy {
        let mut simplex = simplex_policy::SimplexPolicy::default();
        simplex.scaling.mode = match self.scaling {
            ScalingMode::BoxRow => simplex_policy::Scaling::BoxRow,
            ScalingMode::Equilibrated => simplex_policy::Scaling::Equilibrated,
        };
        simplex.crash = match self.crash {
            CrashMode::Off => simplex_policy::Crash::Off,
            CrashMode::Triangular => simplex_policy::Crash::Triangular,
            CrashMode::Auto => simplex_policy::Crash::Auto,
        };
        simplex.refactor.trigger = match self.refactor {
            RefactorMode::UpdateLimit => simplex_policy::RefactorTrigger::UpdateLimit,
            RefactorMode::Amortised => simplex_policy::RefactorTrigger::Amortised,
        };
        simplex.hypersparsity = match self.hypersparsity {
            Switch::Off => simplex_policy::Hypersparsity::Off,
            Switch::On => simplex_policy::Hypersparsity::On,
        };
        simplex.bound = match self.bound_evaluation {
            BoundEvalMode::Each => simplex_policy::BoundEvaluationPolicy::Each,
            BoundEvalMode::Direct => simplex_policy::BoundEvaluationPolicy::Direct,
            BoundEvalMode::Asked => simplex_policy::BoundEvaluationPolicy::Asked,
            BoundEvalMode::SteeringOnly => simplex_policy::BoundEvaluationPolicy::SteeringOnly,
        };

        simplex
    }

    /// Validates cross-field LP bridge limits.
    pub fn validate(&self) -> Result<(), PolicyError> {
        if self.pivot_floor.get() > self.max_node_pivots.get() {
            return Err(PolicyError::InconsistentRange {
                field: "lp_bridge pivot_floor..=max_node_pivots",
                min: u64::from(self.pivot_floor.get()),
                max: u64::from(self.max_node_pivots.get()),
            });
        }

        Ok(())
    }
}

impl Default for LpBridgePolicy {
    fn default() -> Self {
        Self {
            scaling: ScalingMode::Equilibrated,
            crash: CrashMode::Auto,
            refactor: RefactorMode::Amortised,
            refactor_update_limit: PositiveCount::const_new(128),
            simplex_presolve: Switch::On,
            hypersparsity: Switch::On,
            bound_evaluation: BoundEvalMode::Direct,
            pivot_factor: PositiveCount::const_new(2),
            pivot_floor: PositiveCount::const_new(200),
            max_node_pivots: PositiveCount::const_new(50_000),
            node_work_cap: DetBudget::from_ticks(16),
            aux_settle_adopt_settled: Switch::On,
            row_scale_max_shift: ShiftCap::const_clamped(20),
        }
    }
}

/// Certification, leaf verification, and proof recording policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CertPolicy {
    /// Active verification/certification detail level.
    pub mode: CertifiedMode,
    /// Require exact dual/Farkas bound verification whenever closing a node.
    pub verify_closed_leaves: Switch,
    /// Require exact unscaled original-model verification for every candidate.
    pub verify_incumbents: Switch,
    /// Derive exact rational Farkas conflict proofs at dual infeasible/cutoff leaves.
    pub farkas_conflict_proofs: Switch,
}

/// Domain propagation, conflict learning, and branching kernel policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KernelPolicy {
    /// Enable 1-UIP learned conflict clauses and watched literal propagation.
    pub conflict_clauses: Switch,
    /// Enable exact objective-cutoff bound propagation across linear rows.
    pub objective_prop: Switch,
    /// Maximum stored learned clauses (including active global unit clauses).
    pub max_clauses: PositiveCount,
    /// Maximum literals permitted in a newly learned non-unit conflict clause.
    pub max_clause_width: PositiveCount,
    /// Deterministic work cap per conflict proof extraction pass.
    pub analysis_work_cap: DetBudget,
    /// Deterministic work cap per conflict propagation sweep.
    pub sweep_work_cap: DetBudget,
    /// Variable selection hybrid scoring rule.
    pub branching_mode: HybridBranchMode,
    /// Minimum observations on both child branches before reliability threshold triggers.
    pub branch_reliability: PositiveCount,
}

impl Default for KernelPolicy {
    fn default() -> Self {
        Self {
            conflict_clauses: Switch::On,
            objective_prop: Switch::On,
            max_clauses: PositiveCount::const_new(4_096),
            max_clause_width: PositiveCount::const_new(64),
            analysis_work_cap: DetBudget::from_sub_ticks(262_144),
            sweep_work_cap: DetBudget::from_sub_ticks(65_536),
            branching_mode: HybridBranchMode::ReliabilityConflictInference,
            branch_reliability: PositiveCount::const_new(4),
        }
    }
}

/// Deterministic clock pricing, smooth ROI scheduling, and execution policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExecutionPolicy {
    /// Deterministic PRNG seed for tie perturbation and heuristic diversification.
    pub seed: u64,
    /// Logical concurrency level.
    pub workers: WorkerCount,
    /// Optional global [`clock::DetClock`] work limit across all workers.
    pub work_limit: Option<DetBudget>,
    /// Target epoch synchronization slice per worker.
    pub epoch_slice: DetBudget,
    /// Minimum LP-work stabilization floor for adaptive ROI heuristic pacing.
    pub heur_roi_floor: DetBudget,
    /// Zero-success LP share threshold (per mille) triggering smooth heuristic throttle.
    pub heur_fail_share_per_mille: PerMille,
    /// Maximum exponential miss-backoff shift for heuristic throttling.
    pub heur_backoff_max_shift: ShiftCap,
    /// Global restart decision rule.
    pub restart_rule: RestartRule,
    /// Dense [`clock::DetClock`] sub-tick rates indexed by [`clock::CounterFamily::ALL`].
    pub sub_ticks_per_op: [u32; clock::CounterFamily::COUNT],
}

impl ExecutionPolicy {
    /// Builds [`clock::FamilyWeights`] from the configured per-family rates.
    #[must_use]
    pub const fn family_weights(&self) -> clock::FamilyWeights {
        clock::FamilyWeights::new(self.sub_ticks_per_op)
    }

    /// Validates execution and deterministic work parameters.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if self.epoch_slice.sub_ticks() == 0 {
            return Err(PolicyError::ZeroCount {
                field: "execution.epoch_slice",
            });
        }

        if let Some(limit) = self.work_limit
            && limit.sub_ticks() == 0
        {
            return Err(PolicyError::ZeroCount {
                field: "execution.work_limit",
            });
        }

        Ok(())
    }
}

impl Default for ExecutionPolicy {
    fn default() -> Self {
        Self {
            seed: 0x9E37_79B9_7F4A_7C15,
            workers: WorkerCount::ONE,
            work_limit: None,
            epoch_slice: DetBudget::from_sub_ticks(8_192),
            heur_roi_floor: DetBudget::from_sub_ticks(16_384),
            heur_fail_share_per_mille: PerMille::const_clamped(50),
            heur_backoff_max_shift: ShiftCap::const_clamped(5),
            restart_rule: RestartRule::WorkAndFixings,
            sub_ticks_per_op: clock::FamilyWeights::uniform().sub_ticks_per_op(),
        }
    }
}

/// Complete validated policy controlling every subsystem of `milp-mip`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MipPolicy {
    /// Primal presolve settings.
    pub presolve: PresolvePolicy,
    /// Symmetry detection and breaking settings.
    pub symmetry: SymmetryPolicy,
    /// Cutting-plane separation and smooth tail-off settings.
    pub cuts: CutsPolicy,
    /// Dual simplex relaxation and exact verification bridge settings.
    pub lp_bridge: LpBridgePolicy,
    /// Exact proof checking and certification settings.
    pub cert: CertPolicy,
    /// Constraint-programming kernel, conflict clause, and branching settings.
    pub kernel: KernelPolicy,
    /// Deterministic clock pricing, ROI pacing, and worker settings.
    pub execution: ExecutionPolicy,
}

impl MipPolicy {
    /// Validates cross-subsystem policy invariants.
    pub fn validate(&self) -> Result<(), PolicyError> {
        self.lp_bridge.validate()?;
        self.execution.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_simplex::policy as simplex_policy;

    use crate::policy;

    #[test]
    fn default_mip_policy_validates_and_uses_amortised_smooth_lp() {
        let mip = policy::MipPolicy::default();
        assert_eq!(mip.validate(), Ok(()));
        assert!(mip.cuts.tail_off_mode == policy::CutTailOffMode::ScaleAwareRelative);
        assert!(mip.lp_bridge.aux_settle_adopt_settled.is_on());

        let simplex = mip.lp_bridge.to_simplex_policy();
        assert_eq!(
            simplex.refactor.trigger,
            simplex_policy::RefactorTrigger::Amortised
        );
        assert_eq!(simplex.bound, simplex_policy::BoundEvaluationPolicy::Direct);
        assert_eq!(simplex.scaling.mode, simplex_policy::Scaling::Equilibrated);
    }

    #[test]
    fn invalid_pivot_range_and_zero_epoch_are_rejected() {
        let mut mip = policy::MipPolicy::default();
        mip.lp_bridge.pivot_floor = policy::PositiveCount::const_new(500);
        mip.lp_bridge.max_node_pivots = policy::PositiveCount::const_new(100);
        assert!(matches!(
            mip.validate(),
            Err(policy::PolicyError::InconsistentRange { .. })
        ));

        let exec = policy::ExecutionPolicy {
            epoch_slice: policy::DetBudget::ZERO,
            ..Default::default()
        };
        assert!(matches!(
            exec.validate(),
            Err(policy::PolicyError::ZeroCount { .. })
        ));
    }

    #[test]
    fn bounded_newtypes_enforce_limits_and_quantization() {
        assert!(policy::PerMille::new(1_000).is_ok());
        assert!(policy::PerMille::new(1_001).is_err());
        assert!(policy::RatioPpm::new(1_000_000).is_ok());
        assert!(policy::RatioPpm::new(1_000_001).is_err());
        assert!(policy::ShiftCap::new(30).is_ok());
        assert!(policy::ShiftCap::new(31).is_err());
        assert!(policy::WorkerCount::new(1).is_ok());
        assert!(policy::WorkerCount::new(0).is_err());
        assert!(policy::WorkerCount::new(1025).is_err());
        assert!(policy::PositiveCount::new(0, "x").is_err());

        let budget = policy::DetBudget::from_ticks(12);
        assert_eq!(budget.as_cap(), clock::QuantizedCap::from_ticks(12));
        assert!(budget.ticks_ceil() >= 12);

        let weights = policy::ExecutionPolicy::default().family_weights();
        assert_eq!(weights, clock::FamilyWeights::uniform());
    }
}
