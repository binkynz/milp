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
    /// A heuristic slot index fell outside `0..=max`.
    #[error("heuristic slot {slot} exceeds maximum {max}")]
    SlotOutOfRange {
        /// Supplied slot index.
        slot: u8,
        /// Inclusive upper bound.
        max: u8,
    },
    /// A heuristic slot bitmask set reserved bits beyond `slots`.
    #[error("heuristic mask {bits:#x} sets bits outside 0..{slots}")]
    MaskOutOfRange {
        /// Supplied bitmask.
        bits: u64,
        /// Number of valid slots.
        slots: usize,
    },
    /// A bounded `u64` parameter fell outside its allowed interval.
    #[error("{field} value {value} is outside range {min}..={max}")]
    U64OutOfRange {
        /// Policy field name.
        field: &'static str,
        /// Supplied value.
        value: u64,
        /// Inclusive lower bound.
        min: u64,
        /// Inclusive upper bound.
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

/// Tree node exploration priority rule.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NodeSelectionMode {
    /// Always expand the open node with the tightest global dual bound.
    BestBound,
    /// Prefer open nodes with the strongest integral objective estimate.
    BestEstimate,
    /// Alternate bounded local depth plunges with best-bound/estimate selection.
    #[default]
    HybridPlungeEstimate,
}

/// Multi-armed selection rule over primal diving strategies.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DiveBanditMode {
    /// Sliding-window upper confidence bound over recent normalized progress.
    #[default]
    SlidingWindowUcb,
    /// Fixed deterministic cycling across enabled diving arms.
    RoundRobin,
}

/// Post-search solution polishing gate.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PolishMode {
    /// Disable solution polishing completely.
    Off,
    /// Activate polishing automatically once configured gap or work triggers fire.
    #[default]
    Auto,
    /// Always reserve a bounded polish pass when an incumbent is present.
    On,
}

/// Lexicographic progression rule when a priority level terminates unsettled.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum UnsettledExactMode {
    /// Stop lexicographic progression immediately to preserve exact settledness.
    #[default]
    Stop,
    /// Drop downstream objective hold constraints and report non-exact continuation.
    DropHold,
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

/// Total number of slots in [`crate::heur::HeuristicLedger`] (`0` = global aggregate, `1..=48` = rules).
pub const HEURISTIC_SLOT_COUNT: usize = 49;

/// Checked primal heuristic ledger slot index in `0..=48`.
///
/// Slot `0` aggregates global primal heuristic work while slots `1..=48` identify
/// individual heuristics and sub-MIP lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeuristicSlot(u8);

impl HeuristicSlot {
    /// Reserved global aggregate ledger slot (`0`).
    pub const GLOBAL: Self = Self(0);
    /// Minimum valid slot index (`0`).
    pub const MIN: u8 = 0;
    /// Maximum valid slot index (`48`).
    pub const MAX: u8 = 48;

    /// Constructs a checked heuristic slot in `0..=48`.
    pub const fn new(slot: u8) -> Result<Self, PolicyError> {
        if slot > Self::MAX {
            return Err(PolicyError::SlotOutOfRange {
                slot,
                max: Self::MAX,
            });
        }

        Ok(Self(slot))
    }

    /// Clamping compile-time helper for slot constants.
    #[must_use]
    pub const fn const_clamped(slot: u8) -> Self {
        if slot > Self::MAX {
            Self(Self::MAX)
        } else {
            Self(slot)
        }
    }

    /// Returns the raw `u8` slot identifier in `0..=48`.
    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }

    /// Returns the canonical array index in `0..HEURISTIC_SLOT_COUNT`.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl Default for HeuristicSlot {
    fn default() -> Self {
        Self::GLOBAL
    }
}

/// Validated bitmask covering the 49-slot heuristic ledger (`0..49`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeuristicMask(u64);

impl HeuristicMask {
    /// Bitmask of all representable slots `0..49`.
    pub const VALID_BITS: u64 = (1_u64 << HEURISTIC_SLOT_COUNT) - 1;
    /// Empty bitmask selecting no slots.
    pub const EMPTY: Self = Self(0);

    /// Constructs a validated heuristic slot bitmask rejecting reserved upper bits.
    pub const fn new(bits: u64) -> Result<Self, PolicyError> {
        if (bits & !Self::VALID_BITS) != 0 {
            return Err(PolicyError::MaskOutOfRange {
                bits,
                slots: HEURISTIC_SLOT_COUNT,
            });
        }

        Ok(Self(bits))
    }

    /// Inserts `slot` into the bitmask.
    #[must_use]
    pub const fn with_slot(self, slot: HeuristicSlot) -> Self {
        Self(self.0 | (1_u64 << slot.get()))
    }

    /// Returns `true` when `slot` is set in the mask.
    #[must_use]
    pub const fn contains(self, slot: HeuristicSlot) -> bool {
        (self.0 & (1_u64 << slot.get())) != 0
    }

    /// Returns the validated `u64` bitmask value.
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }
}

impl Default for HeuristicMask {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Checked scaling multiplier in per-mille units (`0..=10_000`, i.e., `0.0x..=10.0x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScalePerMille(u32);

impl ScalePerMille {
    /// Zero multiplier (`0.0x`).
    pub const ZERO: Self = Self(0);
    /// Half multiplier (`0.5x`).
    pub const HALF: Self = Self(500);
    /// Unit multiplier (`1.0x`).
    pub const ONE: Self = Self(1_000);
    /// Double multiplier (`2.0x`).
    pub const DOUBLE: Self = Self(2_000);
    /// Minimum allowed value (`0`).
    pub const MIN: u32 = 0;
    /// Maximum allowed value (`10_000`).
    pub const MAX: u32 = 10_000;

    /// Constructs a checked multiplier in `0..=10_000`.
    pub const fn new(value: u32, field: &'static str) -> Result<Self, PolicyError> {
        if value > Self::MAX {
            return Err(PolicyError::CountOutOfRange {
                field,
                value,
                min: Self::MIN,
                max: Self::MAX,
            });
        }

        Ok(Self(value))
    }

    /// Clamping compile-time helper for multiplier defaults.
    #[must_use]
    pub const fn const_clamped(value: u32) -> Self {
        if value > Self::MAX {
            Self(Self::MAX)
        } else {
            Self(value)
        }
    }

    /// Returns the multiplier in per-mille (`1_000 == 1.0x`).
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for ScalePerMille {
    fn default() -> Self {
        Self::ONE
    }
}

/// Bounded tree storage soft memory limit in bytes (`16 MiB..=256 GiB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TreeMemoryBytes(u64);

impl TreeMemoryBytes {
    /// Minimum supported soft memory limit (`16 MiB`).
    pub const MIN: u64 = 16 * 1024 * 1024;
    /// Default soft memory limit (`4 GiB`).
    pub const DEFAULT_4_GIB: Self = Self(4 * 1024 * 1024 * 1024);
    /// Maximum supported soft memory limit (`256 GiB`).
    pub const MAX: u64 = 256 * 1024 * 1024 * 1024;

    /// Constructs a checked tree memory limit within `16 MiB..=256 GiB`.
    pub const fn new(bytes: u64) -> Result<Self, PolicyError> {
        if bytes < Self::MIN || bytes > Self::MAX {
            return Err(PolicyError::U64OutOfRange {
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

/// Primal presolve and constraint-normalization policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PresolvePolicy {
    /// Master switch for presolve execution prior to LP solving.
    pub enabled: Switch,
    /// Maximum reduction passes per presolve cycle.
    pub rounds: PositiveCount,
    /// Minimum completed presolve rounds before `least_removed_per_mille` stops further rounds.
    pub min_rounds_before_least: PositiveCount,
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
    /// Solve disconnected trivial component blocks directly in exact arithmetic during presolve.
    pub trivial_block_solve: Switch,
    /// Retain partial reductions cleanly without destructive rollbacks.
    pub partial_crush_no_rollback: Switch,
}

impl Default for PresolvePolicy {
    fn default() -> Self {
        Self {
            enabled: Switch::On,
            rounds: PositiveCount::const_new(32),
            min_rounds_before_least: PositiveCount::const_new(2),
            effort_factor: PositiveCount::const_new(16),
            effort_decay_per_mille: PerMille::const_clamped(500),
            least_removed_per_mille: PerMille::const_clamped(100),
            strengthen: Switch::On,
            structure: Switch::On,
            indicator: IndicatorPresolveMode::SixPhase,
            big_m_numeric_limit: PositiveU64::const_new(1_000_000),
            trivial_block_solve: Switch::On,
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
            detection_budget: DetBudget::from_ticks(976),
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
            family_bits: 0x0ff,
            root_fixing: Switch::On,
            root_rounds: BoundCount::const_new(16),
            node_rounds: BoundCount::const_new(1),
            node_max_depth: BoundCount::const_new(4),
            min_ortho_per_mille: PerMille::const_clamped(100),
            tail_off_mode: CutTailOffMode::ScaleAwareRelative,
            tail_off_rel_ppm: RatioPpm::const_clamped(1_000),
            stagnation_rounds: PositiveCount::const_new(2),
            budget_cuts_cap: PositiveCount::const_new(64),
            budget_nnz_mult: PositiveCount::const_new(8),
            work_cap_multiple: PositiveCount::const_new(2),
            work_cap_floor: DetBudget::from_ticks(64),
            tighten_pass_trigger_coeff: PositiveU64::const_new(10_000),
            wide_dynamism_guard: PositiveU64::const_new(100_000),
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
            crash: CrashMode::Off,
            refactor: RefactorMode::Amortised,
            hypersparsity: Switch::On,
            bound_evaluation: BoundEvalMode::Direct,
            pivot_factor: PositiveCount::const_new(10),
            pivot_floor: PositiveCount::const_new(200),
            max_node_pivots: PositiveCount::const_new(50_000),
            node_work_cap: DetBudget::from_ticks(4_096),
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
    /// Maximum stored learned clauses (including active global unit clauses).
    pub max_clauses: PositiveCount,
    /// Maximum literals permitted in a newly learned non-unit conflict clause.
    pub max_clause_width: PositiveCount,
}

impl Default for KernelPolicy {
    fn default() -> Self {
        Self {
            conflict_clauses: Switch::On,
            max_clauses: PositiveCount::const_new(4_096),
            max_clause_width: PositiveCount::const_new(64),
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
            restart_rule: RestartRule::WorkAndFixings,
            sub_ticks_per_op: clock::FamilyWeights::default().sub_ticks_per_op(),
        }
    }
}

/// Strong-branching probe and lookahead relaxation policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct BranchProbePolicy {
    /// Exactness level requested during strong-branching probes (defaults to
    /// [`BoundEvalMode::Direct`]).
    pub bound_mode: BoundEvalMode,
    /// Baseline pivot budget allocated per strong-branching probe.
    pub base_pivots: PositiveCount,
    /// Maximum pivot budget allocated per strong-branching probe.
    pub max_pivots: PositiveCount,
    /// Maximum unimproved candidates examined during one strong-branching sweep.
    pub lookahead_cap: PositiveCount,
}

impl BranchProbePolicy {
    /// Validates pivot ordering invariants (`base_pivots <= max_pivots`).
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if self.base_pivots.get() > self.max_pivots.get() {
            return Err(PolicyError::InconsistentRange {
                field: "branch.probe base_pivots..=max_pivots",
                min: self.base_pivots.get() as u64,
                max: self.max_pivots.get() as u64,
            });
        }

        Ok(())
    }
}

impl Default for BranchProbePolicy {
    fn default() -> Self {
        Self {
            bound_mode: BoundEvalMode::Direct,
            base_pivots: PositiveCount::const_new(32),
            max_pivots: PositiveCount::const_new(96),
            lookahead_cap: PositiveCount::const_new(8),
        }
    }
}

/// Cross-node zero-gain backoff policy for strong branching.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SbBackoffPolicy {
    /// Enable exponential node-cooldown backoff after consecutive zero-gain rounds.
    pub enabled: Switch,
    /// Consecutive zero-gain strong-branching rounds before cooldown activates.
    pub zero_gain_trigger_rounds: PositiveCount,
    /// Initial cooldown duration in explored nodes.
    pub base_cooldown_nodes: PositiveCount,
    /// Maximum binary shift exponent capping exponential cooldown growth.
    pub max_shift: ShiftCap,
}

impl Default for SbBackoffPolicy {
    fn default() -> Self {
        Self {
            enabled: Switch::On,
            zero_gain_trigger_rounds: PositiveCount::const_new(4),
            base_cooldown_nodes: PositiveCount::const_new(4),
            max_shift: ShiftCap::const_clamped(5),
        }
    }
}

/// Linear hybrid variable-selection scoring policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct BranchScoringPolicy {
    /// Active branching scoring rule.
    pub mode: HybridBranchMode,
    /// Minimum observations per branch direction before pseudocost reliability triggers.
    pub reliability_threshold: PositiveCount,
    /// Linear weight placed on normalized conflict activity in hybrid scoring.
    pub conflict_weight_per_mille: PerMille,
    /// Linear weight placed on propagation inference gain in hybrid scoring.
    pub inference_weight_per_mille: PerMille,
    /// Honor model-supplied variable branching priority classes.
    pub honor_priority_orders: Switch,
}

impl Default for BranchScoringPolicy {
    fn default() -> Self {
        Self {
            mode: HybridBranchMode::ReliabilityConflictInference,
            reliability_threshold: PositiveCount::const_new(4),
            conflict_weight_per_mille: PerMille::const_clamped(250),
            inference_weight_per_mille: PerMille::const_clamped(150),
            honor_priority_orders: Switch::On,
        }
    }
}

/// Open-node queue selection and plunging policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct NodeSelectionPolicy {
    /// Global open-node ordering strategy.
    pub mode: NodeSelectionMode,
    /// Maximum consecutive depth-first plunge steps before an incumbent is found.
    pub pre_incumbent_plunge_limit: PositiveCount,
    /// Maximum consecutive depth-first plunge steps after an incumbent exists.
    pub post_incumbent_plunge_limit: PositiveCount,
}

impl Default for NodeSelectionPolicy {
    fn default() -> Self {
        Self {
            mode: NodeSelectionMode::HybridPlungeEstimate,
            pre_incumbent_plunge_limit: PositiveCount::const_new(48),
            post_incumbent_plunge_limit: PositiveCount::const_new(2),
        }
    }
}

/// Variable branching, strong-branching probe, and node-selection policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct BranchPolicy {
    /// Strong-branching probe and lookahead controls.
    pub probe: BranchProbePolicy,
    /// Zero-gain strong-branching cooldown controls.
    pub sb_backoff: SbBackoffPolicy,
    /// Hybrid scoring and priority-order controls.
    pub scoring: BranchScoringPolicy,
    /// Open-node queue and plunging controls.
    pub node_selection: NodeSelectionPolicy,
}

impl BranchPolicy {
    /// Validates cross-field branching policy invariants.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        self.probe.validate()
    }
}

/// Return-on-investment budget policy governing the 49-slot [`crate::heur::HeuristicLedger`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LedgerPolicy {
    /// Maximum share of global node work allocated across all primal heuristics.
    pub global_share_per_mille: PerMille,
    /// Minimum initial deterministic surplus budget on a slot's first invocation.
    pub first_call_min_surplus: DetBudget,
    /// Historical average work multiplier permitted on subsequent calls (`1_000 == 1.0x`).
    pub repeat_avg_mult: ScalePerMille,
    /// Fraction of cumulative LP work allowed per individual heuristic invocation.
    pub invocation_share_per_mille: PerMille,
    /// Signed negative relative gap threshold (`gap < -threshold`) treated as closed (`0x`).
    pub closed_gap_neg_per_mille: PerMille,
    /// Relative gap threshold (`gap > threshold`) unlocking the wide-gap boost multiplier.
    pub wide_gap_per_mille: PerMille,
    /// Wide-gap budget multiplier (`1_000 == 1.0x`).
    pub wide_gap_mult: ScalePerMille,
    /// Bitmask of slots receiving priority ROI amplification.
    pub priority_boost_slots: HeuristicMask,
    /// Priority slot budget multiplier (`1_000 == 1.0x`).
    pub priority_boost_mult: ScalePerMille,
    /// Tree node scale controlling smooth decay from root heuristic budgets to tree search.
    pub root_decay_nodes: PositiveCount,
    /// Baseline root-node heuristic budget floor.
    pub root_base_budget: DetBudget,
    /// Integer column density threshold unlocking smooth heavy-integer budget scaling.
    pub heavy_int_density_per_mille: PerMille,
    /// Maximum binary shift exponent for per-slot consecutive miss backoff.
    pub miss_backoff_max_shift: ShiftCap,
}

impl LedgerPolicy {
    /// Validates deterministic work floor invariants for ledger allowance computation.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if self.first_call_min_surplus.sub_ticks() == 0 {
            return Err(PolicyError::ZeroCount {
                field: "heur.ledger.first_call_min_surplus",
            });
        }

        if self.root_base_budget.sub_ticks() == 0 {
            return Err(PolicyError::ZeroCount {
                field: "heur.ledger.root_base_budget",
            });
        }

        Ok(())
    }
}

impl Default for LedgerPolicy {
    fn default() -> Self {
        Self {
            global_share_per_mille: PerMille::const_clamped(150),
            first_call_min_surplus: DetBudget::from_ticks(12),
            repeat_avg_mult: ScalePerMille::DOUBLE,
            invocation_share_per_mille: PerMille::const_clamped(200),
            closed_gap_neg_per_mille: PerMille::const_clamped(100),
            wide_gap_per_mille: PerMille::const_clamped(200),
            wide_gap_mult: ScalePerMille::DOUBLE,
            priority_boost_slots: HeuristicMask::EMPTY,
            priority_boost_mult: ScalePerMille::DOUBLE,
            root_decay_nodes: PositiveCount::const_new(1_000),
            root_base_budget: DetBudget::from_ticks(128),
            heavy_int_density_per_mille: PerMille::const_clamped(900),
            miss_backoff_max_shift: ShiftCap::const_clamped(5),
        }
    }
}

/// LP diving bandit and feasibility pump heuristic controls.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct DiveAndPumpPolicy {
    /// Selection strategy across diving rules.
    pub bandit_mode: DiveBanditMode,
    /// Sliding-window size for UCB reward aggregation.
    pub bandit_window: PositiveCount,
    /// Exploration bonus coefficient in per-mille units (`1_414` ≈ `sqrt(2)`).
    pub bandit_exploration_per_mille: ScalePerMille,
    /// Enable linear feasibility pump rounds at root and restarts.
    pub feasibility_pump_enabled: Switch,
    /// Maximum pump projection-and-rounding iterations per pass.
    pub feasibility_pump_rounds: PositiveCount,
    /// Optional maximum branching depth explored inside a single LP dive (`None` = clock-bounded).
    pub dive_max_depth: Option<PositiveCount>,
    /// Relaxation exactness used while steering internal dive steps (all candidate
    /// solutions still undergo full original-model exact checks before acceptance).
    pub dive_lp_bound_mode: BoundEvalMode,
}

impl Default for DiveAndPumpPolicy {
    fn default() -> Self {
        Self {
            bandit_mode: DiveBanditMode::SlidingWindowUcb,
            bandit_window: PositiveCount::const_new(32),
            bandit_exploration_per_mille: ScalePerMille::const_clamped(1_414),
            feasibility_pump_enabled: Switch::On,
            feasibility_pump_rounds: PositiveCount::const_new(2_000),
            dive_max_depth: None,
            dive_lp_bound_mode: BoundEvalMode::SteeringOnly,
        }
    }
}

/// Large-neighborhood search and auxiliary sub-MIP heuristic controls.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SubMipPolicy {
    /// Master enable switch for auxiliary sub-MIP heuristics.
    pub enabled: Switch,
    /// Enable relaxation-induced neighborhood search (RINS).
    pub rins_enabled: Switch,
    /// Enable incumbent-pool crossover neighborhood search.
    pub crossover_enabled: Switch,
    /// Enable distance-induced neighborhood search (DINS).
    pub dins_enabled: Switch,
    /// Enable local branching Hamming-neighborhood search.
    pub local_branching_enabled: Switch,
    /// Enable relaxation-enforced neighborhood search (RENS) prior to incumbent discovery.
    pub rens_enabled: Switch,
    /// Enable bounded shallow strong branching inside auxiliary sub-MIPs
    /// rather than relying solely on pseudocost branching.
    pub submip_strong_branching: Switch,
    /// Node ceiling per sub-MIP solve.
    pub submip_node_limit: PositiveCount,
    /// Deterministic work ceiling per sub-MIP solve.
    pub submip_work_cap: DetBudget,
    /// Minimum variable fixing fraction required to launch LNS sub-MIPs without column cliffs.
    pub min_fixing_ratio_per_mille: PerMille,
    /// Exempt LNS heuristics uniformly from global dual stagnation resets.
    pub lns_dual_reset_exempt: Switch,
}

impl SubMipPolicy {
    /// Validates auxiliary sub-MIP budget limits.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if self.enabled.is_on() && self.submip_work_cap.sub_ticks() == 0 {
            return Err(PolicyError::ZeroCount {
                field: "heur.submip.submip_work_cap",
            });
        }

        Ok(())
    }
}

impl Default for SubMipPolicy {
    fn default() -> Self {
        Self {
            enabled: Switch::On,
            rins_enabled: Switch::On,
            crossover_enabled: Switch::On,
            dins_enabled: Switch::On,
            local_branching_enabled: Switch::On,
            rens_enabled: Switch::On,
            submip_strong_branching: Switch::On,
            submip_node_limit: PositiveCount::const_new(500),
            // 1 tick = 1,024 WU, so 2,048 ticks = 2,097,152 WU.
            submip_work_cap: DetBudget::from_ticks(2_048),
            min_fixing_ratio_per_mille: PerMille::const_clamped(250),
            lns_dual_reset_exempt: Switch::On,
        }
    }
}

/// Primal heuristic suite, 49-slot ledger, diving bandit, and LNS sub-MIP policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurPolicy {
    /// Master enable switch for all primal heuristics.
    pub enabled: Switch,
    /// Enable trivial pre-LP construction heuristics before root LP solves.
    pub pre_lp_enabled: Switch,
    /// Skip redundant pre-LP construction heuristics when an incumbent is already known
    /// (for instance from warm starts or an earlier lexicographic objective level).
    pub pre_lp_skip_when_incumbent_present: Switch,
    /// Enable bounded end-of-search solution polishing sub-MIPs.
    pub polish_submip_enabled: Switch,
    /// Deterministic ROI accounting rules over the 49-slot heuristic ledger.
    pub ledger: LedgerPolicy,
    /// Diving multi-armed bandit and feasibility pump parameters.
    pub dive_and_pump: DiveAndPumpPolicy,
    /// LNS and sub-MIP parameters.
    pub submip: SubMipPolicy,
}

impl HeurPolicy {
    /// Validates primal heuristic ledger and sub-MIP limits.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if let Err(err) = self.ledger.validate() {
            return Err(err);
        }

        if let Err(err) = self.submip.validate() {
            return Err(err);
        }

        Ok(())
    }
}

impl Default for HeurPolicy {
    fn default() -> Self {
        Self {
            enabled: Switch::On,
            pre_lp_enabled: Switch::On,
            pre_lp_skip_when_incumbent_present: Switch::On,
            polish_submip_enabled: Switch::On,
            ledger: LedgerPolicy::default(),
            dive_and_pump: DiveAndPumpPolicy::default(),
            submip: SubMipPolicy::default(),
        }
    }
}

/// Size-relative deterministic work limit of one pre-LP pipeline stage.
///
/// The limit is the affine function `base + per_nnz * nnz + per_integer * integers` in
/// deterministic work units, so a stage's effort grows smoothly with the model instead of
/// stopping at an absolute ceiling or a dimension cutoff.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PreLpStageLimit {
    /// Work units granted independent of size, covering each stage's fixed setup cost.
    pub base_work_units: BoundCount,
    /// Work units granted per structural nonzero.
    pub work_per_nnz: BoundCount,
    /// Work units granted per integer column.
    pub work_per_integer: BoundCount,
}

impl PreLpStageLimit {
    /// Builds a stage limit from its fixed, per-nonzero, and per-integer work terms.
    #[must_use]
    pub const fn new(base_work_units: u32, work_per_nnz: u32, work_per_integer: u32) -> Self {
        Self {
            base_work_units: BoundCount::const_new(base_work_units),
            work_per_nnz: BoundCount::const_new(work_per_nnz),
            work_per_integer: BoundCount::const_new(work_per_integer),
        }
    }

    /// Returns the stage limit in deterministic sub-ticks for a model with `nnz` structural
    /// nonzeros and `integers` integer columns.
    #[must_use]
    pub const fn sub_ticks(self, nnz: u64, integers: u64) -> u64 {
        let work_units = (self.base_work_units.get() as u64)
            .saturating_add((self.work_per_nnz.get() as u64).saturating_mul(nnz))
            .saturating_add((self.work_per_integer.get() as u64).saturating_mul(integers));

        clock::DetClock::work_units_to_sub_ticks(work_units)
    }

    const fn validate(self, field: &'static str) -> Result<(), PolicyError> {
        if self.base_work_units.get() == 0
            && self.work_per_nnz.get() == 0
            && self.work_per_integer.get() == 0
        {
            return Err(PolicyError::ZeroCount { field });
        }

        Ok(())
    }
}

/// Pre-LP primal pipeline run while no incumbent is known.
///
/// Stages run in a fixed canonical order (cheap box/lock rounding points with one-opt
/// repair, fix-and-propagate, rapid constructive search, then jump/walk repair) and the
/// sequential phase stops at the first verified incumbent. Each stage owns a size-relative
/// [`PreLpStageLimit`]; global work limits are checked between stages.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct BeforeLpGatePolicy {
    /// Enable the pre-LP primal pipeline.
    pub enabled: Switch,
    /// Skip the pre-LP pipeline whenever a valid incumbent already exists.
    pub skip_when_incumbent_present: Switch,
    /// Maximum concurrent workers executing the jobs of one pre-LP stage.
    pub max_race_workers: WorkerCount,
    /// Limit of the initial root bound propagation that derives implied fixings.
    ///
    /// Every stage limit below is priced the same way: count the operations one pass of each
    /// of the stage's jobs charges per nonzero (rows and columns are bounded by the nonzeros
    /// of a model without empty rows or columns) under the default family weights, where a
    /// Propagation operation costs `0.1875` work units, a Polish operation `0.078`, and a Scan
    /// operation `0.031`. A stage splits its limit evenly across its jobs, so its per-nonzero
    /// term is the job count times the most expensive job's pass. Three building blocks recur:
    ///
    /// - setup: the propagator build plus the trail build, about `7` Scan operations per
    ///   nonzero (`0.22` work units);
    /// - root sweep: one fixpoint sweep from the full root queue, `rows + cols + 2 * nnz`
    ///   Propagation operations, at most `4` per nonzero (`0.75` work units);
    /// - repair: the incremental row-activity build and two interval sweep passes, one Scan
    ///   and four Polish operations per nonzero (`0.35` work units).
    ///
    /// This stage is one root sweep alone (`0.75` work units per nonzero; setup is charged
    /// before the stage frame opens), so `1` per nonzero covers it with margin.
    pub propagation: PreLpStageLimit,
    /// Limit of the box/lock rounding and one-opt repair stage.
    ///
    /// The default grants `6` work units per nonzero for two jobs (`3` each). Lock rounding
    /// caps its own initial root sweep at a quarter of its frame, so the sweep (`0.75` work
    /// units per nonzero) completes only in a frame of at least `3` per nonzero; the rest of
    /// its pass (setup `0.22`, one rounding mode whose propagation it limits to about one work
    /// unit per nonzero, repair `0.35`) fits in the remaining three quarters. Interval sweep
    /// repair (setup, root sweep, repair: `1.3` per nonzero) fits inside the same share. The
    /// per-integer term (`1` per job) pays for ranking the integer columns (a sort costing
    /// about `log2(integers)` Scan operations each) and one rounding decision per column.
    pub box_repair: PreLpStageLimit,
    /// Limit of the fix-and-propagate stage (including its partial-fixing sub-MIP).
    ///
    /// The default grants `6` work units per nonzero, priced from what one fix-and-propagate
    /// pass charges. Fixing every integer column once touches each nonzero in one activity
    /// update, one requeue and dequeue of its row, and one rescan of that row's terms; a
    /// refuted first value repeats that work and adds the rollback restore. On sparse rows
    /// this is about `11` to `14` Propagation operations, or `2` to `2.6` work units, per
    /// nonzero per pass. The stage splits its limit evenly between its two jobs (lock fixing
    /// and dependency-graph fixing), so `6` per nonzero leaves each job at least one full pass
    /// after its `O(nnz)` propagator and trail setup (covered by the fixed base). The
    /// per-integer term pays for per-decision bookkeeping (trail push, structure dequeue,
    /// candidate pick).
    pub fix_propagate: PreLpStageLimit,
    /// Limit of the rapid constructive search stage.
    ///
    /// The default grants `4` work units per nonzero for three jobs (rapid clique search,
    /// set-cover construction, shift-and-propagate), so `1.33` each. None of them refutes
    /// values in its main pass: each column is fixed once, by a decision or by propagation,
    /// so the initial root sweep and the descent together update each nonzero's row activity
    /// once and requeue, dequeue, and rescan its row about once (`4` Propagation operations,
    /// `0.75` work units). Adding the repair or verification of the final point (`0.35`) and,
    /// for rapid clique search, its clause bookkeeping (one degree update per assigned clause
    /// literal plus heap pops, a few Polish operations, about `0.2` work units) gives about
    /// `1.3` work units per nonzero per pass after setup, which the fixed base and the
    /// per-integer term cover. One rapid clique pass measured `0.6` to `1.33` work units per
    /// nonzero on set-partitioning and coloring models, so each job's `1.33` share holds one
    /// full pass. The per-integer term pays for the per-column branching choice of each job.
    pub constructive: PreLpStageLimit,
    /// Limit of the jump/walk repair stage.
    ///
    /// Feasibility jump is a local search priced in Polish operations: one sweep that
    /// evaluates and applies a jump for every column touches each nonzero about four times
    /// (score and update of each incident row, `0.31` work units). The default `2` per nonzero
    /// therefore grants a single job several sweeps, which a local search needs to escape its
    /// first plateau.
    pub walk_repair: PreLpStageLimit,
    /// Fix-and-propagate attempts on an all-integer model; the attempts actually made scale
    /// with the integer fraction of the columns (fewer on mostly continuous models).
    pub fix_propagate_max_attempts: PositiveCount,
}

impl BeforeLpGatePolicy {
    /// Validates that every stage limit grants positive work.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if let Err(err) = self
            .propagation
            .validate("search.before_lp_gate.propagation")
        {
            return Err(err);
        }
        if let Err(err) = self.box_repair.validate("search.before_lp_gate.box_repair") {
            return Err(err);
        }
        if let Err(err) = self
            .fix_propagate
            .validate("search.before_lp_gate.fix_propagate")
        {
            return Err(err);
        }
        if let Err(err) = self
            .constructive
            .validate("search.before_lp_gate.constructive")
        {
            return Err(err);
        }
        if let Err(err) = self
            .walk_repair
            .validate("search.before_lp_gate.walk_repair")
        {
            return Err(err);
        }

        Ok(())
    }
}

impl Default for BeforeLpGatePolicy {
    fn default() -> Self {
        Self {
            enabled: Switch::On,
            skip_when_incumbent_present: Switch::On,
            max_race_workers: WorkerCount::const_clamped(4),
            propagation: PreLpStageLimit::new(1_024, 1, 0),
            box_repair: PreLpStageLimit::new(2_048, 6, 2),
            fix_propagate: PreLpStageLimit::new(16_384, 6, 4),
            constructive: PreLpStageLimit::new(8_192, 4, 2),
            walk_repair: PreLpStageLimit::new(8_192, 2, 2),
            fix_propagate_max_attempts: PositiveCount::const_new(5),
        }
    }
}

/// Share of the root heuristic phase anchor granted to one root heuristic role.
///
/// A role receives `phase_anchor * weight_per_mille / 1000`, bounded by the cap matching the
/// incumbent state. The same share is used whether the role runs on the main thread or on a
/// concurrent worker, so one and many threads give every role the same effort.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RootRoleShare {
    /// Fraction of the root heuristic phase anchor granted to the role.
    pub weight_per_mille: PerMille,
    /// Upper bound on the role's share while no incumbent is known.
    pub cap_without_incumbent: DetBudget,
    /// Upper bound on the role's share once an incumbent is known.
    pub cap_with_incumbent: DetBudget,
}

impl RootRoleShare {
    /// Builds a role share from a per-mille weight and incumbent-state caps in whole ticks.
    #[must_use]
    pub const fn new(weight_per_mille: u32, cap_without_ticks: u64, cap_with_ticks: u64) -> Self {
        Self {
            weight_per_mille: PerMille::const_clamped(weight_per_mille),
            cap_without_incumbent: DetBudget::from_ticks(cap_without_ticks),
            cap_with_incumbent: DetBudget::from_ticks(cap_with_ticks),
        }
    }

    /// Returns the role's share of `phase_anchor_sub_ticks` under the given incumbent state.
    #[must_use]
    pub const fn share_sub_ticks(self, phase_anchor_sub_ticks: u64, has_incumbent: bool) -> u64 {
        let weighted =
            phase_anchor_sub_ticks.saturating_mul(self.weight_per_mille.get() as u64) / 1_000;
        let cap = if has_incumbent {
            self.cap_with_incumbent.sub_ticks()
        } else {
            self.cap_without_incumbent.sub_ticks()
        };
        if weighted < cap { weighted } else { cap }
    }
}

/// Root (stage-4) primal heuristic roles run after the root LP.
///
/// Every role is sized from one anchor (the gap-scaled root heuristic phase budget), never
/// by dividing a phase budget across worker threads.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct RootRolePolicy {
    /// LP rounding plus constructive rules (including the fix-and-propagate and rapid
    /// constructive rules while no incumbent is known).
    pub constructive: RootRoleShare,
    /// Feasibility jump (no incumbent) or objective-cutoff jump (incumbent).
    pub jump: RootRoleShare,
    /// Fractional LP diving.
    pub dive_fractional: RootRoleShare,
    /// Feasibility pump.
    pub pump: RootRoleShare,
    /// Fraction of the anchor granted to the RENS/RINS/proximity sub-MIP role.
    pub lns_weight_per_mille: PerMille,
    /// Secondary LP diving (coefficient without incumbent, line search with incumbent).
    pub dive_secondary: RootRoleShare,
    /// Fraction of the anchor granted to the crossover/DINS sub-MIP role.
    pub crossover_weight_per_mille: PerMille,
}

impl Default for RootRolePolicy {
    fn default() -> Self {
        Self {
            constructive: RootRoleShare::new(120, 320, 320),
            jump: RootRoleShare::new(140, 1_024, 512),
            dive_fractional: RootRoleShare::new(180, 768, 768),
            pump: RootRoleShare::new(180, 2_048, 512),
            lns_weight_per_mille: PerMille::const_clamped(120),
            dive_secondary: RootRoleShare::new(60, 384, 384),
            crossover_weight_per_mille: PerMille::const_clamped(50),
        }
    }
}

/// Root cut-loop controller and Node-0-to-branching handoff policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutLoopPolicy {
    /// Baseline adaptive cut pass limit before considering deeper passes.
    pub adaptive_root_pass_base: PositiveCount,
    /// Multiplier applied to root pass caps after a restart.
    pub adaptive_root_pass_restart_mult: PositiveCount,
    /// Equality row ratio threshold classifying equality-heavy constraint regimes.
    pub regime_eq_ratio_per_mille: PerMille,
    /// Integer variable ratio threshold classifying integer-rich regimes.
    pub regime_int_ratio_per_mille: PerMille,
    /// Multiplier for low-fractionality / sparse cut regimes.
    pub regime_nonfrac_mult: PositiveCount,
    /// Reset root tail-off flags upon entering tree branching so local cut control stays unbiased.
    pub zero_root_flags_on_branch_entry: Switch,
    /// Defer age-based cut pool purging until after the next LP re-optimization confirms activity.
    pub defer_purge_to_next_round: Switch,
    /// Safety cap on lazy-constraint separation rounds at root Node 0.
    pub lazy_cut_root_rounds_cap: PositiveCount,
    /// Pool size threshold engaging stricter orthogonality and efficacy filtering.
    pub oversize_pool_trigger: PositiveCount,
    /// Minimum pairwise orthogonality required under oversize pool filtering.
    pub oversize_min_ortho_per_mille: PerMille,
    /// Required efficacy multiplier above baseline cut violation threshold.
    pub oversize_efficacy_mult: PositiveCount,
}

impl Default for CutLoopPolicy {
    fn default() -> Self {
        Self {
            adaptive_root_pass_base: PositiveCount::const_new(16),
            adaptive_root_pass_restart_mult: PositiveCount::const_new(2),
            regime_eq_ratio_per_mille: PerMille::const_clamped(900),
            regime_int_ratio_per_mille: PerMille::const_clamped(300),
            regime_nonfrac_mult: PositiveCount::const_new(1),
            zero_root_flags_on_branch_entry: Switch::On,
            defer_purge_to_next_round: Switch::On,
            lazy_cut_root_rounds_cap: PositiveCount::const_new(64),
            oversize_pool_trigger: PositiveCount::const_new(10_000),
            oversize_min_ortho_per_mille: PerMille::const_clamped(660),
            oversize_efficacy_mult: PositiveCount::const_new(50),
        }
    }
}

/// Deterministic parallel root search coordinator policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ParRootPolicy {
    /// Enable parallel root cut/heuristic/aux-LP coordination when multiple workers are configured.
    pub enabled: Switch,
    /// Complete the initial root LP solve before fanning out root workers.
    pub initial_lp_before_spawn: Switch,
    /// Maximum synchronized parallel root rounds.
    pub max_rounds: PositiveCount,
    /// Maximum concurrent diving workers spawned during root search.
    pub dive_max_workers: WorkerCount,
    /// Enable parallel auxiliary primal/barrier LP relaxation lanes during root epochs.
    pub aux_lp_enabled: Switch,
    /// Merge parallel root worker deltas strictly in canonical worker-ordinal order.
    pub canonical_ordinal_merge: Switch,
    /// Primary global fixing fraction triggering root restart consideration.
    pub restart_fixing_ratio_per_mille: PerMille,
    /// Minor global fixing fraction combined with `restart_fixing_minor_offset`.
    pub restart_fixing_minor_per_mille: PerMille,
    /// Fixed minimum number of tightened global bounds paired with minor ratio trigger.
    pub restart_fixing_minor_offset: BoundCount,
    /// Guard parallel non-binary cut dissemination against excessive coefficient dynamism.
    pub nonbin_cut_guard: Switch,
    /// Maximum coefficient dynamism binary shift permitted for non-binary global cuts.
    pub nonbin_cut_max_shift: ShiftCap,
}

impl Default for ParRootPolicy {
    fn default() -> Self {
        Self {
            enabled: Switch::On,
            initial_lp_before_spawn: Switch::On,
            max_rounds: PositiveCount::const_new(10),
            dive_max_workers: WorkerCount::const_clamped(4),
            aux_lp_enabled: Switch::On,
            canonical_ordinal_merge: Switch::On,
            restart_fixing_ratio_per_mille: PerMille::const_clamped(250),
            restart_fixing_minor_per_mille: PerMille::const_clamped(10),
            restart_fixing_minor_offset: BoundCount::const_new(3),
            nonbin_cut_guard: Switch::On,
            nonbin_cut_max_shift: ShiftCap::const_clamped(20),
        }
    }
}

/// Parallel epoch coordinator, restart, delta-sync, and polishing policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct EpochCoordinatorPolicy {
    /// Decompose independent connected constraint components prior to tree search.
    pub component_decomposition: Switch,
    /// Tighten implied binary bounds cleanly during coordinator updates.
    pub binary_bound_clamp: Switch,
    /// Soft byte limit on stored tree nodes and active pool buffers.
    pub tree_memory_limit: TreeMemoryBytes,
    /// Target deterministic work budget per tree synchronization epoch.
    pub epoch_work_budget: DetBudget,
    /// Maximum mid-tree restarts per objective level.
    pub restarts_max: BoundCount,
    /// Minimum dual-bound/fixing progress fraction needed before scheduling restarts.
    pub restart_progress_per_mille: PerMille,
    /// Smooth square-root scaling factor for restart trigger spacing.
    pub restart_sqrt_scale_per_mille: PerMille,
    /// Equality row ratio threshold modifying restart sensitivity.
    pub restart_eq_ratio_per_mille: PerMille,
    /// Escalate presolve reductions across tree restarts.
    pub restart_presolve_escalation: Switch,
    /// Publish valid global cuts and learned conflict clauses monotonically across epoch barriers.
    pub delta_sync_cuts_and_clauses: Switch,
    /// End-of-search solution polishing gate mode.
    pub polish_mode: PolishMode,
    /// Relative gap threshold triggering automatic polishing (`Auto` mode).
    pub polish_rel_gap_per_mille: Option<PerMille>,
    /// Minimum incumbent solution count before automatic polishing activates.
    pub polish_after_solutions: Option<PositiveCount>,
    /// Minimum processed tree nodes before automatic polishing activates.
    pub polish_after_nodes: Option<PositiveCount>,
    /// Minimum cumulative deterministic work before automatic polishing activates.
    pub polish_after_work: Option<DetBudget>,
    /// Deterministic work ceiling for each solution polishing pass.
    pub polish_budget: DetBudget,
}

impl EpochCoordinatorPolicy {
    /// Validates epoch work slice and polishing budget invariants.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if self.epoch_work_budget.sub_ticks() == 0 {
            return Err(PolicyError::ZeroCount {
                field: "search.epoch.epoch_work_budget",
            });
        }

        if !matches!(self.polish_mode, PolishMode::Off) && self.polish_budget.sub_ticks() == 0 {
            return Err(PolicyError::ZeroCount {
                field: "search.epoch.polish_budget",
            });
        }

        if let Some(work) = self.polish_after_work
            && work.sub_ticks() == 0
        {
            return Err(PolicyError::ZeroCount {
                field: "search.epoch.polish_after_work",
            });
        }

        Ok(())
    }
}

impl Default for EpochCoordinatorPolicy {
    fn default() -> Self {
        Self {
            component_decomposition: Switch::On,
            binary_bound_clamp: Switch::On,
            tree_memory_limit: TreeMemoryBytes::DEFAULT_4_GIB,
            epoch_work_budget: DetBudget::from_ticks(8),
            restarts_max: BoundCount::const_new(8),
            restart_progress_per_mille: PerMille::const_clamped(300),
            restart_sqrt_scale_per_mille: PerMille::const_clamped(150),
            restart_eq_ratio_per_mille: PerMille::const_clamped(900),
            restart_presolve_escalation: Switch::On,
            delta_sync_cuts_and_clauses: Switch::On,
            polish_mode: PolishMode::Auto,
            polish_rel_gap_per_mille: None,
            polish_after_solutions: None,
            polish_after_nodes: None,
            polish_after_work: Some(DetBudget::from_ticks(1_000)),
            polish_budget: DetBudget::from_ticks(256),
        }
    }
}

/// Multi-objective lexicographic hold and working-model persistence policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LexHoldPolicy {
    /// Maintain a single persistent working model clone updated across settled levels.
    pub persistent_working_clone: Switch,
    /// Carry proven feasible solutions and MIP starts from level `k` into level `k + 1`.
    pub carry_incumbents_and_starts: Switch,
    /// Warm-start level `k + 1` root LP relaxations from the prior settled dual basis.
    pub carry_warm_basis: Switch,
    /// Retain exact global valid cuts and conflict clauses across objective transitions.
    pub carry_valid_cuts_and_clauses: Switch,
    /// Carry learned variable pseudocosts across objective levels.
    pub carry_pseudocosts: Switch,
    /// Behavior when a lexicographic level stops before exact optimality.
    pub unsettled_exact: UnsettledExactMode,
    /// Invalidate and clear downstream holds whenever an objective level drops or invalidates.
    pub cascade_drop_invalidates_after: Switch,
    /// Preserve the best verified feasible incumbent on cancel/abort during reassembly
    /// without declaring false optimality.
    pub fail_closed_cancel_reassembly: Switch,
    /// Resolve tie orders strictly over settled optimal faces without re-opening levels.
    pub optimal_face_tie_resolution: Switch,
    /// Maximum binary shift chunking used for super-increasing objective fusion.
    pub superincreasing_chunk_shift: ShiftCap,
    /// Suppress redundant verbose trace logging inside secondary lexicographic levels.
    pub quiet_sublevel_logs: Switch,
}

impl Default for LexHoldPolicy {
    fn default() -> Self {
        Self {
            persistent_working_clone: Switch::On,
            carry_incumbents_and_starts: Switch::On,
            carry_warm_basis: Switch::On,
            carry_valid_cuts_and_clauses: Switch::On,
            carry_pseudocosts: Switch::On,
            unsettled_exact: UnsettledExactMode::Stop,
            cascade_drop_invalidates_after: Switch::On,
            fail_closed_cancel_reassembly: Switch::On,
            optimal_face_tie_resolution: Switch::On,
            superincreasing_chunk_shift: ShiftCap::const_clamped(16),
            quiet_sublevel_logs: Switch::On,
        }
    }
}

/// Optional deterministic stage budgets governing full tree search execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SearchBudgetPolicy {
    /// Optional per-objective-level deterministic [`clock::DetClock`] work cap.
    pub level_work_limit: Option<DetBudget>,
    /// Optional deterministic work cap covering the root processing stage (`Node 0`).
    pub root_stage_cap: Option<DetBudget>,
    /// Optional global node exploration ceiling per solve.
    pub node_limit: Option<PositiveU64>,
    /// Optional improving feasible solution stop threshold.
    pub solution_limit: Option<PositiveCount>,
}

impl SearchBudgetPolicy {
    /// Validates that explicitly provided deterministic work budgets are strictly positive.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if let Some(work) = self.level_work_limit
            && work.sub_ticks() == 0
        {
            return Err(PolicyError::ZeroCount {
                field: "search.budgets.level_work_limit",
            });
        }

        if let Some(work) = self.root_stage_cap
            && work.sub_ticks() == 0
        {
            return Err(PolicyError::ZeroCount {
                field: "search.budgets.root_stage_cap",
            });
        }

        Ok(())
    }
}

/// Search driver, parallel root, cut loop, epoch barrier, and lexicographic hold policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SearchPolicy {
    /// Pre-LP no-incumbent primal pipeline settings.
    pub before_lp_gate: BeforeLpGatePolicy,
    /// Root primal heuristic role shares after the root LP.
    pub root_roles: RootRolePolicy,
    /// Root cut-loop and Node-0-to-tree handoff controls.
    pub cut_loop: CutLoopPolicy,
    /// Parallel root cut/dive/aux-LP coordination controls.
    pub par_root: ParRootPolicy,
    /// Deterministic tree epoch barrier, restart, and polishing controls.
    pub epoch: EpochCoordinatorPolicy,
    /// Lexicographic multi-objective working-clone and hold persistence controls.
    pub lex_hold: LexHoldPolicy,
    /// Optional stage deterministic work, node, and solution caps.
    pub budgets: SearchBudgetPolicy,
}

impl SearchPolicy {
    /// Validates all cross-field search orchestration invariants.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if let Err(err) = self.before_lp_gate.validate() {
            return Err(err);
        }

        if let Err(err) = self.epoch.validate() {
            return Err(err);
        }

        if let Err(err) = self.budgets.validate() {
            return Err(err);
        }

        Ok(())
    }
}

/// Complete validated policy controlling every subsystem of `milp-mip`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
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
    /// Variable branching, strong-branching probe, and node-selection settings.
    pub branch: BranchPolicy,
    /// Primal heuristic suite, 49-slot ROI ledger, diving bandit, and sub-MIP settings.
    pub heur: HeurPolicy,
    /// Search driver, parallel root, epoch coordinator, and lexicographic hold settings.
    pub search: SearchPolicy,
    /// Deterministic clock pricing, ROI pacing, and worker settings.
    pub execution: ExecutionPolicy,
}

impl MipPolicy {
    /// Validates cross-subsystem policy invariants.
    pub fn validate(&self) -> Result<(), PolicyError> {
        self.lp_bridge.validate()?;
        self.branch.validate()?;
        self.heur.validate()?;
        self.search.validate()?;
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
        assert_eq!(mip.cuts.min_ortho_per_mille.get(), 100);
        assert_eq!(mip.cuts.budget_cuts_cap.get(), 64);
        assert_eq!(mip.cuts.stagnation_rounds.get(), 2);
        assert_eq!(mip.cuts.wide_dynamism_guard.get(), 100_000);
        assert_eq!(mip.presolve.min_rounds_before_least.get(), 2);
        assert_eq!(mip.presolve.effort_factor.get(), 16);
        assert_eq!(mip.heur.dive_and_pump.feasibility_pump_rounds.get(), 2_000);
        assert_eq!(
            mip.branch.node_selection.post_incumbent_plunge_limit.get(),
            2
        );
        assert_eq!(
            mip.heur.submip.submip_work_cap,
            policy::DetBudget::from_ticks(2_048)
        );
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
            work_limit: Some(policy::DetBudget::ZERO),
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
        assert_eq!(weights, clock::FamilyWeights::default());

        assert!(policy::HeuristicSlot::new(0).is_ok());
        assert!(policy::HeuristicSlot::new(48).is_ok());
        assert!(policy::HeuristicSlot::new(49).is_err());

        let slot = policy::HeuristicSlot::const_clamped(48);
        let mask = policy::HeuristicMask::EMPTY.with_slot(slot);
        assert!(mask.contains(slot));
        assert!(policy::HeuristicMask::new(policy::HeuristicMask::VALID_BITS).is_ok());
        assert!(policy::HeuristicMask::new(1_u64 << 49).is_err());

        assert!(policy::ScalePerMille::new(10_000, "x").is_ok());
        assert!(policy::ScalePerMille::new(10_001, "x").is_err());

        assert!(policy::TreeMemoryBytes::new(policy::TreeMemoryBytes::MIN).is_ok());
        assert!(policy::TreeMemoryBytes::new(policy::TreeMemoryBytes::MAX).is_ok());
        assert!(policy::TreeMemoryBytes::new(policy::TreeMemoryBytes::MIN - 1).is_err());
        assert!(policy::TreeMemoryBytes::new(policy::TreeMemoryBytes::MAX + 1).is_err());
    }

    #[test]
    fn branch_heur_and_search_policies_validate_invariants() {
        let mip = policy::MipPolicy::default();
        assert_eq!(mip.branch.probe.bound_mode, policy::BoundEvalMode::Direct);
        assert_eq!(mip.branch.probe.base_pivots.get(), 32);
        assert!(mip.branch.probe.base_pivots.get() < mip.branch.probe.max_pivots.get());
        assert!(mip.heur.pre_lp_skip_when_incumbent_present.is_on());
        assert!(mip.heur.submip.submip_strong_branching.is_on());
        assert!(mip.heur.submip.lns_dual_reset_exempt.is_on());
        assert_eq!(
            mip.search.before_lp_gate.fix_propagate_max_attempts.get(),
            5
        );
        assert!(mip.search.par_root.aux_lp_enabled.is_on());
        assert!(mip.search.epoch.delta_sync_cuts_and_clauses.is_on());
        assert!(mip.search.lex_hold.fail_closed_cancel_reassembly.is_on());

        let mut mip = mip;
        mip.branch.probe.base_pivots = policy::PositiveCount::const_new(128);
        assert!(matches!(
            mip.validate(),
            Err(policy::PolicyError::InconsistentRange { .. })
        ));

        mip = policy::MipPolicy::default();
        mip.heur.ledger.first_call_min_surplus = policy::DetBudget::ZERO;
        assert!(matches!(
            mip.validate(),
            Err(policy::PolicyError::ZeroCount { .. })
        ));

        mip = policy::MipPolicy::default();
        mip.heur.submip.submip_work_cap = policy::DetBudget::ZERO;
        assert!(matches!(
            mip.validate(),
            Err(policy::PolicyError::ZeroCount { .. })
        ));

        mip = policy::MipPolicy::default();
        mip.search.before_lp_gate.walk_repair = policy::PreLpStageLimit::new(0, 0, 0);
        assert!(matches!(
            mip.validate(),
            Err(policy::PolicyError::ZeroCount { .. })
        ));

        mip = policy::MipPolicy::default();
        mip.search.epoch.epoch_work_budget = policy::DetBudget::ZERO;
        assert!(matches!(
            mip.validate(),
            Err(policy::PolicyError::ZeroCount { .. })
        ));

        mip = policy::MipPolicy::default();
        mip.search.budgets.level_work_limit = Some(policy::DetBudget::ZERO);
        assert!(matches!(
            mip.validate(),
            Err(policy::PolicyError::ZeroCount { .. })
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn mip_policy_serde_roundtrip_and_default_fill() {
        let mut policy_cfg = policy::MipPolicy::default();
        policy_cfg.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::DropHold;
        policy_cfg.heur.ledger.priority_boost_slots =
            policy::HeuristicMask::EMPTY.with_slot(policy::HeuristicSlot::const_clamped(3));

        let json = serde_json::to_string(&policy_cfg).expect("serialize MipPolicy");
        let parsed: policy::MipPolicy = serde_json::from_str(&json).expect("deserialize MipPolicy");
        assert_eq!(parsed, policy_cfg);
        assert_eq!(parsed.validate(), Ok(()));

        let partial: policy::BranchPolicy =
            serde_json::from_str("{}").expect("empty JSON deserializes with defaults");
        assert_eq!(partial, policy::BranchPolicy::default());
    }
}
