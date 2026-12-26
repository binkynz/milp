//! Policy validation errors, switches, and subsystem domain enumerations.

use thiserror::Error;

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

impl CutStrategy {
    /// Selects a value matching this strategy tier without exposing a wildcard fallback.
    #[must_use]
    pub const fn select<T: Copy>(self, conservative: T, balanced: T, aggressive: T) -> T {
        match self {
            Self::Conservative => conservative,
            Self::Balanced => balanced,
            Self::Aggressive => aggressive,
        }
    }

    /// Escalates this strategy one tier toward [`Self::Aggressive`].
    #[must_use]
    pub const fn escalated(self) -> Self {
        match self {
            Self::Conservative => Self::Balanced,
            Self::Balanced | Self::Aggressive => Self::Aggressive,
        }
    }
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

impl CutTailOffMode {
    /// Returns `true` when tail-off thresholds scale with model ROI and work ratio.
    #[must_use]
    pub const fn is_scale_aware(self) -> bool {
        match self {
            Self::FixedRelative => false,
            Self::ScaleAwareRelative => true,
        }
    }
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

/// Simplex algorithm family selected for LP relaxation subproblems.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SimplexMethodMode {
    /// Dual simplex solver.
    Dual,
    /// Primal simplex solver.
    Primal,
    /// Column sifting engine for wide LPs (in-place Primal or optional Dual subproblem).
    Sifting,
    /// Automatic feasibility- and cost-model-aware Dual/Primal/Sifting selection.
    #[default]
    Auto,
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

/// Static lexicographic symmetry breaking strength.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LexMode {
    /// No static ordering; dynamic orbital fixing keeps every generator.
    Off,
    /// Order interchangeable binaries pairwise through global rows and clauses.
    #[default]
    Pairs,
    /// [`Self::Pairs`] plus lexicographic propagation of the remaining generators.
    Full,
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
        min_nodes: super::BoundCount,
        /// Minimum tree depth.
        min_depth: super::BoundCount,
    },
}

impl Default for SymmetryGate {
    fn default() -> Self {
        Self::AnyOf {
            min_nodes: super::BoundCount::const_new(16),
            min_depth: super::BoundCount::const_new(4),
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
