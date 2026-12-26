//! Validated solver policies, typed bounded newtypes, domain enums, and smooth
//! deterministic work budgets for mixed-integer search.
//!
//! All numeric parameters and domain switches are validated at construction
//! time so downstream search, presolve, symmetry breaking, cutting planes, and
//! LP bridging operate strictly over valid policies without shape blacklists or
//! arbitrary row-count discontinuities.

#![deny(dead_code)]

mod branch_heur;
mod cuts;
mod epoch;
mod presolve;
mod search;
#[cfg(test)]
mod tests;
mod types;
mod units;

pub use branch_heur::{
    BranchPolicy, BranchProbePolicy, BranchScoringPolicy, DiveAndPumpPolicy, HeurPolicy,
    NodeSelectionPolicy, SbBackoffPolicy, SubMipPolicy,
};
pub use cuts::{CutBudgetPolicy, CutNumericPolicy, CutTailOffPolicy, CutsPolicy};
pub use epoch::{EpochCoordinatorPolicy, PolishPolicy, PolishTriggers, RestartPolicy};
pub use presolve::{
    IndicatorPresolve, PresolveAggregatePolicy, PresolveBudgetPolicy, PresolvePolicy,
};
pub use search::{
    BeforeLpGatePolicy, CutLoopPolicy, LexHoldPolicy, ParRootPolicy, PreLpStageLimit,
    RootRolePolicy, RootRoleShare, SearchBudgetPolicy, SearchPolicy,
};
pub use types::{
    BoundEvalMode, CertifiedMode, CrashMode, CutStrategy, CutTailOffMode, HybridBranchMode,
    IndicatorPresolveMode, LexMode, NodeSelectionMode, PolicyError, PolishMode, RefactorMode,
    RestartRule, ScalingMode, SimplexMethodMode, Switch, SymmetryGate, SymmetryTrigger,
    UnsettledExactMode,
};
pub use units::{
    BoundCount, DetBudget, PerMille, PositiveCount, PositiveU64, RatioPpm, ShiftCap,
    TreeMemoryBytes, WorkerCount,
};

use milp_core::clock;
use milp_simplex::policy as simplex_policy;

const DEFAULT_POOL_CAPACITY: u32 = 4_096;
const DEFAULT_OVERSIZE_POOL_TRIGGER: u32 = 3_072;
const _: () = assert!(DEFAULT_OVERSIZE_POOL_TRIGGER < DEFAULT_POOL_CAPACITY);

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
    /// Static lexicographic ordering strength.
    pub lex: LexMode,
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
            lex: LexMode::Pairs,
            orbital: Switch::On,
            orbital_gate: SymmetryGate::default(),
            backoff_trigger_rounds: BoundCount::const_new(8),
            backoff_base_calls: BoundCount::const_new(2),
            backoff_max_shift: ShiftCap::const_clamped(4),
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
    /// Simplex algorithm family selector for LP relaxations.
    pub method: SimplexMethodMode,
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
        simplex.dispatch.method = match self.method {
            SimplexMethodMode::Dual => simplex_policy::Method::Dual,
            SimplexMethodMode::Primal => simplex_policy::Method::Primal,
            SimplexMethodMode::Sifting => simplex_policy::Method::Sifting,
            SimplexMethodMode::Auto => simplex_policy::Method::Auto,
        };
        simplex.dispatch.crash = match self.crash {
            CrashMode::Off => simplex_policy::Crash::Off,
            CrashMode::Triangular => simplex_policy::Crash::Triangular,
            CrashMode::Auto => simplex_policy::Crash::Auto,
        };
        simplex.refactor.trigger = match self.refactor {
            RefactorMode::UpdateLimit => simplex_policy::RefactorTrigger::UpdateLimit,
            RefactorMode::Amortised => simplex_policy::RefactorTrigger::Amortised,
        };
        simplex.dispatch.hypersparsity = match self.hypersparsity {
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
            method: SimplexMethodMode::Auto,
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

/// Complete validated policy controlling every subsystem of the MIP solver.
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
    /// Primal heuristic suite, diving/pump, and sub-MIP settings.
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
        if self.search.cut_loop.oversize_pool_trigger.get() >= self.cuts.pool_capacity.get() {
            return Err(PolicyError::InconsistentRange {
                field: "cut_loop oversize_pool_trigger < cuts pool_capacity",
                min: u64::from(self.search.cut_loop.oversize_pool_trigger.get()),
                max: u64::from(self.cuts.pool_capacity.get().saturating_sub(1)),
            });
        }
        Ok(())
    }
}
