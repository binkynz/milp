//! Validated solver policies, typed bounded newtypes, domain enums, and smooth
//! deterministic work budgets for mixed-integer search.
//!
//! All numeric parameters and domain switches are validated at construction
//! time so downstream search, presolve, symmetry breaking, cutting planes, and
//! LP bridging operate strictly over valid policies without shape blacklists or
//! arbitrary row-count discontinuities.

#![deny(dead_code)]

mod branch_heur;
mod search;
#[cfg(test)]
mod tests;
mod types;
mod units;
mod validate;

pub use branch_heur::{
    BranchPolicy, BranchProbePolicy, BranchScoringPolicy, DiveAndPumpPolicy, HeurPolicy,
    NodeSelectionPolicy, SbBackoffPolicy, SubMipPolicy,
};
pub use search::{
    BeforeLpGatePolicy, CutLoopPolicy, LexHoldPolicy, ParRootPolicy, PreLpStageLimit,
    RootRolePolicy, RootRoleShare, SearchBudgetPolicy, SearchPolicy,
};
pub use types::{
    BoundEvalMode, CertifiedMode, CrashMode, CutStrategy, CutTailOffMode, HybridBranchMode,
    IndicatorPresolveMode, NodeSelectionMode, PolicyError, PolishMode, RefactorMode, RestartRule,
    ScalingMode, SimplexMethodMode, Switch, SymmetryGate, SymmetryTrigger, UnsettledExactMode,
};
pub use units::{
    BoundCount, DetBudget, PerMille, PositiveCount, PositiveU64, RatioPpm, ShiftCap,
    TreeMemoryBytes, WorkerCount,
};

use milp_core::clock;
use milp_simplex::policy as simplex_policy;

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
    /// Cumulative net nonzero fill budget in per-mille of initial live nonzeros for
    /// Markowitz multi-term equality aggregation (`200` = `+20%` net fill).
    pub aggregate_fill_per_mille: PerMille,
    /// Maximum pivot-to-partner coefficient dynamism ratio permitted during equality aggregation.
    pub aggregate_max_dynamism: PositiveU64,
    /// Adaptive return-on-investment work-budget scaling during binary probing and cover passes.
    pub probing_roi: Switch,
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
            aggregate_fill_per_mille: PerMille::const_clamped(200),
            aggregate_max_dynamism: PositiveU64::const_new(1_000_000),
            probing_roi: Switch::On,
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

const DEFAULT_POOL_CAPACITY: u32 = 4_096;
const DEFAULT_OVERSIZE_POOL_TRIGGER: u32 = 3_072;
const _: () = assert!(DEFAULT_OVERSIZE_POOL_TRIGGER < DEFAULT_POOL_CAPACITY);

impl Default for CutsPolicy {
    fn default() -> Self {
        Self {
            enabled: Switch::On,
            strategy: CutStrategy::Balanced,
            family_bits: 0x0ff,
            root_fixing: Switch::On,
            root_rounds: BoundCount::const_new(24),
            node_rounds: BoundCount::const_new(1),
            min_ortho_per_mille: PerMille::const_clamped(100),
            tail_off_mode: CutTailOffMode::ScaleAwareRelative,
            tail_off_rel_ppm: RatioPpm::const_clamped(1_000),
            stagnation_rounds: PositiveCount::const_new(3),
            budget_cuts_cap: PositiveCount::const_new(64),
            budget_nnz_mult: PositiveCount::const_new(8),
            work_cap_multiple: PositiveCount::const_new(2),
            work_cap_floor: DetBudget::from_ticks(64),
            tighten_pass_trigger_coeff: PositiveU64::const_new(10_000),
            wide_dynamism_guard: PositiveU64::const_new(100_000),
            pool_capacity: PositiveCount::const_new(DEFAULT_POOL_CAPACITY),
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
        simplex.method = match self.method {
            SimplexMethodMode::Dual => simplex_policy::Method::Dual,
            SimplexMethodMode::Primal => simplex_policy::Method::Primal,
            SimplexMethodMode::Sifting => simplex_policy::Method::Sifting,
            SimplexMethodMode::Auto => simplex_policy::Method::Auto,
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
