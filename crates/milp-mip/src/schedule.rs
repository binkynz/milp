//! Pure-policy deterministic MIP search scheduler and centralized work-budget catalog.
//!
//! Coordinates root cutting-plane family activation ([`effective_cut_families`]),
//! execution-parallelism gating ([`select_effective_execution`]), root primal portfolio planning
//! ([`plan_root_heuristics`], [`plan_deferred_root_heuristics`]), per-epoch frontier/worker
//! task selection ([`plan_epoch`]), tree cutting-plane triggers, sub-MIP selection, and barrier
//! restart evaluation strictly from deterministic [`crate::metrics::SearchMetrics`] and
//! [`crate::node::state::SharedState`].
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.

pub mod heuristics;
pub mod restart;

use num_traits::ToPrimitive as _;

use milp_core::model::problem;
use milp_core::space::node as space_node;
use milp_core::{clock, exec};
use milp_cuts::cut;
use milp_exact::number;
use milp_lp::basis;

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{branch, state, store};
use crate::primal::{dive, submip};

/// Maximum stall epochs considered when accelerating heuristic cooldowns (`12`).
pub(crate) const STALL_BOOST_MAX_EPOCHS: u64 = 12;
/// Heuristic LP share threshold (35%) above which LP-heavy heuristics throttle (`350_000`).
pub(crate) const LP_PRESSURE_THROTTLE_PPM: u64 = 350_000;
/// Heuristic LP share threshold (50%) above which LP-free heuristics accelerate (`500_000`).
pub(crate) const LP_PRESSURE_AGILE_PPM: u64 = 500_000;
/// Processed node threshold enabling early tree diving without an incumbent (`256`).
pub(crate) const EARLY_DIVE_NODE_WINDOW: u64 = 256;
/// Failed-work threshold below which dual progress resets a heuristic's miss counter (`100_000`).
pub(crate) const DUAL_RESET_FAILED_WORK_FLOOR: u64 = 100_000;
/// Minimum heuristic budget floor cap in raw work units (`4_096`).
pub(crate) const HEUR_BUDGET_FLOOR_CAP: u64 = 4_096;
/// Upper bound on failed-cost proportional heuristic cooldown (`16_000_000`).
pub(crate) const MAX_FAILED_COST_COOLDOWN_RAW: u64 = 16_000_000;

/// Minimum raw work cap allocated to pre-LP lock fixing (`32_768`).
pub(crate) const PRE_LP_LOCK_FIXING_FLOOR: u64 = 32_768;
/// Maximum raw work cap allocated to pre-LP lock fixing (`6_291_456`).
pub(crate) const PRE_LP_LOCK_FIXING_CAP: u64 = 6_291_456;
/// Minimum raw work cap allocated to partial lock-fixing child sub-MIP (`65_536`).
pub(crate) const PRE_LP_SUBMIP_FLOOR: u64 = 65_536;
/// Maximum raw work cap allocated to partial lock-fixing child sub-MIP (`524_288`).
pub(crate) const PRE_LP_SUBMIP_CAP: u64 = 524_288;
/// Minimum idle step limit for pre-LP violation walk (`128_000`).
pub(crate) const PRE_LP_JUMP_IDLE_MIN: u64 = 128_000;
/// Maximum idle step limit for pre-LP violation walk (`1_048_576`).
pub(crate) const PRE_LP_JUMP_IDLE_MAX: u64 = 1_048_576;
/// Maximum LP evaluation work cap after pre-LP walk succeeds (`1_048_576`).
pub(crate) const PRE_LP_EVAL_CAP: u64 = 1_048_576;
/// Simplex pivot limit when completing pre-LP candidates (`8_192`).
pub(crate) const PRE_LP_EVAL_PIVOTS: u32 = 8_192;

/// Maximum opening root LP work value used to seed root cut selection (`524_288`).
pub(crate) const ROOT_CUT_SEED_LP_CAP: u64 = 524_288;
/// Minimum raw work cap allocated to root primal heuristics (`4_194_304`).
pub(crate) const ROOT_HEUR_PHASE_MIN: u64 = 4_194_304;
/// Maximum raw work cap allocated to root primal heuristics (`16_777_216`).
pub(crate) const ROOT_HEUR_PHASE_MAX: u64 = 16_777_216;
/// Maximum work cap granted to LP-free walk and root sprint/diving heuristics (`2_097_152`).
pub(crate) const ROOT_WALK_WORK_CAP: u64 = 2_097_152;
/// Maximum total root LP-free walk budget scaled from root LP work (`12_582_912`).
pub(crate) const ROOT_WALK_PHASE_MAX: u64 = 12_582_912;
/// Minimum lock-fixing work slice inside `LpFreeWalk` (`16_384`).
pub(crate) const ROOT_WALK_FIXING_FLOOR: u64 = 16_384;
/// Maximum lock-fixing work slice inside `LpFreeWalk` (`131_072`).
pub(crate) const ROOT_WALK_FIXING_CAP: u64 = 131_072;
/// Minimum idle limit for multi-pass root feasibility jump (`256_000`).
pub(crate) const ROOT_WALK_JUMP_IDLE_MIN: u64 = 256_000;

/// Extended shift-and-propagate work floor when `LpFreeDiveConfig` permits wide search (`524_288`).
pub(crate) const SHIFT_PROP_EXT_FLOOR: u64 = 524_288;
/// Default `HeuristicManager` budget ceiling for `ShiftPropagate` (`262_144`).
pub(crate) const SHIFT_PROP_BUDGET_CAP: u64 = 262_144;
/// Minimum idle limit for wide-jump repair fallback (`128_000`).
pub(crate) const SHIFT_PROP_WIDE_IDLE_MIN: u64 = 128_000;
/// Maximum idle limit for wide-jump repair fallback (`1_048_576`).
pub(crate) const SHIFT_PROP_WIDE_IDLE_MAX: u64 = 1_048_576;

/// Maximum work cap granted to the root feasibility pump (`4_194_304`).
pub(crate) const PUMP_WORK_CAP: u64 = 4_194_304;
/// Maximum deterministic work cap granted to jump heuristics (`1_048_576`).
pub(crate) const JUMP_BUDGET_CAP: u64 = 1_048_576;
/// Fixed baseline work floor added to relative sub-MIP budgets (`131_072`).
pub(crate) const SUBMIP_BUDGET_FLOOR: u64 = 131_072;
/// Minimum heuristic candidate evaluation work cap (`1_048_576`).
pub(crate) const HEUR_EVAL_CAP_FLOOR: u64 = 1_048_576;
/// Maximum heuristic candidate evaluation work cap (`4_194_304`).
pub(crate) const HEUR_EVAL_CAP_MAX: u64 = 4_194_304;
/// Maximum completion simplex pivots for tree/root heuristic evaluation (`32_768`).
pub(crate) const HEUR_EVAL_MAX_PIVOTS: u32 = 32_768;
/// Maximum root-LP rounding budget cap (`65_536`).
pub(crate) const TREE_ROUND_BUDGET_CAP: u64 = 65_536;
/// Maximum tree-node shift-and-propagate work cap (`65_536`).
pub(crate) const TREE_SHIFT_BUDGET_CAP: u64 = 65_536;
/// Minimum processed tree nodes before deferred root pump/sprint triggers (`16`).
pub(crate) const DEFERRED_ROOT_MIN_NODES: u64 = 16;

/// Node LP raw-work block interval rotating plunging vs best-bound node selection (`4_194_304`).
pub(crate) const NODE_PLUNGE_BLOCK_RAW: u64 = 4_194_304;
/// Tree-heuristic budget floor under tight optimality gap (`32_768`).
pub(crate) const TREE_HEUR_TIGHT_GAP_FLOOR: u64 = 32_768;
/// Tree-heuristic budget floor when an incumbent is present (`65_536`).
pub(crate) const TREE_HEUR_INC_FLOOR: u64 = 65_536;
/// Tree-heuristic budget floor when no incumbent is present yet (`131_072`).
pub(crate) const TREE_HEUR_NO_INC_FLOOR: u64 = 131_072;
/// Processed node threshold switching tree-heuristic priority sets (`64`).
pub(crate) const TREE_HEUR_EARLY_NODE_WINDOW: u64 = 64;
/// Budget cap for tree-stage LP rounding and cutoff jump passes (`131_072`).
pub(crate) const TREE_HEUR_ROUND_CAP: u64 = 131_072;
/// Idle step limit for cutoff-jump local search (`131_072`).
pub(crate) const TREE_JUMP_IDLE_LIMIT: u64 = 131_072;
/// Minimum idle limit for tree-stage feasibility jump walks (`131_072`).
pub(crate) const TREE_WALK_IDLE_MIN: u64 = 131_072;
/// Maximum idle limit for tree-stage feasibility jump walks (`1_048_576`).
pub(crate) const TREE_WALK_IDLE_MAX: u64 = 1_048_576;

/// Column count threshold classifying a MIP as large (`1_000`).
pub(crate) const LARGE_MIP_COL_MIN: usize = 1_000;
/// Matrix nonzero count threshold classifying a MIP as large (`10_000`).
pub(crate) const LARGE_MIP_NNZ_MIN: usize = 10_000;
/// Tight relative optimality gap threshold (`1.0%`) throttling tree-stage heuristics.
const TIGHT_GAP_THRESHOLD: f64 = 0.01;
/// Fallback tree-diving frequency modulo once node count leaves `early` window (`8`).
const EARLY_TREE_DIVE_MODULO: u64 = 8;
/// Epoch modulo selecting best-bound [`store::PopStrategy::Policy`] when seeking an incumbent (`32`).
const NO_INC_POLICY_EPOCH_MODULO: u64 = 32;
/// Work-block modulo phase selecting best-bound vs plunging without an incumbent (`6`).
const NO_INC_POLICY_BLOCK_MODULO: u64 = 6;

/// Stage scope for resolved cutting-plane separator families.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CutScope {
    /// Root cutting-plane separation rounds.
    Root,
    /// Search-tree node cutting-plane separation.
    Node,
}

/// Whether the LP-free walk should run at full root budget or skip when disabled.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PreLpIncumbentStatus {
    /// No incumbent was found prior to root LP completion.
    None,
    /// An incumbent already exists from pre-LP constructives or warm start.
    Present,
}

/// Lifecycle state tracking deferred root feasibility pump / sprint execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DeferredRootStage {
    /// Deferred post-LP root pump/sprint remains pending until tree search warms up.
    #[default]
    Pending,
    /// Deferred post-LP root heuristics already executed or were skipped cleanly.
    Done,
}

/// Entry origin of a [`EpochTask::ProcessNode`] task.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NodeEntryMode {
    /// Freshly popped open node from [`store::NodeStore`].
    #[default]
    Fresh,
    /// Paused shallow strong-branching parent resumed on its owning worker.
    Resumed,
}

/// Policy directive for whether a worker separates tree-node cutting planes at this node.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TreeCutDirective {
    /// Skip cutting-plane separation at this node.
    #[default]
    Skip,
    /// Separate tree cutting planes using shared/local cuts.
    Separate,
}

/// Policy directive controlling shallow parallel strong-branching batching.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShallowSbDirective {
    /// Use inline strong branching / pseudocost branching on the worker.
    #[default]
    Disabled,
    /// Pause and emit shallow child probes across workers when fractional candidates exist.
    Eligible,
}

/// Policy directive controlling worker cut-pool snapshot synchronization.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CutSyncDirective {
    /// Synchronize shared global cuts from the barrier snapshot.
    #[default]
    Sync,
    /// Skip global cut synchronization during dedicated strong-branch probe batches.
    Skip,
}

/// Role executed by a worker inside [`EpochTask::RootHeuristic`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootHeurRole {
    /// LP relaxation rounding with propagation repair.
    Rounding,
    /// LP-guided dive with an explicit [`dive::DiveStrategy`].
    Dive(dive::DiveStrategy),
    /// Root RENS sub-MIP relaxation-enforced neighborhood.
    Rens,
    /// Multi-pass lock-fixing + jump LP-free walk.
    LpFreeWalk,
    /// Two-stage feasibility pump.
    Pump,
    /// Post-root sprint cycling constructive, diving, RENS, and jump passes.
    Sprint,
}

/// Pure policy plan emitted by [`plan_root_heuristics`] and [`plan_deferred_root_heuristics`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootHeurPlan {
    /// Ordered sequence of root heuristic roles for single-worker fallback or parallel fanout.
    pub roles: Vec<RootHeurRole>,
    /// Phase work budget ceiling granted to dive/pump/sprint stages (`ROOT_HEUR_PHASE_*`).
    pub phase_cap: u64,
    /// Whether sequential single-worker dispatch stops immediately upon improving the incumbent.
    pub stop_on_incumbent_improvement: bool,
    /// Whether scheduling this plan finishes the deferred root stage.
    pub marks_deferred_done: bool,
}

/// Parameters required to run a chunked sub-MIP inside a worker task.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SubMipTaskSpec {
    /// Large-neighborhood family (`Rins`, `Rens`, `LocalBranching`, or `Proximity`).
    pub kind: submip::SubMipKind,
    /// Optional root/node LP relaxation primal reference point.
    pub relaxed: Option<Vec<f64>>,
    /// Optional incumbent integer values mapped to working coordinates.
    pub incumbent: Option<Vec<i64>>,
    /// Deterministic work budget for this epoch chunk.
    pub budget_raw: u64,
}

/// Context needed for parallel strong-branching child probe execution across workers.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ProbeTaskContext {
    /// Exact branch lineage leading to the paused parent node.
    pub lineage: space_node::Lineage,
    /// Bound deltas accumulated along the parent path.
    pub deltas: Vec<store::NodeBoundDelta>,
    /// Parent LP warm-start basis snapshot.
    pub parent_basis: basis::BasisSnapshot,
    /// Approximate parent relaxation objective value.
    pub parent_obj: f64,
}

/// Shared root context passed to parallel [`EpochTask::RootHeuristic`] tasks.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct RootHeurContext {
    /// Root LP warm-start basis snapshot.
    pub parent_basis: basis::BasisSnapshot,
    /// Root relaxation primal solution vector.
    pub relaxed: Vec<f64>,
    /// Optional exact LP objective cutoff derived from incumbent.
    pub cutoff: Option<i64>,
}

/// Per-node scheduling flags paired with [`EpochTask::ProcessNode`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeTaskOptions {
    /// Whether this node resumed from a paused strong-branching parent.
    pub entry_mode: NodeEntryMode,
    /// Whether tree-node cutting-plane separation should run.
    pub tree_cuts: TreeCutDirective,
    /// Optional scheduled primal heuristic id for this node.
    pub tree_heur: Option<heuristics::HeuristicId>,
    /// Whether this node is eligible to pause for parallel shallow strong branching.
    pub shallow_sb: ShallowSbDirective,
}

/// Ownership and exact dual-bound record for a paused shallow strong-branching parent node.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PendingStrongBranchState {
    /// Worker that paused this node.
    pub worker: clock::WorkerId,
    /// Full paused parent node record.
    pub node: store::NodeRecord,
    /// Proven exact dual lower bound of the paused node.
    pub dual_bound: number::Rational,
    /// Approximate LP relaxation objective of the paused node.
    pub parent_obj: f64,
}

/// Parallel child-probe batch metadata paired with [`PendingStrongBranchState`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PendingStrongBranchBatch {
    /// Warm-start basis snapshot captured at the paused node LP.
    pub parent_basis: basis::BasisSnapshot,
    /// Ranked fractional branching candidates awaiting probe scores.
    pub ordered: Vec<(branch::BranchCandidate, f64)>,
    /// Unscored candidate subset dispatched to worker probe buckets.
    pub candidates: Vec<branch::BranchCandidate>,
    /// Probe pivot/work budget applied uniformly to every worker bucket.
    pub budget: branch::BranchBudget,
}

/// Coordinator-held paused parent node waiting on parallel shallow strong-branching probes.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PendingStrongBranch {
    /// Paused parent node identity and exact dual lower bound.
    pub node_state: PendingStrongBranchState,
    /// Parallel strong-branching probe batch specification.
    pub batch: PendingStrongBranchBatch,
}

/// Deterministic worker assignment dispatched across barrier epochs.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum EpochTask {
    /// Process a search tree node (popped from open frontier or resumed from paused state).
    ProcessNode {
        /// Active search node record checked out for this worker.
        node: store::NodeRecord,
        /// Scheduling directives attached to this node.
        options: NodeTaskOptions,
    },
    /// Probe a slice of fractional strong-branching candidates for a shallow node.
    StrongBranchProbe {
        /// Parent lineage, path bounds, warm basis, and objective.
        context: ProbeTaskContext,
        /// Candidate subset assigned to this worker.
        candidates: Vec<branch::BranchCandidate>,
        /// Deterministic probe budget.
        budget: branch::BranchBudget,
    },
    /// Execute a root primal heuristic pass on parallel workers after the root LP resolves.
    RootHeuristic {
        /// Heuristic role assigned to this worker.
        role: RootHeurRole,
        /// Shared root basis, primals, and cutoff.
        context: RootHeurContext,
    },
    /// Execute one bounded work slice of a chunked sub-MIP heuristic.
    SubMipChunk {
        /// Sub-MIP family, points, and budget slice.
        spec: SubMipTaskSpec,
        /// Optional exact LP objective cutoff.
        cutoff: Option<i64>,
    },
    /// Remain idle during this epoch when neither frontier nodes nor background work apply.
    Idle,
}

/// Mutable heuristic rotation cursor and deferred-root stage tracked in [`PolicyState`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PolicyCursorState {
    /// Round-robin candidate offset for [`pick_due_tree_heuristic`].
    pub next_heur_idx: usize,
    /// Whether deferred post-LP root pump/sprint still awaits node warmup.
    pub deferred_root: DeferredRootStage,
}

/// Formulation restart generation tracking state inside [`PolicyState`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RestartCursorState {
    /// Total restarts executed on the current lexicographic level.
    pub done: u16,
    /// Processed node count recorded when the previous restart completed.
    pub last_nodes: u64,
}

/// Persistent pure-policy scheduler state carried across epochs on a lexicographic level.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PolicyState {
    /// Smoothed adaptive heuristic manager and per-family cooldown ledgers.
    pub heur_mgr: heuristics::HeuristicManager,
    /// UCB1 multi-armed diving strategy selector ledger.
    pub dive_bandit: heuristics::DiveBanditLedger,
    /// Round-robin heuristic cursor and deferred root heuristic stage.
    pub heuristics: PolicyCursorState,
    /// Restart counter and cooldown node watermark.
    pub restarts: RestartCursorState,
}

impl PolicyState {
    /// Creates initial scheduler policy state for a fresh lexicographic level.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// High-level policy switches computed once per epoch by [`plan_epoch`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EpochDirectives {
    /// Node frontier selection rule applied when popping fresh worker nodes.
    pub pop_strategy: store::PopStrategy,
    /// Diving strategy selected deterministically by [`heuristics::DiveBanditLedger`].
    pub dive_strategy: dive::DiveStrategy,
    /// Whether newly popped workers may pause for parallel shallow strong branching.
    pub allow_shallow_sb: ShallowSbDirective,
    /// Whether workers should synchronize global shared cuts before this epoch.
    pub cut_sync: CutSyncDirective,
}

/// Pure policy assignment planned for a single logical worker slot in [`EpochPlan`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum SlotPlan {
    /// Resume the worker's already-paused strong-branching parent node.
    ResumePaused {
        /// Worker owning the paused record.
        worker: clock::WorkerId,
        /// Scheduled heuristic (always `None` for resumed parents).
        tree_cuts: TreeCutDirective,
        /// Shallow strong-branching eligibility for this resumed node.
        shallow_sb: ShallowSbDirective,
    },
    /// Continue an in-progress chunked sub-MIP session already paused on this worker slot.
    ContinueSubMip {
        /// Grain-scaled continuation chunk budget.
        budget_raw: u64,
        /// Optional objective cutoff.
        cutoff: Option<i64>,
    },
    /// Start a newly scheduled large-neighborhood sub-MIP session on this slot.
    StartSubMip {
        /// Full sub-MIP task specification.
        spec: SubMipTaskSpec,
        /// Optional objective cutoff.
        cutoff: Option<i64>,
    },
    /// Pop the next open node from [`store::NodeStore`] using the planned pop strategy.
    PopFrontier {
        /// Scheduled tree heuristic candidate if due, applied prior to popping node metadata if needed.
        tree_heur: Option<heuristics::HeuristicId>,
        /// Shallow strong-branching eligibility for this worker.
        shallow_sb: ShallowSbDirective,
    },
    /// Leave this worker idle in this epoch.
    Idle,
}

/// Complete data-only epoch schedule returned by [`plan_epoch`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct EpochPlan {
    /// Global epoch selection, diving, shallow strong branching, and cut-sync directives.
    pub directives: EpochDirectives,
    /// Ordered per-worker policy slots (`0..num_workers`).
    pub slots: Vec<SlotPlan>,
    /// Next round-robin tree-heuristic cursor after assigning this epoch's tree heuristics.
    pub next_heur_idx: usize,
    /// Number of sequential fallback tree-cut checks needed (`popped.depth <= cfg.cuts.schedule.node_max_depth`).
    pub tree_cuts_enabled: bool,
}

/// Read-only runtime availability flags supplied by the coordinator to [`plan_epoch`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct EpochAvailability<'a> {
    /// Logical worker pool size (`>= 1`).
    pub num_workers: usize,
    /// Number of currently paused intra-epoch strong-branching nodes across workers.
    pub paused_count: usize,
    /// Per-worker indicator of whether `worker` currently holds a paused SB parent node.
    pub worker_has_paused_sb: &'a [bool],
    /// Per-worker indicator of whether `worker` currently holds a paused sub-MIP session.
    pub worker_has_paused_submip: &'a [bool],
}

/// Resolves the effective cutting-plane separator bitmask respecting explicit caller configuration.
///
/// When cutting planes are disabled (`cfg.policy.enabled.is_off()`), `cfg.policy.family_bits == 0`,
/// or `cfg.policy.family_boost == types::CutFamilyBoost::Fixed`, caller bitmasks are returned
/// verbatim without adding extra families.
#[must_use]
pub fn effective_cut_families(
    cfg: &config::CutConfig,
    problem: &problem::MipProblem,
    scope: CutScope,
) -> u16 {
    if cfg.policy.enabled.is_off() || cfg.policy.family_bits == 0 {
        return 0;
    }
    let mut bits = cfg.policy.family_bits;
    if scope == CutScope::Node {
        return bits;
    }
    let types::CutFamilyBoost::Adaptive {
        compact_row_limit,
        wide_col_min,
        wide_row_limit,
    } = cfg.policy.family_boost
    else {
        return bits;
    };

    let rows = problem.rows().len();
    let cols = problem.columns().len();
    if rows <= compact_row_limit {
        bits |= 1_u16 << cut::SeparatorSlot::StrongCg.index();
        bits |= 1_u16 << cut::SeparatorSlot::Implied.index();
    } else if cols >= wide_col_min && rows <= wide_row_limit {
        bits |= 1_u16 << cut::SeparatorSlot::StrongCg.index();
    }

    bits
}

/// Selects effective execution parallelism respecting [`config::WorkConfig::parallel_threshold`].
#[must_use]
pub fn select_effective_execution(
    execution: &exec::Execution,
    work: &config::WorkConfig,
    problem: &problem::MipProblem,
) -> exec::Execution {
    if execution.workers().get() == 1 {
        return exec::Execution::Inline;
    }
    let force_inline = match work.parallel_threshold {
        types::ParallelThreshold::AlwaysParallel => false,
        types::ParallelThreshold::InlineBelow { max_cols, max_rows } => {
            problem.columns().len() <= max_cols
                && problem.rows().len() <= max_rows
                && problem.families().is_empty()
        }
    };

    if force_inline {
        exec::Execution::Inline
    } else {
        execution.clone()
    }
}

/// Classifies whether `problem` is a large MIP (`>= 1_000` columns or `>= 10_000` nonzeros).
#[must_use]
pub fn is_large_mip(problem: &problem::MipProblem) -> bool {
    if problem.columns().len() >= LARGE_MIP_COL_MIN {
        return true;
    }
    let nnz: usize = problem
        .rows()
        .iter()
        .map(|(_, row)| row.terms().len())
        .sum();

    nnz >= LARGE_MIP_NNZ_MIN
}

/// Computes root primal portfolio roles and phase budget caps from static config and metrics.
#[must_use]
pub fn plan_root_heuristics(
    cfg: &config::EngineConfig,
    metrics_state: &metrics::SearchMetrics,
    num_workers: usize,
    pre_lp_incumbent: PreLpIncumbentStatus,
) -> Option<RootHeurPlan> {
    if cfg.dive.sprint.enabled.is_off()
        && cfg.dive.pump.mode == types::PumpMode::Off
        && cfg.dive.lp_free.rapid.is_off()
        && cfg.dive.pass.cadence.period == 0
        && cfg.heur.submip.rins.enabled.is_off()
    {
        return None;
    }

    let root_lp_raw = metrics_state
        .phase_raw(metrics::Phase::RootLp)
        .max(cfg.heur.pace.lp_floor);
    let phase_cap = root_lp_raw
        .saturating_mul(8)
        .clamp(ROOT_HEUR_PHASE_MIN, ROOT_HEUR_PHASE_MAX);

    if num_workers <= 1 {
        let had_pre = pre_lp_incumbent == PreLpIncumbentStatus::Present;
        let mut roles = vec![RootHeurRole::Rounding];
        if had_pre && cfg.heur.submip.rins.enabled.is_on() {
            roles.push(RootHeurRole::Rens);
        }
        if !had_pre && cfg.dive.lp_free.rapid.is_on() {
            roles.push(RootHeurRole::LpFreeWalk);
        }
        if !had_pre && cfg.heur.submip.rins.enabled.is_on() {
            roles.push(RootHeurRole::Rens);
        }
        if cfg.dive.pass.cadence.period > 0 {
            roles.push(RootHeurRole::Dive(dive::DiveStrategy::Fractional));
            roles.push(RootHeurRole::Dive(dive::DiveStrategy::Coefficient));
            roles.push(RootHeurRole::Dive(dive::DiveStrategy::VectorLength));
        }
        if !had_pre {
            if cfg.dive.pump.mode != types::PumpMode::Off {
                roles.push(RootHeurRole::Pump);
            }
            if cfg.dive.sprint.enabled.is_on() {
                roles.push(RootHeurRole::Sprint);
            }
        }
        return Some(RootHeurPlan {
            roles,
            phase_cap,
            stop_on_incumbent_improvement: true,
            marks_deferred_done: !had_pre,
        });
    }

    let strategies = [
        dive::DiveStrategy::Fractional,
        dive::DiveStrategy::Coefficient,
        dive::DiveStrategy::VectorLength,
        dive::DiveStrategy::Guided,
    ];
    let mut roles = Vec::with_capacity(num_workers);
    for w in 0..num_workers {
        let role = match w {
            0 => RootHeurRole::Rounding,
            1 => {
                if cfg.dive.lp_free.rapid.is_on() {
                    RootHeurRole::LpFreeWalk
                } else if cfg.dive.pass.cadence.period > 0 {
                    RootHeurRole::Dive(dive::DiveStrategy::Fractional)
                } else {
                    RootHeurRole::Rounding
                }
            }
            2 => {
                if cfg.heur.submip.rins.enabled.is_on() {
                    RootHeurRole::Rens
                } else if cfg.dive.pass.cadence.period > 0 {
                    RootHeurRole::Dive(dive::DiveStrategy::Coefficient)
                } else {
                    RootHeurRole::LpFreeWalk
                }
            }
            3 => {
                if cfg.dive.pass.cadence.period > 0 {
                    RootHeurRole::Dive(dive::DiveStrategy::Fractional)
                } else {
                    RootHeurRole::LpFreeWalk
                }
            }
            idx => {
                let strat = strategies
                    .get((idx - 4) % strategies.len())
                    .copied()
                    .unwrap_or(dive::DiveStrategy::Fractional);
                RootHeurRole::Dive(strat)
            }
        };
        roles.push(role);
    }

    Some(RootHeurPlan {
        roles,
        phase_cap,
        stop_on_incumbent_improvement: false,
        marks_deferred_done: false,
    })
}

/// Plans deferred post-LP root pump and sprint passes once node warmup passes
/// `DEFERRED_ROOT_MIN_NODES`.
#[must_use]
pub fn plan_deferred_root_heuristics(
    cfg: &config::EngineConfig,
    metrics_state: &metrics::SearchMetrics,
    deferred_root: DeferredRootStage,
    has_incumbent: bool,
    has_root_state: bool,
) -> Option<RootHeurPlan> {
    if deferred_root != DeferredRootStage::Pending
        || metrics_state.nodes_processed() < DEFERRED_ROOT_MIN_NODES
    {
        return None;
    }

    let mut roles = Vec::new();
    if !has_incumbent && has_root_state {
        if cfg.dive.pump.mode != types::PumpMode::Off {
            roles.push(RootHeurRole::Pump);
        }
        if cfg.dive.sprint.enabled.is_on() {
            roles.push(RootHeurRole::Sprint);
        }
    }

    let root_lp_raw = metrics_state
        .phase_raw(metrics::Phase::RootLp)
        .max(cfg.heur.pace.lp_floor);
    let phase_cap = root_lp_raw
        .saturating_mul(8)
        .clamp(ROOT_HEUR_PHASE_MIN, ROOT_HEUR_PHASE_MAX);

    Some(RootHeurPlan {
        roles,
        phase_cap,
        stop_on_incumbent_improvement: true,
        marks_deferred_done: true,
    })
}

/// Pure-policy epoch planner inspecting `&PolicyState`, `&state::SharedState`,
/// `&metrics::SearchMetrics`, and runtime availability without mutating solver state.
#[must_use]
pub fn plan_epoch(
    policy: &PolicyState,
    shared: &state::SharedState,
    metrics_state: &metrics::SearchMetrics,
    ctx: &state::LevelContext,
    cfg: &config::EngineConfig,
    root_primals: Option<&Vec<f64>>,
    avail: EpochAvailability<'_>,
) -> EpochPlan {
    let dive_strategy = policy.dive_bandit.select(
        root_primals.is_some(),
        metrics_state.nodes_processed(),
        shared.incumbent.is_some(),
    );
    let pop_strategy = select_pop_strategy(shared, metrics_state);
    let allow_shallow_sb = if avail.num_workers > 1
        && avail.paused_count == 0
        && shared.tree.node_store.frontier_len() < avail.num_workers
    {
        ShallowSbDirective::Eligible
    } else {
        ShallowSbDirective::Disabled
    };
    let tree_cuts_enabled = cfg.cuts.policy.enabled.is_on()
        && !cfg.certified.is_on()
        && metrics_state.nodes_processed() >= cfg.cuts.schedule.node_min_processed;

    let mut sb_assigned = false;
    let mut heur_cursor = policy.heuristics.next_heur_idx;
    let mut slots = Vec::with_capacity(avail.num_workers);
    let mut remaining_frontier = shared.tree.node_store.frontier_len();
    let cutoff = shared
        .incumbent_objective()
        .and_then(|inc| ctx.objective.cutoff_config.safe_lp_cutoff(inc));

    for w in 0..avail.num_workers {
        let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
        if avail.worker_has_paused_sb.get(w).copied().unwrap_or(false) {
            let give_sb = allow_shallow_sb == ShallowSbDirective::Eligible && !sb_assigned;
            if give_sb {
                sb_assigned = true;
            }
            slots.push(SlotPlan::ResumePaused {
                worker: wid,
                tree_cuts: TreeCutDirective::Skip,
                shallow_sb: if give_sb {
                    ShallowSbDirective::Eligible
                } else {
                    ShallowSbDirective::Disabled
                },
            });
            continue;
        }

        if avail
            .worker_has_paused_submip
            .get(w)
            .copied()
            .unwrap_or(false)
        {
            slots.push(SlotPlan::ContinueSubMip {
                budget_raw: cfg.work.slice.grain.get().saturating_mul(4),
                cutoff: None,
            });
            continue;
        }

        let scheduled_submip = if avail.num_workers == 1
            && !cfg.certified.is_on()
            && metrics_state.epochs() >= 1
            && remaining_frontier > 0
            && (shared.incumbent.is_some() || root_primals.is_some())
        {
            maybe_make_submip_task(policy, shared, metrics_state, ctx, cfg, root_primals)
        } else {
            None
        };

        if let Some(spec) = scheduled_submip {
            slots.push(SlotPlan::StartSubMip { spec, cutoff });
            continue;
        }

        if remaining_frontier > 0 {
            remaining_frontier -= 1;
            let tree_heur = pick_due_tree_heuristic(
                &policy.heur_mgr,
                shared,
                metrics_state,
                cfg,
                &mut heur_cursor,
            );
            let give_sb = allow_shallow_sb == ShallowSbDirective::Eligible && !sb_assigned;
            if give_sb {
                sb_assigned = true;
            }
            slots.push(SlotPlan::PopFrontier {
                tree_heur,
                shallow_sb: if give_sb {
                    ShallowSbDirective::Eligible
                } else {
                    ShallowSbDirective::Disabled
                },
            });
        } else if !cfg.certified.is_on()
            && (shared.incumbent.is_some() || root_primals.is_some())
            && w > 0
        {
            if let Some(spec) =
                maybe_make_submip_task(policy, shared, metrics_state, ctx, cfg, root_primals)
            {
                slots.push(SlotPlan::StartSubMip { spec, cutoff });
            } else {
                slots.push(SlotPlan::Idle);
            }
        } else {
            slots.push(SlotPlan::Idle);
        }
    }

    EpochPlan {
        directives: EpochDirectives {
            pop_strategy,
            dive_strategy,
            allow_shallow_sb,
            cut_sync: CutSyncDirective::Sync,
        },
        slots,
        next_heur_idx: heur_cursor,
        tree_cuts_enabled,
    }
}

/// Evaluates whether a tree node at `depth` should run in-tree cutting-plane separation.
#[must_use]
pub fn should_run_tree_cuts(
    cfg: &config::EngineConfig,
    metrics_state: &metrics::SearchMetrics,
    depth: u32,
) -> bool {
    cfg.cuts.policy.enabled.is_on()
        && !cfg.certified.is_on()
        && depth <= cfg.cuts.schedule.node_max_depth
        && metrics_state.nodes_processed() >= cfg.cuts.schedule.node_min_processed
}

/// Selects the frontier node selection rule (`BestBound`, `Plunge`, or `PlungeUp`) cleanly
/// from incumbent state, processed epochs, and node-LP work blocks.
#[must_use]
pub fn select_pop_strategy(
    shared: &state::SharedState,
    metrics_state: &metrics::SearchMetrics,
) -> store::PopStrategy {
    if shared.incumbent.is_none() {
        let epoch_idx = metrics_state.epochs();
        let work_block = metrics_state.phase_raw(metrics::Phase::NodeLp) / NODE_PLUNGE_BLOCK_RAW;
        let use_policy = epoch_idx.is_multiple_of(NO_INC_POLICY_EPOCH_MODULO)
            || work_block % NO_INC_POLICY_BLOCK_MODULO == NO_INC_POLICY_BLOCK_MODULO - 1;
        if use_policy {
            store::PopStrategy::Policy
        } else if work_block.is_multiple_of(2) {
            store::PopStrategy::Plunge
        } else {
            store::PopStrategy::PlungeUp
        }
    } else if !metrics_state.epochs().is_multiple_of(2) {
        store::PopStrategy::Plunge
    } else {
        store::PopStrategy::Policy
    }
}

/// Returns `true` when both an incumbent and a dual bound exist and the relative optimality gap is
/// below `TIGHT_GAP_THRESHOLD` (`1.0%`).
#[must_use]
pub fn has_tight_gap(shared: &state::SharedState, metrics_state: &metrics::SearchMetrics) -> bool {
    let Some(inc) = shared.incumbent_objective() else {
        return false;
    };
    let Some(lb) = shared
        .tree
        .node_store
        .global_lower_bound()
        .or_else(|| metrics_state.dual_bound().cloned())
    else {
        return false;
    };
    let gap = inc.clone() - lb;
    let Some(gap_f) = gap.to_big_rational().to_f64() else {
        return false;
    };
    let Some(inc_f) = inc.to_big_rational().to_f64() else {
        return false;
    };
    let denom = inc_f.abs().max(1.0);

    gap_f >= 0.0 && (gap_f / denom) < TIGHT_GAP_THRESHOLD
}

/// Picks the next due tree-stage primal heuristic in rotating canonical candidate order.
pub fn pick_due_tree_heuristic(
    heur_mgr: &heuristics::HeuristicManager,
    shared: &state::SharedState,
    metrics_state: &metrics::SearchMetrics,
    cfg: &config::EngineConfig,
    cursor: &mut usize,
) -> Option<heuristics::HeuristicId> {
    if cfg.certified.is_on() {
        return None;
    }
    let tree_heur_raw = metrics_state.phase_raw(metrics::Phase::TreeHeuristics);
    let lp_ref = metrics_state.node_lp_raw().max(cfg.heur.pace.lp_floor);
    let has_inc = shared.incumbent.is_some();
    let tight_gap = has_tight_gap(shared, metrics_state);
    let max_heur = if tight_gap {
        lp_ref / 16 + TREE_HEUR_TIGHT_GAP_FLOOR
    } else if has_inc {
        lp_ref / 8 + TREE_HEUR_INC_FLOOR
    } else {
        lp_ref / 2 + TREE_HEUR_NO_INC_FLOOR
    };
    if tree_heur_raw > max_heur {
        return None;
    }

    let nodes = metrics_state.nodes_processed();
    let candidates: &[heuristics::HeuristicId] = if has_inc {
        &[
            heuristics::HeuristicId::Rounding,
            heuristics::HeuristicId::Diving,
            heuristics::HeuristicId::CutoffJump,
            heuristics::HeuristicId::Breakout,
        ]
    } else if nodes <= TREE_HEUR_EARLY_NODE_WINDOW {
        if cfg.dive.pass.cadence.period > 0
            && (nodes <= cfg.dive.pass.cadence.early
                || nodes.is_multiple_of(EARLY_TREE_DIVE_MODULO))
            && heur_mgr.is_due(
                heuristics::HeuristicId::Diving,
                metrics_state,
                has_inc,
                &cfg.heur,
            )
        {
            return Some(heuristics::HeuristicId::Diving);
        }
        &[
            heuristics::HeuristicId::Rounding,
            heuristics::HeuristicId::FeasibilityJump,
            heuristics::HeuristicId::Diving,
            heuristics::HeuristicId::Breakout,
            heuristics::HeuristicId::ShiftPropagate,
        ]
    } else {
        &[
            heuristics::HeuristicId::Rounding,
            heuristics::HeuristicId::FeasibilityJump,
            heuristics::HeuristicId::Diving,
            heuristics::HeuristicId::Breakout,
        ]
    };

    for offset in 0..candidates.len() {
        let idx = (*cursor + offset) % candidates.len();
        let Some(&hid) = candidates.get(idx) else {
            continue;
        };
        if heur_mgr.is_due(hid, metrics_state, has_inc, &cfg.heur) {
            *cursor = (idx + 1) % candidates.len();
            return Some(hid);
        }
    }

    None
}

/// Evaluates whether a background/periodic sub-MIP LNS pass (`Rins`, `Rens`, `LocalBranching`, or
/// `Proximity`) is due and constructs its [`SubMipTaskSpec`].
#[must_use]
pub fn maybe_make_submip_task(
    policy: &PolicyState,
    shared: &state::SharedState,
    metrics_state: &metrics::SearchMetrics,
    ctx: &state::LevelContext,
    cfg: &config::EngineConfig,
    root_primals: Option<&Vec<f64>>,
) -> Option<SubMipTaskSpec> {
    let submip_raw = metrics_state.phase_raw(metrics::Phase::SubMip);
    let lp_ref = metrics_state.node_lp_raw().max(cfg.heur.pace.lp_floor);
    let has_inc = shared.incumbent.is_some();
    let base_share = u64::from(cfg.heur.submip.budget.share_per_mille.get());
    let share_pm = if has_tight_gap(shared, metrics_state) {
        base_share.min(62)
    } else if has_inc {
        base_share.min(125)
    } else {
        base_share
    };
    let max_submip = lp_ref.saturating_mul(share_pm) / 1_000 + SUBMIP_BUDGET_FLOOR;
    if submip_raw >= max_submip {
        return None;
    }

    let kind = if has_inc
        && cfg.heur.submip.rins.enabled.is_on()
        && policy.heur_mgr.is_due(
            heuristics::HeuristicId::Rins,
            metrics_state,
            has_inc,
            &cfg.heur,
        ) {
        submip::SubMipKind::Rins
    } else if !has_inc
        && root_primals.is_some()
        && policy
            .heur_mgr
            .ledger(heuristics::HeuristicId::Rens)
            .calls()
            < u64::from(cfg.heur.tree_rens.max_runs)
        && policy.heur_mgr.is_due(
            heuristics::HeuristicId::Rens,
            metrics_state,
            has_inc,
            &cfg.heur,
        )
    {
        submip::SubMipKind::Rens
    } else if has_inc
        && cfg.heur.submip.neighborhood.local_branching_enabled.is_on()
        && policy.heur_mgr.is_due(
            heuristics::HeuristicId::LocalBranching,
            metrics_state,
            has_inc,
            &cfg.heur,
        )
    {
        submip::SubMipKind::LocalBranching
    } else if has_inc
        && cfg.heur.submip.neighborhood.proximity_enabled.is_on()
        && policy.heur_mgr.is_due(
            heuristics::HeuristicId::Proximity,
            metrics_state,
            has_inc,
            &cfg.heur,
        )
    {
        submip::SubMipKind::Proximity
    } else {
        return None;
    };

    let inc_vals = shared.incumbent.as_ref().map(|inc| {
        ctx.problems
            .problem
            .columns()
            .iter()
            .map(|(cid, _)| {
                ctx.problems
                    .postsolve
                    .original(cid)
                    .and_then(|orig_c| inc.candidate.values.get(orig_c.slot()))
                    .and_then(number::Rational::as_i128)
                    .map_or(0, |v| {
                        i64::try_from(v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)))
                            .unwrap_or(0)
                    })
            })
            .collect()
    });
    let hid = match kind {
        submip::SubMipKind::Rins => heuristics::HeuristicId::Rins,
        submip::SubMipKind::Rens | submip::SubMipKind::Fixing => heuristics::HeuristicId::Rens,
        submip::SubMipKind::LocalBranching => heuristics::HeuristicId::LocalBranching,
        submip::SubMipKind::Proximity => heuristics::HeuristicId::Proximity,
    };
    let budget_raw =
        policy
            .heur_mgr
            .budget_cap(hid, metrics_state, cfg.work.slice.grain.get(), &cfg.heur);

    Some(SubMipTaskSpec {
        kind,
        relaxed: root_primals.cloned(),
        incumbent: inc_vals,
        budget_raw,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::exec;
    use milp_core::model::{builder, column, level, problem, row};
    use milp_cuts::cut;
    use milp_lp::structure;
    use milp_presolve::postsolve;

    use crate::config;
    use crate::config::types;
    use crate::metrics;
    use crate::node::state;
    use crate::schedule;

    fn tiny_problem() -> Arc<problem::MipProblem> {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let o0 = b.objective(vec![(x, 1)]).unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        Arc::new(b.build())
    }

    #[test]
    fn cut_family_boost_honors_explicit_disable_and_fixed_mode() {
        let prob = tiny_problem();

        // Disabled cuts stay disabled on tiny models.
        let off = config::CutConfig::off();
        assert_eq!(
            schedule::effective_cut_families(&off, &prob, schedule::CutScope::Root),
            0
        );

        // Fixed family policy preserves exact caller mask.
        let custom_mask = 1_u16 << cut::SeparatorSlot::Mir.index();
        let fixed = config::CutConfig::with_families(custom_mask);
        assert_eq!(
            schedule::effective_cut_families(&fixed, &prob, schedule::CutScope::Root),
            custom_mask
        );

        // Default Adaptive policy augments compact root models with StrongCg and Implied.
        let default_cfg = config::CutConfig::default();
        let boosted =
            schedule::effective_cut_families(&default_cfg, &prob, schedule::CutScope::Root);
        assert_ne!(boosted & (1_u16 << cut::SeparatorSlot::StrongCg.index()), 0);
        assert_ne!(boosted & (1_u16 << cut::SeparatorSlot::Implied.index()), 0);
        assert_eq!(
            schedule::effective_cut_families(&default_cfg, &prob, schedule::CutScope::Node),
            default_cfg.policy.family_bits
        );
    }

    #[test]
    fn parallel_threshold_honors_always_parallel_on_small_models() {
        let prob = tiny_problem();

        let exec_policy = exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap());
        let default_work = config::WorkConfig::default();
        assert_eq!(
            schedule::select_effective_execution(&exec_policy, &default_work, &prob)
                .workers()
                .get(),
            1
        );

        let forced = config::WorkConfig {
            parallel_threshold: types::ParallelThreshold::AlwaysParallel,
            ..config::WorkConfig::default()
        };
        assert_eq!(
            schedule::select_effective_execution(&exec_policy, &forced, &prob)
                .workers()
                .get(),
            4
        );
    }

    #[test]
    fn plan_epoch_produces_deterministic_slots_without_mutating_state() {
        let prob = tiny_problem();
        let (lvl, _) = prob.objectives().levels().next().expect("objective");

        let ctx = state::LevelContext::new(
            Arc::clone(&prob),
            Arc::clone(&prob),
            Arc::new(postsolve::Postsolve::identity()),
            &structure::Structure::new(),
            lvl,
            Vec::new(),
        );
        let cfg = config::EngineConfig::default();
        let shared = state::SharedState::new(prob.columns().len(), &cfg);
        let metrics_state = metrics::SearchMetrics::default();
        let policy = schedule::PolicyState::new();

        let plan = schedule::plan_epoch(
            &policy,
            &shared,
            &metrics_state,
            &ctx,
            &cfg,
            None,
            schedule::EpochAvailability {
                num_workers: 2,
                paused_count: 0,
                worker_has_paused_sb: &[false, false],
                worker_has_paused_submip: &[false, false],
            },
        );

        assert_eq!(plan.slots.len(), 2);
        assert!(matches!(plan.slots.first(), Some(schedule::SlotPlan::Idle)));
    }
}
