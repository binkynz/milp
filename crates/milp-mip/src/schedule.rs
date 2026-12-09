//! Pure-policy deterministic MIP search scheduler and centralized work-budget catalog.
//!
//! Coordinates root cutting-plane family activation ([`effective_cut_families`]),
//! execution-parallelism gating ([`select_effective_execution`]), root primal portfolio planning
//! ([`plan_root_heuristics`], [`plan_deferred_root_heuristics`]), per-epoch frontier/worker
//! task selection ([`epoch::plan_epoch`]), tree cutting-plane triggers, sub-MIP selection, and barrier
//! restart evaluation strictly from deterministic [`crate::metrics::SearchMetrics`] and
//! [`crate::node::state::SharedState`].
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - Emilie Danna, Edward Rothberg, Claude Le Pape (2005). Exploring relaxation induced
//!   neighborhoods to improve MIP solutions. Mathematical Programming 102(1):71-90.
//! - Gregor Hendel (2022). Adaptive large neighborhood search for mixed integer programming.
//!   Mathematical Programming Computation 14(2):185-221.

pub mod epoch;
pub mod heuristics;
pub mod restart;
#[cfg(test)]
mod tests;

use milp_core::model::problem;
use milp_core::space::node as space_node;
use milp_core::{clock, exec};
use milp_cuts::cut;
use milp_exact::number;
use milp_lp::{basis, structure};

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{branch, store};
use crate::primal::{dive, submip};

/// Maximum stall epochs considered when accelerating heuristic cooldowns (`12`).
pub(crate) const STALL_BOOST_MAX_EPOCHS: u64 = 12;
/// Heuristic LP share threshold (35%) above which LP-heavy heuristics throttle (`350_000`).
pub(crate) const LP_PRESSURE_THROTTLE_PPM: u64 = 350_000;
/// Heuristic LP share threshold (50%) above which LP-free heuristics accelerate (`500_000`).
pub(crate) const LP_PRESSURE_AGILE_PPM: u64 = 500_000;
/// Relative LP optimality gap threshold (20%) above which a pre-LP incumbent does not
/// throttle post-LP root heuristics (`200_000`).
pub(crate) const PRE_LP_WIDE_GAP_PPM: u64 = 200_000;
/// Processed node threshold enabling early tree diving without an incumbent (`256`).
pub(crate) const EARLY_DIVE_NODE_WINDOW: u64 = 256;
/// Failed-work threshold below which dual progress resets a heuristic's miss counter (`100_000`).
pub(crate) const DUAL_RESET_FAILED_WORK_FLOOR: u64 = 100_000;
/// Minimum heuristic budget floor cap in raw work units (`4_096`).
pub(crate) const HEUR_BUDGET_FLOOR_CAP: u64 = 4_096;

/// Minimum deterministic work cap for the fast pre-LP constructive tier (`8_192`).
pub(crate) const PRE_LP_FAST_WORK_FLOOR: u64 = 8_192;
/// Maximum deterministic work cap for the fast pre-LP constructive tier (`65_536`).
pub(crate) const PRE_LP_FAST_WORK_CAP: u64 = 65_536;
/// Default `HeuristicManager` budget ceiling for `SetCover` (`262_144`).
pub(crate) const SET_COVER_BUDGET_CAP: u64 = 262_144;
/// Maximum raw work cap allocated to pre-LP lock fixing (`1_048_576`).
pub(crate) const PRE_LP_LOCK_FIXING_CAP: u64 = 1_048_576;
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

/// Minimum matrix-proportional reference work anchor (`8_192`).
pub(crate) const ROOT_REF_WORK_FLOOR: u64 = 8_192;
/// Maximum matrix-proportional reference work anchor (`262_144`).
pub(crate) const ROOT_REF_WORK_CAP: u64 = 262_144;
/// Maximum nonzero bonus added to no-incumbent root heuristic phase cap (`524_288`).
pub(crate) const ROOT_NO_INC_NNZ_CAP: u64 = 524_288;
/// Maximum opening root LP work value used to seed root cut selection (`524_288`).
pub(crate) const ROOT_CUT_SEED_LP_CAP: u64 = 524_288;
/// Maximum work cap granted to LP-free walk and root sprint/diving heuristics (`2_097_152`).
pub(crate) const ROOT_WALK_WORK_CAP: u64 = 2_097_152;
/// Maximum total root LP-free walk budget scaled from root LP work (`4_194_304`).
pub(crate) const ROOT_WALK_PHASE_MAX: u64 = 4_194_304;
/// Maximum work cap granted to pre-LP feasibility walk before root LP (`2_097_152`).
pub(crate) const PRE_LP_WALK_WORK_CAP: u64 = 2_097_152;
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
pub(crate) const TIGHT_GAP_THRESHOLD: f64 = 0.01;
/// Fallback tree-diving frequency modulo once node count leaves `early` window (`8`).
pub(crate) const EARLY_TREE_DIVE_MODULO: u64 = 8;
/// Epoch modulo selecting best-bound [`store::PopStrategy::Policy`] when seeking an incumbent (`32`).
pub(crate) const NO_INC_POLICY_EPOCH_MODULO: u64 = 32;
/// Work-block modulo phase selecting best-bound vs plunging without an incumbent (`6`).
pub(crate) const NO_INC_POLICY_BLOCK_MODULO: u64 = 6;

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

/// Whether sequential root heuristic execution halts immediately upon improving the incumbent.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootHeurStopPolicy {
    /// Halt sequential single-worker portfolio once an improving incumbent is found.
    StopOnImprovement,
    /// Dispatch all parallel worker slots in one epoch without sequential early-stop.
    RunAllWorkers,
}

/// Whether executing a [`RootHeurPlan`] finishes the deferred root-heuristic stage.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeferredRootTransition {
    /// Preserve [`DeferredRootStage::Pending`] so tree warmup may still trigger deferred passes.
    KeepPending,
    /// Advance to [`DeferredRootStage::Done`].
    MarkDone,
}

/// Pure policy plan emitted by [`plan_root_heuristics`] and [`plan_deferred_root_heuristics`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootHeurPlan {
    /// Ordered sequence of root heuristic roles for single-worker fallback or parallel fanout.
    pub roles: Vec<RootHeurRole>,
    /// Phase work budget ceiling granted to dive/pump/sprint stages (`config::HeurPaceConfig`).
    pub phase_cap: u64,
    /// Early-stop behavior across sequential root roles.
    pub stop_policy: RootHeurStopPolicy,
    /// Transition applied to [`DeferredRootStage`] once dispatched.
    pub deferred_stage: DeferredRootTransition,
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
    /// Decision depth of the paused parent node.
    pub depth: u32,
    /// Parent LP warm-start basis snapshot.
    pub parent_basis: basis::BasisSnapshot,
    /// Approximate parent relaxation objective value.
    pub parent_obj: f64,
}

/// Whether post-LP [`RootHeurRole::LpFreeWalk`] should scan static global locks again.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LockScanPolicy {
    /// Scan static column locks on active problem bounds.
    #[default]
    ScanStatic,
    /// Skip static lock scan because pre-LP already scanned unchanged global bounds.
    SkipStatic,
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
    /// Remaining root heuristic phase work budget allocated to this role.
    pub phase_budget: Option<u64>,
    /// Whether static lock fixing should be skipped when pre-LP already scanned global bounds.
    pub lock_scan: LockScanPolicy,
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
    /// Proven exact dual lower bound of the paused node (`None` represents `-inf`).
    pub dual_bound: Option<number::Rational>,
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
    /// Round-robin candidate offset for [`epoch::pick_due_tree_heuristic`].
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

/// High-level policy switches computed once per epoch by [`epoch::plan_epoch`].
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

/// Resolves the effective cutting-plane separator bitmask respecting explicit caller configuration.
///
/// When cutting planes are disabled (`cfg.policy.enabled.is_off()`), `cfg.policy.family_bits == 0`,
/// or `cfg.policy.family_boost == types::CutFamilyBoost::Fixed`, caller bitmasks are returned
/// verbatim without adding extra families.
#[must_use]
pub fn effective_cut_families(
    cfg: &config::CutConfig,
    problem: &problem::MipProblem,
    structure: &structure::Structure,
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
        flow_row_limit,
        flow_col_limit,
        implied_col_limit,
        ..
    } = cfg.policy.family_boost
    else {
        return bits;
    };

    const MEDIUM_STRONG_CG_ROW_LIMIT: usize = 1_850;
    const MEDIUM_STRONG_CG_COL_LIMIT: usize = 4_000;

    let rows = problem.rows().len();
    let cols = problem.columns().len();
    if rows <= compact_row_limit {
        bits |= 1_u16 << cut::SeparatorSlot::StrongCg.index();
        bits |= 1_u16 << cut::SeparatorSlot::Implied.index();
    } else if (rows <= MEDIUM_STRONG_CG_ROW_LIMIT && cols <= MEDIUM_STRONG_CG_COL_LIMIT)
        || (cols >= wide_col_min && rows <= wide_row_limit)
    {
        bits |= 1_u16 << cut::SeparatorSlot::StrongCg.index();
    }
    if flow_row_limit > 0 && flow_col_limit > 0 && rows <= flow_row_limit && cols <= flow_col_limit
    {
        bits |= 1_u16 << cut::SeparatorSlot::Flow.index();
    }
    if implied_col_limit > 0
        && (cols <= implied_col_limit || !structure.gub_links.records().is_empty())
    {
        bits |= 1_u16 << cut::SeparatorSlot::Implied.index();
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

/// Counts unfixed integer columns in `problem`.
#[must_use]
pub fn free_integer_count(problem: &problem::MipProblem) -> usize {
    problem
        .columns()
        .iter()
        .filter(|(_, col)| {
            col.integrality() == milp_core::model::column::Integrality::Integer
                && !matches!(
                    (col.lower(), col.upper()),
                    (milp_core::model::column::Side::Finite(l), milp_core::model::column::Side::Finite(u)) if l >= u
                )
        })
        .count()
}

/// Computes the deterministic fast pre-LP constructive cap `(nnz * 8).clamp(8_192, 65_536)`,
/// strictly independent of work limits and wall clock.
#[must_use]
pub const fn fast_pre_lp_cap(nnz: u64) -> u64 {
    let scaled = nnz.saturating_mul(8);
    if scaled < PRE_LP_FAST_WORK_FLOOR {
        PRE_LP_FAST_WORK_FLOOR
    } else if scaled > PRE_LP_FAST_WORK_CAP {
        PRE_LP_FAST_WORK_CAP
    } else {
        scaled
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

/// Computes total linear row nonzeros across `problem`.
#[must_use]
pub fn problem_nnz(problem: &problem::MipProblem) -> u64 {
    problem
        .rows()
        .iter()
        .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(0))
        .sum()
}

/// Computes the matrix- and LP-proportional reference work anchor
/// `max(node_lp_raw, clamp(8 * nnz, 8_192, 262_144))`.
#[must_use]
pub fn reference_work_anchor(node_lp_raw: u64, nnz: u64) -> u64 {
    let nnz_ref = nnz
        .saturating_mul(8)
        .clamp(ROOT_REF_WORK_FLOOR, ROOT_REF_WORK_CAP);

    node_lp_raw.max(nnz_ref)
}

/// Computes root primal portfolio roles and phase budget caps from static config, matrix scale,
/// and deterministic search metrics.
#[must_use]
pub fn plan_root_heuristics(
    cfg: &config::EngineConfig,
    metrics_state: &metrics::SearchMetrics,
    nnz: u64,
    num_workers: usize,
    pre_lp_incumbent: PreLpIncumbentStatus,
) -> Option<RootHeurPlan> {
    if cfg.search.dive.sprint.enabled.is_off()
        && cfg.search.dive.pump.mode == types::PumpMode::Off
        && cfg.search.dive.lp_free.rapid.is_off()
        && cfg.search.dive.lp_free.lp_jump.is_off()
        && (cfg.search.dive.pass.cadence.period.get() == 0
            || cfg.search.dive.pass.budget.get() == 0)
        && cfg.search.heur.submip.rins.enabled.is_off()
    {
        return None;
    }

    let pace = &cfg.search.heur.pace;
    let had_pre = pre_lp_incumbent == PreLpIncumbentStatus::Present;
    let lp_raw = metrics_state
        .node_lp_raw()
        .max(metrics_state.phase_raw(metrics::Phase::RootLp));
    let w_ref = reference_work_anchor(lp_raw, nnz);
    let large_lp = lp_raw > pace.root_inc_floor.get();
    let phase_cap = if had_pre {
        let base = if large_lp {
            lp_raw
                .saturating_mul(4)
                .max(w_ref.saturating_mul(2))
                .saturating_add(nnz.saturating_mul(8).min(ROOT_REF_WORK_CAP))
        } else {
            w_ref.saturating_mul(2)
        };
        base.clamp(pace.root_inc_floor.get(), pace.root_phase_max.get())
    } else {
        let nnz_bonus = if large_lp {
            nnz.saturating_mul(16).min(ROOT_NO_INC_NNZ_CAP)
        } else {
            0
        };
        w_ref
            .saturating_mul(pace.root_no_inc_lp_factor.get())
            .saturating_add(nnz_bonus)
            .clamp(pace.root_no_inc_floor.get(), pace.root_phase_max.get())
    };
    let has_dive =
        cfg.search.dive.pass.cadence.period.get() > 0 && cfg.search.dive.pass.budget.get() > 0;
    let has_lp_free =
        cfg.search.dive.lp_free.rapid.is_on() || cfg.search.dive.lp_free.lp_jump.is_on();
    let has_rens = cfg.search.heur.submip.rins.enabled.is_on();

    if num_workers <= 1 {
        let mut roles = vec![RootHeurRole::Rounding];
        if had_pre && has_rens {
            roles.push(RootHeurRole::Rens);
        }
        if !had_pre && has_lp_free {
            roles.push(RootHeurRole::LpFreeWalk);
        }
        if !had_pre && has_rens {
            roles.push(RootHeurRole::Rens);
        }
        if has_dive {
            roles.push(RootHeurRole::Dive(dive::DiveStrategy::Fractional));
        }
        if !had_pre {
            if cfg.search.dive.pump.mode != types::PumpMode::Off {
                roles.push(RootHeurRole::Pump);
            }
            if cfg.search.dive.sprint.enabled.is_on() {
                roles.push(RootHeurRole::Sprint);
            }
        }
        if has_dive {
            roles.push(RootHeurRole::Dive(dive::DiveStrategy::Coefficient));
            roles.push(RootHeurRole::Dive(dive::DiveStrategy::VectorLength));
        }
        let deferred_stage = if had_pre || roles.is_empty() {
            DeferredRootTransition::KeepPending
        } else {
            DeferredRootTransition::MarkDone
        };
        return Some(RootHeurPlan {
            roles,
            phase_cap,
            stop_policy: RootHeurStopPolicy::StopOnImprovement,
            deferred_stage,
        });
    }

    let mut roles = Vec::with_capacity(num_workers);
    if !had_pre && has_lp_free {
        roles.push(RootHeurRole::LpFreeWalk);
    }
    if has_rens && roles.len() < num_workers {
        roles.push(RootHeurRole::Rens);
    }
    if has_dive {
        let strategies = [
            dive::DiveStrategy::Fractional,
            dive::DiveStrategy::Coefficient,
            dive::DiveStrategy::VectorLength,
            dive::DiveStrategy::Guided,
        ];
        for strat in strategies {
            if roles.len() >= num_workers {
                break;
            }
            roles.push(RootHeurRole::Dive(strat));
        }
    }

    let parallel_cap = if had_pre {
        (phase_cap / 2).min(pace.root_parallel_inc_max.get())
    } else {
        phase_cap
    };

    Some(RootHeurPlan {
        roles,
        phase_cap: parallel_cap,
        stop_policy: RootHeurStopPolicy::RunAllWorkers,
        deferred_stage: DeferredRootTransition::KeepPending,
    })
}

/// Plans deferred post-LP root pump and sprint passes once node warmup passes
/// `DEFERRED_ROOT_MIN_NODES`, skipping when an incumbent is already present.
#[must_use]
pub fn plan_deferred_root_heuristics(
    cfg: &config::EngineConfig,
    metrics_state: &metrics::SearchMetrics,
    nnz: u64,
    deferred_root: DeferredRootStage,
    incumbent: heuristics::IncumbentPresence,
    root_point: heuristics::RootPointStatus,
) -> Option<RootHeurPlan> {
    let pace = &cfg.search.heur.pace;
    if deferred_root != DeferredRootStage::Pending
        || metrics_state.nodes_processed() < DEFERRED_ROOT_MIN_NODES
        || incumbent != heuristics::IncumbentPresence::Absent
        || root_point != heuristics::RootPointStatus::Available
        || metrics_state.phase_raw(metrics::Phase::RootLp) >= pace.deferred_root_lp_cap.get()
    {
        return None;
    }

    let mut roles = Vec::new();
    if cfg.search.dive.pump.mode != types::PumpMode::Off {
        roles.push(RootHeurRole::Pump);
    }
    if cfg.search.dive.sprint.enabled.is_on() {
        roles.push(RootHeurRole::Sprint);
    }
    if roles.is_empty() {
        return None;
    }

    let lp_raw = metrics_state
        .node_lp_raw()
        .max(metrics_state.phase_raw(metrics::Phase::RootLp));
    let w_ref = reference_work_anchor(lp_raw, nnz);
    let phase_cap = w_ref
        .saturating_mul(pace.deferred_root_lp_factor.get())
        .clamp(pace.deferred_root_floor.get(), pace.deferred_root_max.get());

    Some(RootHeurPlan {
        roles,
        phase_cap,
        stop_policy: RootHeurStopPolicy::StopOnImprovement,
        deferred_stage: DeferredRootTransition::MarkDone,
    })
}
