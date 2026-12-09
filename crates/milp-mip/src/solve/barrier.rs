//! Deterministic intra-epoch barrier runner, parallel worker task execution, shallow
//! strong-branching probe fanout, root/tree heuristic dispatch, and cut synchronization.
//!
//! Owns persistent [`WorkerSlot`] handles inside [`BarrierRunner`] and dispatches read-only
//! [`EpochInput`] (`env`, `snapshot`, `plan`) across [`milp_core::exec::Execution`] backends,
//! delegating node relaxation/branching execution uniformly to `node::run_node_step`.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.

use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use milp_core::space::validity;
use milp_core::{clock, exec, invariant, row_origin};
use milp_cuts::{cut, pool, scheduler};
use milp_exact::number;
use milp_lp::{node as lp_node, solver as lp_solver};

use crate::config;
use crate::metrics;
use crate::node::{
    branch, conflict, probe, pseudocost, reduced_costs, state, store, trail, worker,
};
use crate::primal::{dive, submip};
use crate::schedule::{self, epoch, heuristics};
use crate::solve::{self, node_tasks, root_tasks, tree_heur};
#[cfg(feature = "vipr")]
use crate::vipr::stitch;

/// Per-worker cut synchronization bookkeeping paired inside [`WorkerSlot`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct WorkerCutSync {
    /// `RowRef`s minted locally during tree cut rounds not yet in the global cut pool.
    pub local_cut_refs: BTreeSet<row_origin::RowRef>,
    /// Global `PoolRef` cuts temporarily deactivated in `node_lp` during a worker's node pass
    /// that must be reconciled before the next epoch.
    pub locally_deactivated_globals: Vec<row_origin::RowRef>,
    /// Last synchronized [`EpochCutSnapshot::cuts_rev`] applied to `node_lp`.
    pub synced_cuts_rev: u64,
    /// Whether the last synchronized cut state included any branch-local (`Region::Below`) pool cuts.
    pub(crate) synced_has_branch_local: bool,
}

/// Epoch-indexed active LP cut delta between consecutive `cuts_rev` revisions.
#[derive(Clone, Debug)]
pub(crate) struct CutRevDelta {
    pub rev: u64,
    pub removed_or_replaced: Vec<row_origin::RowRef>,
    pub added: Vec<(row_origin::RowRef, cut::Cut)>,
}

/// Epoch-indexed conflict-clause batch appended at a single coordinator commit revision.
#[derive(Clone, Debug)]
pub(crate) struct ClauseRevDelta {
    pub rev: u64,
    pub records: Arc<Vec<state::LearnedClauseRecord>>,
}

/// Coordinator-built incremental delta snapshot shared read-only with workers for an epoch.
#[derive(Clone)]
pub(crate) struct EpochDeltaSync {
    pub cuts_base_rev: u64,
    pub cuts_rev: u64,
    pub cut_deltas: Arc<Vec<CutRevDelta>>,
    pub has_branch_local_pool_cuts: bool,
    pub clause_base: Arc<conflict::ConflictClauseStore>,
    pub clause_base_rev: u64,
    pub clauses_rev: u64,
    pub clause_deltas: Arc<Vec<ClauseRevDelta>>,
    pub compacted_fixings: Arc<Vec<reduced_costs::GlobalFixing>>,
    pub frontier_width: usize,
    pub effective_workers: usize,
}

/// Per-worker conflict-clause cache synchronization bookkeeping paired inside [`WorkerSlot`].
#[derive(Clone, Debug, Default)]
pub(crate) struct WorkerClauseSync {
    pub local_clauses: conflict::ConflictClauseStore,
    pub synced_clauses_rev: u64,
    pub clauses_dirty: bool,
}

/// Persistent worker slot holding lock-free search state, cut tracking, sub-MIP session, and
/// per-epoch heuristic ledger deltas.
#[non_exhaustive]
pub struct WorkerSlot {
    /// Lock-free worker search state (`WorkerRuntime`, `WorkerRelaxation`, `WorkerPolicies`, `WorkerPendingDeltas`).
    pub state: worker::WorkerState,
    /// Local cut references and synchronized global cut revision.
    pub cuts: WorkerCutSync,
    /// Cached worker-local conflict-clause store and revision state.
    pub(crate) clauses: WorkerClauseSync,
    /// Active chunked sub-MIP session carried across epochs on this worker, if any.
    pub submip_session: Option<submip::SubMipSession>,
    /// Per-epoch heuristic ledger delta reset at each task start.
    pub heur_delta: heuristics::HeuristicDelta,
}

impl WorkerSlot {
    /// Creates a new [`WorkerSlot`] wrapping `worker_state`.
    #[must_use]
    pub fn new(worker_state: worker::WorkerState) -> Self {
        let wid = worker_state.runtime.worker_id;

        Self {
            state: worker_state,
            cuts: WorkerCutSync::default(),
            clauses: WorkerClauseSync::default(),
            submip_session: None,
            heur_delta: heuristics::HeuristicDelta::new(wid),
        }
    }
}

/// Runtime cancellation and remaining single-worker work limit carried in [`EpochEnv`].
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct EpochRuntimeControls {
    /// Optional cooperative cancellation token.
    pub cancel: Option<clock::CancelToken>,
    /// Remaining global work budget when executing sequentially on a single worker.
    pub single_work_remaining: Option<u64>,
}

/// Immutable problem context, solver configuration, and execution bounds for one epoch dispatch.
#[non_exhaustive]
#[derive(Clone)]
pub struct EpochEnv {
    /// Immutable active-level problem context.
    pub ctx: Arc<state::LevelContext>,
    /// Validated solver configuration.
    pub cfg: Arc<config::EngineConfig>,
    /// Effective parallel worker pool size (`>= 1`).
    pub effective_workers: usize,
    /// Cooperative cancellation and remaining single-worker budget.
    pub runtime: EpochRuntimeControls,
}

/// Read-only metrics, memory, and incumbent snapshot inside [`SearchSnapshot`].
#[non_exhaustive]
#[derive(Clone)]
pub struct EpochSharedState {
    /// Search metrics snapshot at epoch start.
    pub metrics: metrics::SearchMetrics,
    /// Live tree bytes at epoch start for distributed memory limit guarding.
    pub committed_mem_bytes: u64,
    /// Best incumbent objective bound at active level, if any.
    pub incumbent_bound: Option<number::Rational>,
    /// Best incumbent integer values in working coordinates, if any.
    pub incumbent_values: Option<Arc<Vec<i64>>>,
}

/// Read-only branching pseudocosts, conflict clauses, global fixings, and root primals inside
/// [`SearchSnapshot`].
#[non_exhaustive]
#[derive(Clone)]
pub struct EpochTableSnapshot {
    /// Global merged pseudocost table.
    pub pseudocosts: Arc<pseudocost::PseudocostTable>,
    /// Global 1-UIP learned conflict clause database.
    pub conflict_clauses: Arc<conflict::ConflictClauseStore>,
    /// Monotonic revision of `conflict_clauses` across the current generation.
    pub clauses_rev: u64,
    /// Valid global bound fixings.
    pub global_fixings: Arc<Vec<reduced_costs::GlobalFixing>>,
    /// Root LP primal values if resolved, for `Linesearch` diving and sub-MIPs.
    pub root_primals: Option<Arc<Vec<f64>>>,
}

/// Read-only global cut-pool and cut-scheduler snapshot inside [`SearchSnapshot`].
#[non_exhaustive]
#[derive(Clone)]
pub struct EpochCutSnapshot {
    /// Global persistent cutting-plane pool.
    pub cut_pool: Arc<pool::CutPool>,
    /// Global persistent cutting-plane scheduler.
    pub cut_scheduler: scheduler::CutScheduler,
    /// Global valid cuts filtered for active level at epoch start.
    pub shared_cuts: Arc<Vec<(row_origin::RowRef, cut::Cut)>>,
    /// Monotonic revision of shared cuts across the current generation.
    pub cuts_rev: u64,
}

/// Read-only scheduler policy snapshots and optional certified epoch snapshot inside [`SearchSnapshot`].
#[non_exhaustive]
#[derive(Clone)]
pub struct EpochPolicySnapshot {
    /// Heuristic portfolio ledger snapshot.
    pub heur_mgr: heuristics::HeuristicManager,
    /// Selected diving strategy from [`heuristics::DiveBanditLedger`].
    pub dive_strategy: dive::DiveStrategy,
    /// Immutable VIPR epoch snapshot when `certified` and `vipr` are enabled.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_snapshot: Option<Arc<stitch::ViprEpochSnapshot>>,
}

/// Immutable barrier-start solver snapshot read by worker closures (`Send + Sync + 'static`).
#[non_exhaustive]
#[derive(Clone)]
pub struct SearchSnapshot {
    /// Search metrics, committed memory, and incumbent bounds.
    pub state: EpochSharedState,
    /// Pseudocosts, conflict clauses, global fixings, and root primals.
    pub tables: EpochTableSnapshot,
    /// Persistent cut pool, cut scheduler, and active level cuts.
    pub cuts: EpochCutSnapshot,
    /// Heuristic ledgers, diving strategy, and optional VIPR epoch snapshot.
    pub policy: EpochPolicySnapshot,
}

/// Dispatch task list and directives paired with [`EpochInput`].
#[non_exhaustive]
#[derive(Clone)]
pub struct EpochDispatchPlan {
    /// Per-worker task assignments indexed by `worker_id.index()`.
    pub tasks: Vec<schedule::EpochTask>,
    /// Whether shallow parallel strong branching is permitted on eligible nodes this epoch.
    pub allow_shallow_sb: schedule::ShallowSbDirective,
    /// Effective separator bitmask for tree-node cutting planes.
    pub effective_node_cuts: u16,
}

/// Whether an epoch executes inline on a single worker or dispatches parallel workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum EpochConcurrency {
    Inline,
    Parallel,
}

pub(crate) struct EpochEnvView<'a> {
    pub ctx: &'a state::LevelContext,
    pub cfg: &'a config::EngineConfig,
    pub cancel: Option<&'a clock::CancelToken>,
    pub single_work_remaining: Option<u64>,
    pub concurrency: EpochConcurrency,
}

pub(crate) struct EpochSnapshotView<'a> {
    pub committed_mem_bytes: u64,
    pub metrics: &'a metrics::SearchMetrics,
    pub incumbent_bound: Option<&'a number::Rational>,
    pub incumbent_values: Option<&'a [i64]>,
    pub pseudocosts: &'a pseudocost::PseudocostTable,
    pub conflict_clauses: &'a conflict::ConflictClauseStore,
    pub clauses_rev: u64,
    pub global_fixings: &'a [reduced_costs::GlobalFixing],
    pub root_primals: Option<&'a [f64]>,
}

pub(crate) struct EpochCutView<'a> {
    pub pool: &'a Arc<pool::CutPool>,
    pub cut_scheduler: &'a scheduler::CutScheduler,
    pub shared: &'a [(row_origin::RowRef, cut::Cut)],
    pub rev: u64,
    pub effective_node_cuts: u16,
}

pub(crate) struct EpochPolicyView<'a> {
    #[expect(
        dead_code,
        reason = "epoch-level directive carried on view; node gating uses per-task options.shallow_sb"
    )]
    pub allow_shallow_sb: schedule::ShallowSbDirective,
    pub heur_mgr: &'a heuristics::HeuristicManager,
    pub dive_strategy: dive::DiveStrategy,
    #[cfg(feature = "vipr")]
    pub vipr_snapshot: Option<&'a stitch::ViprEpochSnapshot>,
}

/// Zero-copy borrowed execution view for single-worker inline node execution and shared worker dispatch.
pub(crate) struct NodeEpochView<'a> {
    pub env: EpochEnvView<'a>,
    pub snapshot: EpochSnapshotView<'a>,
    pub cuts: EpochCutView<'a>,
    pub policy: EpochPolicyView<'a>,
}

impl<'a> NodeEpochView<'a> {
    pub(crate) fn from_epoch_input(input: &'a EpochInput) -> Self {
        Self {
            env: EpochEnvView {
                ctx: &input.env.ctx,
                cfg: &input.env.cfg,
                cancel: input.env.runtime.cancel.as_ref(),
                single_work_remaining: input.env.runtime.single_work_remaining,
                concurrency: if input.plan.tasks.len() > 1 {
                    EpochConcurrency::Parallel
                } else {
                    EpochConcurrency::Inline
                },
            },
            snapshot: EpochSnapshotView {
                committed_mem_bytes: input.snapshot.state.committed_mem_bytes,
                metrics: &input.snapshot.state.metrics,
                incumbent_bound: input.snapshot.state.incumbent_bound.as_ref(),
                incumbent_values: input
                    .snapshot
                    .state
                    .incumbent_values
                    .as_deref()
                    .map(Vec::as_slice),
                pseudocosts: &input.snapshot.tables.pseudocosts,
                conflict_clauses: &input.snapshot.tables.conflict_clauses,
                clauses_rev: input.snapshot.tables.clauses_rev,
                global_fixings: &input.snapshot.tables.global_fixings,
                root_primals: input
                    .snapshot
                    .tables
                    .root_primals
                    .as_deref()
                    .map(Vec::as_slice),
            },
            cuts: EpochCutView {
                pool: &input.snapshot.cuts.cut_pool,
                cut_scheduler: &input.snapshot.cuts.cut_scheduler,
                shared: &input.snapshot.cuts.shared_cuts,
                rev: input.snapshot.cuts.cuts_rev,
                effective_node_cuts: input.plan.effective_node_cuts,
            },
            policy: EpochPolicyView {
                allow_shallow_sb: input.plan.allow_shallow_sb,
                heur_mgr: &input.snapshot.policy.heur_mgr,
                dive_strategy: input.snapshot.policy.dive_strategy,
                #[cfg(feature = "vipr")]
                vipr_snapshot: input.snapshot.policy.vipr_snapshot.as_deref(),
            },
        }
    }

    pub(crate) fn eval_ctx(&self, single_rem: Option<u64>) -> EvalHeuristicView<'_> {
        EvalHeuristicView {
            ctx: self.env.ctx,
            cfg: self.env.cfg,
            incumbent_bound: self.snapshot.incumbent_bound,
            node_lp_raw: self.snapshot.metrics.node_lp_raw(),
            single_rem,
        }
    }
}

pub(crate) struct EvalHeuristicView<'a> {
    pub ctx: &'a state::LevelContext,
    pub cfg: &'a config::EngineConfig,
    pub incumbent_bound: Option<&'a number::Rational>,
    pub node_lp_raw: u64,
    pub single_rem: Option<u64>,
}

/// Decomposed shared read-only epoch input (`env`, `snapshot`, `plan`) passed to worker threads.
#[non_exhaustive]
#[derive(Clone)]
pub struct EpochInput {
    /// Problem context, config, worker count, and runtime controls.
    pub env: EpochEnv,
    /// Immutable metrics, learning tables, cut snapshots, and policy snapshots.
    pub snapshot: SearchSnapshot,
    /// Per-worker tasks and epoch policy directives.
    pub plan: EpochDispatchPlan,
}

/// Diving arm outcome record emitted by a worker for coordinator bandit updates.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiveOutcomeRecord {
    /// Diving strategy executed.
    pub strategy: dive::DiveStrategy,
    /// Deterministic work spent executing and evaluating the dive.
    pub elapsed_raw: u64,
    /// Whether the dive produced a strictly improving incumbent.
    pub outcome: heuristics::DiveOutcomeStatus,
}

impl DiveOutcomeRecord {
    /// Creates a [`DiveOutcomeRecord`].
    #[must_use]
    pub const fn new(
        strategy: dive::DiveStrategy,
        elapsed_raw: u64,
        outcome: heuristics::DiveOutcomeStatus,
    ) -> Self {
        Self {
            strategy,
            elapsed_raw,
            outcome,
        }
    }
}

/// Non-metric worker outputs collected alongside [`state::WorkerEpochOutput`].
#[non_exhaustive]
#[derive(Default)]
pub struct WorkerSideOutputs {
    /// Strong-branching probe results if this epoch ran `StrongBranchProbe`.
    pub probe_results: Vec<probe::ProbeBatchResult>,
    /// Deferred shallow strong-branching request if triggered by `ProcessNode`.
    pub pending_sb: Option<schedule::PendingStrongBranch>,
    /// Updated paused node record when yielding mid-epoch.
    pub paused_node: Option<store::NodeRecord>,
    /// Whether a `SubMipChunk` yielded and remains paused on this worker for next epoch.
    pub paused_submip: epoch::PausedSubMipState,
    /// Latest node LP relaxation primals captured during this epoch for tree `Rins`.
    pub last_node_primals: Option<Vec<f64>>,
}

/// Heuristic execution ledger and diving arm feedback emitted by a worker.
#[non_exhaustive]
pub struct WorkerHeurResults {
    /// Heuristic execution ledger delta for this epoch.
    pub heur_delta: heuristics::HeuristicDelta,
    /// Diving arm outcomes for coordinator bandit updating.
    pub dive_outcomes: Vec<DiveOutcomeRecord>,
}

/// Deterministic output returned by one worker at the end of an epoch.
#[non_exhaustive]
pub struct WorkerEpochResult {
    /// Canonical barrier output payload.
    pub output: state::WorkerEpochOutput,
    /// Probe batch results, deferred strong branching, and paused node/sub-MIP markers.
    pub side: WorkerSideOutputs,
    /// Per-heuristic ledger delta and diving bandit feedback.
    pub heuristics: WorkerHeurResults,
    /// Worker-local VIPR proof fragment recorded during this epoch, if any.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_fragment: Option<stitch::WorkerProofFragment>,
}

impl WorkerEpochResult {
    /// Creates an empty [`WorkerEpochResult`] wrapping `output` and `heur_delta`.
    #[must_use]
    pub fn empty(output: state::WorkerEpochOutput, heur_delta: heuristics::HeuristicDelta) -> Self {
        Self {
            output,
            side: WorkerSideOutputs::default(),
            heuristics: WorkerHeurResults {
                heur_delta,
                dive_outcomes: Vec::new(),
            },
            #[cfg(feature = "vipr")]
            vipr_fragment: None,
        }
    }
}

/// Owns worker [`WorkerSlot`] tables and executes barrier-synchronized epochs across
/// [`milp_core::exec::Execution`] backends.
#[non_exhaustive]
pub struct BarrierRunner {
    /// Effective execution backend chosen by [`schedule::select_effective_execution`].
    pub effective_execution: exec::Execution,
    /// Unique solve identifier for pool worker isolation.
    pub solve_id: exec::SolveId,
    /// Persistent per-worker slots protected by uncontended barrier mutexes.
    pub slots: Vec<Arc<Mutex<WorkerSlot>>>,
}

impl BarrierRunner {
    /// Builds a [`BarrierRunner`] and initializes main worker slot `0` for `ctx` and `cfg`.
    ///
    /// Additional helper worker slots (`1..num_workers`) are lazily created in parallel on first
    /// multi-worker dispatch via `ensure_helper_slots`, avoiding eager helper setup
    /// cost on instances solved at the root.
    pub fn new(
        effective_execution: exec::Execution,
        solve_id: exec::SolveId,
        ctx: &Arc<state::LevelContext>,
        generation: u16,
        cfg: &config::EngineConfig,
    ) -> Result<Self, solve::SolveError> {
        let slots = build_main_worker_slot(ctx, generation, cfg)?;

        Ok(Self {
            effective_execution,
            solve_id,
            slots,
        })
    }

    /// Rebuilds main worker slot `0` after a full root-restart formulation replacement so helper
    /// slots re-initialize lazily in parallel on the next multi-worker epoch.
    pub fn rebuild_slots(
        &mut self,
        ctx: &Arc<state::LevelContext>,
        generation: u16,
        cfg: &config::EngineConfig,
    ) -> Result<(), solve::SolveError> {
        self.slots = build_main_worker_slot(ctx, generation, cfg)?;

        Ok(())
    }

    /// Ensures all helper worker slots `1..num_workers` exist and upgrades [`exec::Execution::Dedicated`]
    /// to a solve-scoped persistent [`exec::ThreadPool`] on first multi-worker use so subsequent
    /// epochs reuse OS worker threads across barriers.
    pub(crate) fn ensure_helper_slots(
        &mut self,
        ctx: &Arc<state::LevelContext>,
        generation: u16,
        cfg: &Arc<config::EngineConfig>,
    ) -> Result<(), solve::SolveError> {
        let num_workers = self.num_workers();
        if num_workers <= 1 || self.slots.len() >= num_workers {
            return Ok(());
        }

        if let exec::Execution::Dedicated(workers) = self.effective_execution
            && workers.get() > 1
        {
            let helper_count = exec::WorkerCount::new(workers.get().saturating_sub(1))?;
            let pool = exec::ThreadPool::new(
                exec::ThreadPoolConfig::new(helper_count).with_name_prefix("milp-ded"),
            )?;
            self.solve_id = pool.next_solve_id();
            self.effective_execution = exec::Execution::Pool { pool, workers };
        }

        let start_idx = self.slots.len();
        let ctx_arc = Arc::clone(ctx);
        let cfg_arc = Arc::clone(cfg);
        let cancel_none: Option<&clock::CancelToken> = None;
        let raw_results = self.effective_execution.execute_epoch(
            self.solve_id,
            cancel_none,
            move |wid| -> Result<Option<Arc<Mutex<WorkerSlot>>>, lp_node::NodeError> {
                if wid.index() < start_idx {
                    return Ok(None);
                }
                let ws = worker::WorkerState::new(&ctx_arc, wid, generation, &cfg_arc)?;
                Ok(Some(Arc::new(Mutex::new(WorkerSlot::new(ws)))))
            },
        );
        let built: Vec<Option<Arc<Mutex<WorkerSlot>>>> = match raw_results {
            Ok(vec_res) => vec_res.into_iter().collect::<Result<Vec<_>, _>>()?,
            Err(other) => return Err(solve::SolveError::Exec(other)),
        };
        for slot_arc in built.into_iter().skip(start_idx).flatten() {
            self.slots.push(slot_arc);
        }

        Ok(())
    }

    /// Returns logical worker count (`>= 1`).
    #[must_use]
    pub fn num_workers(&self) -> usize {
        self.effective_execution.workers().as_usize()
    }

    /// Returns per-worker paused chunked sub-MIP session states.
    #[must_use]
    pub fn paused_submip_states(&self) -> Vec<epoch::PausedSubMipState> {
        (0..self.num_workers())
            .map(|w| {
                let has_session = self.slots.get(w).is_some_and(|slot_arc| {
                    slot_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .submip_session
                        .is_some()
                });
                if has_session {
                    epoch::PausedSubMipState::Paused
                } else {
                    epoch::PausedSubMipState::None
                }
            })
            .collect()
    }

    /// Flushes any accumulated deltas from worker slot `0` into a [`state::WorkerEpochOutput`].
    #[must_use]
    pub fn flush_main_slot(&self) -> state::WorkerEpochOutput {
        if let Some(slot_arc) = self.slots.first() {
            let mut slot = slot_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.state.flush_epoch_output()
        } else {
            state::WorkerEpochOutput::new(clock::WorkerId::MAIN)
        }
    }

    /// Executes one barrier epoch across `self.slots` for `input` (`Send + Sync + 'static`).
    pub fn run_epoch(
        &self,
        input: Arc<EpochInput>,
    ) -> Result<Vec<WorkerEpochResult>, solve::SolveError> {
        self.run_epoch_with_sync(input, None)
    }

    /// Executes one barrier epoch with an optional incremental [`EpochDeltaSync`] snapshot.
    pub(crate) fn run_epoch_with_sync(
        &self,
        input: Arc<EpochInput>,
        sync: Option<Arc<EpochDeltaSync>>,
    ) -> Result<Vec<WorkerEpochResult>, solve::SolveError> {
        if self.effective_execution.workers().get() == 1 {
            let res = execute_worker_task_with_sync(
                clock::WorkerId::MAIN,
                &input,
                &self.slots,
                sync.as_deref(),
            )?;
            return Ok(vec![res]);
        }

        let slots_arc = Arc::new(self.slots.clone());
        let input_clone = Arc::clone(&input);
        let slots_clone = Arc::clone(&slots_arc);
        let sync_clone = sync;
        let cancel_ref = input.env.runtime.cancel.as_ref();
        let raw_results =
            self.effective_execution
                .execute_epoch(self.solve_id, cancel_ref, move |wid| {
                    execute_worker_task_with_sync(
                        wid,
                        &input_clone,
                        &slots_clone,
                        sync_clone.as_deref(),
                    )
                });

        match raw_results {
            Ok(vec_res) => vec_res.into_iter().collect(),
            Err(exec::ExecError::Cancelled { .. }) => Ok(Vec::new()),
            Err(other) => Err(solve::SolveError::Exec(other)),
        }
    }

    #[cfg(test)]
    /// Executes a single node inline on main worker `slot 0` using a borrowed [`NodeEpochView`]
    /// without allocating or cloning an `Arc<EpochInput>` barrier snapshot.
    pub(crate) fn run_inline_node(
        &self,
        view: &NodeEpochView<'_>,
        node: store::NodeRecord,
        options: schedule::NodeTaskOptions,
    ) -> Result<WorkerEpochResult, solve::SolveError> {
        self.run_inline_node_with_sync(view, node, options, None)
    }

    /// Executes a single node inline on main worker `slot 0` with optional [`EpochDeltaSync`].
    pub(crate) fn run_inline_node_with_sync(
        &self,
        view: &NodeEpochView<'_>,
        node: store::NodeRecord,
        options: schedule::NodeTaskOptions,
        sync: Option<&EpochDeltaSync>,
    ) -> Result<WorkerEpochResult, solve::SolveError> {
        let slot_arc = self.slots.first().ok_or_else(|| {
            solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::barrier::slot"))
        })?;
        let mut slot = slot_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slot.heur_delta = heuristics::HeuristicDelta::new(slot.state.runtime.worker_id);

        node_tasks::process_node_in_epoch_with_sync(&mut slot, node, options, view, sync)
    }
}

/// Executes `worker_id`'s assigned task inside `slots[worker_id.index()]`.
pub fn execute_worker_task(
    worker_id: clock::WorkerId,
    input: &EpochInput,
    slots: &[Arc<Mutex<WorkerSlot>>],
) -> Result<WorkerEpochResult, solve::SolveError> {
    execute_worker_task_with_sync(worker_id, input, slots, None)
}

pub(crate) fn execute_worker_task_with_sync(
    worker_id: clock::WorkerId,
    input: &EpochInput,
    slots: &[Arc<Mutex<WorkerSlot>>],
    sync: Option<&EpochDeltaSync>,
) -> Result<WorkerEpochResult, solve::SolveError> {
    let slot_arc = slots.get(worker_id.index()).ok_or_else(|| {
        solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::barrier::slot"))
    })?;
    let mut slot = slot_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let task = input
        .plan
        .tasks
        .get(worker_id.index())
        .cloned()
        .unwrap_or(schedule::EpochTask::Idle);

    run_task_on_slot(&mut slot, task, input, sync)
}

fn build_main_worker_slot(
    ctx: &Arc<state::LevelContext>,
    generation: u16,
    cfg: &config::EngineConfig,
) -> Result<Vec<Arc<Mutex<WorkerSlot>>>, solve::SolveError> {
    let ws = worker::WorkerState::new(ctx, clock::WorkerId::MAIN, generation, cfg)?;

    Ok(vec![Arc::new(Mutex::new(WorkerSlot::new(ws)))])
}

fn run_task_on_slot(
    slot: &mut WorkerSlot,
    task: schedule::EpochTask,
    input: &EpochInput,
    sync: Option<&EpochDeltaSync>,
) -> Result<WorkerEpochResult, solve::SolveError> {
    slot.heur_delta = heuristics::HeuristicDelta::new(slot.state.runtime.worker_id);

    match task {
        schedule::EpochTask::Idle => Ok(WorkerEpochResult::empty(
            slot.state.flush_epoch_output(),
            slot.heur_delta,
        )),
        schedule::EpochTask::StrongBranchProbe {
            context,
            candidates,
            budget,
        } => run_strong_branch_probe_task(slot, input, context, candidates, budget, sync),
        schedule::EpochTask::RootHeuristic { role, mut context } => {
            if input.env.effective_workers > 1 {
                let active_root_workers = input
                    .plan
                    .tasks
                    .iter()
                    .filter(|t| matches!(t, schedule::EpochTask::RootHeuristic { .. }))
                    .count();
                if active_root_workers >= 3 {
                    let grain = input.env.cfg.control.work.slice.grain.get();
                    if let Some(ref mut pb) = context.phase_budget {
                        let denom = u64::try_from(active_root_workers).unwrap_or(1).max(1);
                        let share = (pb.saturating_mul(2) / denom).max(grain);
                        *pb = (*pb).min(share);
                    }
                }
            }
            root_tasks::run_root_heuristic_task(slot, input, role, context)
        }
        schedule::EpochTask::SubMipChunk { spec, cutoff } => {
            tree_heur::run_submip_chunk_task(slot, input, spec, cutoff)
        }
        schedule::EpochTask::ProcessNode { node, options } => {
            let view = NodeEpochView::from_epoch_input(input);
            node_tasks::process_node_in_epoch_with_sync(slot, node, options, &view, sync)
        }
    }
}

fn run_strong_branch_probe_task(
    slot: &mut WorkerSlot,
    input: &EpochInput,
    context: schedule::ProbeTaskContext,
    candidates: Vec<branch::BranchCandidate>,
    budget: branch::BranchBudget,
    sync: Option<&EpochDeltaSync>,
) -> Result<WorkerEpochResult, solve::SolveError> {
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    node_tasks::sync_worker_cuts_with_sync(
        slot,
        input.env.ctx.objective.active_level,
        &input.snapshot.cuts.shared_cuts,
        input.snapshot.cuts.cuts_rev,
        &context.lineage,
        sync,
    )?;
    let lp_mark = slot.state.relaxation.node_lp.mark();
    let trail_mark = slot.state.relaxation.trail.mark();
    slot.state
        .relaxation
        .node_lp
        .set_lineage(context.lineage.clone());
    let fixings = sync.map_or(input.snapshot.tables.global_fixings.as_slice(), |s| {
        s.compacted_fixings.as_slice()
    });
    for fixing in fixings.iter() {
        if !fixing
            .validity
            .reach()
            .holds_at(input.env.ctx.objective.active_level)
            || fixing.validity.region() != validity::Region::Global
        {
            continue;
        }
        let _ = slot.state.relaxation.trail.tighten(
            fixing.column,
            fixing.side,
            fixing.value,
            0,
            trail::TrailReason::GlobalFixing,
            input.env.ctx.objective.base_validity,
        );
    }
    let mut tighten_ok = true;
    let mut prev_depth = 0_u32;
    for (idx, delta) in context.deltas.iter().enumerate() {
        let delta_depth = delta.resolved_depth(idx, prev_depth, context.depth);
        prev_depth = delta_depth;
        if slot.state.relaxation.trail.tighten(
            delta.column,
            delta.side,
            delta.value,
            delta_depth,
            trail::TrailReason::Branch,
            input.env.ctx.objective.base_validity,
        ) == trail::TightenOutcome::Empty
            || matches!(
                slot.state
                    .relaxation
                    .node_lp
                    .tighten(delta.column, delta.side, delta.value),
                Err(_) | Ok(lp_solver::Tightened::Empty)
            )
        {
            tighten_ok = false;
            break;
        }
    }
    if !candidates.is_empty() {
        let _ = slot
            .state
            .relaxation
            .node_lp
            .load_basis_or_adapt(&context.parent_basis);
    }
    let cutoff = input
        .snapshot
        .state
        .incumbent_bound
        .as_ref()
        .and_then(|inc| input.env.ctx.objective.cutoff_config.safe_lp_cutoff(inc));

    let _ = sync;
    let mut results = Vec::with_capacity(candidates.len());
    if tighten_ok && !candidates.is_empty() {
        let max_clause_len = (!input.env.cfg.runtime.certified.is_on()
            && input.env.cfg.search.conflict.switches.clauses.is_on()
            && input.env.cfg.search.conflict.switches.proofs.is_on())
        .then(|| {
            usize::try_from(
                input
                    .env
                    .cfg
                    .search
                    .conflict
                    .limits
                    .max_learned_clause_len
                    .get(),
            )
            .unwrap_or(0)
            .min(usize::try_from(input.env.cfg.search.conflict.limits.max_width.get()).unwrap_or(0))
        })
        .filter(|&len| len > 0);
        let req = branch::BranchRequest::new(
            &input.env.cfg.search.branch,
            context.parent_obj,
            input.env.ctx.objective.active_level,
            &context.lineage,
            budget,
        )
        .with_parent_basis(Some(&context.parent_basis))
        .with_cutoff_and_cancel(cutoff, cancel_atomic)
        .with_max_learned_clause_len(max_clause_len)
        .with_trail(Some(&slot.state.relaxation.trail), context.depth);

        let sb_before = slot.state.runtime.clock.spent_raw();
        let mut session = probe::ProbeSession::capture(&mut slot.state.relaxation.node_lp);
        let configured_work = input.env.cfg.search.branch.probing.budget.work.get();
        let soft_work_cap = if budget.work_cap > 0 {
            budget.work_cap.min(configured_work)
        } else {
            configured_work
        };
        let hard_mult = u64::from(
            input
                .env
                .cfg
                .search
                .branch
                .probing
                .budget
                .hard_work_mult
                .get()
                .max(1),
        );
        let hard_work_cap = soft_work_cap.saturating_mul(hard_mult);
        let mut frame = slot.state.runtime.clock.push_frame(hard_work_cap);
        for cand in candidates {
            if frame.elapsed_raw() >= soft_work_cap
                || frame.is_expired()
                || cancel_atomic.is_some_and(|f| f.load(Ordering::Acquire))
            {
                break;
            }
            let res = slot.state.policies.branch_scheduler.probe_candidate_warm(
                &mut slot.state.relaxation.node_lp,
                &mut session,
                cand,
                &req,
                frame.clock_mut(),
            );
            if let probe::SideProbeOutcome::Closed {
                learned_clause: Some(ref clause_rec),
                ..
            } = res.down
            {
                slot.state.pending.learned_clauses.push(clause_rec.clone());
            }
            if let probe::SideProbeOutcome::Closed {
                learned_clause: Some(ref clause_rec),
                ..
            } = res.up
            {
                slot.state.pending.learned_clauses.push(clause_rec.clone());
            }
            results.push(res);
        }
        let _ = frame.finish();
        let sb_spent = slot
            .state
            .runtime
            .clock
            .spent_raw()
            .saturating_sub(sb_before);
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::StrongBranching, sb_spent);
        slot.state.pending.metrics.tree.events.strong_probes = slot
            .state
            .pending
            .metrics
            .tree
            .events
            .strong_probes
            .saturating_add(u64::try_from(results.len()).unwrap_or(u64::MAX));
    }

    slot.state.relaxation.trail.undo(trail_mark);
    let _ = slot.state.relaxation.node_lp.undo(lp_mark);
    let out = slot.state.flush_epoch_output();
    let mut res = WorkerEpochResult::empty(out, slot.heur_delta);
    res.side.probe_results = results;

    Ok(res)
}
