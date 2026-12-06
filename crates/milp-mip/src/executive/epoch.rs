//! Deterministic intra-epoch worker tasks, chunked execution, shallow parallel strong
//! branching, root heuristic fanout, and cut synchronization.
//!
//! Every function in this module is strictly deterministic: tie-breaks use canonical indices or
//! [`clock::WorkerId`], work is metered exclusively through [`clock::WorkClock`] and
//! [`clock::ClockFrame`], and zero wall-clock or remaining-budget checks ever influence search
//! decisions.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem, row};
use milp_core::space::{lazy, node as space_node, point, validity};
use milp_core::{clock, domain, invariant, row_origin};
use milp_cuts::{cut, pool, round, scheduler, settings as cut_settings};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, propagation, solver as lp_solver};

use crate::config::types;
use crate::heur::{diving, lp_free, manager, submip};
use crate::search::{branch, conflict, node_store, state};
use crate::{candidate, config, executive, telemetry};

#[cfg(feature = "vipr")]
use crate::vipr::{self, stitch};

/// Role assigned to a worker during post-root parallel root heuristics fanout.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootHeurRole {
    /// Multi-stage root sprint cycling shift-propagate, diving, RENS, and jump passes.
    Sprint,
    /// Two-stage projection feasibility pump.
    Pump,
    /// LP-guided dive with a diversified strategy.
    Dive(diving::DiveStrategy),
    /// LP-free constructive shift-propagate, feasibility jump, and rounding passes.
    LpFreeWalk,
    /// Relaxation-enforced neighborhood search (RENS) sub-MIP at the root relaxation.
    Rens,
    /// LP-relaxation rounding with propagation.
    Rounding,
}

/// Specification of a single-worker chunked sub-MIP task assigned to an idle worker.
#[non_exhaustive]
#[derive(Clone)]
pub struct SubMipTaskSpec {
    /// Active neighborhood kind.
    pub kind: submip::SubMipKind,
    /// Reference LP relaxation point if available.
    pub relaxed: Option<Vec<f64>>,
    /// Reference incumbent integer values if available.
    pub incumbent: Option<Vec<i64>>,
    /// Deterministic work budget for this sub-MIP run.
    pub budget_raw: u64,
}

impl SubMipTaskSpec {
    /// Creates a [`SubMipTaskSpec`] for `kind` and `budget_raw`.
    #[must_use]
    pub const fn new(kind: submip::SubMipKind, budget_raw: u64) -> Self {
        Self {
            kind,
            relaxed: None,
            incumbent: None,
            budget_raw,
        }
    }
}

/// Request returned by a shallow node when `frontier_len < workers` and parallel strong
/// branching should scatter unreliable candidates across workers in the next epoch.
#[non_exhaustive]
#[derive(Clone)]
pub struct PendingStrongBranch {
    /// Worker holding this paused strong-branching task.
    pub worker: clock::WorkerId,
    /// Parent node record whose branching was deferred for parallel probing.
    pub node: node_store::NodeRecord,
    /// Ordered candidate list with heuristic pseudocost fallback scores.
    pub ordered: Vec<(branch::BranchCandidate, f64)>,
    /// Unreliable candidates selected for parallel probing.
    pub batch: Vec<branch::BranchCandidate>,
    /// Parent warm-start basis snapshot.
    pub parent_basis: basis::BasisSnapshot,
    /// Floating-point parent LP objective (steering only).
    pub parent_obj: f64,
    /// Exact dual lower bound proved at `node`.
    pub dual_bound: number::Rational,
    /// Depth-scaled probing budget.
    pub budget: branch::BranchBudget,
}

impl PendingStrongBranch {
    /// Creates a [`PendingStrongBranch`] batch deferred by `worker`.
    #[must_use]
    pub fn new(
        worker: clock::WorkerId,
        node: node_store::NodeRecord,
        batch: Vec<branch::BranchCandidate>,
        parent_basis: basis::BasisSnapshot,
        dual_bound: number::Rational,
        budget: branch::BranchBudget,
    ) -> Self {
        Self {
            worker,
            node,
            ordered: Vec::new(),
            batch,
            parent_basis,
            parent_obj: 0.0,
            dual_bound,
            budget,
        }
    }

    /// Attaches fallback candidate ordering and parent LP objective to this pending batch.
    #[must_use]
    pub fn with_ordered(
        mut self,
        ordered: Vec<(branch::BranchCandidate, f64)>,
        parent_obj: f64,
    ) -> Self {
        self.ordered = ordered;
        self.parent_obj = parent_obj;

        self
    }
}

/// Unit of work assigned to one logical worker for a single epoch.
#[non_exhaustive]
#[derive(Clone)]
pub enum EpochTask {
    /// Process an open frontier node (or resume a paused node LP task).
    ProcessNode {
        /// Node record to evaluate.
        node: node_store::NodeRecord,
        /// `true` when resuming a paused task moved from `node_store::paused` to `active`.
        resumed: bool,
        /// Whether shallow tree-node cut separation should run if LP solves to fractional optimum.
        run_tree_cuts: bool,
        /// Optional tree heuristic to run if node LP settles fractional.
        tree_heur: Option<manager::HeuristicId>,
        /// Whether this task may defer to multi-worker parallel strong branching.
        allow_shallow_sb: bool,
    },
    /// Probe a slice of strong-branching candidates for a shallow node.
    StrongBranchProbe {
        /// Node lineage for validity checks.
        lineage: space_node::Lineage,
        /// Path bound deltas leading to the parent node.
        deltas: Vec<node_store::NodeBoundDelta>,
        /// Parent warm-start basis snapshot.
        parent_basis: basis::BasisSnapshot,
        /// Floating-point parent LP objective.
        parent_obj: f64,
        /// Active-level cutoff if any.
        cutoff: Option<i64>,
        /// Depth-adjusted probing budget.
        budget: branch::BranchBudget,
        /// Candidates assigned to this worker.
        candidates: Vec<branch::BranchCandidate>,
    },
    /// Execute a root heuristic role after root LP and root cuts settle.
    RootHeuristic {
        /// Assigned heuristic role.
        role: RootHeurRole,
        /// Root basis snapshot for warm-starting diving/pump passes.
        parent_basis: basis::BasisSnapshot,
        /// Root LP primal values.
        relaxed: Vec<f64>,
        /// Optional integer cutoff from current incumbent.
        cutoff: Option<i64>,
    },
    /// Execute one chunk of an inline neighborhood sub-MIP session on an otherwise idle worker.
    SubMipChunk {
        /// Neighborhood specification when starting a new session.
        spec: SubMipTaskSpec,
        /// Optional incumbent cutoff value.
        cutoff: Option<i64>,
    },
    /// Worker remains idle for this epoch.
    Idle,
}

/// Shared read-only epoch snapshot passed into parallel worker closures (`Send + Sync + 'static`).
#[non_exhaustive]
#[derive(Clone)]
pub struct EpochSharedInput {
    /// Immutable level context.
    pub ctx: Arc<state::LevelContext>,
    /// Validated solver configuration.
    pub cfg: Arc<config::EngineConfig>,
    /// Current telemetry snapshot (read-only).
    pub telemetry: telemetry::SearchTelemetry,
    /// Current pseudocost table snapshot (read-only).
    pub pseudocosts: Arc<branch::PseudocostTable>,
    /// Current conflict clause store snapshot (read-only).
    pub conflict_clauses: Arc<conflict::ConflictClauseStore>,
    /// Current global cut pool snapshot (read-only).
    pub cut_pool: Arc<pool::CutPool>,
    /// Current global cut scheduler snapshot (read-only).
    pub cut_scheduler: scheduler::CutScheduler,
    /// Current heuristic portfolio manager snapshot (read-only).
    pub heur_mgr: manager::HeuristicManager,
    /// Selected diving strategy from the coordinator's [`diving::DiveBanditLedger`].
    pub dive_strategy: diving::DiveStrategy,
    /// Current global bound fixings valid at the active level.
    pub global_fixings: Arc<Vec<state::GlobalFixing>>,
    /// Valid cuts extracted from `cut_pool` at epoch start.
    pub shared_cuts: Arc<Vec<(row_origin::RowRef, cut::Cut)>>,
    /// Monotonic revision of global pool cuts across this generation.
    pub cuts_rev: u64,
    /// Current best incumbent objective value at active level, if any.
    pub incumbent_bound: Option<number::Rational>,
    /// Current best incumbent integer values in working coordinates, if any.
    pub incumbent_values: Option<Arc<Vec<i64>>>,
    /// Root LP primal vector if available (for `Linesearch` diving).
    pub root_primals: Option<Arc<Vec<f64>>>,
    /// Live tree bytes at epoch start for distributed `TreeMemoryLimit` guard.
    pub committed_mem_bytes: u64,
    /// Per-worker task assignments indexed by `worker_id.index()`.
    pub tasks: Vec<EpochTask>,
    /// Whether shallow parallel strong branching is permitted on eligible nodes this epoch.
    pub allow_shallow_sb: bool,
    /// Optional cooperative cancellation token.
    pub cancel: Option<clock::CancelToken>,
    /// Remaining global work budget when executing sequentially on a single worker.
    pub single_work_remaining: Option<u64>,
    /// Immutable epoch VIPR snapshot when `certified` mode and `vipr` feature are active.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_snapshot: Option<Arc<stitch::ViprEpochSnapshot>>,
}

impl EpochSharedInput {
    /// Creates an [`EpochSharedInput`] from immutable level context, configuration, and state
    /// snapshots.
    #[must_use]
    pub fn new(
        ctx: Arc<state::LevelContext>,
        cfg: Arc<config::EngineConfig>,
        shared: &state::SharedState,
        heur_mgr: manager::HeuristicManager,
        dive_strategy: diving::DiveStrategy,
    ) -> Self {
        Self {
            ctx,
            cfg,
            telemetry: shared.telemetry.clone(),
            pseudocosts: Arc::new(shared.pseudocosts.clone()),
            conflict_clauses: Arc::new(shared.conflict_clauses.clone()),
            cut_pool: Arc::new(shared.cut_pool.clone()),
            cut_scheduler: shared.cut_scheduler.clone(),
            heur_mgr,
            dive_strategy,
            global_fixings: Arc::new(shared.global_fixings.clone()),
            shared_cuts: Arc::new(Vec::new()),
            cuts_rev: 0,
            incumbent_bound: shared.incumbent_objective().cloned(),
            incumbent_values: None,
            root_primals: None,
            committed_mem_bytes: shared.node_store.tree_bytes(),
            tasks: Vec::new(),
            allow_shallow_sb: false,
            cancel: None,
            single_work_remaining: None,
            #[cfg(feature = "vipr")]
            vipr_snapshot: None,
        }
    }
}

/// Persistent worker slot holding lock-free worker state and any locally minted pool cut refs.
#[non_exhaustive]
pub struct WorkerSlot {
    /// Lock-free worker search state.
    pub state: state::WorkerState,
    /// `RowRef`s minted locally during tree cut rounds that are not yet in `shared.cut_pool`.
    pub local_cut_refs: BTreeSet<row_origin::RowRef>,
    /// Last synchronized `EpochSharedInput::cuts_rev` applied to `state.node_lp`.
    pub synced_cuts_rev: u64,
    /// Active chunked sub-MIP session carried across epochs on this worker, if any.
    pub submip_session: Option<submip::SubMipSession>,
    /// Active heuristics manager copy on this worker.
    pub heur_delta: manager::HeuristicDelta,
}

impl WorkerSlot {
    /// Creates a new [`WorkerSlot`] wrapping `worker_state`.
    #[must_use]
    pub fn new(worker_state: state::WorkerState) -> Self {
        let wid = worker_state.worker_id;
        Self {
            state: worker_state,
            local_cut_refs: BTreeSet::new(),
            synced_cuts_rev: 0,
            submip_session: None,
            heur_delta: manager::HeuristicDelta::new(wid),
        }
    }
}

/// Deterministic output returned by one worker at the end of an epoch.
#[non_exhaustive]
pub struct EpochWorkerResult {
    /// Canonical barrier output payload.
    pub output: state::WorkerEpochOutput,
    /// Strong-branching probe results if this epoch ran `StrongBranchProbe`.
    pub probe_results: Vec<branch::ProbeBatchResult>,
    /// Deferred shallow strong-branching request if triggered by `ProcessNode`.
    pub pending_sb: Option<PendingStrongBranch>,
    /// Heuristic execution ledger delta for this epoch.
    pub heur_delta: manager::HeuristicDelta,
    /// Diving arm outcomes `(strategy, elapsed_raw, succeeded)` for bandit updating.
    pub dive_outcomes: Vec<(diving::DiveStrategy, u64, bool)>,
    /// Updated paused node record when yielding mid-epoch (`NodeLp` pause/resume).
    pub paused_node: Option<node_store::NodeRecord>,
    /// Whether a `SubMipChunk` yielded and remains paused on this worker for next epoch.
    pub paused_submip: bool,
    /// Worker-local VIPR proof fragment recorded during this epoch, if any.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_fragment: Option<stitch::WorkerProofFragment>,
}

impl EpochWorkerResult {
    /// Creates an empty [`EpochWorkerResult`] wrapping `output` and `heur_delta`.
    #[must_use]
    pub fn empty(output: state::WorkerEpochOutput, heur_delta: manager::HeuristicDelta) -> Self {
        Self {
            output,
            probe_results: Vec::new(),
            pending_sb: None,
            heur_delta,
            dive_outcomes: Vec::new(),
            paused_node: None,
            paused_submip: false,
            #[cfg(feature = "vipr")]
            vipr_fragment: None,
        }
    }
}

/// Executes `worker_id`'s assigned task inside `slots[worker_id.index()]`.
pub fn execute_worker_task(
    worker_id: clock::WorkerId,
    shared: &EpochSharedInput,
    slots: &[Arc<Mutex<WorkerSlot>>],
) -> Result<EpochWorkerResult, executive::ExecutiveError> {
    let slot_arc = slots.get(worker_id.index()).ok_or_else(|| {
        executive::ExecutiveError::Invariant(invariant::Error::new(
            &"executive::epoch::worker_slot",
        ))
    })?;
    let mut slot = slot_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let task = shared
        .tasks
        .get(worker_id.index())
        .cloned()
        .unwrap_or(EpochTask::Idle);

    run_task_on_slot(&mut slot, task, shared)
}

fn run_task_on_slot(
    slot: &mut WorkerSlot,
    task: EpochTask,
    shared: &EpochSharedInput,
) -> Result<EpochWorkerResult, executive::ExecutiveError> {
    let cancel_atomic = shared.cancel.as_ref().map(clock::CancelToken::as_atomic);
    slot.heur_delta = manager::HeuristicDelta::new(slot.state.worker_id);

    match task {
        EpochTask::Idle => Ok(empty_result(&mut slot.state, slot.heur_delta)),
        EpochTask::StrongBranchProbe {
            lineage,
            deltas,
            parent_basis,
            parent_obj,
            cutoff,
            budget,
            candidates,
        } => {
            sync_worker_cuts(slot, shared, &lineage)?;
            let lp_mark = slot.state.node_lp.mark();
            slot.state.node_lp.set_lineage(lineage.clone());
            let mut tighten_ok = true;
            for delta in &deltas {
                if matches!(
                    slot.state
                        .node_lp
                        .tighten(delta.column, delta.side, delta.value),
                    Err(_) | Ok(lp_solver::Tightened::Empty)
                ) {
                    tighten_ok = false;
                    break;
                }
            }
            let _ = slot.state.node_lp.load_basis(&parent_basis);

            let mut results = Vec::with_capacity(candidates.len());
            if tighten_ok {
                let req = branch::BranchRequest::new(
                    &shared.cfg.branch,
                    parent_obj,
                    shared.ctx.active_level,
                    &lineage,
                    budget,
                )
                .with_parent_basis(Some(&parent_basis))
                .with_cutoff_and_cancel(cutoff, cancel_atomic);

                let sb_before = slot.state.clock.spent_raw();
                let mut reload_needed = false;
                for cand in candidates {
                    if cancel_atomic.is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire)) {
                        break;
                    }
                    let (res, next_reload) = slot.state.branch_scheduler.probe_candidate_warm(
                        &mut slot.state.node_lp,
                        cand,
                        &req,
                        &mut slot.state.clock,
                        reload_needed,
                    );
                    reload_needed = next_reload;
                    results.push(res);
                }
                let sb_spent = slot.state.clock.spent_raw().saturating_sub(sb_before);
                slot.state
                    .pending_telemetry
                    .record_phase(telemetry::Phase::StrongBranching, sb_spent);
                slot.state.pending_telemetry.strong_probes = slot
                    .state
                    .pending_telemetry
                    .strong_probes
                    .saturating_add(u64::try_from(results.len()).unwrap_or(u64::MAX));
            }

            let _ = slot.state.node_lp.undo(lp_mark);
            let out = slot.state.flush_epoch_output();
            Ok(EpochWorkerResult {
                output: out,
                probe_results: results,
                pending_sb: None,
                heur_delta: slot.heur_delta,
                dive_outcomes: Vec::new(),
                paused_node: None,
                paused_submip: false,
                #[cfg(feature = "vipr")]
                vipr_fragment: None,
            })
        }
        EpochTask::RootHeuristic {
            role,
            parent_basis,
            relaxed,
            cutoff,
        } => {
            let mut dive_outcomes = Vec::new();
            let mut found_incumbent = None;
            let bounds = default_bounds(&shared.ctx.problem);
            let mut local_heur_mgr = shared.heur_mgr.clone();
            let lp_raw = shared.telemetry.node_lp_raw();
            let single_rem = if shared.tasks.len() == 1 {
                shared.single_work_remaining
            } else {
                None
            };

            match role {
                RootHeurRole::Sprint => {
                    let sreq = diving::RootSprintRequest::new(
                        &shared.ctx.problem,
                        &shared.ctx.structure,
                        shared.ctx.active_level,
                        &shared.cfg,
                        &shared.telemetry,
                    )
                    .with_cancel(cancel_atomic);
                    let before = slot.state.clock.spent_raw();
                    let sprint_out = {
                        let mut wl_frame = slot
                            .state
                            .clock
                            .push_frame(single_rem.unwrap_or(u64::MAX / 2));
                        let out = diving::RootSprint::new().run(
                            &sreq,
                            &mut slot.state.node_lp,
                            &mut local_heur_mgr,
                            wl_frame.clock_mut(),
                            &mut slot.state.rng,
                        );
                        wl_frame.finish();
                        out
                    };
                    let spent = slot.state.clock.spent_raw().saturating_sub(before);
                    slot.state
                        .pending_telemetry
                        .record_heur_lp(telemetry::Phase::RootHeuristics, spent);
                    let produced = matches!(sprint_out, diving::DiveOutcome::Candidate(_));
                    let mut eval_spent = 0_u64;
                    if let diving::DiveOutcome::Candidate(cand) = sprint_out {
                        let (inc, ev) = evaluate_heuristic_candidate(
                            slot,
                            shared,
                            telemetry::Phase::RootHeuristics,
                            cand,
                            cancel_atomic,
                        );
                        found_incumbent = inc;
                        eval_spent = ev;
                    }
                    let outcome = if found_incumbent.is_some() {
                        manager::HeuristicOutcome::FoundIncumbent
                    } else if produced {
                        manager::HeuristicOutcome::ProducedCandidate
                    } else {
                        manager::HeuristicOutcome::NoProgress
                    };
                    if let Some(dst) = slot
                        .heur_delta
                        .ledgers
                        .get_mut(manager::HeuristicId::RootSprint.index())
                    {
                        dst.record(spent.saturating_add(eval_spent), lp_raw, outcome);
                    }
                }
                RootHeurRole::Pump => {
                    let mut dive_cfg = shared.cfg.dive;
                    if dive_cfg.pump_mode == types::PumpMode::Off {
                        dive_cfg.pump_mode = types::PumpMode::Feasibility;
                    }
                    let preq = diving::PumpRequest::new(
                        &shared.ctx.problem,
                        &shared.ctx.structure,
                        shared.ctx.active_level,
                        &dive_cfg,
                    )
                    .with_seed(Some(&relaxed))
                    .with_cancel(cancel_atomic);
                    let budget = shared
                        .heur_mgr
                        .budget_cap(
                            manager::HeuristicId::FeasibilityPump,
                            &shared.telemetry,
                            shared.cfg.work.grain.get(),
                            &shared.cfg.heur,
                        )
                        .min(single_rem.unwrap_or(u64::MAX));
                    let mut frame = slot.state.clock.push_frame(budget);
                    let pump_out =
                        diving::FeasibilityPump::new().run(&preq, &mut slot.state.rng, &mut frame);
                    let spent = frame.finish();
                    slot.state
                        .pending_telemetry
                        .record_heur_lp(telemetry::Phase::RootHeuristics, spent);
                    let produced = matches!(pump_out, diving::DiveOutcome::Candidate(_));
                    let mut eval_spent = 0_u64;
                    if let diving::DiveOutcome::Candidate(cand) = pump_out {
                        let (inc, ev) = evaluate_heuristic_candidate(
                            slot,
                            shared,
                            telemetry::Phase::RootHeuristics,
                            cand,
                            cancel_atomic,
                        );
                        found_incumbent = inc;
                        eval_spent = ev;
                    }
                    let outcome = if found_incumbent.is_some() {
                        manager::HeuristicOutcome::FoundIncumbent
                    } else if produced {
                        manager::HeuristicOutcome::ProducedCandidate
                    } else {
                        manager::HeuristicOutcome::NoProgress
                    };
                    if let Some(dst) = slot
                        .heur_delta
                        .ledgers
                        .get_mut(manager::HeuristicId::FeasibilityPump.index())
                    {
                        dst.record(spent.saturating_add(eval_spent), lp_raw, outcome);
                    }
                }
                RootHeurRole::Dive(strategy) => {
                    let dreq = diving::DiveRequest::new(
                        &shared.ctx.problem,
                        &shared.ctx.structure,
                        shared.ctx.active_level,
                        strategy,
                        &bounds,
                        &shared.cfg.dive,
                    )
                    .with_guidance(
                        Some(&relaxed),
                        shared.incumbent_values.as_deref().map(Vec::as_slice),
                        Some(&shared.pseudocosts),
                    )
                    .with_cutoff_and_cancel(cutoff, cancel_atomic);
                    let budget = shared
                        .heur_mgr
                        .budget_cap(
                            manager::HeuristicId::Diving,
                            &shared.telemetry,
                            shared.cfg.work.grain.get(),
                            &shared.cfg.heur,
                        )
                        .max(shared.cfg.dive.budget)
                        .max(lp_raw.saturating_mul(2).min(2_097_152))
                        .min(single_rem.unwrap_or(u64::MAX));
                    let mut frame = slot.state.clock.push_frame(budget);
                    let dive_out = diving::DivingDriver::new().run(
                        &dreq,
                        &mut slot.state.node_lp,
                        Some(&parent_basis),
                        &mut frame,
                    );
                    let spent = frame.finish();
                    slot.state
                        .pending_telemetry
                        .record_heur_lp(telemetry::Phase::RootHeuristics, spent);
                    let produced = matches!(dive_out, diving::DiveOutcome::Candidate(_));
                    let mut succeeded = false;
                    let mut eval_spent = 0_u64;
                    if let diving::DiveOutcome::Candidate(cand) = dive_out {
                        let (inc, ev) = evaluate_heuristic_candidate(
                            slot,
                            shared,
                            telemetry::Phase::RootHeuristics,
                            cand,
                            cancel_atomic,
                        );
                        found_incumbent = inc;
                        eval_spent = ev;
                        succeeded = found_incumbent.is_some();
                    }
                    let outcome = if succeeded {
                        manager::HeuristicOutcome::FoundIncumbent
                    } else if produced {
                        manager::HeuristicOutcome::ProducedCandidate
                    } else {
                        manager::HeuristicOutcome::NoProgress
                    };
                    if let Some(dst) = slot
                        .heur_delta
                        .ledgers
                        .get_mut(manager::HeuristicId::Diving.index())
                    {
                        dst.record(spent.saturating_add(eval_spent), lp_raw, outcome);
                    }
                    dive_outcomes.push((strategy, spent.saturating_add(eval_spent), succeeded));
                }
                RootHeurRole::LpFreeWalk => {
                    let walk_start = slot.state.clock.spent_raw();
                    let walk_cap = lp_raw.saturating_mul(12).clamp(2_097_152, 12_582_912);
                    let sreq = lp_free::ShiftRequest::new(
                        &shared.ctx.problem,
                        &shared.ctx.structure,
                        shared.ctx.active_level,
                        &bounds,
                        &relaxed,
                        shared.cfg.dive.rapid_starts,
                    )
                    .with_cancel(cancel_atomic);
                    let budget = shared
                        .heur_mgr
                        .budget_cap(
                            manager::HeuristicId::ShiftPropagate,
                            &shared.telemetry,
                            shared.cfg.work.grain.get(),
                            &shared.cfg.heur,
                        )
                        .max(shared.cfg.work.grain.get().saturating_mul(32));
                    let mut frame_s = slot.state.clock.push_frame(budget);
                    let shift_out = lp_free::ShiftPropagate::new().run(&sreq, &mut frame_s);
                    let spent_s = frame_s.finish();
                    slot.state
                        .pending_telemetry
                        .record_phase(telemetry::Phase::RootHeuristics, spent_s);
                    let shift_produced = matches!(shift_out, lp_free::LpFreeOutcome::Candidate(_));
                    let mut eval_s = 0_u64;
                    if let lp_free::LpFreeOutcome::Candidate(cand) = shift_out {
                        let (inc, ev) = evaluate_heuristic_candidate(
                            slot,
                            shared,
                            telemetry::Phase::RootHeuristics,
                            cand,
                            cancel_atomic,
                        );
                        found_incumbent = inc;
                        eval_s = ev;
                    }
                    let shift_outcome = if found_incumbent.is_some() {
                        manager::HeuristicOutcome::FoundIncumbent
                    } else if shift_produced {
                        manager::HeuristicOutcome::ProducedCandidate
                    } else {
                        manager::HeuristicOutcome::NoProgress
                    };
                    if let Some(dst) = slot
                        .heur_delta
                        .ledgers
                        .get_mut(manager::HeuristicId::ShiftPropagate.index())
                    {
                        dst.record(spent_s.saturating_add(eval_s), lp_raw, shift_outcome);
                    }
                    if found_incumbent.is_none() {
                        let nnz: u64 = shared
                            .ctx
                            .problem
                            .rows()
                            .iter()
                            .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(0))
                            .sum::<u64>()
                            .max(1);
                        let fix_budget = nnz.saturating_mul(4).clamp(16_384, 131_072);
                        let mut fix_frame = slot.state.clock.push_frame(fix_budget);
                        let fix_out = lp_free::lock_fixing_detailed(
                            &shared.ctx.problem,
                            &shared.ctx.structure,
                            shared.ctx.active_level,
                            &bounds,
                            &mut fix_frame,
                            cancel_atomic,
                        );
                        let fix_spent = fix_frame.finish();
                        slot.state
                            .pending_telemetry
                            .record_phase(telemetry::Phase::RootHeuristics, fix_spent);
                        let mut seed_override: Option<Vec<i64>> = None;
                        match fix_out {
                            lp_free::LockFixingOutcome::Candidate(cand) => {
                                let (inc, _) = evaluate_heuristic_candidate(
                                    slot,
                                    shared,
                                    telemetry::Phase::RootHeuristics,
                                    cand,
                                    cancel_atomic,
                                );
                                found_incumbent = inc;
                            }
                            lp_free::LockFixingOutcome::Partial { seed, .. } => {
                                seed_override = Some(seed);
                            }
                        }
                        if found_incumbent.is_none() {
                            let lp_seed: Vec<i64> = bounds
                                .iter()
                                .enumerate()
                                .map(|(i, b)| {
                                    let rv = relaxed.get(i).copied().unwrap_or(0.0);
                                    round_clamped_i64(rv).clamp(b.lower(), b.upper())
                                })
                                .collect();
                            let seed_ints: Vec<i64> = match seed_override {
                                Some(lock_seed) => {
                                    let lp_sc = lp_free::projected_violation_score(
                                        &shared.ctx.problem,
                                        &lp_seed,
                                    );
                                    let lk_sc = lp_free::projected_violation_score(
                                        &shared.ctx.problem,
                                        &lock_seed,
                                    );
                                    if lk_sc < lp_sc { lock_seed } else { lp_seed }
                                }
                                None => lp_seed,
                            };
                            let jump_cfg = lp_free::JumpConfig {
                                idle_limit: nnz.saturating_mul(64).clamp(256_000, 2_097_152),
                                sample: 25,
                                ..lp_free::JumpConfig::default()
                            };
                            let freq = lp_free::JumpRequest::new(
                                &shared.ctx.problem,
                                shared.ctx.active_level,
                                &bounds,
                                &seed_ints,
                                jump_cfg,
                            )
                            .with_cancel(cancel_atomic);
                            let jump_budget = shared
                                .heur_mgr
                                .budget_cap(
                                    manager::HeuristicId::FeasibilityJump,
                                    &shared.telemetry,
                                    shared.cfg.work.grain.get(),
                                    &shared.cfg.heur,
                                )
                                .max(shared.cfg.work.grain.get().saturating_mul(128))
                                .max(nnz.saturating_mul(16))
                                .min(2_097_152);
                            let mut frame_f = slot.state.clock.push_frame(jump_budget);
                            let jump_out = lp_free::FeasibilityJump::new().run(
                                &freq,
                                &mut slot.state.rng,
                                &mut frame_f,
                            );
                            let spent_f = frame_f.finish();
                            slot.state
                                .pending_telemetry
                                .record_phase(telemetry::Phase::RootHeuristics, spent_f);
                            let jump_produced =
                                matches!(jump_out, lp_free::LpFreeOutcome::Candidate(_));
                            let mut eval_f = 0_u64;
                            if let lp_free::LpFreeOutcome::Candidate(cand) = jump_out {
                                let (inc, ev) = evaluate_heuristic_candidate(
                                    slot,
                                    shared,
                                    telemetry::Phase::RootHeuristics,
                                    cand,
                                    cancel_atomic,
                                );
                                found_incumbent = inc;
                                eval_f = ev;
                            }
                            let jump_outcome = if found_incumbent.is_some() {
                                manager::HeuristicOutcome::FoundIncumbent
                            } else if jump_produced {
                                manager::HeuristicOutcome::ProducedCandidate
                            } else {
                                manager::HeuristicOutcome::NoProgress
                            };
                            if let Some(dst) = slot
                                .heur_delta
                                .ledgers
                                .get_mut(manager::HeuristicId::FeasibilityJump.index())
                            {
                                dst.record(spent_f.saturating_add(eval_f), lp_raw, jump_outcome);
                            }
                            let walk_spent =
                                slot.state.clock.spent_raw().saturating_sub(walk_start);
                            if found_incumbent.is_none()
                                && shared.incumbent_values.is_none()
                                && walk_spent < walk_cap
                            {
                                let rem_walk = single_rem
                                    .map(|cap| cap.saturating_sub(slot.state.clock.unflushed_raw()))
                                    .unwrap_or(u64::MAX)
                                    .min(walk_cap.saturating_sub(walk_spent));
                                if rem_walk > 0 {
                                    let deep_budget = nnz
                                        .saturating_mul(64)
                                        .clamp(131_072, 4_194_304)
                                        .min(rem_walk);
                                    let zero_seed: Vec<i64> = bounds
                                        .iter()
                                        .map(|b| 0_i64.clamp(b.lower(), b.upper()))
                                        .collect();
                                    let uw_cfg = lp_free::JumpConfig {
                                        idle_limit: nnz
                                            .saturating_mul(512)
                                            .clamp(524_288, 4_194_304),
                                        sample: 35,
                                        row_mode: lp_free::JumpRowMode::UnwidenedAllColumns,
                                        ..lp_free::JumpConfig::default()
                                    };
                                    let uw_req = lp_free::JumpRequest::new(
                                        &shared.ctx.problem,
                                        shared.ctx.active_level,
                                        &bounds,
                                        &zero_seed,
                                        uw_cfg,
                                    )
                                    .with_cancel(cancel_atomic);
                                    let mut frame_uw = slot.state.clock.push_frame(deep_budget);
                                    let uw_out = lp_free::FeasibilityJump::new().run(
                                        &uw_req,
                                        &mut slot.state.rng,
                                        &mut frame_uw,
                                    );
                                    let spent_uw = frame_uw.finish();
                                    slot.state
                                        .pending_telemetry
                                        .record_phase(telemetry::Phase::RootHeuristics, spent_uw);
                                    if let lp_free::LpFreeOutcome::Candidate(cand) = uw_out {
                                        let (inc, _) = evaluate_heuristic_candidate(
                                            slot,
                                            shared,
                                            telemetry::Phase::RootHeuristics,
                                            cand,
                                            cancel_atomic,
                                        );
                                        found_incumbent = inc;
                                    }
                                }
                            }
                            let walk_spent2 =
                                slot.state.clock.spent_raw().saturating_sub(walk_start);
                            if found_incumbent.is_none()
                                && shared.incumbent_values.is_none()
                                && walk_spent2 < walk_cap
                                && shared.ctx.problem.columns().iter().any(|(_, c)| {
                                    c.integrality() == column::Integrality::Continuous
                                })
                            {
                                let rem_pure = single_rem
                                    .map(|cap| cap.saturating_sub(slot.state.clock.unflushed_raw()))
                                    .unwrap_or(u64::MAX)
                                    .min(walk_cap.saturating_sub(walk_spent2));
                                if rem_pure > 0 {
                                    let pure_budget = nnz
                                        .saturating_mul(64)
                                        .clamp(65_536, 2_097_152)
                                        .min(rem_pure);
                                    let pure_cfg = lp_free::JumpConfig {
                                        idle_limit: nnz
                                            .saturating_mul(128)
                                            .clamp(128_000, 1_048_576),
                                        sample: 35,
                                        row_mode: lp_free::JumpRowMode::PureIntegerRows,
                                        ..lp_free::JumpConfig::default()
                                    };
                                    let pure_req = lp_free::JumpRequest::new(
                                        &shared.ctx.problem,
                                        shared.ctx.active_level,
                                        &bounds,
                                        &seed_ints,
                                        pure_cfg,
                                    )
                                    .with_cancel(cancel_atomic);
                                    let mut frame_p = slot.state.clock.push_frame(pure_budget);
                                    let p_out = lp_free::FeasibilityJump::new().run(
                                        &pure_req,
                                        &mut slot.state.rng,
                                        &mut frame_p,
                                    );
                                    let spent_p = frame_p.finish();
                                    slot.state
                                        .pending_telemetry
                                        .record_phase(telemetry::Phase::RootHeuristics, spent_p);
                                    if let lp_free::LpFreeOutcome::Candidate(cand) = p_out {
                                        let (inc, _) = evaluate_heuristic_candidate(
                                            slot,
                                            shared,
                                            telemetry::Phase::RootHeuristics,
                                            cand,
                                            cancel_atomic,
                                        );
                                        found_incumbent = inc;
                                    }
                                }
                            }
                            let walk_spent3 =
                                slot.state.clock.spent_raw().saturating_sub(walk_start);
                            if found_incumbent.is_none()
                                && walk_spent3 < walk_cap
                                && shared.cfg.heur.breakout_enabled.is_on()
                            {
                                let rem_b = walk_cap.saturating_sub(walk_spent3);
                                let breq = lp_free::BreakoutRequest::new(
                                    &shared.ctx.problem,
                                    shared.ctx.active_level,
                                    &bounds,
                                    &seed_ints,
                                )
                                .with_cancel(cancel_atomic);
                                let breakout_budget = shared
                                    .cfg
                                    .work
                                    .grain
                                    .get()
                                    .saturating_mul(32)
                                    .min(131_072)
                                    .min(rem_b);
                                let mut frame_b = slot.state.clock.push_frame(breakout_budget);
                                let bout = lp_free::Breakout::new().run(
                                    &breq,
                                    &mut slot.state.rng,
                                    &mut frame_b,
                                );
                                let spent_b = frame_b.finish();
                                slot.state
                                    .pending_telemetry
                                    .record_phase(telemetry::Phase::RootHeuristics, spent_b);
                                let b_prod = matches!(bout, lp_free::LpFreeOutcome::Candidate(_));
                                let mut eval_b = 0_u64;
                                if let lp_free::LpFreeOutcome::Candidate(cand) = bout {
                                    let (inc, ev) = evaluate_heuristic_candidate(
                                        slot,
                                        shared,
                                        telemetry::Phase::RootHeuristics,
                                        cand,
                                        cancel_atomic,
                                    );
                                    found_incumbent = inc;
                                    eval_b = ev;
                                }
                                let b_out = if found_incumbent.is_some() {
                                    manager::HeuristicOutcome::FoundIncumbent
                                } else if b_prod {
                                    manager::HeuristicOutcome::ProducedCandidate
                                } else {
                                    manager::HeuristicOutcome::NoProgress
                                };
                                if let Some(dst) = slot
                                    .heur_delta
                                    .ledgers
                                    .get_mut(manager::HeuristicId::Breakout.index())
                                {
                                    dst.record(spent_b.saturating_add(eval_b), lp_raw, b_out);
                                }
                            }
                        }
                    }
                    let walk_spent4 = slot.state.clock.spent_raw().saturating_sub(walk_start);
                    if let Some(ref cur_inc) = found_incumbent
                        && walk_spent4 < walk_cap
                        && let Some(new_cutoff) = shared
                            .ctx
                            .cutoff_config
                            .safe_lp_cutoff(&cur_inc.candidate.active_value)
                        && !cancel_atomic
                            .is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire))
                    {
                        let seed_ints: Vec<i64> = bounds
                            .iter()
                            .enumerate()
                            .map(|(i, b)| {
                                let rv = cur_inc.candidate.values.get(i).map_or(0.0, |r| {
                                    let br = r.to_big_rational();
                                    br.numer().to_f64().unwrap_or(0.0)
                                        / br.denom().to_f64().unwrap_or(1.0)
                                });
                                round_clamped_i64(rv).clamp(b.lower(), b.upper())
                            })
                            .collect();
                        let cj_cfg = lp_free::JumpConfig {
                            idle_limit: 131_072,
                            ..lp_free::JumpConfig::default()
                        };
                        let cj_req = lp_free::JumpRequest::new(
                            &shared.ctx.problem,
                            shared.ctx.active_level,
                            &bounds,
                            &seed_ints,
                            cj_cfg,
                        )
                        .with_cutoff(i128::from(new_cutoff))
                        .with_cancel(cancel_atomic);
                        let cj_budget = shared.cfg.work.grain.get().saturating_mul(64).min(131_072);
                        let mut frame_c = slot.state.clock.push_frame(cj_budget);
                        let cj_out = lp_free::CutoffJump::new().run(
                            &cj_req,
                            &mut slot.state.rng,
                            &mut frame_c,
                        );
                        let spent_c = frame_c.finish();
                        slot.state
                            .pending_telemetry
                            .record_phase(telemetry::Phase::RootHeuristics, spent_c);
                        if let lp_free::LpFreeOutcome::Candidate(cand) = cj_out {
                            let (inc, _) = evaluate_heuristic_candidate(
                                slot,
                                shared,
                                telemetry::Phase::RootHeuristics,
                                cand,
                                cancel_atomic,
                            );
                            if let Some(better) = inc {
                                found_incumbent = Some(better);
                            }
                        }
                    }
                }
                RootHeurRole::Rens => {
                    let rens_budget = lp_raw
                        .saturating_mul(3)
                        .clamp(shared.cfg.work.grain.get().saturating_mul(64), 2_097_152)
                        .min(single_rem.unwrap_or(u64::MAX));
                    let nspec = submip::NeighborhoodSpec::new(
                        &shared.ctx.problem,
                        shared.ctx.active_level,
                        &bounds,
                        submip::SubMipKind::Rens,
                    )
                    .with_references(
                        Some(&relaxed),
                        shared.incumbent_values.as_deref().map(Vec::as_slice),
                    )
                    .with_params(
                        shared.cfg.heur.rins_floor_per_mille,
                        shared.cfg.heur.local_branching_radius,
                        cutoff,
                    );
                    let runner = submip::SubMipRunner::new();
                    let step_out = runner.run_inline(
                        &nspec,
                        &shared.cfg,
                        rens_budget,
                        &mut slot.state.clock,
                        cancel_atomic,
                    );
                    let spent = match step_out {
                        submip::SubMipStepOutcome::Found { spent_raw, .. }
                        | submip::SubMipStepOutcome::Infeasible { spent_raw }
                        | submip::SubMipStepOutcome::Exhausted { spent_raw }
                        | submip::SubMipStepOutcome::Cancelled { spent_raw }
                        | submip::SubMipStepOutcome::Yielded { spent_raw } => spent_raw,
                    };
                    slot.state
                        .pending_telemetry
                        .record_heur_lp(telemetry::Phase::SubMip, spent);
                    let mut eval_spent = 0_u64;
                    if let submip::SubMipStepOutcome::Found { point: pt, .. } = step_out {
                        let (inc, ev) = evaluate_heuristic_candidate(
                            slot,
                            shared,
                            telemetry::Phase::RootHeuristics,
                            candidate::CandidatePoint::ReducedIntegral(pt),
                            cancel_atomic,
                        );
                        found_incumbent = inc;
                        eval_spent = ev;
                    }
                    let outcome = if found_incumbent.is_some() {
                        manager::HeuristicOutcome::FoundIncumbent
                    } else {
                        manager::HeuristicOutcome::NoProgress
                    };
                    if let Some(dst) = slot
                        .heur_delta
                        .ledgers
                        .get_mut(manager::HeuristicId::Rens.index())
                    {
                        dst.record(spent.saturating_add(eval_spent), lp_raw, outcome);
                    }
                }
                RootHeurRole::Rounding => {
                    let rreq = lp_free::RoundingRequest::new(
                        &shared.ctx.problem,
                        &shared.ctx.structure,
                        shared.ctx.active_level,
                        &bounds,
                        &relaxed,
                    )
                    .with_cancel(cancel_atomic);
                    let budget = shared
                        .heur_mgr
                        .budget_cap(
                            manager::HeuristicId::Rounding,
                            &shared.telemetry,
                            shared.cfg.work.grain.get(),
                            &shared.cfg.heur,
                        )
                        .min(65_536);
                    let mut frame = slot.state.clock.push_frame(budget);
                    let out = lp_free::Rounding::new().run(&rreq, &mut frame);
                    let spent = frame.finish();
                    slot.state
                        .pending_telemetry
                        .record_phase(telemetry::Phase::RootHeuristics, spent);
                    let produced = matches!(out, lp_free::LpFreeOutcome::Candidate(_));
                    let mut eval_spent = 0_u64;
                    if let lp_free::LpFreeOutcome::Candidate(cand) = out {
                        let (inc, ev) = evaluate_heuristic_candidate(
                            slot,
                            shared,
                            telemetry::Phase::RootHeuristics,
                            cand,
                            cancel_atomic,
                        );
                        found_incumbent = inc;
                        eval_spent = ev;
                    }
                    let outcome = if found_incumbent.is_some() {
                        manager::HeuristicOutcome::FoundIncumbent
                    } else if produced {
                        manager::HeuristicOutcome::ProducedCandidate
                    } else {
                        manager::HeuristicOutcome::NoProgress
                    };
                    if let Some(dst) = slot
                        .heur_delta
                        .ledgers
                        .get_mut(manager::HeuristicId::Rounding.index())
                    {
                        dst.record(spent.saturating_add(eval_spent), lp_raw, outcome);
                    }
                }
            }

            let mut out = slot.state.flush_epoch_output();
            out.incumbent = found_incumbent;
            Ok(EpochWorkerResult {
                output: out,
                probe_results: Vec::new(),
                pending_sb: None,
                heur_delta: slot.heur_delta,
                dive_outcomes,
                paused_node: None,
                paused_submip: false,
                #[cfg(feature = "vipr")]
                vipr_fragment: None,
            })
        }
        EpochTask::SubMipChunk { spec, cutoff } => {
            let bounds = default_bounds(&shared.ctx.problem);
            if slot.submip_session.is_none() {
                let mut nspec = submip::NeighborhoodSpec::new(
                    &shared.ctx.problem,
                    shared.ctx.active_level,
                    &bounds,
                    spec.kind,
                )
                .with_references(spec.relaxed.as_deref(), spec.incumbent.as_deref())
                .with_params(
                    shared.cfg.heur.rins_floor_per_mille,
                    shared.cfg.heur.local_branching_radius,
                    cutoff,
                );
                let _ = &mut nspec;
                let total_budget = spec.budget_raw.max(shared.cfg.work.epoch_slice.get());
                slot.submip_session = submip::SubMipRunner::new().start_session_with_cancel(
                    &nspec,
                    &shared.cfg,
                    total_budget,
                    cancel_atomic,
                );
            }

            let mut found_incumbent = None;
            let mut paused_submip = false;
            if let Some(mut session) = slot.submip_session.take() {
                let step_out = session.step(&mut slot.state.clock, cancel_atomic);
                let hid = submip_kind_to_heur_id(session.kind());
                let lp_raw = shared.telemetry.node_lp_raw();
                match step_out {
                    submip::SubMipStepOutcome::Yielded { spent_raw } => {
                        slot.state
                            .pending_telemetry
                            .record_heur_lp(telemetry::Phase::SubMip, spent_raw);
                        slot.submip_session = Some(session);
                        paused_submip = true;
                    }
                    submip::SubMipStepOutcome::Found { point, spent_raw } => {
                        slot.state
                            .pending_telemetry
                            .record_heur_lp(telemetry::Phase::SubMip, spent_raw);
                        let (inc, ev) = evaluate_heuristic_candidate(
                            slot,
                            shared,
                            telemetry::Phase::SubMip,
                            candidate::CandidatePoint::ReducedIntegral(point),
                            cancel_atomic,
                        );
                        found_incumbent = inc;
                        let outcome = if found_incumbent.is_some() {
                            manager::HeuristicOutcome::FoundIncumbent
                        } else {
                            manager::HeuristicOutcome::NoProgress
                        };
                        if let Some(slot_l) = slot.heur_delta.ledgers.get_mut(hid.index()) {
                            slot_l.record(
                                session.total_spent_raw().saturating_add(ev),
                                lp_raw,
                                outcome,
                            );
                        }
                    }
                    submip::SubMipStepOutcome::Infeasible { spent_raw }
                    | submip::SubMipStepOutcome::Exhausted { spent_raw } => {
                        slot.state
                            .pending_telemetry
                            .record_heur_lp(telemetry::Phase::SubMip, spent_raw);
                        if let Some(slot_l) = slot.heur_delta.ledgers.get_mut(hid.index()) {
                            slot_l.record(
                                session.total_spent_raw(),
                                lp_raw,
                                manager::HeuristicOutcome::NoProgress,
                            );
                        }
                    }
                    submip::SubMipStepOutcome::Cancelled { spent_raw } => {
                        slot.state
                            .pending_telemetry
                            .record_heur_lp(telemetry::Phase::SubMip, spent_raw);
                        slot.submip_session = Some(session);
                        paused_submip = true;
                    }
                }
            } else {
                let hid = submip_kind_to_heur_id(spec.kind);
                let lp_raw = shared.telemetry.node_lp_raw();
                let fail_cost = shared.cfg.work.grain.get().max(4_096);
                slot.state
                    .clock
                    .record(clock::CounterFamily::Scan, fail_cost);
                slot.state
                    .pending_telemetry
                    .record_phase(telemetry::Phase::SubMip, fail_cost);
                if let Some(slot_l) = slot.heur_delta.ledgers.get_mut(hid.index()) {
                    slot_l.record(fail_cost, lp_raw, manager::HeuristicOutcome::NoProgress);
                }
            }

            let mut out = slot.state.flush_epoch_output();
            out.incumbent = found_incumbent;
            Ok(EpochWorkerResult {
                output: out,
                probe_results: Vec::new(),
                pending_sb: None,
                heur_delta: slot.heur_delta,
                dive_outcomes: Vec::new(),
                paused_node: None,
                paused_submip,
                #[cfg(feature = "vipr")]
                vipr_fragment: None,
            })
        }
        EpochTask::ProcessNode {
            node,
            resumed,
            run_tree_cuts,
            tree_heur,
            allow_shallow_sb,
        } => process_node_in_epoch(
            slot,
            node,
            resumed,
            run_tree_cuts,
            tree_heur,
            allow_shallow_sb,
            shared,
        ),
    }
}

fn process_node_in_epoch(
    slot: &mut WorkerSlot,
    mut node: node_store::NodeRecord,
    _resumed: bool,
    run_tree_cuts: bool,
    tree_heur: Option<manager::HeuristicId>,
    allow_shallow_sb: bool,
    shared: &EpochSharedInput,
) -> Result<EpochWorkerResult, executive::ExecutiveError> {
    let cancel_atomic = shared.cancel.as_ref().map(clock::CancelToken::as_atomic);
    sync_worker_cuts(slot, shared, &node.lineage)?;

    // Enforce distributed TreeMemoryLimit locally before branching new children: if committed
    // memory already meets/exceeds hard limit, yield this node cleanly to the barrier.
    if shared.committed_mem_bytes >= shared.cfg.memory.limit.bytes() {
        let paused = node_store::PausedTask::new(
            slot.state.worker_id,
            node.id,
            node.lower_bound.clone(),
            node.depth,
            node.generation,
            node_store::PausedTaskKind::NodeLp,
        );
        let mut out = slot.state.flush_epoch_output();
        out.paused_task = Some(paused);
        return Ok(EpochWorkerResult {
            output: out,
            probe_results: Vec::new(),
            pending_sb: None,
            heur_delta: slot.heur_delta,
            dive_outcomes: Vec::new(),
            paused_node: Some(node),
            paused_submip: false,
            #[cfg(feature = "vipr")]
            vipr_fragment: None,
        });
    }

    #[cfg(feature = "vipr")]
    let mut vipr_ctx = match shared.vipr_snapshot.as_ref() {
        Some(snap) => {
            let global_bounds = snap
                .task_bounds(slot.state.worker_id)
                .ok_or(vipr::ViprError::UnknownReference)?;
            let frag_bounds = stitch::FragmentActiveBounds::from_global(global_bounds);
            let frag = stitch::WorkerProofFragment::new(slot.state.worker_id);
            Some((Arc::clone(snap), frag_bounds, frag))
        }
        None => None,
    };

    let mut local_clauses =
        (!shared.conflict_clauses.is_empty()).then(|| (*shared.conflict_clauses).clone());
    let mut local_pseudocosts: std::borrow::Cow<'_, branch::PseudocostTable> =
        std::borrow::Cow::Borrowed(&*shared.pseudocosts);
    let mut dive_outcomes = Vec::new();
    let mut emitted_cuts: Vec<cut::Cut> = Vec::new();
    let mut pending_sb = None;

    let lp_mark = slot.state.node_lp.mark();
    let trail_mark = slot.state.trail.mark();
    slot.state.node_lp.set_lineage(node.lineage.clone());

    let epoch_start_raw = slot.state.clock.spent_raw();
    let slice_cap = shared.cfg.work.epoch_slice.get();

    // Apply path branch deltas and imported global fixings onto trail & node_lp.
    let mut domain_empty = false;
    for fixing in shared.global_fixings.iter() {
        if !fixing.validity.reach().holds_at(shared.ctx.active_level)
            || fixing.validity.region() != validity::Region::Global
        {
            continue;
        }
        if slot.state.trail.tighten(
            fixing.column,
            fixing.side,
            fixing.value,
            node.depth,
            conflict::TrailReason::GlobalFixing,
            shared.ctx.base_validity,
        ) == conflict::TightenOutcome::Empty
            || matches!(
                slot.state
                    .node_lp
                    .tighten(fixing.column, fixing.side, fixing.value),
                Ok(lp_solver::Tightened::Empty)
            )
        {
            domain_empty = true;
            break;
        }
    }

    if !domain_empty {
        for delta in &node.deltas {
            if slot.state.trail.tighten(
                delta.column,
                delta.side,
                delta.value,
                node.depth,
                conflict::TrailReason::Branch,
                shared.ctx.base_validity,
            ) == conflict::TightenOutcome::Empty
                || matches!(
                    slot.state
                        .node_lp
                        .tighten(delta.column, delta.side, delta.value),
                    Ok(lp_solver::Tightened::Empty)
                )
            {
                domain_empty = true;
                break;
            }
        }
    }

    if !domain_empty
        && !shared.cfg.certified.is_on()
        && slot.state.propagate_activity_deltas(
            &shared.ctx,
            &shared.global_fixings,
            &node.deltas,
            if node.depth == 0 {
                65_536
            } else if node.depth <= 12 {
                4_096
            } else {
                1_024
            },
            node.depth,
        ) == propagation::activity::PropagationVerdict::Empty
    {
        domain_empty = true;
    }

    if !domain_empty
        && shared.cfg.conflict.clauses.is_on()
        && let Some(ref mut clauses) = local_clauses
        && matches!(
            clauses.propagate(
                &mut slot.state.trail,
                shared.ctx.active_level,
                Some(&node.lineage),
                node.depth,
                shared.cfg.conflict.sweep_cap,
            ),
            conflict::ClausePropagationOutcome::Conflict { .. }
        )
    {
        domain_empty = true;
    }

    if domain_empty {
        slot.state.trail.undo(trail_mark);
        let _ = slot.state.node_lp.undo(lp_mark);
        let path_ops = u64::try_from(node.deltas.len())
            .unwrap_or(0)
            .saturating_mul(6);
        slot.state.clock.record(
            clock::CounterFamily::Node,
            clock::NODE_BASE_OPS.saturating_add(path_ops),
        );
        slot.state.pending_telemetry.nodes_processed = slot
            .state
            .pending_telemetry
            .nodes_processed
            .saturating_add(1);
        slot.state.pending_telemetry.nodes_pruned =
            slot.state.pending_telemetry.nodes_pruned.saturating_add(1);
        #[cfg(feature = "vipr")]
        let vipr_fragment = if let Some((_, ref frag_bounds, mut frag)) = vipr_ctx {
            let _ = vipr::derive_crossed_leaf_into_fragment(&mut frag, frag_bounds, node.id)?;
            Some(frag)
        } else {
            None
        };
        let mut out = slot.state.flush_epoch_output();
        out.completed_nodes.push(node.id);
        return Ok(EpochWorkerResult {
            output: out,
            probe_results: Vec::new(),
            pending_sb: None,
            heur_delta: slot.heur_delta,
            dive_outcomes,
            paused_node: None,
            paused_submip: false,
            #[cfg(feature = "vipr")]
            vipr_fragment,
        });
    }

    if let Some(snap) = &node.basis {
        let _ = slot.state.node_lp.load_basis(snap);
    }

    let cutoff = shared
        .incumbent_bound
        .as_ref()
        .and_then(|inc| shared.ctx.cutoff_config.safe_lp_cutoff(inc));

    const NODE_LP_STEP_PIVOTS: u32 = 512;
    let chunk_pivots = if shared.tasks.len() > 1 {
        shared.cfg.lp.max_node_pivots.get().min(2_500)
    } else {
        shared.cfg.lp.max_node_pivots.get()
    };
    let mut pivots_rem = chunk_pivots;
    let mut hit_work_limit = false;
    let lp_before = slot.state.clock.spent_raw();
    let mut lp_outcome = loop {
        let step_pivots = pivots_rem.clamp(1, NODE_LP_STEP_PIVOTS);
        let mut req = lp_node::NodeSolveRequest::default();
        req.pivot_limit = lp_solver::PivotLimit::new(step_pivots);
        req.cutoff = cutoff;
        req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
        let step_out =
            slot.state
                .node_lp
                .solve_with_cancel(req, &mut slot.state.clock, cancel_atomic)?;
        pivots_rem = pivots_rem.saturating_sub(step_pivots);
        let elapsed_slice = slot.state.clock.spent_raw().saturating_sub(epoch_start_raw);
        let single_limit_hit = shared.tasks.len() == 1
            && shared
                .single_work_remaining
                .is_some_and(|rem| slot.state.clock.unflushed_raw() >= rem);
        if single_limit_hit {
            hit_work_limit = true;
        }
        let stop_chunk = !matches!(
            step_out,
            lp_node::NodeOutcome::Unsolved {
                cause: lp_node::NodeUnsolvedCause::Budget,
                ..
            }
        ) || pivots_rem == 0
            || hit_work_limit
            || cancel_atomic.is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire))
            || (shared.tasks.len() > 1 && elapsed_slice >= slice_cap);
        if stop_chunk {
            break step_out;
        }
    };
    let lp_spent = slot.state.clock.spent_raw().saturating_sub(lp_before);
    slot.state.pending_telemetry.record_node_lp(lp_spent);

    // Optional tree cutting-plane separation at shallow nodes.
    if run_tree_cuts
        && !hit_work_limit
        && matches!(lp_outcome, lp_node::NodeOutcome::Optimal { .. })
        && shared.cfg.cuts.enabled.is_on()
        && !shared.cfg.certified.is_on()
        && slot.state.clock.spent_raw().saturating_sub(epoch_start_raw) < slice_cap
    {
        let mut local_pool = (*shared.cut_pool).clone();
        let existing_len = shared.cut_pool.get(row_origin::PoolRef::new(0));
        let _ = existing_len;
        let round_driver = round::CutRound::new();
        let mut cut_settings = shared.cfg.cuts.to_cut_settings();
        if shared.ctx.problem.rows().len() <= 128 {
            cut_settings.families = cut_settings
                .families
                .with(cut::SeparatorSlot::StrongCg)
                .with(cut::SeparatorSlot::Implied);
        }
        if shared.tasks.len() > 1 {
            // Keep tree-node CGLP bounded cleanly within the worker's slice budget.
            cut_settings.cglp.stall_limit = cut_settings::Count::new(1);
        }
        let round_req = round::RoundRequest::new(
            shared.ctx.active_level,
            node_validity(shared, &node),
            &shared.ctx.structure,
            cut_settings,
        )
        .with_cancel(cancel_atomic);

        let cut_before = slot.state.clock.spent_raw();
        let round_out = round_driver.run(
            &mut slot.state.node_lp,
            &mut local_pool,
            &mut slot.state.cut_scheduler,
            &mut slot.state.clock,
            round_req,
        )?;
        let cut_spent = slot.state.clock.spent_raw().saturating_sub(cut_before);
        slot.state
            .pending_telemetry
            .record_phase(telemetry::Phase::TreeCuts, cut_spent);
        slot.state.pending_telemetry.cuts_generated = slot
            .state
            .pending_telemetry
            .cuts_generated
            .saturating_add(round_out.stats.total_generated());
        slot.state.pending_telemetry.cuts_applied = slot
            .state
            .pending_telemetry
            .cuts_applied
            .saturating_add(round_out.stats.total_applied());

        for rref in &round_out.applied_refs {
            slot.local_cut_refs.insert(*rref);
            if let Some(pref) = rref.pool()
                && let Some(rec) = local_pool.get(pref)
                && rec.cut().validity().region() == validity::Region::Global
            {
                emitted_cuts.push(rec.cut().clone());
            }
        }
        if !round_out.applied_refs.is_empty() {
            let mut re_req = lp_node::NodeSolveRequest::default();
            re_req.pivot_limit = lp_solver::PivotLimit::new(chunk_pivots);
            re_req.cutoff = cutoff;
            re_req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
            let lp_re_before = slot.state.clock.spent_raw();
            lp_outcome = slot.state.node_lp.solve_with_cancel(
                re_req,
                &mut slot.state.clock,
                cancel_atomic,
            )?;
            let lp_re_spent = slot.state.clock.spent_raw().saturating_sub(lp_re_before);
            slot.state.pending_telemetry.record_node_lp(lp_re_spent);
        }
    }

    let mut out_incumbent = None;
    let mut spawned_nodes = Vec::new();
    let mut paused_task = None;
    let mut paused_node = None;

    match lp_outcome {
        lp_node::NodeOutcome::Infeasible { farkas } => {
            if let Some((_row, cols)) = conflict::ConflictAnalyzer::analyze_farkas(
                &farkas,
                &shared.ctx.problem,
                shared.ctx.active_level,
                &node.lineage,
                usize::try_from(shared.cfg.conflict.support_cap).unwrap_or(256),
            ) && !cols.is_empty()
            {
                slot.state
                    .pending_pseudocosts
                    .conflict_bumps
                    .extend(cols.into_iter().map(|c| (c, 1.0)));
                slot.state.pending_telemetry.conflicts_learned = slot
                    .state
                    .pending_telemetry
                    .conflicts_learned
                    .saturating_add(1);
            }
            slot.state.pending_telemetry.nodes_processed = slot
                .state
                .pending_telemetry
                .nodes_processed
                .saturating_add(1);
            slot.state.pending_telemetry.nodes_pruned =
                slot.state.pending_telemetry.nodes_pruned.saturating_add(1);
            #[cfg(feature = "vipr")]
            if let Some((ref snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                let _ = vipr::derive_exact_leaf_into_fragment(
                    frag,
                    &shared.ctx.problem,
                    shared.ctx.active_level,
                    snap,
                    frag_bounds,
                    node.id,
                    vipr::CutoffUsage::Disabled,
                )?;
            }
        }
        lp_node::NodeOutcome::Cutoff { .. } => {
            slot.state.pending_telemetry.nodes_processed = slot
                .state
                .pending_telemetry
                .nodes_processed
                .saturating_add(1);
            slot.state.pending_telemetry.nodes_pruned =
                slot.state.pending_telemetry.nodes_pruned.saturating_add(1);
            #[cfg(feature = "vipr")]
            if let Some((ref snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                let _ = vipr::derive_exact_leaf_into_fragment(
                    frag,
                    &shared.ctx.problem,
                    shared.ctx.active_level,
                    snap,
                    frag_bounds,
                    node.id,
                    vipr::CutoffUsage::Allowed,
                )?;
            }
        }
        lp_node::NodeOutcome::Unsolved {
            cause, safe_bound, ..
        } => {
            let lb = safe_bound
                .map(|b| {
                    shared
                        .ctx
                        .cutoff_config
                        .bound_from_safe(&b)
                        .max(node.lower_bound.clone())
                })
                .unwrap_or_else(|| node.lower_bound.clone());
            let elapsed_slice = slot.state.clock.spent_raw().saturating_sub(epoch_start_raw);
            let should_pause = hit_work_limit
                || cause == lp_node::NodeUnsolvedCause::Cancelled
                || (cause == lp_node::NodeUnsolvedCause::Budget
                    && (elapsed_slice >= slice_cap
                        || chunk_pivots < shared.cfg.lp.max_node_pivots.get()));
            if should_pause {
                node.lower_bound = lb.clone();
                node.basis = Some(slot.state.node_lp.save_basis(basis::WeightRetention::Keep));
                paused_task = Some(node_store::PausedTask::new(
                    slot.state.worker_id,
                    node.id,
                    lb,
                    node.depth,
                    node.generation,
                    node_store::PausedTaskKind::NodeLp,
                ));
                paused_node = Some(node.clone());
            } else {
                // Full-node pivot budget or numerical stop: preserve openness by branching
                // on any unfixed integer variable or pausing back cleanly.
                let fallback =
                    fallback_branch_children(&shared.ctx.problem, &node, &lb, &mut slot.state);
                if fallback.len() == 2 || (!shared.cfg.certified.is_on() && !fallback.is_empty()) {
                    spawned_nodes = fallback;
                    #[cfg(feature = "vipr")]
                    if let Some((_, _, ref mut frag)) = vipr_ctx {
                        record_binary_branch_fragment(frag, node.id, &spawned_nodes)?;
                    }
                    slot.state.pending_telemetry.nodes_processed = slot
                        .state
                        .pending_telemetry
                        .nodes_processed
                        .saturating_add(1);
                    slot.state.pending_telemetry.nodes_branched = slot
                        .state
                        .pending_telemetry
                        .nodes_branched
                        .saturating_add(1);
                } else {
                    node.lower_bound = lb.clone();
                    node.basis = Some(slot.state.node_lp.save_basis(basis::WeightRetention::Keep));
                    paused_task = Some(node_store::PausedTask::new(
                        slot.state.worker_id,
                        node.id,
                        lb,
                        node.depth,
                        node.generation,
                        node_store::PausedTaskKind::NodeLp,
                    ));
                    paused_node = Some(node.clone());
                }
            }
        }
        lp_node::NodeOutcome::Optimal {
            objective_approx,
            safe_bound,
            primals_approx,
            ..
        } => {
            let node_lb = safe_bound
                .map(|b| {
                    shared
                        .ctx
                        .cutoff_config
                        .bound_from_safe(&b)
                        .max(node.lower_bound.clone())
                })
                .unwrap_or_else(|| node.lower_bound.clone());

            let dominated = shared.incumbent_bound.as_ref().is_some_and(|inc| {
                match shared.ctx.cutoff_config.position {
                    level::Position::Earlier => node_lb >= *inc,
                    level::Position::Last => {
                        node_lb > *inc
                            || (node_lb == *inc && shared.ctx.problem.tie().entries().is_empty())
                    }
                }
            });

            if dominated {
                slot.state.pending_telemetry.nodes_processed = slot
                    .state
                    .pending_telemetry
                    .nodes_processed
                    .saturating_add(1);
                slot.state.pending_telemetry.nodes_pruned =
                    slot.state.pending_telemetry.nodes_pruned.saturating_add(1);
                #[cfg(feature = "vipr")]
                if let Some((ref snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                    let _ = vipr::derive_exact_leaf_into_fragment(
                        frag,
                        &shared.ctx.problem,
                        shared.ctx.active_level,
                        snap,
                        frag_bounds,
                        node.id,
                        vipr::CutoffUsage::Allowed,
                    )?;
                }
            } else {
                let cands_opt = {
                    slot.state.node_lp.iterate().map(|iter| {
                        let frac_ppm =
                            compute_fractionality_ppm(&shared.ctx.problem, &primals_approx);
                        slot.state
                            .pending_telemetry
                            .record_fractionality_ppm(frac_ppm);
                        slot.state.branch_scheduler.collect_candidates(
                            &shared.ctx.problem,
                            &iter,
                            &slot.state.trail,
                        )
                    })
                };

                let Some(cands) = cands_opt else {
                    let fallback = fallback_branch_children(
                        &shared.ctx.problem,
                        &node,
                        &node_lb,
                        &mut slot.state,
                    );
                    if fallback.len() == 2
                        || (!shared.cfg.certified.is_on() && !fallback.is_empty())
                    {
                        spawned_nodes = fallback;
                        #[cfg(feature = "vipr")]
                        if let Some((_, _, ref mut frag)) = vipr_ctx {
                            record_binary_branch_fragment(frag, node.id, &spawned_nodes)?;
                        }
                        slot.state.pending_telemetry.nodes_processed = slot
                            .state
                            .pending_telemetry
                            .nodes_processed
                            .saturating_add(1);
                        slot.state.pending_telemetry.nodes_branched = slot
                            .state
                            .pending_telemetry
                            .nodes_branched
                            .saturating_add(1);
                    } else {
                        node.lower_bound = node_lb.clone();
                        paused_task = Some(node_store::PausedTask::new(
                            slot.state.worker_id,
                            node.id,
                            node_lb,
                            node.depth,
                            node.generation,
                            node_store::PausedTaskKind::NodeLp,
                        ));
                        paused_node = Some(node.clone());
                    }
                    slot.state.trail.undo(trail_mark);
                    let _ = slot.state.node_lp.undo(lp_mark);
                    if slot.state.pending_telemetry.nodes_processed > 0 {
                        let path_ops = u64::try_from(node.deltas.len())
                            .unwrap_or(0)
                            .saturating_mul(6);
                        slot.state.clock.record(
                            clock::CounterFamily::Node,
                            clock::NODE_BASE_OPS
                                .saturating_mul(slot.state.pending_telemetry.nodes_processed)
                                .saturating_add(path_ops),
                        );
                    }
                    let mut out = slot.state.flush_epoch_output();
                    out.spawned_nodes = spawned_nodes;
                    out.paused_task = paused_task;
                    if out.paused_task.is_none() {
                        out.completed_nodes.push(node.id);
                    }
                    #[cfg(feature = "vipr")]
                    let vipr_fragment = vipr_ctx.and_then(|(_, _, f)| (!f.is_empty()).then_some(f));
                    return Ok(EpochWorkerResult {
                        output: out,
                        probe_results: Vec::new(),
                        pending_sb: None,
                        heur_delta: slot.heur_delta,
                        dive_outcomes,
                        paused_node,
                        paused_submip: false,
                        #[cfg(feature = "vipr")]
                        vipr_fragment,
                    });
                };

                if cands.is_empty() {
                    let int_vals: Vec<i64> = shared
                        .ctx
                        .problem
                        .columns()
                        .iter()
                        .map(|(col_id, col_def)| {
                            let raw_val = primals_approx.get(col_id.slot()).copied().unwrap_or(0.0);
                            if col_def.integrality() == column::Integrality::Integer {
                                round_clamped_i64(raw_val)
                            } else {
                                0
                            }
                        })
                        .collect();
                    let (inc_opt, lazy_rows, reject_reason) = evaluate_candidate_detailed(
                        shared,
                        candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
                        &mut slot.state.clock,
                        cancel_atomic,
                    );
                    if let Some(inc) = inc_opt {
                        out_incumbent = Some(inc);
                        if !lazy_rows.is_empty() {
                            emitted_cuts
                                .extend(lazy_rows_to_cuts(&lazy_rows, shared.ctx.base_validity));
                        }
                        if lazy_rows.is_empty()
                            && let Some(children) = crate::search::tie_branch_children(
                                &shared.ctx.problem,
                                &slot.state.trail,
                                &node,
                                &node_lb,
                                shared.ctx.cutoff_config.position,
                                shared.incumbent_bound.as_ref(),
                                &mut slot.state.node_allocator,
                            )
                        {
                            spawned_nodes.extend(children);
                            slot.state.pending_telemetry.nodes_processed = slot
                                .state
                                .pending_telemetry
                                .nodes_processed
                                .saturating_add(1);
                            slot.state.pending_telemetry.nodes_branched = slot
                                .state
                                .pending_telemetry
                                .nodes_branched
                                .saturating_add(1);
                        } else {
                            #[cfg(feature = "vipr")]
                            if let Some((ref snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                                if !lazy_rows.is_empty() {
                                    return Err(vipr::ViprError::CutsEnabled.into());
                                }
                                let _ = vipr::derive_exact_leaf_into_fragment(
                                    frag,
                                    &shared.ctx.problem,
                                    shared.ctx.active_level,
                                    snap,
                                    frag_bounds,
                                    node.id,
                                    vipr::CutoffUsage::Disabled,
                                )?;
                            }
                            slot.state.pending_telemetry.nodes_processed = slot
                                .state
                                .pending_telemetry
                                .nodes_processed
                                .saturating_add(1);
                            slot.state.pending_telemetry.nodes_pruned =
                                slot.state.pending_telemetry.nodes_pruned.saturating_add(1);
                        }
                    } else if !lazy_rows.is_empty() {
                        #[cfg(feature = "vipr")]
                        if vipr_ctx.is_some() {
                            return Err(vipr::ViprError::CutsEnabled.into());
                        }
                        emitted_cuts
                            .extend(lazy_rows_to_cuts(&lazy_rows, shared.ctx.base_validity));
                        let child_id = slot.state.node_allocator.next_id();
                        let child_basis =
                            slot.state.node_lp.save_basis(basis::WeightRetention::Keep);
                        spawned_nodes.push(
                            node_store::NodeRecord::new(
                                child_id,
                                node.lower_bound.clone(),
                                node.estimate,
                                node.depth.saturating_add(1),
                                node.generation,
                                node.lineage.clone(),
                                node.deltas.clone(),
                            )
                            .with_basis(Some(child_basis)),
                        );
                        slot.state.pending_telemetry.nodes_processed = slot
                            .state
                            .pending_telemetry
                            .nodes_processed
                            .saturating_add(1);
                    } else if matches!(reject_reason, Some(candidate::RejectionReason::Cancelled)) {
                        node.lower_bound = node_lb.clone();
                        paused_task = Some(node_store::PausedTask::new(
                            slot.state.worker_id,
                            node.id,
                            node_lb,
                            node.depth,
                            node.generation,
                            node_store::PausedTaskKind::NodeLp,
                        ));
                        paused_node = Some(node.clone());
                    } else {
                        #[cfg(feature = "vipr")]
                        if let Some((ref snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                            let _ = vipr::derive_exact_leaf_into_fragment(
                                frag,
                                &shared.ctx.problem,
                                shared.ctx.active_level,
                                snap,
                                frag_bounds,
                                node.id,
                                vipr::CutoffUsage::Allowed,
                            )?;
                        }
                        slot.state.pending_telemetry.nodes_processed = slot
                            .state
                            .pending_telemetry
                            .nodes_processed
                            .saturating_add(1);
                        slot.state.pending_telemetry.nodes_pruned =
                            slot.state.pending_telemetry.nodes_pruned.saturating_add(1);
                    }
                } else {
                    let parent_basis = slot.state.node_lp.save_basis(basis::WeightRetention::Keep);
                    // Optional tree heuristic at fractional node before branching.
                    if let Some(hid) = tree_heur
                        && !shared.cfg.certified.is_on()
                        && let Some(inc) = run_tree_heuristic(
                            slot,
                            hid,
                            shared,
                            &primals_approx,
                            &parent_basis,
                            cutoff,
                            &mut dive_outcomes,
                        )
                    {
                        out_incumbent = Some(inc);
                    }

                    let rel_ppm = local_pseudocosts.reliable_fraction_ppm(
                        &shared.ctx.problem,
                        shared.cfg.branch.reliability.get(),
                    );
                    let sb_ticks = shared
                        .telemetry
                        .phase_raw(telemetry::Phase::StrongBranching);
                    let eff_lp = shared
                        .telemetry
                        .node_lp_raw()
                        .saturating_add(shared.cfg.heur.lp_floor);
                    let budget = slot.state.branch_scheduler.budget_for_depth(
                        &shared.cfg.branch,
                        node.depth,
                        rel_ppm,
                        sb_ticks,
                        eff_lp,
                    );
                    let ordered = slot.state.branch_scheduler.order_candidates(
                        &cands,
                        &local_pseudocosts,
                        shared.cfg.branch.hybrid,
                    );
                    let sb_batch = if allow_shallow_sb || shared.allow_shallow_sb {
                        slot.state.branch_scheduler.prepare_probe_batch(
                            &shared.cfg.branch,
                            &ordered,
                            &local_pseudocosts,
                            node.depth,
                            budget,
                        )
                    } else {
                        Vec::new()
                    };

                    if !sb_batch.is_empty() && shared.tasks.len() > 1 && allow_shallow_sb {
                        // Yield to coordinator for multi-worker parallel strong-branching epoch!
                        node.lower_bound = node_lb.clone();
                        node.basis = Some(parent_basis.clone());
                        paused_task = Some(node_store::PausedTask::new(
                            slot.state.worker_id,
                            node.id,
                            node_lb.clone(),
                            node.depth,
                            node.generation,
                            node_store::PausedTaskKind::StrongBranching,
                        ));
                        paused_node = Some(node.clone());
                        pending_sb = Some(PendingStrongBranch {
                            worker: slot.state.worker_id,
                            node: node.clone(),
                            ordered,
                            batch: sb_batch,
                            parent_basis,
                            parent_obj: objective_approx,
                            dual_bound: node_lb,
                            budget,
                        });
                    } else {
                        let sb_before = slot.state.clock.spent_raw();
                        let branch_req = branch::BranchRequest::new(
                            &shared.cfg.branch,
                            objective_approx,
                            shared.ctx.active_level,
                            &node.lineage,
                            budget,
                        )
                        .with_parent_basis(Some(&parent_basis))
                        .with_cutoff_and_cancel(cutoff, cancel_atomic);
                        let (mut choice, pruned_cand, probes) = if cands.len() <= 1
                            || budget.lookahead == 0
                            || budget.max_probes == 0
                        {
                            (
                                ordered.first().copied().map(|(cand, _)| {
                                    branch::BranchChoice::Branch {
                                        candidate: cand,
                                        down_bound: None,
                                        up_bound: None,
                                    }
                                }),
                                None,
                                0_u64,
                            )
                        } else {
                            slot.state
                                .branch_scheduler
                                .select_branch_counted_with_witness(
                                    &mut slot.state.node_lp,
                                    &cands,
                                    &branch_req,
                                    local_pseudocosts.to_mut(),
                                    &mut slot.state.clock,
                                )
                        };
                        #[cfg(not(feature = "vipr"))]
                        let _ = pruned_cand;
                        if shared.cfg.certified.is_on()
                            && let Some(branch::BranchChoice::Fix(ref fixes)) = choice
                            && fixes.len() > 1
                            && let Some(first_cand) = cands.first().copied()
                        {
                            choice = Some(branch::BranchChoice::Branch {
                                candidate: first_cand,
                                down_bound: None,
                                up_bound: None,
                            });
                        }
                        let sb_spent = slot.state.clock.spent_raw().saturating_sub(sb_before);
                        slot.state
                            .pending_telemetry
                            .record_phase(telemetry::Phase::StrongBranching, sb_spent);
                        slot.state.pending_telemetry.strong_probes = slot
                            .state
                            .pending_telemetry
                            .strong_probes
                            .saturating_add(probes);
                        slot.state.pending_telemetry.nodes_processed = slot
                            .state
                            .pending_telemetry
                            .nodes_processed
                            .saturating_add(1);

                        let choice = tighten_branch_choice(&shared.ctx.cutoff_config, choice);
                        spawn_from_choice(
                            choice,
                            SpawnParent {
                                parent: &node,
                                node_lb,
                                parent_obj: objective_approx,
                                parent_basis,
                            },
                            local_pseudocosts.as_ref(),
                            &mut slot.state,
                            &mut spawned_nodes,
                        );
                        #[cfg(feature = "vipr")]
                        if let Some((ref snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                            record_spawn_fragment(
                                frag,
                                &shared.ctx,
                                snap,
                                frag_bounds,
                                node.id,
                                SpawnViprTarget {
                                    spawned: &spawned_nodes,
                                    pruned_cand,
                                    allocator: &mut slot.state.node_allocator,
                                },
                            )?;
                        }
                    }
                }
            }
        }
        _ => {
            let lb = node.lower_bound.clone();
            let fallback =
                fallback_branch_children(&shared.ctx.problem, &node, &lb, &mut slot.state);
            if fallback.len() == 2 || (!shared.cfg.certified.is_on() && !fallback.is_empty()) {
                spawned_nodes = fallback;
                #[cfg(feature = "vipr")]
                if let Some((_, _, ref mut frag)) = vipr_ctx {
                    record_binary_branch_fragment(frag, node.id, &spawned_nodes)?;
                }
                slot.state.pending_telemetry.nodes_processed = slot
                    .state
                    .pending_telemetry
                    .nodes_processed
                    .saturating_add(1);
                slot.state.pending_telemetry.nodes_branched = slot
                    .state
                    .pending_telemetry
                    .nodes_branched
                    .saturating_add(1);
            } else {
                paused_task = Some(node_store::PausedTask::new(
                    slot.state.worker_id,
                    node.id,
                    lb,
                    node.depth,
                    node.generation,
                    node_store::PausedTaskKind::NodeLp,
                ));
                paused_node = Some(node.clone());
            }
        }
    }

    slot.state.trail.undo(trail_mark);
    let _ = slot.state.node_lp.undo(lp_mark);
    if slot.state.pending_telemetry.nodes_processed > 0 {
        let path_ops = u64::try_from(node.deltas.len())
            .unwrap_or(0)
            .saturating_mul(6);
        let child_ops = u64::try_from(spawned_nodes.len())
            .unwrap_or(0)
            .saturating_mul(4);
        slot.state.clock.record(
            clock::CounterFamily::Node,
            clock::NODE_BASE_OPS
                .saturating_mul(slot.state.pending_telemetry.nodes_processed)
                .saturating_add(path_ops)
                .saturating_add(child_ops),
        );
    }

    let mut out = slot.state.flush_epoch_output();
    out.incumbent = out_incumbent;
    out.spawned_nodes = spawned_nodes;
    out.cuts = emitted_cuts;
    out.paused_task = paused_task;
    if out.paused_task.is_none() {
        out.completed_nodes.push(node.id);
    }
    #[cfg(feature = "vipr")]
    let vipr_fragment = vipr_ctx.and_then(|(_, _, f)| (!f.is_empty()).then_some(f));

    Ok(EpochWorkerResult {
        output: out,
        probe_results: Vec::new(),
        pending_sb,
        heur_delta: slot.heur_delta,
        dive_outcomes,
        paused_node,
        paused_submip: false,
        #[cfg(feature = "vipr")]
        vipr_fragment,
    })
}

/// Parent node context for [`spawn_from_choice`].
#[non_exhaustive]
pub struct SpawnParent<'a> {
    /// Parent search-tree node record.
    pub parent: &'a node_store::NodeRecord,
    /// Exact dual lower bound valid for spawned children.
    pub node_lb: number::Rational,
    /// Parent LP relaxation floating-point objective for pseudocost estimation.
    pub parent_obj: f64,
    /// Saved parent LP basis snapshot for child warm-starting.
    pub parent_basis: basis::BasisSnapshot,
}

impl<'a> SpawnParent<'a> {
    /// Creates a [`SpawnParent`] context from parent search-tree state.
    #[must_use]
    pub const fn new(
        parent: &'a node_store::NodeRecord,
        node_lb: number::Rational,
        parent_obj: f64,
        parent_basis: basis::BasisSnapshot,
    ) -> Self {
        Self {
            parent,
            node_lb,
            parent_obj,
            parent_basis,
        }
    }
}

/// Tightens child exact lower bounds from strong branching onto the level objective offset and
/// integer grid step.
#[must_use]
pub fn tighten_branch_choice(
    cutoff: &state::LevelCutoffConfig,
    choice: Option<branch::BranchChoice>,
) -> Option<branch::BranchChoice> {
    match choice {
        Some(branch::BranchChoice::Branch {
            candidate,
            down_bound,
            up_bound,
        }) => Some(branch::BranchChoice::Branch {
            candidate,
            down_bound: down_bound.map(|b| cutoff.bound_from_safe(&b)),
            up_bound: up_bound.map(|b| cutoff.bound_from_safe(&b)),
        }),
        other => other,
    }
}

/// Converts a [`branch::BranchChoice`] into child [`node_store::NodeRecord`]s and global fixings.
pub fn spawn_from_choice(
    choice: Option<branch::BranchChoice>,
    parent_ctx: SpawnParent<'_>,
    pseudocosts: &branch::PseudocostTable,
    worker: &mut state::WorkerState,
    spawned: &mut Vec<node_store::NodeRecord>,
) {
    let SpawnParent {
        parent,
        node_lb,
        parent_obj,
        parent_basis,
    } = parent_ctx;
    match choice {
        None | Some(branch::BranchChoice::Prune) => {
            worker.pending_telemetry.nodes_pruned =
                worker.pending_telemetry.nodes_pruned.saturating_add(1);
        }
        Some(branch::BranchChoice::Fix(fixes)) => {
            let mut deltas = parent.deltas.clone();
            for f in fixes {
                deltas.push(node_store::NodeBoundDelta::new(f.column, f.side, f.value));
            }
            let child_id = worker.node_allocator.next_id();
            let child_lineage = parent
                .lineage
                .child(child_id.to_space_node_id(u32::from(parent.generation)));
            let child = node_store::NodeRecord::new(
                child_id,
                node_lb,
                parent_obj,
                parent.depth.saturating_add(1),
                parent.generation,
                child_lineage,
                deltas,
            )
            .with_basis(Some(parent_basis));
            worker.pending_telemetry.nodes_branched =
                worker.pending_telemetry.nodes_branched.saturating_add(1);
            spawned.push(child);
        }
        Some(branch::BranchChoice::Branch {
            candidate,
            down_bound,
            up_bound,
        }) => {
            let next_depth = parent.depth.saturating_add(1);
            let down_lb = down_bound
                .map(|b| b.max(node_lb.clone()))
                .unwrap_or_else(|| node_lb.clone());
            let mut down_deltas = parent.deltas.clone();
            down_deltas.push(node_store::NodeBoundDelta::new(
                candidate.column,
                domain::Side::Upper,
                candidate.below,
            ));
            let down_id = worker.node_allocator.next_id();
            let down_lineage = parent
                .lineage
                .child(down_id.to_space_node_id(u32::from(parent.generation)));
            let est_down = parent_obj
                + pseudocosts.estimate(
                    candidate.column,
                    branch::BranchDirection::Down,
                    candidate.dist_down,
                );
            spawned.push(
                node_store::NodeRecord::new(
                    down_id,
                    down_lb,
                    est_down,
                    next_depth,
                    parent.generation,
                    down_lineage,
                    down_deltas,
                )
                .with_basis(Some(parent_basis.clone())),
            );

            if let Some(up_val) = candidate.below.checked_add(1) {
                let up_lb = up_bound
                    .map(|b| b.max(node_lb.clone()))
                    .unwrap_or_else(|| node_lb);
                let mut up_deltas = parent.deltas.clone();
                up_deltas.push(node_store::NodeBoundDelta::new(
                    candidate.column,
                    domain::Side::Lower,
                    up_val,
                ));
                let up_id = worker.node_allocator.next_id();
                let up_lineage = parent
                    .lineage
                    .child(up_id.to_space_node_id(u32::from(parent.generation)));
                let est_up = parent_obj
                    + pseudocosts.estimate(
                        candidate.column,
                        branch::BranchDirection::Up,
                        candidate.dist_up,
                    );
                spawned.push(
                    node_store::NodeRecord::new(
                        up_id,
                        up_lb,
                        est_up,
                        next_depth,
                        parent.generation,
                        up_lineage,
                        up_deltas,
                    )
                    .with_basis(Some(parent_basis)),
                );
            }
            worker.pending_telemetry.nodes_branched =
                worker.pending_telemetry.nodes_branched.saturating_add(1);
        }
    }
}

fn sync_worker_cuts(
    slot: &mut WorkerSlot,
    shared: &EpochSharedInput,
    lineage: &space_node::Lineage,
) -> Result<(), executive::ExecutiveError> {
    if !slot.local_cut_refs.is_empty() {
        let local_refs: Vec<row_origin::RowRef> = slot.local_cut_refs.iter().copied().collect();
        let _ = slot.state.node_lp.forget_deactivated_cuts(&local_refs);
        slot.local_cut_refs.clear();
    }
    if shared.cuts_rev != 0 && slot.synced_cuts_rev == shared.cuts_rev {
        return Ok(());
    }

    let mut to_deactivate = Vec::new();
    for ac in slot.state.node_lp.active_cuts_list() {
        let keep = !slot.local_cut_refs.contains(&ac.row_ref)
            && ac.validity.reach().holds_at(shared.ctx.active_level)
            && ac.validity.holds_along(lineage);
        if !keep {
            to_deactivate.push(ac.row_ref);
        }
    }
    if !to_deactivate.is_empty() {
        let _ = slot.state.node_lp.deactivate_cuts(&to_deactivate);
    }

    let mut to_reactivate = Vec::new();
    for (rref, cut) in shared.shared_cuts.iter() {
        if !cut.validity().reach().holds_at(shared.ctx.active_level)
            || !cut.validity().holds_along(lineage)
        {
            continue;
        }
        match slot.state.node_lp.is_cut_deactivated(*rref) {
            Some(true) => to_reactivate.push(*rref),
            Some(false) => {}
            None => {
                let _ =
                    slot.state
                        .node_lp
                        .append_cut(cut.terms(), cut.upper(), cut.validity(), *rref);
            }
        }
    }
    if !to_reactivate.is_empty() {
        let _ = slot.state.node_lp.reactivate_cuts(&to_reactivate);
    }
    slot.synced_cuts_rev = shared.cuts_rev;

    Ok(())
}

fn evaluate_heuristic_candidate(
    slot: &mut WorkerSlot,
    shared: &EpochSharedInput,
    phase: telemetry::Phase,
    cand: candidate::CandidatePoint,
    cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
) -> (Option<state::IncumbentState>, u64) {
    let single_rem = if shared.tasks.len() == 1 {
        shared
            .single_work_remaining
            .map(|r| r.saturating_sub(slot.state.clock.unflushed_raw()))
    } else {
        None
    };
    let eval_cap = shared
        .telemetry
        .node_lp_raw()
        .saturating_mul(4)
        .clamp(1_048_576, 4_194_304)
        .min(single_rem.unwrap_or(u64::MAX));
    let piv_lim = lp_solver::PivotLimit::new(shared.cfg.lp.max_node_pivots.get().min(32_768));
    let mut frame = slot.state.clock.push_frame(eval_cap);
    let (inc, _, _) = evaluate_candidate_with_limit(
        shared,
        cand,
        Some(piv_lim),
        frame.clock_mut(),
        cancel_atomic,
    );
    let eval_spent = frame.finish();
    slot.state
        .pending_telemetry
        .record_heur_lp(phase, eval_spent);

    (inc, eval_spent)
}

fn finish_lp_free_tree_heuristic(
    slot: &mut WorkerSlot,
    shared: &EpochSharedInput,
    hid: manager::HeuristicId,
    (out, spent, lp_raw): (lp_free::LpFreeOutcome, u64, u64),
    cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
) -> Option<state::IncumbentState> {
    slot.state
        .pending_telemetry
        .record_phase(telemetry::Phase::TreeHeuristics, spent);
    let mut eval_spent = 0_u64;
    let mut found = None;
    if let lp_free::LpFreeOutcome::Candidate(cand) = out {
        let (inc, ev) = evaluate_heuristic_candidate(
            slot,
            shared,
            telemetry::Phase::TreeHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    let h_out = if found.is_some() {
        manager::HeuristicOutcome::FoundIncumbent
    } else {
        manager::HeuristicOutcome::NoProgress
    };
    if let Some(dst) = slot.heur_delta.ledgers.get_mut(hid.index()) {
        dst.record(spent.saturating_add(eval_spent), lp_raw, h_out);
    }

    found
}

fn run_tree_heuristic(
    slot: &mut WorkerSlot,
    hid: manager::HeuristicId,
    shared: &EpochSharedInput,
    relaxed: &[f64],
    parent_basis: &basis::BasisSnapshot,
    cutoff: Option<i64>,
    dive_outcomes: &mut Vec<(diving::DiveStrategy, u64, bool)>,
) -> Option<state::IncumbentState> {
    let cancel_atomic = shared.cancel.as_ref().map(clock::CancelToken::as_atomic);
    let bounds = slot.state.trail.all_bounds().to_vec();
    let lp_raw = shared.telemetry.node_lp_raw();
    let budget = shared.heur_mgr.budget_cap(
        hid,
        &shared.telemetry,
        shared.cfg.work.grain.get(),
        &shared.cfg.heur,
    );

    let mut found = None;
    match hid {
        manager::HeuristicId::Rounding => {
            let rreq = lp_free::RoundingRequest::new(
                &shared.ctx.problem,
                &shared.ctx.structure,
                shared.ctx.active_level,
                &bounds,
                relaxed,
            )
            .with_cancel(cancel_atomic);
            let mut frame = slot.state.clock.push_frame(budget);
            let out = lp_free::Rounding::new().run(&rreq, &mut frame);
            let spent = frame.finish();
            found = finish_lp_free_tree_heuristic(
                slot,
                shared,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            );
        }
        manager::HeuristicId::ShiftPropagate => {
            let sreq = lp_free::ShiftRequest::new(
                &shared.ctx.problem,
                &shared.ctx.structure,
                shared.ctx.active_level,
                &bounds,
                relaxed,
                shared.cfg.dive.rapid_starts,
            )
            .with_cancel(cancel_atomic);
            let mut frame = slot.state.clock.push_frame(budget.min(65_536));
            let out = lp_free::ShiftPropagate::new().run(&sreq, &mut frame);
            let spent = frame.finish();
            found = finish_lp_free_tree_heuristic(
                slot,
                shared,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            );
        }
        manager::HeuristicId::Diving => {
            let strategy = shared.dive_strategy;
            let dreq = diving::DiveRequest::new(
                &shared.ctx.problem,
                &shared.ctx.structure,
                shared.ctx.active_level,
                strategy,
                &bounds,
                &shared.cfg.dive,
            )
            .with_guidance(
                shared.root_primals.as_deref().map(Vec::as_slice),
                shared.incumbent_values.as_deref().map(Vec::as_slice),
                Some(&shared.pseudocosts),
            )
            .with_cutoff_and_cancel(cutoff, cancel_atomic);
            let dive_budget = budget.max(
                shared
                    .cfg
                    .dive
                    .budget
                    .saturating_mul(shared.cfg.dive.grains),
            );
            let mut frame = slot.state.clock.push_frame(dive_budget);
            let out = diving::DivingDriver::new().run(
                &dreq,
                &mut slot.state.node_lp,
                Some(parent_basis),
                &mut frame,
            );
            let spent = frame.finish();
            slot.state
                .pending_telemetry
                .record_heur_lp(telemetry::Phase::TreeHeuristics, spent);
            let mut ok = false;
            let mut eval_spent = 0_u64;
            if let diving::DiveOutcome::Candidate(cand) = out {
                let (inc, ev) = evaluate_heuristic_candidate(
                    slot,
                    shared,
                    telemetry::Phase::TreeHeuristics,
                    cand,
                    cancel_atomic,
                );
                found = inc;
                eval_spent = ev;
                ok = found.is_some();
            }
            let total_spent = spent.saturating_add(eval_spent);
            let h_out = if ok {
                manager::HeuristicOutcome::FoundIncumbent
            } else {
                manager::HeuristicOutcome::NoProgress
            };
            if let Some(dst) = slot.heur_delta.ledgers.get_mut(hid.index()) {
                dst.record(total_spent, lp_raw, h_out);
            }
            dive_outcomes.push((strategy, total_spent, ok));
        }
        manager::HeuristicId::CutoffJump => {
            let inc_vals = shared.incumbent_values.as_deref()?;
            let seed: Vec<i64> = bounds
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    inc_vals
                        .get(i)
                        .copied()
                        .unwrap_or(b.lower())
                        .clamp(b.lower(), b.upper())
                })
                .collect();
            let jcfg = lp_free::JumpConfig::default();
            let mut jreq = lp_free::JumpRequest::new(
                &shared.ctx.problem,
                shared.ctx.active_level,
                &bounds,
                &seed,
                jcfg,
            )
            .with_cancel(cancel_atomic);
            if let Some(c) = cutoff {
                jreq = jreq.with_cutoff(i128::from(c));
            }
            let mut frame = slot.state.clock.push_frame(budget);
            let out = lp_free::CutoffJump::new().run(&jreq, &mut slot.state.rng, &mut frame);
            let spent = frame.finish();
            found = finish_lp_free_tree_heuristic(
                slot,
                shared,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            );
        }
        manager::HeuristicId::FeasibilityJump => {
            let seed: Vec<i64> = bounds
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let rv = relaxed.get(i).copied().unwrap_or(0.0);
                    round_clamped_i64(rv).clamp(b.lower(), b.upper())
                })
                .collect();
            let nnz: u64 = shared
                .ctx
                .problem
                .rows()
                .iter()
                .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(0))
                .sum::<u64>()
                .max(1);
            let jcfg = lp_free::JumpConfig {
                idle_limit: nnz.saturating_mul(32).clamp(131_072, 1_048_576),
                sample: 25,
                ..lp_free::JumpConfig::default()
            };
            let jreq = lp_free::JumpRequest::new(
                &shared.ctx.problem,
                shared.ctx.active_level,
                &bounds,
                &seed,
                jcfg,
            )
            .with_cancel(cancel_atomic);
            let jump_cap = budget
                .max(shared.cfg.work.grain.get().saturating_mul(64))
                .min(1_048_576);
            let mut frame = slot.state.clock.push_frame(jump_cap);
            let out = lp_free::FeasibilityJump::new().run(&jreq, &mut slot.state.rng, &mut frame);
            let spent = frame.finish();
            found = finish_lp_free_tree_heuristic(
                slot,
                shared,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            );
        }
        manager::HeuristicId::Breakout => {
            let seed: Vec<i64> = bounds
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let rv = relaxed.get(i).copied().unwrap_or(0.0);
                    round_clamped_i64(rv).clamp(b.lower(), b.upper())
                })
                .collect();
            let breq = lp_free::BreakoutRequest::new(
                &shared.ctx.problem,
                shared.ctx.active_level,
                &bounds,
                &seed,
            )
            .with_cancel(cancel_atomic);
            let mut frame = slot.state.clock.push_frame(budget);
            let out = lp_free::Breakout::new().run(&breq, &mut slot.state.rng, &mut frame);
            let spent = frame.finish();
            found = finish_lp_free_tree_heuristic(
                slot,
                shared,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            );
        }
        _ => {}
    }

    found
}

fn evaluate_candidate_detailed(
    shared: &EpochSharedInput,
    cand: candidate::CandidatePoint,
    work_clock: &mut clock::WorkClock,
    cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
) -> (
    Option<state::IncumbentState>,
    Vec<(lazy::Id, row::Row)>,
    Option<candidate::RejectionReason>,
) {
    evaluate_candidate_with_limit(shared, cand, None, work_clock, cancel_atomic)
}

/// Evaluates a candidate with an optional completion simplex pivot limit.
pub fn evaluate_candidate_with_limit(
    shared: &EpochSharedInput,
    cand: candidate::CandidatePoint,
    pivot_limit: Option<lp_solver::PivotLimit>,
    work_clock: &mut clock::WorkClock,
    cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
) -> (
    Option<state::IncumbentState>,
    Vec<(lazy::Id, row::Row)>,
    Option<candidate::RejectionReason>,
) {
    let mut eval_ctx = candidate::EvaluationContext::new(
        &shared.ctx.original_problem,
        &shared.ctx.postsolve,
        shared.ctx.active_level,
    )
    .with_held(&shared.ctx.held_limits)
    .with_cancel(cancel_atomic);
    eval_ctx.pivot_limit = pivot_limit;
    if let (Some(rm), Some(rs)) = (&shared.ctx.raw_model, &shared.ctx.rescale) {
        eval_ctx = eval_ctx.with_raw(rm, rs);
    }
    if let Some(inc) = &shared.incumbent_bound {
        eval_ctx = eval_ctx.with_cutoff(inc.clone(), candidate::CutoffRule::AtMost);
    }
    match candidate::CandidateEvaluator::new().evaluate(&eval_ctx, cand, work_clock) {
        candidate::EvaluationOutcome::Accepted {
            candidate: acc,
            separated_lazy_rows,
        } => (
            Some(state::IncumbentState::from_accepted(
                &shared.ctx.original_problem,
                acc,
            )),
            separated_lazy_rows,
            None,
        ),
        candidate::EvaluationOutcome::Rejected {
            reason,
            violated_lazy_rows,
        } => (None, violated_lazy_rows, Some(reason)),
    }
}

/// Evaluates a candidate through [`candidate::CandidateEvaluator`] and returns both any
/// accepted [`state::IncumbentState`] and any globally valid lazy rows separated during evaluation.
pub fn evaluate_candidate_with_lazy(
    shared: &EpochSharedInput,
    cand: candidate::CandidatePoint,
    work_clock: &mut clock::WorkClock,
    cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
) -> (Option<state::IncumbentState>, Vec<(lazy::Id, row::Row)>) {
    let (inc, rows, _) = evaluate_candidate_detailed(shared, cand, work_clock, cancel_atomic);
    (inc, rows)
}

/// Evaluates a candidate through [`candidate::CandidateEvaluator`] and builds [`state::IncumbentState`]
/// if valid and improving over `shared.incumbent_bound`.
pub fn evaluate_candidate(
    shared: &EpochSharedInput,
    cand: candidate::CandidatePoint,
    work_clock: &mut clock::WorkClock,
    cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
) -> Option<state::IncumbentState> {
    evaluate_candidate_with_lazy(shared, cand, work_clock, cancel_atomic).0
}

/// Converts separated globally valid lazy rows into canonical [`cut::Cut`] entries.
#[must_use]
pub fn lazy_rows_to_cuts(rows: &[(lazy::Id, row::Row)], base: validity::Validity) -> Vec<cut::Cut> {
    let mut out = Vec::new();
    let proof = cut::CutProof::combined(
        base,
        cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
    );
    for (_, r) in rows {
        let mut sorted: Vec<(column::Id, i64)> = Vec::with_capacity(r.terms().len());
        for &(col, coeff) in r.terms() {
            if coeff == 0 {
                continue;
            }
            if let Some(last) = sorted.last_mut()
                && last.0 == col
            {
                last.1 = last.1.saturating_add(coeff);
            } else {
                sorted.push((col, coeff));
            }
        }
        sorted.sort_by_key(|(c, _)| *c);
        sorted.dedup_by(|(c1, k1), (c2, k2)| {
            if c1 == c2 {
                *k2 = k2.saturating_add(*k1);
                true
            } else {
                false
            }
        });
        sorted.retain(|&(_, coeff)| coeff != 0);
        if sorted.is_empty() {
            continue;
        }
        let (lo, hi) = r.domain_range().bounds();
        if let Some(u) = hi
            && let Ok(c) = cut::Cut::new(sorted.clone(), u, cut::SeparatorSlot::Mir, proof.clone())
        {
            out.push(c);
        }
        if let Some(l) = lo
            && let Some(neg_l) = l.checked_neg()
        {
            let neg_terms: Option<Vec<(column::Id, i64)>> = sorted
                .iter()
                .map(|&(col, coeff)| coeff.checked_neg().map(|nc| (col, nc)))
                .collect();
            if let Some(nt) = neg_terms
                && let Ok(c) = cut::Cut::new(nt, neg_l, cut::SeparatorSlot::Mir, proof.clone())
            {
                out.push(c);
            }
        }
    }
    out
}

fn empty_result(
    worker: &mut state::WorkerState,
    heur_delta: manager::HeuristicDelta,
) -> EpochWorkerResult {
    EpochWorkerResult {
        output: worker.flush_epoch_output(),
        probe_results: Vec::new(),
        pending_sb: None,
        heur_delta,
        dive_outcomes: Vec::new(),
        paused_node: None,
        paused_submip: false,
        #[cfg(feature = "vipr")]
        vipr_fragment: None,
    }
}

#[cfg(feature = "vipr")]
fn record_binary_branch_fragment(
    frag: &mut stitch::WorkerProofFragment,
    parent_id: node_store::NodeId,
    spawned: &[node_store::NodeRecord],
) -> Result<(), executive::ExecutiveError> {
    let (Some(c0), Some(c1)) = (spawned.first(), spawned.get(1)) else {
        return Err(vipr::ViprError::UnknownReference.into());
    };
    let Some(last_delta) = c0.deltas.last() else {
        return Err(vipr::ViprError::UnknownReference.into());
    };
    let below = match last_delta.side {
        domain::Side::Upper => last_delta.value,
        domain::Side::Lower => last_delta
            .value
            .checked_sub(1)
            .ok_or(vipr::ViprError::CapacityOverflow)?,
    };
    let (down_id, up_id) = match last_delta.side {
        domain::Side::Upper => (c0.id, c1.id),
        domain::Side::Lower => (c1.id, c0.id),
    };
    let _ = frag.record_branch(parent_id, last_delta.column, below, down_id, up_id)?;

    Ok(())
}

#[cfg(feature = "vipr")]
struct SpawnViprTarget<'a> {
    spawned: &'a [node_store::NodeRecord],
    pruned_cand: Option<branch::BranchCandidate>,
    allocator: &'a mut node_store::WorkerNodeAllocator,
}

#[cfg(feature = "vipr")]
fn record_spawn_fragment(
    frag: &mut stitch::WorkerProofFragment,
    ctx: &state::LevelContext,
    snap: &stitch::ViprEpochSnapshot,
    parent_bounds: &stitch::FragmentActiveBounds,
    parent_id: node_store::NodeId,
    target: SpawnViprTarget<'_>,
) -> Result<(), executive::ExecutiveError> {
    let SpawnViprTarget {
        spawned,
        pruned_cand,
        allocator,
    } = target;
    if spawned.len() == 2 {
        return record_binary_branch_fragment(frag, parent_id, spawned);
    }
    if spawned.len() == 1
        && let Some(c0) = spawned.first()
        && let Some(last_delta) = c0.deltas.last()
    {
        let closed_id = allocator.next_id();
        let below = match last_delta.side {
            domain::Side::Upper => last_delta.value,
            domain::Side::Lower => last_delta
                .value
                .checked_sub(1)
                .ok_or(vipr::ViprError::CapacityOverflow)?,
        };
        let (down_id, up_id) = match last_delta.side {
            domain::Side::Upper => (c0.id, closed_id),
            domain::Side::Lower => (closed_id, c0.id),
        };
        let (down_bounds, up_bounds) = frag.record_branch_with_bounds(
            parent_id,
            last_delta.column,
            below,
            down_id,
            up_id,
            parent_bounds,
        )?;
        let closed_bounds = if closed_id == down_id {
            &down_bounds
        } else {
            &up_bounds
        };
        let _ = vipr::derive_exact_leaf_into_fragment(
            frag,
            &ctx.problem,
            ctx.active_level,
            snap,
            closed_bounds,
            closed_id,
            vipr::CutoffUsage::Allowed,
        )?;
        return Ok(());
    }
    if spawned.is_empty()
        && let Some(cand) = pruned_cand
    {
        let down_id = allocator.next_id();
        let up_id = allocator.next_id();
        let (down_bounds, up_bounds) = frag.record_branch_with_bounds(
            parent_id,
            cand.column,
            cand.below,
            down_id,
            up_id,
            parent_bounds,
        )?;
        let _ = vipr::derive_exact_leaf_into_fragment(
            frag,
            &ctx.problem,
            ctx.active_level,
            snap,
            &down_bounds,
            down_id,
            vipr::CutoffUsage::Allowed,
        )?;
        let _ = vipr::derive_exact_leaf_into_fragment(
            frag,
            &ctx.problem,
            ctx.active_level,
            snap,
            &up_bounds,
            up_id,
            vipr::CutoffUsage::Allowed,
        )?;
        return Ok(());
    }

    let _ = vipr::derive_exact_leaf_into_fragment(
        frag,
        &ctx.problem,
        ctx.active_level,
        snap,
        parent_bounds,
        parent_id,
        vipr::CutoffUsage::Allowed,
    )?;

    Ok(())
}

fn default_bounds(problem: &problem::MipProblem) -> Vec<domain::Bounds> {
    problem
        .columns()
        .iter()
        .map(|(_, col)| {
            let lo = match col.lower() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            let hi = match col.upper() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            domain::Bounds::steered(lo, hi).unwrap_or(domain::Bounds::ZERO)
        })
        .collect()
}

fn node_validity(shared: &EpochSharedInput, node: &node_store::NodeRecord) -> validity::Validity {
    let local = node
        .lineage
        .node()
        .map_or(shared.ctx.base_validity, validity::Validity::below);
    shared
        .ctx
        .base_validity
        .join_along(local, &node.lineage)
        .unwrap_or(shared.ctx.base_validity)
}

fn compute_fractionality_ppm(problem: &problem::MipProblem, primals: &[f64]) -> u64 {
    let mut total = 0_u64;
    let mut frac = 0_u64;
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        total = total.saturating_add(1);
        let val = primals.get(col_id.slot()).copied().unwrap_or(0.0);
        if val.is_finite() && (val - val.round()).abs() > 1e-6 {
            frac = frac.saturating_add(1);
        }
    }
    if total == 0 {
        return 0;
    }

    frac.saturating_mul(telemetry::PPM_SCALE) / total
}

fn fallback_branch_children(
    problem: &problem::MipProblem,
    node: &node_store::NodeRecord,
    node_lb: &number::Rational,
    worker: &mut state::WorkerState,
) -> Vec<node_store::NodeRecord> {
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(b) = worker.trail.bounds(col_id) else {
            continue;
        };
        if b.is_fixed() {
            continue;
        }
        let sum = i128::from(b.lower()).saturating_add(i128::from(b.upper()));
        let mid_i128 = sum.div_euclid(2);
        let below = i64::try_from(mid_i128)
            .unwrap_or(b.lower())
            .clamp(b.lower(), b.upper().saturating_sub(1));
        let next_depth = node.depth.saturating_add(1);
        let mut children = Vec::with_capacity(2);

        let mut down_deltas = node.deltas.clone();
        down_deltas.push(node_store::NodeBoundDelta::new(
            col_id,
            domain::Side::Upper,
            below,
        ));
        let down_id = worker.node_allocator.next_id();
        let down_lin = node
            .lineage
            .child(down_id.to_space_node_id(u32::from(node.generation)));
        children.push(node_store::NodeRecord::new(
            down_id,
            node_lb.clone(),
            node.estimate,
            next_depth,
            node.generation,
            down_lin,
            down_deltas,
        ));

        if let Some(up_val) = below.checked_add(1) {
            let mut up_deltas = node.deltas.clone();
            up_deltas.push(node_store::NodeBoundDelta::new(
                col_id,
                domain::Side::Lower,
                up_val,
            ));
            let up_id = worker.node_allocator.next_id();
            let up_lin = node
                .lineage
                .child(up_id.to_space_node_id(u32::from(node.generation)));
            children.push(node_store::NodeRecord::new(
                up_id,
                node_lb.clone(),
                node.estimate,
                next_depth,
                node.generation,
                up_lin,
                up_deltas,
            ));
        }

        return children;
    }

    Vec::new()
}

fn round_clamped_i64(val: f64) -> i64 {
    if !val.is_finite() {
        return 0;
    }
    val.round().to_i64().unwrap_or_else(|| {
        if val.is_sign_negative() {
            i64::MIN
        } else {
            i64::MAX
        }
    })
}

const fn submip_kind_to_heur_id(kind: submip::SubMipKind) -> manager::HeuristicId {
    match kind {
        submip::SubMipKind::Rins => manager::HeuristicId::Rins,
        submip::SubMipKind::Rens | submip::SubMipKind::Fixing => manager::HeuristicId::Rens,
        submip::SubMipKind::LocalBranching => manager::HeuristicId::LocalBranching,
        submip::SubMipKind::Proximity => manager::HeuristicId::Proximity,
    }
}
