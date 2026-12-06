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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use num_traits::ToPrimitive as _;

use milp_core::model::column;
use milp_core::space::node as space_node;
use milp_core::{clock, domain, exec, invariant, row_origin};
use milp_cuts::{cut, pool, scheduler};
use milp_exact::number;
use milp_lp::{basis, solver as lp_solver};

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{self, branch, candidate, conflict, state, store};
use crate::primal::{self, dive, jump, pump, rounding, submip};
use crate::schedule::{self, heuristics};
use crate::solve;

#[cfg(feature = "vipr")]
use crate::vipr::{self, stitch};

/// Per-worker cut synchronization bookkeeping paired inside [`WorkerSlot`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct WorkerCutSync {
    /// `RowRef`s minted locally during tree cut rounds not yet in the global cut pool.
    pub local_cut_refs: BTreeSet<row_origin::RowRef>,
    /// Last synchronized [`EpochCutSnapshot::cuts_rev`] applied to `node_lp`.
    pub synced_cuts_rev: u64,
}

/// Persistent worker slot holding lock-free search state, cut tracking, sub-MIP session, and
/// per-epoch heuristic ledger deltas.
#[non_exhaustive]
pub struct WorkerSlot {
    /// Lock-free worker search state (`WorkerRuntime`, `WorkerRelaxation`, `WorkerPolicies`, `WorkerPendingDeltas`).
    pub state: state::WorkerState,
    /// Local cut references and synchronized global cut revision.
    pub cuts: WorkerCutSync,
    /// Active chunked sub-MIP session carried across epochs on this worker, if any.
    pub submip_session: Option<submip::SubMipSession>,
    /// Per-epoch heuristic ledger delta reset at each task start.
    pub heur_delta: heuristics::HeuristicDelta,
}

impl WorkerSlot {
    /// Creates a new [`WorkerSlot`] wrapping `worker_state`.
    #[must_use]
    pub fn new(worker_state: state::WorkerState) -> Self {
        let wid = worker_state.runtime.worker_id;

        Self {
            state: worker_state,
            cuts: WorkerCutSync::default(),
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
    pub pseudocosts: Arc<branch::PseudocostTable>,
    /// Global 1-UIP learned conflict clause database.
    pub conflict_clauses: Arc<conflict::ConflictClauseStore>,
    /// Valid global bound fixings.
    pub global_fixings: Arc<Vec<state::GlobalFixing>>,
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

/// Worker task list and branching/cut directives dispatched for one epoch inside [`EpochInput`].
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

/// Non-metric worker outputs collected alongside [`state::WorkerEpochOutput`].
#[non_exhaustive]
#[derive(Default)]
pub struct WorkerSideOutputs {
    /// Strong-branching probe results if this epoch ran `StrongBranchProbe`.
    pub probe_results: Vec<branch::ProbeBatchResult>,
    /// Deferred shallow strong-branching request if triggered by `ProcessNode`.
    pub pending_sb: Option<schedule::PendingStrongBranch>,
    /// Updated paused node record when yielding mid-epoch.
    pub paused_node: Option<store::NodeRecord>,
    /// Whether a `SubMipChunk` yielded and remains paused on this worker for next epoch.
    pub paused_submip: bool,
}

/// Heuristic execution ledger and diving arm feedback emitted by a worker.
#[non_exhaustive]
pub struct WorkerHeurResults {
    /// Heuristic execution ledger delta for this epoch.
    pub heur_delta: heuristics::HeuristicDelta,
    /// Diving arm outcomes `(strategy, elapsed_raw, succeeded)` for bandit updating.
    pub dive_outcomes: Vec<(dive::DiveStrategy, u64, bool)>,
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
    /// Builds a [`BarrierRunner`] and initializes all [`WorkerSlot`] instances for `ctx` and
    /// `cfg`.
    pub fn new(
        effective_execution: exec::Execution,
        solve_id: exec::SolveId,
        ctx: &Arc<state::LevelContext>,
        generation: u16,
        cfg: &config::EngineConfig,
    ) -> Result<Self, solve::SolveError> {
        let num_workers = effective_execution.workers().as_usize();
        let slots = build_worker_slots(ctx, num_workers, generation, cfg)?;

        Ok(Self {
            effective_execution,
            solve_id,
            slots,
        })
    }

    /// Rebuilds all worker slots after a full root-restart formulation replacement.
    pub fn rebuild_slots(
        &mut self,
        ctx: &Arc<state::LevelContext>,
        generation: u16,
        cfg: &config::EngineConfig,
    ) -> Result<(), solve::SolveError> {
        let num_workers = self.num_workers();
        self.slots = build_worker_slots(ctx, num_workers, generation, cfg)?;

        Ok(())
    }

    /// Returns logical worker count (`>= 1`).
    #[must_use]
    pub fn num_workers(&self) -> usize {
        self.effective_execution.workers().as_usize()
    }

    /// Returns per-worker booleans indicating whether each worker holds a paused sub-MIP session.
    #[must_use]
    pub fn paused_submip_flags(&self) -> Vec<bool> {
        self.slots
            .iter()
            .map(|slot_arc| {
                slot_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .submip_session
                    .is_some()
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
        if self.effective_execution.workers().get() == 1 {
            let res = execute_worker_task(clock::WorkerId::MAIN, &input, &self.slots)?;
            return Ok(vec![res]);
        }

        let slots_arc = Arc::new(self.slots.clone());
        let input_clone = Arc::clone(&input);
        let slots_clone = Arc::clone(&slots_arc);
        let cancel_ref = input.env.runtime.cancel.as_ref();
        let raw_results =
            self.effective_execution
                .execute_epoch(self.solve_id, cancel_ref, move |wid| {
                    execute_worker_task(wid, &input_clone, &slots_clone)
                });

        match raw_results {
            Ok(vec_res) => vec_res.into_iter().collect(),
            Err(exec::ExecError::Cancelled { .. }) => Ok(Vec::new()),
            Err(other) => Err(solve::SolveError::Exec(other)),
        }
    }
}

/// Executes `worker_id`'s assigned task inside `slots[worker_id.index()]`.
pub fn execute_worker_task(
    worker_id: clock::WorkerId,
    input: &EpochInput,
    slots: &[Arc<Mutex<WorkerSlot>>],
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

    run_task_on_slot(&mut slot, task, input)
}

fn build_worker_slots(
    ctx: &Arc<state::LevelContext>,
    num_workers: usize,
    generation: u16,
    cfg: &config::EngineConfig,
) -> Result<Vec<Arc<Mutex<WorkerSlot>>>, solve::SolveError> {
    let mut slots = Vec::with_capacity(num_workers);
    for w in 0..num_workers {
        let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
        let ws = state::WorkerState::new(ctx, wid, generation, cfg)?;
        slots.push(Arc::new(Mutex::new(WorkerSlot::new(ws))));
    }

    Ok(slots)
}

fn run_task_on_slot(
    slot: &mut WorkerSlot,
    task: schedule::EpochTask,
    input: &EpochInput,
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
        } => run_strong_branch_probe_task(slot, input, context, candidates, budget),
        schedule::EpochTask::RootHeuristic { role, context } => {
            run_root_heuristic_task(slot, input, role, context)
        }
        schedule::EpochTask::SubMipChunk { spec, cutoff } => {
            run_submip_chunk_task(slot, input, spec, cutoff)
        }
        schedule::EpochTask::ProcessNode { node, options } => {
            process_node_in_epoch(slot, node, options, input)
        }
    }
}

fn run_strong_branch_probe_task(
    slot: &mut WorkerSlot,
    input: &EpochInput,
    context: schedule::ProbeTaskContext,
    candidates: Vec<branch::BranchCandidate>,
    budget: branch::BranchBudget,
) -> Result<WorkerEpochResult, solve::SolveError> {
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    sync_worker_cuts(slot, input, &context.lineage)?;
    let lp_mark = slot.state.relaxation.node_lp.mark();
    slot.state
        .relaxation
        .node_lp
        .set_lineage(context.lineage.clone());
    let mut tighten_ok = true;
    for delta in &context.deltas {
        if matches!(
            slot.state
                .relaxation
                .node_lp
                .tighten(delta.column, delta.side, delta.value),
            Err(_) | Ok(lp_solver::Tightened::Empty)
        ) {
            tighten_ok = false;
            break;
        }
    }
    let _ = slot
        .state
        .relaxation
        .node_lp
        .load_basis(&context.parent_basis);
    let cutoff = input
        .snapshot
        .state
        .incumbent_bound
        .as_ref()
        .and_then(|inc| input.env.ctx.objective.cutoff_config.safe_lp_cutoff(inc));

    let mut results = Vec::with_capacity(candidates.len());
    if tighten_ok {
        let req = branch::BranchRequest::new(
            &input.env.cfg.branch,
            context.parent_obj,
            input.env.ctx.objective.active_level,
            &context.lineage,
            budget,
        )
        .with_parent_basis(Some(&context.parent_basis))
        .with_cutoff_and_cancel(cutoff, cancel_atomic);

        let sb_before = slot.state.runtime.clock.spent_raw();
        let mut reload_needed = false;
        for cand in candidates {
            if cancel_atomic.is_some_and(|f| f.load(Ordering::Acquire)) {
                break;
            }
            let (res, next_reload) = slot.state.policies.branch_scheduler.probe_candidate_warm(
                &mut slot.state.relaxation.node_lp,
                cand,
                &req,
                &mut slot.state.runtime.clock,
                reload_needed,
            );
            reload_needed = next_reload;
            results.push(res);
        }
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

    let _ = slot.state.relaxation.node_lp.undo(lp_mark);
    let out = slot.state.flush_epoch_output();
    let mut res = WorkerEpochResult::empty(out, slot.heur_delta);
    res.side.probe_results = results;

    Ok(res)
}

struct RootHeuristicExec<'a> {
    input: &'a EpochInput,
    bounds: &'a [domain::Bounds],
    parent_basis: &'a basis::BasisSnapshot,
    relaxed: &'a [f64],
    cutoff: Option<i64>,
    single_rem: Option<u64>,
}

fn run_root_heuristic_task(
    slot: &mut WorkerSlot,
    input: &EpochInput,
    role: schedule::RootHeurRole,
    context: schedule::RootHeurContext,
) -> Result<WorkerEpochResult, solve::SolveError> {
    let bounds = primal::active_bounds_vec(&input.env.ctx.problems.problem, &[]);
    let single_rem = if input.plan.tasks.len() == 1 {
        input.env.runtime.single_work_remaining
    } else {
        None
    };
    let exec_ctx = RootHeuristicExec {
        input,
        bounds: &bounds,
        parent_basis: &context.parent_basis,
        relaxed: &context.relaxed,
        cutoff: context.cutoff,
        single_rem,
    };

    let mut dive_outcomes = Vec::new();
    let found_incumbent = match role {
        schedule::RootHeurRole::Sprint => run_root_sprint_role(slot, &exec_ctx),
        schedule::RootHeurRole::Pump => run_root_pump_role(slot, &exec_ctx),
        schedule::RootHeurRole::Dive(strategy) => {
            run_root_dive_role(slot, &exec_ctx, strategy, &mut dive_outcomes)
        }
        schedule::RootHeurRole::LpFreeWalk => run_root_lp_free_walk_role(slot, &exec_ctx),
        schedule::RootHeurRole::Rens => run_root_rens_role(slot, &exec_ctx),
        schedule::RootHeurRole::Rounding => run_root_rounding_role(slot, &exec_ctx),
    };

    let mut out = slot.state.flush_epoch_output();
    out.incumbent = found_incumbent;
    let mut res = WorkerEpochResult::empty(out, slot.heur_delta);
    res.heuristics.dive_outcomes = dive_outcomes;

    Ok(res)
}

fn record_slot_heur_delta(
    delta: &mut heuristics::HeuristicDelta,
    hid: heuristics::HeuristicId,
    elapsed_raw: u64,
    lp_raw: u64,
    found_incumbent: bool,
    produced_candidate: bool,
) {
    let outcome = if found_incumbent {
        heuristics::HeuristicOutcome::FoundIncumbent
    } else if produced_candidate {
        heuristics::HeuristicOutcome::ProducedCandidate
    } else {
        heuristics::HeuristicOutcome::NoProgress
    };
    if let Some(dst) = delta.ledgers.get_mut(hid.index()) {
        dst.record(elapsed_raw, lp_raw, outcome);
    }
}

fn run_root_sprint_role(
    slot: &mut WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let sreq = dive::RootSprintRequest::new(
        &input.env.ctx.problems.problem,
        &input.env.ctx.problems.structure,
        input.env.ctx.objective.active_level,
        &input.env.cfg,
        lp_raw,
    )
    .with_cancel(cancel_atomic);

    let before = slot.state.runtime.clock.spent_raw();
    let mut pass_events: Vec<(heuristics::HeuristicId, u64, bool)> = Vec::new();
    let sprint_out = {
        let mut wl_frame = slot
            .state
            .runtime
            .clock
            .push_frame(ctx.single_rem.unwrap_or(u64::MAX / 2));
        let out = dive::RootSprint::new().run_with_recorder(
            &sreq,
            &mut slot.state.relaxation.node_lp,
            wl_frame.clock_mut(),
            &mut slot.state.runtime.rng,
            |pass, pass_spent, succeeded| {
                let hid = match pass {
                    dive::RootSprintPass::ShiftPropagate => heuristics::HeuristicId::ShiftPropagate,
                    dive::RootSprintPass::Diving => heuristics::HeuristicId::Diving,
                    dive::RootSprintPass::FeasibilityJump => {
                        heuristics::HeuristicId::FeasibilityJump
                    }
                };
                pass_events.push((hid, pass_spent, succeeded));
            },
        );
        wl_frame.finish();
        out
    };
    let spent = slot.state.runtime.clock.spent_raw().saturating_sub(before);
    slot.state
        .pending
        .metrics
        .record_heur_lp(metrics::Phase::RootHeuristics, spent);
    for (hid, pass_spent, succeeded) in pass_events {
        record_slot_heur_delta(
            &mut slot.heur_delta,
            hid,
            pass_spent,
            lp_raw,
            false,
            succeeded,
        );
    }

    let produced = matches!(sprint_out, dive::DiveOutcome::Candidate(_));
    let mut found = None;
    let mut eval_spent = 0_u64;
    if let dive::DiveOutcome::Candidate(cand) = sprint_out {
        let (inc, ev) = evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::RootSprint,
        spent.saturating_add(eval_spent),
        lp_raw,
        found.is_some(),
        produced,
    );

    found
}

fn run_root_pump_role(
    slot: &mut WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let mut dive_cfg = input.env.cfg.dive;
    if dive_cfg.pump.mode == types::PumpMode::Off {
        dive_cfg.pump.mode = types::PumpMode::Feasibility;
    }
    let preq = pump::PumpRequest::new(
        &input.env.ctx.problems.problem,
        &input.env.ctx.problems.structure,
        input.env.ctx.objective.active_level,
        &dive_cfg,
    )
    .with_seed(Some(ctx.relaxed))
    .with_cancel(cancel_atomic);

    let budget = input
        .snapshot
        .policy
        .heur_mgr
        .budget_cap(
            heuristics::HeuristicId::FeasibilityPump,
            &input.snapshot.state.metrics,
            input.env.cfg.work.slice.grain.get(),
            &input.env.cfg.heur,
        )
        .min(ctx.single_rem.unwrap_or(u64::MAX));
    let mut frame = slot.state.runtime.clock.push_frame(budget);
    let pump_out = pump::FeasibilityPump::new().run(&preq, &mut slot.state.runtime.rng, &mut frame);
    let spent = frame.finish();
    slot.state
        .pending
        .metrics
        .record_heur_lp(metrics::Phase::RootHeuristics, spent);

    let produced = matches!(pump_out, dive::DiveOutcome::Candidate(_));
    let mut found = None;
    let mut eval_spent = 0_u64;
    if let dive::DiveOutcome::Candidate(cand) = pump_out {
        let (inc, ev) = evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::FeasibilityPump,
        spent.saturating_add(eval_spent),
        lp_raw,
        found.is_some(),
        produced,
    );

    found
}

fn run_root_dive_role(
    slot: &mut WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
    strategy: dive::DiveStrategy,
    dive_outcomes: &mut Vec<(dive::DiveStrategy, u64, bool)>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let dreq = dive::DiveRequest::new(
        &input.env.ctx.problems.problem,
        &input.env.ctx.problems.structure,
        input.env.ctx.objective.active_level,
        strategy,
        ctx.bounds,
        &input.env.cfg.dive,
    )
    .with_guidance(
        Some(ctx.relaxed),
        input
            .snapshot
            .state
            .incumbent_values
            .as_deref()
            .map(Vec::as_slice),
        Some(&input.snapshot.tables.pseudocosts),
    )
    .with_cutoff_and_cancel(ctx.cutoff, cancel_atomic);

    let budget = input
        .snapshot
        .policy
        .heur_mgr
        .budget_cap(
            heuristics::HeuristicId::Diving,
            &input.snapshot.state.metrics,
            input.env.cfg.work.slice.grain.get(),
            &input.env.cfg.heur,
        )
        .max(input.env.cfg.dive.pass.budget)
        .max(lp_raw.saturating_mul(2).min(schedule::ROOT_WALK_WORK_CAP))
        .min(ctx.single_rem.unwrap_or(u64::MAX));
    let mut frame = slot.state.runtime.clock.push_frame(budget);
    let dive_out = dive::DivingDriver::new().run(
        &dreq,
        &mut slot.state.relaxation.node_lp,
        Some(ctx.parent_basis),
        &mut frame,
    );
    let spent = frame.finish();
    slot.state
        .pending
        .metrics
        .record_heur_lp(metrics::Phase::RootHeuristics, spent);

    let produced = matches!(dive_out, dive::DiveOutcome::Candidate(_));
    let mut found = None;
    let mut eval_spent = 0_u64;
    if let dive::DiveOutcome::Candidate(cand) = dive_out {
        let (inc, ev) = evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    let succeeded = found.is_some();
    let total_spent = spent.saturating_add(eval_spent);
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::Diving,
        total_spent,
        lp_raw,
        succeeded,
        produced,
    );
    dive_outcomes.push((strategy, total_spent, succeeded));

    found
}

fn run_root_lp_free_walk_role(
    slot: &mut WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let walk_start = slot.state.runtime.clock.spent_raw();
    let walk_cap = lp_raw
        .saturating_mul(12)
        .clamp(schedule::ROOT_WALK_WORK_CAP, schedule::ROOT_WALK_PHASE_MAX);

    let sreq = rounding::ShiftRequest::new(
        &input.env.ctx.problems.problem,
        &input.env.ctx.problems.structure,
        input.env.ctx.objective.active_level,
        ctx.bounds,
        ctx.relaxed,
        input.env.cfg.dive.lp_free.rapid_starts,
    )
    .with_cancel(cancel_atomic);
    let shift_budget = input
        .snapshot
        .policy
        .heur_mgr
        .budget_cap(
            heuristics::HeuristicId::ShiftPropagate,
            &input.snapshot.state.metrics,
            input.env.cfg.work.slice.grain.get(),
            &input.env.cfg.heur,
        )
        .max(input.env.cfg.work.slice.grain.get().saturating_mul(32));
    let mut frame_s = slot.state.runtime.clock.push_frame(shift_budget);
    let shift_out = rounding::ShiftPropagate::new().run(&sreq, &mut frame_s);
    let spent_s = frame_s.finish();
    slot.state
        .pending
        .metrics
        .record_phase(metrics::Phase::RootHeuristics, spent_s);

    let shift_produced = matches!(shift_out, primal::LpFreeOutcome::Candidate(_));
    let mut found = None;
    let mut eval_s = 0_u64;
    if let primal::LpFreeOutcome::Candidate(cand) = shift_out {
        let (inc, ev) = evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_s = ev;
    }
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::ShiftPropagate,
        spent_s.saturating_add(eval_s),
        lp_raw,
        found.is_some(),
        shift_produced,
    );

    if found.is_none() {
        found = run_root_walk_repair_sequence(slot, ctx, walk_start, walk_cap);
    }

    let walk_spent_tail = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(walk_start);
    if let Some(ref cur_inc) = found
        && walk_spent_tail < walk_cap
        && let Some(new_cutoff) = input
            .env
            .ctx
            .objective
            .cutoff_config
            .safe_lp_cutoff(&cur_inc.candidate.active_value)
        && !cancel_atomic.is_some_and(|c| c.load(Ordering::Acquire))
    {
        let seed_ints: Vec<i64> = ctx
            .bounds
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let rv = cur_inc.candidate.values.get(i).map_or(0.0, |r| {
                    let br = r.to_big_rational();
                    br.numer().to_f64().unwrap_or(0.0) / br.denom().to_f64().unwrap_or(1.0)
                });
                round_clamped_i64(rv).clamp(b.lower(), b.upper())
            })
            .collect();
        let cj_cfg = jump::JumpConfig {
            idle_limit: schedule::TREE_JUMP_IDLE_LIMIT,
            ..jump::JumpConfig::default()
        };
        let cj_req = jump::JumpRequest::new(
            &input.env.ctx.problems.problem,
            input.env.ctx.objective.active_level,
            ctx.bounds,
            &seed_ints,
            cj_cfg,
        )
        .with_cutoff(i128::from(new_cutoff))
        .with_cancel(cancel_atomic);
        let cj_budget = input
            .env
            .cfg
            .work
            .slice
            .grain
            .get()
            .saturating_mul(64)
            .min(schedule::TREE_JUMP_IDLE_LIMIT);
        let mut frame_c = slot.state.runtime.clock.push_frame(cj_budget);
        let cj_out =
            jump::CutoffJump::new().run(&cj_req, &mut slot.state.runtime.rng, &mut frame_c);
        let spent_c = frame_c.finish();
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::RootHeuristics, spent_c);
        if let primal::LpFreeOutcome::Candidate(cand) = cj_out {
            let (inc, _) = evaluate_heuristic_candidate(
                &mut slot.state,
                input,
                metrics::Phase::RootHeuristics,
                cand,
                cancel_atomic,
            );
            if let Some(better) = inc {
                found = Some(better);
            }
        }
    }

    found
}

fn run_root_walk_repair_sequence(
    slot: &mut WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
    walk_start: u64,
    walk_cap: u64,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let nnz: u64 = input
        .env
        .ctx
        .problems
        .problem
        .rows()
        .iter()
        .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(0))
        .sum::<u64>()
        .max(1);

    let fix_budget = nnz.saturating_mul(4).clamp(
        schedule::ROOT_WALK_FIXING_FLOOR,
        schedule::ROOT_WALK_FIXING_CAP,
    );
    let mut fix_frame = slot.state.runtime.clock.push_frame(fix_budget);
    let fix_out = rounding::lock_fixing_detailed(
        &input.env.ctx.problems.problem,
        &input.env.ctx.problems.structure,
        input.env.ctx.objective.active_level,
        ctx.bounds,
        &mut fix_frame,
        cancel_atomic,
    );
    let fix_spent = fix_frame.finish();
    slot.state
        .pending
        .metrics
        .record_phase(metrics::Phase::RootHeuristics, fix_spent);

    let mut found = None;
    let mut seed_override = None;
    match fix_out {
        rounding::LockFixingOutcome::Candidate(cand) => {
            let (inc, _) = evaluate_heuristic_candidate(
                &mut slot.state,
                input,
                metrics::Phase::RootHeuristics,
                cand,
                cancel_atomic,
            );
            found = inc;
        }
        rounding::LockFixingOutcome::Partial { seed, .. } => {
            seed_override = Some(seed);
        }
    }
    if found.is_some() {
        return found;
    }

    let lp_seed: Vec<i64> = ctx
        .bounds
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let rv = ctx.relaxed.get(i).copied().unwrap_or(0.0);
            round_clamped_i64(rv).clamp(b.lower(), b.upper())
        })
        .collect();
    let seed_ints = match seed_override {
        Some(lock_seed) => {
            let lp_sc =
                primal::projected_violation_score(&input.env.ctx.problems.problem, &lp_seed);
            let lk_sc =
                primal::projected_violation_score(&input.env.ctx.problems.problem, &lock_seed);
            if lk_sc < lp_sc { lock_seed } else { lp_seed }
        }
        None => lp_seed,
    };

    let jump_cfg = jump::JumpConfig {
        idle_limit: nnz.saturating_mul(64).clamp(
            schedule::ROOT_WALK_JUMP_IDLE_MIN,
            schedule::ROOT_WALK_WORK_CAP,
        ),
        sample: 25,
        ..jump::JumpConfig::default()
    };
    let freq = jump::JumpRequest::new(
        &input.env.ctx.problems.problem,
        input.env.ctx.objective.active_level,
        ctx.bounds,
        &seed_ints,
        jump_cfg,
    )
    .with_cancel(cancel_atomic);
    let jump_budget = input
        .snapshot
        .policy
        .heur_mgr
        .budget_cap(
            heuristics::HeuristicId::FeasibilityJump,
            &input.snapshot.state.metrics,
            input.env.cfg.work.slice.grain.get(),
            &input.env.cfg.heur,
        )
        .max(input.env.cfg.work.slice.grain.get().saturating_mul(128))
        .max(nnz.saturating_mul(16))
        .min(schedule::ROOT_WALK_WORK_CAP);
    let mut frame_f = slot.state.runtime.clock.push_frame(jump_budget);
    let jump_out =
        jump::FeasibilityJump::new().run(&freq, &mut slot.state.runtime.rng, &mut frame_f);
    let spent_f = frame_f.finish();
    slot.state
        .pending
        .metrics
        .record_phase(metrics::Phase::RootHeuristics, spent_f);

    let jump_produced = matches!(jump_out, primal::LpFreeOutcome::Candidate(_));
    let mut eval_f = 0_u64;
    if let primal::LpFreeOutcome::Candidate(cand) = jump_out {
        let (inc, ev) = evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_f = ev;
    }
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::FeasibilityJump,
        spent_f.saturating_add(eval_f),
        lp_raw,
        found.is_some(),
        jump_produced,
    );

    let walk_spent = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(walk_start);
    if found.is_none() && input.snapshot.state.incumbent_values.is_none() && walk_spent < walk_cap {
        let rem_walk = ctx
            .single_rem
            .map(|cap| cap.saturating_sub(slot.state.runtime.clock.unflushed_raw()))
            .unwrap_or(u64::MAX)
            .min(walk_cap.saturating_sub(walk_spent));
        if rem_walk > 0 {
            let deep_budget = nnz
                .saturating_mul(64)
                .clamp(schedule::SUBMIP_BUDGET_FLOOR, schedule::PUMP_WORK_CAP)
                .min(rem_walk);
            let zero_seed: Vec<i64> = ctx
                .bounds
                .iter()
                .map(|b| 0_i64.clamp(b.lower(), b.upper()))
                .collect();
            let uw_cfg = jump::JumpConfig {
                idle_limit: nnz
                    .saturating_mul(512)
                    .clamp(schedule::SHIFT_PROP_EXT_FLOOR, schedule::PUMP_WORK_CAP),
                sample: 35,
                row_mode: primal::JumpRowMode::UnwidenedAllColumns,
                ..jump::JumpConfig::default()
            };
            let uw_req = jump::JumpRequest::new(
                &input.env.ctx.problems.problem,
                input.env.ctx.objective.active_level,
                ctx.bounds,
                &zero_seed,
                uw_cfg,
            )
            .with_cancel(cancel_atomic);
            let mut frame_uw = slot.state.runtime.clock.push_frame(deep_budget);
            let uw_out = jump::FeasibilityJump::new().run(
                &uw_req,
                &mut slot.state.runtime.rng,
                &mut frame_uw,
            );
            let spent_uw = frame_uw.finish();
            slot.state
                .pending
                .metrics
                .record_phase(metrics::Phase::RootHeuristics, spent_uw);
            if let primal::LpFreeOutcome::Candidate(cand) = uw_out {
                let (inc, _) = evaluate_heuristic_candidate(
                    &mut slot.state,
                    input,
                    metrics::Phase::RootHeuristics,
                    cand,
                    cancel_atomic,
                );
                found = inc;
            }
        }
    }

    let walk_spent2 = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(walk_start);
    if found.is_none()
        && input.snapshot.state.incumbent_values.is_none()
        && walk_spent2 < walk_cap
        && input
            .env
            .ctx
            .problems
            .problem
            .columns()
            .iter()
            .any(|(_, c)| c.integrality() == column::Integrality::Continuous)
    {
        let rem_pure = ctx
            .single_rem
            .map(|cap| cap.saturating_sub(slot.state.runtime.clock.unflushed_raw()))
            .unwrap_or(u64::MAX)
            .min(walk_cap.saturating_sub(walk_spent2));
        if rem_pure > 0 {
            let pure_budget = nnz
                .saturating_mul(64)
                .clamp(schedule::PRE_LP_SUBMIP_FLOOR, schedule::ROOT_WALK_WORK_CAP)
                .min(rem_pure);
            let pure_cfg = jump::JumpConfig {
                idle_limit: nnz.saturating_mul(128).clamp(
                    schedule::SHIFT_PROP_WIDE_IDLE_MIN,
                    schedule::SHIFT_PROP_WIDE_IDLE_MAX,
                ),
                sample: 35,
                row_mode: primal::JumpRowMode::PureIntegerRows,
                ..jump::JumpConfig::default()
            };
            let pure_req = jump::JumpRequest::new(
                &input.env.ctx.problems.problem,
                input.env.ctx.objective.active_level,
                ctx.bounds,
                &seed_ints,
                pure_cfg,
            )
            .with_cancel(cancel_atomic);
            let mut frame_p = slot.state.runtime.clock.push_frame(pure_budget);
            let p_out = jump::FeasibilityJump::new().run(
                &pure_req,
                &mut slot.state.runtime.rng,
                &mut frame_p,
            );
            let spent_p = frame_p.finish();
            slot.state
                .pending
                .metrics
                .record_phase(metrics::Phase::RootHeuristics, spent_p);
            if let primal::LpFreeOutcome::Candidate(cand) = p_out {
                let (inc, _) = evaluate_heuristic_candidate(
                    &mut slot.state,
                    input,
                    metrics::Phase::RootHeuristics,
                    cand,
                    cancel_atomic,
                );
                found = inc;
            }
        }
    }

    let walk_spent3 = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(walk_start);
    if found.is_none() && walk_spent3 < walk_cap && input.env.cfg.heur.pace.breakout_enabled.is_on()
    {
        let rem_b = walk_cap.saturating_sub(walk_spent3);
        let breq = jump::BreakoutRequest::new(
            &input.env.ctx.problems.problem,
            input.env.ctx.objective.active_level,
            ctx.bounds,
            &seed_ints,
        )
        .with_cancel(cancel_atomic);
        let breakout_budget = input
            .env
            .cfg
            .work
            .slice
            .grain
            .get()
            .saturating_mul(32)
            .min(schedule::TREE_HEUR_ROUND_CAP)
            .min(rem_b);
        let mut frame_b = slot.state.runtime.clock.push_frame(breakout_budget);
        let bout = jump::Breakout::new().run(&breq, &mut slot.state.runtime.rng, &mut frame_b);
        let spent_b = frame_b.finish();
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::RootHeuristics, spent_b);
        let b_prod = matches!(bout, primal::LpFreeOutcome::Candidate(_));
        let mut eval_b = 0_u64;
        if let primal::LpFreeOutcome::Candidate(cand) = bout {
            let (inc, ev) = evaluate_heuristic_candidate(
                &mut slot.state,
                input,
                metrics::Phase::RootHeuristics,
                cand,
                cancel_atomic,
            );
            found = inc;
            eval_b = ev;
        }
        record_slot_heur_delta(
            &mut slot.heur_delta,
            heuristics::HeuristicId::Breakout,
            spent_b.saturating_add(eval_b),
            lp_raw,
            found.is_some(),
            b_prod,
        );
    }

    found
}

fn run_root_rens_role(
    slot: &mut WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let rens_budget = lp_raw
        .saturating_mul(3)
        .clamp(
            input.env.cfg.work.slice.grain.get().saturating_mul(64),
            schedule::ROOT_WALK_WORK_CAP,
        )
        .min(ctx.single_rem.unwrap_or(u64::MAX));
    let nspec = submip::NeighborhoodSpec::new(
        &input.env.ctx.problems.problem,
        input.env.ctx.objective.active_level,
        ctx.bounds,
        submip::SubMipKind::Rens,
    )
    .with_references(
        Some(ctx.relaxed),
        input
            .snapshot
            .state
            .incumbent_values
            .as_deref()
            .map(Vec::as_slice),
    )
    .with_params(
        input.env.cfg.heur.submip.rins.floor_per_mille,
        input
            .env
            .cfg
            .heur
            .submip
            .neighborhood
            .local_branching_radius,
        ctx.cutoff,
    );
    let step_out = submip::SubMipRunner::new().run_inline(
        &nspec,
        &input.env.cfg,
        rens_budget,
        &mut slot.state.runtime.clock,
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
        .pending
        .metrics
        .record_heur_lp(metrics::Phase::SubMip, spent);
    let mut found = None;
    let mut eval_spent = 0_u64;
    if let submip::SubMipStepOutcome::Found { point: pt, .. } = step_out {
        let (inc, ev) = evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            candidate::CandidatePoint::ReducedIntegral(pt),
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::Rens,
        spent.saturating_add(eval_spent),
        lp_raw,
        found.is_some(),
        false,
    );

    found
}

fn run_root_rounding_role(
    slot: &mut WorkerSlot,
    ctx: &RootHeuristicExec<'_>,
) -> Option<state::IncumbentState> {
    let input = ctx.input;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let rreq = rounding::RoundingRequest::new(
        &input.env.ctx.problems.problem,
        &input.env.ctx.problems.structure,
        input.env.ctx.objective.active_level,
        ctx.bounds,
        ctx.relaxed,
    )
    .with_cancel(cancel_atomic);
    let budget = input
        .snapshot
        .policy
        .heur_mgr
        .budget_cap(
            heuristics::HeuristicId::Rounding,
            &input.snapshot.state.metrics,
            input.env.cfg.work.slice.grain.get(),
            &input.env.cfg.heur,
        )
        .min(schedule::TREE_ROUND_BUDGET_CAP);
    let mut frame = slot.state.runtime.clock.push_frame(budget);
    let out = rounding::Rounding::new().run(&rreq, &mut frame);
    let spent = frame.finish();
    slot.state
        .pending
        .metrics
        .record_phase(metrics::Phase::RootHeuristics, spent);

    let produced = matches!(out, primal::LpFreeOutcome::Candidate(_));
    let mut found = None;
    let mut eval_spent = 0_u64;
    if let primal::LpFreeOutcome::Candidate(cand) = out {
        let (inc, ev) = evaluate_heuristic_candidate(
            &mut slot.state,
            input,
            metrics::Phase::RootHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    record_slot_heur_delta(
        &mut slot.heur_delta,
        heuristics::HeuristicId::Rounding,
        spent.saturating_add(eval_spent),
        lp_raw,
        found.is_some(),
        produced,
    );

    found
}

fn run_submip_chunk_task(
    slot: &mut WorkerSlot,
    input: &EpochInput,
    spec: schedule::SubMipTaskSpec,
    cutoff: Option<i64>,
) -> Result<WorkerEpochResult, solve::SolveError> {
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let bounds = primal::active_bounds_vec(&input.env.ctx.problems.problem, &[]);
    if slot.submip_session.is_none() {
        let nspec = submip::NeighborhoodSpec::new(
            &input.env.ctx.problems.problem,
            input.env.ctx.objective.active_level,
            &bounds,
            spec.kind,
        )
        .with_references(spec.relaxed.as_deref(), spec.incumbent.as_deref())
        .with_params(
            input.env.cfg.heur.submip.rins.floor_per_mille,
            input
                .env
                .cfg
                .heur
                .submip
                .neighborhood
                .local_branching_radius,
            cutoff,
        );
        let total_budget = spec
            .budget_raw
            .max(input.env.cfg.work.slice.epoch_slice.get());
        slot.submip_session = submip::SubMipRunner::new().start_session_with_cancel(
            &nspec,
            &input.env.cfg,
            total_budget,
            cancel_atomic,
        );
    }

    let mut found_incumbent = None;
    let mut paused_submip = false;
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    if let Some(mut session) = slot.submip_session.take() {
        let step_out = session.step(&mut slot.state.runtime.clock, cancel_atomic);
        let hid = submip_kind_to_heur_id(session.kind());
        match step_out {
            submip::SubMipStepOutcome::Yielded { spent_raw } => {
                slot.state
                    .pending
                    .metrics
                    .record_heur_lp(metrics::Phase::SubMip, spent_raw);
                slot.submip_session = Some(session);
                paused_submip = true;
            }
            submip::SubMipStepOutcome::Found { point, spent_raw } => {
                slot.state
                    .pending
                    .metrics
                    .record_heur_lp(metrics::Phase::SubMip, spent_raw);
                let (inc, ev) = evaluate_heuristic_candidate(
                    &mut slot.state,
                    input,
                    metrics::Phase::SubMip,
                    candidate::CandidatePoint::ReducedIntegral(point),
                    cancel_atomic,
                );
                found_incumbent = inc;
                record_slot_heur_delta(
                    &mut slot.heur_delta,
                    hid,
                    session.total_spent_raw().saturating_add(ev),
                    lp_raw,
                    found_incumbent.is_some(),
                    false,
                );
            }
            submip::SubMipStepOutcome::Infeasible { spent_raw }
            | submip::SubMipStepOutcome::Exhausted { spent_raw } => {
                slot.state
                    .pending
                    .metrics
                    .record_heur_lp(metrics::Phase::SubMip, spent_raw);
                record_slot_heur_delta(
                    &mut slot.heur_delta,
                    hid,
                    session.total_spent_raw(),
                    lp_raw,
                    false,
                    false,
                );
            }
            submip::SubMipStepOutcome::Cancelled { spent_raw } => {
                slot.state
                    .pending
                    .metrics
                    .record_heur_lp(metrics::Phase::SubMip, spent_raw);
                slot.submip_session = Some(session);
                paused_submip = true;
            }
        }
    } else {
        let hid = submip_kind_to_heur_id(spec.kind);
        let fail_cost = input
            .env
            .cfg
            .work
            .slice
            .grain
            .get()
            .max(schedule::HEUR_BUDGET_FLOOR_CAP);
        slot.state
            .runtime
            .clock
            .record(clock::CounterFamily::Scan, fail_cost);
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::SubMip, fail_cost);
        record_slot_heur_delta(&mut slot.heur_delta, hid, fail_cost, lp_raw, false, false);
    }

    let mut out = slot.state.flush_epoch_output();
    out.incumbent = found_incumbent;
    let mut res = WorkerEpochResult::empty(out, slot.heur_delta);
    res.side.paused_submip = paused_submip;

    Ok(res)
}

fn process_node_in_epoch(
    slot: &mut WorkerSlot,
    mut node: store::NodeRecord,
    options: schedule::NodeTaskOptions,
    input: &EpochInput,
) -> Result<WorkerEpochResult, solve::SolveError> {
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    sync_worker_cuts(slot, input, &node.lineage)?;

    // Enforce distributed TreeMemoryLimit locally before branching children.
    if input.snapshot.state.committed_mem_bytes >= input.env.cfg.memory.limit.bytes() {
        let paused = store::PausedTask::new(
            slot.state.runtime.worker_id,
            node.id,
            node.lower_bound.clone(),
            node.depth,
            node.generation,
            store::PausedTaskKind::NodeLp,
        );
        let mut out = slot.state.flush_epoch_output();
        out.nodes.paused_task = Some(paused);
        let mut res = WorkerEpochResult::empty(out, slot.heur_delta);
        res.side.paused_node = Some(node);
        return Ok(res);
    }

    #[cfg(feature = "vipr")]
    let mut vipr_ctx = match input.snapshot.policy.vipr_snapshot.as_ref() {
        Some(snap) => {
            let global_bounds = snap
                .task_bounds(slot.state.runtime.worker_id)
                .ok_or(vipr::ViprError::UnknownReference)?;
            let frag_bounds = stitch::FragmentActiveBounds::from_global(global_bounds);
            let frag = stitch::WorkerProofFragment::new(slot.state.runtime.worker_id);
            Some((Arc::clone(snap), frag_bounds, frag))
        }
        None => None,
    };

    let mut local_clauses = (!input.snapshot.tables.conflict_clauses.is_empty())
        .then(|| (*input.snapshot.tables.conflict_clauses).clone());
    let mut local_pseudocosts = (*input.snapshot.tables.pseudocosts).clone();
    let mut local_cut_pool = (*input.snapshot.cuts.cut_pool).clone();

    let node_spec = node::NodeRunSpec {
        ctx: &input.env.ctx,
        cfg: &input.env.cfg,
        shared: node::NodeSharedSlice {
            global_fixings: &input.snapshot.tables.global_fixings,
            incumbent_bound: input.snapshot.state.incumbent_bound.as_ref(),
            parallel_workers: input.plan.tasks.len() > 1,
        },
        limits: node::NodeRunLimits {
            chunked_slice: true,
            run_tree_cuts: options.tree_cuts == schedule::TreeCutDirective::Separate,
            effective_cut_families: input.plan.effective_node_cuts,
            single_work_remaining: input.env.runtime.single_work_remaining,
        },
    };

    let WorkerSlot {
        state: worker,
        cuts,
        heur_delta,
        ..
    } = slot;

    let mut dive_outcomes = Vec::new();
    let mut pending_sb = None;
    let node_id = node.id;

    let step_res = {
        let mut tables = node::NodeSolveTables {
            pseudocosts: &mut local_pseudocosts,
            clauses: local_clauses.as_mut(),
            cut_pool: Some(&mut local_cut_pool),
            cancel: cancel_atomic,
        };
        node::run_node_step(
            &node_spec,
            &mut node,
            worker,
            &mut tables,
            |w, n_spec, n_rec, frac, n_tables| {
                let heur_inc = if let Some(hid) = options.tree_heur
                    && !input.env.cfg.certified.is_on()
                {
                    let h_ctx = TreeHeuristicExec {
                        shared: input,
                        relaxed: &frac.lp.primals_approx,
                        parent_basis: &frac.parent_basis,
                        cutoff: frac.lp.lp_cutoff,
                    };
                    run_tree_heuristic(w, heur_delta, hid, &h_ctx, &mut dive_outcomes)
                } else {
                    None
                };

                let rel_ppm = n_tables.pseudocosts.reliable_fraction_ppm(
                    &input.env.ctx.problems.problem,
                    input.env.cfg.branch.reliability.get(),
                );
                let sb_ticks = input
                    .snapshot
                    .state
                    .metrics
                    .phase_raw(metrics::Phase::StrongBranching);
                let eff_lp = input
                    .snapshot
                    .state
                    .metrics
                    .node_lp_raw()
                    .saturating_add(input.env.cfg.heur.pace.lp_floor);
                let budget = w.policies.branch_scheduler.budget_for_depth(
                    &input.env.cfg.branch,
                    n_rec.depth,
                    rel_ppm,
                    sb_ticks,
                    eff_lp,
                );
                let ordered = w.policies.branch_scheduler.order_candidates(
                    &frac.candidates,
                    n_tables.pseudocosts,
                    input.env.cfg.branch.hybrid,
                );
                let sb_eligible = options.shallow_sb == schedule::ShallowSbDirective::Eligible
                    || input.plan.allow_shallow_sb == schedule::ShallowSbDirective::Eligible;
                let sb_batch = if sb_eligible {
                    w.policies.branch_scheduler.prepare_probe_batch(
                        &input.env.cfg.branch,
                        &ordered,
                        n_tables.pseudocosts,
                        n_rec.depth,
                        budget,
                    )
                } else {
                    Vec::new()
                };

                if !sb_batch.is_empty()
                    && input.plan.tasks.len() > 1
                    && options.shallow_sb == schedule::ShallowSbDirective::Eligible
                {
                    let mut paused_copy = n_rec.clone();
                    paused_copy.lower_bound = frac.lp.node_lb.clone();
                    paused_copy.basis = Some(frac.parent_basis.clone());
                    let task = store::PausedTask::new(
                        w.runtime.worker_id,
                        n_rec.id,
                        frac.lp.node_lb.clone(),
                        n_rec.depth,
                        n_rec.generation,
                        store::PausedTaskKind::StrongBranching,
                    );
                    pending_sb = Some(schedule::PendingStrongBranch {
                        node_state: schedule::PendingStrongBranchState {
                            worker: w.runtime.worker_id,
                            node: paused_copy.clone(),
                            dual_bound: frac.lp.node_lb.clone(),
                            parent_obj: frac.lp.objective_approx,
                        },
                        batch: schedule::PendingStrongBranchBatch {
                            parent_basis: frac.parent_basis,
                            ordered,
                            candidates: sb_batch,
                            budget,
                        },
                    });
                    return Ok(node::FractionalResolution::Paused {
                        task,
                        updated_node: paused_copy,
                        incumbent: heur_inc,
                        emitted_cuts: Vec::new(),
                    });
                }

                let parent_obj = frac.lp.objective_approx;
                let (children, pruned_cand) = node::branch_fractional_inline(
                    n_spec,
                    n_rec,
                    frac,
                    w,
                    n_tables.pseudocosts,
                    budget,
                    cancel_atomic,
                );
                let _ = parent_obj;

                #[cfg(feature = "vipr")]
                if let Some((ref snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                    record_spawn_fragment(
                        frag,
                        &input.env.ctx,
                        snap,
                        frag_bounds,
                        n_rec.id,
                        SpawnViprTarget {
                            spawned: &children,
                            pruned_cand,
                            allocator: &mut w.runtime.node_allocator,
                        },
                    )
                    .map_err(node::NodeStepError::Vipr)?;
                }
                #[cfg(not(feature = "vipr"))]
                let _ = pruned_cand;

                Ok(node::FractionalResolution::Branched {
                    children,
                    incumbent: heur_inc,
                    emitted_cuts: Vec::new(),
                })
            },
        )
    }?;

    cuts.local_cut_refs.extend(step_res.applied_cut_refs);

    let mut out_incumbent = None;
    let mut spawned_nodes = Vec::new();
    let mut paused_task = None;
    let mut paused_node = None;

    match step_res.kind {
        node::NodeStepKind::DomainCrossed => {
            node::record_node_clock_ops(worker, &node, 0);
            #[cfg(feature = "vipr")]
            if let Some((_, ref frag_bounds, ref mut frag)) = vipr_ctx {
                let _ = vipr::derive_crossed_leaf_into_fragment(frag, frag_bounds, node_id)?;
            }
        }
        node::NodeStepKind::ClosedInfeasible => {
            node::record_node_clock_ops(worker, &node, 0);
            #[cfg(feature = "vipr")]
            if let Some((ref snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                let _ = vipr::derive_exact_leaf_into_fragment(
                    frag,
                    &input.env.ctx.problems.problem,
                    input.env.ctx.objective.active_level,
                    snap,
                    frag_bounds,
                    node_id,
                    vipr::CutoffUsage::Disabled,
                )?;
            }
        }
        node::NodeStepKind::ClosedCutoff
        | node::NodeStepKind::ClosedDominated
        | node::NodeStepKind::IntegralRejected => {
            node::record_node_clock_ops(worker, &node, 0);
            #[cfg(feature = "vipr")]
            if let Some((ref snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                let _ = vipr::derive_exact_leaf_into_fragment(
                    frag,
                    &input.env.ctx.problems.problem,
                    input.env.ctx.objective.active_level,
                    snap,
                    frag_bounds,
                    node_id,
                    vipr::CutoffUsage::Allowed,
                )?;
            }
        }
        node::NodeStepKind::IntegralAccepted {
            children,
            incumbent,
            lazy_cuts,
            ..
        } => {
            out_incumbent = incumbent;
            spawned_nodes = children;
            node::record_node_clock_ops(worker, &node, spawned_nodes.len());
            #[cfg(feature = "vipr")]
            if let Some((ref snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                if lazy_cuts > 0 {
                    return Err(vipr::ViprError::CutsEnabled.into());
                }
                if spawned_nodes.is_empty() {
                    let _ = vipr::derive_exact_leaf_into_fragment(
                        frag,
                        &input.env.ctx.problems.problem,
                        input.env.ctx.objective.active_level,
                        snap,
                        frag_bounds,
                        node_id,
                        vipr::CutoffUsage::Disabled,
                    )?;
                }
            }
            #[cfg(not(feature = "vipr"))]
            let _ = lazy_cuts;
        }
        node::NodeStepKind::LazyReenqueue { child } => {
            #[cfg(feature = "vipr")]
            if vipr_ctx.is_some() {
                return Err(vipr::ViprError::CutsEnabled.into());
            }
            spawned_nodes.push(child);
            node::record_node_clock_ops(worker, &node, 1);
        }
        node::NodeStepKind::FallbackBranched { children, .. } => {
            spawned_nodes = children;
            #[cfg(feature = "vipr")]
            if let Some((_, _, ref mut frag)) = vipr_ctx {
                record_binary_branch_fragment(frag, node_id, &spawned_nodes)?;
            }
            node::record_node_clock_ops(worker, &node, spawned_nodes.len());
        }
        node::NodeStepKind::Paused { task, updated_node } => {
            paused_task = Some(task);
            paused_node = Some(updated_node);
        }
        node::NodeStepKind::FractionalResolved { resolution } => match *resolution {
            node::FractionalResolution::Branched {
                children,
                incumbent,
                ..
            } => {
                out_incumbent = incumbent;
                spawned_nodes = children;
                node::record_node_clock_ops(worker, &node, spawned_nodes.len());
            }
            node::FractionalResolution::Paused {
                task,
                updated_node,
                incumbent,
                ..
            } => {
                out_incumbent = incumbent;
                paused_task = Some(task);
                paused_node = Some(updated_node);
            }
        },
    }

    let mut out = worker.flush_epoch_output();
    out.incumbent = out_incumbent;
    out.nodes.spawned = spawned_nodes;
    out.learning.cuts.cuts = step_res.emitted_cuts;
    out.nodes.paused_task = paused_task;
    if out.nodes.paused_task.is_none() {
        out.nodes.completed.push(node_id);
    }

    #[cfg(feature = "vipr")]
    let vipr_fragment = vipr_ctx.and_then(|(_, _, f)| (!f.is_empty()).then_some(f));

    let mut res = WorkerEpochResult::empty(out, *heur_delta);
    res.side.pending_sb = pending_sb;
    res.side.paused_node = paused_node;
    res.heuristics.dive_outcomes = dive_outcomes;
    #[cfg(feature = "vipr")]
    {
        res.vipr_fragment = vipr_fragment;
    }

    Ok(res)
}

fn sync_worker_cuts(
    slot: &mut WorkerSlot,
    input: &EpochInput,
    lineage: &space_node::Lineage,
) -> Result<(), solve::SolveError> {
    if !slot.cuts.local_cut_refs.is_empty() {
        let local_refs: Vec<row_origin::RowRef> =
            slot.cuts.local_cut_refs.iter().copied().collect();
        let _ = slot
            .state
            .relaxation
            .node_lp
            .forget_deactivated_cuts(&local_refs);
        slot.cuts.local_cut_refs.clear();
    }
    if input.snapshot.cuts.cuts_rev != 0
        && slot.cuts.synced_cuts_rev == input.snapshot.cuts.cuts_rev
    {
        return Ok(());
    }

    let active_level = input.env.ctx.objective.active_level;
    let mut to_deactivate = Vec::new();
    for ac in slot.state.relaxation.node_lp.active_cuts_list() {
        let keep = !slot.cuts.local_cut_refs.contains(&ac.row_ref)
            && ac.validity.reach().holds_at(active_level)
            && ac.validity.holds_along(lineage);
        if !keep {
            to_deactivate.push(ac.row_ref);
        }
    }
    if !to_deactivate.is_empty() {
        let _ = slot
            .state
            .relaxation
            .node_lp
            .deactivate_cuts(&to_deactivate);
    }

    let mut to_reactivate = Vec::new();
    for (rref, cut_entry) in input.snapshot.cuts.shared_cuts.iter() {
        if !cut_entry.validity().reach().holds_at(active_level)
            || !cut_entry.validity().holds_along(lineage)
        {
            continue;
        }
        match slot.state.relaxation.node_lp.is_cut_deactivated(*rref) {
            Some(true) => to_reactivate.push(*rref),
            Some(false) => {}
            None => {
                let _ = slot.state.relaxation.node_lp.append_cut(
                    cut_entry.terms(),
                    cut_entry.upper(),
                    cut_entry.validity(),
                    *rref,
                );
            }
        }
    }
    if !to_reactivate.is_empty() {
        let _ = slot
            .state
            .relaxation
            .node_lp
            .reactivate_cuts(&to_reactivate);
    }
    slot.cuts.synced_cuts_rev = input.snapshot.cuts.cuts_rev;

    Ok(())
}

fn evaluate_heuristic_candidate(
    worker: &mut state::WorkerState,
    input: &EpochInput,
    phase: metrics::Phase,
    cand: candidate::CandidatePoint,
    cancel_atomic: Option<&AtomicBool>,
) -> (Option<state::IncumbentState>, u64) {
    let single_rem = if input.plan.tasks.len() == 1 {
        input
            .env
            .runtime
            .single_work_remaining
            .map(|r| r.saturating_sub(worker.runtime.clock.unflushed_raw()))
    } else {
        None
    };
    let eval_cap = input
        .snapshot
        .state
        .metrics
        .node_lp_raw()
        .saturating_mul(4)
        .clamp(schedule::HEUR_EVAL_CAP_FLOOR, schedule::HEUR_EVAL_CAP_MAX)
        .min(single_rem.unwrap_or(u64::MAX));
    let piv_lim = lp_solver::PivotLimit::new(
        input
            .env
            .cfg
            .lp
            .pivots
            .max_node_pivots
            .get()
            .min(schedule::HEUR_EVAL_MAX_PIVOTS),
    );
    let mut frame = worker.runtime.clock.push_frame(eval_cap);
    let eval_res = node::evaluate_candidate_with_limit(
        &input.env.ctx,
        input.snapshot.state.incumbent_bound.as_ref(),
        cand,
        Some(piv_lim),
        frame.clock_mut(),
        cancel_atomic,
    );
    let eval_spent = frame.finish();
    worker.pending.metrics.record_heur_lp(phase, eval_spent);

    (eval_res.incumbent, eval_spent)
}

struct TreeHeuristicExec<'a> {
    shared: &'a EpochInput,
    relaxed: &'a [f64],
    parent_basis: &'a basis::BasisSnapshot,
    cutoff: Option<i64>,
}

fn finish_lp_free_tree_heuristic(
    worker: &mut state::WorkerState,
    heur_delta: &mut heuristics::HeuristicDelta,
    input: &EpochInput,
    hid: heuristics::HeuristicId,
    (out, spent, lp_raw): (primal::LpFreeOutcome, u64, u64),
    cancel_atomic: Option<&AtomicBool>,
) -> Option<state::IncumbentState> {
    worker
        .pending
        .metrics
        .record_phase(metrics::Phase::TreeHeuristics, spent);
    let mut eval_spent = 0_u64;
    let mut found = None;
    if let primal::LpFreeOutcome::Candidate(cand) = out {
        let (inc, ev) = evaluate_heuristic_candidate(
            worker,
            input,
            metrics::Phase::TreeHeuristics,
            cand,
            cancel_atomic,
        );
        found = inc;
        eval_spent = ev;
    }
    record_slot_heur_delta(
        heur_delta,
        hid,
        spent.saturating_add(eval_spent),
        lp_raw,
        found.is_some(),
        false,
    );

    found
}

fn run_tree_heuristic(
    worker: &mut state::WorkerState,
    heur_delta: &mut heuristics::HeuristicDelta,
    hid: heuristics::HeuristicId,
    ctx: &TreeHeuristicExec<'_>,
    dive_outcomes: &mut Vec<(dive::DiveStrategy, u64, bool)>,
) -> Option<state::IncumbentState> {
    let input = ctx.shared;
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let bounds = worker.relaxation.trail.all_bounds().to_vec();
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    let budget = input.snapshot.policy.heur_mgr.budget_cap(
        hid,
        &input.snapshot.state.metrics,
        input.env.cfg.work.slice.grain.get(),
        &input.env.cfg.heur,
    );

    match hid {
        heuristics::HeuristicId::Rounding => {
            let rreq = rounding::RoundingRequest::new(
                &input.env.ctx.problems.problem,
                &input.env.ctx.problems.structure,
                input.env.ctx.objective.active_level,
                &bounds,
                ctx.relaxed,
            )
            .with_cancel(cancel_atomic);
            let mut frame = worker.runtime.clock.push_frame(budget);
            let out = rounding::Rounding::new().run(&rreq, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                input,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        heuristics::HeuristicId::ShiftPropagate => {
            let sreq = rounding::ShiftRequest::new(
                &input.env.ctx.problems.problem,
                &input.env.ctx.problems.structure,
                input.env.ctx.objective.active_level,
                &bounds,
                ctx.relaxed,
                input.env.cfg.dive.lp_free.rapid_starts,
            )
            .with_cancel(cancel_atomic);
            let mut frame = worker
                .runtime
                .clock
                .push_frame(budget.min(schedule::TREE_SHIFT_BUDGET_CAP));
            let out = rounding::ShiftPropagate::new().run(&sreq, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                input,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        heuristics::HeuristicId::Diving => {
            let strategy = input.snapshot.policy.dive_strategy;
            let dreq = dive::DiveRequest::new(
                &input.env.ctx.problems.problem,
                &input.env.ctx.problems.structure,
                input.env.ctx.objective.active_level,
                strategy,
                &bounds,
                &input.env.cfg.dive,
            )
            .with_guidance(
                input
                    .snapshot
                    .tables
                    .root_primals
                    .as_deref()
                    .map(Vec::as_slice),
                input
                    .snapshot
                    .state
                    .incumbent_values
                    .as_deref()
                    .map(Vec::as_slice),
                Some(&input.snapshot.tables.pseudocosts),
            )
            .with_cutoff_and_cancel(ctx.cutoff, cancel_atomic);
            let dive_budget = budget.max(
                input
                    .env
                    .cfg
                    .dive
                    .pass
                    .budget
                    .saturating_mul(input.env.cfg.dive.pass.grains),
            );
            let mut frame = worker.runtime.clock.push_frame(dive_budget);
            let out = dive::DivingDriver::new().run(
                &dreq,
                &mut worker.relaxation.node_lp,
                Some(ctx.parent_basis),
                &mut frame,
            );
            let spent = frame.finish();
            worker
                .pending
                .metrics
                .record_heur_lp(metrics::Phase::TreeHeuristics, spent);
            let mut found = None;
            let mut eval_spent = 0_u64;
            if let dive::DiveOutcome::Candidate(cand) = out {
                let (inc, ev) = evaluate_heuristic_candidate(
                    worker,
                    input,
                    metrics::Phase::TreeHeuristics,
                    cand,
                    cancel_atomic,
                );
                found = inc;
                eval_spent = ev;
            }
            let ok = found.is_some();
            let total_spent = spent.saturating_add(eval_spent);
            record_slot_heur_delta(heur_delta, hid, total_spent, lp_raw, ok, false);
            dive_outcomes.push((strategy, total_spent, ok));
            found
        }
        heuristics::HeuristicId::CutoffJump => {
            let inc_vals = input.snapshot.state.incumbent_values.as_deref()?;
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
            let jcfg = jump::JumpConfig::default();
            let mut jreq = jump::JumpRequest::new(
                &input.env.ctx.problems.problem,
                input.env.ctx.objective.active_level,
                &bounds,
                &seed,
                jcfg,
            )
            .with_cancel(cancel_atomic);
            if let Some(c) = ctx.cutoff {
                jreq = jreq.with_cutoff(i128::from(c));
            }
            let mut frame = worker.runtime.clock.push_frame(budget);
            let out = jump::CutoffJump::new().run(&jreq, &mut worker.runtime.rng, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                input,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        heuristics::HeuristicId::FeasibilityJump => {
            let seed: Vec<i64> = bounds
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let rv = ctx.relaxed.get(i).copied().unwrap_or(0.0);
                    round_clamped_i64(rv).clamp(b.lower(), b.upper())
                })
                .collect();
            let nnz: u64 = input
                .env
                .ctx
                .problems
                .problem
                .rows()
                .iter()
                .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(0))
                .sum::<u64>()
                .max(1);
            let jcfg = jump::JumpConfig {
                idle_limit: nnz
                    .saturating_mul(32)
                    .clamp(schedule::TREE_WALK_IDLE_MIN, schedule::TREE_WALK_IDLE_MAX),
                sample: 25,
                ..jump::JumpConfig::default()
            };
            let jreq = jump::JumpRequest::new(
                &input.env.ctx.problems.problem,
                input.env.ctx.objective.active_level,
                &bounds,
                &seed,
                jcfg,
            )
            .with_cancel(cancel_atomic);
            let jump_cap = budget
                .max(input.env.cfg.work.slice.grain.get().saturating_mul(64))
                .min(schedule::JUMP_BUDGET_CAP);
            let mut frame = worker.runtime.clock.push_frame(jump_cap);
            let out = jump::FeasibilityJump::new().run(&jreq, &mut worker.runtime.rng, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                input,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        heuristics::HeuristicId::Breakout => {
            let seed: Vec<i64> = bounds
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let rv = ctx.relaxed.get(i).copied().unwrap_or(0.0);
                    round_clamped_i64(rv).clamp(b.lower(), b.upper())
                })
                .collect();
            let breq = jump::BreakoutRequest::new(
                &input.env.ctx.problems.problem,
                input.env.ctx.objective.active_level,
                &bounds,
                &seed,
            )
            .with_cancel(cancel_atomic);
            let mut frame = worker.runtime.clock.push_frame(budget);
            let out = jump::Breakout::new().run(&breq, &mut worker.runtime.rng, &mut frame);
            let spent = frame.finish();
            finish_lp_free_tree_heuristic(
                worker,
                heur_delta,
                input,
                hid,
                (out, spent, lp_raw),
                cancel_atomic,
            )
        }
        _ => None,
    }
}

#[cfg(feature = "vipr")]
fn record_binary_branch_fragment(
    frag: &mut stitch::WorkerProofFragment,
    parent_id: store::NodeId,
    spawned: &[store::NodeRecord],
) -> Result<(), vipr::ViprError> {
    let (Some(c0), Some(c1)) = (spawned.first(), spawned.get(1)) else {
        return Err(vipr::ViprError::UnknownReference);
    };
    let Some(last_delta) = c0.deltas.last() else {
        return Err(vipr::ViprError::UnknownReference);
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
    spawned: &'a [store::NodeRecord],
    pruned_cand: Option<branch::BranchCandidate>,
    allocator: &'a mut store::WorkerNodeAllocator,
}

#[cfg(feature = "vipr")]
fn record_spawn_fragment(
    frag: &mut stitch::WorkerProofFragment,
    ctx: &state::LevelContext,
    snap: &stitch::ViprEpochSnapshot,
    parent_bounds: &stitch::FragmentActiveBounds,
    parent_id: store::NodeId,
    target: SpawnViprTarget<'_>,
) -> Result<(), vipr::ViprError> {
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
            &ctx.problems.problem,
            ctx.objective.active_level,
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
            &ctx.problems.problem,
            ctx.objective.active_level,
            snap,
            &down_bounds,
            down_id,
            vipr::CutoffUsage::Allowed,
        )?;
        let _ = vipr::derive_exact_leaf_into_fragment(
            frag,
            &ctx.problems.problem,
            ctx.objective.active_level,
            snap,
            &up_bounds,
            up_id,
            vipr::CutoffUsage::Allowed,
        )?;
        return Ok(());
    }

    let _ = vipr::derive_exact_leaf_into_fragment(
        frag,
        &ctx.problems.problem,
        ctx.objective.active_level,
        snap,
        parent_bounds,
        parent_id,
        vipr::CutoffUsage::Allowed,
    )?;

    Ok(())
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

const fn submip_kind_to_heur_id(kind: submip::SubMipKind) -> heuristics::HeuristicId {
    match kind {
        submip::SubMipKind::Rins => heuristics::HeuristicId::Rins,
        submip::SubMipKind::Rens | submip::SubMipKind::Fixing => heuristics::HeuristicId::Rens,
        submip::SubMipKind::LocalBranching => heuristics::HeuristicId::LocalBranching,
        submip::SubMipKind::Proximity => heuristics::HeuristicId::Proximity,
    }
}
