//! Deterministic intra-epoch worker tasks, chunked execution, shallow parallel strong
//! branching, root heuristic fanout, and cut synchronization.
//!
//! Every function in this module is strictly deterministic: tie-breaks use canonical indices or
//! [`clock::WorkerId`], work is metered exclusively through [`clock::WorkClock`] and
//! [`clock::ClockFrame`], and zero wall-clock or remaining-budget checks ever influence search
//! decisions.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use milp_core::model::{column, problem, row};
use milp_core::space::{lazy, node as space_node, point, validity};
use milp_core::{clock, domain, row_origin};
use milp_cuts::{cut, pool, round, scheduler, settings as cut_settings};
use milp_exact::number;
use milp_lp::{basis, node as lp_node};

use crate::heur::{diving, lp_free, manager, submip};
use crate::search::{branch, conflict, node_store, state};
use crate::{candidate, config, executive, telemetry};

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

/// Request returned by a shallow node when `frontier_len < workers` and parallel strong
/// branching should scatter unreliable candidates across workers in the next epoch.
#[non_exhaustive]
#[derive(Clone)]
pub struct PendingStrongBranch {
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

/// Unit of work assigned to one logical worker for a single epoch.
#[non_exhaustive]
#[derive(Clone)]
pub enum EpochTask {
    /// Process an open frontier node (or resume a paused node LP task).
    ProcessNode {
        /// Node record to evaluate.
        node: node_store::NodeRecord,
        /// `true` when resuming a paused task already removed from `node_store::paused`.
        resumed: bool,
        /// Whether shallow tree-node cut separation should run if LP solves to fractional optimum.
        run_tree_cuts: bool,
        /// Optional tree heuristic to run if node LP settles fractional.
        tree_heur: Option<manager::HeuristicId>,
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
    pub pseudocosts: branch::PseudocostTable,
    /// Current conflict clause store snapshot (read-only).
    pub conflict_clauses: conflict::ConflictClauseStore,
    /// Current global cut pool snapshot (read-only).
    pub cut_pool: pool::CutPool,
    /// Current global cut scheduler snapshot (read-only).
    pub cut_scheduler: scheduler::CutScheduler,
    /// Current global bound fixings valid at the active level.
    pub global_fixings: Vec<state::GlobalFixing>,
    /// Valid cuts extracted from `cut_pool` at epoch start.
    pub shared_cuts: Vec<(row_origin::RowRef, cut::Cut)>,
    /// Current best incumbent objective value at active level, if any.
    pub incumbent_bound: Option<number::Rational>,
    /// Current best incumbent integer values in working coordinates, if any.
    pub incumbent_values: Option<Vec<i64>>,
    /// Root LP primal vector if available (for `Linesearch` diving).
    pub root_primals: Option<Vec<f64>>,
    /// Live tree bytes at epoch start for distributed `TreeMemoryLimit` guard.
    pub committed_mem_bytes: u64,
    /// Per-worker task assignments indexed by `worker_id.index()`.
    pub tasks: Vec<EpochTask>,
    /// Whether shallow parallel strong branching is permitted on eligible nodes this epoch.
    pub allow_shallow_sb: bool,
    /// Optional cooperative cancellation token.
    pub cancel: Option<clock::CancelToken>,
}

/// Persistent worker slot holding lock-free worker state and any locally minted pool cut refs.
#[non_exhaustive]
pub struct WorkerSlot {
    /// Lock-free worker search state.
    pub state: state::WorkerState,
    /// `RowRef`s minted locally during tree cut rounds that are not yet in `shared.cut_pool`.
    pub local_cut_refs: BTreeSet<row_origin::RowRef>,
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
}

/// Executes `worker_id`'s assigned task inside `slots[worker_id.index()]`.
pub fn execute_worker_task(
    worker_id: clock::WorkerId,
    shared: &EpochSharedInput,
    slots: &[Arc<Mutex<WorkerSlot>>],
) -> Result<EpochWorkerResult, executive::ExecutiveError> {
    let slot_arc = slots.get(worker_id.index()).ok_or_else(|| {
        executive::ExecutiveError::Invariant(milp_core::invariant::Error::new(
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
                    Err(_) | Ok(milp_lp::solver::Tightened::Empty)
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
                for cand in candidates {
                    if cancel_atomic.is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire)) {
                        break;
                    }
                    let res = slot.state.branch_scheduler.probe_candidate(
                        &mut slot.state.node_lp,
                        cand,
                        &req,
                        &mut slot.state.clock,
                    );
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
            let mut local_heur_mgr = manager::HeuristicManager::new();
            let lp_raw = shared.telemetry.node_lp_raw();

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
                    let sprint_out = diving::RootSprint::new().run(
                        &sreq,
                        &mut slot.state.node_lp,
                        &mut local_heur_mgr,
                        &mut slot.state.clock,
                        &mut slot.state.rng,
                    );
                    let spent = slot.state.clock.spent_raw().saturating_sub(before);
                    slot.state
                        .pending_telemetry
                        .record_heur_lp(telemetry::Phase::RootHeuristics, spent);
                    if let diving::DiveOutcome::Candidate(cand) = sprint_out {
                        found_incumbent =
                            evaluate_candidate(shared, cand, &mut slot.state.clock, cancel_atomic);
                    }
                }
                RootHeurRole::Pump => {
                    let mut dive_cfg = shared.cfg.dive;
                    if dive_cfg.pump_mode == crate::config::types::PumpMode::Off {
                        dive_cfg.pump_mode = crate::config::types::PumpMode::Feasibility;
                    }
                    let preq = diving::PumpRequest::new(
                        &shared.ctx.problem,
                        &shared.ctx.structure,
                        shared.ctx.active_level,
                        &dive_cfg,
                    )
                    .with_seed(Some(&relaxed))
                    .with_cancel(cancel_atomic);
                    let budget = local_heur_mgr.budget_cap(
                        manager::HeuristicId::FeasibilityPump,
                        &shared.telemetry,
                        shared.cfg.work.grain.get(),
                        &shared.cfg.heur,
                    );
                    let (spent, _, pump_out) = local_heur_mgr.execute_metered(
                        manager::HeuristicId::FeasibilityPump,
                        &mut slot.state.clock,
                        budget,
                        lp_raw,
                        |frame| {
                            let res = diving::FeasibilityPump::new().run(
                                &preq,
                                &mut slot.state.rng,
                                frame,
                            );
                            let h_out = match &res {
                                diving::DiveOutcome::Candidate(_) => {
                                    manager::HeuristicOutcome::ProducedCandidate
                                }
                                _ => manager::HeuristicOutcome::NoProgress,
                            };
                            (h_out, res)
                        },
                    );
                    slot.state
                        .pending_telemetry
                        .record_heur_lp(telemetry::Phase::RootHeuristics, spent);
                    if let diving::DiveOutcome::Candidate(cand) = pump_out {
                        found_incumbent =
                            evaluate_candidate(shared, cand, &mut slot.state.clock, cancel_atomic);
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
                        shared.incumbent_values.as_deref(),
                        Some(&shared.pseudocosts),
                    )
                    .with_cutoff_and_cancel(cutoff, cancel_atomic);
                    let budget = shared.cfg.dive.budget.max(shared.cfg.work.grain.get());
                    let (spent, _, dive_out) = local_heur_mgr.execute_metered(
                        manager::HeuristicId::Diving,
                        &mut slot.state.clock,
                        budget,
                        lp_raw,
                        |frame| {
                            let res = diving::DivingDriver::new().run(
                                &dreq,
                                &mut slot.state.node_lp,
                                Some(&parent_basis),
                                frame,
                            );
                            let h_out = match &res {
                                diving::DiveOutcome::Candidate(_) => {
                                    manager::HeuristicOutcome::ProducedCandidate
                                }
                                _ => manager::HeuristicOutcome::NoProgress,
                            };
                            (h_out, res)
                        },
                    );
                    slot.state
                        .pending_telemetry
                        .record_heur_lp(telemetry::Phase::RootHeuristics, spent);
                    let mut succeeded = false;
                    if let diving::DiveOutcome::Candidate(cand) = dive_out {
                        found_incumbent =
                            evaluate_candidate(shared, cand, &mut slot.state.clock, cancel_atomic);
                        succeeded = found_incumbent.is_some();
                    }
                    dive_outcomes.push((strategy, spent, succeeded));
                }
                RootHeurRole::LpFreeWalk => {
                    let sreq = lp_free::ShiftRequest::new(
                        &shared.ctx.problem,
                        &shared.ctx.structure,
                        shared.ctx.active_level,
                        &bounds,
                        &relaxed,
                        shared.cfg.dive.rapid_starts,
                    )
                    .with_cancel(cancel_atomic);
                    let budget = shared.cfg.work.grain.get().saturating_mul(8);
                    let (spent_s, _, shift_out) = local_heur_mgr.execute_metered(
                        manager::HeuristicId::ShiftPropagate,
                        &mut slot.state.clock,
                        budget,
                        lp_raw,
                        |frame| {
                            let res = lp_free::ShiftPropagate::new().run(&sreq, frame);
                            let h_out = match &res {
                                lp_free::LpFreeOutcome::Candidate(_) => {
                                    manager::HeuristicOutcome::ProducedCandidate
                                }
                                _ => manager::HeuristicOutcome::NoProgress,
                            };
                            (h_out, res)
                        },
                    );
                    slot.state
                        .pending_telemetry
                        .record_phase(telemetry::Phase::RootHeuristics, spent_s);
                    if let lp_free::LpFreeOutcome::Candidate(cand) = shift_out {
                        found_incumbent =
                            evaluate_candidate(shared, cand, &mut slot.state.clock, cancel_atomic);
                    }
                    if found_incumbent.is_none() {
                        let seed_ints: Vec<i64> = bounds
                            .iter()
                            .enumerate()
                            .map(|(i, b)| {
                                let rv = relaxed.get(i).copied().unwrap_or(0.0).round();
                                let rounded = if rv.is_finite() { rv as i64 } else { b.lower() };
                                rounded.clamp(b.lower(), b.upper())
                            })
                            .collect();
                        let freq = lp_free::JumpRequest::new(
                            &shared.ctx.problem,
                            shared.ctx.active_level,
                            &bounds,
                            &seed_ints,
                            lp_free::JumpConfig::default(),
                        )
                        .with_cancel(cancel_atomic);
                        let (spent_f, _, jump_out) = local_heur_mgr.execute_metered(
                            manager::HeuristicId::FeasibilityJump,
                            &mut slot.state.clock,
                            budget,
                            lp_raw,
                            |frame| {
                                let res = lp_free::FeasibilityJump::new().run(
                                    &freq,
                                    &mut slot.state.rng,
                                    frame,
                                );
                                let h_out = match &res {
                                    lp_free::LpFreeOutcome::Candidate(_) => {
                                        manager::HeuristicOutcome::ProducedCandidate
                                    }
                                    _ => manager::HeuristicOutcome::NoProgress,
                                };
                                (h_out, res)
                            },
                        );
                        slot.state
                            .pending_telemetry
                            .record_phase(telemetry::Phase::RootHeuristics, spent_f);
                        if let lp_free::LpFreeOutcome::Candidate(cand) = jump_out {
                            found_incumbent = evaluate_candidate(
                                shared,
                                cand,
                                &mut slot.state.clock,
                                cancel_atomic,
                            );
                        }
                    }
                }
            }

            for id in manager::HeuristicId::ALL {
                if let Some(dst) = slot.heur_delta.ledgers.get_mut(id.index()) {
                    *dst = *local_heur_mgr.ledger(id);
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
                slot.submip_session =
                    submip::SubMipRunner::new().start_session(&nspec, &shared.cfg, total_budget);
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
                        found_incumbent = evaluate_candidate(
                            shared,
                            candidate::CandidatePoint::ReducedIntegral(point),
                            &mut slot.state.clock,
                            cancel_atomic,
                        );
                        let outcome = if found_incumbent.is_some() {
                            manager::HeuristicOutcome::FoundIncumbent
                        } else {
                            manager::HeuristicOutcome::ProducedCandidate
                        };
                        if let Some(slot_l) = slot.heur_delta.ledgers.get_mut(hid.index()) {
                            slot_l.record(session.total_spent_raw(), lp_raw, outcome);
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
            })
        }
        EpochTask::ProcessNode {
            node,
            resumed,
            run_tree_cuts,
            tree_heur,
        } => process_node_in_epoch(slot, node, resumed, run_tree_cuts, tree_heur, shared),
    }
}

fn process_node_in_epoch(
    slot: &mut WorkerSlot,
    mut node: node_store::NodeRecord,
    resumed: bool,
    run_tree_cuts: bool,
    tree_heur: Option<manager::HeuristicId>,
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
        });
    }

    let mut local_clauses = shared.conflict_clauses.clone();
    let mut local_pseudocosts = shared.pseudocosts.clone();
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
    for fixing in &shared.global_fixings {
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
                Ok(milp_lp::solver::Tightened::Empty)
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
                    Ok(milp_lp::solver::Tightened::Empty)
                )
            {
                domain_empty = true;
                break;
            }
        }
    }

    if !domain_empty
        && slot
            .state
            .propagate_activity(&shared.ctx, 65_536, node.depth)
            == milp_lp::propagation::activity::PropagationVerdict::Empty
    {
        domain_empty = true;
    }

    if !domain_empty
        && shared.cfg.conflict.clauses.is_on()
        && matches!(
            local_clauses.propagate(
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
        slot.state.pending_telemetry.nodes_processed = slot
            .state
            .pending_telemetry
            .nodes_processed
            .saturating_add(1);
        slot.state.pending_telemetry.nodes_pruned =
            slot.state.pending_telemetry.nodes_pruned.saturating_add(1);
        let mut out = slot.state.flush_epoch_output();
        if !resumed {
            out.completed_nodes.push(node.id);
        }
        return Ok(EpochWorkerResult {
            output: out,
            probe_results: Vec::new(),
            pending_sb: None,
            heur_delta: slot.heur_delta,
            dive_outcomes,
            paused_node: None,
            paused_submip: false,
        });
    }

    if let Some(snap) = &node.basis {
        let _ = slot.state.node_lp.load_basis(snap);
    }

    let cutoff = shared
        .incumbent_bound
        .as_ref()
        .and_then(|inc| shared.ctx.cutoff_config.safe_lp_cutoff(inc));

    let mut req = lp_node::NodeSolveRequest::default();
    let chunk_pivots = if shared.tasks.len() > 1 {
        shared.cfg.lp.max_node_pivots.get().min(2_500)
    } else {
        shared.cfg.lp.max_node_pivots.get()
    };
    req.pivot_limit = milp_lp::solver::PivotLimit::new(chunk_pivots);
    req.cutoff = cutoff;
    req.bound_policy = lp_node::BoundEvaluationPolicy::Each;

    let lp_before = slot.state.clock.spent_raw();
    let mut lp_outcome =
        slot.state
            .node_lp
            .solve_with_cancel(req, &mut slot.state.clock, cancel_atomic)?;
    let lp_spent = slot.state.clock.spent_raw().saturating_sub(lp_before);
    slot.state.pending_telemetry.record_node_lp(lp_spent);

    // Optional tree cutting-plane separation at shallow nodes.
    if run_tree_cuts
        && matches!(lp_outcome, lp_node::NodeOutcome::Optimal { .. })
        && shared.cfg.cuts.enabled.is_on()
        && !shared.cfg.certified.is_on()
        && slot.state.clock.spent_raw().saturating_sub(epoch_start_raw) < slice_cap
    {
        let mut local_pool = shared.cut_pool.clone();
        let existing_len = shared.cut_pool.get(row_origin::PoolRef::new(0));
        let _ = existing_len;
        let round_driver = round::CutRound::new();
        let mut cut_settings = shared.cfg.cuts.to_cut_settings();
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
            let lp_re_before = slot.state.clock.spent_raw();
            lp_outcome =
                slot.state
                    .node_lp
                    .solve_with_cancel(req, &mut slot.state.clock, cancel_atomic)?;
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
        }
        lp_node::NodeOutcome::Cutoff { .. } => {
            slot.state.pending_telemetry.nodes_processed = slot
                .state
                .pending_telemetry
                .nodes_processed
                .saturating_add(1);
            slot.state.pending_telemetry.nodes_pruned =
                slot.state.pending_telemetry.nodes_pruned.saturating_add(1);
        }
        lp_node::NodeOutcome::Unsolved {
            cause, safe_bound, ..
        } => {
            let lb = safe_bound
                .map(|b| b.max(node.lower_bound.clone()))
                .unwrap_or_else(|| node.lower_bound.clone());
            let elapsed_slice = slot.state.clock.spent_raw().saturating_sub(epoch_start_raw);
            let should_pause = cause == lp_node::NodeUnsolvedCause::Cancelled
                || (cause == lp_node::NodeUnsolvedCause::Budget && elapsed_slice >= slice_cap);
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
                slot.state.pending_telemetry.nodes_processed = slot
                    .state
                    .pending_telemetry
                    .nodes_processed
                    .saturating_add(1);
            }
        }
        lp_node::NodeOutcome::Optimal {
            objective_approx,
            safe_bound,
            primals_approx,
            ..
        } => {
            let node_lb = safe_bound
                .map(|b| b.max(node.lower_bound.clone()))
                .unwrap_or_else(|| node.lower_bound.clone());

            let dominated = shared.incumbent_bound.as_ref().is_some_and(|inc| {
                match shared.ctx.cutoff_config.position {
                    milp_core::model::level::Position::Earlier => node_lb >= *inc,
                    milp_core::model::level::Position::Last => {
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
            } else {
                let cands = {
                    let Some(iter) = slot.state.node_lp.iterate() else {
                        slot.state.trail.undo(trail_mark);
                        let _ = slot.state.node_lp.undo(lp_mark);
                        let mut out = slot.state.flush_epoch_output();
                        if !resumed {
                            out.completed_nodes.push(node.id);
                        }
                        return Ok(EpochWorkerResult {
                            output: out,
                            probe_results: Vec::new(),
                            pending_sb: None,
                            heur_delta: slot.heur_delta,
                            dive_outcomes,
                            paused_node: None,
                            paused_submip: false,
                        });
                    };
                    let frac_ppm = compute_fractionality_ppm(&shared.ctx.problem, &primals_approx);
                    slot.state
                        .pending_telemetry
                        .record_fractionality_ppm(frac_ppm);
                    slot.state.branch_scheduler.collect_candidates(
                        &shared.ctx.problem,
                        &iter,
                        &slot.state.trail,
                    )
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
                    let (inc_opt, lazy_rows) = evaluate_candidate_with_lazy(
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
                        slot.state.pending_telemetry.nodes_processed = slot
                            .state
                            .pending_telemetry
                            .nodes_processed
                            .saturating_add(1);
                        slot.state.pending_telemetry.nodes_pruned =
                            slot.state.pending_telemetry.nodes_pruned.saturating_add(1);
                    } else if !lazy_rows.is_empty() {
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
                    } else {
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
                        && slot.state.clock.spent_raw().saturating_sub(epoch_start_raw) < slice_cap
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
                    let sb_batch = if shared.allow_shallow_sb {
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

                    if !sb_batch.is_empty() && shared.tasks.len() > 1 {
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
                        let choice = slot.state.branch_scheduler.select_branch(
                            &mut slot.state.node_lp,
                            &cands,
                            &branch_req,
                            &mut local_pseudocosts,
                            &mut slot.state.clock,
                        );
                        let sb_spent = slot.state.clock.spent_raw().saturating_sub(sb_before);
                        slot.state
                            .pending_telemetry
                            .record_phase(telemetry::Phase::StrongBranching, sb_spent);
                        slot.state.pending_telemetry.nodes_processed = slot
                            .state
                            .pending_telemetry
                            .nodes_processed
                            .saturating_add(1);

                        spawn_from_choice(
                            choice,
                            SpawnParent {
                                parent: &node,
                                node_lb,
                                parent_obj: objective_approx,
                                parent_basis,
                            },
                            &local_pseudocosts,
                            &mut slot.state,
                            &mut spawned_nodes,
                        );
                    }
                }
            }
        }
        _ => {
            slot.state.pending_telemetry.nodes_processed = slot
                .state
                .pending_telemetry
                .nodes_processed
                .saturating_add(1);
        }
    }

    slot.state.trail.undo(trail_mark);
    let _ = slot.state.node_lp.undo(lp_mark);

    let mut out = slot.state.flush_epoch_output();
    out.incumbent = out_incumbent;
    out.spawned_nodes = spawned_nodes;
    out.cuts = emitted_cuts;
    out.paused_task = paused_task;
    if out.paused_task.is_none() && !resumed {
        out.completed_nodes.push(node.id);
    }

    Ok(EpochWorkerResult {
        output: out,
        probe_results: Vec::new(),
        pending_sb,
        heur_delta: slot.heur_delta,
        dive_outcomes,
        paused_node,
        paused_submip: false,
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
    let mut needs_rebuild = false;
    for &(rref, _) in &shared.shared_cuts {
        if slot.local_cut_refs.contains(&rref) {
            needs_rebuild = true;
            break;
        }
    }
    if needs_rebuild {
        let lp_opts = shared.cfg.lp.to_lp_options();
        slot.state.node_lp = lp_node::NodeLp::new(Arc::clone(&shared.ctx.problem), lp_opts)?;
        slot.local_cut_refs.clear();
    }

    let mut to_deactivate = Vec::new();
    let mut active_set = BTreeSet::new();
    for ac in slot.state.node_lp.active_cuts_list() {
        let keep = !slot.local_cut_refs.contains(&ac.row_ref)
            && ac.validity.reach().holds_at(shared.ctx.active_level)
            && ac.validity.holds_along(lineage);
        if !keep {
            to_deactivate.push(ac.row_ref);
        } else {
            active_set.insert(ac.row_ref);
        }
    }
    if !to_deactivate.is_empty() {
        let _ = slot.state.node_lp.deactivate_cuts(&to_deactivate);
    }

    let mut to_reactivate = Vec::new();
    for (rref, cut) in &shared.shared_cuts {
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

    Ok(())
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
    let mut local_mgr = manager::HeuristicManager::new();
    let lp_raw = shared.telemetry.node_lp_raw();
    let budget = local_mgr.budget_cap(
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
            let (spent, _, out) =
                local_mgr.execute_metered(hid, &mut slot.state.clock, budget, lp_raw, |frame| {
                    let res = lp_free::Rounding::new().run(&rreq, frame);
                    let h = match &res {
                        lp_free::LpFreeOutcome::Candidate(_) => {
                            manager::HeuristicOutcome::ProducedCandidate
                        }
                        _ => manager::HeuristicOutcome::NoProgress,
                    };
                    (h, res)
                });
            slot.state
                .pending_telemetry
                .record_phase(telemetry::Phase::TreeHeuristics, spent);
            if let lp_free::LpFreeOutcome::Candidate(cand) = out {
                found = evaluate_candidate(shared, cand, &mut slot.state.clock, cancel_atomic);
            }
        }
        manager::HeuristicId::Diving => {
            let strategy = diving::DiveStrategy::Fractional;
            let dreq = diving::DiveRequest::new(
                &shared.ctx.problem,
                &shared.ctx.structure,
                shared.ctx.active_level,
                strategy,
                &bounds,
                &shared.cfg.dive,
            )
            .with_guidance(
                shared.root_primals.as_deref(),
                shared.incumbent_values.as_deref(),
                Some(&shared.pseudocosts),
            )
            .with_cutoff_and_cancel(cutoff, cancel_atomic);
            let (spent, _, out) =
                local_mgr.execute_metered(hid, &mut slot.state.clock, budget, lp_raw, |frame| {
                    let res = diving::DivingDriver::new().run(
                        &dreq,
                        &mut slot.state.node_lp,
                        Some(parent_basis),
                        frame,
                    );
                    let h = match &res {
                        diving::DiveOutcome::Candidate(_) => {
                            manager::HeuristicOutcome::ProducedCandidate
                        }
                        _ => manager::HeuristicOutcome::NoProgress,
                    };
                    (h, res)
                });
            slot.state
                .pending_telemetry
                .record_heur_lp(telemetry::Phase::TreeHeuristics, spent);
            let mut ok = false;
            if let diving::DiveOutcome::Candidate(cand) = out {
                found = evaluate_candidate(shared, cand, &mut slot.state.clock, cancel_atomic);
                ok = found.is_some();
            }
            dive_outcomes.push((strategy, spent, ok));
        }
        _ => {}
    }

    if let Some(dst) = slot.heur_delta.ledgers.get_mut(hid.index()) {
        *dst = *local_mgr.ledger(hid);
    }

    found
}

/// Evaluates a candidate through [`candidate::CandidateEvaluator`] and returns both any
/// accepted [`state::IncumbentState`] and any globally valid lazy rows separated during evaluation.
pub fn evaluate_candidate_with_lazy(
    shared: &EpochSharedInput,
    cand: candidate::CandidatePoint,
    work_clock: &mut clock::WorkClock,
    cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
) -> (Option<state::IncumbentState>, Vec<(lazy::Id, row::Row)>) {
    let mut eval_ctx = candidate::EvaluationContext::new(
        &shared.ctx.original_problem,
        &shared.ctx.postsolve,
        shared.ctx.active_level,
    )
    .with_held(&shared.ctx.held_limits)
    .with_cancel(cancel_atomic);
    if let (Some(rm), Some(rs)) = (&shared.ctx.raw_model, &shared.ctx.rescale) {
        eval_ctx = eval_ctx.with_raw(rm, rs);
    }
    if let Some(inc) = &shared.incumbent_bound {
        let rule = match shared.ctx.cutoff_config.position {
            milp_core::model::level::Position::Earlier => candidate::CutoffRule::AtMost,
            milp_core::model::level::Position::Last => candidate::CutoffRule::AtMost,
        };
        eval_ctx = eval_ctx.with_cutoff(inc.clone(), rule);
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
        ),
        candidate::EvaluationOutcome::Rejected {
            violated_lazy_rows, ..
        } => (None, violated_lazy_rows),
    }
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
    }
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

fn round_clamped_i64(val: f64) -> i64 {
    if !val.is_finite() {
        return 0;
    }
    let r = val.round();
    if r <= (i64::MIN as f64) {
        i64::MIN
    } else if r >= (i64::MAX as f64) {
        i64::MAX
    } else {
        r as i64
    }
}

const fn submip_kind_to_heur_id(kind: submip::SubMipKind) -> manager::HeuristicId {
    match kind {
        submip::SubMipKind::Rins => manager::HeuristicId::Rins,
        submip::SubMipKind::Rens => manager::HeuristicId::Rens,
        submip::SubMipKind::LocalBranching => manager::HeuristicId::LocalBranching,
        submip::SubMipKind::Proximity => manager::HeuristicId::Proximity,
    }
}
