//! Per-worker node batch execution, generation-stamped cut delta sync, clause delta sync,
//! and metered tree heuristics.

use std::sync::Arc;

use milp_core::{check, clock, domain, space};
use milp_exact::number;

use crate::branch::{self, candidate, reduced_costs, state, store, worker};
#[cfg(feature = "vipr")]
use crate::cert::{self, leaf as cert_leaf, stitch};
use crate::cuts::{cut, pool, round};
use crate::heur::{self, dive, ledger, suite};
use crate::kernel::{conflict, metrics};
use crate::lp_bridge::{basis, direct, session};
use crate::policy;
use crate::search;
use crate::search::epoch;

const MAX_LOCAL_NODES_WITH_INC: usize = 12;
const MAX_LOCAL_NODES_PRE_INC: usize = 5;

/// Output produced by one worker task execution within a barrier epoch.
pub(crate) struct WorkerTaskResult {
    pub(crate) worker_id: clock::WorkerId,
    pub(crate) epoch_delta: worker::WorkerEpochDelta,
    pub(crate) spawned: Vec<store::StoredNode>,
    pub(crate) paused_task: Option<epoch::PausedNodeRecord>,
    pub(crate) candidates: Vec<search::IncumbentRecord>,
    pub(crate) separated_cuts: Vec<cut::Cut>,
    pub(crate) heur_ledger: heur::HeuristicLedger,
    pub(crate) last_primals: Option<Vec<f64>>,
    pub(crate) clock_delta: clock::ClockDelta,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_fragment: Option<stitch::WorkerProofFragment>,
}

/// Persistent worker-local synchronization cursor and solver state across epochs.
pub(crate) struct WorkerSlot {
    pub(crate) lowered: Arc<direct::LoweredModel>,
    pub(crate) state: worker::WorkerState,
    pub(crate) heur_suite: suite::HeurSuite,
    pub(crate) worker_cuts: Vec<pool::WorkerCutRecord>,
    pub(crate) synced_cuts_rev: u64,
    pub(crate) local_clauses: conflict::ConflictStore,
    pub(crate) synced_clauses_rev: u64,
    pub(crate) local_pool: pool::CutPool,
    pub(crate) synced_local_pool_rev: u64,
    pub(crate) synced_pseudocost_rev: u64,
    pub(crate) synced_incumbent_rev: u64,
    pub(crate) synced_heur_rev: u64,
    pub(crate) last_dual_bound_f64: Option<f64>,
}

impl WorkerSlot {
    /// Initializes a worker slot from shared level context and policy.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "convenience wrapper used in tests when no pre-lowered LP exists"
        )
    )]
    pub(crate) fn new(
        worker_id: clock::WorkerId,
        ctx: &state::LevelContext,
        mip_policy: &policy::MipPolicy,
        epoch_gen: u32,
    ) -> Result<Self, search::SearchError> {
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model)?);

        Self::new_with_lowered(worker_id, ctx, lowered, None, mip_policy, epoch_gen)
    }

    /// Initializes a worker slot reusing a shared pre-lowered LP model and optional warm root basis.
    pub(crate) fn new_with_lowered(
        worker_id: clock::WorkerId,
        ctx: &state::LevelContext,
        lowered: Arc<direct::LoweredModel>,
        warm_basis: Option<&basis::BasisState>,
        mip_policy: &policy::MipPolicy,
        epoch_gen: u32,
    ) -> Result<Self, search::SearchError> {
        let seed = 0x9e37_79b9_7f4a_7c15_u64 ^ u64::from(worker_id.get());
        let state = worker::WorkerState::from_context_with_lowered(
            ctx,
            Arc::clone(&lowered),
            *mip_policy,
            worker_id,
            seed,
            epoch_gen,
        )?;
        let mut heur_suite = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
        heur_suite.set_lowered_model(Some(Arc::clone(&lowered)));
        heur_suite.set_warm_basis(warm_basis.cloned());
        let local_clauses = conflict::ConflictStore::from_policy(&mip_policy.kernel);
        let local_pool = pool::CutPool::with_capacity(
            usize::try_from(mip_policy.cuts.pool_capacity.get()).unwrap_or(4_096),
        );

        Ok(Self {
            lowered,
            state,
            heur_suite,
            worker_cuts: Vec::new(),
            synced_cuts_rev: 0,
            local_clauses,
            synced_clauses_rev: 0,
            local_pool,
            synced_local_pool_rev: 0,
            synced_pseudocost_rev: 0,
            synced_incumbent_rev: 0,
            synced_heur_rev: 0,
            last_dual_bound_f64: None,
        })
    }
}

/// Shared immutable epoch snapshot distributed to workers (`Send + Sync`).
pub(crate) struct EpochSharedView {
    pub(crate) ctx: Arc<state::LevelContext>,
    pub(crate) mip_policy: policy::MipPolicy,
    pub(crate) shared_pool: Arc<pool::CutPool>,
    pub(crate) pool_rev: u64,
    pub(crate) shared_clauses: Arc<conflict::ConflictStore>,
    pub(crate) clauses_rev: u64,
    pub(crate) shared_pseudocosts: Arc<branch::PseudocostTable>,
    pub(crate) pseudocost_rev: u64,
    pub(crate) global_fixings: Arc<Vec<reduced_costs::GlobalFixing>>,
    pub(crate) incumbent_bound: Option<number::Rational>,
    pub(crate) incumbent_kernel_cand: Option<Arc<heur::PrimalCandidate>>,
    pub(crate) incumbent_rev: u64,
    pub(crate) incumbent_rank: Option<space::Rank>,
    pub(crate) held_limits: Arc<Vec<number::Rational>>,
    pub(crate) heur_ledger: Arc<heur::HeuristicLedger>,
    pub(crate) heur_ledger_rev: u64,
    pub(crate) topology: worker::ExecutionTopology,
    pub(crate) root_primals: Option<Arc<Vec<f64>>>,
    pub(crate) nodes_explored: u64,
    pub(crate) epoch_index: u64,
    pub(crate) metrics: metrics::Metrics,
    pub(crate) level_sub_ticks_at_epoch_start: u64,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_snapshot: Option<Arc<stitch::ViprEpochSnapshot>>,
}

/// Executes a single worker's epoch assignment cleanly under `DetClock::push_frame_sub_ticks`,
/// synchronizing generation-stamped cuts, learned clauses, pseudocosts, and metered tree heuristics.
pub(crate) fn execute_worker_assignment(
    slot: &mut WorkerSlot,
    assignment: &epoch::WorkerEpochAssignment,
    view: &EpochSharedView,
    cancel: Option<&clock::CancelToken>,
) -> Result<WorkerTaskResult, search::SearchError> {
    let worker_id = assignment.worker_id;
    let epoch_gen = u32::try_from(
        view.epoch_index
            .saturating_mul(1_024)
            .saturating_add(worker_id.index() as u64)
            .saturating_add(1),
    )
    .unwrap_or(u32::MAX);
    slot.state.runtime.node_allocator.reset_epoch(epoch_gen, 1);

    let mut heur_ledger = heur::HeuristicLedger::new();
    let mut spawned = Vec::new();
    let mut paused_task = None;
    let mut candidates = Vec::new();
    let mut separated_cuts = Vec::new();
    let mut last_primals = None;

    sync_worker_pool_cuts(slot, view)?;
    sync_worker_epoch_state(slot, view);

    let active_node_id = assignment.node.as_ref().map(|n| n.id);
    #[cfg(feature = "vipr")]
    let mut vipr_frag = view
        .vipr_snapshot
        .as_ref()
        .map(|snap| snap.start_builder(worker_id, active_node_id));
    #[cfg(not(feature = "vipr"))]
    let _ = active_node_id;

    match assignment.kind {
        search::EpochTaskKind::NodeBatch | search::EpochTaskKind::StrongBranchProbe => {
            if let Some(root_node) = assignment.node.clone() {
                let use_batch = matches!(view.topology, worker::ExecutionTopology::Parallel)
                    && assignment.kind == search::EpochTaskKind::NodeBatch
                    && view.mip_policy.cert.mode != policy::CertifiedMode::Vipr;
                let max_local_nodes = if !use_batch {
                    1
                } else if view.incumbent_bound.is_some() {
                    MAX_LOCAL_NODES_WITH_INC
                } else {
                    MAX_LOCAL_NODES_PRE_INC
                };
                let batch_start = slot.state.runtime.clock.spent_sub_ticks();
                let mut local_queue = vec![root_node];
                let mut local_nodes_run = 0_usize;
                let mut tree_heur_ran = false;

                while let Some(mut node) = local_queue.pop() {
                    let cuts_on_node = view.mip_policy.cuts.enabled.is_on()
                        && view.mip_policy.cert.mode != policy::CertifiedMode::Vipr
                        && node.tree.depth <= view.mip_policy.cuts.node_max_depth.get()
                        && if local_nodes_run == 0 {
                            assignment.apply_tree_cuts
                        } else {
                            let mut combined = view.metrics.clone();
                            combined.merge_delta(&slot.state.pending.metrics);
                            epoch::tree_cuts_budget_allows(&combined, &view.mip_policy.cuts)
                        };
                    let tree_cuts_switch = if cuts_on_node {
                        if slot.synced_local_pool_rev != view.pool_rev {
                            slot.local_pool = (*view.shared_pool).clone();
                            slot.synced_local_pool_rev = view.pool_rev;
                        }
                        policy::Switch::On
                    } else {
                        policy::Switch::Off
                    };
                    let spec = worker::NodeRunSpec {
                        ctx: &view.ctx,
                        global_fixings: view.global_fixings.as_slice(),
                        incumbent_bound: view.incumbent_bound.as_ref(),
                        incumbent_rank: view.incumbent_rank.as_ref(),
                        held_limits: view.held_limits.as_slice(),
                        topology: view.topology,
                        tree_cuts_enabled: tree_cuts_switch,
                        metrics: Some(&view.metrics),
                    };
                    let mut tables = worker::NodeStepTables {
                        clauses: Some(&mut slot.local_clauses),
                        cut_pool: tree_cuts_switch.is_on().then_some(&mut slot.local_pool),
                        cancel: cancel.map(clock::CancelToken::as_atomic),
                    };

                    let step_res =
                        match worker::run_node_step(&spec, &mut node, &mut slot.state, &mut tables)
                        {
                            Ok(res) => res,
                            Err(branch::BranchError::Stopped { .. }) => {
                                if local_nodes_run == 0 {
                                    paused_task = Some(epoch::PausedNodeRecord {
                                        task: store::PausedTask::new(
                                            worker_id,
                                            node.id,
                                            node.bound.lower.clone(),
                                            node.tree.depth,
                                            node.tree.generation,
                                            store::PausedTaskKind::NodeLp,
                                        ),
                                        node,
                                    });
                                } else {
                                    local_queue.push(node);
                                }
                                break;
                            }
                            Err(err) => return Err(err.into()),
                        };
                    local_nodes_run = local_nodes_run.saturating_add(1);
                    let is_branched =
                        matches!(step_res.kind, worker::NodeStepKind::Branched { .. });

                    if !step_res.emitted_cuts.is_empty() {
                        separated_cuts.extend(step_res.emitted_cuts);
                    }
                    if step_res.last_primals.is_some() {
                        last_primals = step_res.last_primals;
                    }

                    let mut found_candidate = false;
                    let mut step_paused = false;
                    match step_res.kind {
                        worker::NodeStepKind::IntegralAccepted {
                            incumbent,
                            children,
                        } => {
                            if let Some(rec) = incumbent_from_eval_candidate(
                                &view.ctx,
                                &incumbent.candidate,
                                heur::CandidateSource::Rounding,
                                policy::HeuristicSlot::GLOBAL,
                                view.nodes_explored,
                                view.level_sub_ticks_at_epoch_start,
                            ) {
                                if let Some(crushed) =
                                    super::commit::crush_incumbent_for_pool(&view.ctx, &rec)
                                {
                                    let _ = slot
                                        .heur_suite
                                        .pool
                                        .insert(&view.ctx.problems.kernel_model, crushed);
                                }
                                candidates.push(rec);
                                found_candidate = true;
                            }
                            for child in children.into_iter().rev() {
                                local_queue.push(child);
                            }
                        }
                        worker::NodeStepKind::LazyReenqueue { child } => {
                            local_queue.push(child);
                        }
                        worker::NodeStepKind::Branched { children, .. } => {
                            for child in children.into_iter().rev() {
                                local_queue.push(child);
                            }
                        }
                        worker::NodeStepKind::Paused { task, updated_node } => {
                            step_paused = true;
                            if local_nodes_run == 1 {
                                paused_task = Some(epoch::PausedNodeRecord {
                                    task,
                                    node: updated_node,
                                });
                            } else {
                                local_queue.push(updated_node);
                            }
                        }
                        worker::NodeStepKind::DomainCrossed
                        | worker::NodeStepKind::Narrowed
                        | worker::NodeStepKind::ClosedInfeasible
                        | worker::NodeStepKind::ClosedCutoff
                        | worker::NodeStepKind::ClosedDominated
                        | worker::NodeStepKind::IntegralRejected => {}
                    }

                    if let Some(ref lb) = node.bound.lower {
                        let lb_f = lb.to_f64_lossy();
                        if lb_f.is_finite() {
                            slot.last_dual_bound_f64 =
                                Some(slot.last_dual_bound_f64.map_or(lb_f, |prev| prev.max(lb_f)));
                        }
                    }

                    if !tree_heur_ran
                        && let Some(heur_slot) = assignment.tree_heur
                        && is_branched
                        && !step_paused
                        && view.mip_policy.heur.enabled.is_on()
                        && view.mip_policy.cert.mode != policy::CertifiedMode::Vipr
                    {
                        tree_heur_ran = true;
                        let tree_budget = compute_tree_heur_budget(view, heur_slot);
                        let mut out = run_tree_heur_pass(
                            slot,
                            view,
                            heur_slot,
                            last_primals.as_deref(),
                            node.bound.lower.as_ref(),
                            tree_budget,
                            cancel,
                        )?;
                        heur_ledger.merge_barrier_delta(&out.ledger);
                        candidates.append(&mut out.candidates);
                    }

                    #[cfg(feature = "vipr")]
                    if let Some(ref mut frag) = vipr_frag
                        && paused_task.is_none()
                    {
                        record_node_step_vipr(
                            frag,
                            &view.ctx,
                            &view.mip_policy,
                            &node,
                            &local_queue,
                            &mut slot.state.runtime.clock,
                        )?;
                    }

                    if !use_batch
                        || found_candidate
                        || step_paused
                        || local_nodes_run >= max_local_nodes
                        || slot
                            .state
                            .runtime
                            .clock
                            .spent_sub_ticks()
                            .saturating_sub(batch_start)
                            >= assignment.work_cap_sub_ticks
                        || clock::CancelToken::any_cancelled(cancel)
                    {
                        break;
                    }
                }
                spawned.extend(local_queue);
            }
        }
        search::EpochTaskKind::HeuristicSlot(heur_slot) => {
            if view.mip_policy.heur.enabled.is_on()
                && view.mip_policy.cert.mode != policy::CertifiedMode::Vipr
            {
                let tree_budget = compute_tree_heur_budget(view, heur_slot);
                let mut out =
                    run_tree_heur_pass(slot, view, heur_slot, None, None, tree_budget, cancel)?;
                heur_ledger.merge_barrier_delta(&out.ledger);
                candidates.append(&mut out.candidates);
            }
        }
    }

    let epoch_delta = slot.state.flush_epoch_output();
    let clock_delta = slot.state.runtime.clock.take_delta();

    Ok(WorkerTaskResult {
        worker_id,
        epoch_delta,
        spawned,
        paused_task,
        candidates,
        separated_cuts,
        heur_ledger,
        last_primals,
        clock_delta,
        #[cfg(feature = "vipr")]
        vipr_fragment: vipr_frag.map(stitch::FragmentBuilder::finish),
    })
}

struct TreeHeurOutput {
    ledger: heur::HeuristicLedger,
    candidates: Vec<search::IncumbentRecord>,
}

fn sync_worker_epoch_state(slot: &mut WorkerSlot, view: &EpochSharedView) {
    if slot.synced_clauses_rev != view.clauses_rev {
        slot.local_clauses = (*view.shared_clauses).clone();
        slot.synced_clauses_rev = view.clauses_rev;
    }
    if slot.synced_pseudocost_rev != view.pseudocost_rev {
        *slot.state.policies.branch_selector.table_mut() = (*view.shared_pseudocosts).clone();
        slot.synced_pseudocost_rev = view.pseudocost_rev;
    }
    if slot.synced_incumbent_rev != view.incumbent_rev
        || (slot.heur_suite.pool.best().is_none() && view.incumbent_kernel_cand.is_some())
    {
        if let Some(ref cand) = view.incumbent_kernel_cand {
            let _ = slot
                .heur_suite
                .pool
                .insert(&view.ctx.problems.kernel_model, (**cand).clone());
        }
        slot.synced_incumbent_rev = view.incumbent_rev;
    }
    if slot.last_dual_bound_f64.is_none()
        && let Some(ref root_p) = view.root_primals
    {
        let lb_f = eval_relaxed_obj_f64(&view.ctx.problems.kernel_model, root_p);
        if lb_f.is_finite() {
            slot.last_dual_bound_f64 = Some(lb_f);
        }
    }
    if slot.synced_heur_rev != view.heur_ledger_rev {
        slot.heur_suite.ledger = *view.heur_ledger;
        slot.synced_heur_rev = view.heur_ledger_rev;
    }
}

fn eval_relaxed_obj_f64(km: &crate::kernel::model::Model, primals: &[f64]) -> f64 {
    let Some(level0) = km.levels().first() else {
        return 0.0;
    };
    let mut acc = level0.offset as f64;
    for term in km.level_terms(0) {
        if let Some(&x) = primals.get(term.column.slot())
            && x.is_finite()
        {
            acc += (term.coeff as f64) * x;
        }
    }
    acc
}

fn classify_real_gap_status(
    incumbent_bound: Option<&number::Rational>,
    dual_bound_f64: Option<f64>,
    ledger_policy: &policy::LedgerPolicy,
) -> heur::GapStatus {
    let Some(inc) = incumbent_bound else {
        return heur::GapStatus::NoIncumbent;
    };
    let Some(lb_f) = dual_bound_f64 else {
        return heur::GapStatus::Wide;
    };
    let ub_f = inc.to_f64_lossy();
    if !ub_f.is_finite() || !lb_f.is_finite() {
        return heur::GapStatus::Wide;
    }
    let gap_val = ub_f - lb_f;
    let denom = ub_f.abs().max(lb_f.abs()).max(1e-9);
    let rel_pm = ((gap_val / denom) * 1_000.0).round();
    let signed_pm = if rel_pm >= (i64::MAX as f64) {
        i64::MAX
    } else if rel_pm <= (i64::MIN as f64) {
        i64::MIN
    } else {
        rel_pm as i64
    };

    heur::GapStatus::from_signed_gap_per_mille(signed_pm.max(0), ledger_policy)
}

fn run_tree_heur_pass(
    slot: &mut WorkerSlot,
    view: &EpochSharedView,
    heur_slot: policy::HeuristicSlot,
    node_primals: Option<&[f64]>,
    node_lower_bound: Option<&number::Rational>,
    budget_sub_ticks: u64,
    cancel: Option<&clock::CancelToken>,
) -> Result<TreeHeurOutput, search::SearchError> {
    let mut out = TreeHeurOutput {
        ledger: heur::HeuristicLedger::new(),
        candidates: Vec::new(),
    };
    let relaxed = node_primals
        .map(|p| space::Relaxed::new(p.to_vec()))
        .or_else(|| {
            view.root_primals
                .as_ref()
                .map(|p| space::Relaxed::new((**p).clone()))
        });
    let dual_bound_f64 = node_lower_bound
        .map(number::Rational::to_f64_lossy)
        .filter(|v| v.is_finite())
        .or(slot.last_dual_bound_f64)
        .or_else(|| {
            view.root_primals
                .as_deref()
                .map(|p| eval_relaxed_obj_f64(&view.ctx.problems.kernel_model, p))
        });
    let gap = classify_real_gap_status(
        view.incumbent_bound.as_ref(),
        dual_bound_f64,
        &view.mip_policy.heur.ledger,
    );

    let selected_rule = ledger::rule_for_slot(heur_slot);
    let selected_slice = selected_rule.as_ref().map(std::slice::from_ref);
    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let mut h_frame = slot
        .state
        .runtime
        .clock
        .push_frame_sub_ticks(budget_sub_ticks);
    let req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::Tree,
        model: &view.ctx.problems.kernel_model,
        relaxation: relaxed.as_ref(),
        structure: Some(&view.ctx.problems.structure),
        gap,
        dual_stagnated: heur::DualStagnationState::Nominal,
        tree_nodes_explored: view.nodes_explored,
        metrics: &view.metrics,
        stage_budget_sub_ticks: Some(budget_sub_ticks),
        cancel,
        selected_rules: selected_slice,
    };
    let cands = slot.heur_suite.run_stage_with_hints(
        req,
        dive::DiveHints::new()
            .with_root_point(view.root_primals.as_deref().map(Vec::as_slice))
            .with_pseudocosts(Some(slot.state.policies.branch_selector.table())),
        h_frame.clock_mut(),
    )?;
    let _ = h_frame.finish();
    let spent = slot
        .state
        .runtime
        .clock
        .spent_sub_ticks()
        .saturating_sub(t0);
    let sw = slot.heur_suite.last_stage_work();
    let sub_mip_ticks = sw.sub_mip_sub_ticks.min(spent);
    let tree_heur_ticks = spent.saturating_sub(sub_mip_ticks);
    slot.state
        .pending
        .metrics
        .add_phase_sub_ticks(metrics::Phase::TreeHeuristics, tree_heur_ticks);
    if sub_mip_ticks > 0 {
        slot.state
            .pending
            .metrics
            .add_phase_sub_ticks(metrics::Phase::SubMip, sub_mip_ticks);
    }
    if sw.heur_lp_sub_ticks > 0 {
        slot.state.pending.metrics.heur_lp_sub_ticks = slot
            .state
            .pending
            .metrics
            .heur_lp_sub_ticks
            .saturating_add(sw.heur_lp_sub_ticks);
    }

    let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
    for cand in cands {
        let Ok(orig_rats) = view.ctx.problems.postsolve.uncrush_rational(&cand.values) else {
            continue;
        };
        let eval_req = candidate::EvalRequest {
            ctx: &view.ctx,
            lp_policy: &view.mip_policy.lp_bridge,
            incumbent_bound: view.incumbent_bound.as_ref(),
            incumbent_rank: view.incumbent_rank.as_ref(),
            held_limits: view.held_limits.as_slice(),
            cutoff_rule: candidate::CutoffRule::StrictlyLess,
            source: space::lazy::Source::Heuristic,
        };
        let eval_res = candidate::CandidateEvaluator::evaluate(
            eval_req,
            candidate::CandidatePoint::OriginalRational(orig_rats),
            cancel_flag,
            &mut slot.state.runtime.clock,
        );
        if let Some(inc_state) = eval_res.incumbent
            && let Some(rec) = incumbent_from_eval_candidate(
                &view.ctx,
                &inc_state.candidate,
                cand.source,
                cand.slot,
                view.nodes_explored,
                view.level_sub_ticks_at_epoch_start,
            )
        {
            out.candidates.push(rec);
        }
    }

    let lp_sub = view
        .metrics
        .phase_sub_ticks(metrics::Phase::NodeLp)
        .saturating_add(
            slot.state
                .pending
                .metrics
                .phase_sub_ticks
                .get(metrics::Phase::NodeLp.index())
                .copied()
                .unwrap_or(0),
        );
    let lns_no_lp_bailout = ledger::slot_lns_class(heur_slot) == heur::LnsClass::Lns
        && out.candidates.is_empty()
        && slot.heur_suite.last_lns_lp_solves() == 0;
    let recorded_work = if lns_no_lp_bailout {
        spent.min(clock::DetClock::work_units_to_sub_ticks(1))
    } else {
        spent
    };
    let delta_outcome = if out.candidates.is_empty() {
        heur::SlotOutcome::NoSolution
    } else {
        heur::SlotOutcome::FoundSolution
    };
    out.ledger.record(heur::LedgerDelta::new(
        heur_slot,
        recorded_work,
        delta_outcome,
        0,
    ));
    out.ledger.record_tree_lp_checkpoint(heur_slot, lp_sub);

    Ok(out)
}

fn compute_tree_heur_budget(view: &EpochSharedView, heur_slot: policy::HeuristicSlot) -> u64 {
    let node_lp_sub = view.metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = view.metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let lp_ref = node_lp_sub.saturating_add(root_lp_sub.min(node_lp_sub));
    if ledger::slot_lns_class(heur_slot) == heur::LnsClass::Lns {
        let lns_cap = view.mip_policy.heur.submip.submip_work_cap.sub_ticks();
        let warmup_floor = clock::DetClock::work_units_to_sub_ticks(2_048).min(lns_cap);
        let base_lns = (lp_ref / 8).saturating_add(warmup_floor).min(lns_cap);
        if view.incumbent_bound.is_none() {
            (base_lns.saturating_mul(3) / 2).min(lns_cap)
        } else {
            base_lns
        }
    } else {
        let std_floor = clock::DetClock::work_units_to_sub_ticks(2_048);
        let std_cap = clock::DetClock::work_units_to_sub_ticks(131_072);

        (lp_ref / 16).saturating_add(std_floor).min(std_cap)
    }
}

/// Bundled parameters calling [`incumbent_from_heur_candidate`].
pub(crate) struct HeurEvalInput<'a> {
    pub(crate) ctx: &'a state::LevelContext,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) incumbent_bound: Option<&'a number::Rational>,
    pub(crate) held_limits: &'a [number::Rational],
    pub(crate) found_at_node: u64,
    pub(crate) found_work_sub_ticks: u64,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Evaluates and uncrushes a heuristic [`heur::PrimalCandidate`] strictly on the original problem
/// (and active held limits), returning an original-space [`search::IncumbentRecord`] on success.
pub(crate) fn incumbent_from_heur_candidate(
    input: HeurEvalInput<'_>,
    cand: heur::PrimalCandidate,
    clk: &mut clock::DetClock,
) -> Option<search::IncumbentRecord> {
    let orig_rats = input
        .ctx
        .problems
        .postsolve
        .uncrush_rational(&cand.values)
        .ok()?;
    let eval_req = candidate::EvalRequest {
        ctx: input.ctx,
        lp_policy: &input.mip_policy.lp_bridge,
        incumbent_bound: input.incumbent_bound,
        incumbent_rank: None,
        held_limits: input.held_limits,
        cutoff_rule: candidate::CutoffRule::StrictlyLess,
        source: space::lazy::Source::Heuristic,
    };
    let res = candidate::CandidateEvaluator::evaluate(
        eval_req,
        candidate::CandidatePoint::OriginalRational(orig_rats),
        input.cancel.map(clock::CancelToken::as_atomic),
        clk,
    );
    let inc_state = res.incumbent?;

    incumbent_from_eval_candidate(
        input.ctx,
        &inc_state.candidate,
        cand.source,
        cand.slot,
        input.found_at_node,
        input.found_work_sub_ticks,
    )
}

/// Converts a verified [`state::IncumbentCandidate`] cleanly into a full original-space
/// [`search::IncumbentRecord`] with original-problem objective coordinates.
pub(crate) fn incumbent_from_eval_candidate(
    ctx: &state::LevelContext,
    cand: &state::IncumbentCandidate,
    source: heur::CandidateSource,
    slot: policy::HeuristicSlot,
    found_at_node: u64,
    found_work_sub_ticks: u64,
) -> Option<search::IncumbentRecord> {
    let orig_vals = cand.original_rational_values.clone();
    let lvl_objs = check::check_problem(
        &ctx.problems.original_problem,
        &orig_vals,
        check::CheckMode::Integral,
    )
    .ok()?;
    let active_obj = lvl_objs
        .get(ctx.objective.active_slot)
        .cloned()
        .unwrap_or_else(|| cand.active_value.clone());

    Some(search::IncumbentRecord {
        point: heur::PrimalCandidate {
            values: orig_vals,
            objective: active_obj,
            source,
            slot,
        },
        found_at_node,
        found_work_sub_ticks,
        rank_objectives: lvl_objs,
    })
}

/// Generation-checked delta synchronization of `CutPool` rows into a worker LP session.
pub(crate) fn sync_worker_pool_cuts(
    slot: &mut WorkerSlot,
    view: &EpochSharedView,
) -> Result<(), search::SearchError> {
    if !view
        .mip_policy
        .search
        .epoch
        .delta_sync_cuts_and_clauses
        .is_on()
    {
        slot.synced_cuts_rev = view.pool_rev;
        return Ok(());
    }
    if slot.synced_cuts_rev == view.pool_rev {
        return Ok(());
    }

    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let delta = round::sync_worker_pool_cuts(
        &view.shared_pool,
        &mut slot.worker_cuts,
        view.ctx.objective.active_level,
        None,
    );

    if !delta.forgotten.is_empty() || delta.generation_mismatch_detected {
        let mut fresh_lp =
            session::LpSession::from_lowered(Arc::clone(&slot.lowered), view.mip_policy.lp_bridge);
        fresh_lp.activate_objective(view.ctx.objective.active_slot)?;
        for rec in &slot.worker_cuts {
            if !rec.deactivated
                && let Some(entry) = view.shared_pool.entry(rec.stamped.row_ref)
                && entry.generation == rec.stamped.generation
            {
                let _ = fresh_lp.append_global_integer_row(
                    entry.cut.terms(),
                    domain::Range::AtMost(entry.cut.upper()),
                );
            }
        }
        slot.state.relaxation.lp = fresh_lp;
    } else {
        for stamped in delta.added {
            if let Some(entry) = view.shared_pool.entry(stamped.row_ref)
                && entry.generation == stamped.generation
            {
                let _ = slot.state.relaxation.lp.append_global_integer_row(
                    entry.cut.terms(),
                    domain::Range::AtMost(entry.cut.upper()),
                );
            }
        }
    }

    let sync_ticks = slot
        .state
        .runtime
        .clock
        .spent_sub_ticks()
        .saturating_sub(t0);
    slot.state
        .pending
        .metrics
        .add_phase_sub_ticks(metrics::Phase::RestartLexHandoff, sync_ticks);
    slot.synced_cuts_rev = view.pool_rev;

    Ok(())
}

#[cfg(feature = "vipr")]
fn record_node_step_vipr(
    frag: &mut stitch::FragmentBuilder,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    node: &store::StoredNode,
    spawned: &[store::StoredNode],
    clk: &mut clock::DetClock,
) -> Result<(), search::SearchError> {
    let scope = cert::dag::StepScope::Node(node.id);
    frag.set_scope(scope);

    if spawned.len() == 2
        && let (Some(c0), Some(c1)) = (spawned.first(), spawned.get(1))
        && let Some(delta) = c0.payload.deltas.last()
    {
        let floor = match delta.side {
            domain::Side::Upper => delta.value,
            domain::Side::Lower => delta.value.saturating_sub(1),
        };
        let (down_id, up_id) = match delta.side {
            domain::Side::Upper => (c0.id, c1.id),
            domain::Side::Lower => (c1.id, c0.id),
        };
        frag.open_branch(node.id, delta.column.slot(), floor, down_id, up_id)?;
        return Ok(());
    }

    if spawned.is_empty() {
        let claim = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
            frag,
            &ctx.problems.problem,
            node.id,
            ctx.objective.active_level,
            &mip_policy.lp_bridge,
            None,
            clk,
        )?;
        frag.set_leaf_claim(node.id, claim)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, problem};

    use crate::branch::{reduced_costs, state, worker};
    use crate::cuts::{cut, pool};
    use crate::kernel::{conflict, metrics};
    use crate::policy;

    #[test]
    fn worker_cut_sync_detects_pool_eviction_and_generation_reuse_cleanly() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        let mut slot = super::WorkerSlot::new(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        let mut shared_pool = pool::CutPool::with_capacity(16);
        let proof = cut::CutProof::combined(
            prob.validity(),
            cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
        );
        let c1 = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, 1), (x1, 1)],
            1,
            proof.clone(),
        )
        .expect("c1");
        let s1 = shared_pool.insert(c1).expect("insert1");

        let mk_view = |pool_arc: Arc<pool::CutPool>, rev: u64| super::EpochSharedView {
            ctx: Arc::clone(&ctx),
            mip_policy: mip,
            shared_pool: pool_arc,
            pool_rev: rev,
            shared_clauses: Arc::new(conflict::ConflictStore::from_policy(&mip.kernel)),
            clauses_rev: 1,
            shared_pseudocosts: Arc::new(super::branch::PseudocostTable::new(1)),
            pseudocost_rev: 1,
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            incumbent_bound: None,
            incumbent_kernel_cand: None,
            incumbent_rev: 0,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            heur_ledger: Arc::new(super::heur::HeuristicLedger::new()),
            heur_ledger_rev: 1,
            topology: worker::ExecutionTopology::SingleWorker,
            root_primals: None,
            nodes_explored: 0,
            epoch_index: 0,
            metrics: metrics::Metrics::new(),
            level_sub_ticks_at_epoch_start: 0,
            #[cfg(feature = "vipr")]
            vipr_snapshot: None,
        };

        let view1 = mk_view(Arc::new(shared_pool.clone()), 1);
        super::sync_worker_pool_cuts(&mut slot, &view1).expect("sync1");
        assert_eq!(slot.worker_cuts.len(), 1);
        assert_eq!(slot.state.relaxation.lp.dynamic_cut_count(), 1);

        // Evict s1 and insert replacement cut reusing slot 0 with bumped generation.
        let _removed = shared_pool.remove(s1.row_ref);
        let c2 =
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 2), (x1, 1)], 2, proof).expect("c2");
        let s2 = shared_pool.insert(c2).expect("insert2");
        assert_eq!(s2.row_ref, s1.row_ref);
        assert!(s2.generation > s1.generation);

        let view2 = mk_view(Arc::new(shared_pool), 2);
        super::sync_worker_pool_cuts(&mut slot, &view2).expect("sync2");
        assert_eq!(slot.worker_cuts.len(), 1);
        assert_eq!(slot.worker_cuts.first().map(|r| r.stamped), Some(s2));
        // Rebuilt LP session must contain strictly the new cut (count = 1), never stale row!
        assert_eq!(slot.state.relaxation.lp.dynamic_cut_count(), 1);
    }

    #[test]
    fn real_gap_status_uses_dual_bound_instead_of_depth() {
        let ledger_pol = policy::LedgerPolicy::default();
        assert_eq!(
            super::classify_real_gap_status(None, Some(10.0), &ledger_pol),
            super::heur::GapStatus::NoIncumbent
        );
        // Tight 2% gap (102 vs 100) must be Nominal even at shallow depth.
        assert_eq!(
            super::classify_real_gap_status(
                Some(&milp_exact::number::Rational::from(102_i64)),
                Some(100.0),
                &ledger_pol,
            ),
            super::heur::GapStatus::Nominal
        );
        // Wide 50% gap (150 vs 100) must be Wide even at deep nodes.
        assert_eq!(
            super::classify_real_gap_status(
                Some(&milp_exact::number::Rational::from(150_i64)),
                Some(100.0),
                &ledger_pol,
            ),
            super::heur::GapStatus::Wide
        );
    }

    #[test]
    fn tree_heur_budget_proportions_lns_to_node_lp_on_low_lp_blocks() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;

        let mut metrics = metrics::Metrics::new();
        metrics.record_phase(metrics::Phase::RootLp, wu(400_000));
        metrics.record_phase(metrics::Phase::NodeLp, wu(512));

        let view = super::EpochSharedView {
            ctx,
            mip_policy: mip,
            shared_pool: Arc::new(pool::CutPool::with_capacity(4)),
            pool_rev: 1,
            shared_clauses: Arc::new(conflict::ConflictStore::from_policy(&mip.kernel)),
            clauses_rev: 1,
            shared_pseudocosts: Arc::new(super::branch::PseudocostTable::new(1)),
            pseudocost_rev: 1,
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            incumbent_bound: Some(milp_exact::number::Rational::from(10_i64)),
            incumbent_kernel_cand: None,
            incumbent_rev: 1,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            heur_ledger: Arc::new(super::heur::HeuristicLedger::new()),
            heur_ledger_rev: 1,
            topology: worker::ExecutionTopology::SingleWorker,
            root_primals: None,
            nodes_explored: 1,
            epoch_index: 1,
            metrics,
            level_sub_ticks_at_epoch_start: 0,
            #[cfg(feature = "vipr")]
            vipr_snapshot: None,
        };

        let rins_budget =
            super::compute_tree_heur_budget(&view, super::ledger::RuleFamily::Rins.slot());
        assert!(
            rins_budget < wu(8_192),
            "low NodeLp must keep LNS budget proportional ({rins_budget})"
        );
        let round_budget =
            super::compute_tree_heur_budget(&view, super::ledger::RuleFamily::Rounding.slot());
        assert!(
            round_budget < wu(8_192),
            "low NodeLp must keep standard tree heur budget proportional ({round_budget})"
        );
    }
}
