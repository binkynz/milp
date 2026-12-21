//! Per-worker node batch execution, generation-stamped cut delta sync, clause delta sync,
//! and metered tree heuristics.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert::{self as cert, leaf as cert_leaf, stitch};
use milp_core::problem::{column, objective};
use milp_core::{check, clock, domain, problem, row_origin, space};
use milp_cuts::control::{CutLoopController, tree_policy};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{self as heur, dive, scheduler, suite, verify};
use milp_model::kernel::{
    cert_policy, conflict, cut, dive::DiveArm, estimate, metrics, model, regime, trail,
};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use crate::branch::{
    self, candidate, dive_runner::NodeDiveRunner, eval, reduced_costs, state, store, worker,
};
use crate::{self as search, epoch};

mod gating;
mod snapshot;
use self::gating::{assignment_needs_local_boxes, global_dual_bound_for_live_dive};
#[cfg(feature = "vipr")]
pub(crate) use self::snapshot::EpochViprContext;
pub(crate) use self::snapshot::{
    EpochBoundsSnapshot, EpochClockContext, EpochPrimalSnapshots, EpochRuntimeMeta,
    EpochSharedTables, SharedTableSnapshot, WorkerHeurRuntime, WorkerSyncCursors,
};

const PARALLEL_SLICE_MULTIPLIER: u64 = 16;

/// Deepest/tightest solved fractional tree-node snapshot captured for downstream tree heuristics.
#[derive(Clone, Debug)]
pub(crate) struct FractionalNodeSnapshot {
    pub(crate) depth: u32,
    pub(crate) primals: Vec<f64>,
    pub(crate) lower_bound: Option<number::Rational>,
    pub(crate) local_boxes: LazyNodeBoxes,
}

/// A node's local column boxes kept as the tightenings that produce them from the model bounds:
/// the worker trail's entries, then the global fixings, then the node deltas. Capturing costs the
/// tightenings; the dense boxes are built only for the heuristic call that uses them.
#[derive(Clone, Debug)]
pub(crate) struct LazyNodeBoxes {
    model: Arc<model::Model>,
    trail_and_deltas: Vec<(column::Id, domain::Side, i64)>,
    deltas_start: usize,
    global_fixings: Arc<Vec<reduced_costs::GlobalFixing>>,
}

impl LazyNodeBoxes {
    /// Captures `node`'s boxes on `slot`'s current trail.
    fn capture(slot: &mut WorkerSlot, view: &EpochSharedView, node: &store::StoredNode) -> Self {
        Self::from_parts(
            &view.ctx.problems.kernel_model,
            slot.state.relaxation.trail.kernel(),
            &view.bounds.global_fixings,
            &node.payload.deltas,
            &mut slot.state.runtime.clock,
        )
    }

    /// Captures the boxes of `kernel_trail` under `global_fixings` and `deltas`, one Scan op per
    /// tightening copied.
    fn from_parts(
        model: &Arc<model::Model>,
        kernel_trail: &trail::Trail,
        global_fixings: &Arc<Vec<reduced_costs::GlobalFixing>>,
        deltas: &[branch::trail::PendingBoundDelta],
        clock: &mut clock::DetClock,
    ) -> Self {
        let entries = kernel_trail.entries();
        let mut trail_and_deltas = Vec::with_capacity(entries.len().saturating_add(deltas.len()));
        trail_and_deltas.extend(entries.iter().map(|e| (e.column, e.side, e.applied)));
        let deltas_start = trail_and_deltas.len();
        trail_and_deltas.extend(deltas.iter().map(|d| (d.column, d.side, d.value)));
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(trail_and_deltas.len()).unwrap_or(u64::MAX),
        );
        Self {
            model: Arc::clone(model),
            trail_and_deltas,
            deltas_start,
            global_fixings: Arc::clone(global_fixings),
        }
    }

    /// Builds the dense boxes, one Scan op per column and per tightening applied.
    pub(crate) fn build(&self, clock: &mut clock::DetClock) -> Vec<trail::ColBox> {
        let mut boxes: Vec<trail::ColBox> = self
            .model
            .columns()
            .iter()
            .copied()
            .map(trail::ColBox::from_spec)
            .collect();
        let (trail_part, delta_part) = self
            .trail_and_deltas
            .split_at(self.deltas_start.min(self.trail_and_deltas.len()));
        let fixings = self
            .global_fixings
            .iter()
            .map(|g| (g.column, g.side, g.value));
        let ops = boxes
            .len()
            .saturating_add(self.trail_and_deltas.len())
            .saturating_add(self.global_fixings.len());
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ops).unwrap_or(u64::MAX),
        );
        let ordered = trail_part
            .iter()
            .copied()
            .chain(fixings)
            .chain(delta_part.iter().copied());
        for (col, side, value) in ordered {
            tighten_box(&mut boxes, col, side, value);
        }

        boxes
    }
}

fn tighten_box(boxes: &mut [trail::ColBox], col: column::Id, side: domain::Side, value: i64) {
    if let Some(cbox) = boxes.get_mut(col.slot())
        && let trail::TightenBoxOutcome::Tightened { next, .. } = cbox.tighten(side, value)
    {
        *cbox = next;
    }
}

/// Returns `true` when `(depth, lower_bound)` is strictly deeper (or strictly tighter at equal
/// depth) than `current`.
pub(crate) fn is_better_frac_snapshot_key(
    depth: u32,
    lower_bound: Option<&number::Rational>,
    current: Option<&FractionalNodeSnapshot>,
) -> bool {
    let Some(cur) = current else {
        return true;
    };
    if depth != cur.depth {
        return depth > cur.depth;
    }

    match (lower_bound, &cur.lower_bound) {
        (Some(c_lb), Some(cur_lb)) => c_lb > cur_lb,
        (Some(_), None) => true,
        _ => false,
    }
}

/// Returns `true` when `cand` is strictly deeper (or strictly tighter at equal depth) than `current`.
pub(crate) fn is_better_frac_snapshot(
    cand: &FractionalNodeSnapshot,
    current: Option<&FractionalNodeSnapshot>,
) -> bool {
    is_better_frac_snapshot_key(cand.depth, cand.lower_bound.as_ref(), current)
}

/// Returns [`candidate::CutoffRule::AtMost`] when earlier lexicographic levels follow.
pub(crate) fn cutoff_rule_for_ctx(ctx: &state::LevelContext) -> candidate::CutoffRule {
    if ctx.objective.position == problem::objective::Position::Earlier
        || ctx.objective.active_slot.saturating_add(1)
            < ctx.problems.problem.objectives().levels().count()
    {
        candidate::CutoffRule::AtMost
    } else {
        candidate::CutoffRule::StrictlyLess
    }
}

/// Output produced by one worker task execution within a barrier epoch.
pub(crate) struct WorkerTaskResult {
    pub(crate) worker_id: clock::WorkerId,
    pub(crate) epoch_delta: worker::WorkerEpochDelta,
    pub(crate) spawned: Vec<store::StoredNode>,
    pub(crate) paused_task: Option<epoch::PausedNodeRecord>,
    pub(crate) candidates: Vec<search::IncumbentRecord>,
    pub(crate) separated_cuts: Vec<cut::Cut>,
    pub(crate) heur_delta: scheduler::SchedulerDelta,
    pub(crate) tree_delta: estimate::TreeDelta,
    pub(crate) leaf_closure_proof: eval::LeafClosureProof,
    pub(crate) last_primals: Option<Vec<f64>>,
    pub(crate) frac_snapshot: Option<FractionalNodeSnapshot>,
    pub(crate) clock_delta: clock::ClockDelta,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_fragment: Option<stitch::WorkerProofFragment>,
}

/// Persistent worker-local synchronization cursor and solver state across epochs.
pub(crate) struct WorkerSlot {
    pub(crate) worker_id: clock::WorkerId,
    pub(crate) lowered: Arc<direct::LoweredModel>,
    pub(crate) state: worker::WorkerState,
    pub(crate) heur_suite: suite::HeurSuite,
    pub(crate) worker_cuts: Vec<pool::WorkerCutRecord>,
    pub(crate) local_clauses: conflict::ConflictStore,
    pub(crate) local_pool: pool::CutPool,
    pub(crate) cursors: WorkerSyncCursors,
    pub(crate) heur_runtime: WorkerHeurRuntime,
}

impl WorkerSlot {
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
        heur_suite.set_shared_model(Some(Arc::clone(&ctx.problems.kernel_model)));
        heur_suite.set_lowered_model(Some(Arc::clone(&lowered)));
        heur_suite.set_warm_basis(warm_basis.cloned());
        let local_clauses = conflict::ConflictStore::from_policy(&mip_policy.kernel);
        let local_pool = pool::CutPool::with_capacity(
            usize::try_from(mip_policy.cuts.pool_capacity.get()).unwrap_or(4_096),
        );

        Ok(Self {
            worker_id,
            lowered,
            state,
            heur_suite,
            worker_cuts: Vec::new(),
            local_clauses,
            local_pool,
            cursors: WorkerSyncCursors::default(),
            heur_runtime: WorkerHeurRuntime::default(),
        })
    }
}

/// Shared immutable epoch snapshot distributed to workers (`Send + Sync`).
pub(crate) struct EpochSharedView {
    pub(crate) ctx: Arc<state::LevelContext>,
    pub(crate) mip_policy: policy::MipPolicy,
    pub(crate) tables: EpochSharedTables,
    pub(crate) bounds: EpochBoundsSnapshot,
    pub(crate) primals: EpochPrimalSnapshots,
    pub(crate) clock_ctx: EpochClockContext,
    pub(crate) runtime: EpochRuntimeMeta,
    #[cfg(feature = "vipr")]
    pub(crate) vipr: EpochViprContext,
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
        view.clock_ctx
            .epoch_index
            .saturating_mul(1_024)
            .saturating_add(worker_id.index() as u64)
            .saturating_add(1),
    )
    .unwrap_or(u32::MAX);
    slot.state.runtime.node_allocator.reset_epoch(epoch_gen, 1);

    let mut heur_delta = scheduler::SchedulerDelta::new();
    let mut tree_delta = estimate::TreeDelta::default();
    let mut leaf_closure_proof = eval::LeafClosureProof::Proven;
    let mut spawned = Vec::new();
    let mut paused_task = None;
    let mut candidates = Vec::new();
    let mut separated_cuts = Vec::new();
    let mut last_primals = None;
    let mut frac_snapshot: Option<FractionalNodeSnapshot> = None;

    sync_worker_local_pool_if_self_written(slot, view);
    sync_worker_pool_cuts_for_node(slot, view, assignment.node.as_ref())?;
    sync_worker_epoch_state(slot, view);

    let active_node_id = assignment.node.as_ref().map(|n| n.id);
    #[cfg(feature = "vipr")]
    let mut vipr_frag = view
        .vipr
        .snapshot
        .as_ref()
        .map(|snap| snap.start_builder(worker_id, active_node_id));
    #[cfg(not(feature = "vipr"))]
    let _ = active_node_id;

    let cert_pol = cert_policy::CertificationPolicy::from_policy(view.mip_policy.cert);
    let ab = view.runtime.heur_scheduler.ablation_overrides();
    if slot.heur_suite.ablation_overrides() != ab {
        slot.heur_suite.set_ablation_overrides(ab.clone());
        slot.state.set_tree_cut_ablation_overrides(ab.clone());
    }
    match assignment.kind {
        search::EpochTaskKind::NodeBatch | search::EpochTaskKind::StrongBranchProbe => {
            if let Some(root_node) = assignment.node.clone() {
                let use_batch =
                    matches!(view.runtime.topology, worker::ExecutionTopology::Parallel)
                        && assignment.kind == search::EpochTaskKind::NodeBatch
                        && !cert_pol.emit_vipr_certificate;
                let batch_start = slot.state.runtime.clock.spent_sub_ticks();
                let mut local_queue = vec![root_node];
                let mut first_node_in_batch = true;
                let mut tree_heur_ran = false;
                let mut live_sched = build_worker_live_scheduler(slot, view);
                let mut prev_node_id: Option<space::node::NodeId> = None;

                while let Some(mut node) = local_queue.pop() {
                    if slot.local_clauses.has_local_clauses()
                        && (prev_node_id.is_none() || node.tree.parent != prev_node_id)
                    {
                        let mut lineages: Vec<&space::node::Lineage> =
                            Vec::with_capacity(local_queue.len().saturating_add(1));
                        lineages.push(&node.tree.lineage);
                        for queued in &local_queue {
                            lineages.push(&queued.tree.lineage);
                        }
                        slot.local_clauses
                            .retain_for_open_lineages(view.ctx.objective.active_level, &lineages);
                    }
                    prev_node_id = Some(node.id);
                    let cuts_on_node = view.mip_policy.cuts.enabled.is_on()
                        && view.mip_policy.cuts.node_rounds.get() > 0
                        && !cert_pol.require_certified_cuts
                        && if first_node_in_batch {
                            assignment.apply_tree_cuts
                        } else {
                            let mut combined = view.clock_ctx.metrics.clone();
                            combined.merge_delta(&slot.state.pending.metrics);
                            epoch::tree_cuts_budget_allows_with_regime(
                                &combined,
                                &view.mip_policy.cuts,
                                Some(&view.runtime.search_regime),
                            ) && CutLoopController::is_node_eligible(
                                &tree_policy::TreeCutEligibilityInput::new(
                                    view.mip_policy.cuts,
                                    node.tree.depth,
                                    0,
                                )
                                .with_bounds(
                                    node.bound.lower.as_ref(),
                                    view.bounds.best_dual_bound.as_ref(),
                                    view.bounds.incumbent_bound.as_ref(),
                                )
                                .with_domination_mode(
                                    tree_policy::IncumbentDominationMode::StrictOnly,
                                )
                                .with_work(
                                    combined.phase_sub_ticks(metrics::Phase::NodeLp),
                                    combined.phase_sub_ticks(metrics::Phase::TreeCuts),
                                )
                                .with_regime(Some(view.runtime.search_regime)),
                                slot.state.tree_family_tracker(),
                            )
                            .is_eligible()
                        };
                    let tree_cuts_switch = if cuts_on_node {
                        if slot.cursors.local_pool_rev != view.tables.pool.rev {
                            if let Some(ref shared_pool) = view.tables.pool.table {
                                slot.local_pool = (**shared_pool).clone();
                                slot.cursors.local_pool_rev = view.tables.pool.rev;
                            } else {
                                sync_worker_local_pool_if_self_written(slot, view);
                            }
                        }
                        policy::Switch::On
                    } else {
                        policy::Switch::Off
                    };
                    let spec = worker::NodeRunSpec {
                        ctx: &view.ctx,
                        global_fixings: view.bounds.global_fixings.as_slice(),
                        incumbent_bound: view.bounds.incumbent_bound.as_ref(),
                        incumbent_rank: view.bounds.incumbent_rank.as_ref(),
                        held_limits: view.bounds.held_limits.as_slice(),
                        topology: view.runtime.topology,
                        tree_cuts_enabled: tree_cuts_switch,
                        metrics: Some(&view.clock_ctx.metrics),
                    };
                    let mut tables = worker::NodeStepTables {
                        clauses: Some(&mut slot.local_clauses),
                        cut_pool: tree_cuts_switch.is_on().then_some(&mut slot.local_pool),
                        cancel: cancel.map(clock::CancelToken::as_atomic),
                    };

                    let node_lp_before = slot.state.pending.metrics.node_lp_sub_ticks;
                    let step_res =
                        match worker::run_node_step(&spec, &mut node, &mut slot.state, &mut tables)
                        {
                            Ok(res) => res,
                            Err(branch::BranchError::Stopped { .. }) => {
                                if first_node_in_batch {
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
                    let node_lp_cost = slot
                        .state
                        .pending
                        .metrics
                        .node_lp_sub_ticks
                        .saturating_sub(node_lp_before);
                    if node_lp_cost > 0 {
                        slot.heur_suite.set_lp_cost_hint_sub_ticks(node_lp_cost);
                    }
                    let was_first_node = first_node_in_batch;
                    first_node_in_batch = false;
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
                            closure_proof,
                        } => {
                            if children.is_empty() {
                                leaf_closure_proof = leaf_closure_proof.combine(closure_proof);
                                epoch::mark_proven_leaf_sibling_explored(
                                    &node,
                                    closure_proof,
                                    &mut local_queue,
                                );
                            }
                            if let Some(rec) = incumbent_from_eval_candidate(
                                &view.ctx,
                                &incumbent.candidate,
                                heur::CandidateSource::Rounding,
                                None,
                                view.bounds.nodes_explored,
                                view.clock_ctx.level_sub_ticks_at_epoch_start,
                                search::Discovery::new(
                                    heur::ExecutionStage::Tree,
                                    metrics::Phase::NodeLp,
                                    view.clock_ctx.cumulative_sub_ticks_at_epoch_start,
                                ),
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
                            tree_delta.record_step(
                                node.tree.depth,
                                children.iter().map(|c| c.tree.depth),
                            );
                            for child in children.into_iter().rev() {
                                local_queue.push(child);
                            }
                        }
                        // The re-solve stands in for the same node: nothing closes.
                        worker::NodeStepKind::LazyReenqueue { child } => {
                            local_queue.push(child);
                        }
                        worker::NodeStepKind::Branched { children, .. } => {
                            tree_delta.record_step(
                                node.tree.depth,
                                children.iter().map(|c| c.tree.depth),
                            );
                            for child in children.into_iter().rev() {
                                local_queue.push(child);
                            }
                        }
                        worker::NodeStepKind::Paused { task, updated_node } => {
                            step_paused = true;
                            if was_first_node {
                                paused_task = Some(epoch::PausedNodeRecord {
                                    task,
                                    node: updated_node,
                                });
                            } else {
                                local_queue.push(updated_node);
                            }
                        }
                        worker::NodeStepKind::IntegralRejected { closure_proof } => {
                            leaf_closure_proof = leaf_closure_proof.combine(closure_proof);
                            epoch::mark_proven_leaf_sibling_explored(
                                &node,
                                closure_proof,
                                &mut local_queue,
                            );
                            tree_delta.record_step(node.tree.depth, []);
                        }
                        worker::NodeStepKind::DomainCrossed
                        | worker::NodeStepKind::Narrowed
                        | worker::NodeStepKind::ClosedInfeasible
                        | worker::NodeStepKind::ClosedCutoff
                        | worker::NodeStepKind::ClosedDominated => {
                            epoch::mark_direct_sibling_explored(&node, &mut local_queue);
                            tree_delta.record_step(node.tree.depth, []);
                        }
                    }

                    if let Some(ref lb) = node.bound.lower {
                        let lb_f = lb.to_f64_lossy();
                        if lb_f.is_finite() {
                            slot.heur_runtime.last_dual_bound_f64 = Some(
                                slot.heur_runtime
                                    .last_dual_bound_f64
                                    .map_or(lb_f, |prev| prev.max(lb_f)),
                            );
                        }
                    }

                    if is_branched
                        && !step_paused
                        && let Some(ref primals) = last_primals
                        && is_better_frac_snapshot_key(
                            node.tree.depth,
                            node.bound.lower.as_ref(),
                            frac_snapshot.as_ref(),
                        )
                    {
                        frac_snapshot = Some(FractionalNodeSnapshot {
                            depth: node.tree.depth,
                            primals: primals.clone(),
                            lower_bound: node.bound.lower.clone(),
                            local_boxes: LazyNodeBoxes::capture(slot, view, &node),
                        });
                    }

                    let mut ran_dive_on_this_node = false;
                    if !tree_heur_ran && is_branched && !step_paused {
                        tree_heur_ran = true;
                        ran_dive_on_this_node = assignment
                            .tree_heur
                            .is_some_and(|r| matches!(r, heur::RuleFamily::Dive(_)));
                        let live_lp = if assignment.kind == search::EpochTaskKind::NodeBatch {
                            LiveLpAccess::ReuseWorkerLp
                        } else {
                            LiveLpAccess::Detached
                        };
                        let live_stop_cap = view.clock_ctx.remaining_work_sub_ticks.map(|r| {
                            r.saturating_sub(
                                slot.state
                                    .runtime
                                    .clock
                                    .spent_sub_ticks()
                                    .saturating_sub(batch_start),
                            )
                        });
                        let local_boxes =
                            assignment_needs_local_boxes(view, assignment).then(|| {
                                let boxes = build_node_local_boxes(slot, view, &node);
                                record_box_build(slot, view, &node);
                                boxes
                            });
                        let mut out = dispatch_worker_tree_heur(
                            slot,
                            view,
                            assignment,
                            TreeNodeHeurContext {
                                node_primals: last_primals.as_deref(),
                                node_lower_bound: node.bound.lower.as_ref(),
                                local_boxes: local_boxes.as_deref(),
                                live_lp,
                                stop_sub_ticks: live_stop_cap,
                            },
                            cancel,
                        )?;
                        heur_delta.merge(&out.heur_delta);
                        if !out.candidates.is_empty() {
                            found_candidate = true;
                        }
                        candidates.append(&mut out.candidates);
                    }

                    if !ran_dive_on_this_node
                        && is_branched
                        && !step_paused
                        && !found_candidate
                        && view.mip_policy.heur.enabled.is_on()
                        && !cert_pol.emit_vipr_certificate
                        && let Some(ref node_primals) = last_primals
                    {
                        let live_stop_cap = view.clock_ctx.remaining_work_sub_ticks.map(|r| {
                            r.saturating_sub(
                                slot.state
                                    .runtime
                                    .clock
                                    .spent_sub_ticks()
                                    .saturating_sub(batch_start),
                            )
                        });
                        let live_out = maybe_run_live_node_dive(
                            slot,
                            view,
                            &spec,
                            (&node, node_primals),
                            &mut live_sched,
                            live_stop_cap,
                            cancel,
                        )?;
                        heur_delta.merge(&live_out.heur_delta);
                        if !live_out.candidates.is_empty() {
                            found_candidate = true;
                            candidates.extend(live_out.candidates);
                        }
                    }

                    #[cfg(feature = "vipr")]
                    if let Some(ref mut frag) = vipr_frag
                        && paused_task.is_none()
                    {
                        record_node_step_vipr(
                            frag,
                            &view.ctx,
                            &view.mip_policy,
                            view.vipr.leaf_model.as_deref(),
                            &node,
                            &local_queue,
                            &mut slot.state.runtime.clock,
                        )?;
                    }

                    let batch_work_cap = if use_batch {
                        let mult = if view.bounds.incumbent_bound.is_some() {
                            PARALLEL_SLICE_MULTIPLIER
                        } else {
                            PARALLEL_SLICE_MULTIPLIER / 4
                        };
                        assignment.work_cap_sub_ticks.saturating_mul(mult)
                    } else {
                        assignment.work_cap_sub_ticks
                    };
                    if !use_batch
                        || found_candidate
                        || step_paused
                        || slot
                            .state
                            .runtime
                            .clock
                            .spent_sub_ticks()
                            .saturating_sub(batch_start)
                            >= batch_work_cap
                        || view.clock_ctx.remaining_work_sub_ticks.is_some_and(|rem| {
                            slot.state
                                .runtime
                                .clock
                                .spent_sub_ticks()
                                .saturating_sub(batch_start)
                                >= rem
                        })
                        || clock::CancelToken::any_cancelled(cancel)
                    {
                        break;
                    }
                }
                if slot.local_clauses.has_local_clauses() {
                    let mut lineages: Vec<&space::node::Lineage> = Vec::with_capacity(
                        local_queue
                            .len()
                            .saturating_add(usize::from(paused_task.is_some())),
                    );
                    for queued in &local_queue {
                        lineages.push(&queued.tree.lineage);
                    }
                    if let Some(ref paused) = paused_task {
                        lineages.push(&paused.node.tree.lineage);
                    }
                    slot.local_clauses
                        .retain_for_open_lineages(view.ctx.objective.active_level, &lineages);
                }
                spawned.extend(local_queue.into_iter().rev());
            }
        }
        search::EpochTaskKind::HeuristicRule(_) => {
            let avg_node_lp = view
                .clock_ctx
                .metrics
                .phase_sub_ticks(metrics::Phase::NodeLp)
                .checked_div(view.bounds.nodes_explored.max(1))
                .unwrap_or(0);
            let fallback_lp_hint = if avg_node_lp > 0 {
                avg_node_lp
            } else {
                view.clock_ctx
                    .metrics
                    .phase_sub_ticks(metrics::Phase::RootLp)
            };
            if fallback_lp_hint > 0 {
                slot.heur_suite.set_lp_cost_hint_sub_ticks(fallback_lp_hint);
            }
            let snap = view.primals.frac_snapshot.as_deref();
            let snap_boxes = assignment_needs_local_boxes(view, assignment)
                .then(|| snap.map(|s| s.local_boxes.build(&mut slot.state.runtime.clock)))
                .flatten();
            let mut out = dispatch_worker_tree_heur(
                slot,
                view,
                assignment,
                TreeNodeHeurContext {
                    node_primals: snap.map(|s| s.primals.as_slice()),
                    node_lower_bound: snap.and_then(|s| s.lower_bound.as_ref()),
                    local_boxes: snap_boxes.as_deref(),
                    live_lp: LiveLpAccess::Detached,
                    stop_sub_ticks: view.clock_ctx.remaining_work_sub_ticks,
                },
                cancel,
            )?;
            heur_delta.merge(&out.heur_delta);
            candidates.append(&mut out.candidates);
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
        heur_delta,
        tree_delta,
        leaf_closure_proof,
        last_primals,
        frac_snapshot,
        clock_delta,
        #[cfg(feature = "vipr")]
        vipr_fragment: vipr_frag.map(stitch::FragmentBuilder::finish),
    })
}

struct TreeHeurOutput {
    heur_delta: scheduler::SchedulerDelta,
    candidates: Vec<search::IncumbentRecord>,
}

fn live_dive_regime(view: &EpochSharedView) -> regime::SearchRegime {
    let allow_tie_improvement = view.ctx.objective.position == objective::Position::Earlier
        || view.ctx.objective.active_slot.saturating_add(1)
            < view.ctx.problems.problem.objectives().levels().count();
    if !allow_tie_improvement {
        return view.runtime.search_regime;
    }
    epoch::incumbent_only_regime(
        view.bounds.incumbent_bound.as_ref(),
        &view.clock_ctx.metrics,
        &view.runtime.heur_scheduler,
    )
}

fn build_worker_live_scheduler(
    slot: &WorkerSlot,
    view: &EpochSharedView,
) -> scheduler::HeurScheduler {
    let mut sched = (*view.runtime.heur_scheduler).clone();
    if slot.heur_runtime.live_dive_spent_sub_ticks > sched.live_dive_work_sub_ticks() {
        let extra = slot
            .heur_runtime
            .live_dive_spent_sub_ticks
            .saturating_sub(sched.live_dive_work_sub_ticks());
        let mut delta = scheduler::SchedulerDelta::new();
        delta.record_live_dive_work(extra);
        sched.merge_delta(&delta);
    }
    let search_regime = live_dive_regime(view);
    sched.refresh_credits(
        &view.clock_ctx.metrics,
        &search_regime,
        &view.mip_policy.heur,
        0,
        view.primals.incumbent_kernel_pool.len(),
        view.runtime.num_workers.max(1),
    );
    sched
}

fn maybe_run_live_node_dive(
    slot: &mut WorkerSlot,
    view: &EpochSharedView,
    spec: &worker::NodeRunSpec<'_>,
    node_state: (&store::StoredNode, &[f64]),
    live_sched: &mut scheduler::HeurScheduler,
    stop_sub_ticks: Option<u64>,
    cancel: Option<&clock::CancelToken>,
) -> Result<TreeHeurOutput, search::SearchError> {
    let (node, node_primals) = node_state;
    let mut out = TreeHeurOutput {
        heur_delta: scheduler::SchedulerDelta::new(),
        candidates: Vec::new(),
    };
    if stop_sub_ticks == Some(0) {
        return Ok(out);
    }
    let node_lp_sub = cumulative_node_lp_sub(slot, view);
    let dual_bound = global_dual_bound_for_live_dive(view);
    let search_regime = live_dive_regime(view);
    let Some(grant) =
        live_sched.grant_live_dive_credit(node_lp_sub, &search_regime, &view.mip_policy.heur)
    else {
        return Ok(out);
    };

    let inc_f64: Option<Vec<f64>> = slot.heur_suite.pool.best().map(|entry| {
        let vals: Vec<f64> = entry
            .candidate
            .values
            .iter()
            .map(|r| verify::rational_to_f64(r).unwrap_or(0.0))
            .collect();
        slot.state.runtime.clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(vals.len().max(1)).unwrap_or(u64::MAX),
        );
        vals
    });

    let dive_res = slot.state.run_live_node_dive(worker::LiveNodeDiveRequest {
        spec,
        node,
        initial_primals: node_primals,
        root_point: view.primals.root_primals.as_deref().map(Vec::as_slice),
        incumbent_f64: inc_f64.as_deref(),
        arm: grant.arm,
        budget_sub_ticks: grant.budget_sub_ticks,
        stop_sub_ticks,
        cancel: cancel.map(clock::CancelToken::as_atomic),
    })?;

    slot.heur_runtime.live_dive_spent_sub_ticks = slot
        .heur_runtime
        .live_dive_spent_sub_ticks
        .saturating_add(dive_res.spent_sub_ticks);

    if dive_res.spent_sub_ticks > 0 {
        record_tree_heur_metrics(
            slot,
            metrics::Phase::TreeHeuristics,
            dive_res.spent_sub_ticks,
            suite::StageWorkSummary {
                total_sub_ticks: dive_res.spent_sub_ticks,
                sub_mip_sub_ticks: 0,
                heur_lp_sub_ticks: dive_res.lp_sub_ticks,
            },
        );
    }

    if let Some(inc_state) = dive_res.candidate
        && let Some(rec) = incumbent_from_eval_candidate(
            &view.ctx,
            &inc_state.candidate,
            heur::CandidateSource::Diving,
            Some(heur::RuleFamily::Dive(grant.arm)),
            view.bounds.nodes_explored,
            view.clock_ctx.level_sub_ticks_at_epoch_start,
            search::Discovery::new(
                heur::ExecutionStage::Tree,
                metrics::Phase::TreeHeuristics,
                view.clock_ctx.cumulative_sub_ticks_at_epoch_start,
            )
            .refined_for_rule(Some(heur::RuleFamily::Dive(grant.arm))),
        )
    {
        if let Some(crushed) = super::commit::crush_incumbent_for_pool(&view.ctx, &rec) {
            let _ = slot
                .heur_suite
                .pool
                .insert(&view.ctx.problems.kernel_model, crushed);
        }
        out.candidates.push(rec);
    }

    let inc_outcome = scheduler::IncumbentOutcome::from_option(out.candidates.first());
    let (gap_closed_frac, _) = if let Some(accepted) = out.candidates.first() {
        scheduler::compute_improvement_frac_and_ppm(
            view.bounds.incumbent_bound.as_ref(),
            &accepted.point.objective,
            dual_bound.map(number::Rational::to_f64_lossy),
        )
    } else {
        (0.0, 0)
    };
    live_sched.record_live_dive_outcome(
        grant,
        inc_outcome,
        gap_closed_frac,
        dive_res.spent_sub_ticks,
        node_lp_sub,
    );
    out.heur_delta.record_live_dive_outcome(
        grant.arm,
        inc_outcome,
        gap_closed_frac,
        dive_res.spent_sub_ticks,
        node_lp_sub,
    );
    out.heur_delta
        .record_live_dive_work(dive_res.spent_sub_ticks);

    Ok(out)
}

fn sync_worker_local_pool_if_self_written(slot: &mut WorkerSlot, view: &EpochSharedView) {
    if slot.cursors.local_pool_rev != view.tables.pool.rev
        && view.tables.pool.table.is_none()
        && view.tables.pool.last_writer == Some((slot.worker_id, slot.cursors.local_pool_rev))
    {
        let max_age = view
            .mip_policy
            .cuts
            .stagnation_rounds
            .get()
            .saturating_mul(4);
        let _purged = slot.local_pool.age_and_purge(max_age, |_| true);
        let excess = slot
            .local_pool
            .len()
            .saturating_sub(view.mip_policy.cuts.pool_capacity.get() as usize);
        let _trimmed = slot.local_pool.purge_oldest(excess);
        slot.cursors.local_pool_rev = view.tables.pool.rev;
    }
}

fn sync_worker_epoch_state(slot: &mut WorkerSlot, view: &EpochSharedView) {
    slot.state
        .set_tree_cut_global_dual_bound(view.bounds.best_dual_bound.as_ref());
    slot.state.sync_regime(view.runtime.search_regime);
    if slot.cursors.clauses_rev != view.tables.clauses.rev {
        if view.tables.clauses.table.is_none()
            && view.tables.clauses.last_writer == Some((slot.worker_id, slot.cursors.clauses_rev))
        {
            slot.cursors.clauses_rev = view.tables.clauses.rev;
        } else if let Some(ref shared_clauses) = view.tables.clauses.table {
            slot.local_clauses = (**shared_clauses).clone();
            slot.cursors.clauses_rev = view.tables.clauses.rev;
        }
    }
    if slot.cursors.pseudocost_rev != view.tables.pseudocosts.rev {
        if view.tables.pseudocosts.table.is_none()
            && view.tables.pseudocosts.last_writer
                == Some((slot.worker_id, slot.cursors.pseudocost_rev))
        {
            slot.cursors.pseudocost_rev = view.tables.pseudocosts.rev;
        } else if let Some(ref shared_pseudocosts) = view.tables.pseudocosts.table {
            *slot.state.policies.branch_selector.table_mut() = (**shared_pseudocosts).clone();
            slot.cursors.pseudocost_rev = view.tables.pseudocosts.rev;
        }
    }
    if slot.cursors.incumbent_rev != view.primals.incumbent_rev
        || slot.cursors.incumbent_pool_len != view.primals.incumbent_kernel_pool.len()
        || (slot.heur_suite.pool.best().is_none() && !view.primals.incumbent_kernel_pool.is_empty())
    {
        for cand in view.primals.incumbent_kernel_pool.iter() {
            let _ = slot
                .heur_suite
                .pool
                .insert(&view.ctx.problems.kernel_model, (**cand).clone());
        }
        slot.cursors.incumbent_rev = view.primals.incumbent_rev;
        slot.cursors.incumbent_pool_len = view.primals.incumbent_kernel_pool.len();
    }
    if slot.heur_runtime.last_dual_bound_f64.is_none()
        && let Some(ref root_p) = view.primals.root_primals
    {
        let lb_f = eval_relaxed_obj_f64(
            &view.ctx.problems.kernel_model,
            view.ctx.objective.active_slot,
            root_p,
        );
        if lb_f.is_finite() {
            slot.heur_runtime.last_dual_bound_f64 = Some(lb_f);
        }
    }
    slot.heur_suite.scheduler = (*view.runtime.heur_scheduler).clone();
    if view.runtime.heur_scheduler.is_deferred_root_fired() {
        slot.heur_runtime.deferred_root_fired = true;
    }
}

fn eval_relaxed_obj_f64(
    km: &milp_model::kernel::model::Model,
    active_slot: usize,
    primals: &[f64],
) -> f64 {
    let Some(level) = km.levels().get(active_slot) else {
        return 0.0;
    };
    let mut acc = level.offset as f64;
    for term in km.level_terms(active_slot) {
        if let Some(&x) = primals.get(term.column.slot())
            && x.is_finite()
        {
            acc += (term.coeff as f64) * x;
        }
    }
    acc
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LiveLpAccess {
    ReuseWorkerLp,
    Detached,
}

struct TreeNodeHeurContext<'a> {
    node_primals: Option<&'a [f64]>,
    node_lower_bound: Option<&'a number::Rational>,
    local_boxes: Option<&'a [trail::ColBox]>,
    live_lp: LiveLpAccess,
    stop_sub_ticks: Option<u64>,
}

fn build_node_local_boxes(
    slot: &WorkerSlot,
    view: &EpochSharedView,
    node: &store::StoredNode,
) -> Vec<trail::ColBox> {
    dense_node_boxes(
        slot.state.relaxation.trail.kernel(),
        &view.bounds.global_fixings,
        &node.payload.deltas,
    )
}

fn dense_node_boxes(
    kernel_trail: &trail::Trail,
    global_fixings: &[reduced_costs::GlobalFixing],
    deltas: &[branch::trail::PendingBoundDelta],
) -> Vec<trail::ColBox> {
    let mut boxes = kernel_trail.boxes().to_vec();
    for gf in global_fixings {
        tighten_box(&mut boxes, gf.column, gf.side, gf.value);
    }
    for d in deltas {
        tighten_box(&mut boxes, d.column, d.side, d.value);
    }

    boxes
}

/// Charges [`build_node_local_boxes`]: one Scan op per column, global fixing and node delta.
fn record_box_build(slot: &mut WorkerSlot, view: &EpochSharedView, node: &store::StoredNode) {
    let ops = slot
        .state
        .relaxation
        .trail
        .num_cols()
        .saturating_add(view.bounds.global_fixings.len())
        .saturating_add(node.payload.deltas.len());
    slot.state.runtime.clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ops).unwrap_or(u64::MAX),
    );
}

fn resolve_tree_heur_relaxation(
    view: &EpochSharedView,
    slot: &WorkerSlot,
    node_ctx: &TreeNodeHeurContext<'_>,
) -> (Option<space::Relaxed>, Option<f64>) {
    let relaxed = node_ctx
        .node_primals
        .map(|p| space::Relaxed::new(p.to_vec()))
        .or_else(|| {
            view.primals
                .root_primals
                .as_ref()
                .map(|p| space::Relaxed::new((**p).clone()))
        });
    let dual_bound_f64 = node_ctx
        .node_lower_bound
        .map(number::Rational::to_f64_lossy)
        .filter(|v| v.is_finite())
        .or(slot.heur_runtime.last_dual_bound_f64)
        .or_else(|| {
            view.primals.root_primals.as_deref().map(|p| {
                eval_relaxed_obj_f64(
                    &view.ctx.problems.kernel_model,
                    view.ctx.objective.active_slot,
                    p,
                )
            })
        });

    (relaxed, dual_bound_f64)
}

/// Completion headroom of one tree heuristic stage: one completion attempt of the slot's suite.
fn tree_comp_headroom(view: &EpochSharedView, suite_ref: &suite::HeurSuite) -> u64 {
    if heur::verify::has_continuous_columns(&view.ctx.problems.kernel_model) {
        suite_ref
            .completion_attempt_cap_sub(&view.ctx.problems.kernel_model, &view.clock_ctx.metrics)
    } else {
        0
    }
}

/// Records heuristic work of a tree epoch slot: sub-MIP work under [`metrics::Phase::SubMip`],
/// the rest under `heur_phase`.
fn record_tree_heur_metrics(
    slot: &mut WorkerSlot,
    heur_phase: metrics::Phase,
    spent: u64,
    sw: suite::StageWorkSummary,
) {
    let sub_mip_ticks = sw.sub_mip_sub_ticks.min(spent);
    let heur_ticks = spent.saturating_sub(sub_mip_ticks);
    slot.state
        .pending
        .metrics
        .add_phase_sub_ticks(heur_phase, heur_ticks);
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
}

fn evaluate_tree_candidates(
    slot: &mut WorkerSlot,
    view: &EpochSharedView,
    cands: Vec<heur::PrimalCandidate>,
    cancel: Option<&clock::CancelToken>,
) -> Vec<search::IncumbentRecord> {
    let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
    let mut accepted = Vec::new();
    for cand in cands {
        let Ok(orig_rats) = view.ctx.problems.postsolve.uncrush_rational(&cand.values) else {
            continue;
        };
        let eval_req = candidate::EvalRequest {
            ctx: &view.ctx,
            lp_policy: &view.mip_policy.lp_bridge,
            incumbent_bound: view.bounds.incumbent_bound.as_ref(),
            incumbent_rank: view.bounds.incumbent_rank.as_ref(),
            held_limits: view.bounds.held_limits.as_slice(),
            cutoff_rule: cutoff_rule_for_ctx(&view.ctx),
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
                cand.rule,
                view.bounds.nodes_explored,
                view.clock_ctx.level_sub_ticks_at_epoch_start,
                search::Discovery::new(
                    heur::ExecutionStage::Tree,
                    metrics::Phase::TreeHeuristics,
                    view.clock_ctx.cumulative_sub_ticks_at_epoch_start,
                )
                .refined_for_rule(cand.rule),
            )
        {
            accepted.push(rec);
        }
    }

    accepted
}

fn cumulative_node_lp_sub(slot: &WorkerSlot, view: &EpochSharedView) -> u64 {
    view.clock_ctx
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
        )
}

fn run_deferred_root_pass(
    slot: &mut WorkerSlot,
    view: &EpochSharedView,
    node_ctx: TreeNodeHeurContext<'_>,
    budget_sub_ticks: u64,
    cancel: Option<&clock::CancelToken>,
) -> Result<TreeHeurOutput, search::SearchError> {
    const DEFERRED_ROOT_RULES: &[heur::RuleFamily] = &[
        heur::RuleFamily::FeasibilityPump,
        heur::RuleFamily::FeasibilityJump,
        heur::RuleFamily::Dive(DiveArm::Coefficient),
    ];

    let mut out = TreeHeurOutput {
        heur_delta: scheduler::SchedulerDelta::new(),
        candidates: Vec::new(),
    };
    let (relaxed, dual_bound_f64) = resolve_tree_heur_relaxation(view, slot, &node_ctx);
    let comp_headroom = tree_comp_headroom(view, &slot.heur_suite);
    let unclipped = budget_sub_ticks.saturating_add(comp_headroom);
    // The remaining work limit is a stop cap only; the rules plan against `unclipped`.
    let stop_cap = node_ctx.stop_sub_ticks;
    if unclipped == 0 || stop_cap == Some(0) {
        out.heur_delta.mark_deferred_root_fired();
        out.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Root,
            None,
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            0,
            0,
        );
        return Ok(out);
    }

    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let mut h_frame = slot
        .state
        .runtime
        .clock
        .push_bounded_frame_sub_ticks(unclipped, stop_cap);
    slot.heur_suite.set_dual_bound(dual_bound_f64);
    let live_lp = match node_ctx.live_lp {
        LiveLpAccess::ReuseWorkerLp => Some(&mut slot.state.relaxation.lp),
        LiveLpAccess::Detached => None,
    };
    let cands = slot.heur_suite.run_rules_with_live_lp(
        suite::SuiteStageRequest {
            stage: heur::ExecutionStage::Root,
            model: &view.ctx.problems.kernel_model,
            active_slot: view.ctx.objective.active_slot,
            relaxation: relaxed.as_ref(),
            structure: Some(&view.ctx.problems.structure),
            regime: epoch::incumbent_only_regime(
                view.bounds.incumbent_bound.as_ref(),
                &view.clock_ctx.metrics,
                &view.runtime.heur_scheduler,
            ),
            metrics: &view.clock_ctx.metrics,
            stage_budget_sub_ticks: Some(budget_sub_ticks),
            cancel,
            selected_rules: Some(DEFERRED_ROOT_RULES),
            sub_presolver: Some(&crate::sub_presolve::PresolveAdapter),
            sub_solver: Some(&crate::sub_solve::SUB_SOLVER),
        },
        dive::DiveHints::new()
            .with_root_point(view.primals.root_primals.as_deref().map(Vec::as_slice))
            .with_pseudocosts(Some(slot.state.policies.branch_selector.table())),
        node_ctx.local_boxes,
        live_lp,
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
    let suite_delta = slot.heur_suite.take_last_delta();
    // The one-shot pass is deferred root work, so the tree pools never pay for it.
    record_tree_heur_metrics(slot, metrics::Phase::RootHeuristics, spent, sw);
    out.heur_delta.cost_samples.extend(suite_delta.cost_samples);
    out.candidates = evaluate_tree_candidates(slot, view, cands, cancel);

    let node_lp_sub = cumulative_node_lp_sub(slot, view);
    let root_lp_sub = view
        .clock_ctx
        .metrics
        .phase_sub_ticks(metrics::Phase::RootLp);
    let mut rule_spent = [0_u64; heur::RuleFamily::COUNT];
    let mut rule_ran = [false; heur::RuleFamily::COUNT];
    for ev in &suite_delta.events {
        if let scheduler::RuleLane::Rule { rule: Some(r), .. } = ev.lane {
            if let Some(acc) = rule_spent.get_mut(r.index()) {
                *acc = acc.saturating_add(ev.work_spent_sub_ticks);
            }
            if let Some(flag) = rule_ran.get_mut(r.index()) {
                *flag = true;
            }
        }
    }
    let mut recorded_total = 0_u64;
    for rule in heur::RuleFamily::ALL {
        if !rule_ran.get(rule.index()).copied().unwrap_or(false) {
            continue;
        }
        let delta_work = rule_spent.get(rule.index()).copied().unwrap_or(0);
        let rule_best = out
            .candidates
            .iter()
            .filter(|c| c.point.rule == Some(rule))
            .min_by(|a, b| a.point.objective.cmp(&b.point.objective))
            .filter(|c| {
                view.bounds
                    .incumbent_bound
                    .as_ref()
                    .is_none_or(|inc| c.point.objective < *inc)
            });
        let (outcome, imp_frac) = if let Some(best) = rule_best {
            (
                scheduler::IncumbentOutcome::FoundIncumbent,
                scheduler::compute_improvement_frac_and_ppm(
                    view.bounds.incumbent_bound.as_ref(),
                    &best.point.objective,
                    dual_bound_f64,
                )
                .0,
            )
        } else {
            (scheduler::IncumbentOutcome::NoImprovement, 0.0)
        };
        let lp_sub = epoch::tree_lp_axis_sub_ticks(
            rule.lns_class() == heur::LnsClass::Lns,
            node_lp_sub,
            root_lp_sub,
        );
        out.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Root,
            Some(rule),
            outcome,
            imp_frac,
            delta_work,
            lp_sub,
        );
        recorded_total = recorded_total.saturating_add(delta_work);
    }
    let unattributed = spent.saturating_sub(recorded_total);
    if unattributed > 0 || out.heur_delta.events.is_empty() {
        let unattributed_best = out
            .candidates
            .iter()
            .filter(|c| {
                c.point
                    .rule
                    .is_none_or(|r| !rule_ran.get(r.index()).copied().unwrap_or(false))
            })
            .min_by(|a, b| a.point.objective.cmp(&b.point.objective))
            .filter(|c| {
                view.bounds
                    .incumbent_bound
                    .as_ref()
                    .is_none_or(|inc| c.point.objective < *inc)
            });
        let (unattr_outcome, unattr_frac) = if let Some(best) = unattributed_best {
            (
                scheduler::IncumbentOutcome::FoundIncumbent,
                scheduler::compute_improvement_frac_and_ppm(
                    view.bounds.incumbent_bound.as_ref(),
                    &best.point.objective,
                    dual_bound_f64,
                )
                .0,
            )
        } else {
            (scheduler::IncumbentOutcome::NoImprovement, 0.0)
        };
        out.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Root,
            None,
            unattr_outcome,
            unattr_frac,
            unattributed,
            0,
        );
    }
    out.heur_delta.mark_deferred_root_fired();

    Ok(out)
}

fn dispatch_worker_tree_heur(
    slot: &mut WorkerSlot,
    view: &EpochSharedView,
    assignment: &epoch::WorkerEpochAssignment,
    mut node_ctx: TreeNodeHeurContext<'_>,
    cancel: Option<&clock::CancelToken>,
) -> Result<TreeHeurOutput, search::SearchError> {
    let empty_out = TreeHeurOutput {
        heur_delta: scheduler::SchedulerDelta::new(),
        candidates: Vec::new(),
    };
    if view.mip_policy.heur.enabled.is_off()
        || cert_policy::CertificationPolicy::from_policy(view.mip_policy.cert).emit_vipr_certificate
    {
        return Ok(empty_out);
    }

    if assignment.heur_mode == epoch::TreeHeurMode::DeferredRoot {
        if slot.heur_runtime.deferred_root_fired
            || view.runtime.heur_scheduler.is_deferred_root_fired()
        {
            return Ok(empty_out);
        }
        slot.heur_runtime.deferred_root_fired = true;
        let deferred_budget = assignment
            .tree_heur_cap_sub_ticks
            .unwrap_or_else(|| clock::DetClock::work_units_to_sub_ticks(524_288));
        return run_deferred_root_pass(slot, view, node_ctx, deferred_budget, cancel);
    }

    let Some(heur_rule) = assignment.tree_heur else {
        return Ok(empty_out);
    };
    let lns_need = tree_lns_need(view, heur_rule);
    if assignment
        .tree_heur_cap_sub_ticks
        .is_some_and(|cap| cap < lns_need)
    {
        return Ok(empty_out);
    }

    let Some(tree_budget) = compute_tree_heur_budget(
        view,
        heur_rule,
        lns_need,
        assignment.tree_heur_cap_sub_ticks,
    ) else {
        return Ok(empty_out);
    };
    if matches!(
        heur_rule,
        heur::RuleFamily::Rens | heur::RuleFamily::Crossover
    ) {
        node_ctx.local_boxes = None;
    }

    run_tree_heur_pass(slot, view, heur_rule, node_ctx, tree_budget, cancel)
}

/// One useful tree call of the LNS `rule`; `0` for Standard rules.
fn tree_lns_need(view: &EpochSharedView, rule: heur::RuleFamily) -> u64 {
    if rule.lns_class() == heur::LnsClass::Lns {
        epoch::tree_lns_need_sub_ticks(
            rule,
            epoch::TreeRuleCosts::for_model(
                &view.ctx.problems.kernel_model,
                view.mip_policy.execution.family_weights(),
            ),
            &view.clock_ctx.metrics,
            &view.runtime.heur_scheduler,
            &view.mip_policy.heur.submip,
        )
    } else {
        0
    }
}

fn run_tree_heur_pass(
    slot: &mut WorkerSlot,
    view: &EpochSharedView,
    heur_rule: heur::RuleFamily,
    node_ctx: TreeNodeHeurContext<'_>,
    budget_sub_ticks: u64,
    cancel: Option<&clock::CancelToken>,
) -> Result<TreeHeurOutput, search::SearchError> {
    let mut out = TreeHeurOutput {
        heur_delta: scheduler::SchedulerDelta::new(),
        candidates: Vec::new(),
    };
    let (relaxed, dual_bound_f64) = resolve_tree_heur_relaxation(view, slot, &node_ctx);
    let comp_headroom = tree_comp_headroom(view, &slot.heur_suite);
    let unclipped = budget_sub_ticks.saturating_add(comp_headroom);
    if unclipped == 0 || node_ctx.stop_sub_ticks == Some(0) {
        return Ok(out);
    }
    let reg = regime::SearchRegime::from_f64_bounds_and_metrics(
        view.bounds
            .incumbent_bound
            .as_ref()
            .map(number::Rational::to_f64_lossy),
        None,
        dual_bound_f64,
        &view.clock_ctx.metrics,
        view.runtime.heur_scheduler.global_consecutive_misses(),
        regime::RegimeConfig::default(),
    );
    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let mut h_frame = slot
        .state
        .runtime
        .clock
        .push_bounded_frame_sub_ticks(unclipped, node_ctx.stop_sub_ticks);
    let selected_slice = std::slice::from_ref(&heur_rule);
    slot.heur_suite.set_dual_bound(dual_bound_f64);
    let live_lp = match node_ctx.live_lp {
        LiveLpAccess::ReuseWorkerLp => Some(&mut slot.state.relaxation.lp),
        LiveLpAccess::Detached => None,
    };
    let cands = slot.heur_suite.run_rules_with_live_lp(
        suite::SuiteStageRequest {
            stage: heur::ExecutionStage::Tree,
            model: &view.ctx.problems.kernel_model,
            active_slot: view.ctx.objective.active_slot,
            relaxation: relaxed.as_ref(),
            structure: Some(&view.ctx.problems.structure),
            regime: reg,
            metrics: &view.clock_ctx.metrics,
            stage_budget_sub_ticks: Some(budget_sub_ticks),
            cancel,
            selected_rules: Some(selected_slice),
            sub_presolver: Some(&crate::sub_presolve::PresolveAdapter),
            sub_solver: Some(&crate::sub_solve::SUB_SOLVER),
        },
        dive::DiveHints::new()
            .with_root_point(view.primals.root_primals.as_deref().map(Vec::as_slice))
            .with_pseudocosts(Some(slot.state.policies.branch_selector.table())),
        node_ctx.local_boxes,
        live_lp,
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
    let suite_delta = slot.heur_suite.take_last_delta();
    out.heur_delta.cost_samples.extend(suite_delta.cost_samples);
    record_tree_heur_metrics(slot, metrics::Phase::TreeHeuristics, spent, sw);
    out.candidates = evaluate_tree_candidates(slot, view, cands, cancel);

    let node_lp_sub = cumulative_node_lp_sub(slot, view);
    let root_lp_sub = view
        .clock_ctx
        .metrics
        .phase_sub_ticks(metrics::Phase::RootLp);
    let is_lns = heur_rule.lns_class() == heur::LnsClass::Lns;
    let lp_sub = epoch::tree_lp_axis_sub_ticks(is_lns, node_lp_sub, root_lp_sub);

    // Propagate any post-incumbent CutoffJump delta from run_rules_with_live_lp so
    // CutoffJump ROI, misses, and spend are merged alongside the primary rule.
    let jump_rule = heur::RuleFamily::CutoffJump;
    let jump_spent: u64 = if heur_rule != jump_rule {
        suite_delta
            .events
            .iter()
            .filter_map(|ev| match ev.lane {
                scheduler::RuleLane::Rule { rule: Some(r), .. } if r == jump_rule => {
                    Some(ev.work_spent_sub_ticks)
                }
                _ => None,
            })
            .sum()
    } else {
        0
    };
    let jump_ran = heur_rule != jump_rule
        && suite_delta.events.iter().any(|ev| {
            matches!(
                ev.lane,
                scheduler::RuleLane::Rule { rule: Some(r), .. } if r == jump_rule
            )
        });
    let jump_work = if jump_ran {
        let jump_cand = out
            .candidates
            .iter()
            .filter(|c| c.point.rule == Some(jump_rule))
            .min_by(|a, b| a.point.objective.cmp(&b.point.objective))
            .filter(|c| {
                view.bounds
                    .incumbent_bound
                    .as_ref()
                    .is_none_or(|inc| c.point.objective < *inc)
            });
        let (jump_outcome, jump_frac) = if let Some(c) = jump_cand {
            (
                scheduler::IncumbentOutcome::FoundIncumbent,
                scheduler::compute_improvement_frac_and_ppm(
                    view.bounds.incumbent_bound.as_ref(),
                    &c.point.objective,
                    dual_bound_f64,
                )
                .0,
            )
        } else {
            (scheduler::IncumbentOutcome::NoImprovement, 0.0)
        };
        out.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(jump_rule),
            jump_outcome,
            jump_frac,
            jump_spent,
            epoch::tree_lp_axis_sub_ticks(false, node_lp_sub, root_lp_sub),
        );
        out.heur_delta.record_tree_work(jump_spent);
        jump_spent
    } else {
        0
    };

    let main_spent = spent.saturating_sub(jump_work);
    let main_cand = out
        .candidates
        .iter()
        .filter(|c| c.point.rule == Some(heur_rule) || jump_work == 0)
        .filter(|c| {
            view.bounds
                .incumbent_bound
                .as_ref()
                .is_none_or(|inc| c.point.objective < *inc)
        })
        .min_by(|a, b| a.point.objective.cmp(&b.point.objective));
    let delta_outcome = scheduler::IncumbentOutcome::from_option(main_cand);
    let main_frac = main_cand.map_or(0.0, |c| {
        scheduler::compute_improvement_frac_and_ppm(
            view.bounds.incumbent_bound.as_ref(),
            &c.point.objective,
            dual_bound_f64,
        )
        .0
    });
    out.heur_delta.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(heur_rule),
        delta_outcome,
        main_frac,
        main_spent,
        lp_sub,
    );
    out.heur_delta.record_tree_work(main_spent);

    Ok(out)
}

fn compute_tree_heur_budget(
    view: &EpochSharedView,
    heur_rule: heur::RuleFamily,
    lns_need_sub_ticks: u64,
    phase_rem_cap_sub_ticks: Option<u64>,
) -> Option<u64> {
    let node_lp_sub = view
        .clock_ctx
        .metrics
        .phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = view
        .clock_ctx
        .metrics
        .phase_sub_ticks(metrics::Phase::RootLp);
    let lp_ref = node_lp_sub.saturating_add(root_lp_sub.min(node_lp_sub));
    if heur_rule.lns_class() == heur::LnsClass::Lns {
        // Smoothly scale LNS share from SearchRegime normalized gap, bounding pre-incumbent
        // RENS spend strictly below incumbent-based LNS so Standard discovery isn't crowded out.
        let lns_cap = view.mip_policy.heur.submip.submip_work_cap.sub_ticks();
        let share_frac =
            if heur_rule == heur::RuleFamily::Rens && view.bounds.incumbent_bound.is_none() {
                0.125 + 0.075 * view.runtime.search_regime.normalized_gap()
            } else {
                0.25 + 0.125 * view.runtime.search_regime.normalized_gap()
            };
        let share = ((lp_ref as f64) * share_frac).round() as u64;
        let raw = share.max(lns_need_sub_ticks).min(lns_cap);
        return Some(phase_rem_cap_sub_ticks.map_or(raw, |cap| raw.min(cap).max(1)));
    }

    // A Standard rule gets at least its smallest useful call, or is skipped.
    let (useful_floor, ceiling) = standard_rule_bounds(view, heur_rule);
    let raw = ceiling.max(useful_floor);
    match phase_rem_cap_sub_ticks {
        None => Some(raw),
        Some(cap) => (cap >= useful_floor).then(|| raw.min(cap).max(1)),
    }
}

/// Smallest useful and largest tree budget of `rule`.
fn standard_rule_bounds(view: &EpochSharedView, rule: heur::RuleFamily) -> (u64, u64) {
    let costs = epoch::TreeRuleCosts::for_model(
        &view.ctx.problems.kernel_model,
        view.mip_policy.execution.family_weights(),
    );
    let heur_pol = &view.mip_policy.heur;
    (
        epoch::min_useful_tree_cost_sub_ticks(
            rule,
            costs,
            &view.clock_ctx.metrics,
            &view.runtime.heur_scheduler,
            heur_pol,
        ),
        epoch::standard_tree_budget_ceiling(rule, costs, &view.clock_ctx.metrics, heur_pol),
    )
}

/// Bundled parameters calling [`incumbent_from_heur_candidate`].
pub(crate) struct HeurEvalInput<'a> {
    pub(crate) ctx: &'a state::LevelContext,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) incumbent_bound: Option<&'a number::Rational>,
    pub(crate) held_limits: &'a [number::Rational],
    pub(crate) found_at_node: u64,
    pub(crate) found_work_sub_ticks: u64,
    pub(crate) discovery: search::Discovery,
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
        cutoff_rule: cutoff_rule_for_ctx(input.ctx),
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
        cand.rule,
        input.found_at_node,
        input.found_work_sub_ticks,
        input.discovery.refined_for_rule(cand.rule),
    )
}

/// Converts a verified [`state::IncumbentCandidate`] cleanly into a full original-space
/// [`search::IncumbentRecord`] with original-problem objective coordinates.
pub(crate) fn incumbent_from_eval_candidate(
    ctx: &state::LevelContext,
    cand: &state::IncumbentCandidate,
    source: heur::CandidateSource,
    rule: Option<heur::RuleFamily>,
    found_at_node: u64,
    found_work_sub_ticks: u64,
    discovery: search::Discovery,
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

    Some(search::IncumbentRecord::new(
        heur::PrimalCandidate {
            values: orig_vals,
            objective: active_obj,
            source,
            rule,
        },
        found_at_node,
        found_work_sub_ticks,
        lvl_objs,
        cand.source,
        discovery,
    ))
}

fn sync_worker_pool_cuts_for_node(
    slot: &mut WorkerSlot,
    view: &EpochSharedView,
    node_opt: Option<&store::StoredNode>,
) -> Result<(), search::SearchError> {
    if !view
        .mip_policy
        .search
        .epoch
        .delta_sync_cuts_and_clauses
        .is_on()
    {
        slot.cursors.cuts_rev = view.tables.pool.rev;
        return Ok(());
    }
    if slot.cursors.cuts_rev == view.tables.pool.rev {
        return Ok(());
    }

    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let base_rows = slot
        .lowered
        .linear_row_map
        .len()
        .saturating_add(slot.lowered.card_row_map.len());
    let policy_pool_cap = usize::try_from(view.mip_policy.cuts.pool_capacity.get())
        .unwrap_or(4_096)
        .max(1);
    let base_cut_cap = base_rows.div_ceil(2).max(32).min(policy_pool_cap);
    let pool_ref = view
        .tables
        .pool
        .table
        .as_deref()
        .unwrap_or(&slot.local_pool);
    let desired_all = pool_ref.valid_stamped_refs(view.ctx.objective.active_level, None);
    slot.state.runtime.clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(desired_all.len()).unwrap_or(u64::MAX),
    );
    let live_entry = |s: &pool::StampedRowRef| {
        pool_ref
            .entry(s.row_ref)
            .filter(|e| e.generation() == s.generation)
    };
    let active_dual_cuts = desired_all
        .iter()
        .filter(|s| live_entry(s).is_some_and(pool::PoolEntry::is_reusable))
        .count();
    let has_sticky = desired_all
        .iter()
        .any(|s| live_entry(s).is_some_and(pool::PoolEntry::is_sticky));
    let unseen_sticky = if has_sticky {
        let active_set: BTreeSet<_> = slot
            .worker_cuts
            .iter()
            .filter(|rec| !rec.deactivated)
            .map(|rec| rec.stamped)
            .collect();
        desired_all
            .iter()
            .filter(|s| {
                !active_set.contains(s) && live_entry(s).is_some_and(pool::PoolEntry::is_sticky)
            })
            .count()
    } else {
        0
    };
    let basis_cuts = if slot.cursors.cuts_rev == 0
        && let Some(node) = node_opt
        && node.tree.depth == 0
        && let Some(ref bas) = node.payload.basis
    {
        usize::try_from(bas.snapshot.rows())
            .unwrap_or(0)
            .saturating_sub(base_rows)
    } else {
        slot.state.relaxation.lp.dynamic_cut_count()
    };
    let target_cut_cap = base_cut_cap
        .max(active_dual_cuts)
        .max(basis_cuts.saturating_add(unseen_sticky))
        .min(policy_pool_cap);
    let desired_set: BTreeSet<pool::StampedRowRef> = desired_all.iter().copied().collect();
    let mut desired = Vec::with_capacity(desired_all.len().min(target_cut_cap));
    let mut chosen_set = BTreeSet::new();
    for rec in &slot.worker_cuts {
        if desired.len() >= target_cut_cap {
            break;
        }
        if !rec.deactivated && desired_set.contains(&rec.stamped) && chosen_set.insert(rec.stamped)
        {
            desired.push(rec.stamped);
        }
    }
    if desired.len() < target_cut_cap {
        let mut candidates = desired_all
            .into_iter()
            .filter(|stamped| !chosen_set.contains(stamped))
            .filter_map(|stamped| {
                let entry = pool_ref.entry(stamped.row_ref)?;
                (entry.generation() == stamped.generation).then_some((
                    !entry.is_sticky(),
                    entry.activations() <= 1,
                    stamped.generation,
                    Reverse(entry.activations()),
                    entry.age(),
                    stamped,
                ))
            })
            .collect::<Vec<_>>();
        if !candidates.is_empty() {
            let log_n = usize::try_from(candidates.len().ilog2())
                .unwrap_or(0)
                .saturating_add(1);
            slot.state.runtime.clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(candidates.len().saturating_mul(log_n)).unwrap_or(u64::MAX),
            );
            candidates.sort_by_key(|item| (item.0, item.1, item.2, item.3, item.4, item.5));
        }
        for (_, _, _, _, _, stamped) in candidates
            .into_iter()
            .take(target_cut_cap.saturating_sub(desired.len()))
        {
            desired.push(stamped);
        }
    }
    desired.sort_by_key(|stamped| (stamped.generation, stamped.row_ref));
    slot.state.runtime.clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(slot.worker_cuts.len().saturating_add(desired.len())).unwrap_or(u64::MAX),
    );
    let delta = pool_ref.sync_worker_delta(&mut slot.worker_cuts, &desired);

    let needs_rebuild = delta.generation_mismatch_detected
        || slot.state.relaxation.lp.dynamic_cut_count() >= target_cut_cap.saturating_mul(2);
    if needs_rebuild {
        let prev_basis = slot.state.relaxation.lp.primal_iterate().map(|_| {
            slot.state
                .relaxation
                .lp
                .capture_basis(basis::CaptureWeights::Include)
        });
        let mut fresh_lp =
            session::LpSession::from_lowered(Arc::clone(&slot.lowered), view.mip_policy.lp_bridge);
        fresh_lp.activate_objective(view.ctx.objective.active_slot)?;
        let items: Vec<_> = slot
            .worker_cuts
            .iter()
            .filter(|rec| !rec.deactivated)
            .filter_map(|rec| live_entry(&rec.stamped).map(|e| (rec.stamped.row_ref, e)))
            .collect();
        append_global_pool_cuts(&mut fresh_lp, &mut slot.state.runtime.clock, items);
        if let Some(ref b_state) = prev_basis {
            let _ = fresh_lp.load_basis_or_adapt(b_state);
        }
        slot.state.relaxation.lp = fresh_lp;
        slot.state.on_lp_rebuilt();
    } else if !delta.added.is_empty() {
        let items: Vec<_> = delta
            .added
            .iter()
            .filter_map(|s| live_entry(s).map(|e| (s.row_ref, e)))
            .collect();
        append_global_pool_cuts(
            &mut slot.state.relaxation.lp,
            &mut slot.state.runtime.clock,
            items,
        );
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
    slot.cursors.cuts_rev = view.tables.pool.rev;

    Ok(())
}

fn append_global_pool_cuts(
    lp: &mut session::LpSession,
    clk: &mut clock::DetClock,
    items: Vec<(row_origin::RowRef, &pool::PoolEntry)>,
) {
    if items.is_empty() {
        return;
    }
    let nnz: usize = items.iter().map(|&(_, e)| e.cut().terms().len()).sum();
    clk.record(
        clock::CounterFamily::Cut,
        u64::try_from(items.len()).unwrap_or(u64::MAX),
    );
    clk.record(
        clock::CounterFamily::Scan,
        u64::try_from(nnz).unwrap_or(u64::MAX),
    );
    let rows: Vec<(&[(column::Id, i64)], domain::Range)> = items
        .iter()
        .map(|&(_, e)| (e.cut().terms(), domain::Range::AtMost(e.cut().upper())))
        .collect();
    if let Ok(appended) = lp.append_global_integer_rows(&rows) {
        for (maybe_id, (rref, _)) in appended.into_iter().zip(items) {
            if let Some(row_id) = maybe_id {
                lp.set_dynamic_cut_ref(row_id, rref);
            }
        }
    }
}

#[cfg(feature = "vipr")]
fn record_node_step_vipr(
    frag: &mut stitch::FragmentBuilder,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    cached_leaf_model: Option<&cert_leaf::CachedLeafModel>,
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
        let claim = cert_leaf::derive_exact_leaf_with_hint_cached_into_fragment(
            frag,
            &ctx.problems.problem,
            node.id,
            ctx.objective.active_level,
            &mip_policy.lp_bridge,
            None,
            cached_leaf_model,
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
    use milp_cuts::pool;
    use milp_heur::scheduler;
    use milp_model::kernel::{conflict, metrics, model, structure, trail};
    use milp_model::kernel::{cut, cut_proof};
    use milp_model::policy;

    use crate::branch::{self, reduced_costs, state, worker};

    fn sync_worker_pool_cuts(
        slot: &mut super::WorkerSlot,
        view: &super::EpochSharedView,
    ) -> Result<(), crate::SearchError> {
        super::sync_worker_pool_cuts_for_node(slot, view, None)
    }

    fn new_worker_slot(
        worker_id: clock::WorkerId,
        ctx: &state::LevelContext,
        mip_policy: &policy::MipPolicy,
        epoch_gen: u32,
    ) -> Result<super::WorkerSlot, crate::SearchError> {
        let lowered = Arc::new(milp_model::lp_bridge::direct::lower_kernel_model(
            &ctx.problems.kernel_model,
        )?);
        super::WorkerSlot::new_with_lowered(worker_id, ctx, lowered, None, mip_policy, epoch_gen)
    }

    // Lazily built node boxes equal the eager build across a column ladder, and capturing them
    // costs the tightenings copied, not the column count.
    #[test]
    fn lazy_node_boxes_match_the_eager_build_and_capture_flat_in_columns() {
        let mut capture_work = Vec::new();
        for n in [8_usize, 256, 4096] {
            let mut b = problem::builder::Builder::new();
            let cols: Vec<_> = (0..n).map(|_| b.add_integer(0, 9).expect("x")).collect();
            let km = Arc::new(model::Model::from_problem(&b.build().expect("p")).expect("km"));
            let mut tr = trail::Trail::from_model(&km);
            let pick = |k: usize| *cols.get((k * 37 + 11) % n).expect("col");
            for k in 0..6 {
                let lit = if k % 2 == 0 {
                    trail::Literal::upper(pick(k), 7 - i64::try_from(k).expect("k"))
                } else {
                    trail::Literal::lower(pick(k), 1)
                };
                let _ = tr.push_decision(lit);
            }
            let global = structure::global_validity();
            let fixings = Arc::new(vec![
                reduced_costs::GlobalFixing::new(pick(7), domain::Side::Upper, 4, global),
                reduced_costs::GlobalFixing::new(pick(0), domain::Side::Upper, 3, global),
            ]);
            let deltas = [
                branch::trail::PendingBoundDelta::new(
                    pick(8),
                    domain::Side::Lower,
                    2,
                    branch::trail::BoxOrigin::Exact,
                ),
                branch::trail::PendingBoundDelta::new(
                    pick(1),
                    domain::Side::Upper,
                    5,
                    branch::trail::BoxOrigin::Exact,
                ),
            ];
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let t0 = clk.spent_sub_ticks();
            let lazy = super::LazyNodeBoxes::from_parts(&km, &tr, &fixings, &deltas, &mut clk);
            capture_work.push(clk.spent_sub_ticks() - t0);
            let eager = super::dense_node_boxes(&tr, &fixings, &deltas);
            assert_ne!(
                eager.as_slice(),
                trail::Trail::from_model(&km).boxes(),
                "n={n}"
            );
            assert_eq!(lazy.build(&mut clk), eager, "n={n}");
        }
        assert!(
            capture_work.windows(2).all(|w| w.first() == w.last()),
            "{capture_work:?}"
        );
    }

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

        let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        let mut shared_pool = pool::CutPool::with_capacity(16);
        let proof = cut_proof::CutProof::combined(
            prob.validity(),
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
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
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: Some(pool_arc),
                    rev,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new(1))),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 0,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 0,
                metrics: metrics::Metrics::new(),
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::SingleWorker,
                num_workers: 1,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };

        let view1 = mk_view(Arc::new(shared_pool.clone()), 1);
        sync_worker_pool_cuts(&mut slot, &view1).expect("sync1");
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
        sync_worker_pool_cuts(&mut slot, &view2).expect("sync2");
        assert_eq!(slot.worker_cuts.len(), 1);
        assert_eq!(slot.worker_cuts.first().map(|r| r.stamped), Some(s2));
        // Rebuilt LP session must contain strictly the new cut (count = 1), never stale row!
        assert_eq!(slot.state.relaxation.lp.dynamic_cut_count(), 1);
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
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: Some(Arc::new(pool::CutPool::with_capacity(4))),
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new(1))),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: Some(milp_exact::number::Rational::from(10_i64)),
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 1,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 1,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 1,
                metrics,
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::SingleWorker,
                num_workers: 1,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };

        // Without samples, a cold solve or a node mean, one useful call is setup plus two root LPs.
        let rins = super::heur::RuleFamily::Rins;
        let need = super::tree_lns_need(&view, rins);
        assert!(need >= wu(800_000) && need < wu(801_000), "{need}");
        let rins_budget =
            super::compute_tree_heur_budget(&view, rins, need, None).expect("funded tree budget");
        assert_eq!(
            rins_budget, need,
            "a low node-LP share is raised to one useful call"
        );
        let clamped_budget = super::compute_tree_heur_budget(&view, rins, need, Some(wu(2_048)))
            .expect("funded tree budget");
        assert_eq!(
            clamped_budget,
            wu(2_048),
            "phase remaining cap must hard-clamp tree LNS budget"
        );
        let round_budget =
            super::compute_tree_heur_budget(&view, super::heur::RuleFamily::Rounding, 0, None)
                .expect("funded tree budget");
        assert!(
            round_budget < wu(8_192),
            "low NodeLp must keep standard tree heur budget proportional ({round_budget})"
        );

        let mut high_metrics = metrics::Metrics::new();
        high_metrics.merge_delta(&metrics::MetricsDelta {
            nodes_processed: 600,
            ..Default::default()
        });
        high_metrics.record_phase(metrics::Phase::RootLp, wu(2_000_000));
        high_metrics.record_phase(metrics::Phase::NodeLp, wu(6_000_000));
        let high_view = super::EpochSharedView {
            clock_ctx: super::EpochClockContext {
                metrics: high_metrics,
                ..view.clock_ctx
            },
            ..view
        };
        let dive_budget = super::compute_tree_heur_budget(
            &high_view,
            super::heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional),
            0,
            None,
        )
        .expect("funded tree budget");
        assert_eq!(
            dive_budget,
            wu(500_000),
            "below its 64-step horizon a dive is bounded by lp_ref / 16"
        );
        let pump_budget = super::compute_tree_heur_budget(
            &high_view,
            super::heur::RuleFamily::FeasibilityPump,
            0,
            None,
        )
        .expect("funded tree budget");
        assert_eq!(pump_budget, dive_budget);
        let lp_free_budget =
            super::compute_tree_heur_budget(&high_view, super::heur::RuleFamily::Rounding, 0, None)
                .expect("funded tree budget");
        assert!(
            lp_free_budget < wu(8_192),
            "an LP-free call is bounded by its sweep horizon, not the LP share ({lp_free_budget})"
        );

        // A phase cap below the smallest useful call skips the rule.
        let dive_rule =
            super::heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional);
        let (dive_floor, _) = super::standard_rule_bounds(&high_view, dive_rule);
        assert!(dive_floor > wu(10_000).saturating_mul(4));
        assert_eq!(
            super::compute_tree_heur_budget(&high_view, dive_rule, 0, Some(dive_floor - 1)),
            None
        );
        assert_eq!(
            super::compute_tree_heur_budget(&high_view, dive_rule, 0, Some(dive_floor)),
            Some(dive_floor)
        );
    }

    #[test]
    fn single_worker_execute_preserves_plunge_child_order() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear_domain(
            vec![(x0, 2), (x1, 2), (x2, 2)],
            domain::Range::AtLeast(3),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 2), (x1, 3), (x2, 5)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        let root_node = super::store::StoredNode::root(super::space::node::NodeId::new(0, 1), 0);
        let mut queue = super::store::FrontierQueue::new(mip.branch.node_selection);
        queue.push(root_node);
        let popped = queue.pop_next().expect("root popped");

        let view = super::EpochSharedView {
            ctx: Arc::clone(&ctx),
            mip_policy: mip,
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: Some(Arc::new(pool::CutPool::with_capacity(4))),
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new(2))),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 0,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 0,
                metrics: metrics::Metrics::new(),
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::SingleWorker,
                num_workers: 1,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };
        let assignment = super::epoch::WorkerEpochAssignment {
            worker_id: clock::WorkerId::MAIN,
            kind: super::search::EpochTaskKind::NodeBatch,
            node: Some(popped),
            tree_heur: None,
            tree_heur_cap_sub_ticks: None,
            heur_mode: super::epoch::TreeHeurMode::SingleSlot,
            apply_tree_cuts: false,
            work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
        };
        let res = super::execute_worker_assignment(&mut slot, &assignment, &view, None)
            .expect("worker step");

        assert_eq!(
            res.spawned.len(),
            2,
            "root LP relaxation is fractional and must branch"
        );
        let expected_plunge_delta = res
            .spawned
            .first()
            .and_then(|n| n.payload.deltas.last())
            .map(|d| (d.column, d.side, d.value));
        for child in res.spawned {
            queue.push(child);
        }
        let plunged = queue.pop_next().expect("plunged child");
        let actual_delta = plunged
            .payload
            .deltas
            .last()
            .map(|d| (d.column, d.side, d.value));
        assert_eq!(
            actual_delta, expected_plunge_delta,
            "SingleWorker must plunge into spawned[0] first"
        );
    }

    #[test]
    fn worker_cut_sync_retains_root_cuts_in_generation_order_before_tree_cuts() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..4).map(|_| b.add_binary().expect("x")).collect();
        for i in 0..4 {
            let x_a = vars.get(i).copied().expect("xa");
            let x_b = vars.get((i + 1) % 4).copied().expect("xb");
            b.add_linear_domain(
                vec![(x_a, 1), (x_b, 1)],
                domain::Range::AtLeast(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(i).unwrap_or(0),
                )),
            )
            .expect("row");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        // Base cap = base_rows.div_ceil(2).max(32) = 32; 32 active root cuts remain retained.
        let mut shared_pool = pool::CutPool::with_capacity(128);
        let proof = cut_proof::CutProof::combined(
            prob.validity(),
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );

        // Insert 32 root cuts (activated in primary LP, activations >= 2), freeing slot 0 first so a
        // later cut reuses slot 0 with a higher generation.
        let mut root_refs = Vec::new();
        let x0 = vars.first().copied().expect("x0");
        let x1 = vars.get(1).copied().expect("x1");
        let sacrificial = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, 99), (x1, 1)],
            99,
            proof.clone(),
        )
        .expect("sac");
        let sac_ref = shared_pool.insert(sacrificial).expect("sac_ins");
        for k in 0..32_i64 {
            let c = cut::Cut::new(
                cut::SeparatorSlot::Mir,
                vec![(x0, k + 1), (x1, 1)],
                k + 2,
                proof.clone(),
            )
            .expect("root_cut");
            let sref = shared_pool.insert(c).expect("root_ins");
            shared_pool.mark_active(sref.row_ref);
            root_refs.push(sref);
        }
        let _ = shared_pool.remove(sac_ref.row_ref);
        // Reusing freed slot 0 for a later tree cut (activations == 1, age == 0, higher generation).
        let tree_reused =
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 77), (x1, 2)], 78, proof)
                .expect("tree_cut");
        let tree_sref = shared_pool.insert(tree_reused).expect("tree_ins");
        assert_eq!(tree_sref.row_ref, sac_ref.row_ref);

        let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        let view = super::EpochSharedView {
            ctx,
            mip_policy: mip,
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: Some(Arc::new(shared_pool)),
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new(1))),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 0,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 0,
                metrics: metrics::Metrics::new(),
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::SingleWorker,
                num_workers: 1,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };

        sync_worker_pool_cuts(&mut slot, &view).expect("sync");
        assert_eq!(slot.worker_cuts.len(), 32);
        let retained: Vec<_> = slot.worker_cuts.iter().map(|r| r.stamped).collect();
        assert!(
            !retained.contains(&tree_sref),
            "later unactivated tree cut reusing slot 0 must not displace root cuts"
        );
        assert_eq!(
            retained, root_refs,
            "root cuts must be retained in chronological generation order matching primary_lp"
        );
        assert!(
            slot.state
                .pending
                .metrics
                .phase_sub_ticks
                .get(metrics::Phase::RestartLexHandoff.index())
                .copied()
                .unwrap_or(0)
                > 0,
            "cut pool scan and insertion must be charged honestly to DetClock"
        );
    }

    #[test]
    fn worker_cut_sync_scales_past_256_active_root_cuts_without_thrashing() {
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

        let mut shared_pool = pool::CutPool::with_capacity(512);
        let proof = cut_proof::CutProof::combined(
            prob.validity(),
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );
        for k in 0..300_i64 {
            let c = cut::Cut::new(
                cut::SeparatorSlot::Mir,
                vec![(x0, k + 1), (x1, 1)],
                k + 2,
                proof.clone(),
            )
            .expect("cut");
            let sref = shared_pool.insert(c).expect("ins");
            shared_pool.mark_active(sref.row_ref);
        }

        let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        let view = super::EpochSharedView {
            ctx,
            mip_policy: mip,
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: Some(Arc::new(shared_pool)),
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new(1))),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 0,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 0,
                metrics: metrics::Metrics::new(),
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::SingleWorker,
                num_workers: 1,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };
        sync_worker_pool_cuts(&mut slot, &view).expect("sync");
        assert_eq!(slot.worker_cuts.len(), 300);
        assert_eq!(slot.state.relaxation.lp.dynamic_cut_count(), 300);
    }

    #[test]
    fn tree_lns_cap_reaches_submip_work_cap_and_deferred_root_fires_once() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear_domain(
            vec![(x0, 2), (x1, 2), (x2, 2)],
            domain::Range::AtLeast(3),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 2), (x1, 3), (x2, 5)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mut mip = policy::MipPolicy::default();
        mip.heur.submip.submip_work_cap = policy::DetBudget::from_ticks(2_048);
        let wu = clock::DetClock::work_units_to_sub_ticks;

        let mut high_metrics = metrics::Metrics::new();
        high_metrics.record_phase(metrics::Phase::RootLp, wu(6_000_000));
        high_metrics.record_phase(metrics::Phase::NodeLp, wu(6_000_000));

        let view = super::EpochSharedView {
            ctx: Arc::clone(&ctx),
            mip_policy: mip,
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: Some(Arc::new(pool::CutPool::with_capacity(4))),
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new(1))),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 16,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 2,
                metrics: high_metrics,
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::SingleWorker,
                num_workers: 1,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };

        // 12M lp_ref / 4 * 3/2 = 4.5M WU, clamped at 2,048 ticks (2,097,152 WU) or phase rem cap.
        let unclipped =
            super::compute_tree_heur_budget(&view, super::heur::RuleFamily::Rins, 0, None)
                .expect("funded tree budget");
        assert_eq!(unclipped, policy::DetBudget::from_ticks(2_048).sub_ticks());
        let bounded = super::compute_tree_heur_budget(
            &view,
            super::heur::RuleFamily::Rins,
            0,
            Some(wu(1_500_000)),
        )
        .expect("funded tree budget");
        assert_eq!(bounded, wu(1_500_000));

        let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        let assign = super::epoch::WorkerEpochAssignment {
            worker_id: clock::WorkerId::MAIN,
            kind: super::search::EpochTaskKind::HeuristicRule(
                super::heur::RuleFamily::FeasibilityPump,
            ),
            node: None,
            tree_heur: Some(super::heur::RuleFamily::FeasibilityPump),
            tree_heur_cap_sub_ticks: Some(wu(524_288)),
            heur_mode: super::epoch::TreeHeurMode::DeferredRoot,
            apply_tree_cuts: false,
            work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
        };
        let res1 = super::execute_worker_assignment(&mut slot, &assign, &view, None).expect("run1");
        assert!(slot.heur_runtime.deferred_root_fired);
        assert!(res1.heur_delta.deferred_root_fired);
        assert!(!res1.heur_delta.events.is_empty());
        assert!(!res1.candidates.is_empty());

        let res2 = super::execute_worker_assignment(&mut slot, &assign, &view, None).expect("run2");
        assert!(res2.heur_delta.events.is_empty());
    }

    #[test]
    fn eval_relaxed_obj_uses_active_lex_level_slot() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 10), (x1, 1)],
            1_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 2), (x1, 7)],
            3_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl1");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 1, None);
        let primals = [1.0_f64, 0.5_f64];

        let val = super::eval_relaxed_obj_f64(
            &ctx.problems.kernel_model,
            ctx.objective.active_slot,
            &primals,
        );
        assert!((val - 8.5).abs() < 1e-12);
    }

    #[test]
    fn node_batch_executes_credit_gated_live_node_dive_without_tree_heur_slot() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("x")).collect();
        for &(a, b_idx) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
            b.add_linear_domain(
                vec![
                    (vars.get(a).copied().expect("a"), 1),
                    (vars.get(b_idx).copied().expect("b"), 1),
                ],
                domain::Range::AtLeast(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("row");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        let root_node = super::store::StoredNode::root(super::space::node::NodeId::new(0, 1), 0);
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        let view = super::EpochSharedView {
            ctx: Arc::clone(&ctx),
            mip_policy: mip,
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: Some(Arc::new(pool::CutPool::with_capacity(8))),
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new(1))),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 4,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 1,
                metrics: m,
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::SingleWorker,
                num_workers: 1,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };
        let assign = super::epoch::WorkerEpochAssignment {
            worker_id: clock::WorkerId::MAIN,
            kind: super::search::EpochTaskKind::NodeBatch,
            node: Some(root_node),
            tree_heur: None,
            tree_heur_cap_sub_ticks: None,
            heur_mode: super::epoch::TreeHeurMode::SingleSlot,
            apply_tree_cuts: false,
            work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
        };

        let res = super::execute_worker_assignment(&mut slot, &assign, &view, None)
            .expect("node batch with live dive ok");
        assert!(
            !res.candidates.is_empty(),
            "live-node warm-basis dive must discover an incumbent even when assignment.tree_heur is None"
        );
        let mut merged = super::scheduler::HeurScheduler::default();
        merged.merge_delta(&res.heur_delta);
        assert!(!res.heur_delta.events.is_empty());
        assert!(
            res.heur_delta
                .events
                .iter()
                .any(|ev| ev.outcome == super::scheduler::IncumbentOutcome::FoundIncumbent)
        );
        assert!(slot.heur_runtime.live_dive_spent_sub_ticks > 0);
        for arm in milp_model::kernel::dive::DiveArm::ALL {
            let dive_rule = super::heur::RuleFamily::Dive(arm);
            assert_eq!(
                merged.tree_family_average_work_sub_ticks(dive_rule),
                0,
                "live-node dive must not contaminate periodic offline Dive average work"
            );
            assert_eq!(
                merged.account(dive_rule).calls,
                0,
                "live-node dive must not mutate periodic Dive(arm) calls"
            );
            assert_eq!(
                merged.account(dive_rule).consecutive_misses,
                0,
                "live-node dive must not mutate periodic Dive(arm) consecutive_misses"
            );
        }
        assert_eq!(
            merged.tree_heur_work_sub_ticks(),
            0,
            "live-node dive must not route work through periodic tree work"
        );
        assert!(
            merged.live_dive_work_sub_ticks() > 0,
            "live-node dive must track work in isolated live_dive_work_sub_ticks"
        );
        assert!(
            res.epoch_delta
                .metrics
                .phase_sub_ticks
                .get(metrics::Phase::TreeHeuristics.index())
                .copied()
                .unwrap_or(0)
                > 0
        );
    }

    #[test]
    fn live_node_dive_not_suppressed_by_tie_bound_on_earlier_lex_level() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("x")).collect();
        for &(a, b_idx) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
            b.add_linear_domain(
                vec![
                    (vars.get(a).copied().expect("a"), 1),
                    (vars.get(b_idx).copied().expect("b"), 1),
                ],
                domain::Range::AtLeast(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("row");
        }
        // Level 0 and Level 1: tie on Level 0 does not close lexicographic search!
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, -1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l1");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        // Simulate a worker having previously seen a higher local lower bound equal to incumbent.
        let root_node = super::store::StoredNode::root(super::space::node::NodeId::new(0, 1), 0);
        let inc_bound = milp_exact::number::Rational::from(4_i128);
        slot.heur_runtime.last_dual_bound_f64 = Some(4.0);
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        let view = super::EpochSharedView {
            ctx: Arc::clone(&ctx),
            mip_policy: mip,
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: Some(Arc::new(pool::CutPool::with_capacity(8))),
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new(1))),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: Some(inc_bound),
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 4,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: Some(Arc::new(super::FractionalNodeSnapshot {
                    depth: 0,
                    primals: vec![0.5; 6],
                    lower_bound: Some(milp_exact::number::Rational::from(4_i128)),
                    local_boxes: super::LazyNodeBoxes::from_parts(
                        &ctx.problems.kernel_model,
                        slot.state.relaxation.trail.kernel(),
                        &Arc::new(Vec::new()),
                        &[],
                        &mut slot.state.runtime.clock,
                    ),
                })),
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 1,
                metrics: m,
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::SingleWorker,
                num_workers: 1,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };
        let assign = super::epoch::WorkerEpochAssignment {
            worker_id: clock::WorkerId::MAIN,
            kind: super::search::EpochTaskKind::NodeBatch,
            node: Some(root_node),
            tree_heur: None,
            tree_heur_cap_sub_ticks: None,
            heur_mode: super::epoch::TreeHeurMode::SingleSlot,
            apply_tree_cuts: false,
            work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
        };

        let res = super::execute_worker_assignment(&mut slot, &assign, &view, None)
            .expect("earlier lex tie node batch ok");
        assert!(
            !res.heur_delta.events.is_empty(),
            "local/tie dual bound on Earlier lex level must not suppress live-node diving"
        );
    }

    #[test]
    fn worker_tree_heur_candidate_sets_found_candidate_and_skips_redundant_live_dive() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("x")).collect();
        for &(a, b_idx) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
            b.add_linear_domain(
                vec![
                    (vars.get(a).copied().expect("a"), 1),
                    (vars.get(b_idx).copied().expect("b"), 1),
                ],
                domain::Range::AtLeast(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("row");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        let root_node = super::store::StoredNode::root(super::space::node::NodeId::new(0, 1), 0);
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        let view = super::EpochSharedView {
            ctx: Arc::clone(&ctx),
            mip_policy: mip,
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: Some(Arc::new(pool::CutPool::with_capacity(8))),
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new(1))),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 4,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 1,
                metrics: m,
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::Parallel,
                num_workers: 2,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };
        let assign = super::epoch::WorkerEpochAssignment {
            worker_id: clock::WorkerId::MAIN,
            kind: super::search::EpochTaskKind::NodeBatch,
            node: Some(root_node),
            tree_heur: Some(super::heur::RuleFamily::Rounding),
            tree_heur_cap_sub_ticks: Some(wu(16_384)),
            heur_mode: super::epoch::TreeHeurMode::SingleSlot,
            apply_tree_cuts: false,
            work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
        };

        let res = super::execute_worker_assignment(&mut slot, &assign, &view, None)
            .expect("node batch with periodic heur ok");
        assert!(
            !res.candidates.is_empty(),
            "periodic Rounding should find an incumbent"
        );
        assert_eq!(
            slot.heur_runtime.live_dive_spent_sub_ticks, 0,
            "finding an incumbent in dispatch_worker_tree_heur must skip redundant live diving"
        );
        assert_eq!(
            res.heur_delta.live_dive_work_sub_ticks, 0,
            "no live dive should run after tree heuristic finds a candidate"
        );
    }

    #[test]
    fn live_dive_does_not_refill_after_restart_slot_rebuild_and_scales_across_workers() {
        let mut b = milp_core::problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            milp_core::domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        )
        .expect("c0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let wu = clock::DetClock::work_units_to_sub_ticks;

        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(500_000));
        let mut global_sched = super::scheduler::HeurScheduler::default();
        // Simulated pre-restart spend exceeding live_cap (~72_204 WU at 500k NodeLp).
        let mut live_delta = super::scheduler::SchedulerDelta::new();
        live_delta.record_live_dive_work(wu(75_000));
        global_sched.merge_delta(&live_delta);

        let mip_one = policy::MipPolicy::default();
        // Fresh WorkerSlot built after RestartRoot has live_dive_spent_sub_ticks == 0.
        let rebuilt_slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip_one, 1).expect("slot");
        assert_eq!(rebuilt_slot.heur_runtime.live_dive_spent_sub_ticks, 0);

        let mk_view = |workers_u16: u16, hs: super::scheduler::HeurScheduler| {
            let mut mp = mip_one;
            mp.execution.workers = policy::WorkerCount::const_clamped(workers_u16);
            let topo = if workers_u16 > 1 {
                worker::ExecutionTopology::Parallel
            } else {
                worker::ExecutionTopology::SingleWorker
            };
            super::EpochSharedView {
                ctx: Arc::clone(&ctx),
                mip_policy: mp,
                tables: super::EpochSharedTables {
                    pool: super::SharedTableSnapshot {
                        table: Some(Arc::new(pool::CutPool::with_capacity(8))),
                        rev: 1,
                        last_writer: None,
                    },
                    clauses: super::SharedTableSnapshot {
                        table: Some(Arc::new(conflict::ConflictStore::from_policy(&mp.kernel))),
                        rev: 1,
                        last_writer: None,
                    },
                    pseudocosts: super::SharedTableSnapshot {
                        table: Some(Arc::new(super::branch::PseudocostTable::new(1))),
                        rev: 1,
                        last_writer: None,
                    },
                },
                bounds: super::EpochBoundsSnapshot {
                    global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                    best_dual_bound: None,
                    incumbent_bound: None,
                    incumbent_rank: None,
                    held_limits: Arc::new(Vec::new()),
                    nodes_explored: 50,
                },
                primals: super::EpochPrimalSnapshots {
                    incumbent_kernel_pool: Arc::new(Vec::new()),
                    incumbent_rev: 0,
                    root_primals: None,
                    frac_snapshot: None,
                },
                clock_ctx: super::EpochClockContext {
                    remaining_work_sub_ticks: None,
                    epoch_index: 5,
                    metrics: m.clone(),
                    level_sub_ticks_at_epoch_start: 0,
                    cumulative_sub_ticks_at_epoch_start: 0,
                },
                runtime: super::EpochRuntimeMeta {
                    heur_scheduler: Arc::new(hs),
                    search_regime: milp_model::kernel::regime::SearchRegime::default(),
                    topology: topo,
                    num_workers: usize::from(workers_u16),
                },
                #[cfg(feature = "vipr")]
                vipr: super::EpochViprContext {
                    snapshot: None,
                    leaf_model: None,
                },
            }
        };

        let view_after_restart = mk_view(1, global_sched);
        let mut post_restart_sched =
            super::build_worker_live_scheduler(&rebuilt_slot, &view_after_restart);
        assert_eq!(
            post_restart_sched.live_dive_credit_sub_ticks(),
            0,
            "exhausted global live-dive spend must persist across RestartRoot slot rebuild"
        );
        assert!(
            post_restart_sched
                .grant_live_dive_credit(
                    wu(500_000),
                    &view_after_restart.runtime.search_regime,
                    &mip_one.heur
                )
                .is_none(),
            "post-restart worker must not refill pre-restart NodeLp live-dive budget"
        );

        // Parallel W = 8 workers share global live-dive budget rather than multiplying by 8.
        let s1_zero = super::build_worker_live_scheduler(
            &rebuilt_slot,
            &mk_view(1, super::scheduler::HeurScheduler::default()),
        )
        .live_dive_credit_sub_ticks();
        let s8_zero = super::build_worker_live_scheduler(
            &rebuilt_slot,
            &mk_view(8, super::scheduler::HeurScheduler::default()),
        )
        .live_dive_credit_sub_ticks();
        assert!(s8_zero > 0);
        assert!(
            s8_zero.saturating_mul(8) <= s1_zero,
            "8 parallel workers aggregate initial credit ({} * 8) must not exceed 1-worker global cap ({s1_zero})",
            s8_zero
        );

        let mut partial_sched = super::scheduler::HeurScheduler::default();
        let mut p_delta = super::scheduler::SchedulerDelta::new();
        p_delta.record_live_dive_work(wu(40_000));
        partial_sched.merge_delta(&p_delta);
        let s8_spent =
            super::build_worker_live_scheduler(&rebuilt_slot, &mk_view(8, partial_sched))
                .live_dive_credit_sub_ticks();
        assert!(
            s8_spent.saturating_mul(8) <= s1_zero.saturating_sub(wu(40_000)),
            "8 workers must subtract global spend across all workers (rem={}*8 vs cap={})",
            s8_spent,
            s1_zero.saturating_sub(wu(40_000))
        );
    }

    #[test]
    fn tree_lns_assignments_do_not_inherit_local_boxes_while_standard_and_deferred_do() {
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
        let view = super::EpochSharedView {
            ctx,
            mip_policy: mip,
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: Some(Arc::new(pool::CutPool::with_capacity(4))),
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new(1))),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 0,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 0,
                metrics: metrics::Metrics::new(),
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::SingleWorker,
                num_workers: 1,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };

        let mk_assign = |heur_mode, tree_heur| super::epoch::WorkerEpochAssignment {
            worker_id: clock::WorkerId::MAIN,
            kind: crate::EpochTaskKind::NodeBatch,
            node: None,
            work_cap_sub_ticks: 1_000,
            heur_mode,
            tree_heur,
            tree_heur_cap_sub_ticks: tree_heur.map(|_| 1_000),
            apply_tree_cuts: false,
        };

        for global_lns in [
            super::heur::RuleFamily::Rens,
            super::heur::RuleFamily::Crossover,
        ] {
            let assign = mk_assign(super::epoch::TreeHeurMode::SingleSlot, Some(global_lns));
            assert!(
                !super::assignment_needs_local_boxes(&view, &assign),
                "global LNS rule {global_lns:?} must ignore local node branching boxes"
            );
        }

        for local_rule in [
            super::heur::RuleFamily::Rins,
            super::heur::RuleFamily::Dins,
            super::heur::RuleFamily::LocalBranching,
            super::heur::RuleFamily::Proximity,
            super::heur::RuleFamily::Rounding,
            super::heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional),
            super::heur::RuleFamily::Shift,
        ] {
            let assign = mk_assign(super::epoch::TreeHeurMode::SingleSlot, Some(local_rule));
            assert!(
                super::assignment_needs_local_boxes(&view, &assign),
                "local rule {local_rule:?} must retain local node boxes"
            );
        }

        let deferred = mk_assign(super::epoch::TreeHeurMode::DeferredRoot, None);
        assert!(super::assignment_needs_local_boxes(&view, &deferred));
    }

    #[test]
    fn worker_assignment_prunes_dead_below_clauses_and_preserves_global_clauses() {
        use milp_core::space::{self, validity};
        use milp_exact::number;

        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let level0 = problem::objective::LevelId::new(0);
        let global = structure::global_validity();
        let stale_node = space::node::NodeId::new(0, 99);
        let stale_lin = space::node::Lineage::root(stale_node);
        let root_id = space::node::NodeId::new(0, 0);
        let node_id = space::node::NodeId::new(0, 1);
        let node_lin = space::node::Lineage::root(root_id).child(node_id);

        let g_id = slot
            .local_clauses
            .insert_with_lbd(
                &[trail::Literal::upper(x1, 0), trail::Literal::lower(x2, 1)],
                global,
                2,
                level0,
                None,
                &mut clk,
            )
            .expect("global");
        let stale_id = slot
            .local_clauses
            .insert_with_lbd(
                &[trail::Literal::lower(x2, 1)],
                validity::Validity::below(stale_node),
                1,
                level0,
                Some(&stale_lin),
                &mut clk,
            )
            .expect("stale");
        let node_local_id = slot
            .local_clauses
            .insert_with_lbd(
                &[trail::Literal::upper(x0, 0), trail::Literal::lower(x1, 1)],
                validity::Validity::below(node_id),
                2,
                level0,
                Some(&node_lin),
                &mut clk,
            )
            .expect("node_local");
        slot.cursors.clauses_rev = 1;
        assert_eq!(slot.local_clauses.local_unit_count(), 1);
        assert_eq!(slot.local_clauses.local_multi_count(), 1);

        let node = super::store::StoredNode::new(
            node_id,
            super::store::NodeTreeMeta {
                depth: 1,
                generation: 0,
                lineage: node_lin,
                parent: Some(root_id),
                last_branch_col: Some(x0),
            },
            super::store::NodeBoundMeta {
                lower: None,
                estimate: number::Rational::zero(),
                parent_lp_obj: None,
            },
            vec![branch::trail::PendingBoundDelta::new(
                x0,
                domain::Side::Lower,
                1,
                branch::trail::BoxOrigin::Exact,
            )],
        );
        let view = super::EpochSharedView {
            ctx,
            mip_policy: mip,
            tables: super::EpochSharedTables {
                pool: super::SharedTableSnapshot {
                    table: None,
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::SharedTableSnapshot {
                    table: None,
                    rev: 1,
                    last_writer: Some((clock::WorkerId::MAIN, 1)),
                },
                pseudocosts: super::SharedTableSnapshot {
                    table: None,
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 0,
            },
            primals: super::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 0,
                metrics: metrics::Metrics::new(),
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::EpochRuntimeMeta {
                heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: worker::ExecutionTopology::SingleWorker,
                num_workers: 1,
            },
            #[cfg(feature = "vipr")]
            vipr: super::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        };
        let assign = super::epoch::WorkerEpochAssignment {
            worker_id: clock::WorkerId::MAIN,
            kind: crate::EpochTaskKind::NodeBatch,
            node: Some(node),
            work_cap_sub_ticks: 100_000,
            heur_mode: super::epoch::TreeHeurMode::SingleSlot,
            tree_heur: None,
            tree_heur_cap_sub_ticks: None,
            apply_tree_cuts: false,
        };

        let res = super::execute_worker_assignment(&mut slot, &assign, &view, None)
            .expect("worker assignment");
        assert!(res.spawned.is_empty());
        assert!(!slot.local_clauses.has_local_clauses());
        assert!(slot.local_clauses.clause_validity(stale_id).is_none());
        assert!(slot.local_clauses.clause_validity(node_local_id).is_none());
        assert_eq!(slot.local_clauses.clause_validity(g_id), Some(global));
    }
}
