//! Per-worker epoch task execution with metered heuristics, cuts, and conflict sync.

#[cfg(feature = "vipr")]
use milp_cert::stitch;
use milp_core::{clock, invariant};
use milp_heur::scheduler;
use milp_model::kernel::{cut, estimate, metrics};

use super::{batch, cut_sync, gating, live_dive, snapshot, tree_heur, tree_heur_ctx};
use crate::branch::eval;
use crate::{self as search, epoch};

/// Computes a unique non-zero `u32` epoch generation for `(epoch_index, worker_index)`,
/// failing loudly instead of saturating and aliasing node IDs.
pub(super) fn compute_epoch_gen(
    epoch_index: u64,
    worker_index: usize,
) -> Result<u32, search::SearchError> {
    let worker_u64 = u64::try_from(worker_index).map_err(|_| search::SearchError::Invariant {
        detail: invariant::Error::new(&"node_tasks::execute::worker_index_overflow"),
    })?;
    let raw = epoch_index
        .checked_mul(1_024)
        .and_then(|v| v.checked_add(worker_u64))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| search::SearchError::Invariant {
            detail: invariant::Error::new(&"node_tasks::execute::epoch_gen_overflow"),
        })?;
    u32::try_from(raw).map_err(|_| search::SearchError::Invariant {
        detail: invariant::Error::new(&"node_tasks::execute::epoch_gen_overflow"),
    })
}

/// What an assignment has produced so far, besides the worker's own epoch deltas.
pub(super) struct AssignmentOutput {
    pub(super) tree: snapshot::WorkerTreeOutput,
    pub(super) primal: snapshot::WorkerPrimalOutput,
    pub(super) separated_cuts: Vec<cut::Cut>,
    pub(super) leaf_closure_proof: eval::LeafClosureProof,
    #[cfg(feature = "vipr")]
    pub(super) vipr_fragment: Option<stitch::FragmentBuilder>,
}

impl AssignmentOutput {
    /// Appends `records`, stamped with the work the worker has spent in this epoch so far.
    pub(super) fn push_found(
        &mut self,
        records: impl IntoIterator<Item = search::IncumbentRecord>,
        clock: &clock::DetClock,
    ) {
        let found_sub_ticks = clock.unflushed_sub_ticks();
        self.primal
            .candidates
            .extend(records.into_iter().map(|record| snapshot::FoundIncumbent {
                record,
                found_sub_ticks,
            }));
    }

    /// Merges a heuristic call's output, returning whether it found a candidate.
    pub(super) fn absorb_heuristic(
        &mut self,
        heur_out: live_dive::TreeHeurOutput,
        clock: &clock::DetClock,
    ) -> bool {
        self.primal.heur_delta.merge(&heur_out.heur_delta);
        let found = !heur_out.candidates.is_empty();
        self.push_found(heur_out.candidates, clock);

        found
    }
}

/// Executes a single worker's epoch assignment cleanly under `DetClock::push_frame_sub_ticks`,
/// synchronizing generation-stamped cuts, learned clauses, pseudocosts, and metered tree heuristics.
pub(crate) fn execute_worker_assignment(
    slot: &mut super::WorkerSlot,
    assignment: &epoch::WorkerEpochAssignment,
    view: &super::EpochSharedView,
    cancel: Option<&clock::CancelToken>,
) -> Result<super::WorkerTaskResult, search::SearchError> {
    let worker_id = assignment.worker_id;
    let epoch_gen = compute_epoch_gen(view.clock_ctx.epoch_index, worker_id.index())?;
    slot.state.runtime.node_allocator.reset_epoch(epoch_gen, 1);

    cut_sync::sync_worker_pool_cuts_for_node(slot, view, assignment.node.as_ref())?;
    live_dive::sync_worker_epoch_state(slot, view)?;

    let mut out = AssignmentOutput {
        tree: snapshot::WorkerTreeOutput {
            spawned: Vec::new(),
            paused_task: None,
            tree_delta: estimate::TreeDelta::default(),
        },
        primal: snapshot::WorkerPrimalOutput {
            candidates: Vec::new(),
            heur_delta: scheduler::SchedulerDelta::new(),
            last_primals: None,
            frac_snapshot: None,
        },
        separated_cuts: Vec::new(),
        leaf_closure_proof: eval::LeafClosureProof::Proven,
        #[cfg(feature = "vipr")]
        vipr_fragment: view
            .vipr
            .snapshot
            .as_ref()
            .map(|snap| snap.start_builder(worker_id, assignment.node.as_ref().map(|n| n.id))),
    };

    // Compared before the scheduler copy below, which would bring the overrides along and hide them
    // from the tree cuts.
    let ab = view.runtime.heur_scheduler.ablation_overrides();
    if slot.heur_suite.ablation_overrides() != ab {
        slot.heur_suite.set_ablation_overrides(ab.clone());
        slot.state.set_tree_cut_ablation_overrides(ab.clone());
    }
    live_dive::sync_worker_heur_scheduler(slot, view, assignment);
    match assignment.kind {
        search::EpochTaskKind::NodeBatch | search::EpochTaskKind::StrongBranchProbe => {
            if let Some(root_node) = assignment.node.clone() {
                batch::run_node_batch(slot, view, assignment, root_node, &mut out, cancel)?;
            }
        }
        search::EpochTaskKind::HeuristicRule(_) => {
            run_heuristic_rule(slot, view, assignment, &mut out, cancel)?;
        }
    }

    let epoch_delta = slot.state.flush_epoch_output();
    let clock_delta = slot.state.runtime.clock.take_delta();

    Ok(super::WorkerTaskResult {
        worker_id,
        epoch_delta,
        tree: out.tree,
        primal: out.primal,
        separated_cuts: out.separated_cuts,
        leaf_closure_proof: out.leaf_closure_proof,
        clock_delta,
        #[cfg(feature = "vipr")]
        vipr_fragment: out.vipr_fragment.map(stitch::FragmentBuilder::finish),
    })
}

/// Runs the assignment's tree rule on its own, from the epoch's shared fractional snapshot.
fn run_heuristic_rule(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    assignment: &epoch::WorkerEpochAssignment,
    out: &mut AssignmentOutput,
    cancel: Option<&clock::CancelToken>,
) -> Result<(), search::SearchError> {
    let avg_node_lp = view
        .clock_ctx
        .metrics
        .phase_sub_ticks(metrics::Phase::NodeLp)
        / view.bounds.nodes_explored.max(1);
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
    let snap_boxes = gating::assignment_needs_local_boxes(view, assignment)
        .then(|| snap.map(|s| s.local_boxes.build(&mut slot.state.runtime.clock)))
        .flatten();
    let heur_out = tree_heur::dispatch_worker_tree_heur(
        slot,
        view,
        assignment,
        tree_heur_ctx::TreeNodeHeurContext {
            node_primals: snap.map(|s| s.primals.as_slice()),
            node_lower_bound: snap.and_then(|s| s.lower_bound.as_ref()),
            local_boxes: snap_boxes.as_deref(),
            live_lp: tree_heur_ctx::LiveLpAccess::Detached,
            stop_sub_ticks: view.clock_ctx.remaining_work_sub_ticks,
        },
        cancel,
    )?;
    out.absorb_heuristic(heur_out, &slot.state.runtime.clock);

    Ok(())
}
