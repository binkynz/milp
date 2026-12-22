//! Worker pseudocost, conflict/inference score updates, and paused-node construction.

use milp_core::problem::column;
use milp_core::{clock, domain};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::{conflict, metrics, model, structure, trail as kernel_trail};
use milp_model::lp_bridge::{basis, session};

use super::sync;
use crate::branch::{self, eval, explain, pseudocost, select, spawn, store, trail};

pub(super) const INFER_DYNAMIC_CAP_PPM: u64 = 500_000;
pub(super) const INFER_STRUCT_CAP_PPM: u64 = 500_000;
pub(super) const INFER_TOTAL_CAP_PPM: u64 = 1_000_000;

/// Returns hard-stop sub-ticks remaining for the current node step, or `None` when unbounded.
pub(super) fn node_stop_remaining(
    step_start_sub: u64,
    stop_sub_ticks: Option<u64>,
    clock: &clock::DetClock,
) -> Option<u64> {
    stop_sub_ticks
        .map(|cap| cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(step_start_sub)))
}

pub(super) fn propagate_node_with_stop(
    spec: &super::NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut super::WorkerState,
    clauses: Option<&mut conflict::ConflictStore>,
    prop_stop: Option<u64>,
) -> Result<bool, branch::BranchError> {
    let mut prop_st = sync::build_propagate_state(
        spec,
        node,
        &mut worker.relaxation,
        worker.policies.mip,
        &mut worker.pending,
        clauses,
    );
    if let Some(rem) = prop_stop {
        let mut stop_guard = worker.runtime.clock.push_stop_frame_sub_ticks(rem);
        explain::tighten_and_propagate_node(&mut prop_st, stop_guard.clock_mut())
    } else {
        explain::tighten_and_propagate_node(&mut prop_st, &mut worker.runtime.clock)
    }
}

pub(super) fn solve_relax_with_stop(
    relax_req: eval::RelaxSolveRequest<'_>,
    worker: &mut super::WorkerState,
    cut_pool: Option<&mut pool::CutPool>,
    artifacts: &mut super::step::StepArtifacts,
    lp_stop: Option<u64>,
) -> Result<(session::LpOutcome, Option<basis::BasisState>), branch::BranchError> {
    let relax_targets = eval::RelaxSolveTargets {
        cut_pool,
        metrics: &mut worker.pending.metrics,
        emitted_cuts: &mut artifacts.emitted_cuts,
        applied_cut_refs: &mut artifacts.applied_cut_refs,
    };
    let cut_state = (
        &mut worker.tree_cuts,
        &mut worker.policies.cut_scheduler,
        &mut worker.scratch.cut_round,
    );
    if let Some(rem) = lp_stop {
        let mut stop_guard = worker.runtime.clock.push_stop_frame_sub_ticks(rem);
        eval::solve_relaxation_with_tree_cuts_and_basis(
            relax_req,
            &worker.relaxation.trail,
            &mut worker.relaxation.lp,
            relax_targets,
            cut_state,
            stop_guard.clock_mut(),
        )
    } else {
        eval::solve_relaxation_with_tree_cuts_and_basis(
            relax_req,
            &worker.relaxation.trail,
            &mut worker.relaxation.lp,
            relax_targets,
            cut_state,
            &mut worker.runtime.clock,
        )
    }
}

pub(super) fn is_node_bound_dominated(
    spec: &super::NodeRunSpec<'_>,
    node_lb: Option<&number::Rational>,
) -> bool {
    let strictly_bound_dominated = matches!(
        (node_lb, spec.incumbent_bound),
        (Some(lb), Some(inc)) if lb > inc
    );
    strictly_bound_dominated
        || (spec.incumbent_rank.is_none()
            && eval::is_bound_dominated(
                &spec.ctx.problems.problem,
                spec.ctx.objective.position,
                node_lb,
                spec.incumbent_bound,
            ))
}

pub(super) fn paused_or_dominated(
    spec: &super::NodeRunSpec<'_>,
    node: &store::StoredNode,
    worker: &mut super::WorkerState,
) -> super::NodeStepKind {
    if is_node_bound_dominated(spec, node.bound.lower.as_ref()) {
        super::NodeStepKind::ClosedDominated
    } else {
        build_paused_step_kind(node, worker, node.bound.lower.as_ref(), None)
    }
}

/// Pauses `node` with the current LP basis; `completion_basis`, when present, is the basis of an
/// interrupted fixed-integer completion LP that the next visit resumes.
pub(super) fn build_paused_step_kind(
    node: &store::StoredNode,
    worker: &mut super::WorkerState,
    node_lb: Option<&number::Rational>,
    completion_basis: Option<basis::BasisState>,
) -> super::NodeStepKind {
    let pause_basis = worker
        .relaxation
        .lp
        .capture_basis(basis::CaptureWeights::Include);
    let mut updated = node.clone().with_basis(Some(pause_basis));
    if completion_basis.is_some() {
        updated = updated.with_completion_basis(completion_basis);
    }
    if let Some(lb) = node_lb
        && updated.bound.lower.as_ref().is_none_or(|old| lb > old)
    {
        updated.bound.lower = Some(lb.clone());
    }

    super::NodeStepKind::Paused {
        task: store::PausedTask::new(
            worker.runtime.worker_id,
            node.id,
            updated.bound.lower.clone(),
            node.tree.depth,
            node.tree.generation,
            store::PausedTaskKind::NodeLp,
        ),
        updated_node: updated,
    }
}

pub(super) fn record_child_lp_pseudocost(
    node: &store::StoredNode,
    child_obj: f64,
    worker: &mut super::WorkerState,
) {
    if node.tree.depth == 0 {
        return;
    }
    let Some(branch_col) = node.tree.last_branch_col else {
        return;
    };
    let Some(parent_obj) = node.bound.parent_lp_obj else {
        return;
    };
    let Some(last_delta) = node.payload.deltas.last() else {
        return;
    };
    if last_delta.column != branch_col || last_delta.depth.is_some_and(|d| d != node.tree.depth) {
        return;
    }
    let dir = match last_delta.side {
        domain::Side::Upper => branch::BranchDirection::Down,
        domain::Side::Lower => branch::BranchDirection::Up,
    };
    let lp_value = node
        .payload
        .branch_lp_value
        .filter(|v| v.is_finite())
        .unwrap_or(0.5);
    let per_unit = pseudocost::compute_unit_gain_f64(lp_value, parent_obj, child_obj, dir);
    let unit_gain_ppm = pseudocost::scoring::float_to_clamped_ppm(per_unit);
    worker
        .policies
        .branch_selector
        .table_mut()
        .record_observation(branch_col, dir, unit_gain_ppm, 0);
    worker
        .policies
        .branch_selector
        .record_observation_f64(branch_col, dir, per_unit);
    worker
        .pending
        .pseudocosts
        .observations
        .push(pseudocost::PseudocostObservation {
            col: branch_col,
            dir,
            unit_gain_ppm,
            probe_work_sub_ticks: 0,
        });
}

/// Synced metrics plus this worker's live intra-epoch delta, so the SB budget sees its own spend.
pub(super) fn branch_metrics(
    synced: Option<&metrics::Metrics>,
    pending: &metrics::MetricsDelta,
) -> metrics::Metrics {
    let mut combined = synced.cloned().unwrap_or_default();
    combined.merge_delta(pending);
    combined
}

pub(super) fn bump_dense_inference(scores: &mut [u64], max_score: &mut u64, col: column::Id) {
    if let Some(slot) = scores.get_mut(col.slot()) {
        let next = slot.saturating_add(1);
        *slot = next;
        *max_score = (*max_score).max(next);
    }
}

pub(super) fn record_trail_inference_bumps(
    branch_trail: &trail::BranchTrail,
    start_entry_idx: usize,
    inference_scores: &mut [u64],
    inference_max: &mut u64,
    pending: &mut pseudocost::PendingPseudocostUpdates,
    branch_selector: &mut select::ReliabilitySelector,
) -> u64 {
    let Some(entries) = branch_trail.kernel().entries().get(start_entry_idx..) else {
        return 0;
    };
    let mut inferred = 0_u64;
    for entry in entries {
        match entry.reason {
            kernel_trail::TrailReason::Implication { trigger } => {
                inferred = inferred.saturating_add(1);
                bump_dense_inference(inference_scores, inference_max, trigger);
                pending.inference_bumps.push((trigger, 1));
                branch_selector.record_inference_bump(trigger, 1.0);
                bump_dense_inference(inference_scores, inference_max, entry.column);
                pending.inference_bumps.push((entry.column, 1));
                branch_selector.record_inference_bump(entry.column, 1.0);
            }
            kernel_trail::TrailReason::Constraint { .. }
            | kernel_trail::TrailReason::Clause { .. }
            | kernel_trail::TrailReason::Clique { .. } => {
                inferred = inferred.saturating_add(1);
                bump_dense_inference(inference_scores, inference_max, entry.column);
                pending.inference_bumps.push((entry.column, 1));
                branch_selector.record_inference_bump(entry.column, 1.0);
            }
            kernel_trail::TrailReason::Root
            | kernel_trail::TrailReason::Decision
            | kernel_trail::TrailReason::ObjectiveCutoff { .. }
            | kernel_trail::TrailReason::Symmetry => {}
        }
    }
    inferred
}

/// Side a plunge descends into after branching `col`. With an incumbent it is the side whose
/// branchings propagate more fixings, as that reaches integral leaves sooner; before one (and on
/// ties) it is the pseudocost side, since more fixings need not lead to a feasible leaf.
pub(super) fn plunge_direction(
    selector: &select::ReliabilitySelector,
    cand: Option<&branch::BranchCandidate>,
    col: column::Id,
    incumbent_bound: Option<&number::Rational>,
) -> branch::BranchDirection {
    incumbent_bound
        .and_then(|_| selector.steering().inference_preferred_direction(col))
        .unwrap_or_else(|| {
            spawn::choose_plunge_direction_with_steering(
                cand,
                selector.table(),
                Some(selector.steering()),
            )
        })
}

/// Attributes `inferred` propagated fixings to `node`'s branching decision when it is the only
/// decision replayed on top of the cached parent path (a plunge step), so the count is exact.
pub(super) fn record_branch_inferences(
    node: &store::StoredNode,
    worker: &mut super::WorkerState,
    inferred: u64,
) {
    let fresh = node
        .payload
        .deltas
        .len()
        .saturating_sub(worker.active_path.deltas.len());
    if fresh != 1 || worker.active_path.frames.is_empty() {
        return;
    }
    let Some(last) = node.payload.deltas.last() else {
        return;
    };
    let dir = match last.side {
        domain::Side::Lower => branch::BranchDirection::Up,
        domain::Side::Upper => branch::BranchDirection::Down,
    };
    let count = f64::from(u32::try_from(inferred).unwrap_or(u32::MAX));
    worker
        .policies
        .branch_selector
        .record_branch_inferences(last.column, dir, count);
}

pub(super) fn populate_inference_gains(
    cands: &mut [branch::BranchCandidate],
    km: &model::Model,
    st: &structure::Structure,
    inference_scores: &[u64],
    dyn_max: u64,
    clock: &mut clock::DetClock,
) {
    if cands.is_empty() {
        return;
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(cands.len()).unwrap_or(u64::MAX),
    );
    let mut struct_max = 0_usize;
    for cand in cands.iter() {
        let links = st
            .implications
            .edges_of(cand.col)
            .len()
            .saturating_add(st.cliques.cliques_of(cand.col).len())
            .saturating_add(km.literal_indicator_slots(cand.col).len());
        struct_max = struct_max.max(links);
    }
    for cand in cands {
        let col_id = cand.col;
        let dyn_ppm = if dyn_max > 0 {
            let dyn_count = inference_scores.get(col_id.slot()).copied().unwrap_or(0);
            let scaled =
                (u128::from(dyn_count) * u128::from(INFER_DYNAMIC_CAP_PPM)) / u128::from(dyn_max);

            u64::try_from(scaled).unwrap_or(INFER_DYNAMIC_CAP_PPM)
        } else {
            0
        };
        let struct_ppm = if struct_max > 0 {
            let struct_links = st
                .implications
                .edges_of(col_id)
                .len()
                .saturating_add(st.cliques.cliques_of(col_id).len())
                .saturating_add(km.literal_indicator_slots(col_id).len());
            let scaled = (u128::from(u64::try_from(struct_links).unwrap_or(u64::MAX))
                * u128::from(INFER_STRUCT_CAP_PPM))
                / u128::from(u64::try_from(struct_max).unwrap_or(1));

            u64::try_from(scaled).unwrap_or(INFER_STRUCT_CAP_PPM)
        } else {
            0
        };
        cand.inference_gain_ppm = dyn_ppm.saturating_add(struct_ppm).min(INFER_TOTAL_CAP_PPM);
    }
}
