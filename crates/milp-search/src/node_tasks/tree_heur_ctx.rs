//! Node-local box construction and relaxation context helpers for tree heuristics.

use milp_core::{clock, space};
use milp_exact::number;
use milp_heur::{self as heur, suite};
use milp_model::kernel::{metrics, trail};

use super::live_dive;
use super::snapshot;
use crate::branch::{self, candidate, reduced_costs, store};
use crate::{self as search};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LiveLpAccess {
    ReuseWorkerLp,
    Detached,
}

pub(super) struct TreeNodeHeurContext<'a> {
    pub(super) node_primals: Option<&'a [f64]>,
    pub(super) node_lower_bound: Option<&'a number::Rational>,
    pub(super) local_boxes: Option<&'a [trail::ColBox]>,
    pub(super) live_lp: LiveLpAccess,
    pub(super) stop_sub_ticks: Option<u64>,
}

pub(super) fn build_node_local_boxes(
    slot: &super::WorkerSlot,
    view: &super::EpochSharedView,
    node: &store::StoredNode,
) -> Vec<trail::ColBox> {
    dense_node_boxes(
        slot.state.relaxation.trail.kernel(),
        &view.bounds.global_fixings,
        &node.payload.deltas,
    )
}

pub(super) fn dense_node_boxes(
    kernel_trail: &trail::Trail,
    global_fixings: &[reduced_costs::GlobalFixing],
    deltas: &[branch::trail::PendingBoundDelta],
) -> Vec<trail::ColBox> {
    let mut boxes = kernel_trail.boxes().to_vec();
    for gf in global_fixings {
        snapshot::tighten_box(&mut boxes, gf.column, gf.side, gf.value);
    }
    for d in deltas {
        snapshot::tighten_box(&mut boxes, d.column, d.side, d.value);
    }

    boxes
}

/// Charges [`build_node_local_boxes`]: one Scan op per column, global fixing and node delta.
pub(super) fn record_box_build(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    node: &store::StoredNode,
) {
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

pub(super) fn resolve_tree_heur_relaxation(
    view: &super::EpochSharedView,
    slot: &super::WorkerSlot,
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
                live_dive::eval_relaxed_obj_f64(
                    &view.ctx.problems.kernel_model,
                    view.ctx.objective.active_slot,
                    p,
                )
            })
        });

    (relaxed, dual_bound_f64)
}

/// Completion headroom of one tree heuristic stage: one completion attempt of the slot's suite.
pub(super) fn tree_comp_headroom(
    view: &super::EpochSharedView,
    suite_ref: &suite::HeurSuite,
) -> u64 {
    if heur::verify::has_continuous_columns(&view.ctx.problems.kernel_model) {
        suite_ref
            .completion_attempt_cap_sub(&view.ctx.problems.kernel_model, &view.clock_ctx.metrics)
    } else {
        0
    }
}

/// Records heuristic work of a tree epoch slot: sub-MIP work under [`metrics::Phase::SubMip`],
/// the rest under `heur_phase`.
pub(super) fn record_tree_heur_metrics(
    slot: &mut super::WorkerSlot,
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

pub(super) fn evaluate_tree_candidates(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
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
            cutoff_rule: super::cutoff_rule_for_ctx(&view.ctx),
            source: space::lazy::Source::Heuristic,
        };
        let eval_res = candidate::CandidateEvaluator::evaluate(
            eval_req,
            candidate::CandidatePoint::OriginalRational(orig_rats),
            cancel_flag,
            &mut slot.state.runtime.clock,
        );
        if let Some(inc_state) = eval_res.incumbent
            && let Some(rec) = super::incumbent_from_eval_candidate(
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

pub(super) fn cumulative_node_lp_sub(
    slot: &super::WorkerSlot,
    view: &super::EpochSharedView,
) -> u64 {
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
