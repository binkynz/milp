//! Live-dive scheduler setup and credit-gated execution on worker nodes.

use std::sync::Arc;

use milp_core::problem::objective;
use milp_core::{clock, invariant};
use milp_exact::number;
use milp_heur::{self as heur, scheduler, suite, verify};
use milp_model::kernel::dive::DiveArm;
use milp_model::kernel::{metrics, regime};

use super::gating;
use super::tree_heur_ctx;
use crate::branch::{learn, state, store, worker};
use crate::commit::clause_log;
use crate::{self as search, epoch};

pub(super) struct TreeHeurOutput {
    pub(super) heur_delta: scheduler::SchedulerDelta,
    pub(super) candidates: Vec<search::IncumbentRecord>,
}

pub(super) fn live_dive_regime(view: &super::EpochSharedView) -> regime::SearchRegime {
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

pub(super) fn build_worker_live_scheduler(
    slot: &super::WorkerSlot,
    view: &super::EpochSharedView,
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

pub(super) fn maybe_run_live_node_dive(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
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
    let node_lp_sub = tree_heur_ctx::cumulative_node_lp_sub(slot, view);
    let dual_bound = gating::global_dual_bound_for_live_dive(view);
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
        slot.state.runtime.clock.record_scan(vals.len().max(1));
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
        cancel,
    })?;

    slot.heur_runtime.live_dive_spent_sub_ticks = slot
        .heur_runtime
        .live_dive_spent_sub_ticks
        .saturating_add(dive_res.spent_sub_ticks);

    if dive_res.spent_sub_ticks > 0 {
        tree_heur_ctx::record_tree_heur_metrics(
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

    if let Some(inc_state) = dive_res.candidate {
        out.candidates
            .extend(record_dive_candidate(slot, view, &inc_state, grant.arm));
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

/// Records a live dive's verified point as an incumbent and offers it to the worker's pool.
fn record_dive_candidate(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    inc_state: &state::IncumbentState,
    arm: DiveArm,
) -> Option<search::IncumbentRecord> {
    let rule = Some(heur::RuleFamily::Dive(arm));
    let rec = super::incumbent_from_eval_candidate(
        &view.ctx,
        &inc_state.candidate,
        heur::CandidateSource::Diving,
        rule,
        view.bounds.nodes_explored,
        view.clock_ctx.level_sub_ticks_at_epoch_start,
        search::Discovery::new(
            heur::ExecutionStage::Tree,
            metrics::Phase::TreeHeuristics,
            view.clock_ctx.cumulative_sub_ticks_at_epoch_start,
        )
        .refined_for_rule(rule),
    )?;
    slot.offer_to_suite_pool(view, &rec);

    Some(rec)
}

/// Copies the epoch's heuristic scheduler into the worker suite, which only
/// [`super::tree_heur::dispatch_worker_tree_heur`] reads, when `assignment` carries a tree rule.
pub(super) fn sync_worker_heur_scheduler(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    assignment: &epoch::WorkerEpochAssignment,
) {
    if assignment.tree_heur.is_some() || assignment.heur_mode == epoch::TreeHeurMode::DeferredRoot {
        slot.heur_suite
            .scheduler
            .clone_from(&view.runtime.heur_scheduler);
    }
}

/// Offers the worker's primal pool every shared incumbent it has not been offered yet.
///
/// The shared pool is ordered by objective, so new entries can appear anywhere in it. Kept entries
/// stay in order, which makes one pass over both snapshots enough to tell them apart.
fn sync_worker_incumbents(slot: &mut super::WorkerSlot, view: &super::EpochSharedView) {
    let shared = &view.primals.incumbent_kernel_pool;
    let offered = std::mem::replace(&mut slot.offered_incumbents, Arc::clone(shared));
    let pool_empty = slot.heur_suite.pool.best().is_none();
    let mut offered = offered.iter().filter(|_| !pool_empty).peekable();
    for cand in shared.iter() {
        if offered.next_if(|&old| Arc::ptr_eq(old, cand)).is_some() {
            continue;
        }
        let _ = slot
            .heur_suite
            .pool
            .insert(&view.ctx.problems.kernel_model, (**cand).clone());
    }
    slot.cursors.incumbent_rev = view.primals.incumbent_rev;
    slot.cursors.incumbent_pool_len = shared.len();
}

/// Brings the worker's clause store up to the shared revision, replaying logged batches when they
/// cover the gap and copying the shared table otherwise.
///
/// The coordinator already charged the batches at their commit, so the replay charges nothing.
fn sync_worker_clauses(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
) -> Result<(), search::SearchError> {
    let shared = &view.tables.clauses;
    let log = &view.tables.clause_log;
    match log.catch_up(
        slot.worker_id,
        &slot.cursors,
        shared.rev,
        shared.last_writer,
    ) {
        clause_log::CatchUp::Current => {}
        clause_log::CatchUp::Replay(deltas) => {
            let weights = view.mip_policy.execution.family_weights();
            for delta in deltas {
                let mut replay_clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
                learn::ConflictAnalyzer::apply_epoch_clauses(
                    &mut slot.local_clauses,
                    &delta.clauses,
                    view.ctx.objective.active_level,
                    None,
                    &mut replay_clk,
                );
            }
        }
        clause_log::CatchUp::Snapshot => {
            let table = shared
                .table
                .as_ref()
                .ok_or_else(|| search::SearchError::Invariant {
                    detail: invariant::Error::new(&"node_tasks::live_dive::missing_clause_table"),
                })?;
            slot.local_clauses = (**table).clone();
        }
    }
    slot.cursors.clauses_rev = shared.rev;
    slot.cursors.clauses_epoch = log.store_epoch();

    Ok(())
}

pub(super) fn sync_worker_epoch_state(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
) -> Result<(), search::SearchError> {
    slot.state
        .set_tree_cut_global_dual_bound(view.bounds.best_dual_bound.as_ref());
    slot.state.sync_regime(view.runtime.search_regime);
    sync_worker_clauses(slot, view)?;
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
        sync_worker_incumbents(slot, view);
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
    if view.runtime.heur_scheduler.is_deferred_root_fired() {
        slot.heur_runtime.deferred_root_fired = true;
    }

    Ok(())
}

pub(super) fn eval_relaxed_obj_f64(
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
