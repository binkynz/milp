//! Barrier epoch commit, coordinator spawn proof synchronization, and strong-branch draining.

use std::collections::BTreeSet;

#[cfg(feature = "vipr")]
use milp_core::domain;
use milp_core::{clock, invariant};
#[cfg(feature = "vipr")]
use milp_exact::number;

#[cfg(feature = "vipr")]
use crate::node::state;
use crate::node::{branch, spawn, store};
use crate::schedule::{self, heuristics};
use crate::solve::{self, barrier, epoch_exec, level_state};
#[cfg(feature = "vipr")]
use crate::vipr::{self, leaf, stitch};

pub(crate) fn run_pending_strong_branch(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    runtime: &mut solve::LevelRuntime<'_, '_, '_>,
    pending: schedule::PendingStrongBranch,
) -> Result<Option<solve::StopReason>, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let num_workers = runner.num_workers();
    let mut buckets: Vec<Vec<branch::BranchCandidate>> = vec![Vec::new(); num_workers];
    for (idx, cand) in pending.batch.candidates.iter().enumerate() {
        let round = idx / num_workers;
        let lane = idx % num_workers;
        let w_idx = if round.is_multiple_of(2) {
            lane
        } else {
            num_workers.saturating_sub(1).saturating_sub(lane)
        };
        if let Some(bucket) = buckets.get_mut(w_idx) {
            bucket.push(*cand);
        }
    }
    let tasks: Vec<schedule::EpochTask> = buckets
        .into_iter()
        .map(|bucket| {
            if bucket.is_empty() {
                schedule::EpochTask::Idle
            } else {
                schedule::EpochTask::StrongBranchProbe {
                    context: schedule::ProbeTaskContext {
                        lineage: pending.node_state.node.tree.lineage.clone(),
                        deltas: pending.node_state.node.payload.deltas.clone(),
                        depth: pending.node_state.node.tree.depth,
                        parent_basis: pending.batch.parent_basis.clone(),
                        parent_obj: pending.node_state.parent_obj,
                    },
                    candidates: bucket,
                    budget: pending.batch.budget,
                }
            }
        })
        .collect();

    let results = epoch_exec::run_epoch_dispatch(
        spec,
        st,
        runner,
        barrier::EpochDispatchPlan {
            tasks,
            allow_shallow_sb: schedule::ShallowSbDirective::Disabled,
            effective_node_cuts: 0,
        },
        runtime.cancel,
    )?;
    if clock::CancelToken::any_cancelled(runtime.cancel) {
        if !results.is_empty() {
            #[cfg(feature = "vipr")]
            let prev_inc = st.shared.state.incumbent_objective().cloned();
            let pruned_ids = commit_worker_results(spec, st, results)?;
            level_state::emit_progress(spec, st, runtime);
            #[cfg(feature = "vipr")]
            close_vipr_pruned_leaves(st, prev_inc.as_ref(), pruned_ids)?;
            #[cfg(not(feature = "vipr"))]
            let _ = pruned_ids;
        }
        st.scheduler.pending_sb = Some(pending);
        return Ok(Some(solve::StopReason::Cancelled));
    }

    let mut all_probes = Vec::new();
    for res in &results {
        all_probes.extend(res.side.probe_results.iter().cloned());
    }
    #[cfg(feature = "vipr")]
    let prev_inc = st.shared.state.incumbent_objective().cloned();
    let sb_probe_pruned = commit_worker_results(spec, st, results)?;
    #[cfg(feature = "vipr")]
    close_vipr_pruned_leaves(st, prev_inc.as_ref(), sb_probe_pruned)?;
    #[cfg(not(feature = "vipr"))]
    let _ = sb_probe_pruned;

    let (choice, pruned_cand) = {
        let slot = runner
            .slots
            .first()
            .ok_or_else(|| {
                solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::sb::slot"))
            })?
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slot.state
            .policies
            .branch_scheduler
            .reduce_probe_results_with_witness(
                &pending.batch.ordered,
                &all_probes,
                pending.node_state.parent_obj,
                &mut st.shared.state.tree.pseudocosts,
            )
    };
    if !all_probes.is_empty() && cfg.search.branch.probing.backoff.enabled.is_on() {
        let outcome = branch::BranchScheduler::classify_sb_round(
            &all_probes,
            pending.node_state.parent_obj,
            &cfg.search.branch.probing.backoff,
        );
        st.shared.state.tree.pseudocosts.record_sb_round(
            outcome,
            st.shared.state.metrics.nodes_processed(),
            &cfg.search.branch.probing.backoff,
        );
    }
    #[cfg(not(feature = "vipr"))]
    let _ = pruned_cand;
    let _ = st
        .shared
        .state
        .tree
        .node_store
        .resume_paused(pending.node_state.worker, pending.node_state.node.clone());
    st.scheduler.paused_nodes.remove(&pending.node_state.worker);

    let mut spawned = Vec::new();
    let d = {
        let mut slot = runner
            .slots
            .first()
            .ok_or_else(|| {
                solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::sb::slot"))
            })?
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut choice =
            spawn::tighten_branch_choice(&st.shared.ctx.objective.cutoff_config, choice);
        if cfg.runtime.certified.is_on()
            && let Some(branch::BranchChoice::Fix(ref fixes)) = choice
            && fixes.len() > 1
            && let Some(&(first_cand, _)) = pending.batch.ordered.first()
        {
            choice = Some(branch::BranchChoice::Branch {
                candidate: first_cand,
                down_bound: None,
                up_bound: None,
            });
        }
        spawn::spawn_from_choice(
            choice,
            spawn::SpawnParent::new(
                &pending.node_state.node,
                pending.node_state.dual_bound,
                pending.node_state.parent_obj,
                pending.batch.parent_basis,
            ),
            &st.shared.state.tree.pseudocosts,
            &mut slot.state,
            &mut spawned,
        );
        #[cfg(feature = "vipr")]
        if let Some(rec) = &mut st.proof.recorder {
            record_coordinator_spawn_vipr(
                rec,
                &st.shared.ctx,
                pending.node_state.node.id,
                (
                    &spawned,
                    pruned_cand,
                    &mut slot.state.runtime.node_allocator,
                ),
            )?;
        }
        let mut d = slot.state.flush_epoch_output();
        d.metrics.tree.processed = d.metrics.tree.processed.saturating_add(1);
        d.nodes.spawned = spawned;
        d.nodes.completed.push(pending.node_state.node.id);
        d
    };
    #[cfg(feature = "vipr")]
    let prev_inc = st.shared.state.incumbent_objective().cloned();
    let pruned_ids = st
        .shared
        .state
        .commit_epoch_barrier_collecting(vec![d], &st.shared.ctx, cfg);
    clear_pruned_pending_state(st, &pruned_ids);
    st.shared.cache.refresh_pseudocosts(&st.shared.state);
    #[cfg(feature = "vipr")]
    close_vipr_pruned_leaves(st, prev_inc.as_ref(), pruned_ids)?;
    #[cfg(not(feature = "vipr"))]
    let _ = pruned_ids;

    Ok(None)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CacheSyncScope {
    Full,
    SkipPseudocost,
}

pub(crate) fn commit_worker_results(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    results: Vec<barrier::WorkerEpochResult>,
) -> Result<Vec<store::NodeId>, solve::SolveError> {
    commit_worker_results_scoped(spec, st, results, CacheSyncScope::Full)
}

pub(crate) fn commit_worker_results_scoped(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    mut results: Vec<barrier::WorkerEpochResult>,
    cache_sync: CacheSyncScope,
) -> Result<Vec<store::NodeId>, solve::SolveError> {
    results.sort_by_key(|r| r.output.worker());
    let mut outputs = Vec::with_capacity(results.len());
    let mut heur_deltas = Vec::with_capacity(results.len());
    let mut sb_candidate: Option<schedule::PendingStrongBranch> = None;

    let prev_inc = st.shared.state.incumbent_objective().cloned();
    let prev_lb = st.shared.state.metrics.dual_bound().cloned();
    let had_cuts = results
        .iter()
        .any(|r| !r.output.learning.cuts.cuts.is_empty());
    let had_clauses = results
        .iter()
        .any(|r| !r.output.learning.cuts.learned_clauses.is_empty());
    let had_fixings = results
        .iter()
        .any(|r| !r.output.learning.global_fixings.is_empty());
    let had_pseudocosts = results
        .iter()
        .any(|r| !r.output.learning.pseudocosts.is_empty());

    let mut delta_clauses = Vec::new();
    for res in results {
        if let Some(primals) = res.side.last_node_primals {
            st.root.last_node_primals = Some(primals);
        }
        if let Some(pnode) = res.side.paused_node {
            st.scheduler.paused_nodes.insert(res.output.worker(), pnode);
        }
        if let Some(sb) = res.side.pending_sb
            && sb_candidate.is_none()
        {
            sb_candidate = Some(sb);
        }
        for rec in res.heuristics.dive_outcomes {
            st.scheduler
                .policy
                .dive_bandit
                .record(rec.strategy, rec.elapsed_raw, rec.outcome);
        }
        if had_clauses && !res.output.learning.cuts.learned_clauses.is_empty() {
            delta_clauses.extend(res.output.learning.cuts.learned_clauses.iter().cloned());
        }
        heur_deltas.push(res.heuristics.heur_delta);
        outputs.push(res.output);
    }

    st.scheduler.pending_sb = sb_candidate;
    st.scheduler.policy.heur_mgr.merge_deltas(heur_deltas);
    let summary = st.shared.state.commit_epoch_barrier_with_summary(
        outputs,
        &st.shared.ctx,
        &spec.execution.cfg,
    );
    let pruned_ids = summary.pruned_ids;
    clear_pruned_pending_state(st, &pruned_ids);

    let new_inc = st.shared.state.incumbent_objective().cloned();
    let new_lb = st.shared.state.metrics.dual_bound().cloned();
    st.shared.cache.refresh_cuts_with_merge(
        &st.shared.state,
        st.shared.ctx.objective.active_level,
        had_cuts,
        summary.pool_merge.active_set_changed,
        summary.pool_merge.metadata_changed,
    );
    if had_clauses {
        st.shared
            .cache
            .push_clause_delta(&st.shared.state, delta_clauses);
    }
    if had_pseudocosts && cache_sync == CacheSyncScope::Full {
        st.shared.cache.refresh_pseudocosts(&st.shared.state);
    }
    if had_fixings {
        st.shared.cache.refresh_fixings_with_problem(
            &st.shared.state,
            &st.shared.ctx.problems.problem,
            st.shared.ctx.objective.active_level,
        );
    }
    if new_inc != prev_inc {
        st.scheduler
            .policy
            .heur_mgr
            .record_progress(heuristics::ProgressSignal::IncumbentFound);
        level_state::refresh_after_incumbent(spec, st);
    } else if new_lb != prev_lb {
        st.scheduler
            .policy
            .heur_mgr
            .record_progress(heuristics::ProgressSignal::DualBoundImproved);
    }

    if st.root.status.relaxation_status == level_state::RelaxationBoundedness::Unbounded {
        st.shared.state.metrics.update_bounds(None, new_inc);
    }

    Ok(pruned_ids)
}

#[cfg(feature = "vipr")]
fn record_coordinator_spawn_vipr(
    rec: &mut vipr::ViprRecorder,
    ctx: &state::LevelContext,
    parent_id: store::NodeId,
    (spawned, pruned_cand, allocator): (
        &[store::NodeRecord],
        Option<branch::BranchCandidate>,
        &mut store::WorkerNodeAllocator,
    ),
) -> Result<(), solve::SolveError> {
    if spawned.len() == 2
        && let (Some(c0), Some(c1)) = (spawned.first(), spawned.get(1))
        && let Some(last_delta) = c0.payload.deltas.last()
    {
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
        rec.record_branch(parent_id, last_delta.column, below, down_id, up_id)?;
        return Ok(());
    }
    if spawned.len() == 1
        && let Some(c0) = spawned.first()
        && let Some(last_delta) = c0.payload.deltas.last()
    {
        let closed_id = allocator.next_id();
        rec.record_unary_branch(
            parent_id,
            last_delta.column,
            last_delta.side,
            last_delta.value,
            c0.id,
            closed_id,
        )?;
        let _ = leaf::derive_exact_leaf_into_dag(
            rec,
            &ctx.problems.problem,
            ctx.objective.active_level,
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
        rec.record_branch(parent_id, cand.column, cand.below, down_id, up_id)?;
        let _ = leaf::derive_exact_leaf_into_dag(
            rec,
            &ctx.problems.problem,
            ctx.objective.active_level,
            down_id,
            vipr::CutoffUsage::Allowed,
        )?;
        let _ = leaf::derive_exact_leaf_into_dag(
            rec,
            &ctx.problems.problem,
            ctx.objective.active_level,
            up_id,
            vipr::CutoffUsage::Allowed,
        )?;
        return Ok(());
    }

    let _ = leaf::derive_exact_leaf_into_dag(
        rec,
        &ctx.problems.problem,
        ctx.objective.active_level,
        parent_id,
        vipr::CutoffUsage::Allowed,
    )?;

    Ok(())
}

#[cfg(feature = "vipr")]
pub(crate) struct SpawnViprTarget<'a> {
    pub spawned: &'a [store::NodeRecord],
    pub pruned_cand: Option<branch::BranchCandidate>,
    pub allocator: &'a mut store::WorkerNodeAllocator,
}

#[cfg(feature = "vipr")]
pub(crate) fn record_binary_branch_fragment(
    frag: &mut stitch::WorkerProofFragment,
    parent_id: store::NodeId,
    spawned: &[store::NodeRecord],
) -> Result<(), vipr::ViprError> {
    let (Some(c0), Some(c1)) = (spawned.first(), spawned.get(1)) else {
        return Err(vipr::ViprError::UnknownReference);
    };
    let Some(last_delta) = c0.payload.deltas.last() else {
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
pub(crate) fn record_spawn_fragment(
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
        && let Some(last_delta) = c0.payload.deltas.last()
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
        let _ = leaf::derive_exact_leaf_into_fragment(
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
        let _ = leaf::derive_exact_leaf_into_fragment(
            frag,
            &ctx.problems.problem,
            ctx.objective.active_level,
            snap,
            &down_bounds,
            down_id,
            vipr::CutoffUsage::Allowed,
        )?;
        let _ = leaf::derive_exact_leaf_into_fragment(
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

    let _ = leaf::derive_exact_leaf_into_fragment(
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

fn clear_pruned_pending_state(st: &mut level_state::LevelState, pruned_ids: &[store::NodeId]) {
    if pruned_ids.is_empty() {
        return;
    }
    let pruned_set: BTreeSet<store::NodeId> = pruned_ids.iter().copied().collect();
    st.scheduler
        .paused_nodes
        .retain(|_, rec| !pruned_set.contains(&rec.id));
    if st
        .scheduler
        .pending_sb
        .as_ref()
        .is_some_and(|sb| pruned_set.contains(&sb.node_state.node.id))
    {
        st.scheduler.pending_sb = None;
    }
}

#[cfg(feature = "vipr")]
pub(crate) fn close_vipr_pruned_leaves(
    st: &mut level_state::LevelState,
    prev_inc: Option<&number::Rational>,
    pruned_ids: Vec<store::NodeId>,
) -> Result<(), solve::SolveError> {
    if let Some(rec) = &mut st.proof.recorder {
        if let Some(new_inc) = st.shared.state.incumbent_objective()
            && Some(new_inc) != prev_inc
        {
            let _ = rec.assume_gridded_cutoff(new_inc)?;
        }
        for pid in pruned_ids {
            let _ = leaf::derive_exact_leaf_into_dag(
                rec,
                &st.shared.ctx.problems.problem,
                st.shared.ctx.objective.active_level,
                pid,
                vipr::CutoffUsage::Allowed,
            )?;
        }
    }

    Ok(())
}
