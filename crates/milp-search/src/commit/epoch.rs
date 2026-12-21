//! Barrier epoch commit consolidating worker deltas, bounds, cuts, clauses, and proofs.

use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert as cert;
use milp_core::clock;
use milp_core::problem;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{estimate, metrics};
use milp_model::policy;

use super::records;
use crate::branch::{self, learn, state};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, node_tasks};

/// Summary returned by [`commit_barrier_epoch`].
pub(crate) struct CommitSummary {
    pub(crate) incumbent_improved: bool,
    pub(crate) dual_bound_improved: bool,
    pub(crate) heur_delta: scheduler::SchedulerDelta,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_budget_capped: bool,
}

/// Shared mutable targets updated atomically inside [`commit_barrier_epoch`].
pub(crate) struct CommitTargets<'a> {
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) heur_scheduler: &'a mut scheduler::HeurScheduler,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_rec: Option<&'a mut cert::ViprRecorder>,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Commits all worker deltas from a completed barrier epoch strictly in canonical `WorkerId` order,
/// conserving `GlobalLowerBound`, advancing `GlobalClock`, syncing learned clauses/cuts, and
/// stitching VIPR proof fragments (`#[cfg(feature = "vipr")]`).
pub(crate) fn commit_barrier_epoch(
    coord: &mut super::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    mut results: Vec<node_tasks::WorkerTaskResult>,
    targets: CommitTargets<'_>,
) -> Result<CommitSummary, search::SearchError> {
    results.sort_by_key(|r| r.worker_id);

    let prev_inc_obj = coord
        .primal_dual
        .incumbent
        .as_ref()
        .map(|inc| inc.point.objective.clone());
    let prev_lb = coord.primal_dual.best_dual_bound.clone();

    let single_worker_id = if results.len() == 1 {
        results.first().map(|r| r.worker_id)
    } else {
        None
    };
    let mut clk_deltas = Vec::with_capacity(results.len());
    let mut learned_clauses_batch = Vec::new();
    let mut separated_cuts_batch = Vec::new();
    let mut ps_updated = false;
    let mut epoch_heur_delta = scheduler::SchedulerDelta::new();
    let mut rens_ran_in_epoch = false;
    let mut best_epoch_snap: Option<node_tasks::FractionalNodeSnapshot> = None;
    let mut max_cooldown_steps = 0_u32;
    let mut epoch_sb_improved = 0_usize;
    let mut epoch_sb_zero_gain = 0_usize;
    #[cfg(feature = "vipr")]
    let mut fragments = Vec::new();

    // Incumbents found during the epoch are stamped with the work that produced them.
    let epoch_end_sub_ticks = results.iter().map(|r| r.clock_delta.sub_ticks()).fold(
        targets.global_clock.cumulative_sub_ticks(),
        u64::saturating_add,
    );
    coord.tree.tree_estimate.begin_barrier(
        coord.restart.generation,
        targets.global_clock.cumulative_sub_ticks(),
        estimate::bound_value(prev_lb.as_ref()),
    );
    #[cfg(debug_assertions)]
    let unattributed_before = targets
        .global_clock
        .cumulative_sub_ticks()
        .checked_sub(targets.global_metrics.total_phase_sub_ticks());
    for res in results {
        records::record_node_overhead(targets.global_metrics, &res);
        coord
            .tree
            .tree_estimate
            .merge_barrier_delta(res.tree.tree_delta);
        coord.tree.leaf_closure_proof = coord
            .tree
            .leaf_closure_proof
            .combine(res.leaf_closure_proof);
        clk_deltas.push(res.clock_delta);
        targets.global_metrics.merge_delta(&res.epoch_delta.metrics);
        let rens_ran = res.primal.heur_delta.events.iter().any(|ev| {
            matches!(
                ev.lane,
                scheduler::RuleLane::Rule {
                    rule: Some(heur::RuleFamily::Rens),
                    ..
                }
            )
        });
        if rens_ran {
            rens_ran_in_epoch = true;
        }
        if !res.primal.heur_delta.is_empty() {
            targets.heur_scheduler.merge_delta(&res.primal.heur_delta);
            epoch_heur_delta.merge(&res.primal.heur_delta);
        }

        if let Some(primals) = res.primal.last_primals {
            coord.snapshots.last_primals = Some(Arc::new(primals));
        }
        if let Some(snap) = res.primal.frac_snapshot
            && node_tasks::snapshot::is_better_frac_snapshot(&snap, best_epoch_snap.as_ref())
        {
            best_epoch_snap = Some(snap);
        }

        // Merge verified incumbent candidates deterministically.
        for cand in res.primal.candidates {
            if let Some(crushed) = super::crush_incumbent_for_pool(ctx, &cand)
                && super::push_incumbent_kernel_pool(
                    &mut coord.primal_dual.incumbent_kernel_pool,
                    crushed,
                )
            {
                coord.primal_dual.incumbent_rev = coord.primal_dual.incumbent_rev.saturating_add(1);
            }
            let better = coord.primal_dual.incumbent.as_ref().is_none_or(|old| {
                cand.point.objective < old.point.objective
                    || (ctx.objective.position == problem::objective::Position::Earlier
                        && cand.point.objective == old.point.objective
                        && cand.rank_objectives < old.rank_objectives)
            });
            if better {
                coord.primal_dual.solutions_found =
                    coord.primal_dual.solutions_found.saturating_add(1);
                targets
                    .observer
                    .on_event(&search::SearchEvent::IncumbentAccepted {
                        level: ctx.objective.active_level,
                        objective: cand.point.objective.clone(),
                        source: cand.point.source,
                        cumulative_sub_ticks: epoch_end_sub_ticks,
                    });
                coord.primal_dual.incumbent_rev = coord.primal_dual.incumbent_rev.saturating_add(1);
                search::adopt_incumbent(&mut coord.primal_dual.incumbent, cand);
                coord
                    .tree
                    .frontier
                    .set_incumbent_present(policy::Switch::On);
            }
        }

        for mut child in res.tree.spawned {
            if child.id.sequence() == 0 && child.id.epoch() == 0 {
                child.id = coord.tree.node_allocator.next_id();
            }
            coord.tree.frontier.push(child);
        }

        if let Some(paused) = res.tree.paused_task {
            coord.tree.paused_tasks.push(paused);
        }

        if !res.epoch_delta.learned_clauses.is_empty() {
            learned_clauses_batch.extend(res.epoch_delta.learned_clauses);
        }
        if !res.epoch_delta.global_fixings.is_empty()
            && coord
                .fixings
                .table
                .merge_fixings(&res.epoch_delta.global_fixings)
                > 0
        {
            coord.fixings.rev = coord.fixings.rev.saturating_add(1);
        }
        let mut ps_delta = res.epoch_delta.pseudocosts;
        if !ps_delta.observations.is_empty()
            || !ps_delta.sb_rounds.is_empty()
            || ps_delta.cooldown_steps > 0
        {
            ps_updated = true;
        }
        max_cooldown_steps = max_cooldown_steps.max(ps_delta.cooldown_steps);
        ps_delta.cooldown_steps = 0;
        for round in ps_delta.sb_rounds.drain(..) {
            match round {
                branch::SbRoundOutcome::ImprovedBoundOrCutoff => {
                    epoch_sb_improved = epoch_sb_improved.saturating_add(1);
                }
                branch::SbRoundOutcome::ZeroGain => {
                    epoch_sb_zero_gain = epoch_sb_zero_gain.saturating_add(1);
                }
            }
        }
        coord.tables.pending_pseudocosts.merge_from(ps_delta);

        if !res.separated_cuts.is_empty() {
            separated_cuts_batch.extend(res.separated_cuts);
        }

        #[cfg(feature = "vipr")]
        if let Some(f) = res.vipr_fragment {
            fragments.push(f);
        }
    }

    if rens_ran_in_epoch {
        coord.snapshots.last_rens_frac_snapshot_rev = coord.snapshots.last_frac_snapshot_rev;
    }
    if let Some(snap) = best_epoch_snap {
        coord.snapshots.last_frac_snapshot = Some(Arc::new(snap));
        coord.snapshots.last_frac_snapshot_rev =
            coord.snapshots.last_frac_snapshot_rev.saturating_add(1);
    }
    coord.tables.pending_pseudocosts.cooldown_steps = coord
        .tables
        .pending_pseudocosts
        .cooldown_steps
        .max(max_cooldown_steps);
    if epoch_sb_improved > 0 || epoch_sb_zero_gain > 0 {
        if epoch_sb_improved >= epoch_sb_zero_gain {
            coord
                .tables
                .pending_pseudocosts
                .sb_rounds
                .push(branch::SbRoundOutcome::ImprovedBoundOrCutoff);
        } else {
            coord
                .tables
                .pending_pseudocosts
                .sb_rounds
                .push(branch::SbRoundOutcome::ZeroGain);
        }
    }
    if !coord.tables.pending_pseudocosts.observations.is_empty()
        || !coord.tables.pending_pseudocosts.sb_rounds.is_empty()
        || coord.tables.pending_pseudocosts.cooldown_steps > 0
        || !coord.tables.pending_pseudocosts.conflict_bumps.is_empty()
        || !coord.tables.pending_pseudocosts.inference_bumps.is_empty()
    {
        coord.tables.pending_pseudocosts.flush_into(
            Arc::make_mut(&mut coord.tables.pseudocosts.table),
            mip_policy.branch.scoring,
            mip_policy.branch.sb_backoff,
        );
    }
    if ps_updated {
        let prev_rev = coord.tables.pseudocosts.rev;
        coord.tables.pseudocosts.rev = coord.tables.pseudocosts.rev.saturating_add(1);
        coord.tables.pseudocosts.last_writer = single_worker_id.map(|w| (w, prev_rev));
    }

    targets.global_clock.merge_deltas(clk_deltas);

    if !learned_clauses_batch.is_empty() {
        let mut dummy_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        learn::ConflictAnalyzer::apply_epoch_clauses(
            Arc::make_mut(&mut coord.tables.clauses.table),
            &learned_clauses_batch,
            ctx.objective.active_level,
            None,
            &mut dummy_clk,
        );
        let prev_rev = coord.tables.clauses.rev;
        coord.tables.clauses.rev = coord.tables.clauses.rev.saturating_add(1);
        coord.tables.clauses.last_writer = single_worker_id.map(|w| (w, prev_rev));
        let d = dummy_clk.take_delta();
        targets
            .global_metrics
            .record_phase(metrics::Phase::NodeOverhead, d.sub_ticks());
        targets.global_clock.merge_deltas([d]);
    }
    // Every barrier charges its clock work to some phase, so the unattributed remainder (work
    // merged before the tree) never grows.
    #[cfg(debug_assertions)]
    debug_assert_eq!(
        targets
            .global_clock
            .cumulative_sub_ticks()
            .checked_sub(targets.global_metrics.total_phase_sub_ticks()),
        unattributed_before
    );

    if !separated_cuts_batch.is_empty() {
        let pool_mut = Arc::make_mut(&mut coord.tables.cuts.table);
        let mut inserted_any = false;
        for c in separated_cuts_batch {
            if single_worker_id.is_none()
                && !crate::root_tasks::accept_nonbin_cut(
                    &ctx.problems.problem,
                    &c,
                    &mip_policy.search.par_root,
                )
            {
                continue;
            }
            if pool_mut.insert(c).is_some() {
                inserted_any = true;
            }
        }
        if inserted_any {
            let max_age = mip_policy
                .cuts
                .tail_off
                .stagnation_rounds
                .get()
                .saturating_mul(4);
            let _purged = pool_mut.age_and_purge(max_age, |_| true);
            let excess = pool_mut
                .len()
                .saturating_sub(mip_policy.cuts.pool_capacity.get() as usize);
            let _trimmed = pool_mut.purge_oldest(excess);
            let prev_rev = coord.tables.cuts.rev;
            coord.tables.cuts.rev = coord.tables.cuts.rev.saturating_add(1);
            coord.tables.cuts.last_writer = single_worker_id.map(|w| (w, prev_rev));
        }
    }

    let strict_eq_cutoff = ctx.objective.position == milp_core::problem::objective::Position::Last
        && ctx.problems.problem.tie().entries().is_empty();
    if let Some(ref inc) = coord.primal_dual.incumbent {
        let open_before = coord.tree.frontier.open_weight();
        let pruned = coord
            .tree
            .frontier
            .prune_dominated(&inc.point.objective, strict_eq_cutoff);
        let mut pruned_weight = open_before.saturating_sub(coord.tree.frontier.open_weight());
        let mut pruned_count = pruned;
        let mut kept_paused = Vec::with_capacity(coord.tree.paused_tasks.len());
        for p in coord.tree.paused_tasks.drain(..) {
            let dominated = p.node.bound.lower.as_ref().is_some_and(|lb| {
                if strict_eq_cutoff {
                    *lb >= inc.point.objective
                } else {
                    *lb > inc.point.objective
                }
            });
            if dominated {
                pruned_weight =
                    pruned_weight.saturating_add(estimate::node_weight(p.node.tree.depth));
                pruned_count = pruned_count.saturating_add(1);
            } else {
                kept_paused.push(p);
            }
        }
        coord.tree.paused_tasks = kept_paused;
        let mut fathomed = estimate::TreeDelta::default();
        fathomed.record_pruned(pruned_weight, pruned_count);
        coord.tree.tree_estimate.merge_barrier_delta(fathomed);
    }
    let frontier = coord.open_frontier();
    let progress = coord
        .tree
        .tree_estimate
        .end_barrier(targets.global_clock.cumulative_sub_ticks(), &frontier);
    targets.global_metrics.record_tree_progress(progress);

    let mut candidate_lb = coord.tree.frontier.min_dual_bound();
    if coord.tree.frontier.is_empty()
        && coord.tree.paused_tasks.is_empty()
        && !coord.has_unproved_leaf_closure()
        && let Some(ref inc) = coord.primal_dual.incumbent
    {
        candidate_lb = Some(inc.point.objective.clone());
    }
    if let Some(next_lb) = candidate_lb
        && coord
            .primal_dual
            .best_dual_bound
            .as_ref()
            .is_none_or(|old| next_lb > *old)
    {
        coord.primal_dual.best_dual_bound = Some(next_lb);
    }

    #[cfg(feature = "vipr")]
    let vipr_budget_capped = vipr_bridge::stitch_epoch_fragments(targets.vipr_rec, fragments)?;

    coord.epoch_index = coord.epoch_index.saturating_add(1);

    targets
        .observer
        .on_event(&search::SearchEvent::EpochCommitted {
            level: ctx.objective.active_level,
            epoch: coord.epoch_index,
            nodes_explored: targets.global_metrics.nodes_processed(),
            best_dual_bound: coord.primal_dual.best_dual_bound.clone(),
            cumulative_sub_ticks: targets.global_clock.cumulative_sub_ticks(),
            tree_progress: progress,
        });

    let new_inc_obj = coord
        .primal_dual
        .incumbent
        .as_ref()
        .map(|inc| inc.point.objective.clone());
    let incumbent_improved = new_inc_obj != prev_inc_obj;
    let dual_bound_improved = coord.primal_dual.best_dual_bound != prev_lb;

    Ok(CommitSummary {
        incumbent_improved,
        dual_bound_improved,
        heur_delta: epoch_heur_delta,
        #[cfg(feature = "vipr")]
        vipr_budget_capped,
    })
}
