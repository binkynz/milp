//! Barrier epoch commit consolidating worker deltas, bounds, cuts, clauses, and proofs.

use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert as cert;
use milp_core::clock;
use milp_core::problem;
use milp_cuts::pool;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{cut, estimate, metrics};
use milp_model::policy;

use super::records;
use crate::branch::{self, learn, pseudocost, state};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, node_tasks, root_tasks};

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

/// Adds the epoch's separated cuts to the shared pool, reporting whether the pool took any.
fn merge_separated_cuts(
    pool: &mut pool::CutPool,
    batch: Vec<cut::Cut>,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
) -> bool {
    let mut touched = false;
    let mut created = false;
    for c in batch {
        if !root_tasks::accept_nonbin_cut(&ctx.problems.problem, &c, &mip_policy.search.par_root) {
            continue;
        }
        if let Some(inserted) = pool.insert_tracked(c) {
            touched = true;
            created |= matches!(inserted, pool::Inserted::New(_));
        }
    }
    // A barrier that only re-submits pooled cuts adds nothing for them to compete with.
    if created {
        let max_age = mip_policy
            .cuts
            .tail_off
            .stagnation_rounds
            .get()
            .saturating_mul(4);
        let _purged = pool.age_and_purge(max_age, |_| true);
        let excess = pool
            .len()
            .saturating_sub(mip_policy.cuts.pool_capacity.as_usize());
        let _trimmed = pool.purge_oldest(excess);
    }

    touched
}

/// What the workers of one barrier produced, gathered before the shared tables are updated.
struct EpochBatch {
    /// Set when one worker alone ran the epoch, which can then own the revisions it causes.
    single_worker_id: Option<clock::WorkerId>,
    clock_deltas: Vec<clock::ClockDelta>,
    learned_clauses: Vec<learn::LearnedClauseRecord>,
    separated_cuts: Vec<cut::Cut>,
    heur_delta: scheduler::SchedulerDelta,
    best_snapshot: Option<node_tasks::FractionalNodeSnapshot>,
    rens_ran: bool,
    pseudocosts_updated: bool,
    max_cooldown_steps: u32,
    sb_improved: usize,
    sb_zero_gain: usize,
    #[cfg(feature = "vipr")]
    fragments: Vec<cert::stitch::WorkerProofFragment>,
}

impl EpochBatch {
    fn new(results: &[node_tasks::WorkerTaskResult]) -> Self {
        Self {
            single_worker_id: match results {
                [only] => Some(only.worker_id),
                _ => None,
            },
            clock_deltas: Vec::with_capacity(results.len()),
            learned_clauses: Vec::new(),
            separated_cuts: Vec::new(),
            heur_delta: scheduler::SchedulerDelta::new(),
            best_snapshot: None,
            rens_ran: false,
            pseudocosts_updated: false,
            max_cooldown_steps: 0,
            sb_improved: 0,
            sb_zero_gain: 0,
            #[cfg(feature = "vipr")]
            fragments: Vec::new(),
        }
    }
}

/// Commits all worker deltas from a completed barrier epoch strictly in canonical `WorkerId` order,
/// conserving `GlobalLowerBound`, advancing `GlobalClock`, syncing learned clauses/cuts, and
/// stitching VIPR proof fragments (`#[cfg(feature = "vipr")]`).
pub(crate) fn commit_barrier_epoch(
    coord: &mut super::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    mut results: Vec<node_tasks::WorkerTaskResult>,
    mut targets: CommitTargets<'_>,
) -> Result<CommitSummary, search::SearchError> {
    results.sort_by_key(|r| r.worker_id);

    let prev_inc_obj = coord
        .primal_dual
        .incumbent
        .as_ref()
        .map(|inc| inc.point.objective.clone());
    let prev_lb = coord.primal_dual.best_dual_bound.clone();
    let mut batch = EpochBatch::new(&results);

    // Workers count as run one after another, so an incumbent's stamp is the work spent ahead of
    // its worker plus the worker's own up to it, whatever the rest of the epoch spent.
    let mut worker_start_sub_ticks = targets.global_clock.cumulative_sub_ticks();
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
        let start_sub_ticks = worker_start_sub_ticks;
        worker_start_sub_ticks = start_sub_ticks.saturating_add(res.clock_delta.sub_ticks());
        merge_worker_result(coord, ctx, res, start_sub_ticks, &mut targets, &mut batch);
    }

    publish_snapshots(coord, batch.rens_ran, batch.best_snapshot.take());
    publish_pseudocosts(coord, mip_policy, &batch);
    targets
        .global_clock
        .merge_deltas(std::mem::take(&mut batch.clock_deltas));
    let learned_clauses = std::mem::take(&mut batch.learned_clauses);
    if !learned_clauses.is_empty() {
        commit_learned_clauses(
            coord,
            ctx,
            mip_policy,
            learned_clauses,
            batch.single_worker_id,
            &mut targets,
        );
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

    if !batch.separated_cuts.is_empty() {
        // Never attributed to a sole writer: a worker's local pool diverges with node-local and
        // dormant cuts, so stamped identities must always come from the coordinator pool.
        let _moved = coord.tables.cuts.mutate_if(None, |pool| {
            merge_separated_cuts(pool, batch.separated_cuts, ctx, mip_policy)
        });
    }

    let progress = close_barrier(coord, ctx, &mut targets);
    raise_dual_bound(coord);

    #[cfg(feature = "vipr")]
    let vipr_budget_capped =
        vipr_bridge::stitch_epoch_fragments(targets.vipr_rec, batch.fragments)?;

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
        .map(|inc| &inc.point.objective);

    Ok(CommitSummary {
        incumbent_improved: new_inc_obj != prev_inc_obj.as_ref(),
        dual_bound_improved: coord.primal_dual.best_dual_bound != prev_lb,
        heur_delta: batch.heur_delta,
        #[cfg(feature = "vipr")]
        vipr_budget_capped,
    })
}

/// Merges one worker's result, which started at cumulative work `start_sub_ticks`, into the
/// coordinator, leaving what the whole barrier shares in `batch`.
fn merge_worker_result(
    coord: &mut super::CoordinatorState,
    ctx: &state::LevelContext,
    res: node_tasks::WorkerTaskResult,
    start_sub_ticks: u64,
    targets: &mut CommitTargets<'_>,
    batch: &mut EpochBatch,
) {
    records::record_node_overhead(targets.global_metrics, &res);
    coord
        .tree
        .tree_estimate
        .merge_barrier_delta(res.tree.tree_delta);
    coord.tree.open.record_leaf_closure(res.leaf_closure_proof);
    batch.clock_deltas.push(res.clock_delta);
    targets.global_metrics.merge_delta(&res.epoch_delta.metrics);
    coord.tree.closes.merge(&res.epoch_delta.closes);
    batch.rens_ran |= res.primal.heur_delta.events.iter().any(|ev| {
        matches!(
            ev.lane,
            scheduler::RuleLane::Rule {
                rule: Some(heur::RuleFamily::Rens),
                ..
            }
        )
    });
    if !res.primal.heur_delta.is_empty() {
        targets.heur_scheduler.merge_delta(&res.primal.heur_delta);
        batch.heur_delta.merge(&res.primal.heur_delta);
    }

    if let Some(primals) = res.primal.last_primals {
        coord.snapshots.last_primals = Some(Arc::new(primals));
    }
    if let Some(snap) = res.primal.frac_snapshot
        && node_tasks::snapshot::is_better_frac_snapshot(&snap, batch.best_snapshot.as_ref())
    {
        batch.best_snapshot = Some(snap);
    }

    // Merge verified incumbent candidates deterministically.
    for found in res.primal.candidates {
        let found_at = start_sub_ticks.saturating_add(found.found_sub_ticks);
        merge_candidate(coord, ctx, found.record, found_at, targets.observer);
    }

    for mut child in res.tree.spawned {
        if child.id.sequence() == 0 && child.id.epoch() == 0 {
            child.id = coord.tree.node_allocator.next_id();
        }
        coord.tree.open.push_spawned(child);
    }

    if let Some(paused) = res.tree.paused_task {
        coord.tree.open.push_paused(paused);
    }

    batch
        .learned_clauses
        .extend(res.epoch_delta.learned_clauses);
    if !res.epoch_delta.global_fixings.is_empty() {
        let _moved = coord.fixings.table.mutate_if(None, |table| {
            table.merge_fixings(&res.epoch_delta.global_fixings) > 0
        });
    }
    merge_pseudocost_delta(
        &mut coord.tables.pending_pseudocosts,
        res.epoch_delta.pseudocosts,
        batch,
    );
    batch.separated_cuts.extend(res.separated_cuts);

    #[cfg(feature = "vipr")]
    batch.fragments.extend(res.vipr_fragment);
}

/// Offers a verified candidate to the shared pool and adopts it when it beats the incumbent.
fn merge_candidate(
    coord: &mut super::CoordinatorState,
    ctx: &state::LevelContext,
    cand: search::IncumbentRecord,
    cumulative_sub_ticks: u64,
    observer: &mut dyn search::SearchObserver,
) {
    if let Some(crushed) = super::crush_incumbent_for_pool(ctx, &cand)
        && super::push_incumbent_kernel_pool(&mut coord.primal_dual.incumbent_kernel_pool, crushed)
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
        coord.primal_dual.solutions_found = coord.primal_dual.solutions_found.saturating_add(1);
        super::announce_incumbent(
            observer,
            ctx.objective.active_level,
            &cand,
            cumulative_sub_ticks,
        );
        coord.primal_dual.incumbent_rev = coord.primal_dual.incumbent_rev.saturating_add(1);
        search::adopt_incumbent(&mut coord.primal_dual.incumbent, cand);
        coord.tree.open.set_incumbent_present(policy::Switch::On);
    }
}

/// Merges one worker's pseudocost delta into `pending`. Cooldowns and strong-branching rounds
/// count once per barrier, so they go to `batch`.
fn merge_pseudocost_delta(
    pending: &mut pseudocost::PendingPseudocostUpdates,
    mut ps_delta: pseudocost::PendingPseudocostUpdates,
    batch: &mut EpochBatch,
) {
    if !ps_delta.observations.is_empty()
        || !ps_delta.sb_rounds.is_empty()
        || ps_delta.cooldown_steps > 0
    {
        batch.pseudocosts_updated = true;
    }
    batch.max_cooldown_steps = batch.max_cooldown_steps.max(ps_delta.cooldown_steps);
    ps_delta.cooldown_steps = 0;
    for round in ps_delta.sb_rounds.drain(..) {
        match round {
            branch::SbRoundOutcome::ImprovedBoundOrCutoff => {
                batch.sb_improved = batch.sb_improved.saturating_add(1);
            }
            branch::SbRoundOutcome::ZeroGain => {
                batch.sb_zero_gain = batch.sb_zero_gain.saturating_add(1);
            }
        }
    }
    pending.merge_from(ps_delta);
}

/// Publishes the barrier's best fractional snapshot, after noting the one RENS already used.
fn publish_snapshots(
    coord: &mut super::CoordinatorState,
    rens_ran: bool,
    best: Option<node_tasks::FractionalNodeSnapshot>,
) {
    if rens_ran {
        coord.snapshots.last_rens_frac_snapshot_rev = coord.snapshots.last_frac_snapshot_rev;
    }
    if let Some(snap) = best {
        coord.snapshots.last_frac_snapshot = Some(Arc::new(snap));
        coord.snapshots.last_frac_snapshot_rev =
            coord.snapshots.last_frac_snapshot_rev.saturating_add(1);
    }
}

/// Folds the barrier's strong-branching verdict into the pending updates and flushes them.
fn publish_pseudocosts(
    coord: &mut super::CoordinatorState,
    mip_policy: &policy::MipPolicy,
    batch: &EpochBatch,
) {
    let pending = &mut coord.tables.pending_pseudocosts;
    pending.cooldown_steps = pending.cooldown_steps.max(batch.max_cooldown_steps);
    if batch.sb_improved > 0 || batch.sb_zero_gain > 0 {
        pending
            .sb_rounds
            .push(if batch.sb_improved >= batch.sb_zero_gain {
                branch::SbRoundOutcome::ImprovedBoundOrCutoff
            } else {
                branch::SbRoundOutcome::ZeroGain
            });
    }
    if !pending.observations.is_empty()
        || !pending.sb_rounds.is_empty()
        || pending.cooldown_steps > 0
    {
        // A fresh update always leaves something pending, so this branch sees every one of them.
        let writer = batch
            .single_worker_id
            .map(|w| (w, coord.tables.pseudocosts.rev()));
        let _moved = coord.tables.pseudocosts.mutate_if(writer, |table| {
            pending.flush_into(
                table,
                mip_policy.branch.scoring,
                mip_policy.branch.sb_backoff,
            );
            batch.pseudocosts_updated
        });
    } else {
        pending.conflict_bumps.clear();
        pending.inference_bumps.clear();
    }
}

/// Commits the barrier's learned clauses, charging the store's work as node overhead.
fn commit_learned_clauses(
    coord: &mut super::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    learned_clauses: Vec<learn::LearnedClauseRecord>,
    single_worker_id: Option<clock::WorkerId>,
    targets: &mut CommitTargets<'_>,
) {
    let mut dummy_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    coord.tables.commit_clauses(
        learned_clauses,
        ctx.objective.active_level,
        single_worker_id,
        &mut dummy_clk,
    );
    let d = dummy_clk.take_delta();
    targets
        .global_metrics
        .record_phase(metrics::Phase::NodeOverhead, d.sub_ticks());
    targets.global_clock.merge_deltas([d]);
}

/// Prunes the open work the incumbent dominates and closes the estimator's barrier.
fn close_barrier(
    coord: &mut super::CoordinatorState,
    ctx: &state::LevelContext,
    targets: &mut CommitTargets<'_>,
) -> estimate::TreeProgress {
    let strict_eq_cutoff = ctx.objective.position == problem::objective::Position::Last
        && ctx.problems.problem.tie().entries().is_empty();
    if let Some(ref inc) = coord.primal_dual.incumbent {
        let pruned = coord
            .tree
            .open
            .prune_dominated(&inc.point.objective, strict_eq_cutoff);
        let mut fathomed = estimate::TreeDelta::default();
        fathomed.record_pruned(pruned.weight, pruned.count);
        coord.tree.tree_estimate.merge_barrier_delta(fathomed);
    }
    let frontier = coord.open_frontier();
    let progress = coord
        .tree
        .tree_estimate
        .end_barrier(targets.global_clock.cumulative_sub_ticks(), &frontier);
    targets.global_metrics.record_tree_progress(progress);

    progress
}

/// Raises the global dual bound to the open work's minimum, or to the incumbent once no work is
/// left.
fn raise_dual_bound(coord: &mut super::CoordinatorState) {
    let mut candidate_lb = coord.tree.open.min_dual_bound();
    if coord.tree.open.is_exhausted()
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
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{self, builder, objective};
    use milp_core::space::validity;
    use milp_core::{clock, domain, space};
    use milp_cuts::pool;
    use milp_exact::number;
    use milp_heur::scheduler;
    use milp_model::kernel::{cut, cut_proof, estimate, metrics};
    use milp_model::policy;

    use crate as search;
    use crate::branch::{eval, reduced_costs, state, store, worker};
    use crate::commit;
    use crate::epoch;
    use crate::node_tasks::{self, snapshot};

    struct NoopObserver;

    impl search::SearchObserver for NoopObserver {
        fn on_event(&mut self, _event: &search::SearchEvent) {}
    }

    fn make_worker_result(
        worker_id: clock::WorkerId,
        cuts: Vec<cut::Cut>,
    ) -> node_tasks::WorkerTaskResult {
        let mut clk = clock::DetClock::new(worker_id, clock::FamilyWeights::uniform());
        node_tasks::WorkerTaskResult {
            worker_id,
            epoch_delta: worker::WorkerEpochDelta::default(),
            tree: snapshot::WorkerTreeOutput {
                spawned: Vec::new(),
                paused_task: None,
                tree_delta: milp_model::kernel::estimate::TreeDelta::default(),
            },
            primal: snapshot::WorkerPrimalOutput {
                candidates: Vec::new(),
                heur_delta: scheduler::SchedulerDelta::new(),
                last_primals: None,
                frac_snapshot: None,
            },
            separated_cuts: cuts,
            leaf_closure_proof: eval::LeafClosureProof::Proven,
            clock_delta: clk.take_delta(),
            #[cfg(feature = "vipr")]
            vipr_fragment: None,
        }
    }

    fn run_epoch_with_cuts(
        ctx: &state::LevelContext,
        mip: &policy::MipPolicy,
        results: Vec<node_tasks::WorkerTaskResult>,
    ) -> usize {
        let mut coord = coordinator(mip);
        commit_results(&mut coord, ctx, mip, results);

        coord.tables.cuts.shared().len()
    }

    fn coordinator(mip: &policy::MipPolicy) -> commit::CoordinatorState {
        commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: *mip,
            frontier: store::FrontierQueue::new(mip.branch.node_selection),
            cut_pool: pool::CutPool::with_capacity(64),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: None,
            held_limits: Vec::new(),
            root_primals: None,
        })
    }

    fn commit_results(
        coord: &mut commit::CoordinatorState,
        ctx: &state::LevelContext,
        mip: &policy::MipPolicy,
        results: Vec<node_tasks::WorkerTaskResult>,
    ) {
        let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
        let mut gmetrics = metrics::Metrics::new();
        let mut gheur = scheduler::HeurScheduler::from_heur_policy(&mip.heur);
        let mut obs = NoopObserver;
        let _ = super::commit_barrier_epoch(
            coord,
            ctx,
            mip,
            results,
            super::CommitTargets {
                global_clock: &mut gclk,
                global_metrics: &mut gmetrics,
                heur_scheduler: &mut gheur,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
                observer: &mut obs,
            },
        )
        .unwrap();
    }

    /// Cuts `x <= upper` age only when a barrier adds one, and a resubmitted cut never ages out.
    #[test]
    fn only_new_cuts_age_the_shared_pool() {
        let mut mb = builder::Builder::new();
        let x = mb.add_integer(0, 100).unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mip = policy::MipPolicy::default();
        let proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(ctx.objective.base_validity, false),
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );
        let make = |upper| {
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x, 1)], upper, proof.clone()).unwrap()
        };
        let mut coord = coordinator(&mip);
        let submit = |coord: &mut commit::CoordinatorState, uppers: &[i64]| {
            let cuts = uppers.iter().map(|&u| make(u)).collect();
            let result = make_worker_result(clock::WorkerId::MAIN, cuts);
            commit_results(coord, &ctx, &mip, vec![result]);
        };
        let age_of = |coord: &commit::CoordinatorState, upper| {
            let entries = coord.tables.cuts.shared();
            entries
                .iter()
                .find(|e| e.cut().upper() == upper)
                .map(pool::PoolEntry::age)
        };

        submit(&mut coord, &[1, 2]);
        let start = age_of(&coord, 2);
        for _ in 0..50 {
            submit(&mut coord, &[1]);
        }
        assert_eq!(coord.tables.cuts.shared().len(), 2);
        assert_eq!(age_of(&coord, 2), start, "a duplicate leaves other ages");
        assert_eq!(age_of(&coord, 1), Some(0), "a duplicate resets its own age");

        for upper in 10..60 {
            submit(&mut coord, &[1, upper]);
        }
        assert!(age_of(&coord, 1).is_some(), "resubmitted at every barrier");
        assert_eq!(age_of(&coord, 2), None, "unused past the age limit");
    }

    #[test]
    fn commit_barrier_epoch_applies_nonbin_guard_uniformly_and_exempts_exact_lazy_cuts() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 100).unwrap();
        let x1 = mb.add_integer(0, 100).unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 1), (x1, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mut mip = policy::MipPolicy::default();
        mip.search.par_root.nonbin_cut_guard = policy::Switch::On;
        mip.search.par_root.nonbin_cut_max_shift = policy::ShiftCap::new(4).unwrap();

        // High-dynamism non-binary heuristic cut (ratio 1000 > 2^4 = 16).
        let heur_proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(ctx.objective.base_validity, false),
            cut_proof::CombinedProof::new(
                Vec::new(),
                Vec::new(),
                1,
                cut_proof::RoundMode::IntegerRounded,
            ),
        );
        let high_dyn_heur = cut::Cut::new(
            cut::SeparatorSlot::Gomory,
            vec![(x0, 1), (x1, 1_000)],
            5_000,
            heur_proof,
        )
        .unwrap();

        assert_eq!(
            run_epoch_with_cuts(
                &ctx,
                &mip,
                vec![make_worker_result(
                    clock::WorkerId::MAIN,
                    vec![high_dyn_heur.clone()],
                )],
            ),
            0,
            "single-worker epoch must apply nonbin_cut_guard just like multi-worker epochs"
        );
        assert_eq!(
            run_epoch_with_cuts(
                &ctx,
                &mip,
                vec![
                    make_worker_result(clock::WorkerId::MAIN, vec![high_dyn_heur]),
                    make_worker_result(clock::WorkerId::new(1), Vec::new()),
                ],
            ),
            0
        );

        // High-dynamism non-binary exact lazy cut must be accepted for BOTH 1-worker and 2-worker epochs.
        let lazy_row = milp_core::problem::constraint::LinearConstraint::new(
            vec![(x0, 1), (x1, 1_000)],
            domain::Range::AtMost(5_000),
        );
        let high_dyn_lazy = crate::branch::candidate_lazy::lazy_rows_to_cuts(
            &[(milp_core::space::lazy::Id::new(0), lazy_row)],
            &ctx.problems.postsolve,
            ctx.objective.base_validity,
        )
        .cuts
        .pop()
        .unwrap();
        assert!(crate::branch::candidate_lazy::is_exact_lazy_cut(
            &high_dyn_lazy
        ));

        assert_eq!(
            run_epoch_with_cuts(
                &ctx,
                &mip,
                vec![make_worker_result(
                    clock::WorkerId::MAIN,
                    vec![high_dyn_lazy.clone()],
                )],
            ),
            1
        );
        assert_eq!(
            run_epoch_with_cuts(
                &ctx,
                &mip,
                vec![
                    make_worker_result(clock::WorkerId::MAIN, vec![high_dyn_lazy]),
                    make_worker_result(clock::WorkerId::new(1), Vec::new()),
                ],
            ),
            1
        );
    }

    #[test]
    fn commit_dual_bound_includes_paused_tasks() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        b.add_linear_domain(
            vec![(x0, 1)],
            domain::Range::AtLeast(0),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
        let mip = policy::MipPolicy::default();

        let make_node = |id: u64, lb: Option<i64>| {
            let mut node = store::StoredNode::root(space::node::NodeId::new(0, id), 0);
            node.bound.lower = lb.map(number::Rational::from);
            node
        };
        let make_paused = |id: u64, lb: Option<i64>| {
            let node = make_node(id, lb);
            epoch::PausedNodeRecord::from_node(
                clock::WorkerId::new(0),
                node,
                store::PausedTaskKind::NodeLp,
            )
        };
        let run_commit = |frontier_lbs: &[Option<i64>],
                          paused_lbs: &[Option<i64>],
                          prev_lb: Option<i64>,
                          leaf_proof: eval::LeafClosureProof| {
            let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
            for (i, lb) in frontier_lbs.iter().enumerate() {
                frontier.push(make_node(u64::try_from(i + 1).expect("id"), *lb));
            }
            let mut coord = super::super::CoordinatorState::new(super::super::CoordinatorInit {
                mip_policy: mip,
                frontier,
                cut_pool: pool::CutPool::with_capacity(4),
                fixings: reduced_costs::GlobalFixingTable::new(),
                incumbent: None,
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: prev_lb.map(number::Rational::from),
                held_limits: Vec::new(),
                root_primals: None,
            });
            for (i, lb) in paused_lbs.iter().enumerate() {
                coord
                    .tree
                    .open
                    .push_paused(make_paused(u64::try_from(100 + i).expect("id"), *lb));
            }
            let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
            let mut metrics = metrics::Metrics::new();
            let mut heur_scheduler = scheduler::HeurScheduler::default();
            let mut obs = NoopObserver;
            let worker = node_tasks::WorkerTaskResult {
                worker_id: clock::WorkerId::new(0),
                epoch_delta: crate::branch::worker::WorkerEpochDelta::default(),
                tree: node_tasks::snapshot::WorkerTreeOutput {
                    spawned: Vec::new(),
                    paused_task: None,
                    tree_delta: estimate::TreeDelta::default(),
                },
                primal: node_tasks::snapshot::WorkerPrimalOutput {
                    candidates: Vec::new(),
                    heur_delta: scheduler::SchedulerDelta::new(),
                    last_primals: None,
                    frac_snapshot: None,
                },
                separated_cuts: Vec::new(),
                leaf_closure_proof: leaf_proof,
                clock_delta: clock::ClockDelta::zero(clock::WorkerId::new(0)),
                #[cfg(feature = "vipr")]
                vipr_fragment: None,
            };
            super::commit_barrier_epoch(
                &mut coord,
                &ctx,
                &mip,
                vec![worker],
                super::CommitTargets {
                    global_clock: &mut gclk,
                    global_metrics: &mut metrics,
                    heur_scheduler: &mut heur_scheduler,
                    #[cfg(feature = "vipr")]
                    vipr_rec: None,
                    observer: &mut obs,
                },
            )
            .expect("commit");
            coord.primal_dual.best_dual_bound
        };

        // 1. Paused task below all frontier nodes prevents raising dual bound past the paused task.
        assert_eq!(
            run_commit(
                &[Some(50), Some(60)],
                &[Some(10)],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(10_i64))
        );
        // 2. Paused task above previous bound but below frontier min raises only to the paused bound.
        assert_eq!(
            run_commit(
                &[Some(50), Some(60)],
                &[Some(25)],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(25_i64))
        );
        // 3. Unbounded paused task prevents raising dual bound to frontier min.
        assert_eq!(
            run_commit(
                &[Some(50), Some(60)],
                &[None],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(10_i64))
        );
        // 4. Empty frontier with bounded paused task raises to paused task min.
        assert_eq!(
            run_commit(
                &[],
                &[Some(30), Some(40)],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(30_i64))
        );
        // 5. Empty frontier with unbounded paused task leaves dual bound unchanged.
        assert_eq!(
            run_commit(
                &[],
                &[Some(30), None],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(10_i64))
        );
        // 6. Unbounded frontier node prevents raising dual bound to paused task min.
        assert_eq!(
            run_commit(
                &[None, Some(50)],
                &[Some(25)],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(10_i64))
        );
        // 7. Unproved leaf closure freezes dual bound even with bounded paused task and empty frontier.
        assert_eq!(
            run_commit(&[], &[Some(30)], Some(10), eval::LeafClosureProof::Unproved),
            Some(number::Rational::from(10_i64))
        );
        // 8. Unproved leaf closure freezes dual bound even with bounded frontier and no paused tasks.
        assert_eq!(
            run_commit(&[Some(50)], &[], Some(10), eval::LeafClosureProof::Unproved),
            Some(number::Rational::from(10_i64))
        );
    }
}
