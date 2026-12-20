//! Deterministic barrier commit conserving `GlobalLowerBound`, merging `DetClock` deltas,
//! clauses, cuts, pseudocosts, incumbents, pruning, and VIPR stitching.

use std::sync::{Arc, Mutex};

#[cfg(feature = "vipr")]
use milp_cert::cert;
use milp_core::{check, clock, problem, proof, space};
use milp_cuts::cuts::pool;
use milp_exact::number;
use milp_heur::heur::{self, polish, pool as heur_pool, scheduler, verify};
use milp_model::kernel::{cert_policy, conflict, estimate, metrics};
use milp_model::policy;

use crate::branch::{self, candidate, eval, learn, pseudocost, reduced_costs, state, store};
use crate::search::{self, epoch, node_tasks};

mod cache;
use self::cache::ActiveGlobalFixingsCache;

/// Mutable coordinator-owned shared search state conserved across barrier commits.
pub(crate) struct CoordinatorState {
    pub(crate) epoch_index: u64,
    pub(crate) pool_rev: u64,
    pub(crate) clauses_rev: u64,
    pub(crate) pseudocost_rev: u64,
    pub(crate) incumbent_rev: u64,
    pub(crate) global_fixings_rev: u64,
    pub(crate) pool_last_writer: Option<(clock::WorkerId, u64)>,
    pub(crate) clauses_last_writer: Option<(clock::WorkerId, u64)>,
    pub(crate) pseudocost_last_writer: Option<(clock::WorkerId, u64)>,
    pub(crate) frontier: store::FrontierQueue,
    pub(crate) node_allocator: store::NodeAllocator,
    pub(crate) cut_pool: Arc<pool::CutPool>,
    pub(crate) conflict_store: Arc<conflict::ConflictStore>,
    pub(crate) global_fixings: reduced_costs::GlobalFixingTable,
    active_global_fixings_cache: Mutex<Option<ActiveGlobalFixingsCache>>,
    pub(crate) orig_fixings: Vec<reduced_costs::GlobalFixing>,
    pub(crate) pseudocost_table: Arc<branch::PseudocostTable>,
    pub(crate) pseudocosts: pseudocost::PendingPseudocostUpdates,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) incumbent_kernel_pool: Vec<Arc<heur::PrimalCandidate>>,
    pub(crate) best_dual_bound: Option<number::Rational>,
    pub(crate) held_limits: Vec<number::Rational>,
    pub(crate) held_level_ids: Vec<problem::objective::LevelId>,
    pub(crate) paused_tasks: Vec<epoch::PausedNodeRecord>,
    pub(crate) last_primals: Option<Arc<Vec<f64>>>,
    pub(crate) last_frac_snapshot: Option<Arc<node_tasks::FractionalNodeSnapshot>>,
    pub(crate) last_frac_snapshot_rev: u64,
    pub(crate) last_rens_frac_snapshot_rev: u64,
    pub(crate) generation: u64,
    pub(crate) nodes_processed_at_restart: u64,
    pub(crate) node_lp_at_restart: u64,
    pub(crate) fixings_at_restart: usize,
    pub(crate) solutions_found: u32,
    pub(crate) tree_estimate: estimate::TreeEstimator,
    pub(crate) leaf_closure_proof: eval::LeafClosureProof,
    pub(crate) candidate_ray: Option<proof::Ray>,
}

impl CoordinatorState {
    /// Initializes coordinator search tables from policy and opening Node 0 results.
    pub(crate) fn new(init: CoordinatorInit) -> Self {
        let conflict_store = conflict::ConflictStore::from_policy(&init.mip_policy.kernel);
        let mut allocator = store::NodeAllocator::new(0, 1);
        allocator.reset_epoch(0, 1);
        let mut pool = Vec::new();
        for cand in init.incumbent_kernel_pool {
            let _ = push_incumbent_kernel_pool(&mut pool, cand);
        }
        let inc_rev = u64::from(init.incumbent.is_some() || !pool.is_empty());

        Self {
            epoch_index: 0,
            pool_rev: 1,
            clauses_rev: 1,
            pseudocost_rev: 1,
            incumbent_rev: inc_rev,
            global_fixings_rev: 0,
            pool_last_writer: None,
            clauses_last_writer: None,
            pseudocost_last_writer: None,
            frontier: init.frontier,
            node_allocator: allocator,
            cut_pool: Arc::new(init.cut_pool),
            conflict_store: Arc::new(conflict_store),
            global_fixings: init.fixings,
            active_global_fixings_cache: Mutex::new(None),
            orig_fixings: Vec::new(),
            pseudocost_table: Arc::new(branch::PseudocostTable::new(0x9e37_79b9_7f4a_7c15)),
            pseudocosts: pseudocost::PendingPseudocostUpdates::new(),
            incumbent: init.incumbent,
            incumbent_kernel_pool: pool,
            best_dual_bound: init.best_dual_bound,
            held_limits: init.held_limits,
            held_level_ids: Vec::new(),
            paused_tasks: Vec::new(),
            last_primals: init.root_primals.map(Arc::new),
            last_frac_snapshot: None,
            last_frac_snapshot_rev: 0,
            last_rens_frac_snapshot_rev: 0,
            generation: 0,
            nodes_processed_at_restart: 0,
            node_lp_at_restart: 0,
            fixings_at_restart: 0,
            solutions_found: 0,
            tree_estimate: estimate::TreeEstimator::default(),
            leaf_closure_proof: eval::LeafClosureProof::Proven,
            candidate_ray: None,
        }
    }

    /// Returns `true` if any closed integral leaf lacked a confirmed dual bound.
    #[must_use]
    pub(crate) const fn has_unproved_leaf_closure(&self) -> bool {
        matches!(self.leaf_closure_proof, eval::LeafClosureProof::Unproved)
    }

    /// Returns the cached active global fixings slice for `active_level`, recomputing only
    /// when `global_fixings` or search generation/pool state changed.
    pub(crate) fn active_global_fixings_slice(
        &self,
        active_level: problem::objective::LevelId,
    ) -> Arc<Vec<reduced_costs::GlobalFixing>> {
        let len = self.global_fixings.len();
        let mut guard = self
            .active_global_fixings_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = guard.as_ref()
            && cached.level == active_level
            && cached.rev == self.global_fixings_rev
            && cached.generation == self.generation
            && cached.pool_rev == self.pool_rev
            && cached.len == len
        {
            return Arc::clone(&cached.slice);
        }

        let slice = Arc::new(self.global_fixings.active_slice(active_level, None));
        *guard = Some(ActiveGlobalFixingsCache {
            level: active_level,
            rev: self.global_fixings_rev,
            generation: self.generation,
            pool_rev: self.pool_rev,
            len,
            slice: Arc::clone(&slice),
        });

        slice
    }

    /// Tree still open, frontier nodes plus paused worker tasks, as the estimator sees it.
    pub(crate) fn open_frontier(&self) -> estimate::FrontierView {
        let mut frontier = estimate::FrontierView {
            weight: self.frontier.open_weight(),
            bounds: self.frontier.open_bounds(),
            incumbent: self
                .incumbent
                .as_ref()
                .map(|inc| inc.point.objective.to_f64_lossy()),
        };
        for p in &self.paused_tasks {
            frontier.insert(
                p.node.tree.depth,
                estimate::bound_value(p.node.bound.lower.as_ref()),
            );
        }

        frontier
    }

    /// Closes the tree at a proof (optimality or infeasibility) at `cumulative_sub_ticks`: the
    /// proof prunes every node still open by bound, so all open weight counts as closed.
    pub(crate) fn close_tree_by_proof(
        &mut self,
        cumulative_sub_ticks: u64,
    ) -> estimate::TreeProgress {
        let frontier = self.open_frontier();
        self.tree_estimate
            .close_by_proof(self.generation, cumulative_sub_ticks, &frontier)
    }
}

/// Inserts a distinct entry into a canonically ordered incumbent pool without an arbitrary count cliff.
pub(crate) fn push_distinct_incumbent_entry<T>(
    pool: &mut Vec<T>,
    item: T,
    same_values: impl Fn(&T, &T) -> bool,
    cmp_items: impl Fn(&T, &T) -> std::cmp::Ordering,
) -> bool {
    if pool.iter().any(|existing| same_values(existing, &item)) {
        return false;
    }

    pool.push(item);
    pool.sort_by(cmp_items);

    true
}

/// Inserts a distinct kernel-space primal candidate into the canonically sorted coordinator pool.
pub(crate) fn push_incumbent_kernel_pool(
    pool: &mut Vec<Arc<heur::PrimalCandidate>>,
    cand: heur::PrimalCandidate,
) -> bool {
    push_distinct_incumbent_entry(
        pool,
        Arc::new(cand),
        |existing, item| existing.values == item.values,
        |a, b| {
            a.objective.cmp(&b.objective).then_with(|| {
                a.rule
                    .map(heur::RuleFamily::index)
                    .cmp(&b.rule.map(heur::RuleFamily::index))
            })
        },
    )
}

/// Initialization arguments constructing [`CoordinatorState`] cleanly.
pub(crate) struct CoordinatorInit {
    pub(crate) mip_policy: policy::MipPolicy,
    pub(crate) frontier: store::FrontierQueue,
    pub(crate) cut_pool: pool::CutPool,
    pub(crate) fixings: reduced_costs::GlobalFixingTable,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) incumbent_kernel_pool: Vec<heur::PrimalCandidate>,
    pub(crate) best_dual_bound: Option<number::Rational>,
    pub(crate) held_limits: Vec<number::Rational>,
    pub(crate) root_primals: Option<Vec<f64>>,
}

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

/// Records the worker clock work of `res` that no phase window covered as
/// [`metrics::Phase::NodeOverhead`].
fn record_node_overhead(global_metrics: &mut metrics::Metrics, res: &node_tasks::WorkerTaskResult) {
    let residual = res
        .clock_delta
        .sub_ticks()
        .saturating_sub(res.epoch_delta.metrics.total_phase_sub_ticks());
    global_metrics.record_phase(metrics::Phase::NodeOverhead, residual);
}

/// Commits all worker deltas from a completed barrier epoch strictly in canonical `WorkerId` order,
/// conserving `GlobalLowerBound`, advancing `GlobalClock`, syncing learned clauses/cuts, and
/// stitching VIPR proof fragments (`#[cfg(feature = "vipr")]`).
pub(crate) fn commit_barrier_epoch(
    coord: &mut CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    mut results: Vec<node_tasks::WorkerTaskResult>,
    targets: CommitTargets<'_>,
) -> Result<CommitSummary, search::SearchError> {
    results.sort_by_key(|r| r.worker_id);

    let prev_inc_obj = coord
        .incumbent
        .as_ref()
        .map(|inc| inc.point.objective.clone());
    let prev_lb = coord.best_dual_bound.clone();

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
    coord.tree_estimate.begin_barrier(
        coord.generation,
        targets.global_clock.cumulative_sub_ticks(),
        estimate::bound_value(prev_lb.as_ref()),
    );
    #[cfg(debug_assertions)]
    let unattributed_before = targets
        .global_clock
        .cumulative_sub_ticks()
        .checked_sub(targets.global_metrics.total_phase_sub_ticks());
    for res in results {
        record_node_overhead(targets.global_metrics, &res);
        coord.tree_estimate.merge_barrier_delta(res.tree_delta);
        coord.leaf_closure_proof = coord.leaf_closure_proof.combine(res.leaf_closure_proof);
        clk_deltas.push(res.clock_delta);
        targets.global_metrics.merge_delta(&res.epoch_delta.metrics);
        let rens_ran = res.heur_delta.events.iter().any(|ev| {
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
        if !res.heur_delta.is_empty() {
            targets.heur_scheduler.merge_delta(&res.heur_delta);
            epoch_heur_delta.merge(&res.heur_delta);
        }

        if let Some(primals) = res.last_primals {
            coord.last_primals = Some(Arc::new(primals));
        }
        if let Some(snap) = res.frac_snapshot
            && node_tasks::is_better_frac_snapshot(&snap, best_epoch_snap.as_ref())
        {
            best_epoch_snap = Some(snap);
        }

        // Merge verified incumbent candidates deterministically.
        for cand in res.candidates {
            if let Some(crushed) = crush_incumbent_for_pool(ctx, &cand)
                && push_incumbent_kernel_pool(&mut coord.incumbent_kernel_pool, crushed)
            {
                coord.incumbent_rev = coord.incumbent_rev.saturating_add(1);
            }
            let better = coord.incumbent.as_ref().is_none_or(|old| {
                cand.point.objective < old.point.objective
                    || (ctx.objective.position == problem::objective::Position::Earlier
                        && cand.point.objective == old.point.objective
                        && cand.rank_objectives < old.rank_objectives)
            });
            if better {
                coord.solutions_found = coord.solutions_found.saturating_add(1);
                targets
                    .observer
                    .on_event(&search::SearchEvent::IncumbentAccepted {
                        level: ctx.objective.active_level,
                        objective: cand.point.objective.clone(),
                        source: cand.point.source,
                        cumulative_sub_ticks: epoch_end_sub_ticks,
                    });
                coord.incumbent_rev = coord.incumbent_rev.saturating_add(1);
                search::adopt_incumbent(&mut coord.incumbent, cand);
                coord.frontier.set_incumbent_present(policy::Switch::On);
            }
        }

        for mut child in res.spawned {
            if child.id.sequence() == 0 && child.id.epoch() == 0 {
                child.id = coord.node_allocator.next_id();
            }
            coord.frontier.push(child);
        }

        if let Some(paused) = res.paused_task {
            coord.paused_tasks.push(paused);
        }

        if !res.epoch_delta.learned_clauses.is_empty() {
            learned_clauses_batch.extend(res.epoch_delta.learned_clauses);
        }
        if !res.epoch_delta.global_fixings.is_empty() {
            let _ = coord
                .global_fixings
                .merge_fixings(&res.epoch_delta.global_fixings);
            coord.global_fixings_rev = coord.global_fixings_rev.saturating_add(1);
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
        coord.pseudocosts.merge_from(ps_delta);

        if !res.separated_cuts.is_empty() {
            separated_cuts_batch.extend(res.separated_cuts);
        }

        #[cfg(feature = "vipr")]
        if let Some(f) = res.vipr_fragment {
            fragments.push(f);
        }
    }

    if rens_ran_in_epoch {
        coord.last_rens_frac_snapshot_rev = coord.last_frac_snapshot_rev;
    }
    if let Some(snap) = best_epoch_snap {
        coord.last_frac_snapshot = Some(Arc::new(snap));
        coord.last_frac_snapshot_rev = coord.last_frac_snapshot_rev.saturating_add(1);
    }
    coord.pseudocosts.cooldown_steps = coord.pseudocosts.cooldown_steps.max(max_cooldown_steps);
    if epoch_sb_improved > 0 || epoch_sb_zero_gain > 0 {
        if epoch_sb_improved >= epoch_sb_zero_gain {
            coord
                .pseudocosts
                .sb_rounds
                .push(branch::SbRoundOutcome::ImprovedBoundOrCutoff);
        } else {
            coord
                .pseudocosts
                .sb_rounds
                .push(branch::SbRoundOutcome::ZeroGain);
        }
    }
    if !coord.pseudocosts.observations.is_empty()
        || !coord.pseudocosts.sb_rounds.is_empty()
        || coord.pseudocosts.cooldown_steps > 0
        || !coord.pseudocosts.conflict_bumps.is_empty()
        || !coord.pseudocosts.inference_bumps.is_empty()
    {
        coord.pseudocosts.flush_into(
            Arc::make_mut(&mut coord.pseudocost_table),
            mip_policy.branch.scoring,
            mip_policy.branch.sb_backoff,
        );
    }
    if ps_updated {
        let prev_rev = coord.pseudocost_rev;
        coord.pseudocost_rev = coord.pseudocost_rev.saturating_add(1);
        coord.pseudocost_last_writer = single_worker_id.map(|w| (w, prev_rev));
    }

    targets.global_clock.merge_deltas(clk_deltas);

    if !learned_clauses_batch.is_empty() {
        let mut dummy_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        learn::ConflictAnalyzer::apply_epoch_clauses(
            Arc::make_mut(&mut coord.conflict_store),
            &learned_clauses_batch,
            ctx.objective.active_level,
            None,
            &mut dummy_clk,
        );
        let prev_rev = coord.clauses_rev;
        coord.clauses_rev = coord.clauses_rev.saturating_add(1);
        coord.clauses_last_writer = single_worker_id.map(|w| (w, prev_rev));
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
        let pool_mut = Arc::make_mut(&mut coord.cut_pool);
        let mut inserted_any = false;
        for c in separated_cuts_batch {
            if single_worker_id.is_none()
                && !crate::search::root_tasks::accept_nonbin_cut(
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
            let max_age = mip_policy.cuts.stagnation_rounds.get().saturating_mul(4);
            let _purged = pool_mut.age_and_purge(max_age, |_| true);
            let excess = pool_mut
                .len()
                .saturating_sub(mip_policy.cuts.pool_capacity.get() as usize);
            let _trimmed = pool_mut.purge_oldest(excess);
            let prev_rev = coord.pool_rev;
            coord.pool_rev = coord.pool_rev.saturating_add(1);
            coord.pool_last_writer = single_worker_id.map(|w| (w, prev_rev));
        }
    }

    let strict_eq_cutoff = ctx.objective.position == milp_core::problem::objective::Position::Last
        && ctx.problems.problem.tie().entries().is_empty();
    if let Some(ref inc) = coord.incumbent {
        let open_before = coord.frontier.open_weight();
        let pruned = coord
            .frontier
            .prune_dominated(&inc.point.objective, strict_eq_cutoff);
        let mut pruned_weight = open_before.saturating_sub(coord.frontier.open_weight());
        let mut pruned_count = pruned;
        let mut kept_paused = Vec::with_capacity(coord.paused_tasks.len());
        for p in coord.paused_tasks.drain(..) {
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
        coord.paused_tasks = kept_paused;
        let mut fathomed = estimate::TreeDelta::default();
        fathomed.record_pruned(pruned_weight, pruned_count);
        coord.tree_estimate.merge_barrier_delta(fathomed);
    }
    let frontier = coord.open_frontier();
    let progress = coord
        .tree_estimate
        .end_barrier(targets.global_clock.cumulative_sub_ticks(), &frontier);
    targets.global_metrics.record_tree_progress(progress);

    let mut candidate_lb = coord.frontier.min_dual_bound();
    if coord.frontier.is_empty()
        && coord.paused_tasks.is_empty()
        && !coord.has_unproved_leaf_closure()
        && let Some(ref inc) = coord.incumbent
    {
        candidate_lb = Some(inc.point.objective.clone());
    }
    if let Some(next_lb) = candidate_lb
        && coord
            .best_dual_bound
            .as_ref()
            .is_none_or(|old| next_lb > *old)
    {
        coord.best_dual_bound = Some(next_lb);
    }

    #[cfg(feature = "vipr")]
    let vipr_budget_capped =
        super::vipr_bridge::stitch_epoch_fragments(targets.vipr_rec, fragments)?;

    coord.epoch_index = coord.epoch_index.saturating_add(1);

    targets
        .observer
        .on_event(&search::SearchEvent::EpochCommitted {
            level: ctx.objective.active_level,
            epoch: coord.epoch_index,
            nodes_explored: targets.global_metrics.nodes_processed(),
            best_dual_bound: coord.best_dual_bound.clone(),
            cumulative_sub_ticks: targets.global_clock.cumulative_sub_ticks(),
            tree_progress: progress,
        });

    let new_inc_obj = coord
        .incumbent
        .as_ref()
        .map(|inc| inc.point.objective.clone());
    let incumbent_improved = new_inc_obj != prev_inc_obj;
    let dual_bound_improved = coord.best_dual_bound != prev_lb;

    Ok(CommitSummary {
        incumbent_improved,
        dual_bound_improved,
        heur_delta: epoch_heur_delta,
        #[cfg(feature = "vipr")]
        vipr_budget_capped,
    })
}

pub(crate) fn crush_incumbent_for_pool(
    ctx: &state::LevelContext,
    inc: &search::IncumbentRecord,
) -> Option<heur::PrimalCandidate> {
    let values = ctx
        .problems
        .postsolve
        .crush_rational(&inc.point.values)
        .ok()?;
    let objective = verify::evaluate_level_objective_exact(
        &ctx.problems.kernel_model,
        ctx.objective.active_slot,
        &values,
    );

    Some(heur::PrimalCandidate {
        values,
        objective,
        source: inc.point.source,
        rule: inc.point.rule,
    })
}

/// Enforces the strict anytime invariant: NEVER report `FeasibleStopped` without an incumbent.
pub(crate) fn strict_anytime_stop_status(
    incumbent: Option<&search::IncumbentRecord>,
    reason: clock::StopReason,
) -> search::SolveStatus {
    if incumbent.is_some() {
        search::SolveStatus::FeasibleStopped { reason }
    } else {
        search::SolveStatus::UnsettledStopped { reason }
    }
}

/// Announces `inc` as the newly accepted incumbent of `level` at `cumulative_sub_ticks`.
pub(crate) fn announce_incumbent(
    observer: &mut dyn search::SearchObserver,
    level: problem::objective::LevelId,
    inc: &search::IncumbentRecord,
    cumulative_sub_ticks: u64,
) {
    observer.on_event(&search::SearchEvent::IncumbentAccepted {
        level,
        objective: inc.point.objective.clone(),
        source: inc.point.source,
        cumulative_sub_ticks,
    });
}

/// Merges two optional incumbents, retaining the strictly smaller active objective.
pub(crate) fn merge_inc(
    a: Option<search::IncumbentRecord>,
    b: Option<search::IncumbentRecord>,
) -> Option<search::IncumbentRecord> {
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(x),
        (Some(x), Some(y)) => {
            if y.point.objective < x.point.objective {
                Some(y.succeeding(Some(&x)))
            } else {
                Some(x.succeeding(Some(&y)))
            }
        }
    }
}

/// Bundled context invoking [`maybe_run_polish`].
pub(crate) struct PolishCallContext<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) current_incumbent: Option<search::IncumbentRecord>,
    pub(crate) held_limits: &'a [number::Rational],
    pub(crate) best_dual: Option<&'a number::Rational>,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) solutions_found: u32,
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) heur_scheduler: &'a mut scheduler::HeurScheduler,
    pub(crate) heur_delta: &'a mut scheduler::SchedulerDelta,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Executes end-of-search LNS/interval polishing if configured triggers fired cleanly.
pub(crate) fn maybe_run_polish(call: PolishCallContext<'_>) -> Option<search::IncumbentRecord> {
    let ep = &call.mip_policy.search.epoch;
    let inc = call.current_incumbent.as_ref()?;
    if cert_policy::CertificationPolicy::from_policy(call.mip_policy.cert).is_vipr()
        || ep.polish_mode == policy::PolishMode::Off
        || search::check_budget(call.mip_policy, call.global_clock, call.cancel)
            != clock::CheckOutcome::Continue
    {
        return call.current_incumbent;
    }

    let trigger_hit = match ep.polish_mode {
        policy::PolishMode::Off => false,
        policy::PolishMode::On => true,
        policy::PolishMode::Auto => {
            let sol_hit = ep
                .polish_after_solutions
                .is_some_and(|n| call.solutions_found >= n.get());
            let node_hit = ep
                .polish_after_nodes
                .is_some_and(|n| call.global_metrics.nodes_processed() >= u64::from(n.get()));
            let work_hit = ep
                .polish_after_work
                .is_some_and(|b| call.global_clock.level_sub_ticks() >= b.sub_ticks());
            let gap_hit = ep.polish_rel_gap_per_mille.is_some_and(|thr| {
                call.best_dual.is_some_and(|lb| {
                    let inc_f = inc.point.objective.to_f64_lossy();
                    let lb_f = lb.to_f64_lossy();
                    let denom = inc_f.abs().max(lb_f.abs()).max(1.0);
                    let gap_pm = (((inc_f - lb_f).max(0.0) / denom) * 1_000.0) as u32;
                    gap_pm <= thr.get()
                })
            });
            let any_configured = ep.polish_after_solutions.is_some()
                || ep.polish_after_nodes.is_some()
                || ep.polish_after_work.is_some()
                || ep.polish_rel_gap_per_mille.is_some();
            if any_configured {
                sol_hit || node_hit || work_hit || gap_hit
            } else {
                false
            }
        }
        _ => false,
    };
    if !trigger_hit {
        return call.current_incumbent;
    }

    let base_budget = ep.polish_budget.sub_ticks().max(1);
    // The remaining global work is a stop frame only; polish plans against its own budget.
    let global_rem = search::remaining_work_sub_ticks(call.mip_policy, call.global_clock);
    if global_rem == Some(0) {
        return call.current_incumbent;
    }
    let inc_obj = inc.point.objective.clone();
    let inc_rank = inc.rank_objectives.clone();
    let inc_vals = inc.point.values.clone();
    call.observer.on_event(&search::SearchEvent::StageEntered {
        stage: search::DriverStage::Polish,
        level: call.ctx.objective.active_level,
    });
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        call.mip_policy.execution.family_weights(),
    );
    let t0 = clk.spent_sub_ticks();

    let red_seed: Option<Vec<number::Rational>> =
        if inc_vals.len() == call.ctx.problems.kernel_model.num_cols() {
            Some(inc_vals)
        } else {
            let pts: Option<Vec<i64>> = inc_vals
                .iter()
                .map(|r| r.as_i128().and_then(|v| i64::try_from(v).ok()))
                .collect();
            pts.and_then(|p| {
                call.ctx
                    .problems
                    .postsolve
                    .crush(&space::Point::new(p))
                    .ok()
                    .map(|cr| {
                        cr.values()
                            .iter()
                            .map(|&v| number::Rational::from(v))
                            .collect()
                    })
            })
        };

    let pool = heur_pool::CandidatePool::new(4);
    let mut frame = clk.push_bounded_frame_sub_ticks(base_budget, global_rem);
    let polish_res = polish::run_polish(
        &call.ctx.problems.kernel_model,
        polish::PolishRequest {
            pool: &pool,
            incumbent: red_seed.as_deref(),
            heur_policy: &call.mip_policy.heur,
            lp_policy: &call.mip_policy.lp_bridge,
            cfg: polish::PolishConfig {
                mode: ep.polish_mode,
                ..polish::PolishConfig::default()
            },
            sub_presolver: Some(&crate::search::sub_presolve::PresolveAdapter),
            sub_solver: Some(&crate::search::sub_solve::SUB_SOLVER),
        },
        call.cancel,
        frame.clock_mut(),
    );
    let _ = frame.finish();
    let spent = clk.spent_sub_ticks().saturating_sub(t0);
    let cd = clk.take_delta();
    call.global_clock.merge_deltas([cd]);
    call.global_metrics
        .record_phase(metrics::Phase::SubMip, spent);
    call.global_metrics.record_heur_lp(spent);

    let mut current = call.current_incumbent;
    let mut outcome = scheduler::IncumbentOutcome::NoImprovement;
    let mut record_polish = |rule: Option<heur::RuleFamily>,
                             out_state: scheduler::IncumbentOutcome| {
        call.heur_scheduler.record_rule_outcome(
            heur::ExecutionStage::Polish,
            rule,
            out_state,
            0.0,
            spent,
            0,
        );
        call.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Polish,
            rule,
            out_state,
            0.0,
            spent,
            0,
        );
    };
    if let Ok(Some(cand)) = polish_res {
        let Ok(orig_rats) = call.ctx.problems.postsolve.uncrush_rational(&cand.values) else {
            record_polish(cand.rule, scheduler::IncumbentOutcome::NoImprovement);
            return current;
        };
        let eval_req = candidate::EvalRequest {
            ctx: call.ctx,
            lp_policy: &call.mip_policy.lp_bridge,
            incumbent_bound: Some(&inc_obj),
            incumbent_rank: None,
            held_limits: call.held_limits,
            cutoff_rule: node_tasks::cutoff_rule_for_ctx(call.ctx),
            source: space::lazy::Source::Heuristic,
        };
        let eval_res = candidate::CandidateEvaluator::evaluate(
            eval_req,
            candidate::CandidatePoint::OriginalRational(orig_rats),
            call.cancel.map(clock::CancelToken::as_atomic),
            &mut clk,
        );
        if let Some(inc_state) = eval_res.incumbent
            && let Some(new_inc) = node_tasks::incumbent_from_eval_candidate(
                call.ctx,
                &inc_state.candidate,
                heur::CandidateSource::Polish,
                cand.rule,
                call.global_metrics.nodes_processed(),
                call.global_clock.level_sub_ticks(),
                search::Discovery::new(
                    heur::ExecutionStage::Polish,
                    metrics::Phase::SubMip,
                    call.global_clock.cumulative_sub_ticks(),
                ),
            )
            && (new_inc.point.objective < inc_obj
                || (call.ctx.objective.position == problem::objective::Position::Earlier
                    && new_inc.point.objective == inc_obj
                    && new_inc.rank_objectives < inc_rank))
        {
            call.observer
                .on_event(&search::SearchEvent::IncumbentAccepted {
                    level: call.ctx.objective.active_level,
                    objective: new_inc.point.objective.clone(),
                    source: new_inc.point.source,
                    cumulative_sub_ticks: call.global_clock.cumulative_sub_ticks(),
                });
            search::adopt_incumbent(&mut current, new_inc);
            outcome = scheduler::IncumbentOutcome::FoundIncumbent;
        }
        record_polish(cand.rule, outcome);
    } else {
        record_polish(None, scheduler::IncumbentOutcome::NoImprovement);
    }

    current
}

/// Carried incumbent and caller warm starts offered to [`verify_carried_or_warm_incumbent`].
pub(crate) struct StartOffers<'a> {
    /// Incumbent carried from an earlier pass, restart, or level, if any.
    pub(crate) carried: Option<search::IncumbentRecord>,
    /// Caller-supplied warm-start points in original column order.
    pub(crate) warm_starts: &'a [Vec<number::Rational>],
    /// Attribution stamp for warm starts verified now (telemetry only).
    pub(crate) discovery: search::Discovery,
}

/// Verifies carried incumbents and warm starts strictly against original problem and holds.
///
/// A re-verified carried point keeps the attribution of the record it was carried from.
pub(crate) fn verify_carried_or_warm_incumbent(
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    offers: StartOffers<'_>,
    exact_held: &[number::Rational],
    cancel: Option<&clock::CancelToken>,
    clk: &mut clock::DetClock,
) -> Option<search::IncumbentRecord> {
    let mut best: Option<search::IncumbentRecord> = None;
    let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
    let mut offer_rat = |pts: &[number::Rational],
                         src_tag: space::lazy::Source,
                         prior: Option<&search::IncumbentRecord>| {
        if pts.len() != ctx.problems.original_problem.columns().len() {
            return;
        }
        let req = candidate::EvalRequest {
            ctx,
            lp_policy: &mip_policy.lp_bridge,
            incumbent_bound: best.as_ref().map(|b| &b.point.objective),
            incumbent_rank: None,
            held_limits: exact_held,
            cutoff_rule: node_tasks::cutoff_rule_for_ctx(ctx),
            source: src_tag,
        };
        let res = candidate::CandidateEvaluator::evaluate(
            req,
            candidate::CandidatePoint::OriginalRational(pts.to_vec()),
            cancel_flag,
            clk,
        );
        if let Some(inc_state) = res.incumbent
            && let Some(rec) = node_tasks::incumbent_from_eval_candidate(
                ctx,
                &inc_state.candidate,
                heur::CandidateSource::PreLpTrivial,
                None,
                0,
                0,
                offers.discovery,
            )
            && best.as_ref().is_none_or(|b| {
                rec.point.objective < b.point.objective
                    || (ctx.objective.position == problem::objective::Position::Earlier
                        && rec.point.objective == b.point.objective
                        && rec.rank_objectives < b.rank_objectives)
            })
        {
            let rec = match prior {
                Some(p) => rec.with_attribution_of(p),
                None => rec,
            };
            search::adopt_incumbent(&mut best, rec);
        }
    };

    if let Some(prev) = offers.carried.as_ref() {
        offer_rat(&prev.point.values, space::lazy::Source::Start, Some(prev));
    }
    for ws in offers.warm_starts {
        offer_rat(ws, space::lazy::Source::Start, None);
    }

    best
}

/// Constructs an exact [`proof::Optimality`] witness for a verified integral incumbent.
pub(crate) fn build_opt_witness(
    orig_prob: &problem::Problem,
    inc: &search::IncumbentRecord,
    active_level: problem::objective::LevelId,
) -> Option<proof::Optimality> {
    let lvls =
        check::check_problem(orig_prob, &inc.point.values, check::CheckMode::Integral).ok()?;
    let mut pt_vals = Vec::with_capacity(orig_prob.columns().len());
    for q in &inc.point.values {
        let i = q.as_i128().and_then(|v| i64::try_from(v).ok())?;
        pt_vals.push(i);
    }
    let rank_vals: Vec<problem::value::Value> = lvls
        .iter()
        .filter_map(|v| v.as_i128().and_then(|n| problem::value::Value::ratio(n, 1)))
        .collect();
    if rank_vals.len() != lvls.len() {
        return None;
    }

    Some(proof::Optimality::new(
        space::Point::new(pt_vals),
        space::Rank::new(rank_vals, Vec::new()),
        active_level,
    ))
}

/// Deduces exact global reduced-cost fixings from saved root reduced costs whenever the incumbent
/// improves, merging any strictly tighter bounds into [`CoordinatorState::global_fixings`].
pub(crate) fn apply_incumbent_reduced_cost_fixings(
    coord: &mut CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    root_reduced_costs: Option<&reduced_costs::SafeReducedCostTable>,
) -> usize {
    if cert_policy::CertificationPolicy::from_policy(mip_policy.cert).is_vipr() {
        return 0;
    }
    let (Some(inc), Some(rc_table)) = (&coord.incumbent, root_reduced_costs) else {
        return 0;
    };
    let validity = rc_table.validity();
    let Some(cutoff_val) = validity.join(ctx.objective.cutoff_validity()) else {
        return 0;
    };
    if cutoff_val.region() != space::validity::Region::Global
        || !cutoff_val.reach().holds_at(ctx.objective.active_level)
    {
        return 0;
    }

    let raw_fixings = rc_table.exact_optimal_face_fixings(&inc.point.objective);
    if raw_fixings.is_empty() {
        return 0;
    }

    let incoming: Vec<reduced_costs::GlobalFixing> = raw_fixings
        .into_iter()
        .map(|(col, side, val)| reduced_costs::GlobalFixing::new(col, side, val, cutoff_val))
        .collect();

    let merged = coord.global_fixings.merge_fixings(&incoming);
    coord.global_fixings_rev = coord.global_fixings_rev.saturating_add(1);

    merged
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, problem, space};
    use milp_cuts::cuts::pool;
    use milp_exact::{number, value};
    use milp_heur::heur::{self, scheduler};
    use milp_model::lp_bridge::verify;
    use milp_model::policy;

    use crate::branch::{reduced_costs, state, store};
    use crate::search;

    #[test]
    fn incumbent_improvement_triggers_exact_global_reduced_cost_fixings() {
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
            vec![(x0, 2), (x1, 10)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        // Root LP bound = 2, nonbasic x1 at lower bound 0 has exact |rc| = 8.
        let raw_rc = verify::RawReducedCostBundle {
            lp_bound: value::Value::from_i128(2),
            entries: vec![verify::RawReducedCost {
                column: x1,
                anchor_side: domain::Side::Lower,
                session_lower: 0,
                session_upper: 1,
                abs_rc: verify::ReducedCostMagnitude::from_rational(number::Rational::from(8_i64)),
            }],
        };
        let rc_table = reduced_costs::SafeReducedCostTable::from_root_outcome(
            ctx.objective.active_level,
            prob.validity(),
            0,
            &ctx.problems.problem,
            &raw_rc,
            &[],
        )
        .expect("rc table");

        // Loose incumbent (obj = 12, gap = 10 >= 8) cannot fix x1 yet.
        let mut coord = super::CoordinatorState::new(super::CoordinatorInit {
            mip_policy: mip,
            frontier: store::FrontierQueue::new(mip.branch.node_selection),
            cut_pool: pool::CutPool::with_capacity(4),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: Some(search::IncumbentRecord::for_test(
                heur::PrimalCandidate {
                    values: vec![number::Rational::from(1_i64), number::Rational::from(1_i64)],
                    objective: number::Rational::from(12_i64),
                    source: heur::CandidateSource::Rounding,
                    rule: None,
                },
                vec![number::Rational::from(12_i64)],
            )),
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::from(2_i64)),
            held_limits: Vec::new(),
            root_primals: None,
        });
        assert_eq!(
            super::apply_incumbent_reduced_cost_fixings(&mut coord, &ctx, &mip, Some(&rc_table)),
            0
        );

        // Improved incumbent (obj = 9, gap = 7 < 8) fixes x1 <= 0 globally.
        coord.incumbent = Some(search::IncumbentRecord::for_test(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64), number::Rational::from(0_i64)],
                objective: number::Rational::from(9_i64),
                source: heur::CandidateSource::Rins,
                rule: None,
            },
            vec![number::Rational::from(9_i64)],
        ));
        let added =
            super::apply_incumbent_reduced_cost_fixings(&mut coord, &ctx, &mip, Some(&rc_table));
        assert_eq!(added, 1);
        assert!(
            coord
                .global_fixings
                .active_slice(ctx.objective.active_level, None)
                .iter()
                .any(|f| {
                    f.column == x1
                        && f.side == domain::Side::Upper
                        && f.value == 0
                        && f.validity.reach()
                            == milp_core::space::validity::Reach::Level(ctx.objective.active_level)
                })
        );
    }

    #[test]
    fn crush_incumbent_for_pool_evaluates_reduced_space_objective_without_original_offset() {
        let mut orig_b = problem::builder::Builder::new();
        let ox0 = orig_b.add_binary().expect("ox0");
        let ox1 = orig_b.add_binary().expect("ox1");
        orig_b
            .add_linear_domain(
                vec![(ox1, 1)],
                domain::Range::Equal(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("fix_ox1");
        orig_b
            .add_linear_domain(
                vec![(ox0, 1), (ox1, 1)],
                domain::Range::AtLeast(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("row");
        orig_b
            .add_level(
                problem::objective::Sense::Minimize,
                vec![(ox0, 5), (ox1, 100)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
        let orig_prob = Arc::new(orig_b.build().expect("orig"));
        let mip = policy::MipPolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
        let (pre_out, _) = crate::search::restart::run_bounded_presolve(
            &orig_prob,
            mip.presolve,
            space::Acceptance::Every,
            &mip,
            &milp_model::ablation::AblationOverrides::default(),
            (&mut gclk, &mut clk),
            None,
        )
        .expect("presolve ok");
        let ctx = match pre_out {
            milp_presolve::presolve::record::Outcome::Reduced(red) => {
                crate::search::restart::build_level_ctx(
                    Arc::new(red.problem),
                    orig_prob,
                    red.postsolve,
                    red.structure,
                    0,
                )
                .expect("ctx")
            }
            other => panic!("expected Reduced presolve outcome, got {other:?}"),
        };
        let inc = search::IncumbentRecord::for_test(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64), number::Rational::from(1_i64)],
                objective: number::Rational::from(105_i64),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::from(105_i64)],
        );
        let crushed = super::crush_incumbent_for_pool(&ctx, &inc).expect("crushed");
        let expected_reduced = milp_heur::heur::verify::evaluate_level_objective_exact(
            &ctx.problems.kernel_model,
            0,
            &crushed.values,
        );
        assert_eq!(crushed.objective, expected_reduced);
        assert_ne!(
            crushed.objective, inc.point.objective,
            "reduced-space objective must reflect presolve offset/scaling rather than copying original objective"
        );
    }

    #[test]
    fn commit_merges_sb_cooldown_with_max_and_majority_and_tracks_tree_rens() {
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
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mut mip = policy::MipPolicy::default();
        mip.branch.sb_backoff.enabled = policy::Switch::On;
        mip.branch.sb_backoff.zero_gain_trigger_rounds = policy::PositiveCount::const_new(2);
        mip.branch.sb_backoff.base_cooldown_nodes = policy::PositiveCount::const_new(4);

        let mut coord = super::CoordinatorState::new(super::CoordinatorInit {
            mip_policy: mip,
            frontier: store::FrontierQueue::new(mip.branch.node_selection),
            cut_pool: pool::CutPool::with_capacity(4),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: None,
            held_limits: Vec::new(),
            root_primals: None,
        });
        let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
        let mut metrics = milp_model::kernel::metrics::Metrics::new();
        let mut heur_scheduler = scheduler::HeurScheduler::default();
        let mut obs = search::NullObserver;

        let make_worker = |wid: u16,
                           sb_round: Option<crate::branch::SbRoundOutcome>,
                           cooldown_steps: u32,
                           rens_run: bool| {
            let mut ep_delta = crate::branch::worker::WorkerEpochDelta::default();
            if let Some(round) = sb_round {
                ep_delta.pseudocosts.sb_rounds.push(round);
            }
            ep_delta.pseudocosts.cooldown_steps = cooldown_steps;
            let mut wd = scheduler::SchedulerDelta::new();
            if rens_run {
                wd.record_rule_outcome(
                    heur::ExecutionStage::Tree,
                    Some(heur::RuleFamily::Rens),
                    scheduler::IncumbentOutcome::NoImprovement,
                    0.0,
                    1_024,
                    0,
                );
            }
            super::node_tasks::WorkerTaskResult {
                worker_id: clock::WorkerId::new(wid),
                epoch_delta: ep_delta,
                spawned: Vec::new(),
                paused_task: None,
                candidates: Vec::new(),
                separated_cuts: Vec::new(),
                heur_delta: wd,
                tree_delta: super::estimate::TreeDelta::default(),
                leaf_closure_proof: super::super::branch::eval::LeafClosureProof::Proven,
                last_primals: None,
                frac_snapshot: None,
                clock_delta: clock::ClockDelta::zero(clock::WorkerId::new(wid)),
                #[cfg(feature = "vipr")]
                vipr_fragment: None,
            }
        };

        // Epoch 1: 3 workers report ZeroGain and 1 worker reports ImprovedBoundOrCutoff -> ZeroGain wins.
        let r1 = vec![
            make_worker(0, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(1, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(2, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(
                3,
                Some(crate::branch::SbRoundOutcome::ImprovedBoundOrCutoff),
                0,
                true,
            ),
        ];
        super::commit_barrier_epoch(
            &mut coord,
            &ctx,
            &mip,
            r1,
            super::CommitTargets {
                global_clock: &mut gclk,
                global_metrics: &mut metrics,
                heur_scheduler: &mut heur_scheduler,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
                observer: &mut obs,
            },
        )
        .expect("commit1");
        assert_eq!(heur_scheduler.account(heur::RuleFamily::Rens).calls, 1);
        assert_eq!(
            coord.last_rens_frac_snapshot_rev,
            coord.last_frac_snapshot_rev
        );
        assert!(!coord.pseudocost_table.in_cooldown());

        // Epoch 2: 3 ZeroGain + 1 ImprovedBoundOrCutoff reaches trigger=2 -> enters cooldown (4 nodes).
        let r2 = vec![
            make_worker(0, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(1, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(2, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(
                3,
                Some(crate::branch::SbRoundOutcome::ImprovedBoundOrCutoff),
                0,
                false,
            ),
        ];
        super::commit_barrier_epoch(
            &mut coord,
            &ctx,
            &mip,
            r2,
            super::CommitTargets {
                global_clock: &mut gclk,
                global_metrics: &mut metrics,
                heur_scheduler: &mut heur_scheduler,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
                observer: &mut obs,
            },
        )
        .expect("commit2");
        assert!(coord.pseudocost_table.in_cooldown());

        // Epoch 3: 4 workers each step 1 node during cooldown -> cooldown steps by max (1), not sum (4).
        let r3 = vec![
            make_worker(0, None, 1, false),
            make_worker(1, None, 1, false),
            make_worker(2, None, 1, false),
            make_worker(3, None, 1, false),
        ];
        super::commit_barrier_epoch(
            &mut coord,
            &ctx,
            &mip,
            r3,
            super::CommitTargets {
                global_clock: &mut gclk,
                global_metrics: &mut metrics,
                heur_scheduler: &mut heur_scheduler,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
                observer: &mut obs,
            },
        )
        .expect("commit3");
        assert!(
            coord.pseudocost_table.in_cooldown(),
            "cooldown of 4 must remain active after 1 parallel epoch (max=1, not sum=4)"
        );

        // Epoch 4: 2 ImprovedBoundOrCutoff vs 2 ZeroGain -> improved >= zero_gain resets cooldown.
        let r4 = vec![
            make_worker(
                0,
                Some(crate::branch::SbRoundOutcome::ImprovedBoundOrCutoff),
                0,
                false,
            ),
            make_worker(
                1,
                Some(crate::branch::SbRoundOutcome::ImprovedBoundOrCutoff),
                0,
                false,
            ),
            make_worker(2, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(3, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
        ];
        super::commit_barrier_epoch(
            &mut coord,
            &ctx,
            &mip,
            r4,
            super::CommitTargets {
                global_clock: &mut gclk,
                global_metrics: &mut metrics,
                heur_scheduler: &mut heur_scheduler,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
                observer: &mut obs,
            },
        )
        .expect("commit4");
        assert!(
            !coord.pseudocost_table.in_cooldown(),
            "improved >= zero_gain must clear SB cooldown"
        );
    }

    #[test]
    fn a_proof_closes_open_frontier_weight_across_frontier_sizes() {
        use milp_model::kernel::estimate;

        for n in [1_u64, 4, 32] {
            let mip = policy::MipPolicy::default();
            let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
            // Open nodes at depths 1..=n: half the tree's weight and less stay open.
            for i in 0..n {
                let mut node = store::StoredNode::root(space::node::NodeId::new(0, i + 1), 0);
                node.tree.depth = u32::try_from(i + 1).unwrap_or(u32::MAX);
                node.bound.lower = Some(number::Rational::from(5_i64));
                frontier.push(node);
            }
            let mut coord = super::CoordinatorState::new(super::CoordinatorInit {
                mip_policy: mip,
                frontier,
                cut_pool: pool::CutPool::with_capacity(4),
                fixings: reduced_costs::GlobalFixingTable::new(),
                incumbent: None,
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: Some(number::Rational::from(5_i64)),
                held_limits: Vec::new(),
                root_primals: None,
            });
            // One barrier settled the rest of the root's weight.
            let open = coord.open_frontier();
            coord.tree_estimate.begin_barrier(0, 0, Some(5.0));
            let mut settled = estimate::TreeDelta::default();
            settled.record_pruned(estimate::node_weight(0) - open.weight, 1);
            coord.tree_estimate.merge_barrier_delta(settled);
            let before = coord.tree_estimate.end_barrier(10, &open);
            assert!(before.ppm() < 1_000_000, "n={n}");

            let proven = coord.close_tree_by_proof(20);
            assert_eq!(proven.ppm(), 1_000_000, "n={n}");
            assert_eq!(proven.remaining_work_sub_ticks(), Some(0), "n={n}");
        }
    }

    #[test]
    fn commit_prunes_dominated_paused_tasks_and_conserves_weight() {
        use milp_model::kernel::estimate;

        use crate::search::{epoch, node_tasks};

        for paused_count in [1_usize, 3, 6] {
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
            let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
            let mip = policy::MipPolicy::default();

            let mut coord = super::CoordinatorState::new(super::CoordinatorInit {
                mip_policy: mip,
                frontier: store::FrontierQueue::new(mip.branch.node_selection),
                cut_pool: pool::CutPool::with_capacity(4),
                fixings: reduced_costs::GlobalFixingTable::new(),
                incumbent: Some(search::IncumbentRecord::for_test(
                    heur::PrimalCandidate {
                        values: vec![number::Rational::from(1_i64)],
                        objective: number::Rational::from(10_i64),
                        source: heur::CandidateSource::Rounding,
                        rule: None,
                    },
                    vec![number::Rational::from(10_i64)],
                )),
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: Some(number::Rational::from(2_i64)),
                held_limits: Vec::new(),
                root_primals: None,
            });
            for i in 0..paused_count {
                let mut node = store::StoredNode::root(
                    space::node::NodeId::new(0, u64::try_from(i + 1).unwrap_or(1)),
                    0,
                );
                node.tree.depth = 2;
                // Half have lower bound >= incumbent (dominated), half < incumbent (open).
                let lb = if i % 2 == 0 { 12_i64 } else { 4_i64 };
                node.bound.lower = Some(number::Rational::from(lb));
                coord.paused_tasks.push(epoch::PausedNodeRecord {
                    task: store::PausedTask::new(
                        clock::WorkerId::new(0),
                        node.id,
                        node.bound.lower.clone(),
                        node.tree.depth,
                        0,
                        store::PausedTaskKind::NodeLp,
                    ),
                    node,
                });
            }

            let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
            let mut metrics = milp_model::kernel::metrics::Metrics::new();
            let mut heur_scheduler = scheduler::HeurScheduler::default();
            let mut obs = search::NullObserver;
            let worker = node_tasks::WorkerTaskResult {
                worker_id: clock::WorkerId::new(0),
                epoch_delta: crate::branch::worker::WorkerEpochDelta::default(),
                leaf_closure_proof: super::super::branch::eval::LeafClosureProof::Proven,
                spawned: Vec::new(),
                paused_task: None,
                candidates: Vec::new(),
                separated_cuts: Vec::new(),
                heur_delta: scheduler::SchedulerDelta::new(),
                tree_delta: estimate::TreeDelta::default(),
                last_primals: None,
                frac_snapshot: None,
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

            assert!(
                coord.paused_tasks.iter().all(|p| {
                    p.node
                        .bound
                        .lower
                        .as_ref()
                        .is_none_or(|lb| *lb < number::Rational::from(10_i64))
                }),
                "paused_count={paused_count}"
            );
            assert_eq!(coord.paused_tasks.len(), paused_count / 2);
        }
    }
}
