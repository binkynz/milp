//! Deterministic barrier commit conserving `GlobalLowerBound`, merging `DetClock` deltas,
//! clauses, cuts, pseudocosts, incumbents, pruning, and VIPR stitching.

use std::sync::Arc;

use milp_core::{check, clock, problem, proof, space};
use milp_exact::number;

use crate::branch::{self, candidate, learn, pseudocost, reduced_costs, state, store};
#[cfg(feature = "vipr")]
use crate::cert;
use crate::cuts::pool;
use crate::heur::{self, ledger, polish};
use crate::kernel::{conflict, metrics};
use crate::policy;
use crate::search;
use crate::search::{epoch, node_tasks};

/// Mutable coordinator-owned shared search state conserved across barrier commits.
pub(crate) struct CoordinatorState {
    pub(crate) epoch_index: u64,
    pub(crate) pool_rev: u64,
    pub(crate) clauses_rev: u64,
    pub(crate) pseudocost_rev: u64,
    pub(crate) incumbent_rev: u64,
    pub(crate) heur_ledger_rev: u64,
    pub(crate) frontier: store::FrontierQueue,
    pub(crate) node_allocator: store::NodeAllocator,
    pub(crate) cut_pool: Arc<pool::CutPool>,
    pub(crate) conflict_store: Arc<conflict::ConflictStore>,
    pub(crate) global_fixings: reduced_costs::GlobalFixingTable,
    pub(crate) orig_fixings: Vec<reduced_costs::GlobalFixing>,
    pub(crate) pseudocost_table: Arc<branch::PseudocostTable>,
    pub(crate) pseudocosts: pseudocost::PendingPseudocostUpdates,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) incumbent_kernel_cand: Option<Arc<heur::PrimalCandidate>>,
    pub(crate) best_dual_bound: Option<number::Rational>,
    pub(crate) held_limits: Vec<number::Rational>,
    pub(crate) paused_tasks: Vec<epoch::PausedNodeRecord>,
    pub(crate) last_primals: Option<Vec<f64>>,
    pub(crate) generation: u64,
    pub(crate) nodes_processed_at_restart: u64,
    pub(crate) solutions_found: u32,
}

impl CoordinatorState {
    /// Initializes coordinator search tables from policy and opening Node 0 results.
    pub(crate) fn new(init: CoordinatorInit) -> Self {
        let conflict_store = conflict::ConflictStore::from_policy(&init.mip_policy.kernel);
        let mut allocator = store::NodeAllocator::new(0, 1);
        allocator.reset_epoch(0, 1);
        let inc_rev = u64::from(init.incumbent.is_some());

        Self {
            epoch_index: 0,
            pool_rev: 1,
            clauses_rev: 1,
            pseudocost_rev: 1,
            incumbent_rev: inc_rev,
            heur_ledger_rev: 1,
            frontier: init.frontier,
            node_allocator: allocator,
            cut_pool: Arc::new(init.cut_pool),
            conflict_store: Arc::new(conflict_store),
            global_fixings: init.fixings,
            orig_fixings: Vec::new(),
            pseudocost_table: Arc::new(branch::PseudocostTable::new(0x9e37_79b9_7f4a_7c15)),
            pseudocosts: pseudocost::PendingPseudocostUpdates::new(),
            incumbent: init.incumbent,
            incumbent_kernel_cand: init.incumbent_kernel_cand.map(Arc::new),
            best_dual_bound: init.best_dual_bound,
            held_limits: init.held_limits,
            paused_tasks: Vec::new(),
            last_primals: init.root_primals,
            generation: 0,
            nodes_processed_at_restart: 0,
            solutions_found: 0,
        }
    }
}

/// Initialization arguments constructing [`CoordinatorState`] cleanly.
pub(crate) struct CoordinatorInit {
    pub(crate) mip_policy: policy::MipPolicy,
    pub(crate) frontier: store::FrontierQueue,
    pub(crate) cut_pool: pool::CutPool,
    pub(crate) fixings: reduced_costs::GlobalFixingTable,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) incumbent_kernel_cand: Option<heur::PrimalCandidate>,
    pub(crate) best_dual_bound: Option<number::Rational>,
    pub(crate) held_limits: Vec<number::Rational>,
    pub(crate) root_primals: Option<Vec<f64>>,
}

/// Summary returned by [`commit_barrier_epoch`].
pub(crate) struct CommitSummary {
    pub(crate) incumbent_improved: bool,
    pub(crate) dual_bound_improved: bool,
}

/// Shared mutable targets updated atomically inside [`commit_barrier_epoch`].
pub(crate) struct CommitTargets<'a> {
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) heur_ledger: &'a mut heur::HeuristicLedger,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_rec: Option<&'a mut cert::ViprRecorder>,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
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

    let mut clk_deltas = Vec::with_capacity(results.len());
    let mut learned_clauses_batch = Vec::new();
    let mut separated_cuts_batch = Vec::new();
    let mut ps_updated = false;
    let mut ledger_updated = false;
    #[cfg(feature = "vipr")]
    let mut fragments = Vec::new();

    for res in results {
        clk_deltas.push(res.clock_delta);
        targets.global_metrics.merge_delta(&res.epoch_delta.metrics);
        if res.heur_ledger.global().calls > 0 || res.heur_ledger.global().work_spent_sub_ticks > 0 {
            targets.heur_ledger.merge_barrier_delta(&res.heur_ledger);
            ledger_updated = true;
        }

        if res.last_primals.is_some() {
            coord.last_primals = res.last_primals;
        }

        // Merge verified incumbent candidates deterministically.
        for cand in res.candidates {
            let better = coord
                .incumbent
                .as_ref()
                .is_none_or(|old| cand.point.objective < old.point.objective);
            if better {
                coord.solutions_found = coord.solutions_found.saturating_add(1);
                targets
                    .observer
                    .on_event(&search::SearchEvent::IncumbentAccepted {
                        level: ctx.objective.active_level,
                        objective: cand.point.objective.clone(),
                        source: cand.point.source,
                    });
                coord.incumbent_kernel_cand = crush_incumbent_for_pool(ctx, &cand).map(Arc::new);
                coord.incumbent_rev = coord.incumbent_rev.saturating_add(1);
                coord.incumbent = Some(cand);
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
        }
        if !res.epoch_delta.pseudocosts.observations.is_empty()
            || !res.epoch_delta.pseudocosts.sb_rounds.is_empty()
            || res.epoch_delta.pseudocosts.cooldown_steps > 0
        {
            let mut batch = res.epoch_delta.pseudocosts.clone();
            batch.flush_into(
                Arc::make_mut(&mut coord.pseudocost_table),
                mip_policy.branch.scoring,
                mip_policy.branch.sb_backoff,
            );
            ps_updated = true;
        }
        coord.pseudocosts.merge_from(res.epoch_delta.pseudocosts);

        if !res.separated_cuts.is_empty() {
            separated_cuts_batch.extend(res.separated_cuts);
        }

        #[cfg(feature = "vipr")]
        if let Some(f) = res.vipr_fragment {
            fragments.push(f);
        }
    }

    if ps_updated {
        coord.pseudocost_rev = coord.pseudocost_rev.saturating_add(1);
    }
    if ledger_updated {
        coord.heur_ledger_rev = coord.heur_ledger_rev.saturating_add(1);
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
        coord.clauses_rev = coord.clauses_rev.saturating_add(1);
        let d = dummy_clk.take_delta();
        targets.global_clock.merge_deltas([d]);
    }

    if !separated_cuts_batch.is_empty() {
        let pool_mut = Arc::make_mut(&mut coord.cut_pool);
        let mut inserted_any = false;
        for c in separated_cuts_batch {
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
            coord.pool_rev = coord.pool_rev.saturating_add(1);
        }
    }

    let strict_eq_cutoff = ctx.objective.position == milp_core::problem::objective::Position::Last
        && ctx.problems.problem.tie().entries().is_empty();
    if let Some(ref inc) = coord.incumbent {
        let _pruned_ids = coord
            .frontier
            .prune_dominated(&inc.point.objective, strict_eq_cutoff);
    }

    let mut candidate_lb = coord.frontier.min_dual_bound();
    if coord.frontier.is_empty()
        && coord.paused_tasks.is_empty()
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
    if let Some(rec) = targets.vipr_rec
        && !fragments.is_empty()
    {
        rec.stitch_fragments(fragments)?;
    }

    coord.epoch_index = coord.epoch_index.saturating_add(1);

    targets
        .observer
        .on_event(&search::SearchEvent::EpochCommitted {
            epoch: coord.epoch_index,
            nodes_explored: targets.global_metrics.nodes_processed(),
            best_dual_bound: coord.best_dual_bound.clone(),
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

    Some(heur::PrimalCandidate {
        values,
        objective: inc.point.objective.clone(),
        source: inc.point.source,
        slot: inc.point.slot,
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
                Some(y)
            } else {
                Some(x)
            }
        }
    }
}

/// Bundled context invoking [`maybe_run_polish`].
pub(crate) struct PolishCallContext<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) current_incumbent: Option<search::IncumbentRecord>,
    pub(crate) best_dual: Option<&'a number::Rational>,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) solutions_found: u32,
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) heur_ledger: &'a mut heur::HeuristicLedger,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Executes end-of-search LNS/interval polishing if configured triggers fired cleanly.
pub(crate) fn maybe_run_polish(call: PolishCallContext<'_>) -> Option<search::IncumbentRecord> {
    let ep = &call.mip_policy.search.epoch;
    let inc = call.current_incumbent.as_ref()?;
    if call.mip_policy.cert.mode == policy::CertifiedMode::Vipr
        || call.mip_policy.heur.polish_submip_enabled.is_off()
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
    };
    if !trigger_hit {
        return call.current_incumbent;
    }

    let base_budget = ep.polish_budget.sub_ticks().max(1);
    let Some(budget) = search::remaining_work_sub_ticks(call.mip_policy, call.global_clock)
        .map_or(Some(base_budget), |rem| {
            (rem > 0).then(|| base_budget.min(rem))
        })
    else {
        return call.current_incumbent;
    };
    let inc_obj = inc.point.objective.clone();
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

    let pool = ledger::CandidatePool::new(4);
    let mut frame = clk.push_frame_sub_ticks(budget);
    let preq = polish::PolishRequest {
        pool: &pool,
        incumbent: red_seed.as_deref(),
        heur_policy: &call.mip_policy.heur,
        lp_policy: &call.mip_policy.lp_bridge,
        cfg: polish::PolishConfig {
            mode: ep.polish_mode,
            ..polish::PolishConfig::default()
        },
    };
    let polish_res = polish::run_polish(
        &call.ctx.problems.kernel_model,
        preq,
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
    let mut outcome = heur::SlotOutcome::NoSolution;
    if let Ok(Some(cand)) = polish_res {
        let Ok(orig_rats) = call.ctx.problems.postsolve.uncrush_rational(&cand.values) else {
            call.heur_ledger.record(heur::LedgerDelta::new(
                cand.slot,
                spent,
                heur::SlotOutcome::NoSolution,
                0,
            ));
            return current;
        };
        let eval_req = candidate::EvalRequest {
            ctx: call.ctx,
            lp_policy: &call.mip_policy.lp_bridge,
            incumbent_bound: Some(&inc_obj),
            incumbent_rank: None,
            held_limits: &[],
            cutoff_rule: candidate::CutoffRule::StrictlyLess,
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
                cand.slot,
                call.global_metrics.nodes_processed(),
                call.global_clock.level_sub_ticks(),
            )
        {
            call.observer
                .on_event(&search::SearchEvent::IncumbentAccepted {
                    level: call.ctx.objective.active_level,
                    objective: new_inc.point.objective.clone(),
                    source: new_inc.point.source,
                });
            current = Some(new_inc);
            outcome = heur::SlotOutcome::FoundSolution;
        }
        call.heur_ledger
            .record(heur::LedgerDelta::new(cand.slot, spent, outcome, 0));
    } else {
        call.heur_ledger.record(heur::LedgerDelta::new(
            policy::HeuristicSlot::GLOBAL,
            spent,
            heur::SlotOutcome::NoSolution,
            0,
        ));
    }

    current
}

/// Verifies carried incumbents and warm starts strictly against original problem and holds.
pub(crate) fn verify_carried_or_warm_incumbent(
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    carried: Option<search::IncumbentRecord>,
    warm_starts: &[Vec<number::Rational>],
    exact_held: &[number::Rational],
    cancel: Option<&clock::CancelToken>,
    clk: &mut clock::DetClock,
) -> Option<search::IncumbentRecord> {
    let mut best: Option<search::IncumbentRecord> = None;
    let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
    let mut offer_rat = |pts: &[number::Rational], src_tag: space::lazy::Source| {
        if pts.len() != ctx.problems.original_problem.columns().len() {
            return;
        }
        let req = candidate::EvalRequest {
            ctx,
            lp_policy: &mip_policy.lp_bridge,
            incumbent_bound: best.as_ref().map(|b| &b.point.objective),
            incumbent_rank: None,
            held_limits: exact_held,
            cutoff_rule: candidate::CutoffRule::StrictlyLess,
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
                policy::HeuristicSlot::GLOBAL,
                0,
                0,
            )
            && best
                .as_ref()
                .is_none_or(|b| rec.point.objective < b.point.objective)
        {
            best = Some(rec);
        }
    };

    if let Some(prev) = carried {
        offer_rat(&prev.point.values, space::lazy::Source::Start);
    }
    for ws in warm_starts {
        offer_rat(ws, space::lazy::Source::Start);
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
