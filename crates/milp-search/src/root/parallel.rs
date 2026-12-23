//! Parallel Stage-4 worker dispatch and metric-delta aggregation.

use std::sync::Arc;

use milp_core::{clock, exec, space};
use milp_exact::number;
use milp_heur::{self as heur, scheduler, suite};
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, direct};
use milp_model::policy;

use super::budgets;
use super::heur_pass;
use super::schedule;
use crate::branch::state;
use crate::{self as search, commit, node_tasks, worker_budget};

pub(super) struct Stage4WorkerOutput {
    pub(super) worker: clock::WorkerId,
    pub(super) candidates: Vec<search::IncumbentRecord>,
    pub(super) heur_delta: scheduler::SchedulerDelta,
    pub(super) total_spent_sub_ticks: u64,
    pub(super) comp_spent_sub_ticks: u64,
    pub(super) root_heur_sub_ticks: u64,
    pub(super) sub_mip_sub_ticks: u64,
    pub(super) heur_lp_sub_ticks: u64,
    pub(super) clock_delta: clock::ClockDelta,
    pub(super) stopped_by_stop_frame: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stage4ParallelSpend {
    pub(super) total_spent_sub_ticks: u64,
    pub(super) comp_spent_sub_ticks: u64,
    pub(super) hit_global_stop: bool,
    pub(super) ran_roles: bool,
}

pub(super) struct Stage4Relaxation<'a> {
    pub(super) lowered: &'a Arc<direct::LoweredModel>,
    pub(super) warm_basis: Option<&'a basis::BasisState>,
    pub(super) final_primals: Option<&'a Vec<f64>>,
    pub(super) root_lb: Option<&'a number::Rational>,
    pub(super) best_incumbent: Option<&'a search::IncumbentRecord>,
}

pub(super) struct Stage4WorkPlan<'a> {
    pub(super) pool_entries: &'a [heur::PrimalCandidate],
    pub(super) roles: &'a [schedule::Stage4WorkerRole],
    pub(super) w_ref: u64,
    pub(super) rem_stage4_comp: u64,
    pub(super) remaining_root_cap: Option<u64>,
}

pub(super) struct Stage4ParallelContext<'a> {
    pub(super) ctx: &'a Arc<state::LevelContext>,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) execution: &'a exec::Execution,
    pub(super) exact_held: &'a [number::Rational],
    pub(super) cancel: Option<&'a clock::CancelToken>,
    pub(super) relax: Stage4Relaxation<'a>,
    pub(super) plan: Stage4WorkPlan<'a>,
}

pub(super) fn run_parallel_stage4_workers(
    par: Stage4ParallelContext<'_>,
    targets: heur_pass::RootIncumbentTargets<'_>,
    (global_clock, global_metrics): (&mut clock::GlobalClock, &mut metrics::Metrics),
) -> Result<Stage4ParallelSpend, search::SearchError> {
    let heur_pass::RootIncumbentTargets {
        suite: suite_driver,
        heur_scheduler,
        heur_delta,
        best: best_incumbent,
        verified: verified_pool,
        observer,
    } = targets;
    let num_workers = usize::from(par.execution.workers().get()).max(1);
    if par.plan.roles.is_empty() || clock::CancelToken::any_cancelled(par.cancel) {
        return Ok(Stage4ParallelSpend::default());
    }
    let global_rem = search::remaining_work_sub_ticks(par.mip_policy, global_clock);
    if global_rem == Some(0) {
        return Ok(Stage4ParallelSpend::default());
    }

    let has_continuous = heur::verify::has_continuous_columns(&par.ctx.problems.kernel_model);
    let sibling_cap = if par.plan.remaining_root_cap.is_none() && has_continuous {
        milp_heur::adapter::sibling_completion_cap_for_policy(
            &par.ctx.problems.kernel_model,
            global_metrics,
            &par.mip_policy.lp_bridge,
            Some(par.plan.w_ref),
        )
    } else {
        0
    };
    let comp_headroom = budgets::parallel_stage4_per_role_comp(
        par.plan.roles,
        sibling_cap,
        par.plan.rem_stage4_comp,
        has_continuous,
        par.plan.remaining_root_cap.is_none(),
    );

    let ctx_arc = Arc::clone(par.ctx);
    let root_prop = suite_driver.root_propagation();
    let pre_lp_seed_vec = suite_driver.take_pre_lp_seed();
    let pre_lp_seed: Option<Arc<[i64]>> = pre_lp_seed_vec.as_deref().map(Arc::from);
    let lowered_arc = Arc::clone(par.relax.lowered);
    let warm_basis = par.relax.warm_basis.cloned();
    let final_primals = par.relax.final_primals.cloned();
    let exact_held: Arc<[number::Rational]> = Arc::from(par.exact_held);
    let inc_bound = par.relax.best_incumbent.map(|i| i.point.objective.clone());
    let root_lb = par.relax.root_lb.cloned();
    let pool_entries: Arc<[heur::PrimalCandidate]> = Arc::from(par.plan.pool_entries);
    let mip_policy = *par.mip_policy;
    let metrics_snap = global_metrics.clone();
    let cancel_owned = par.cancel.cloned();
    let search_regime = budgets::root_heur_regime(
        par.relax.root_lb,
        par.relax.best_incumbent,
        global_metrics,
        heur_scheduler,
    );
    let base_scheduler = heur_scheduler.clone();
    let roles: Arc<[schedule::Stage4WorkerRole]> = Arc::from(par.plan.roles);
    let workers = num_workers.min(roles.len()).max(1);
    let w_ref = par.plan.w_ref;
    let no_root_stage_cap = par.plan.remaining_root_cap.is_none();
    let role_budgets: Vec<(u64, bool)> = roles
        .iter()
        .map(|r| (r.budget_sub_ticks, r.uses_completion_headroom()))
        .collect();
    let verify_reserve = worker_budget::stage4_verify_reserve_sub_ticks(
        &mip_policy.execution.family_weights(),
        &par.ctx.problems.kernel_model,
    );
    let planned_caps = worker_budget::stage4_worker_planned_caps(
        workers,
        &role_budgets,
        no_root_stage_cap,
        comp_headroom,
        verify_reserve,
    );
    let found_work_sub_ticks = global_clock.level_sub_ticks();
    let discovery = search::Discovery::new(
        heur::ExecutionStage::Root,
        metrics::Phase::RootHeuristics,
        global_clock.cumulative_sub_ticks(),
    );

    let run_worker = Arc::new(
        move |wid: clock::WorkerId,
              worker_stop: Option<u64>|
              -> Result<Stage4WorkerOutput, search::SearchError> {
            let mut clk = clock::DetClock::new(wid, mip_policy.execution.family_weights());
            let mut worker_suite =
                suite::HeurSuite::new_boxed(mip_policy.heur, mip_policy.lp_bridge);
            worker_suite.scheduler = base_scheduler.clone();
            worker_suite.set_shared_model(Some(Arc::clone(&ctx_arc.problems.kernel_model)));
            worker_suite.set_root_propagation(root_prop.clone());
            worker_suite.set_pre_lp_seed(pre_lp_seed.as_deref().map(<[i64]>::to_vec));
            worker_suite.set_lowered_model(Some(Arc::clone(&lowered_arc)));
            worker_suite.set_warm_basis(warm_basis.clone());
            worker_suite.set_root_point(final_primals.clone());
            worker_suite.set_lp_cost_hint_sub_ticks(w_ref);
            worker_suite.set_dual_bound(
                root_lb
                    .as_ref()
                    .map(number::Rational::to_f64_lossy)
                    .filter(|v| v.is_finite()),
            );
            for cand in pool_entries.iter() {
                worker_suite
                    .pool
                    .insert(&ctx_arc.problems.kernel_model, cand.clone());
            }
            let relaxed = final_primals
                .as_ref()
                .map(|prims| space::Relaxed::new(prims.clone()));

            let mut cands = Vec::new();
            let mut worker_delta = scheduler::SchedulerDelta::new();
            let mut spent = 0_u64;
            let mut comp_spent_sub_ticks = 0_u64;
            let mut sub_mip_sub_ticks = 0_u64;
            let mut heur_lp_sub_ticks = 0_u64;
            let mut stopped_by_stop_frame = false;
            for role_idx in schedule::stage4_worker_role_indices(wid, workers, roles.len()) {
                let Some(role) = roles.get(role_idx).copied() else {
                    continue;
                };
                let search_budget = role.budget_sub_ticks.max(1);
                let worker_comp = worker_budget::stage4_role_worker_comp(
                    role.uses_completion_headroom(),
                    no_root_stage_cap,
                    comp_headroom,
                );
                let unclipped_frame_cap = search_budget.saturating_add(worker_comp);
                // Per-worker stop frame of this wave, never a role budget.
                let stop_cap = worker_stop.map(|ws| ws.saturating_sub(spent));
                if unclipped_frame_cap == 0 {
                    break;
                }
                if stop_cap == Some(0) {
                    stopped_by_stop_frame = true;
                    break;
                }
                if clock::CancelToken::any_cancelled(cancel_owned.as_ref()) {
                    break;
                }
                let t0 = clk.spent_sub_ticks();
                let mut frame = clk.push_bounded_frame_sub_ticks(unclipped_frame_cap, stop_cap);
                let req = suite::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &ctx_arc.problems.kernel_model,
                    active_slot: ctx_arc.objective.active_slot,
                    relaxation: relaxed.as_ref(),
                    structure: Some(&ctx_arc.problems.structure),
                    regime: search_regime,
                    metrics: &metrics_snap,
                    stage_budget_sub_ticks: Some(search_budget),
                    cancel: cancel_owned.as_ref(),
                    selected_rules: Some(role.rules),
                    sub_presolver: Some(&crate::sub_presolve::PresolveAdapter),
                    sub_solver: Some(&crate::sub_solve::SUB_SOLVER),
                };
                cands.extend(worker_suite.run_stage(req, frame.clock_mut())?);
                let frame_expired = frame.is_expired();
                let _ = frame.finish();
                worker_delta.merge(&worker_suite.take_last_delta());
                let role_spent = clk.spent_sub_ticks().saturating_sub(t0);
                let sw = worker_suite.last_stage_work();
                spent = spent.saturating_add(role_spent);
                comp_spent_sub_ticks =
                    comp_spent_sub_ticks.saturating_add(role_spent.saturating_sub(search_budget));
                sub_mip_sub_ticks =
                    sub_mip_sub_ticks.saturating_add(sw.sub_mip_sub_ticks.min(role_spent));
                heur_lp_sub_ticks = heur_lp_sub_ticks.saturating_add(sw.heur_lp_sub_ticks);
                if worker_budget::frame_stopped_by_stop_cap(
                    unclipped_frame_cap,
                    stop_cap,
                    frame_expired,
                    true,
                ) {
                    stopped_by_stop_frame = true;
                    break;
                }
            }
            let root_heur_sub_ticks = spent.saturating_sub(sub_mip_sub_ticks);

            let verify_t0 = clk.spent_sub_ticks();
            let mut verified = Vec::new();
            let mut local_bound = inc_bound.clone();
            if !stopped_by_stop_frame {
                for cand in cands {
                    let verify_stop =
                        worker_stop.map(|ws| ws.saturating_sub(clk.spent_sub_ticks()));
                    if verify_stop == Some(0) {
                        stopped_by_stop_frame = true;
                        break;
                    }
                    if clock::CancelToken::any_cancelled(cancel_owned.as_ref()) {
                        break;
                    }
                    let (evaluated, eval_expired) = search::with_optional_stop_frame_expired(
                        &mut clk,
                        verify_stop,
                        |active_clk| {
                            node_tasks::incumbent_from_heur_candidate(
                                node_tasks::HeurEvalInput {
                                    ctx: &ctx_arc,
                                    mip_policy: &mip_policy,
                                    incumbent_bound: local_bound.as_ref(),
                                    held_limits: &exact_held,
                                    found_at_node: 0,
                                    found_work_sub_ticks,
                                    discovery,
                                    cancel: cancel_owned.as_ref(),
                                },
                                cand,
                                active_clk,
                            )
                        },
                    );
                    if verify_stop.is_some() && eval_expired {
                        stopped_by_stop_frame = true;
                        break;
                    }
                    if let Some(rec) = evaluated {
                        if local_bound
                            .as_ref()
                            .is_none_or(|b| rec.point.objective < *b)
                        {
                            local_bound = Some(rec.point.objective.clone());
                        }
                        verified.push(rec);
                    }
                }
            }
            let verify_spent = clk.spent_sub_ticks().saturating_sub(verify_t0);
            let total_spent_sub_ticks = spent.saturating_add(verify_spent);
            let root_heur_sub_ticks = root_heur_sub_ticks.saturating_add(verify_spent);

            Ok(Stage4WorkerOutput {
                worker: wid,
                candidates: verified,
                heur_delta: worker_delta,
                total_spent_sub_ticks,
                comp_spent_sub_ticks,
                root_heur_sub_ticks,
                sub_mip_sub_ticks,
                heur_lp_sub_ticks,
                clock_delta: clk.take_delta(),
                stopped_by_stop_frame,
            })
        },
    );

    // The roles read one shared snapshot, so the split into waves never changes a result.
    let wave_batch = run_stage4_waves(
        par.execution,
        par.cancel,
        &planned_caps,
        global_rem,
        run_worker,
        |w| (w.worker, w.clock_delta.sub_ticks(), w.stopped_by_stop_frame),
    );
    let wave_batch = match wave_batch {
        Ok(batch) => batch,
        Err(err) => {
            suite_driver.set_pre_lp_seed(pre_lp_seed_vec);
            return Err(err);
        }
    };
    let sorted = wave_batch.outputs;
    let all_ran = wave_batch.all_ran;
    suite_driver.set_pre_lp_seed(pre_lp_seed_vec);

    let hit_global_stop = !all_ran || sorted.iter().any(|w| w.stopped_by_stop_frame);
    let batch_start_sub_ticks = global_clock.cumulative_sub_ticks();
    let clk_deltas: Vec<clock::ClockDelta> = sorted.iter().map(|w| w.clock_delta).collect();
    global_clock.merge_deltas(clk_deltas);
    let cancelled = clock::CancelToken::any_cancelled(par.cancel);
    // Canonical time stamp of the batch: workers count one after the other in `WorkerId` order.
    let mut stamp_sub_ticks = batch_start_sub_ticks;
    let mut batch_elapsed = 0_u64;
    let mut stopped = false;

    let mut par_spend = Stage4ParallelSpend {
        total_spent_sub_ticks: 0,
        comp_spent_sub_ticks: 0,
        hit_global_stop,
        ran_roles: true,
    };
    for w in sorted {
        par_spend.total_spent_sub_ticks = par_spend
            .total_spent_sub_ticks
            .saturating_add(w.total_spent_sub_ticks);
        par_spend.comp_spent_sub_ticks = par_spend
            .comp_spent_sub_ticks
            .saturating_add(w.comp_spent_sub_ticks);
        global_metrics.record_phase(metrics::Phase::RootHeuristics, w.root_heur_sub_ticks);
        if w.sub_mip_sub_ticks > 0 {
            global_metrics.record_phase(metrics::Phase::SubMip, w.sub_mip_sub_ticks);
        }
        if w.heur_lp_sub_ticks > 0 {
            global_metrics.record_heur_lp(w.heur_lp_sub_ticks);
        }
        heur_scheduler.merge_delta(&w.heur_delta);
        heur_delta.merge(&w.heur_delta);
        // A worker that ran to its end does not depend on the work limit, so its points stand as
        // long as no worker stamped before it was stopped. Later points would reach a larger
        // limit at another time stamp.
        stopped |= w.stopped_by_stop_frame;
        let w_sub_ticks = w.clock_delta.sub_ticks();
        stamp_sub_ticks = stamp_sub_ticks.saturating_add(w_sub_ticks);
        batch_elapsed = batch_elapsed.saturating_add(w_sub_ticks);
        let within_limit = global_rem.is_none_or(|rem| batch_elapsed < rem);
        if !stopped && !cancelled && within_limit {
            for rec in w.candidates {
                budgets::record_verified_incumbent(verified_pool, rec.clone());
                if let Some(crushed) = commit::crush_incumbent_for_pool(par.ctx, &rec) {
                    suite_driver
                        .pool
                        .insert(&par.ctx.problems.kernel_model, crushed);
                }
                if budgets::is_better_incumbent(par.ctx, &rec, best_incumbent.as_ref()) {
                    commit::announce_incumbent(
                        observer,
                        par.ctx.objective.active_level,
                        &rec,
                        stamp_sub_ticks,
                    );
                    search::adopt_incumbent(best_incumbent, rec);
                }
            }
        }
    }
    suite_driver.scheduler = heur_scheduler.clone();

    Ok(par_spend)
}

pub(super) struct WaveBatch<T> {
    pub(super) outputs: Vec<T>,
    pub(super) all_ran: bool,
}

/// Runs `planned_caps.len()` indexed tasks in canonical waves whose stop caps follow
/// [`worker_budget::next_wave_stop_caps`].
///
/// Whenever a worker stops at a wave stop cap strictly smaller than the serial remaining budget
/// left by the unstopped prefix ahead of it, that stopped attempt (and every worker after it in
/// the wave) is dropped and the worker is re-run alone with the exact remaining budget.
pub(super) fn run_stage4_waves<T, F>(
    execution: &exec::Execution,
    cancel: Option<&clock::CancelToken>,
    planned_caps: &[u64],
    global_rem: Option<u64>,
    run_worker: Arc<F>,
    info: impl Fn(&T) -> (clock::WorkerId, u64, bool),
) -> Result<WaveBatch<T>, search::SearchError>
where
    T: Send + 'static,
    F: Fn(clock::WorkerId, Option<u64>) -> Result<T, search::SearchError> + Send + Sync + 'static,
{
    let workers = planned_caps.len();
    let mut sorted: Vec<T> = Vec::with_capacity(workers);
    let mut wave_rem = global_rem;
    let mut retry_lone = false;
    let mut all_ran = true;

    while sorted.len() < workers {
        let first = sorted.len();
        let first_id = u16::try_from(first).unwrap_or(u16::MAX);
        let wave = if retry_lone {
            vec![wave_rem]
        } else {
            worker_budget::next_wave_stop_caps(
                planned_caps.get(first..).unwrap_or_default(),
                wave_rem,
            )
        };
        retry_lone = false;
        let run = Arc::clone(&run_worker);
        let wave_caps = wave.clone();
        let raw_res =
            execution.execute_epoch(search::next_solve_id(execution), cancel, move |slot| {
                let stop = wave_caps.get(slot.index()).copied()?;
                Some(run(
                    clock::WorkerId::new(slot.get().saturating_add(first_id)),
                    stop,
                ))
            });
        let mut outputs = match raw_res {
            Ok(list) => list.into_iter().flatten().collect::<Result<Vec<_>, _>>()?,
            Err(exec::ExecError::Cancelled { .. }) => Vec::new(),
            Err(source) => return Err(search::SearchError::Exec { source }),
        };
        if outputs.is_empty() {
            all_ran = false;
            break;
        }
        outputs.sort_by_key(|w| info(w).0);
        let mut stopped_truly = false;
        for w in outputs {
            let (wid, spent, stopped) = info(&w);
            let stop_cap = wid
                .index()
                .checked_sub(first)
                .and_then(|slot_idx| wave.get(slot_idx))
                .copied()
                .flatten();
            if stopped
                && let (Some(actual_rem), Some(cap)) = (wave_rem, stop_cap)
                && actual_rem > cap
            {
                // Earlier workers finished below their planned caps, so this worker's wave stop
                // cap was strictly smaller than the serial remaining budget. Drop this stopped
                // attempt and re-run it alone with the exact remaining budget.
                retry_lone = true;
                break;
            }
            wave_rem = wave_rem.map(|rem| rem.saturating_sub(spent));
            sorted.push(w);
            if stopped || wave_rem == Some(0) {
                stopped_truly = true;
                break;
            }
        }
        if stopped_truly {
            if sorted.len() < workers {
                all_ran = false;
            }
            break;
        }
    }

    Ok(WaveBatch {
        outputs: sorted,
        all_ran,
    })
}

pub(super) fn delta_root_heur_spent(delta: &metrics::MetricsDelta) -> u64 {
    let heur = delta
        .phase_sub_ticks
        .get(metrics::Phase::RootHeuristics.index())
        .copied()
        .unwrap_or(0);
    let submip = delta
        .phase_sub_ticks
        .get(metrics::Phase::SubMip.index())
        .copied()
        .unwrap_or(0);

    heur.saturating_add(submip)
}
