//! Parallel root portfolio rounds (`CutLoop` + `AuxLp` + `DiveWorker`) and settled
//! `AuxSettlement` adoption.

use std::sync::{Arc, Mutex};

use milp_core::{clock, space, util};
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use super::{budgets, root_lp};
use crate::{self as search, root_tasks, waves, worker_budget};

mod merge;
mod settle;

/// Root LP work (in ticks) below which a second LP configuration is not worth a worker.
const AUX_LP_MIN_ROOT_LP_TICKS: u64 = 16;

pub(super) fn run_parallel_rounds(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    mut acc: super::ParRootState,
    effective_workers: usize,
) -> Result<super::ParRootOutcome, search::SearchError> {
    let mip_policy = req_in.mip_policy;
    let cancel = req_in.cancel;
    let mut cut_loop = merge::CutLoopCarry::default();

    // Parallel root rounds (CutLoop + AuxLp + DiveWorker) metered strictly via DetClock.
    let lowered = Arc::clone(targets.primary_lp.lowered());
    let num_rounds = mip_policy.search.par_root.max_rounds.get().clamp(1, 4);

    for round_idx in 0..num_rounds {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, targets.global_clock, cancel)
        {
            return Ok(acc.stopped(reason));
        }

        if acc.is_lp_settled() {
            break;
        }

        let env = round_env(req_in, targets, &acc, round_idx, &lowered);
        let round = run_round(
            req_in,
            targets,
            &mut acc,
            &mut cut_loop,
            env,
            effective_workers,
        )?;
        if round.infeasible {
            return Ok(super::ParRootOutcome::Infeasible);
        }
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, targets.global_clock, cancel)
        {
            return Ok(acc.stopped(reason));
        }
        if !round.all_ran {
            return Ok(acc.stopped(clock::StopReason::WorkLimit));
        }

        // Adopt settled AuxSettlement cleanly if primary was unsettled (`aux_settle_adopt_settled`).
        if !acc.is_lp_settled()
            && let Some((settlement, aux_rc)) = round.aux
            && mip_policy.lp_bridge.aux_settle_adopt_settled.is_on()
            && let Some(outcome) = settle::try_settle_or_adopt_aux(
                req_in,
                targets,
                &mut acc,
                &mut cut_loop,
                settlement,
                aux_rc,
            )?
        {
            return Ok(outcome);
        }
    }

    finish_rounds(req_in, targets, acc, cut_loop)
}

/// Snapshot of the root the workers of round `round_idx` read.
fn round_env(
    req_in: &super::ParRootRequest<'_>,
    targets: &super::ParRootTargets<'_>,
    acc: &super::ParRootState,
    round_idx: u32,
    lowered: &Arc<direct::LoweredModel>,
) -> root_tasks::ParRootEnv {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    root_tasks::ParRootEnv {
        ctx: Arc::clone(ctx),
        mip_policy: *mip_policy,
        lowered: Arc::clone(lowered),
        initial_basis: acc.best_basis.clone(),
        relaxation: acc.steering_primals.clone().map(space::Relaxed::new),
        incumbent: acc.best_incumbent.clone(),
        round_index: round_idx,
        worker_stage_budget_sub_ticks: budgets::round_lp_cap(
            round_idx,
            mip_policy.search.budgets.root_stage_cap,
        ),
        root_lp_sub_ticks: targets
            .delta
            .phase_sub_ticks
            .get(metrics::Phase::RootLp.index())
            .copied()
            .unwrap_or(0),
        dive_setup_sub_ticks: budgets::rule_setup(
            &mip_policy.execution.family_weights(),
            &ctx.problems.kernel_model,
            ctx.objective.active_slot,
            req_in.root_prop,
        ),
        heur_scheduler: Box::new(targets.heur_scheduler.clone()),
        root_prop: req_in.root_prop.cloned(),
        resume_lp: Mutex::new(None),
    }
}

/// What one merged round leaves to its caller.
struct RoundResult {
    aux: Option<merge::AuxResult>,
    infeasible: bool,
    all_ran: bool,
}

/// Runs the workers of one round and merges them in canonical order.
fn run_round(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    acc: &mut super::ParRootState,
    cut_loop: &mut merge::CutLoopCarry,
    env: root_tasks::ParRootEnv,
    effective_workers: usize,
) -> Result<RoundResult, search::SearchError> {
    let cancel = req_in.cancel;
    let par_pol = &req_in.mip_policy.search.par_root;
    let allow_aux = env.round_index == 0
        && par_pol.aux_lp_enabled.is_on()
        && (env.root_lp_sub_ticks >= budgets::ticks(AUX_LP_MIN_ROOT_LP_TICKS)
            || par_pol.initial_lp_before_spawn.is_off());
    let role_plan: Arc<[search::RootTaskRole]> =
        build_role_plan(effective_workers, par_pol, allow_aux).into();
    let planned_caps = worker_budget::par_root_planned_caps(&role_plan, env.cap_spec());

    let env = Arc::new(env);
    let used_resume_lp = targets.primary_lp.has_paused_race();
    if used_resume_lp {
        let placeholder =
            session::LpSession::from_lowered(Arc::clone(&env.lowered), env.mip_policy.lp_bridge);
        let paused = Box::new(std::mem::replace(targets.primary_lp, placeholder));
        *util::lock_unpoisoned(&env.resume_lp) = Some(paused);
    }
    let cancel_owned = cancel.cloned();
    let run_worker = {
        let env = Arc::clone(&env);
        Arc::new(move |wid: clock::WorkerId, stop_cap: Option<u64>| {
            let role = role_plan
                .get(wid.index())
                .copied()
                .unwrap_or(search::RootTaskRole::DiveWorker);
            root_tasks::run_root_worker_task(wid, role, &env, stop_cap, cancel_owned.as_ref())
        })
    };

    // The workers read one shared snapshot, so the split into waves never changes a result.
    let global_rem = search::remaining_work_sub_ticks(req_in.mip_policy, targets.global_clock);
    let mut round = merge::RoundMerge {
        req: req_in,
        targets,
        acc,
        cut_loop,
        cut_loop_settled: false,
        cut_loop_paused_race: false,
        aux: None,
        infeasible: false,
    };
    let ran = waves::run_waves(
        waves::WaveSpec {
            execution: req_in.execution,
            cancel,
            planned_caps: &planned_caps,
            global_rem,
            retry_first: !used_resume_lp,
        },
        run_worker,
        |w: &root_tasks::RootTaskOutput| {
            (
                w.worker_id,
                w.clock_delta.sub_ticks(),
                w.stopped_by_stop_frame,
            )
        },
        |w| Ok(round.absorb(w)),
    );
    let aux = round.aux;
    let infeasible = round.infeasible;
    let restored = if used_resume_lp {
        restore_primary_lp(targets, cut_loop, &env, acc.best_basis.as_ref())
    } else {
        Ok(())
    };
    let all_ran = ran?;
    restored?;

    Ok(RoundResult {
        aux,
        infeasible,
        all_ran,
    })
}

/// Restores the live `primary_lp` after a round that handed a paused race to `CutLoop` worker 0.
fn restore_primary_lp(
    targets: &mut super::ParRootTargets<'_>,
    cut_loop: &mut merge::CutLoopCarry,
    env: &root_tasks::ParRootEnv,
    best_basis: Option<&basis::BasisState>,
) -> Result<(), search::SearchError> {
    if let Some(worker_lp) = cut_loop.lp.take() {
        *targets.primary_lp = *worker_lp;
        cut_loop.advanced = false;
    } else if let Some(unclaimed) = util::lock_unpoisoned(&env.resume_lp).take() {
        *targets.primary_lp = *unclaimed;
    } else if let Some(bas) = best_basis {
        // Worker 0 claimed `resume_lp` but returned no session (e.g., cancelled mid-epoch or early
        // stop on an over-budget verified infeasible result). Load the best known basis instead of
        // leaving the cold placeholder in `targets.primary_lp`.
        let _ = crate::load_basis_or_cold(targets.primary_lp, bas)?;
    }

    Ok(())
}

/// Roles of one round's workers: the cut loop first, then the auxiliary LP and the dives.
fn build_role_plan(
    workers: usize,
    par_pol: &policy::ParRootPolicy,
    allow_aux: bool,
) -> Vec<search::RootTaskRole> {
    let mut roles = Vec::with_capacity(workers);
    let mut dive_assigned = 0_u16;
    let max_dives = par_pol.dive_max_workers.get();

    for idx in 0..workers {
        if idx == 0 {
            roles.push(search::RootTaskRole::CutLoop);
        } else if idx == 1 && allow_aux {
            roles.push(search::RootTaskRole::AuxLp);
        } else if dive_assigned < max_dives {
            dive_assigned = dive_assigned.saturating_add(1);
            roles.push(search::RootTaskRole::DiveWorker);
        } else {
            roles.push(search::RootTaskRole::CutLoop);
        }
    }

    roles
}

/// Hands the furthest LP of the rounds to the cuts, looking for a ray when its optimum has no bound.
fn finish_rounds(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    mut acc: super::ParRootState,
    cut_loop: merge::CutLoopCarry,
) -> Result<super::ParRootOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    if cut_loop.advanced {
        if let Some(worker_lp) = cut_loop.lp {
            *targets.primary_lp = *worker_lp;
        } else if let Some(ref bas) = acc.best_basis {
            let _ = crate::load_basis_or_cold(targets.primary_lp, bas)?;
        }
    }

    if acc.candidate_ray.is_none()
        && !ctx.problems.problem.boxed()
        && matches!(
            acc.last_lp_outcome,
            Some(session::LpOutcome::Optimal {
                safe_bound: None,
                ..
            })
        )
        && let Some(ray) = root_lp::detect_ray_budgeted(
            ctx,
            req_in.held_levels,
            targets.primary_lp.lowered(),
            req_in.mip_policy,
            req_in.cancel,
            (
                &mut *targets.global_clock,
                &mut *targets.det_clock,
                &mut *targets.delta,
            ),
        )?
    {
        acc.candidate_ray = Some(ray);
        if acc.best_incumbent.is_some() {
            return Ok(acc.unbounded());
        }
    }

    Ok(super::ParRootOutcome::ContinueToCuts(
        acc.into_continuation(),
    ))
}

#[cfg(test)]
mod tests {
    use milp_model::policy;

    use crate as search;

    type Role = search::RootTaskRole;

    #[test]
    fn a_round_starts_with_the_cut_loop_and_at_most_one_auxiliary_lp() {
        let mut par_policy = policy::ParRootPolicy::default();
        let plan = |par_policy: &_, workers, aux| super::build_role_plan(workers, par_policy, aux);
        assert_eq!(plan(&par_policy, 1, true), [Role::CutLoop]);
        assert_eq!(
            plan(&par_policy, 2, false),
            [Role::CutLoop, Role::DiveWorker]
        );
        assert_eq!(
            plan(&par_policy, 3, true),
            [Role::CutLoop, Role::AuxLp, Role::DiveWorker]
        );

        par_policy.dive_max_workers = policy::WorkerCount::const_clamped(1);
        assert_eq!(
            plan(&par_policy, 3, false),
            [Role::CutLoop, Role::DiveWorker, Role::CutLoop]
        );
    }

    #[test]
    fn restore_primary_lp_loads_best_basis_when_claimed_session_is_dropped_on_cancel() {
        use std::sync::{Arc, Mutex};

        use milp_core::{clock, space};
        use milp_cuts::pool;
        use milp_heur::scheduler;
        use milp_model::kernel::metrics;
        use milp_model::lp_bridge::{basis, direct, session};

        use crate::branch::reduced_costs;
        use crate::par_root::{self, tests::fixtures};

        let ctx = fixtures::context(fixtures::covering_row(6, 5, |i| 1 + i % 3, |i| 2 + i % 5));
        let mip_policy = policy::MipPolicy::default();
        let weights = mip_policy.execution.family_weights();
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lower"));
        let mut lp = session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
        let best_basis = lp.capture_basis(basis::CaptureWeights::Omit);
        // Simulate the cold placeholder left behind after worker 0 claimed `resume_lp` and then
        // exited cancelled without returning a session.
        let mut placeholder =
            session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
        assert!(!placeholder.has_loaded_basis());

        let env = crate::root_tasks::ParRootEnv {
            ctx: Arc::clone(&ctx),
            mip_policy,
            lowered,
            initial_basis: Some(best_basis.clone()),
            relaxation: Some(space::Relaxed::new(Vec::new())),
            incumbent: None,
            round_index: 0,
            worker_stage_budget_sub_ticks: 1,
            root_lp_sub_ticks: 0,
            dive_setup_sub_ticks: 0,
            heur_scheduler: Box::new(scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur)),
            root_prop: None,
            resume_lp: Mutex::new(None),
        };
        let mut targets = par_root::ParRootTargets {
            primary_lp: &mut placeholder,
            cut_pool: &mut pool::CutPool::with_capacity(4),
            fixings: &mut reduced_costs::GlobalFixingTable::new(),
            global_clock: &mut clock::GlobalClock::new(weights),
            det_clock: &mut clock::DetClock::new(clock::WorkerId::MAIN, weights),
            delta: &mut metrics::MetricsDelta::new(),
            heur_scheduler: &mut scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur),
            heur_delta: &mut scheduler::SchedulerDelta::new(),
            observer: &mut search::NullObserver,
        };
        let mut cut_loop = super::merge::CutLoopCarry::default();
        super::restore_primary_lp(&mut targets, &mut cut_loop, &env, Some(&best_basis))
            .expect("restore");

        assert!(placeholder.has_loaded_basis());
    }
}
