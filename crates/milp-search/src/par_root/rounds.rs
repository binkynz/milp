//! Parallel root portfolio rounds (`CutLoop` + `AuxLp` + `DiveWorker`) and settled
//! `AuxSettlement` adoption.

use std::sync::Arc;

use milp_core::clock;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::steering;
use crate::{self as search, root_tasks, waves, worker_budget};

mod merge;
mod settle;

pub(super) fn run_parallel_rounds(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    mut acc: super::ParRootState,
    effective_workers: usize,
) -> Result<super::ParRootOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let execution = req_in.execution;
    let cancel = req_in.cancel;
    let par_pol = &mip_policy.search.par_root;
    let prob = &ctx.problems.problem;
    let mut cut_loop = merge::CutLoopCarry::default();

    // Parallel root rounds (CutLoop + AuxLp + DiveWorker) metered strictly via DetClock.
    let lowered_arc = Arc::clone(targets.primary_lp.lowered());
    let num_rounds = par_pol.max_rounds.get().clamp(1, 4);

    for round_idx in 0..num_rounds {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, targets.global_clock, cancel)
        {
            return Ok(stopped(reason, acc));
        }

        if acc
            .last_lp_outcome
            .as_ref()
            .is_some_and(steering::is_outcome_settled)
        {
            break;
        }

        let root_lp_spent = targets
            .delta
            .phase_sub_ticks
            .get(metrics::Phase::RootLp.index())
            .copied()
            .unwrap_or(0);
        let allow_aux = round_idx == 0
            && par_pol.aux_lp_enabled.is_on()
            && (root_lp_spent >= policy::DetBudget::from_ticks(16).sub_ticks()
                || par_pol.initial_lp_before_spawn.is_off());

        let role_plan: Arc<[search::RootTaskRole]> =
            steering::build_role_plan(effective_workers, par_pol, allow_aux).into();
        let dive_setup_sub_ticks = search::root::schedule::lp_role_setup_sub_ticks(
            &mip_policy.execution.family_weights(),
            &ctx.problems.kernel_model,
        );
        let env = Arc::new(root_tasks::ParRootEnv {
            ctx: Arc::clone(ctx),
            mip_policy: *mip_policy,
            lowered: Arc::clone(&lowered_arc),
            initial_basis: acc.best_basis.clone(),
            root_primals: acc.steering_primals.clone(),
            incumbent: acc.best_incumbent.clone(),
            round_index: round_idx,
            worker_stage_budget_sub_ticks: steering::par_root_round_lp_cap_sub_ticks(
                round_idx,
                mip_policy.search.budgets.root_stage_cap,
            ),
            root_lp_sub_ticks: root_lp_spent,
            heur_scheduler: Box::new(targets.heur_scheduler.clone()),
        });
        let planned_caps =
            worker_budget::par_root_planned_caps(&role_plan, env.cap_spec(dive_setup_sub_ticks));

        let cancel_owned = cancel.cloned();
        let run_worker = Arc::new(move |wid: clock::WorkerId, stop_cap: Option<u64>| {
            let role = role_plan
                .get(wid.index())
                .copied()
                .unwrap_or(search::RootTaskRole::DiveWorker);
            root_tasks::run_root_worker_task(wid, role, &env, stop_cap, cancel_owned.as_ref())
        });

        // The workers read one shared snapshot, so the split into waves never changes a result.
        let global_rem = search::remaining_work_sub_ticks(mip_policy, targets.global_clock);
        let mut round = merge::RoundMerge {
            req: req_in,
            targets: &mut *targets,
            acc: &mut acc,
            cut_loop: &mut cut_loop,
            cut_loop_settled: false,
            aux: None,
            infeasible: false,
        };
        let all_ran = waves::run_waves(
            waves::WaveSpec {
                execution,
                cancel,
                planned_caps: &planned_caps,
                global_rem,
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
        )?;
        let (aux_settlement, infeasible) = (round.aux, round.infeasible);

        if infeasible {
            return Ok(super::ParRootOutcome::Infeasible);
        }
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, targets.global_clock, cancel)
        {
            return Ok(stopped(reason, acc));
        }
        if !all_ran {
            return Ok(stopped(clock::StopReason::WorkLimit, acc));
        }

        // Adopt settled AuxSettlement cleanly if primary was unsettled (`aux_settle_adopt_settled`).
        let primary_settled = acc
            .last_lp_outcome
            .as_ref()
            .is_some_and(steering::is_outcome_settled);
        if !primary_settled
            && let Some((settlement, aux_rc)) = aux_settlement
            && mip_policy.lp_bridge.aux_settle_adopt_settled.is_on()
            && let Some(outcome) = settle::try_settle_or_adopt_aux(
                req_in,
                settle::AuxAdoptTargets {
                    primary_lp: &mut *targets.primary_lp,
                    global_clock: &mut *targets.global_clock,
                    det_clock: &mut *targets.det_clock,
                    delta: &mut *targets.delta,
                    observer: &mut *targets.observer,
                },
                settle::AuxAdoptState {
                    best_incumbent: &acc.best_incumbent,
                    best_safe_bound: &mut acc.best_safe_bound,
                    best_basis: &mut acc.best_basis,
                    settled_primals: &mut acc.settled_primals,
                    steering_primals: &mut acc.steering_primals,
                    last_lp_outcome: &mut acc.last_lp_outcome,
                    best_reduced_costs: &mut acc.best_reduced_costs,
                    cut_loop_lp: &mut cut_loop.lp,
                    cut_loop_advanced: &mut cut_loop.advanced,
                    candidate_ray: &acc.candidate_ray,
                },
                settlement,
                aux_rc,
            )?
        {
            return Ok(outcome);
        }
    }

    if cut_loop.advanced {
        if let Some(worker_lp) = cut_loop.lp {
            *targets.primary_lp = *worker_lp;
        } else if let Some(ref bas) = acc.best_basis {
            let _ = crate::load_basis_or_cold(targets.primary_lp, bas)?;
        }
    }

    if acc.candidate_ray.is_none()
        && !prob.boxed()
        && matches!(
            acc.last_lp_outcome,
            Some(session::LpOutcome::Optimal {
                safe_bound: None,
                ..
            })
        )
        && let Some(ray) = steering::detect_ray_budgeted(
            ctx,
            req_in.held_levels,
            targets.primary_lp.lowered(),
            mip_policy,
            cancel,
            (
                &mut *targets.global_clock,
                &mut *targets.det_clock,
                &mut *targets.delta,
            ),
        )?
    {
        acc.candidate_ray = Some(ray.clone());
        if acc.best_incumbent.is_some() {
            return Ok(super::ParRootOutcome::Unbounded {
                ray: Some(ray),
                incumbent: acc.best_incumbent.clone(),
                continuation: Box::new(continuation(acc)),
            });
        }
    }

    Ok(super::ParRootOutcome::ContinueToCuts(Box::new(
        continuation(acc),
    )))
}

fn stopped(reason: clock::StopReason, acc: super::ParRootState) -> super::ParRootOutcome {
    super::ParRootOutcome::Stopped {
        reason,
        best_dual_bound: acc.best_safe_bound,
        incumbent: acc.best_incumbent,
        candidate_ray: acc.candidate_ray,
    }
}

fn continuation(acc: super::ParRootState) -> super::ParRootContinuation {
    super::ParRootContinuation {
        primals: acc.settled_primals,
        steering_primals: acc.steering_primals,
        basis: acc.best_basis,
        safe_bound: acc.best_safe_bound,
        reduced_costs: acc.best_reduced_costs,
        incumbent: acc.best_incumbent,
        candidate_ray: acc.candidate_ray,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn primary_infeasible_requires_verified_farkas() {
        assert!(matches!(
            super::settle::settle_primary_infeasible_outcome(true),
            Some(super::super::ParRootOutcome::Infeasible)
        ));
        assert!(super::settle::settle_primary_infeasible_outcome(false).is_none());
    }

    #[test]
    fn detect_ray_budgeted_respects_stop_frame_and_records_root_lp_ticks() {
        use std::sync::Arc;

        use milp_core::problem::{builder, constraint, objective};
        use milp_core::{clock, domain, proof};
        use milp_model::kernel::metrics;
        use milp_model::lp_bridge::direct;
        use milp_model::policy;

        use crate::branch::state;

        let mut mb = builder::Builder::new();
        let x = mb
            .sided(
                milp_core::problem::column::Column::sided(
                    milp_core::problem::column::Side::Finite(0),
                    milp_core::problem::column::Side::Free,
                    milp_core::problem::column::Integrality::Continuous,
                )
                .expect("col"),
            )
            .expect("x");
        mb.add_linear_domain(
            vec![(x, 1)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, -1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lo"));

        // Zero remaining budget skips ray detection completely without advancing clocks.
        let mut zero_pol = policy::MipPolicy::default();
        zero_pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(1));
        let mut exhausted_global = clock::GlobalClock::new(zero_pol.execution.family_weights());
        let mut clk0 =
            clock::DetClock::new(clock::WorkerId::MAIN, zero_pol.execution.family_weights());
        clk0.record(clock::CounterFamily::Scan, 1);
        exhausted_global.absorb(&mut clk0);
        let mut det0 =
            clock::DetClock::new(clock::WorkerId::MAIN, zero_pol.execution.family_weights());
        let mut delta0 = metrics::MetricsDelta::new();
        let ray0 = super::steering::detect_ray_budgeted(
            &ctx,
            proof::HeldLevels::AllEarlier,
            &lowered,
            &zero_pol,
            None,
            (&mut exhausted_global, &mut det0, &mut delta0),
        )
        .expect("ray0");
        assert!(ray0.is_none());
        assert_eq!(
            delta0
                .phase_sub_ticks
                .get(metrics::Phase::RootLp.index())
                .copied(),
            Some(0)
        );

        // With available budget, ray ticks are recorded in RootLp and merged into GlobalClock.
        let pol = policy::MipPolicy::default();
        let mut global = clock::GlobalClock::new(pol.execution.family_weights());
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let ray = super::steering::detect_ray_budgeted(
            &ctx,
            proof::HeldLevels::AllEarlier,
            &lowered,
            &pol,
            None,
            (&mut global, &mut det, &mut delta),
        )
        .expect("ray");
        assert!(ray.is_some());
        let root_lp_ticks = delta
            .phase_sub_ticks
            .get(metrics::Phase::RootLp.index())
            .copied()
            .unwrap_or(0);
        assert_eq!(root_lp_ticks, global.cumulative_sub_ticks());
        assert!(root_lp_ticks > 0);
    }

    #[test]
    fn settle_cap_ignores_global_remaining_and_preserves_prefix_determinism() {
        use std::sync::Arc;

        use milp_core::clock;
        use milp_core::domain;
        use milp_core::problem::{builder, column, constraint, objective};
        use milp_model::lp_bridge::{completion_working, direct, session};
        use milp_model::policy;

        use crate as search;
        use crate::branch::state;

        // `settle_cap_from_policy` depends only on `root_stage_cap`, never on global remaining.
        let unlim_cap = super::settle::settle_cap_from_policy(None);
        assert_eq!(unlim_cap, policy::DetBudget::from_sub_ticks(u64::MAX / 4));
        let stage_cap = policy::DetBudget::from_ticks(512);
        assert_eq!(
            super::settle::settle_cap_from_policy(Some(stage_cap)),
            stage_cap
        );

        let mut mb = builder::Builder::new();
        let x = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).expect("x"))
            .expect("x");
        let y = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).expect("y"))
            .expect("y");
        mb.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 2), (y, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lo"));

        let run_settle = |global_rem: Option<u64>| {
            let pol = policy::MipPolicy::default();
            let mut lp = session::LpSession::from_lowered(Arc::clone(&lowered), pol.lp_bridge);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
            let settle_cap =
                super::settle::settle_cap_from_policy(pol.search.budgets.root_stage_cap);
            let dec = search::with_optional_stop_frame(&mut clk, global_rem, |active_clk| {
                completion_working::settle_primary_or_adopt_aux(
                    &mut lp,
                    policy::PositiveCount::const_new(64),
                    settle_cap,
                    None,
                    pol.lp_bridge.aux_settle_adopt_settled,
                    None,
                    active_clk,
                )
            })
            .expect("settle");
            (dec, clk.spent_sub_ticks())
        };

        let (dec_unlim, spent_unlim) = run_settle(None);
        assert!(matches!(
            dec_unlim,
            completion_working::SettleDecision::PrimaryOptimal { .. }
        ));
        let l2 = spent_unlim.saturating_mul(2).max(1);
        let (dec_l2, spent_l2) = run_settle(Some(l2));
        assert_eq!(dec_l2, dec_unlim);
        assert_eq!(spent_l2, spent_unlim);

        let (dec_l1, _spent_l1) = run_settle(Some(1));
        assert!(matches!(
            dec_l1,
            completion_working::SettleDecision::Unsolved(milp_simplex::solve::Cause::Budget)
        ));
    }
}
