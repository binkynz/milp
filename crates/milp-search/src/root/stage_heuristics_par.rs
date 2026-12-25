//! Concurrent Stage 4 role dispatch executed immediately after Pass 0 when multiple workers run.

use milp_core::clock;
use milp_heur::{self as heur, scheduler};

use super::budgets;
use super::heur_pass;
use super::parallel;
use super::schedule;
use super::stage_cuts;
use crate::{self as search, commit};

pub(super) struct ParallelDispatchParams<'a> {
    pub(super) stage4_roles: &'a [schedule::Stage4Role],
    pub(super) root_lp_ref: u64,
    pub(super) remaining_root_cap: Option<u64>,
    pub(super) lns_prior: scheduler::LnsCostPrior,
    pub(super) lns_cap: u64,
    pub(super) lp_comp_cap: u64,
    pub(super) lp_role_setup_sub: u64,
}

pub(super) struct ParallelProgress {
    pub(super) completed_mask: u8,
    pub(super) stage_used: u64,
    pub(super) stage4_comp_used: u64,
    pub(super) parallel_pass_done: bool,
}

pub(super) enum ParallelDispatchOutcome {
    Continue,
    BreakPhase,
    Stop(clock::StopReason),
    EarlyReturn(Box<super::RootStageOutcome>),
}

pub(super) fn maybe_dispatch_parallel_stage4(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    entry: &mut stage_cuts::Stage4Entry,
    params: ParallelDispatchParams<'_>,
    prog: &mut ParallelProgress,
) -> Result<ParallelDispatchOutcome, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let km = &ctx.problems.kernel_model;
    let active_level = ctx.objective.active_level;
    let role_policy = &mip_policy.search.root_roles;

    let post_p0_gap = budgets::rel_gap_ratio(entry.root_lb.as_ref(), rmut.best_incumbent.as_ref());
    let closed_after_p0 = matches!(
        (&entry.root_lb, rmut.best_incumbent.as_ref()),
        (Some(lb), Some(inc)) if *lb >= inc.point.objective
    );
    let post_p0_scale = budgets::smooth_gap_scale_from_ratio(post_p0_gap);
    let post_p0_budgets =
        budgets::compute_stage4_budgets(params.root_lp_ref, params.remaining_root_cap);
    let post_p0_phase_cap = budgets::effective_stage4_phase_cap(
        &post_p0_budgets,
        post_p0_scale,
        rmut.best_incumbent.is_some(),
        entry.resume.root_heur_spent,
        params.remaining_root_cap,
    );
    let rem_after_p0 = post_p0_phase_cap.saturating_sub(prog.stage_used);
    if closed_after_p0 || rem_after_p0 == 0 {
        return Ok(ParallelDispatchOutcome::BreakPhase);
    }

    // Dispatch the independent roles concurrently, each with exactly the share
    // it would receive on the main thread; the remaining roles continue afterward.
    let lns_need = schedule::stage4_role_rules(
        schedule::Stage4PassKind::LnsRens,
        schedule::IncumbentPresence::of(rmut.best_incumbent.as_ref()),
        entry.suite_driver.pool.entries().len(),
        &mip_policy.heur.submip,
    )
    .map_or(0, |rules| {
        schedule::lns_useful_need_sub_ticks(
            rmut.heur_scheduler,
            params.lns_prior,
            rules,
            &mip_policy.heur.submip,
        )
    });
    if !budgets::should_dispatch_parallel_stage4(
        rmut.best_incumbent.is_some(),
        rem_after_p0,
        lns_need,
    ) {
        return Ok(ParallelDispatchOutcome::Continue);
    }

    for vi in rmut.verified_incumbents.iter() {
        if let Some(crushed) = commit::crush_incumbent_for_pool(ctx, vi) {
            entry.suite_driver.pool.insert(km, crushed);
        }
    }
    let roles = schedule::stage4_concurrent_roles(schedule::Stage4ConcurrentRoleInput {
        order: params.stage4_roles,
        roles: role_policy,
        incumbent: schedule::IncumbentPresence::of(rmut.best_incumbent.as_ref()),
        completed_mask: prog.completed_mask,
        lns_cap: params.lns_cap,
        pool_len: entry.suite_driver.pool.entries().len(),
        phase_cap: post_p0_phase_cap,
        rem_phase: rem_after_p0,
        rem_trailing: budgets::stage4_role_phase_cap(
            schedule::Stage4PassKind::Jump,
            &post_p0_budgets,
            post_p0_scale,
            rmut.best_incumbent.is_some(),
            entry.resume.root_heur_spent,
            params.remaining_root_cap,
        )
        .saturating_sub(prog.stage_used),
        w_ref: post_p0_budgets.w_ref,
        lns_cost: schedule::LnsRoleCost {
            sched: rmut.heur_scheduler,
            prior: params.lns_prior,
            submip: &mip_policy.heur.submip,
        },
        setup_sub: params.lp_role_setup_sub,
    });
    let pool_snapshot: Vec<heur::PrimalCandidate> = entry
        .suite_driver
        .pool
        .entries()
        .iter()
        .map(|e| e.candidate.clone())
        .collect();
    let warm_b = entry
        .warm_heur_basis
        .clone()
        .or_else(|| entry.root_basis.clone());
    let best_inc_snap = rmut.best_incumbent.clone();
    let post_p0_max_comp =
        budgets::stage4_completion_cap_sub(post_p0_phase_cap, params.lp_comp_cap);
    let rem_stage4_comp = post_p0_max_comp.saturating_sub(prog.stage4_comp_used);
    let par_spend = parallel::run_parallel_stage4_workers(
        parallel::Stage4ParallelContext {
            ctx,
            mip_policy,
            execution: rctx.execution,
            exact_held: rctx.exact_held,
            cancel: rctx.cancel,
            relax: parallel::Stage4Relaxation {
                lowered: &entry.lowered,
                warm_basis: warm_b.as_ref(),
                final_primals: entry.final_primals.as_ref(),
                root_lb: entry.root_lb.as_ref(),
                best_incumbent: best_inc_snap.as_ref(),
            },
            plan: parallel::Stage4WorkPlan {
                pool_entries: &pool_snapshot,
                roles: &roles,
                w_ref: post_p0_budgets.w_ref,
                rem_stage4_comp,
                remaining_root_cap: params.remaining_root_cap,
            },
        },
        heur_pass::RootIncumbentTargets {
            suite: &mut entry.suite_driver,
            heur_scheduler: rmut.heur_scheduler,
            heur_delta: rmut.heur_delta,
            best: rmut.best_incumbent,
            verified: rmut.verified_incumbents,
            observer: &mut *rmut.observer,
        },
        (rmut.global_clock, rmut.global_metrics),
    )?;
    prog.stage_used = prog
        .stage_used
        .saturating_add(par_spend.total_spent_sub_ticks);
    prog.stage4_comp_used = prog
        .stage4_comp_used
        .saturating_add(par_spend.comp_spent_sub_ticks);
    let stop_reason = match search::check_budget(mip_policy, rmut.global_clock, rctx.cancel) {
        clock::CheckOutcome::Stop(reason) => Some(reason),
        clock::CheckOutcome::Continue if par_spend.hit_global_stop => {
            Some(clock::StopReason::WorkLimit)
        }
        clock::CheckOutcome::Continue | _ => None,
    };
    if !par_spend.hit_global_stop
        && !matches!(stop_reason, Some(clock::StopReason::Cancelled))
        && par_spend.ran_roles
    {
        for role in &roles {
            prog.completed_mask |= role.kind.mask_bit();
        }
        prog.parallel_pass_done = true;
    }
    if let Some(reason) = stop_reason {
        return Ok(ParallelDispatchOutcome::Stop(reason));
    }
    if let Some(ref inc) = *rmut.best_incumbent
        && let Some(ref ray) = *rmut.candidate_ray
        && let Some(orig_ray) = heur_pass::try_certify_unbounded_at_incumbent(
            ctx,
            active_level,
            Some(ray),
            inc,
            rctx.held_levels,
            (mip_policy, rctx.cancel),
            (rmut.main_clk, rmut.global_clock),
        )?
    {
        return Ok(ParallelDispatchOutcome::EarlyReturn(Box::new(
            super::RootStageOutcome::Unbounded {
                ray: Some(orig_ray),
                incumbent: Some(inc.clone()),
            },
        )));
    }
    if let (Some(lb), Some(inc)) = (&entry.root_lb, rmut.best_incumbent.as_ref())
        && *lb >= inc.point.objective
        && !rctx.has_frac_lazy
    {
        return Ok(ParallelDispatchOutcome::EarlyReturn(Box::new(
            super::RootStageOutcome::Optimal {
                dual_bound: inc.point.objective.clone(),
                incumbent: inc.clone(),
                root_reduced_costs: heur_pass::build_safe_reduced_cost_table(
                    ctx,
                    entry.root_rc_raw.as_ref(),
                    rmut.fixings,
                    &entry.before_lp_fixings,
                ),
            },
        )));
    }

    Ok(ParallelDispatchOutcome::Continue)
}
