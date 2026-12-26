//! Concurrent Stage 4 role dispatch executed immediately after Pass 0 when multiple workers run.

use milp_core::clock;
use milp_heur::{self as heur, scheduler};

use super::budgets;
use super::heur_pass;
use super::parallel;
use super::schedule;
use super::stage_cuts;
use super::stage_heuristics::{Stage4Plan, Stage4Step};
use crate::{self as search, commit};

/// What Pass 0 left of the phase, priced at the gap it reached.
struct PostPass0 {
    budgets: budgets::Stage4Budgets,
    gap_scale: f64,
    phase_cap: u64,
    remaining: u64,
}

impl PostPass0 {
    fn price(
        rmut: &super::RootStageMut<'_>,
        entry: &stage_cuts::Stage4Entry,
        plan: &Stage4Plan,
    ) -> Self {
        let gap = budgets::rel_gap_ratio(entry.root_lb.as_ref(), rmut.best_incumbent.as_ref());
        let gap_scale = budgets::smooth_gap_scale_from_ratio(gap);
        let budgets = budgets::compute_stage4_budgets(plan.root_lp_ref, plan.remaining_root_cap);
        let phase_cap = budgets::effective_stage4_phase_cap(
            &budgets,
            gap_scale,
            rmut.best_incumbent.is_some(),
            entry.resume.root_heur_spent,
            plan.remaining_root_cap,
        );

        Self {
            budgets,
            gap_scale,
            phase_cap,
            remaining: phase_cap.saturating_sub(entry.resume.stage_used),
        }
    }
}

pub(super) fn maybe_dispatch_parallel_stage4(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    entry: &mut stage_cuts::Stage4Entry,
    plan: &Stage4Plan,
    lns_prior: scheduler::LnsCostPrior,
) -> Result<Stage4Step, search::SearchError> {
    let ctx = rctx.ctx;
    let submip = &rctx.mip_policy.heur.submip;
    let closed_after_p0 = rmut.gap_closed(entry.root_lb.as_ref());
    let post_p0 = PostPass0::price(rmut, entry, plan);
    if closed_after_p0 || post_p0.remaining == 0 {
        return Ok(Stage4Step::EndPhase);
    }

    // Dispatch the independent roles concurrently, each with exactly the share
    // it would receive on the main thread; the remaining roles continue afterward.
    let lns_need = schedule::stage4_role_rules(
        schedule::Stage4PassKind::LnsRens,
        schedule::IncumbentPresence::of(rmut.best_incumbent.as_ref()),
        entry.suite_driver.pool.entries().len(),
        submip,
    )
    .map_or(0, |rules| {
        schedule::lns_useful_need_sub_ticks(rmut.heur_scheduler, lns_prior, rules, submip)
    });
    if !budgets::should_dispatch_parallel_stage4(
        rmut.best_incumbent.is_some(),
        post_p0.remaining,
        lns_need,
    ) {
        return Ok(Stage4Step::Continue);
    }

    for vi in rmut.verified_incumbents.iter() {
        if let Some(crushed) = commit::crush_incumbent_for_pool(ctx, vi) {
            entry
                .suite_driver
                .pool
                .insert(&ctx.problems.kernel_model, crushed);
        }
    }
    let roles = concurrent_roles(rctx, rmut, entry, plan, &post_p0, lns_prior);
    let par_spend = dispatch_roles(rctx, rmut, entry, plan, &post_p0, &roles)?;
    if let Some(reason) = settle_spend(rctx, rmut, entry, &roles, par_spend) {
        return Ok(Stage4Step::Stop(reason));
    }

    Ok(rmut
        .settle(
            rctx,
            entry.root_lb.as_ref(),
            entry.root_rc_raw.as_ref(),
            &entry.before_lp_fixings,
        )?
        .map_or(Stage4Step::Continue, |out| {
            Stage4Step::EarlyReturn(Box::new(out))
        }))
}

/// Roles of the batch, each with its main-thread share of the phase.
fn concurrent_roles(
    rctx: &super::RootStageCtx<'_>,
    rmut: &super::RootStageMut<'_>,
    entry: &stage_cuts::Stage4Entry,
    plan: &Stage4Plan,
    post_p0: &PostPass0,
    lns_prior: scheduler::LnsCostPrior,
) -> Vec<schedule::Stage4WorkerRole> {
    schedule::stage4_concurrent_roles(schedule::Stage4ConcurrentRoleInput {
        order: &plan.roles,
        roles: &rctx.mip_policy.search.root_roles,
        incumbent: schedule::IncumbentPresence::of(rmut.best_incumbent.as_ref()),
        completed_mask: entry.resume.completed_mask,
        lns_cap: plan.lns_cap,
        pool_len: entry.suite_driver.pool.entries().len(),
        phase_cap: post_p0.phase_cap,
        rem_phase: post_p0.remaining,
        rem_trailing: budgets::stage4_role_phase_cap(
            schedule::Stage4PassKind::Jump,
            &post_p0.budgets,
            post_p0.gap_scale,
            rmut.best_incumbent.is_some(),
            entry.resume.root_heur_spent,
            plan.remaining_root_cap,
        )
        .saturating_sub(entry.resume.stage_used),
        w_ref: post_p0.budgets.w_ref,
        lns_cost: schedule::LnsRoleCost {
            sched: rmut.heur_scheduler,
            prior: lns_prior,
            submip: &rctx.mip_policy.heur.submip,
        },
        setup_sub: plan.lp_role_setup_sub,
    })
}

/// Runs `roles` on the workers from one snapshot of the pool, basis, and incumbent.
fn dispatch_roles(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    entry: &mut stage_cuts::Stage4Entry,
    plan: &Stage4Plan,
    post_p0: &PostPass0,
    roles: &[schedule::Stage4WorkerRole],
) -> Result<parallel::Stage4ParallelSpend, search::SearchError> {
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
    let max_comp = budgets::stage4_completion_cap_sub(post_p0.phase_cap, plan.lp_comp_cap);

    parallel::run_parallel_stage4_workers(
        parallel::Stage4ParallelContext {
            ctx: rctx.ctx,
            mip_policy: rctx.mip_policy,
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
                roles,
                w_ref: post_p0.budgets.w_ref,
                rem_stage4_comp: max_comp.saturating_sub(entry.resume.comp_used),
                remaining_root_cap: plan.remaining_root_cap,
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
    )
}

/// Adds the batch to the stage's progress, marking its roles complete unless a limit cut it
/// short, and returns the reason to stop.
fn settle_spend(
    rctx: &super::RootStageCtx<'_>,
    rmut: &super::RootStageMut<'_>,
    entry: &mut stage_cuts::Stage4Entry,
    roles: &[schedule::Stage4WorkerRole],
    par_spend: parallel::Stage4ParallelSpend,
) -> Option<clock::StopReason> {
    let resume = &mut entry.resume;
    resume.stage_used = resume
        .stage_used
        .saturating_add(par_spend.total_spent_sub_ticks);
    resume.comp_used = resume
        .comp_used
        .saturating_add(par_spend.comp_spent_sub_ticks);
    let stop_reason = match search::check_budget(rctx.mip_policy, rmut.global_clock, rctx.cancel) {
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
        for role in roles {
            resume.completed_mask |= role.kind.mask_bit();
        }
        resume.parallel_done = true;
    }

    stop_reason
}
