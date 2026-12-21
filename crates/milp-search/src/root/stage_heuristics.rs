//! Stage 4 of Node 0: work-anchored root primal heuristic suite and parallel role dispatch.

use milp_core::{clock, space};
use milp_exact::number;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::metrics;
use milp_model::policy;

use super::budgets::{
    compute_stage4_budgets, effective_stage4_phase_cap, rel_gap_ratio, root_completion_cap_sub,
    root_heur_regime, root_lp_reference_sub, rounding_price_sub, smooth_gap_scale_from_ratio,
    stage4_completion_cap_sub,
};
use super::heur_pass::{
    RootHeurPassContext, RootIncumbentTargets, build_safe_reduced_cost_table, run_root_heur_pass,
    try_certify_unbounded_at_incumbent,
};
use super::schedule::{
    IncumbentPresence, Stage4PassKind, Stage4ShareInput, lns_useful_need_sub_ticks,
    lp_role_setup_sub_ticks, stage4_pass0_rules, stage4_role_order, stage4_role_rules,
    stage4_role_share,
};
use super::stage_cuts::Stage4Entry;
use super::stage_heuristics_par::{
    ParallelDispatchOutcome, ParallelDispatchParams, ParallelProgress,
    maybe_dispatch_parallel_stage4,
};
use super::{RootResumePoint, RootStageCtx, RootStageMut, RootStageOutcome, SuspendedRootStage};
use crate::{self as search, commit, epoch};

pub(super) enum HeuristicsStageOutcome {
    ContinueToHandoff(Box<Stage4Entry>),
    EarlyReturn(Box<RootStageOutcome>),
}

pub(super) fn run_stage_heuristics(
    rctx: &RootStageCtx<'_>,
    rmut: &mut RootStageMut<'_>,
    mut entry: Stage4Entry,
) -> Result<HeuristicsStageOutcome, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let prob = &ctx.problems.problem;
    let km = &ctx.problems.kernel_model;
    let st = &ctx.problems.structure;
    let active_level = ctx.objective.active_level;

    entry
        .suite_driver
        .adopt_completion_account(std::mem::take(rmut.resumed_completion));
    entry.suite_driver.scheduler = rmut.heur_scheduler.clone();
    let relaxed_opt = entry
        .final_primals
        .as_ref()
        .map(|prims| space::Relaxed::new(prims.clone()));
    let has_lp = relaxed_opt.is_some();
    let is_minimal_root_init = rctx
        .root_stage_cap_sub
        .is_some_and(|cap| cap <= policy::DetBudget::from_ticks(1).sub_ticks());
    let remaining_root_cap = rctx
        .root_stage_cap_sub
        .map(|cap| cap.saturating_sub(entry.resume.root_heur_spent));

    // Stage 4: Work-anchored Root Primal Heuristic Suite tiered by optimality gap.
    // Always allow Pass 0 when gap > 0 (even below 1%), reserving the < 1% skip for pass_id > 0.
    let has_positive_gap = match (&entry.root_lb, rmut.best_incumbent.as_ref()) {
        (Some(lb), Some(inc)) => *lb < inc.point.objective,
        _ => true,
    };
    let mut stage4_stop: Option<(clock::StopReason, u8, u64, u64, bool)> = None;
    if mip_policy.heur.enabled.is_on()
        && !(is_minimal_root_init && has_lp && rmut.best_incumbent.is_some())
        && has_positive_gap
        && remaining_root_cap != Some(0)
    {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, rmut.global_clock, rctx.cancel)
        {
            stage4_stop = Some((
                reason,
                entry.resume.completed_mask,
                entry.resume.stage_used,
                entry.resume.comp_used,
                entry.resume.parallel_done,
            ));
        }
        if stage4_stop.is_none() {
            entry.suite_driver.set_warm_basis(
                entry
                    .warm_heur_basis
                    .clone()
                    .or_else(|| entry.root_basis.clone()),
            );
            entry.suite_driver.set_root_row_duals(
                entry
                    .primary_lp_opt
                    .as_deref_mut()
                    .and_then(|lp| lp.row_duals(prob)),
            );
            entry.suite_driver.set_dual_bound(
                entry
                    .root_lb
                    .as_ref()
                    .map(number::Rational::to_f64_lossy)
                    .filter(|v| v.is_finite()),
            );
            if let Some(ref inc) = *rmut.best_incumbent
                && let Some(crushed) = commit::crush_incumbent_for_pool(ctx, inc)
            {
                entry.suite_driver.pool.insert(km, crushed);
            }

            let root_lp_ref =
                root_lp_reference_sub(rmut.global_metrics, km, rctx.prior_root_lp_sub_ticks);
            let pass0_rules =
                stage4_pass0_rules(IncumbentPresence::of(rmut.best_incumbent.as_ref()));
            let root_lb_for_pass = entry.root_lb.clone();
            let mut primary_lp_opt = entry.primary_lp_opt.take();
            let mut run_stage4_pass = |pass_cap_raw: u64,
                                       comp_cap_for_pass: u64,
                                       selected_rules: &[heur::RuleFamily],
                                       targets: RootIncumbentTargets<'_>,
                                       (global_clk, global_mets, local_clk): (
                &mut clock::GlobalClock,
                &mut metrics::Metrics,
                &mut clock::DetClock,
            )|
             -> Result<(bool, u64), search::SearchError> {
                let cap = remaining_root_cap
                    .map_or(pass_cap_raw, |c| pass_cap_raw.min(c.max(1)))
                    .max(1);
                let search_regime = root_heur_regime(
                    root_lb_for_pass.as_ref(),
                    targets.best.as_ref(),
                    global_mets,
                    targets.heur_scheduler,
                );
                run_root_heur_pass(
                    &RootHeurPassContext {
                        ctx,
                        mip_policy,
                        km,
                        st,
                        relaxation: relaxed_opt.as_ref(),
                        exact_held: rctx.exact_held,
                        search_regime,
                        pass_cap: cap,
                        completion_headroom_cap: if remaining_root_cap.is_none() {
                            comp_cap_for_pass
                        } else {
                            0
                        },
                        selected_rules,
                        cancel: rctx.cancel,
                    },
                    targets,
                    primary_lp_opt.as_deref_mut(),
                    (global_clk, global_mets, local_clk),
                )
            };

            let lns_cap = mip_policy.heur.submip.submip_work_cap.sub_ticks();
            let lp_comp_cap = root_completion_cap_sub(&mip_policy.lp_bridge);
            // Pass-0 search shares are bounded by priced sweeps: rounding sweeps once per
            // polarity mode, each constructive rule once, and one sweep call is the least useful
            // share. Completion work comes from the phase pool instead.
            let weights = mip_policy.execution.family_weights();
            let rounding_price = rounding_price_sub(km, weights);
            let sweep_call = epoch::TreeRuleCosts::for_model(km, weights).sweep_call_sub_ticks(1);
            let constructive_price = sweep_call.saturating_mul(
                u64::try_from(pass0_rules.len().saturating_sub(1)).unwrap_or(u64::MAX),
            );
            let mut completed_mask = entry.resume.completed_mask;
            let mut stage_used = entry.resume.stage_used;
            let mut stage4_comp_used = entry.resume.comp_used;
            let mut parallel_pass_done = entry.resume.parallel_done;

            // Smooth continuous gap-and-ROI-scaled Stage 4 role schedule: the constructive group
            // runs first; without an incumbent, fast primal finders (Jump, DiveFractional, Pump)
            // precede RENS, and with one, RINS/Proximity run early. Every role is sized from the
            // same phase anchor whether it runs here or on a concurrent worker.
            let num_workers = usize::from(rctx.execution.workers().get()).max(1);
            let role_policy = &mip_policy.search.root_roles;
            let lp_role_setup_sub =
                lp_role_setup_sub_ticks(&mip_policy.execution.family_weights(), km);
            let stage4_roles =
                stage4_role_order(IncumbentPresence::of(rmut.best_incumbent.as_ref()));

            for role in stage4_roles {
                let pass_kind = role.kind;
                if (completed_mask & pass_kind.mask_bit()) != 0 {
                    continue;
                }
                if let clock::CheckOutcome::Stop(reason) =
                    search::check_budget(mip_policy, rmut.global_clock, rctx.cancel)
                {
                    stage4_stop = Some((
                        reason,
                        completed_mask,
                        stage_used,
                        stage4_comp_used,
                        parallel_pass_done,
                    ));
                    break;
                }
                if let (Some(lb), Some(inc)) = (&entry.root_lb, rmut.best_incumbent.as_ref())
                    && *lb >= inc.point.objective
                    && !rctx.has_frac_lazy
                {
                    return Ok(HeuristicsStageOutcome::EarlyReturn(Box::new(
                        RootStageOutcome::Optimal {
                            dual_bound: inc.point.objective.clone(),
                            incumbent: inc.clone(),
                            root_reduced_costs: build_safe_reduced_cost_table(
                                ctx,
                                entry.root_rc_raw.as_ref(),
                                rmut.fixings,
                                &entry.before_lp_fixings,
                            ),
                        },
                    )));
                }
                if role.needs_lp && !has_lp {
                    completed_mask |= pass_kind.mask_bit();
                    continue;
                }
                let rel_gap = rel_gap_ratio(entry.root_lb.as_ref(), rmut.best_incumbent.as_ref());
                if pass_kind != Stage4PassKind::Constructive && rel_gap.is_some_and(|g| g <= 0.0) {
                    break;
                }
                let gap_scale = smooth_gap_scale_from_ratio(rel_gap);
                let budgets = compute_stage4_budgets(root_lp_ref, remaining_root_cap);
                entry.suite_driver.set_lp_cost_hint_sub_ticks(budgets.w_ref);
                // Same reference the suite prices its per-rule grants from.
                let lns_prior = scheduler::LnsCostPrior::for_model(
                    &mip_policy.execution.family_weights(),
                    km,
                    rmut.global_metrics
                        .phase_sub_ticks(metrics::Phase::RootLp)
                        .max(budgets.w_ref),
                );
                let phase_cap = effective_stage4_phase_cap(
                    &budgets,
                    gap_scale,
                    rmut.best_incumbent.is_some(),
                    entry.resume.root_heur_spent,
                    remaining_root_cap,
                );
                // Completion work shares half of the phase, bounded by `lp_comp_cap` so giant root
                // LPs cannot let completion LP solves starve tree search or node-1 dual bounds.
                let max_stage4_comp = stage4_completion_cap_sub(phase_cap, lp_comp_cap);
                let pass_comp_cap = max_stage4_comp.saturating_sub(stage4_comp_used);

                if pass_kind == Stage4PassKind::Constructive {
                    let pass0_min = sweep_call;
                    let eff_pass0_min = remaining_root_cap.map_or(pass0_min, |c| pass0_min.min(c));
                    let rem_phase0 = phase_cap.max(eff_pass0_min).saturating_sub(stage_used);
                    if rem_phase0 == 0 {
                        completed_mask |= pass_kind.mask_bit();
                        continue;
                    }
                    let pass0_share = stage4_role_share(Stage4ShareInput {
                        roles: role_policy,
                        kind: pass_kind,
                        incumbent: IncumbentPresence::of(rmut.best_incumbent.as_ref()),
                        phase_cap,
                        w_ref: budgets.w_ref,
                        lns_cap,
                        setup_sub: lp_role_setup_sub,
                    })
                    .max(eff_pass0_min)
                    .min(rem_phase0)
                    .max(1);
                    if has_lp {
                        let (rounding_slice, constructive_slice) = pass0_rules.split_at(1);
                        let rounding_share = rounding_price.min(pass0_share).max(1);
                        let (_, r_spent) = run_stage4_pass(
                            rounding_share,
                            pass_comp_cap,
                            rounding_slice,
                            RootIncumbentTargets {
                                suite: &mut entry.suite_driver,
                                heur_scheduler: rmut.heur_scheduler,
                                heur_delta: rmut.heur_delta,
                                best: rmut.best_incumbent,
                                verified: rmut.verified_incumbents,
                                observer: &mut *rmut.observer,
                            },
                            (rmut.global_clock, rmut.global_metrics, rmut.main_clk),
                        )?;
                        let r_comp = r_spent.saturating_sub(rounding_share);
                        stage_used = stage_used.saturating_add(r_spent);
                        stage4_comp_used = stage4_comp_used.saturating_add(r_comp);
                        if let Some(ref inc) = *rmut.best_incumbent
                            && let Some(ref ray) = *rmut.candidate_ray
                            && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                                ctx,
                                active_level,
                                Some(ray),
                                inc,
                                rctx.held_levels,
                                (mip_policy, rctx.cancel),
                                (rmut.main_clk, rmut.global_clock),
                            )
                        {
                            return Ok(HeuristicsStageOutcome::EarlyReturn(Box::new(
                                RootStageOutcome::Unbounded {
                                    ray: Some(orig_ray),
                                    incumbent: Some(inc.clone()),
                                },
                            )));
                        }
                        if let (Some(lb), Some(inc)) =
                            (&entry.root_lb, rmut.best_incumbent.as_ref())
                            && *lb >= inc.point.objective
                            && !rctx.has_frac_lazy
                        {
                            return Ok(HeuristicsStageOutcome::EarlyReturn(Box::new(
                                RootStageOutcome::Optimal {
                                    dual_bound: inc.point.objective.clone(),
                                    incumbent: inc.clone(),
                                    root_reduced_costs: build_safe_reduced_cost_table(
                                        ctx,
                                        entry.root_rc_raw.as_ref(),
                                        rmut.fixings,
                                        &entry.before_lp_fixings,
                                    ),
                                },
                            )));
                        }
                        if let Some(ref inc) = *rmut.best_incumbent
                            && let Some(ref ray) = *rmut.candidate_ray
                            && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                                ctx,
                                active_level,
                                Some(ray),
                                inc,
                                rctx.held_levels,
                                (mip_policy, rctx.cancel),
                                (rmut.main_clk, rmut.global_clock),
                            )
                        {
                            return Ok(HeuristicsStageOutcome::EarlyReturn(Box::new(
                                RootStageOutcome::Unbounded {
                                    ray: Some(orig_ray),
                                    incumbent: Some(inc.clone()),
                                },
                            )));
                        }
                        if let (Some(lb), Some(inc)) =
                            (&entry.root_lb, rmut.best_incumbent.as_ref())
                            && *lb >= inc.point.objective
                        {
                            break;
                        }
                        if let clock::CheckOutcome::Stop(reason) =
                            search::check_budget(mip_policy, rmut.global_clock, rctx.cancel)
                        {
                            completed_mask |= pass_kind.mask_bit();
                            stage4_stop = Some((
                                reason,
                                completed_mask,
                                stage_used,
                                stage4_comp_used,
                                parallel_pass_done,
                            ));
                            break;
                        }
                        let rem_constructive = pass0_share
                            .saturating_sub(r_spent.min(rounding_share))
                            .min(constructive_price)
                            .min(phase_cap.max(eff_pass0_min).saturating_sub(stage_used));
                        if rem_constructive > 0 && !constructive_slice.is_empty() {
                            let rem_comp_after_r = pass_comp_cap
                                .saturating_sub(r_comp)
                                .min(max_stage4_comp.saturating_sub(stage4_comp_used));
                            let (_, c_spent) = run_stage4_pass(
                                rem_constructive,
                                rem_comp_after_r,
                                constructive_slice,
                                RootIncumbentTargets {
                                    suite: &mut entry.suite_driver,
                                    heur_scheduler: rmut.heur_scheduler,
                                    heur_delta: rmut.heur_delta,
                                    best: rmut.best_incumbent,
                                    verified: rmut.verified_incumbents,
                                    observer: &mut *rmut.observer,
                                },
                                (rmut.global_clock, rmut.global_metrics, rmut.main_clk),
                            )?;
                            let c_comp = c_spent.saturating_sub(rem_constructive);
                            stage_used = stage_used.saturating_add(c_spent);
                            stage4_comp_used = stage4_comp_used.saturating_add(c_comp);
                        }
                    } else {
                        let p0_cap = pass0_share.min(constructive_price).max(1);
                        let (_, c_spent) = run_stage4_pass(
                            p0_cap,
                            pass_comp_cap,
                            pass0_rules.get(1..).unwrap_or(&[]),
                            RootIncumbentTargets {
                                suite: &mut entry.suite_driver,
                                heur_scheduler: rmut.heur_scheduler,
                                heur_delta: rmut.heur_delta,
                                best: rmut.best_incumbent,
                                verified: rmut.verified_incumbents,
                                observer: &mut *rmut.observer,
                            },
                            (rmut.global_clock, rmut.global_metrics, rmut.main_clk),
                        )?;
                        let p0_comp = c_spent.saturating_sub(p0_cap);
                        stage_used = stage_used.saturating_add(c_spent);
                        stage4_comp_used = stage4_comp_used.saturating_add(p0_comp);
                    }
                    completed_mask |= pass_kind.mask_bit();
                    if let clock::CheckOutcome::Stop(reason) =
                        search::check_budget(mip_policy, rmut.global_clock, rctx.cancel)
                    {
                        stage4_stop = Some((
                            reason,
                            completed_mask,
                            stage_used,
                            stage4_comp_used,
                            parallel_pass_done,
                        ));
                        break;
                    }
                    if num_workers > 1 && !is_minimal_root_init && has_lp && !parallel_pass_done {
                        let mut prog = ParallelProgress {
                            completed_mask,
                            stage_used,
                            stage4_comp_used,
                            parallel_pass_done,
                        };
                        let par_out = maybe_dispatch_parallel_stage4(
                            rctx,
                            rmut,
                            &mut entry,
                            ParallelDispatchParams {
                                stage4_roles: &stage4_roles,
                                root_lp_ref,
                                remaining_root_cap,
                                lns_prior,
                                lns_cap,
                                lp_comp_cap,
                                lp_role_setup_sub,
                            },
                            &mut prog,
                        )?;
                        completed_mask = prog.completed_mask;
                        stage_used = prog.stage_used;
                        stage4_comp_used = prog.stage4_comp_used;
                        parallel_pass_done = prog.parallel_pass_done;
                        match par_out {
                            ParallelDispatchOutcome::Continue => {}
                            ParallelDispatchOutcome::BreakPhase => break,
                            ParallelDispatchOutcome::Stop(reason) => {
                                stage4_stop = Some((
                                    reason,
                                    completed_mask,
                                    stage_used,
                                    stage4_comp_used,
                                    parallel_pass_done,
                                ));
                                break;
                            }
                            ParallelDispatchOutcome::EarlyReturn(out) => {
                                return Ok(HeuristicsStageOutcome::EarlyReturn(out));
                            }
                        }
                    }
                    continue;
                }

                let rem_phase = phase_cap.saturating_sub(stage_used);
                if rem_phase == 0 {
                    break;
                }

                let incumbent_now = IncumbentPresence::of(rmut.best_incumbent.as_ref());
                let Some(rules) = stage4_role_rules(
                    pass_kind,
                    incumbent_now,
                    entry.suite_driver.pool.entries().len(),
                    &mip_policy.heur.submip,
                ) else {
                    completed_mask |= pass_kind.mask_bit();
                    continue;
                };
                let raw_share = stage4_role_share(Stage4ShareInput {
                    roles: role_policy,
                    kind: pass_kind,
                    incumbent: incumbent_now,
                    phase_cap,
                    w_ref: budgets.w_ref,
                    lns_cap,
                    setup_sub: lp_role_setup_sub,
                })
                .min(rem_phase);
                // A sub-MIP role gets at least one useful call of its cheapest rule, or is skipped.
                let raw_share = if pass_kind.is_lns() {
                    let need = lns_useful_need_sub_ticks(
                        rmut.heur_scheduler,
                        lns_prior,
                        rules,
                        &mip_policy.heur.submip,
                    );
                    if need > rem_phase {
                        completed_mask |= pass_kind.mask_bit();
                        continue;
                    }
                    raw_share.max(need)
                } else {
                    raw_share
                };
                if raw_share == 0 {
                    completed_mask |= pass_kind.mask_bit();
                    continue;
                }
                let (_, spent) = run_stage4_pass(
                    raw_share,
                    pass_comp_cap,
                    rules,
                    RootIncumbentTargets {
                        suite: &mut entry.suite_driver,
                        heur_scheduler: rmut.heur_scheduler,
                        heur_delta: rmut.heur_delta,
                        best: rmut.best_incumbent,
                        verified: rmut.verified_incumbents,
                        observer: &mut *rmut.observer,
                    },
                    (rmut.global_clock, rmut.global_metrics, rmut.main_clk),
                )?;
                let pass_comp = spent.saturating_sub(raw_share);
                stage_used = stage_used.saturating_add(spent);
                stage4_comp_used = stage4_comp_used.saturating_add(pass_comp);
                if spent > 0 {
                    completed_mask |= pass_kind.mask_bit();
                }
                if let clock::CheckOutcome::Stop(reason) =
                    search::check_budget(mip_policy, rmut.global_clock, rctx.cancel)
                {
                    stage4_stop = Some((
                        reason,
                        completed_mask,
                        stage_used,
                        stage4_comp_used,
                        parallel_pass_done,
                    ));
                    break;
                }
            }
            entry.primary_lp_opt = primary_lp_opt;
        }
    }

    if let Some((reason, stage4_completed_mask, stage_used, stage4_comp_used, parallel_pass_done)) =
        stage4_stop
    {
        let rc_table = build_safe_reduced_cost_table(
            ctx,
            entry.root_rc_raw.as_ref(),
            rmut.fixings,
            &entry.before_lp_fixings,
        );
        let root_lb_ret = entry.root_lb.clone();
        let suspended = Some(Box::new(SuspendedRootStage {
            point: RootResumePoint::Stage4 {
                before_lp_fixings: entry.before_lp_fixings,
                lowered: entry.lowered,
                final_root_node: Box::new(entry.final_root_node),
                final_primals: entry.final_primals,
                root_basis: entry.root_basis,
                root_lb: entry.root_lb,
                root_rc_raw: entry.root_rc_raw,
                zero_root_flags: entry.zero_root_flags,
                root_heur_spent: entry.resume.root_heur_spent,
                stage4_completed_mask,
                stage_used,
                stage4_comp_used,
                parallel_pass_done,
                primary_lp: entry.primary_lp_opt,
            },
            incumbent: rmut.best_incumbent.clone(),
            completion: entry.suite_driver.take_completion_account(),
            candidate_ray: rmut.candidate_ray.clone(),
        }));
        return Ok(HeuristicsStageOutcome::EarlyReturn(Box::new(
            RootStageOutcome::Stopped {
                reason,
                best_dual_bound: root_lb_ret,
                incumbent: rmut.best_incumbent.clone(),
                root_reduced_costs: rc_table,
                suspended,
                candidate_ray: rmut.candidate_ray.clone(),
            },
        )));
    }

    Ok(HeuristicsStageOutcome::ContinueToHandoff(Box::new(entry)))
}
