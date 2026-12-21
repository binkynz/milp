//! Stage 3 of Node 0: coordinated root cutting planes and post-cut dual polishing.

use std::sync::Arc;

use milp_core::{clock, problem};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, direct, session, verify};

use super::budgets::{is_better_incumbent, merge_best_bound, record_verified_incumbent};
use super::heur_pass::{build_safe_reduced_cost_table, try_certify_unbounded_at_incumbent};
use super::stage_par_root::Stage3Entry;
use super::{
    ResumableRootCutSession, RootCutSchedule, RootResumePoint, RootStageCtx, RootStageMut,
    RootStageOutcome, SuspendedRootStage,
};
use crate::branch::store;
use crate::{self as search, root_cuts};

pub(super) struct Stage4ResumeState {
    pub(super) root_heur_spent: u64,
    pub(super) completed_mask: u8,
    pub(super) stage_used: u64,
    pub(super) comp_used: u64,
    pub(super) parallel_done: bool,
}

pub(super) struct Stage4Entry {
    pub(super) before_lp_fixings: Vec<(problem::column::Id, bool, i64)>,
    pub(super) lowered: Arc<direct::LoweredModel>,
    pub(super) final_root_node: store::StoredNode,
    pub(super) final_primals: Option<Vec<f64>>,
    pub(super) root_basis: Option<basis::BasisState>,
    pub(super) root_lb: Option<number::Rational>,
    pub(super) root_rc_raw: Option<verify::RawReducedCostBundle>,
    pub(super) zero_root_flags: bool,
    pub(super) suite_driver: Box<heur::suite::HeurSuite>,
    pub(super) warm_heur_basis: Option<basis::BasisState>,
    pub(super) primary_lp_opt: Option<Box<session::LpSession>>,
    pub(super) resume: Stage4ResumeState,
}

pub(super) enum CutsStageOutcome {
    ContinueToHeuristics(Box<Stage4Entry>),
    EarlyReturn(Box<RootStageOutcome>),
}

pub(super) fn run_stage_cuts(
    rctx: &RootStageCtx<'_>,
    rmut: &mut RootStageMut<'_>,
    entry: Stage3Entry,
    resumed_into_cuts: bool,
    resumed_cut_state: Option<Box<root_cuts::ResumableRootCutLoopState>>,
    node_allocator: &mut store::NodeAllocator,
) -> Result<CutsStageOutcome, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let prob = &ctx.problems.problem;
    let km = &ctx.problems.kernel_model;
    let active_level = ctx.objective.active_level;

    let Stage3Entry {
        before_lp_fixings,
        lowered,
        mut primary_lp,
        mut root_trail,
        lp_primals,
        steering_primals,
        mut root_basis,
        mut root_lb,
        mut root_rc_raw,
        root_node,
        suite_driver,
        root_heur_spent,
    } = entry;

    let warm_heur_basis = root_basis.clone();
    // Stage 3: Coordinated Root Cutting Planes.
    let mut cut_delta = metrics::MetricsDelta::new();
    let initial_cut_primals = if primary_lp.tableau(prob).is_some() {
        lp_primals.clone()
    } else {
        None
    };
    let use_resumable_cuts =
        resumed_into_cuts || rctx.schedule.cut_schedule == RootCutSchedule::RunInStage3Resumable;
    let epoch_root_lp = rctx
        .prior_root_lp_sub_ticks
        .saturating_add(rmut.global_metrics.phase_sub_ticks(metrics::Phase::RootLp));
    let total_root_lp_sub_ticks = rmut
        .global_metrics
        .lp_cost()
        .effective_resolve_sub_ticks(km.total_nnz())
        .map_or(epoch_root_lp, |eff| eff.max(epoch_root_lp));
    let cuts_out = root_cuts::run_root_cut_loop(
        root_cuts::RootCutLoopRequest {
            ctx,
            mip_policy,
            initial_node: root_node,
            initial_primals: initial_cut_primals,
            initial_incumbent: rmut.best_incumbent.as_ref(),
            exact_held: rctx.exact_held,
            root_lp_sub_ticks: total_root_lp_sub_ticks,
            resumable: use_resumable_cuts,
            resume_state: resumed_cut_state,
            ablation: rmut.heur_scheduler.ablation_overrides(),
            cancel: rctx.cancel,
        },
        root_cuts::RootCutLoopTargets {
            lp: &mut primary_lp,
            root_trail: &mut root_trail,
            cut_pool: rmut.cut_pool,
            fixings: rmut.fixings,
            global_clock: rmut.global_clock,
            det_clock: rmut.main_clk,
            delta: &mut cut_delta,
            node_allocator,
            observer: &mut *rmut.observer,
        },
    )?;
    let post_cut_clk = rmut.main_clk.take_delta();
    rmut.global_clock.merge_deltas([post_cut_clk]);
    rmut.global_metrics.merge_delta(&cut_delta);

    let (final_root_node, final_primals, zero_root_flags) = match cuts_out {
        root_cuts::RootCutLoopOutcome::Infeasible => {
            return Ok(CutsStageOutcome::EarlyReturn(Box::new(
                RootStageOutcome::Infeasible,
            )));
        }
        root_cuts::RootCutLoopOutcome::Optimal {
            incumbent,
            dual_bound,
            reduced_costs,
        } => {
            if let Some(rc_box) = reduced_costs {
                root_rc_raw = Some(*rc_box);
            }
            let incumbent = incumbent.succeeding(rmut.best_incumbent.as_ref());
            rmut.observer
                .on_event(&search::SearchEvent::IncumbentAccepted {
                    level: active_level,
                    objective: incumbent.point.objective.clone(),
                    source: incumbent.point.source,
                    cumulative_sub_ticks: rmut.global_clock.cumulative_sub_ticks(),
                });
            return Ok(CutsStageOutcome::EarlyReturn(Box::new(
                RootStageOutcome::Optimal {
                    incumbent,
                    dual_bound,
                    root_reduced_costs: build_safe_reduced_cost_table(
                        ctx,
                        root_rc_raw.as_ref(),
                        rmut.fixings,
                        &before_lp_fixings,
                    ),
                },
            )));
        }
        root_cuts::RootCutLoopOutcome::Stopped {
            reason,
            best_dual_bound,
            state: mut cut_state,
        } => {
            let mut suite_driver = suite_driver;
            let merged_lb = merge_best_bound(root_lb, best_dual_bound);
            if let Some(ref mut st) = cut_state {
                st.root_node.bound.lower = merged_lb.clone();
            }
            let cut_basis = primary_lp.capture_basis(basis::CaptureWeights::from(
                mip_policy.search.lex_hold.carry_warm_basis,
            ));
            let updated_primals = primary_lp
                .primal_iterate()
                .or_else(|| cut_state.as_ref().and_then(|st| st.last_primals.clone()))
                .or(lp_primals);
            if let Some(rc) = primary_lp.take_reduced_costs() {
                root_rc_raw = Some(rc);
            } else if let Some(rc) = cut_state
                .as_ref()
                .and_then(|st| st.best_reduced_costs.clone())
            {
                root_rc_raw = Some(rc);
            }
            let rc_table = build_safe_reduced_cost_table(
                ctx,
                root_rc_raw.as_ref(),
                rmut.fixings,
                &before_lp_fixings,
            );
            let suspended = Some(Box::new(SuspendedRootStage {
                point: RootResumePoint::RootCuts {
                    before_lp_fixings,
                    lowered,
                    lp_primals: updated_primals,
                    steering_primals,
                    root_basis: Some(cut_basis),
                    root_lb: merged_lb.clone(),
                    root_rc_raw,
                    root_heur_spent,
                    cut_session: Some(Box::new(ResumableRootCutSession {
                        primary_lp,
                        root_trail,
                        cut_loop_state: cut_state,
                    })),
                },
                incumbent: rmut.best_incumbent.clone(),
                completion: suite_driver.take_completion_account(),
                candidate_ray: rmut.candidate_ray.clone(),
            }));
            return Ok(CutsStageOutcome::EarlyReturn(Box::new(
                RootStageOutcome::Stopped {
                    reason,
                    best_dual_bound: merged_lb,
                    incumbent: rmut.best_incumbent.clone(),
                    root_reduced_costs: rc_table,
                    suspended,
                    candidate_ray: rmut.candidate_ray.clone(),
                },
            )));
        }
        root_cuts::RootCutLoopOutcome::ReadyForBranch(branch_ready) => {
            if let Some(inc) = branch_ready.discovered_incumbent {
                record_verified_incumbent(rmut.verified_incumbents, inc.clone());
                if is_better_incumbent(ctx, &inc, rmut.best_incumbent.as_ref()) {
                    rmut.observer
                        .on_event(&search::SearchEvent::IncumbentAccepted {
                            level: active_level,
                            objective: inc.point.objective.clone(),
                            source: inc.point.source,
                            cumulative_sub_ticks: rmut.global_clock.cumulative_sub_ticks(),
                        });
                    search::adopt_incumbent(rmut.best_incumbent, inc);
                }
                if let Some(ref inc_fin) = *rmut.best_incumbent
                    && let Some(ref ray) = *rmut.candidate_ray
                    && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                        ctx,
                        active_level,
                        Some(ray),
                        inc_fin,
                        rctx.held_levels,
                        (mip_policy, rctx.cancel),
                        (rmut.main_clk, rmut.global_clock),
                    )
                {
                    return Ok(CutsStageOutcome::EarlyReturn(Box::new(
                        RootStageOutcome::Unbounded {
                            ray: Some(orig_ray),
                            incumbent: Some(inc_fin.clone()),
                        },
                    )));
                }
            }
            if branch_ready.reduced_costs.is_some() {
                root_rc_raw = branch_ready.reduced_costs;
            }
            let zero_flags = branch_ready.zero_root_flags_on_branch_entry;
            if branch_ready.cuts_applied > 0 {
                let cut_metric = metrics::MetricsDelta {
                    cuts_applied: branch_ready.cuts_applied as u64,
                    ..metrics::MetricsDelta::new()
                };
                rmut.global_metrics.merge_delta(&cut_metric);
            }
            if let Some(ref b) = branch_ready.root_node.bound.lower
                && root_lb.as_ref().is_none_or(|old| *b > *old)
            {
                root_lb = Some(b.clone());
            }
            if branch_ready.basis.is_some() {
                root_basis = branch_ready.basis;
            }
            let mut final_node = branch_ready.root_node;
            let mut polish_delta3 = metrics::MetricsDelta::new();
            root_cuts::polish_root_lp_dual_bound(
                ctx,
                mip_policy,
                &mut primary_lp,
                rmut.best_incumbent.as_ref().map(|i| &i.point.objective),
                &mut root_lb,
                (rmut.main_clk, rmut.global_clock, &mut polish_delta3),
                rctx.cancel.map(clock::CancelToken::as_atomic),
            );
            rmut.global_metrics.merge_delta(&polish_delta3);
            if matches!(
                search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
                clock::CheckOutcome::Continue
            ) {
                search::report_dual_bound(
                    rmut.observer,
                    active_level,
                    root_lb.as_ref(),
                    rmut.best_incumbent.as_ref().map(|i| &i.point.objective),
                    rmut.global_clock.cumulative_sub_ticks(),
                );
            }
            if let Some(ref b) = root_lb
                && final_node.bound.lower.as_ref().is_none_or(|old| b > old)
            {
                final_node.bound.lower = Some(b.clone());
            }
            (
                final_node,
                branch_ready.primals.or(lp_primals).or(steering_primals),
                zero_flags,
            )
        }
    };

    Ok(CutsStageOutcome::ContinueToHeuristics(Box::new(
        Stage4Entry {
            before_lp_fixings,
            lowered,
            final_root_node,
            final_primals,
            root_basis,
            root_lb,
            root_rc_raw,
            zero_root_flags,
            suite_driver,
            warm_heur_basis,
            primary_lp_opt: Some(Box::new(primary_lp)),
            resume: Stage4ResumeState {
                root_heur_spent,
                completed_mask: 0,
                stage_used: 0,
                comp_used: 0,
                parallel_done: false,
            },
        },
    )))
}
