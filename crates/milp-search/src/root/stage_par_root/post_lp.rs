//! Post-LP Stage 2 helpers: integral-root closure, pre-cut rounding pass, and deferred-cut
//! slice suspension.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, direct, session, verify};

use super::super::{budgets, heur_pass, types};
use crate::branch::{eval, store, trail};
use crate::{self as search, node_tasks, root_cuts};

pub(super) struct IntegralRootState<'a> {
    pub(super) prims: &'a [f64],
    pub(super) root_trail: &'a trail::BranchTrail,
    pub(super) primary_lp: &'a mut session::LpSession,
    pub(super) root_node: &'a mut store::StoredNode,
    pub(super) root_lb: &'a mut Option<number::Rational>,
    pub(super) root_rc_raw: Option<&'a verify::RawReducedCostBundle>,
    pub(super) before_lp_fixings: &'a [(problem::column::Id, domain::Side, i64)],
}

pub(super) fn try_close_integral_root(
    rctx: &super::super::RootStageCtx<'_>,
    rmut: &mut super::super::RootStageMut<'_>,
    state: IntegralRootState<'_>,
    node_allocator: &mut store::NodeAllocator,
) -> Result<Option<Box<super::super::RootStageOutcome>>, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let prob = &ctx.problems.problem;
    let active_level = ctx.objective.active_level;
    let empty_f64: BTreeMap<problem::column::Id, f64> = BTreeMap::new();
    let empty_u64: BTreeMap<problem::column::Id, u64> = BTreeMap::new();
    let fracs = eval::collect_fractional_candidates(
        prob,
        state.root_trail,
        state.prims,
        &empty_f64,
        &empty_u64,
    );
    if !fracs.is_empty() {
        return Ok(None);
    }

    let own_lower_proven = if state.root_lb.is_some() {
        eval::LeafClosureProof::Proven
    } else {
        eval::LeafClosureProof::Unproved
    };
    let int_req = eval::IntegralNodeRequest {
        ctx,
        node: state.root_node,
        lp_policy: mip_policy.lp_bridge,
        incumbent_bound: rmut.best_incumbent.as_ref().map(|i| &i.point.objective),
        incumbent_rank: None,
        held_limits: rctx.exact_held,
        node_lower: state.root_lb.as_ref(),
        own_lower_proven,
        objective_approx: 0.0,
        cancel: rctx.cancel,
    };
    let eval_rem = search::remaining_work_sub_ticks(mip_policy, rmut.global_clock);
    let eval_disp = if eval_rem == Some(0) {
        None
    } else {
        Some(
            rmut.main_clk
                .run_with_stop(eval_rem, clock::ZeroStop::FloorToOne, |active_clk| {
                    eval::evaluate_integral_node(
                        int_req,
                        state.prims,
                        state.root_trail,
                        state.primary_lp,
                        Some(rmut.cut_pool),
                        node_allocator,
                        active_clk,
                    )
                })
                .value?,
        )
    };
    let Some(eval::IntegralNodeDisposition::Accepted {
        incumbent,
        closure_proof,
        ..
    }) = eval_disp
    else {
        return Ok(None);
    };

    rmut.global_clock.absorb(rmut.main_clk);
    if !matches!(
        search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
        clock::CheckOutcome::Continue
    ) {
        return Ok(None);
    }
    let Some(inc) = node_tasks::incumbent_from_eval_candidate(
        ctx,
        &incumbent.candidate,
        heur::CandidateSource::Rounding,
        None,
        0,
        rmut.global_clock.level_sub_ticks(),
        search::Discovery::new(
            heur::ExecutionStage::Root,
            metrics::Phase::RootLp,
            rmut.global_clock.cumulative_sub_ticks(),
        ),
    ) else {
        return Ok(None);
    };

    let obj_rat = inc.point.objective.clone();
    budgets::record_verified_incumbent(rmut.verified_incumbents, inc.clone());
    if budgets::is_better_incumbent(ctx, &inc, rmut.best_incumbent.as_ref()) {
        rmut.observer
            .on_event(&search::SearchEvent::IncumbentAccepted {
                level: active_level,
                objective: obj_rat,
                source: inc.point.source,
                cumulative_sub_ticks: rmut.global_clock.cumulative_sub_ticks(),
            });
        search::adopt_incumbent(rmut.best_incumbent, inc);
    }
    if let Some(ref inc_fin) = *rmut.best_incumbent
        && let Some(ref ray) = *rmut.candidate_ray
        && let Some(orig_ray) = heur_pass::try_certify_unbounded_at_incumbent(
            ctx,
            active_level,
            Some(ray),
            inc_fin,
            rctx.held_levels,
            (mip_policy, rctx.cancel),
            (rmut.main_clk, rmut.global_clock),
        )?
    {
        return Ok(Some(Box::new(super::super::RootStageOutcome::Unbounded {
            ray: Some(orig_ray),
            incumbent: Some(inc_fin.clone()),
        })));
    }
    let mut polish_delta2 = metrics::MetricsDelta::new();
    root_cuts::purge::polish_root_lp_dual_bound(
        ctx,
        mip_policy,
        state.primary_lp,
        rmut.best_incumbent.as_ref().map(|i| &i.point.objective),
        state.root_lb,
        (rmut.main_clk, rmut.global_clock, &mut polish_delta2),
        rctx.cancel,
    );
    rmut.global_metrics.merge_delta(&polish_delta2);
    if closure_proof == eval::LeafClosureProof::Proven
        && state.root_lb.is_none()
        && !rctx.has_frac_lazy
        && let Some(ref inc_fin) = *rmut.best_incumbent
    {
        *state.root_lb = Some(inc_fin.point.objective.clone());
    }
    state.root_node.bound.lower.clone_from(state.root_lb);
    if let Some(ref inc_fin) = *rmut.best_incumbent
        && state
            .root_lb
            .as_ref()
            .is_some_and(|lb| *lb >= inc_fin.point.objective)
    {
        return Ok(Some(Box::new(super::super::RootStageOutcome::Optimal {
            dual_bound: inc_fin.point.objective.clone(),
            incumbent: inc_fin.clone(),
            root_reduced_costs: heur_pass::build_safe_reduced_cost_table(
                ctx,
                state.root_rc_raw,
                rmut.fixings,
                state.before_lp_fixings,
            ),
        })));
    }
    Ok(None)
}

pub(super) struct PreCutRoundingInput<'a> {
    pub(super) prims: &'a [f64],
    pub(super) root_lb: Option<&'a number::Rational>,
    pub(super) root_rc_raw: Option<&'a verify::RawReducedCostBundle>,
    pub(super) before_lp_fixings: &'a [(problem::column::Id, domain::Side, i64)],
    pub(super) suite_driver: &'a mut heur::suite::HeurSuite,
    pub(super) primary_lp: &'a mut session::LpSession,
    pub(super) root_heur_spent: &'a mut u64,
}

pub(super) fn run_pre_cut_rounding_pass(
    rctx: &super::super::RootStageCtx<'_>,
    rmut: &mut super::super::RootStageMut<'_>,
    input: PreCutRoundingInput<'_>,
) -> Result<Option<Box<super::super::RootStageOutcome>>, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let km = &ctx.problems.kernel_model;
    let st = &ctx.problems.structure;
    let active_level = ctx.objective.active_level;

    let pre_cut_cap = budgets::pre_cut_heur_cap_sub(
        km,
        mip_policy.execution.family_weights(),
        rctx.root_stage_cap_sub,
    );
    let fast_rules: &[heur::RuleFamily] = &[heur::RuleFamily::Rounding];
    // One measured completion attempt for rounded skeletons, bounded by the
    // LP-bridge completion ceiling so giant root LPs never burn an entire budget
    // on one pre-cut completion (independent of `heur.submip`).
    let pre_cut_comp_cap = if rctx.root_stage_cap_sub.is_none() {
        input
            .suite_driver
            .completion_attempt_cap_sub(km, rmut.global_metrics)
            .min(budgets::root_completion_cap_sub(&mip_policy.lp_bridge))
    } else {
        0
    };
    let relaxed_pre = space::Relaxed::new(input.prims.to_vec());
    let pre_regime = budgets::root_heur_regime(
        input.root_lb,
        rmut.best_incumbent.as_ref(),
        rmut.global_metrics,
        rmut.heur_scheduler,
    );
    let (_, spent) = heur_pass::run_root_heur_pass(
        &heur_pass::RootHeurPassContext {
            ctx,
            mip_policy,
            km,
            st,
            relaxation: Some(&relaxed_pre),
            exact_held: rctx.exact_held,
            search_regime: pre_regime,
            pass_cap: pre_cut_cap,
            completion_headroom_cap: pre_cut_comp_cap,
            selected_rules: fast_rules,
            cancel: rctx.cancel,
        },
        heur_pass::RootIncumbentTargets {
            suite: input.suite_driver,
            heur_scheduler: rmut.heur_scheduler,
            heur_delta: rmut.heur_delta,
            best: rmut.best_incumbent,
            verified: rmut.verified_incumbents,
            observer: &mut *rmut.observer,
        },
        Some(input.primary_lp),
        (rmut.global_clock, rmut.global_metrics, rmut.main_clk),
    )?;
    *input.root_heur_spent = input.root_heur_spent.saturating_add(spent);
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
        return Ok(Some(Box::new(super::super::RootStageOutcome::Unbounded {
            ray: Some(orig_ray),
            incumbent: Some(inc.clone()),
        })));
    }
    if let (Some(lb), Some(inc)) = (input.root_lb, rmut.best_incumbent.as_ref())
        && *lb >= inc.point.objective
        && !rctx.has_frac_lazy
    {
        return Ok(Some(Box::new(super::super::RootStageOutcome::Optimal {
            dual_bound: inc.point.objective.clone(),
            incumbent: inc.clone(),
            root_reduced_costs: heur_pass::build_safe_reduced_cost_table(
                ctx,
                input.root_rc_raw,
                rmut.fixings,
                input.before_lp_fixings,
            ),
        })));
    }
    Ok(None)
}

pub(super) struct DeferredCutsState {
    pub(super) before_lp_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
    pub(super) lowered: Arc<direct::LoweredModel>,
    pub(super) lp_primals: Option<Vec<f64>>,
    pub(super) steering_primals: Option<Vec<f64>>,
    pub(super) root_basis: Option<basis::BasisState>,
    pub(super) root_lb: Option<number::Rational>,
    pub(super) root_rc_raw: Option<verify::RawReducedCostBundle>,
    pub(super) root_heur_spent: u64,
    pub(super) primary_lp: session::LpSession,
    pub(super) root_trail: trail::BranchTrail,
    pub(super) suite_driver: Box<heur::suite::HeurSuite>,
}

pub(super) fn build_deferred_cuts_outcome(
    rctx: &super::super::RootStageCtx<'_>,
    rmut: &mut super::super::RootStageMut<'_>,
    mut state: DeferredCutsState,
) -> super::super::RootStageOutcome {
    let rc_table = heur_pass::build_safe_reduced_cost_table(
        rctx.ctx,
        state.root_rc_raw.as_ref(),
        rmut.fixings,
        &state.before_lp_fixings,
    );
    let root_lb = state.root_lb.clone();
    let suspended = Some(Box::new(super::super::SuspendedRootStage {
        point: types::RootResumePoint::RootCuts {
            before_lp_fixings: state.before_lp_fixings,
            lowered: state.lowered,
            lp_primals: state.lp_primals,
            steering_primals: state.steering_primals,
            root_basis: state.root_basis,
            root_lb: state.root_lb,
            root_rc_raw: state.root_rc_raw,
            root_heur_spent: state.root_heur_spent,
            cut_session: Some(Box::new(types::ResumableRootCutSession {
                primary_lp: Box::new(state.primary_lp),
                root_trail: state.root_trail,
                cut_loop_state: None,
            })),
        },
        incumbent: rmut.best_incumbent.clone(),
        completion: state.suite_driver.take_completion_account(),
        candidate_ray: rmut.candidate_ray.clone(),
    }));
    super::super::RootStageOutcome::Stopped {
        reason: clock::StopReason::WorkLimit,
        best_dual_bound: root_lb,
        incumbent: rmut.best_incumbent.clone(),
        root_reduced_costs: rc_table,
        suspended,
        candidate_ray: rmut.candidate_ray.clone(),
    }
}
