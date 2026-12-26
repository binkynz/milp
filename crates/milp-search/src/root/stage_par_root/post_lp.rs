//! Post-LP Stage 2 helpers: integral-root closure, pre-cut rounding pass, and deferred-cut
//! slice suspension.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{session, verify};

use super::super::{budgets, heur_pass, types};
use crate::branch::{eval, store, trail};
use crate::{self as search, node_tasks};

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
    mut state: IntegralRootState<'_>,
    node_allocator: &mut store::NodeAllocator,
) -> Result<Option<Box<super::super::RootStageOutcome>>, search::SearchError> {
    let ctx = rctx.ctx;
    let empty_f64: BTreeMap<problem::column::Id, f64> = BTreeMap::new();
    let empty_u64: BTreeMap<problem::column::Id, u64> = BTreeMap::new();
    let fracs = eval::collect_fractional_candidates(
        &ctx.problems.problem,
        state.root_trail,
        state.prims,
        &empty_f64,
        &empty_u64,
    );
    if !fracs.is_empty() {
        return Ok(None);
    }
    let Some((inc, closure_proof)) =
        evaluate_integral_root(rctx, rmut, &mut state, node_allocator)?
    else {
        return Ok(None);
    };

    rmut.accept_incumbent(ctx, inc);
    if let Some(out) = rmut.certify_unbounded(rctx)? {
        return Ok(Some(Box::new(out)));
    }
    rmut.polish_dual_bound(rctx, state.primary_lp, state.root_lb);
    if closure_proof == eval::LeafClosureProof::Proven
        && state.root_lb.is_none()
        && !rctx.has_frac_lazy
        && let Some(ref inc_fin) = *rmut.best_incumbent
    {
        *state.root_lb = Some(inc_fin.point.objective.clone());
    }
    state.root_node.bound.lower.clone_from(state.root_lb);

    Ok(rmut
        .close_gap(
            ctx,
            state.root_lb.as_ref(),
            state.root_rc_raw,
            state.before_lp_fixings,
        )
        .map(Box::new))
}

/// Verifies the integral root vertex, returning its incumbent and whether the leaf is closed.
/// Returns `None` when the vertex is rejected or a limit stops the check.
fn evaluate_integral_root(
    rctx: &super::super::RootStageCtx<'_>,
    rmut: &mut super::super::RootStageMut<'_>,
    state: &mut IntegralRootState<'_>,
    node_allocator: &mut store::NodeAllocator,
) -> Result<Option<(search::IncumbentRecord, eval::LeafClosureProof)>, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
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
    if eval_rem == Some(0) {
        return Ok(None);
    }
    let disposition = rmut
        .main_clk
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
        .value?;
    let eval::IntegralNodeDisposition::Accepted {
        incumbent,
        closure_proof,
        ..
    } = disposition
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

    Ok(node_tasks::incumbent_from_eval_candidate(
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
    )
    .map(|inc| (inc, closure_proof)))
}

/// Rounds `prims` under a small share so tight-budget solves reach the cut loop with an
/// incumbent, returning an outcome when that settles the root.
pub(super) fn run_pre_cut_rounding_pass(
    rctx: &super::super::RootStageCtx<'_>,
    rmut: &mut super::super::RootStageMut<'_>,
    stage3: &mut super::Stage3Entry,
    prims: Vec<f64>,
) -> Result<Option<Box<super::super::RootStageOutcome>>, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let km = &ctx.problems.kernel_model;

    let pre_cut_cap = budgets::pre_cut_heur_cap_sub(
        km,
        mip_policy.execution.family_weights(),
        rctx.root_stage_cap_sub,
    );
    // One measured completion attempt for rounded skeletons, bounded by the
    // LP-bridge completion ceiling so giant root LPs never burn an entire budget
    // on one pre-cut completion (independent of `heur.submip`).
    let pre_cut_comp_cap = if rctx.root_stage_cap_sub.is_none() {
        stage3
            .suite_driver
            .completion_attempt_cap_sub(km, rmut.global_metrics)
            .min(budgets::root_completion_cap_sub(&mip_policy.lp_bridge))
    } else {
        0
    };
    let relaxed_pre = space::Relaxed::new(prims);
    let pre_regime = budgets::root_heur_regime(
        stage3.root_lb.as_ref(),
        rmut.best_incumbent.as_ref(),
        rmut.global_metrics,
        rmut.heur_scheduler,
    );
    let (_, spent) = heur_pass::run_root_heur_pass(
        &heur_pass::RootHeurPassContext {
            ctx,
            mip_policy,
            km,
            st: &ctx.problems.structure,
            relaxation: Some(&relaxed_pre),
            exact_held: rctx.exact_held,
            search_regime: pre_regime,
            pass_cap: pre_cut_cap,
            completion_headroom_cap: pre_cut_comp_cap,
            selected_rules: &[heur::RuleFamily::Rounding],
            cancel: rctx.cancel,
        },
        heur_pass::RootIncumbentTargets {
            suite: &mut stage3.suite_driver,
            heur_scheduler: rmut.heur_scheduler,
            heur_delta: rmut.heur_delta,
            best: rmut.best_incumbent,
            verified: rmut.verified_incumbents,
            observer: &mut *rmut.observer,
        },
        Some(&mut stage3.primary_lp),
        (rmut.global_clock, rmut.global_metrics, rmut.main_clk),
    )?;
    stage3.root_heur_spent = stage3.root_heur_spent.saturating_add(spent);

    Ok(rmut
        .settle(
            rctx,
            stage3.root_lb.as_ref(),
            stage3.root_rc_raw.as_ref(),
            &stage3.before_lp_fixings,
        )?
        .map(Box::new))
}

/// Checkpoints the root before its cut loop, which the next slice runs.
pub(super) fn build_deferred_cuts_outcome(
    rctx: &super::super::RootStageCtx<'_>,
    rmut: &super::super::RootStageMut<'_>,
    mut stage3: super::Stage3Entry,
) -> super::super::RootStageOutcome {
    let rc_table = heur_pass::build_safe_reduced_cost_table(
        rctx.ctx,
        stage3.root_rc_raw.as_ref(),
        rmut.fixings,
        &stage3.before_lp_fixings,
    );
    let root_lb = stage3.root_lb.clone();
    let point = types::RootResumePoint::RootCuts {
        before_lp_fixings: stage3.before_lp_fixings,
        lowered: stage3.lowered,
        lp_primals: stage3.lp_primals,
        steering_primals: stage3.steering_primals,
        root_basis: stage3.root_basis,
        root_lb: stage3.root_lb,
        root_rc_raw: stage3.root_rc_raw,
        root_heur_spent: stage3.root_heur_spent,
        cut_session: Some(Box::new(types::ResumableRootCutSession {
            primary_lp: stage3.primary_lp,
            root_trail: stage3.root_trail,
            cut_loop_state: None,
        })),
    };
    let completion = stage3.suite_driver.take_completion_account();

    rmut.suspend(
        clock::StopReason::WorkLimit,
        root_lb,
        rc_table,
        point,
        completion,
    )
}
