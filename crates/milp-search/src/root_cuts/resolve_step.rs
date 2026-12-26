//! Post-cut LP re-solve, reduced-cost fixing, integrality closure, and tail-off purge.

use milp_core::{clock, problem};
use milp_cuts::control as scheduler;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::session;

use super::face_fixing;
use super::phase;
use super::prepare;
use super::purge;
use crate::branch::eval;
use crate::{self as search, node_tasks};

/// Work and size of the separation round whose re-solve is being accounted.
struct RoundWork {
    added: usize,
    nnz: usize,
    separation: u64,
    lp: u64,
}

pub(super) fn resolve_after_cuts_step(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    added_this_round: usize,
    nnz_this_round: usize,
    sep_work_spent: u64,
) -> Result<prepare::StepFlow, search::SearchError> {
    // Invalidate stale pre-cut primals before resolving so a quantum stop triggers a re-solve.
    state.last_primals = None;
    if let Some(stopped) = prepare::stop_if_exhausted(lctx, muts, state) {
        return Ok(prepare::StepFlow::Return(stopped));
    }
    let (lp_res, lp_work) = purge::solve_root_lp(
        lctx.ctx,
        lctx.mip_policy,
        muts.lp,
        (muts.det_clock, muts.global_clock, muts.delta, lctx.cancel),
    )?;
    let post_lp_check = purge::flush_clock_and_check(
        muts.det_clock,
        muts.global_clock,
        lctx.mip_policy,
        lctx.cancel,
    );

    let closed = match lp_res {
        session::LpOutcome::Infeasible { verified: true, .. } => {
            Some(super::RootCutLoopOutcome::Infeasible)
        }
        session::LpOutcome::Infeasible {
            verified: false, ..
        } => None,
        session::LpOutcome::Cutoff { safe_bound } => purge::handle_cutoff_outcome(
            lctx.ctx,
            &mut state.root_node,
            lctx.initial_incumbent,
            lctx.has_frac_lazy,
            safe_bound,
        ),
        session::LpOutcome::Optimal {
            objective_approx,
            safe_bound,
            primal,
            ..
        } => {
            if let Some(sb) = safe_bound
                && let Some(outcome) = adopt_safe_bound(lctx, muts, state, sb)?
            {
                return Ok(prepare::StepFlow::Return(outcome));
            }
            let work = RoundWork {
                added: added_this_round,
                nnz: nnz_this_round,
                separation: sep_work_spent,
                lp: lp_work,
            };
            return settle_optimal_point(lctx, muts, state, objective_approx, primal, &work);
        }
        session::LpOutcome::Unsolved { cause, bound } => purge::handle_unsolved_outcome(
            lctx.ctx,
            &mut state.root_node,
            cause,
            bound,
            post_lp_check,
        ),
    };

    Ok(closed.map_or(prepare::StepFlow::Break, prepare::StepFlow::Return))
}

/// Raises and polishes the node bound, then fixes columns on the optimal face. Returns the
/// outcome when the incumbent is proven optimal.
fn adopt_safe_bound(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    safe_bound: milp_simplex::bound::Safe,
) -> Result<Option<super::RootCutLoopOutcome>, search::SearchError> {
    purge::raise_node_lower(lctx.ctx, &mut state.root_node, safe_bound);
    purge::polish_root_lp_dual_bound(
        lctx.ctx,
        lctx.mip_policy,
        muts.lp,
        lctx.initial_incumbent.map(|i| &i.point.objective),
        &mut state.root_node.bound.lower,
        (muts.det_clock, muts.global_clock, muts.delta),
        lctx.cancel,
    );
    if let Some((incumbent, dual_bound)) =
        purge::closing_incumbent(&state.root_node, lctx.initial_incumbent, lctx.has_frac_lazy)
    {
        return Ok(Some(super::RootCutLoopOutcome::Optimal {
            incumbent,
            dual_bound,
            reduced_costs: muts
                .lp
                .take_reduced_costs()
                .or(state.best_reduced_costs.take())
                .map(Box::new),
        }));
    }
    let Some(rc) = muts.lp.take_reduced_costs() else {
        return Ok(None);
    };
    let fixed = face_fixing::fix_root_face(
        &face_fixing::FaceFixingRequest {
            ctx: lctx.ctx,
            mip_policy: lctx.mip_policy,
            raw: &rc,
            incumbent: lctx.initial_incumbent,
            has_frac_lazy: lctx.has_frac_lazy,
        },
        face_fixing::FaceFixingMuts {
            lp: muts.lp,
            root_trail: muts.root_trail,
            fixings: muts.fixings,
            deltas: &mut state.root_node.payload.deltas,
        },
        muts.det_clock,
    )?;
    if fixed == face_fixing::FaceFixing::Closed
        && let Some(inc) = lctx.initial_incumbent
    {
        return Ok(Some(super::RootCutLoopOutcome::Optimal {
            dual_bound: inc.point.objective.clone(),
            incumbent: inc.clone(),
            reduced_costs: Some(Box::new(rc)),
        }));
    }
    state.best_reduced_costs = Some(rc);

    Ok(None)
}

/// Keeps the optimal point, closes the root when it is integral, and otherwise lets the controller
/// decide whether another round pays.
fn settle_optimal_point(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    objective_approx: f64,
    primal: Vec<f64>,
    work: &RoundWork,
) -> Result<prepare::StepFlow, search::SearchError> {
    state.last_primals = Some(primal.clone());
    state
        .ledger
        .update_slack_streaks(muts.lp, muts.cut_pool, &primal, muts.det_clock);

    if !has_fractional_integer(&lctx.ctx.problems.problem, muts, &primal)
        && let Some(outcome) = close_integral_point(lctx, muts, state, objective_approx, &primal)?
    {
        return Ok(prepare::StepFlow::Return(outcome));
    }

    let total_lp_work = work
        .lp
        .saturating_add(state.sync_phase.pending_purge_lp_work());
    state.sync_phase = phase::RootCutSyncPhase::Steady;
    let decision = state.controller.record_round_with_roi_work(
        work.added,
        work.nnz,
        (
            work.separation,
            work.separation.saturating_add(total_lp_work),
        ),
        state.root_node.bound.lower.as_ref(),
        lctx.initial_incumbent.map(|i| &i.point.objective),
        clock::CancelToken::any_cancelled(lctx.cancel),
    );
    state.counters.rounds_done = state.counters.rounds_done.saturating_add(1);
    if !matches!(decision, scheduler::CutLoopDecision::Stop(_)) {
        return Ok(prepare::StepFlow::Continue);
    }
    if lctx
        .mip_policy
        .search
        .cut_loop
        .defer_purge_to_next_round
        .is_on()
    {
        return Ok(prepare::StepFlow::Break);
    }

    match prepare::purge_stale_cuts(lctx, muts, state, None)? {
        Some(purge::PurgeResolveResult::StopOrClose(outcome)) => {
            return Ok(prepare::StepFlow::Return(outcome));
        }
        Some(purge::PurgeResolveResult::Resolved { primals, .. }) => {
            if primals.is_some() {
                state.last_primals = primals;
            }
        }
        Some(purge::PurgeResolveResult::StopCutting) | None => {}
    }

    Ok(prepare::StepFlow::Break)
}

/// Whether `primal` leaves an integer column fractional, scanning only basic columns when the
/// basis allows it.
fn has_fractional_integer(
    prob: &problem::Problem,
    muts: &super::CutLoopMut<'_>,
    primal: &[f64],
) -> bool {
    if !muts.lp.has_settled_basis() || muts.lp.basic_row_count() >= prob.columns().len() {
        return eval::candidates::has_fractional_integer_in(
            prob,
            muts.root_trail,
            primal,
            prob.columns().iter().map(|(id, _)| id),
        );
    }
    let found = eval::candidates::has_fractional_integer_in(
        prob,
        muts.root_trail,
        primal,
        muts.lp.basic_mip_columns(),
    );
    #[cfg(debug_assertions)]
    if prob.columns().len() <= 4_096 {
        let empty_f64 = Default::default();
        let empty_u64 = Default::default();
        debug_assert_eq!(
            found,
            !eval::collect_fractional_candidates(
                prob,
                muts.root_trail,
                primal,
                &empty_f64,
                &empty_u64,
            )
            .is_empty()
        );
    }

    found
}

/// Evaluates an integral root point exactly, returning the outcome when it yields an incumbent.
fn close_integral_point(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    objective_approx: f64,
    primal: &[f64],
) -> Result<Option<super::RootCutLoopOutcome>, search::SearchError> {
    let own_lower_proven = if state.root_node.bound.lower.is_some() {
        eval::LeafClosureProof::Proven
    } else {
        eval::LeafClosureProof::Unproved
    };
    let int_req = eval::IntegralNodeRequest {
        ctx: lctx.ctx,
        node: &state.root_node,
        lp_policy: lctx.mip_policy.lp_bridge,
        incumbent_bound: lctx.initial_incumbent.map(|i| &i.point.objective),
        incumbent_rank: None,
        held_limits: lctx.exact_held,
        node_lower: state.root_node.bound.lower.as_ref(),
        own_lower_proven,
        objective_approx,
        cancel: lctx.cancel,
    };
    let eval::IntegralNodeDisposition::Accepted {
        incumbent,
        closure_proof,
        ..
    } = eval::evaluate_integral_node(
        int_req,
        primal,
        muts.root_trail,
        muts.lp,
        Some(muts.cut_pool),
        muts.node_allocator,
        muts.det_clock,
    )?
    else {
        return Ok(None);
    };
    let Some(inc) = node_tasks::incumbent_from_eval_candidate(
        lctx.ctx,
        &incumbent.candidate,
        milp_heur::CandidateSource::Rounding,
        None,
        0,
        muts.global_clock.level_sub_ticks(),
        search::Discovery::new(
            milp_heur::ExecutionStage::Root,
            metrics::Phase::RootCuts,
            muts.global_clock.cumulative_sub_ticks(),
        ),
    ) else {
        return Ok(None);
    };
    if closure_proof == eval::LeafClosureProof::Proven {
        return Ok(Some(super::RootCutLoopOutcome::Optimal {
            dual_bound: inc.point.objective.clone(),
            incumbent: inc,
            reduced_costs: state.best_reduced_costs.take().map(Box::new),
        }));
    }

    Ok(Some(super::RootCutLoopOutcome::ReadyForBranch(Box::new(
        super::BranchReadyState {
            primals: state.last_primals.clone(),
            reduced_costs: state.best_reduced_costs.take(),
            cuts_applied: state.counters.applied_refs_total,
            discovered_incumbent: Some(inc),
            ..super::BranchReadyState::without_cuts(
                lctx.mip_policy,
                muts.lp,
                state.root_node.clone(),
            )
        },
    ))))
}
