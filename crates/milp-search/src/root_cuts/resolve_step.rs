//! Post-cut LP re-solve, reduced-cost fixing, integrality closure, and tail-off purge.

use milp_core::{clock, invariant};
use milp_cuts::control as scheduler;
use milp_model::kernel::{metrics, trail as kernel_trail};
use milp_model::lp_bridge::{basis, session};
use milp_simplex::bound;

use super::aging;
use super::phase;
use super::prepare;
use super::purge;
use crate::branch::{eval, reduced_costs, trail};
use crate::{self as search, node_tasks};

pub(super) fn resolve_after_cuts_step(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    added_this_round: usize,
    nnz_this_round: usize,
    sep_work_spent: u64,
) -> Result<prepare::StepFlow, search::SearchError> {
    let prob = &lctx.ctx.problems.problem;
    let active_level = lctx.ctx.objective.active_level;

    // Invalidate stale pre-cut primals before resolving so a quantum stop triggers a re-solve.
    state.last_primals = None;
    if let clock::CheckOutcome::Stop(reason) = purge::flush_clock_and_check(
        muts.det_clock,
        muts.global_clock,
        lctx.mip_policy,
        lctx.cancel,
    ) {
        let best_dual_bound = state.root_node.bound.lower.clone();
        return Ok(prepare::StepFlow::Return(
            super::RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound,
                state: None,
            },
        ));
    }
    let t_lp = muts.det_clock.spent_sub_ticks();
    let rem_reopt = search::remaining_work_sub_ticks(lctx.mip_policy, muts.global_clock);
    let lp_req = purge::root_lp_request(lctx.mip_policy, prob.constraints().len(), None);
    let lp_res = search::with_optional_stop_frame(muts.det_clock, rem_reopt, |active_clk| {
        muts.lp.solve(lp_req, lctx.cancel, active_clk)
    })?;
    muts.delta.lp_solves = muts.delta.lp_solves.saturating_add(1);
    muts.delta.simplex_pivots = muts
        .delta
        .simplex_pivots
        .saturating_add(muts.lp.last_solve_pivots());
    let lp_work = muts.det_clock.spent_sub_ticks().saturating_sub(t_lp);
    muts.delta
        .add_phase_sub_ticks(metrics::Phase::RootLp, lp_work);
    muts.delta.node_lp_sub_ticks = muts.delta.node_lp_sub_ticks.saturating_add(lp_work);
    let post_lp_check = purge::flush_clock_and_check(
        muts.det_clock,
        muts.global_clock,
        lctx.mip_policy,
        lctx.cancel,
    );

    match lp_res {
        session::LpOutcome::Infeasible { verified: true, .. } => Ok(prepare::StepFlow::Return(
            super::RootCutLoopOutcome::Infeasible,
        )),
        session::LpOutcome::Infeasible {
            verified: false, ..
        } => Ok(prepare::StepFlow::Break),
        session::LpOutcome::Cutoff { safe_bound } => {
            if let Some(outcome) = purge::handle_cutoff_outcome(
                lctx.ctx,
                &mut state.root_node,
                lctx.initial_incumbent,
                lctx.has_frac_lazy,
                safe_bound,
            ) {
                return Ok(prepare::StepFlow::Return(outcome));
            }
            Ok(prepare::StepFlow::Break)
        }
        session::LpOutcome::Optimal {
            objective_approx,
            safe_bound,
            primal,
            ..
        } => {
            if let Some(sb) = safe_bound {
                let exact_lb = lctx.ctx.objective.bound_from_safe(sb.value());
                if state
                    .root_node
                    .bound
                    .lower
                    .as_ref()
                    .is_none_or(|old| exact_lb > *old)
                {
                    state.root_node.bound.lower = Some(exact_lb);
                }
                if eval::polish::should_polish_dual_bound(
                    lctx.mip_policy.cert.mode,
                    lctx.initial_incumbent.map(|i| &i.point.objective),
                    state.root_node.bound.lower.as_ref(),
                ) {
                    purge::polish_root_lp_dual_bound(
                        lctx.ctx,
                        lctx.mip_policy,
                        muts.lp,
                        lctx.initial_incumbent.map(|i| &i.point.objective),
                        &mut state.root_node.bound.lower,
                        (muts.det_clock, muts.global_clock, muts.delta),
                        lctx.cancel,
                    );
                }
                if !lctx.has_frac_lazy
                    && let Some(inc) = lctx.initial_incumbent
                    && state
                        .root_node
                        .bound
                        .lower
                        .as_ref()
                        .is_some_and(|lb| *lb >= inc.point.objective)
                {
                    return Ok(prepare::StepFlow::Return(
                        super::RootCutLoopOutcome::Optimal {
                            incumbent: inc.clone(),
                            dual_bound: state
                                .root_node
                                .bound
                                .lower
                                .clone()
                                .unwrap_or_else(|| inc.point.objective.clone()),
                            reduced_costs: muts
                                .lp
                                .take_reduced_costs()
                                .or(state.best_reduced_costs.take())
                                .map(Box::new),
                        },
                    ));
                }
                if let Some(rc) = muts.lp.take_reduced_costs() {
                    if lctx.mip_policy.cuts.root_fixing.is_on()
                        && !lctx.cert_pol.emit_vipr_certificate
                        && let Some(inc) = lctx.initial_incumbent
                        && let Some(cutoff_val) = lctx
                            .ctx
                            .objective
                            .base_validity
                            .join(lctx.ctx.objective.cutoff_validity())
                    {
                        let existing = muts.fixings.active_slice(active_level, None);
                        let rc_table = reduced_costs::SafeReducedCostTable::from_root_outcome(
                            active_level,
                            cutoff_val,
                            lctx.ctx.objective.offset,
                            prob,
                            &rc,
                            &existing,
                        );
                        // Table build: two column-bound sweeps, the existing-fixing overlay,
                        // and one pass over the anchored reduced costs.
                        muts.det_clock.record(
                            clock::CounterFamily::Scan,
                            u64::try_from(
                                prob.columns()
                                    .len()
                                    .saturating_mul(2)
                                    .saturating_add(existing.len())
                                    .saturating_add(rc.entries.len()),
                            )
                            .unwrap_or(u64::MAX),
                        );
                        if let Some(rc_table) = rc_table {
                            let face_fixings =
                                rc_table.exact_optimal_face_fixings(&inc.point.objective);
                            // Objective-cutoff propagation: one exact gap-over-reduced-cost
                            // test per anchored entry, then one trail tightening per fixing.
                            muts.det_clock.record(
                                clock::CounterFamily::Propagation,
                                u64::try_from(rc.entries.len().saturating_add(face_fixings.len()))
                                    .unwrap_or(u64::MAX),
                            );
                            if apply_root_face_fixings(
                                active_level,
                                cutoff_val,
                                &face_fixings,
                                muts.root_trail,
                                muts.lp,
                                muts.fixings,
                                &mut state.root_node.payload.deltas,
                            )? {
                                state.best_reduced_costs = Some(rc);
                                return Ok(prepare::StepFlow::Return(
                                    super::RootCutLoopOutcome::Optimal {
                                        dual_bound: inc.point.objective.clone(),
                                        incumbent: inc.clone(),
                                        reduced_costs: state
                                            .best_reduced_costs
                                            .take()
                                            .map(Box::new),
                                    },
                                ));
                            }
                        }
                    }
                    state.best_reduced_costs = Some(rc);
                }
            }
            state.last_primals = Some(primal.clone());
            aging::update_cut_slack_streaks(
                muts.lp,
                muts.cut_pool,
                &primal,
                &state.ledger.applied_order,
                &mut state.ledger.slack_streaks,
                muts.det_clock,
            );

            let has_frac = if muts.lp.has_settled_basis()
                && muts.lp.basic_row_count() < prob.columns().len()
            {
                let found = eval::candidates::has_fractional_integer_in(
                    prob,
                    muts.root_trail,
                    &primal,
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
                            &primal,
                            &empty_f64,
                            &empty_u64,
                        )
                        .is_empty()
                    );
                }
                found
            } else {
                eval::candidates::has_fractional_integer_in(
                    prob,
                    muts.root_trail,
                    &primal,
                    prob.columns().iter().map(|(id, _)| id),
                )
            };
            if !has_frac {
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
                if let eval::IntegralNodeDisposition::Accepted {
                    incumbent,
                    closure_proof,
                    ..
                } = eval::evaluate_integral_node(
                    int_req,
                    &primal,
                    muts.root_trail,
                    muts.lp,
                    Some(muts.cut_pool),
                    muts.node_allocator,
                    muts.det_clock,
                )? && let Some(inc) = node_tasks::incumbent_from_eval_candidate(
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
                ) {
                    if closure_proof == eval::LeafClosureProof::Proven {
                        let obj_rat = inc.point.objective.clone();
                        return Ok(prepare::StepFlow::Return(
                            super::RootCutLoopOutcome::Optimal {
                                dual_bound: obj_rat,
                                incumbent: inc,
                                reduced_costs: state.best_reduced_costs.take().map(Box::new),
                            },
                        ));
                    }
                    return Ok(prepare::StepFlow::Return(
                        super::RootCutLoopOutcome::ReadyForBranch(Box::new(
                            super::BranchReadyState {
                                root_node: state.root_node.clone(),
                                primals: state.last_primals.clone(),
                                basis: Some(muts.lp.capture_basis(basis::CaptureWeights::from(
                                    lctx.mip_policy.search.lex_hold.carry_warm_basis,
                                ))),
                                reduced_costs: state.best_reduced_costs.take(),
                                cuts_applied: state.counters.applied_refs_total,
                                zero_root_flags_on_branch_entry: lctx
                                    .mip_policy
                                    .search
                                    .cut_loop
                                    .zero_root_flags_on_branch_entry
                                    .is_on(),
                                discovered_incumbent: Some(inc),
                            },
                        )),
                    ));
                }
            }

            let total_lp_work = lp_work.saturating_add(state.sync_phase.pending_purge_lp_work());
            state.sync_phase = phase::RootCutSyncPhase::Steady;
            let decision = state.controller.record_round_with_roi_work(
                added_this_round,
                nnz_this_round,
                (sep_work_spent, sep_work_spent.saturating_add(total_lp_work)),
                state.root_node.bound.lower.as_ref(),
                lctx.initial_incumbent.map(|i| &i.point.objective),
                clock::CancelToken::any_cancelled(lctx.cancel),
            );
            state.counters.rounds_done = state.counters.rounds_done.saturating_add(1);
            if matches!(decision, scheduler::CutLoopDecision::Stop(_)) {
                if !lctx
                    .mip_policy
                    .search
                    .cut_loop
                    .defer_purge_to_next_round
                    .is_on()
                {
                    let (deactivated_in_lp, compacted) = aging::deactivate_stale_cuts_and_age_pool(
                        lctx.mip_policy,
                        muts.lp,
                        muts.cut_pool,
                        &mut state.ledger.applied_dyn_rows,
                        &mut state.ledger.applied_order,
                        &mut state.ledger.slack_streaks,
                        muts.det_clock,
                    )?;
                    if compacted {
                        aging::reapply_trail_fixings_to_lp(prob, muts.root_trail, muts.lp)?;
                        aging::resync_ledger(
                            muts.lp,
                            muts.cut_pool,
                            &mut state.ledger,
                            muts.det_clock,
                        );
                    }
                    if deactivated_in_lp > 0 {
                        state.last_primals = None;
                        match purge::resolve_after_purge(
                            purge::PurgeResolveEnv {
                                ctx: lctx.ctx,
                                mip_policy: lctx.mip_policy,
                                initial_incumbent: lctx.initial_incumbent,
                                has_frac_lazy: lctx.has_frac_lazy,
                            },
                            muts.lp,
                            &mut state.root_node,
                            (muts.det_clock, muts.global_clock, muts.delta, lctx.cancel),
                        )? {
                            purge::PurgeResolveResult::StopOrClose(outcome) => {
                                return Ok(prepare::StepFlow::Return(outcome));
                            }
                            purge::PurgeResolveResult::StopCutting => {}
                            purge::PurgeResolveResult::Resolved { primals, .. } => {
                                if primals.is_some() {
                                    state.last_primals = primals;
                                }
                            }
                        }
                    }
                }
                return Ok(prepare::StepFlow::Break);
            }
            Ok(prepare::StepFlow::Continue)
        }
        session::LpOutcome::Unsolved { cause, bound } => {
            if let Some(outcome) = purge::handle_unsolved_outcome(
                lctx.ctx,
                &mut state.root_node,
                cause,
                bound,
                post_lp_check,
            ) {
                return Ok(prepare::StepFlow::Return(outcome));
            }
            Ok(prepare::StepFlow::Break)
        }
    }
}

pub(super) fn apply_root_face_fixings(
    active_level: milp_core::problem::objective::LevelId,
    cutoff_val: milp_core::space::validity::Validity,
    face_fixings: &[(milp_core::problem::column::Id, milp_core::domain::Side, i64)],
    root_trail: &mut trail::BranchTrail,
    lp: &mut session::LpSession,
    fixings: &mut reduced_costs::GlobalFixingTable,
    deltas: &mut Vec<trail::PendingBoundDelta>,
) -> Result<bool, search::SearchError> {
    let mut rc_fixings = Vec::new();
    for &(col, side, val) in face_fixings {
        match root_trail.tighten(
            col,
            side,
            val,
            kernel_trail::TrailReason::ObjectiveCutoff {
                level: active_level,
            },
            trail::BoxOrigin::Exact,
            false,
        ) {
            Ok(kernel_trail::TightenOutcome::Tightened) => {
                match lp.tighten_column(col, side, val)? {
                    bound::Tightened::Applied | bound::Tightened::Unchanged => {}
                    bound::Tightened::Empty => {
                        return Err(search::SearchError::Invariant {
                            detail: invariant::Error::new(
                                &"root_cuts::apply_root_face_fixings::lp_box_desync",
                            ),
                        });
                    }
                }
                rc_fixings.push(reduced_costs::GlobalFixing::new(col, side, val, cutoff_val));
                deltas.push(
                    trail::PendingBoundDelta::new(col, side, val, trail::BoxOrigin::Exact)
                        .with_depth(0),
                );
            }
            Ok(kernel_trail::TightenOutcome::Unchanged) => {}
            Ok(kernel_trail::TightenOutcome::Conflict) => return Ok(true),
            Err(err) => {
                return Err(search::SearchError::Model {
                    detail: err.to_string(),
                });
            }
        }
    }
    if !rc_fixings.is_empty() {
        // Updated entry count is informational; all face fixings are merged.
        let _ = fixings.merge_fixings(&rc_fixings);
    }

    Ok(false)
}
