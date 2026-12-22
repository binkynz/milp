//! Settled `AuxSettlement` adoption when the primary root LP remains unsettled.

use milp_core::{clock, proof};
use milp_exact::{number, value};
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, completion_working, session, verify};
use milp_model::policy;

use crate::{self as search, branch};

pub(super) struct AuxAdoptState<'a> {
    pub(super) best_incumbent: &'a Option<search::IncumbentRecord>,
    pub(super) best_safe_bound: &'a mut Option<number::Rational>,
    pub(super) best_basis: &'a mut Option<basis::BasisState>,
    pub(super) settled_primals: &'a mut Option<Vec<f64>>,
    pub(super) steering_primals: &'a mut Option<Vec<f64>>,
    pub(super) last_lp_outcome: &'a mut Option<session::LpOutcome>,
    pub(super) best_reduced_costs: &'a mut Option<verify::RawReducedCostBundle>,
    pub(super) cut_loop_lp: &'a mut Option<Box<session::LpSession>>,
    pub(super) cut_loop_advanced: &'a mut bool,
    pub(super) candidate_ray: &'a Option<proof::Ray>,
}

pub(super) struct AuxAdoptTargets<'a> {
    pub(super) primary_lp: &'a mut session::LpSession,
    pub(super) global_clock: &'a mut clock::GlobalClock,
    pub(super) det_clock: &'a mut clock::DetClock,
    pub(super) delta: &'a mut metrics::MetricsDelta,
    pub(super) observer: &'a mut dyn search::SearchObserver,
}

pub(super) fn try_settle_or_adopt_aux(
    req_in: &super::super::ParRootRequest<'_>,
    targets: AuxAdoptTargets<'_>,
    state: AuxAdoptState<'_>,
    settlement: basis::AuxSettlement,
    aux_rc: Option<verify::RawReducedCostBundle>,
) -> Result<Option<super::super::ParRootOutcome>, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let cancel = req_in.cancel;
    let prob = &ctx.problems.problem;
    let AuxAdoptTargets {
        primary_lp,
        global_clock,
        det_clock,
        delta,
        observer,
    } = targets;

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        return Ok(Some(super::super::ParRootOutcome::Stopped {
            reason,
            best_dual_bound: state.best_safe_bound.clone(),
            incumbent: state.best_incumbent.clone(),
            candidate_ray: state.candidate_ray.clone(),
        }));
    }
    let global_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
    let settle_cap = settle_cap_from_policy(mip_policy.search.budgets.root_stage_cap);
    let decision = search::with_optional_stop_frame(det_clock, global_rem, |active_clk| {
        completion_working::settle_primary_or_adopt_aux(
            primary_lp,
            policy::PositiveCount::const_new(64),
            settle_cap,
            Some(settlement),
            mip_policy.lp_bridge.aux_settle_adopt_settled,
            cancel,
            active_clk,
        )
    })?;
    delta.lp_solves = delta.lp_solves.saturating_add(1);
    delta.simplex_pivots = delta
        .simplex_pivots
        .saturating_add(primary_lp.last_solve_pivots());
    let extra_delta = det_clock.take_delta();
    let extra_sub = extra_delta.sub_ticks();
    if extra_sub > 0 {
        delta.add_phase_sub_ticks(metrics::Phase::RootLp, extra_sub);
        delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(extra_sub);
        global_clock.merge_deltas([extra_delta]);
    }

    match decision {
        completion_working::SettleDecision::AdoptedAux(adopted) => {
            if aux_rc.is_some() {
                *state.best_reduced_costs = aux_rc;
            }
            let bas = adopted.basis;
            let _ = crate::load_basis_or_cold(primary_lp, &bas)?;
            *state.best_basis = Some(bas);
            *state.cut_loop_lp = None;
            *state.cut_loop_advanced = false;
            match adopted.outcome {
                basis::SettledOutcome::Infeasible { .. } => {
                    return Ok(Some(super::super::ParRootOutcome::Infeasible));
                }
                basis::SettledOutcome::Cutoff { bound } => {
                    maybe_update_safe_bound(
                        (ctx, mip_policy, cancel),
                        global_clock,
                        observer,
                        bound.value(),
                        state.best_safe_bound,
                        state.best_incumbent,
                    );
                    *state.last_lp_outcome = Some(session::LpOutcome::Cutoff { safe_bound: bound });
                }
                basis::SettledOutcome::Optimal {
                    safe_bound,
                    objective_approx,
                    primal_values,
                } => {
                    if let Some(sb) = safe_bound {
                        maybe_update_safe_bound(
                            (ctx, mip_policy, cancel),
                            global_clock,
                            observer,
                            sb.value(),
                            state.best_safe_bound,
                            state.best_incumbent,
                        );
                    }
                    let mut dense_p = vec![0.0_f64; prob.columns().len()];
                    for (slot_u32, val) in primal_values {
                        if let Some(d) = dense_p.get_mut(slot_u32 as usize) {
                            *d = val;
                        }
                    }
                    *state.settled_primals = Some(dense_p.clone());
                    *state.steering_primals = Some(dense_p.clone());
                    *state.last_lp_outcome = Some(session::LpOutcome::Optimal {
                        objective_approx,
                        safe_bound,
                        primal_dual_verified: safe_bound.is_some(),
                        primal: dense_p,
                    });
                }
            }
        }
        completion_working::SettleDecision::PrimaryOptimal {
            objective_approx,
            safe_bound,
            basis,
        } => {
            if let Some(sb) = safe_bound {
                maybe_update_safe_bound(
                    (ctx, mip_policy, cancel),
                    global_clock,
                    observer,
                    sb.value(),
                    state.best_safe_bound,
                    state.best_incumbent,
                );
            }
            if let Some(rc) = primary_lp.take_reduced_costs() {
                *state.best_reduced_costs = Some(rc);
            }
            if let Some(primal) = primary_lp.primal_iterate() {
                *state.settled_primals = Some(primal.clone());
                *state.steering_primals = Some(primal.clone());
                *state.last_lp_outcome = Some(session::LpOutcome::Optimal {
                    objective_approx,
                    safe_bound,
                    primal_dual_verified: safe_bound.is_some(),
                    primal,
                });
            }
            *state.best_basis = Some(basis);
            *state.cut_loop_lp = None;
            *state.cut_loop_advanced = false;
        }
        completion_working::SettleDecision::PrimaryInfeasible { verified } => {
            if let Some(outcome) = settle_primary_infeasible_outcome(verified) {
                return Ok(Some(outcome));
            }
        }
        completion_working::SettleDecision::PrimaryCutoff { safe_bound } => {
            maybe_update_safe_bound(
                (ctx, mip_policy, cancel),
                global_clock,
                observer,
                safe_bound.value(),
                state.best_safe_bound,
                state.best_incumbent,
            );
            *state.last_lp_outcome = Some(session::LpOutcome::Cutoff { safe_bound });
            *state.cut_loop_lp = None;
            *state.cut_loop_advanced = false;
        }
        completion_working::SettleDecision::Unsolved(_) => {}
    }
    Ok(None)
}

fn maybe_update_safe_bound(
    (ctx, mip_policy, cancel): (
        &branch::state::LevelContext,
        &policy::MipPolicy,
        Option<&clock::CancelToken>,
    ),
    global_clock: &clock::GlobalClock,
    observer: &mut dyn search::SearchObserver,
    raw_bound: value::Value,
    best_safe_bound: &mut Option<number::Rational>,
    best_incumbent: &Option<search::IncumbentRecord>,
) {
    let r = ctx.objective.bound_from_safe(raw_bound);
    if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
        *best_safe_bound = Some(r);
        if matches!(
            search::check_budget(mip_policy, global_clock, cancel),
            clock::CheckOutcome::Continue
        ) {
            search::report_dual_bound(
                observer,
                ctx.objective.active_level,
                best_safe_bound.as_ref(),
                best_incumbent.as_ref().map(|i| &i.point.objective),
                global_clock.cumulative_sub_ticks(),
            );
        }
    }
}

pub(super) fn settle_primary_infeasible_outcome(
    verified: bool,
) -> Option<super::super::ParRootOutcome> {
    verified.then_some(super::super::ParRootOutcome::Infeasible)
}

/// Planning budget for `settle_primary_or_adopt_aux`, derived purely from policy so outer
/// global work limits never enter the simplex planning frame (only the stop frame).
pub(super) fn settle_cap_from_policy(
    root_stage_cap: Option<policy::DetBudget>,
) -> policy::DetBudget {
    root_stage_cap
        .map(|c| {
            if c.sub_ticks() == 0 {
                policy::DetBudget::from_sub_ticks(1)
            } else {
                c
            }
        })
        .unwrap_or_else(|| policy::DetBudget::from_sub_ticks(u64::MAX / 4))
}
