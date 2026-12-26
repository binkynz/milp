//! Settled `AuxSettlement` adoption when the primary root LP remains unsettled.

use milp_core::clock;
use milp_model::lp_bridge::{basis, completion_working, session, verify};
use milp_model::policy;

use super::merge;
use crate::par_root::{self, opening};
use crate::{self as search, clock_merge};

pub(super) fn try_settle_or_adopt_aux(
    req_in: &par_root::ParRootRequest<'_>,
    targets: &mut par_root::ParRootTargets<'_>,
    acc: &mut par_root::ParRootState,
    cut_loop: &mut merge::CutLoopCarry,
    settlement: basis::AuxSettlement,
    aux_rc: Option<verify::RawReducedCostBundle>,
) -> Result<Option<par_root::ParRootOutcome>, search::SearchError> {
    let mip_policy = req_in.mip_policy;
    let cancel = req_in.cancel;
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, targets.global_clock, cancel)
    {
        return Ok(Some(std::mem::take(acc).stopped(reason)));
    }
    let global_rem = search::remaining_work_sub_ticks(mip_policy, targets.global_clock);
    let settle_cap = settle_cap_from_policy(mip_policy.search.budgets.root_stage_cap);
    let decision = targets
        .det_clock
        .run_with_stop(global_rem, clock::ZeroStop::FloorToOne, |active_clk| {
            completion_working::settle_primary_or_adopt_aux(
                targets.primary_lp,
                policy::PositiveCount::const_new(64),
                settle_cap,
                Some(settlement),
                mip_policy.lp_bridge.aux_settle_adopt_settled,
                cancel,
                active_clk,
            )
        })
        .value?;
    targets.delta.lp_solves = targets.delta.lp_solves.saturating_add(1);
    targets.delta.simplex_pivots = targets
        .delta
        .simplex_pivots
        .saturating_add(targets.primary_lp.last_solve_pivots());
    clock_merge::charge_root_node_lp(targets.det_clock, targets.global_clock, targets.delta);

    match decision {
        completion_working::SettleDecision::AdoptedAux(adopted) => {
            if aux_rc.is_some() {
                acc.best_reduced_costs = aux_rc;
            }
            return adopt_aux(req_in, targets, acc, cut_loop, adopted);
        }
        completion_working::SettleDecision::PrimaryOptimal {
            objective_approx,
            safe_bound,
            basis,
        } => {
            if let Some(sb) = safe_bound {
                opening::raise_dual_bound(req_in, targets, acc, sb.value(), true);
            }
            if let Some(rc) = targets.primary_lp.take_reduced_costs() {
                acc.best_reduced_costs = Some(rc);
            }
            if let Some(primal) = targets.primary_lp.primal_iterate() {
                adopt_optimal_point(acc, objective_approx, safe_bound, primal);
            }
            acc.best_basis = Some(basis);
            *cut_loop = merge::CutLoopCarry::default();
        }
        completion_working::SettleDecision::PrimaryInfeasible { verified } => {
            return Ok(settle_primary_infeasible_outcome(verified));
        }
        completion_working::SettleDecision::PrimaryCutoff { safe_bound } => {
            opening::raise_dual_bound(req_in, targets, acc, safe_bound.value(), true);
            acc.last_lp_outcome = Some(session::LpOutcome::Cutoff { safe_bound });
            *cut_loop = merge::CutLoopCarry::default();
        }
        completion_working::SettleDecision::Unsolved(_) => {}
    }

    Ok(None)
}

/// Loads the settled auxiliary basis into the primary LP and takes over its bound and point.
fn adopt_aux(
    req_in: &par_root::ParRootRequest<'_>,
    targets: &mut par_root::ParRootTargets<'_>,
    acc: &mut par_root::ParRootState,
    cut_loop: &mut merge::CutLoopCarry,
    adopted: basis::AuxSettlement,
) -> Result<Option<par_root::ParRootOutcome>, search::SearchError> {
    let bas = adopted.basis;
    let _ = crate::load_basis_or_cold(targets.primary_lp, &bas)?;
    acc.best_basis = Some(bas);
    *cut_loop = merge::CutLoopCarry::default();
    match adopted.outcome {
        basis::SettledOutcome::Infeasible { .. } => {
            return Ok(Some(par_root::ParRootOutcome::Infeasible));
        }
        basis::SettledOutcome::Cutoff { bound } => {
            opening::raise_dual_bound(req_in, targets, acc, bound.value(), true);
            acc.last_lp_outcome = Some(session::LpOutcome::Cutoff { safe_bound: bound });
        }
        basis::SettledOutcome::Optimal {
            safe_bound,
            objective_approx,
            primal_values,
        } => {
            if let Some(sb) = safe_bound {
                opening::raise_dual_bound(req_in, targets, acc, sb.value(), true);
            }
            let mut dense_p = vec![0.0_f64; req_in.ctx.problems.problem.columns().len()];
            for (slot_u32, val) in primal_values {
                if let Some(d) = dense_p.get_mut(slot_u32 as usize) {
                    *d = val;
                }
            }
            adopt_optimal_point(acc, objective_approx, safe_bound, dense_p);
        }
    }

    Ok(None)
}

fn adopt_optimal_point(
    acc: &mut par_root::ParRootState,
    objective_approx: f64,
    safe_bound: Option<milp_simplex::bound::Safe>,
    primal: Vec<f64>,
) {
    acc.settled_primals = Some(primal.clone());
    acc.steering_primals = Some(primal.clone());
    acc.last_lp_outcome = Some(session::LpOutcome::Optimal {
        objective_approx,
        safe_bound,
        primal_dual_verified: safe_bound.is_some(),
        primal,
    });
}

pub(super) fn settle_primary_infeasible_outcome(
    verified: bool,
) -> Option<par_root::ParRootOutcome> {
    verified.then_some(par_root::ParRootOutcome::Infeasible)
}

/// Planning budget for `settle_primary_or_adopt_aux`, derived purely from policy so outer
/// global work limits never enter the simplex planning frame (only the stop frame).
pub(super) fn settle_cap_from_policy(
    root_stage_cap: Option<policy::DetBudget>,
) -> policy::DetBudget {
    root_stage_cap.map_or(policy::DetBudget::from_sub_ticks(u64::MAX / 4), |cap| {
        cap.max(policy::DetBudget::from_sub_ticks(1))
    })
}

#[cfg(test)]
mod tests;
