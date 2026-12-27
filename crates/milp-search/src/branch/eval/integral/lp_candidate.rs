//! Leaf-closure proof confirmation, exact objective dominance checks, and working-LP
//! candidate certification for integral search nodes.

use milp_core::problem::{self, column, objective};
use milp_core::{clock, domain};
use milp_exact::number;
use milp_model::kernel::model;
use milp_model::lp_bridge::{completion, completion_working, session};
use milp_model::policy;

use crate::branch::{self, trail};

/// Confirms whether a closing integral leaf has a proven dual bound dominating `target_bound`
/// (typically the leaf incumbent objective or cutoff bound) or a fixed-singleton column box.
///
/// The node basis may stand within simplex tolerance of the optimum without reaching it. Its
/// exact dual value then falls short of a target the leaf attains, so the leaf is re-solved under
/// strict tolerances and polished again when it has no integer column left to split, or when it
/// misses by rounding alone: a split hands the same rounding to both children.
///
/// Must not execute under an expiring `StopFrame`: `exact_dual_polish` returns `None` immediately
/// when `clock.is_frame_expired()`, which degrades a provable leaf into sticky
/// [`super::LeafClosureProof::Unproved`] and prevents `open_work` from advancing the dual bound.
pub(super) fn confirm_leaf_closure(
    req: &super::IntegralNodeRequest<'_>,
    target_bound: Option<&number::Rational>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    clock: &mut clock::DetClock,
) -> Result<super::LeafClosureProof, branch::BranchError> {
    let prob = &req.ctx.problems.problem;
    // Downstream lex levels optimize in subsequent passes after installing the hold
    // constraint, so `lb >= target_bound` proves active-level optimality on `Position::Earlier`
    // as long as no in-pass tie order (`prob.tie()`) or multi-level `incumbent_rank` is active.
    let ties_prune = prob.tie().entries().is_empty() && req.incumbent_rank.is_none();
    let dominates_target = |lb: &number::Rational| {
        target_bound.is_none_or(|t| if ties_prune { lb >= t } else { lb > t })
    };
    if req.own_lower_proven == super::LeafClosureProof::Proven
        && req.node_lower.is_some_and(dominates_target)
    {
        return Ok(super::LeafClosureProof::Proven);
    }
    let num_cols = prob.columns().len();
    clock.record_scan(num_cols.max(1));
    let is_fixed = |col_id| {
        trail.box_of(col_id).is_some_and(|cbox| {
            matches!(
                (cbox.lower, cbox.upper),
                (domain::Endpoint::Finite(lo), domain::Endpoint::Finite(hi)) if lo == hi
            )
        })
    };
    let mut integers_fixed = true;
    let mut continuous_fixed = true;
    for (col_id, col_def) in prob.columns().iter() {
        if col_def.integrality() == column::Integrality::Integer {
            integers_fixed &= is_fixed(col_id);
        } else {
            continuous_fixed &= is_fixed(col_id);
        }
    }
    if integers_fixed && continuous_fixed {
        return Ok(super::LeafClosureProof::Proven);
    }

    let node_bound = polished_leaf_bound(req, lp, clock);
    if node_bound.as_ref().is_some_and(dominates_target) {
        return Ok(super::LeafClosureProof::Proven);
    }
    let falls_short = match (target_bound, node_bound.as_ref().or(req.node_lower)) {
        (Some(target), Some(bound)) => bound < target,
        _ => true,
    };
    let misses_by_rounding = target_bound
        .zip(node_bound.as_ref())
        .is_some_and(|(target, bound)| is_rounding_shortfall(bound, target));
    if !(integers_fixed || misses_by_rounding)
        || !falls_short
        || clock::CancelToken::any_cancelled(req.cancel)
        || clock.is_frame_expired()
    {
        return Ok(super::LeafClosureProof::Unproved);
    }
    let lp_req =
        session::LpRequest::from_policy(&lp.policy()).with_capture_primal(policy::Switch::Off);
    let strict = lp.solve_warm_strict(lp_req, req.cancel, clock)?;
    let proven = match strict {
        session::LpOutcome::Infeasible { verified: true, .. } => true,
        // The strict pass hands its basis back unsettled, so the base policy confirms it first.
        session::LpOutcome::Optimal { .. } => {
            matches!(
                lp.solve(lp_req, req.cancel, clock)?,
                session::LpOutcome::Optimal { .. }
            ) && polished_leaf_bound(req, lp, clock)
                .as_ref()
                .is_some_and(dominates_target)
        }
        _ => false,
    };

    Ok(if proven {
        super::LeafClosureProof::Proven
    } else {
        super::LeafClosureProof::Unproved
    })
}

/// Largest relative shortfall taken for simplex rounding rather than a slightly fractional point.
const ROUNDING_SHORTFALL: f64 = 1e-12;

/// Whether `bound` falls short of `target` by rounding alone. Only steers the strict re-solve:
/// the leaf still closes on an exact bound.
fn is_rounding_shortfall(bound: &number::Rational, target: &number::Rational) -> bool {
    let (bound, target) = (bound.to_f64_lossy(), target.to_f64_lossy());

    target - bound <= ROUNDING_SHORTFALL * target.abs().max(1.0)
}

/// Exact dual bound of the leaf LP's settled basis on the objective lattice.
fn polished_leaf_bound(
    req: &super::IntegralNodeRequest<'_>,
    lp: &mut session::LpSession,
    clock: &mut clock::DetClock,
) -> Option<number::Rational> {
    let raw = lp.exact_dual_polish(
        &req.ctx.problems.kernel_model,
        lp.policy().node_work_cap,
        clock,
        req.cancel,
    )?;

    Some(req.ctx.objective.snap_rational_to_lattice(&raw))
}

#[must_use]
pub(super) fn is_exact_obj_dominated(
    prob: &problem::Problem,
    req: &super::IntegralNodeRequest<'_>,
    bound: &number::Rational,
) -> bool {
    let Some(inc) = req.incumbent_bound else {
        return false;
    };
    if bound > inc {
        return true;
    }

    bound == inc
        && req.ctx.objective.active_slot == 0
        && req.incumbent_rank.is_none()
        && prob.tie().entries().is_empty()
        && req.ctx.objective.position == objective::Position::Last
}

pub(super) fn partial_integer_objective_lower_bound(
    km: &model::Model,
    obj_slot: usize,
    int_vals: &[i64],
    trail: &trail::BranchTrail,
    clock: &mut clock::DetClock,
) -> Option<number::Rational> {
    let terms = km.level_terms(obj_slot);
    clock.record_scan(terms.len().max(1));
    let level_spec = km.levels().get(obj_slot)?;
    let mut sum = level_spec.offset;
    for term in terms {
        let col_spec = km.columns().get(term.column.slot())?;
        let contrib = if col_spec.integrality == column::Integrality::Integer {
            let v = *int_vals.get(term.column.slot())?;
            i128::from(term.coeff).checked_mul(i128::from(v))?
        } else if term.coeff == 0 {
            0
        } else {
            let (lo_ep, hi_ep) = match trail.box_of(term.column) {
                Some(cbox) => (cbox.lower, cbox.upper),
                None => (col_spec.lower, col_spec.upper),
            };
            let ep = if term.coeff > 0 { lo_ep } else { hi_ep };
            match ep {
                domain::Endpoint::Finite(bound) => {
                    i128::from(term.coeff).checked_mul(i128::from(bound))?
                }
                domain::Endpoint::Free => return None,
            }
        };
        sum = sum.checked_add(contrib)?;
    }

    Some(number::Rational::from(sum))
}

pub(super) enum NodeLpCandidate {
    /// Exact completed point in reduced column order.
    Exact(Vec<number::Rational>),
    /// Safe LP or exact bounds proved the fixed-integer subproblem cannot beat the incumbent.
    CutoffDominated,
    /// The node is settled without a candidate (rejected or paused).
    Settled(Box<super::IntegralNodeDisposition>),
}

/// Builds the exact candidate of an LP-integral node with continuous columns from the node LP:
/// first by certifying the node basis vertex, then (only if that fails) by a warm, charged,
/// resumable fixed-integer re-solve on the working LP, and last by the reduced exact completion
/// when the working LP's vertex cannot satisfy rows it does not model (indicator payloads).
pub(super) fn node_lp_candidate(
    req: &super::IntegralNodeRequest<'_>,
    int_vals: &[i64],
    fixed: &mut Vec<(column::Id, i64)>,
    lp: &mut session::LpSession,
    clock: &mut clock::DetClock,
) -> Result<NodeLpCandidate, branch::BranchError> {
    let prob = &req.ctx.problems.problem;
    let km = &req.ctx.problems.kernel_model;
    if let completion::CompletionStatus::OptimalExact { values } =
        completion_working::certify_lp_vertex(lp, km, req.cancel, clock)
    {
        return Ok(NodeLpCandidate::Exact(values));
    }

    fixed.clear();
    fixed.extend(
        prob.columns()
            .iter()
            .filter(|(_, c)| c.integrality() == column::Integrality::Integer)
            .filter_map(|(id, _)| int_vals.get(id.slot()).map(|&v| (id, v))),
    );
    let node_work = lp.policy().node_work_cap;
    let completion_cutoff = req.incumbent_bound.map(|inc| {
        let ties_prune = prob.tie().entries().is_empty()
            && req.ctx.objective.active_slot == 0
            && req.ctx.objective.position == objective::Position::Last
            && req.incumbent_rank.is_none();
        let lp_cutoff = if ties_prune {
            req.ctx.objective.safe_lp_cutoff(prob, inc)
        } else {
            req.ctx.objective.safe_lp_cutoff_without_ties(inc)
        };
        completion_working::CompletionCutoff {
            lp_cutoff,
            canonical_bound: inc,
            offset: req.ctx.objective.offset,
            ties_prune,
        }
    });
    let done = completion_working::complete_on_working_lp_with_cutoff(
        lp,
        km,
        fixed,
        completion_working::WorkingCompletionOptions {
            work: node_work,
            warm: req.node.payload.completion_basis.as_ref(),
            cutoff: completion_cutoff.as_ref(),
        },
        req.cancel,
        clock,
    )
    .map_err(branch::BranchError::Session)?;
    if done.cutoff_dominated {
        return Ok(NodeLpCandidate::CutoffDominated);
    }

    Ok(match done.status {
        completion::CompletionStatus::OptimalExact { values } => NodeLpCandidate::Exact(values),
        completion::CompletionStatus::Undecided
            if clock::CancelToken::any_cancelled(req.cancel) =>
        {
            NodeLpCandidate::Settled(Box::new(super::IntegralNodeDisposition::Paused {
                cancelled: true,
                resume_basis: None,
            }))
        }
        completion::CompletionStatus::Undecided if done.resume_basis.is_some() => {
            NodeLpCandidate::Settled(Box::new(super::IntegralNodeDisposition::Paused {
                cancelled: false,
                resume_basis: done.resume_basis,
            }))
        }
        completion::CompletionStatus::Infeasible => {
            NodeLpCandidate::Settled(Box::new(super::IntegralNodeDisposition::Rejected))
        }
        completion::CompletionStatus::Undecided => {
            // The working LP relaxes indicator payloads, so its vertex can solve the fixed LP yet
            // fail exact verification. The reduced completion activates those payload rows,
            // charged and capped by the policy node budget. Only a proven infeasible assignment
            // rejects the point; an undecided verdict proves nothing about this subtree, so the
            // node pauses without a resume basis and the worker splits it by fallback branching
            // where it can, instead of closing a subtree that may hold the optimum.
            let comp_req = completion::CompletionRequest::new(km, fixed, &req.lp_policy)
                .with_objective(req.ctx.objective.active_slot);
            let budget = completion::CompletionBudget {
                work_cap: req.lp_policy.node_work_cap.as_cap(),
                pivot_cap: req.lp_policy.max_node_pivots.get(),
            };
            match completion::try_solve_exact_completion_resumable(
                &comp_req, budget, None, req.cancel, clock,
            )?
            .status
            {
                completion::CompletionStatus::OptimalExact { values } => {
                    NodeLpCandidate::Exact(values)
                }
                completion::CompletionStatus::Infeasible => {
                    NodeLpCandidate::Settled(Box::new(super::IntegralNodeDisposition::Rejected))
                }
                completion::CompletionStatus::Undecided => {
                    NodeLpCandidate::Settled(Box::new(super::IntegralNodeDisposition::Paused {
                        cancelled: clock::CancelToken::any_cancelled(req.cancel),
                        resume_basis: None,
                    }))
                }
            }
        }
    })
}
