//! Search-node evaluation utilities handling exact dual-bound domination, fractional candidate
//! extraction, dual-bound polish triggers, and relaxation solving with optional tree cuts.

use std::sync::atomic::AtomicBool;

use milp_core::problem::{self, column, objective};
use milp_core::space::validity;
use milp_core::{clock, domain, row_origin};
use milp_cuts::{control as scheduler, control::tree_policy, exact, pool};
use milp_exact::number;
use milp_model::kernel::{cert_policy, cut, metrics};
use milp_model::lp_bridge::{basis, completion, session};
use milp_model::policy;

use crate::branch::{self, candidate, candidate_lazy, state, store, trail, tree_cuts};

mod candidates;
mod integral;
mod polish;
pub use self::candidates::collect_fractional_candidates;
pub(crate) use self::candidates::{
    DenseCandidateScores, collect_fractional_candidates_basic_dense,
    collect_fractional_candidates_dense, has_fractional_integer_in,
};
pub use self::integral::{
    IntegralNodeDisposition, IntegralNodeRequest, LeafClosureProof, evaluate_integral_node,
    fallback_branch_rejected_integral,
};
pub(crate) use self::polish::{
    DualPolishRequest, polish_optimal_dual_bound, should_polish_dual_bound,
};
pub(crate) use super::tree_cuts::NodeCutRoundRequest;
pub(crate) use super::tree_cuts::TreeCutController;

/// Checks whether a verified dual lower bound `node_lb` is dominated by `incumbent_bound`.
#[must_use]
pub fn is_bound_dominated(
    prob: &problem::Problem,
    position: objective::Position,
    node_lb: Option<&number::Rational>,
    incumbent_bound: Option<&number::Rational>,
) -> bool {
    let (Some(lb), Some(inc)) = (node_lb, incumbent_bound) else {
        return false;
    };
    if lb > inc {
        return true;
    }

    lb == inc && prob.tie().entries().is_empty() && position == objective::Position::Last
}

/// Computes node validity scope given `ctx` and `node` (`Global` at root, `Below(node.id)` below).
#[must_use]
pub fn node_validity(ctx: &state::LevelContext, node: &store::StoredNode) -> validity::Validity {
    if node.tree.depth == 0 {
        ctx.objective.base_validity
    } else {
        ctx.objective
            .base_validity
            .join(validity::Validity::below(node.id))
            .unwrap_or_else(|| validity::Validity::below(node.id))
    }
}

/// Returns total LP primal integrality gap scaled in parts-per-million (`0` when integral).
#[expect(dead_code, reason = "retained branching evaluation helper")]
#[must_use]
pub fn compute_fractionality_ppm(prob: &problem::Problem, primals: &[f64]) -> u64 {
    let mut sum_frac = 0.0_f64;
    for (col_id, col_def) in prob.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(&val) = primals.get(col_id.slot()) else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let frac = (val - val.round()).abs();
        if frac > branch::INTEGRALITY_EPS {
            sum_frac += frac;
        }
    }
    let scaled = (sum_frac * 1_000_000.0).min((u64::MAX / 4) as f64);

    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled >= 0.0 is explicitly clamped below u64::MAX / 4"
    )]
    {
        scaled.round() as u64
    }
}

/// Builds a [`scheduler::WorkerRoundSummary`] recording cuts, nonzeros, and work after a cut round.
#[expect(dead_code, reason = "retained branching evaluation helper")]
#[must_use]
pub const fn build_worker_round_summary(
    cuts_applied: usize,
    nnz_applied: usize,
    work_spent: u64,
    rounds_completed: u32,
) -> scheduler::WorkerRoundSummary {
    scheduler::WorkerRoundSummary::new(cuts_applied, nnz_applied, work_spent, rounds_completed)
}

/// Evaluates whether a candidate rejection closes an integral relaxation leaf permanently.
#[expect(dead_code, reason = "retained branching evaluation helper")]
#[must_use]
pub fn is_exact_integral_rejection(
    certified: policy::CertifiedMode,
    rejection: Option<&candidate::RejectionReason>,
) -> bool {
    let exact_rejected = matches!(
        rejection,
        Some(
            candidate::RejectionReason::Completion(completion::CompletionStatus::Infeasible)
                | candidate::RejectionReason::ProblemViolation(_)
                | candidate::RejectionReason::Cutoff
                | candidate::RejectionReason::HeldLevelViolated { .. }
                | candidate::RejectionReason::LazyViolated { .. }
        )
    );
    exact_rejected
        && (!cert_policy::CertificationPolicy::from_mode(certified).emit_vipr_certificate
            || matches!(
                rejection,
                Some(
                    candidate::RejectionReason::Completion(
                        completion::CompletionStatus::Infeasible
                    ) | candidate::RejectionReason::Cutoff
                        | candidate::RejectionReason::ProblemViolation(_)
                )
            ))
}

/// Mutable worker outputs accumulated across optional in-tree relaxation cut separation.
#[non_exhaustive]
pub struct RelaxSolveTargets<'a> {
    /// Optional synchronized cut pool.
    pub cut_pool: Option<&'a mut pool::CutPool>,
    /// Worker metrics accumulator.
    pub metrics: &'a mut metrics::MetricsDelta,
    /// Globally valid cuts emitted during this step.
    pub emitted_cuts: &'a mut Vec<cut::Cut>,
    /// Active pool row references applied during this step.
    pub applied_cut_refs: &'a mut Vec<row_origin::RowRef>,
}

/// Immutable request parameters for [`solve_relaxation_with_optional_cuts`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct RelaxSolveRequest<'a> {
    /// Active level context.
    pub ctx: &'a state::LevelContext,
    /// Active search node record.
    pub node: &'a store::StoredNode,
    /// Solver policies governing LP bridge and in-tree separation.
    pub mip: policy::MipPolicy,
    /// Whether in-tree cut rounds should execute on optimal fractional relaxations.
    pub tree_cuts_enabled: policy::Switch,
    /// Active verified incumbent objective bound at this level.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Safe scaled integer LP objective cutoff.
    pub lp_cutoff: Option<i64>,
    /// Cooperative cancellation flag.
    pub cancel: Option<&'a AtomicBool>,
}

/// Solves the current LP relaxation and conditionally triggers one in-tree cut/lazy separation round.
#[expect(dead_code, reason = "retained branching evaluation helper")]
pub fn solve_relaxation_with_optional_cuts(
    req: RelaxSolveRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    targets: RelaxSolveTargets<'_>,
    clock: &mut clock::DetClock,
) -> Result<session::LpOutcome, branch::BranchError> {
    let mut tree_cuts = tree_cuts::TreeCutController::default();
    let mut cut_scheduler = scheduler::CutSchedulerState::new(req.mip.cuts.strategy);

    solve_relaxation_with_tree_cuts(
        req,
        trail,
        lp,
        targets,
        &mut tree_cuts,
        &mut cut_scheduler,
        clock,
    )
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "test compatibility entry point")
)]
pub(crate) fn solve_relaxation_with_tree_cuts(
    req: RelaxSolveRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    targets: RelaxSolveTargets<'_>,
    tree_cuts: &mut tree_cuts::TreeCutController,
    cut_scheduler: &mut scheduler::CutSchedulerState,
    clock: &mut clock::DetClock,
) -> Result<session::LpOutcome, branch::BranchError> {
    let (outcome, _) = solve_relaxation_with_tree_cuts_and_basis(
        req,
        trail,
        lp,
        targets,
        (tree_cuts, cut_scheduler),
        clock,
    )?;

    Ok(outcome)
}

pub(crate) fn solve_relaxation_with_tree_cuts_and_basis(
    req: RelaxSolveRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    targets: RelaxSolveTargets<'_>,
    cut_state: (
        &mut tree_cuts::TreeCutController,
        &mut scheduler::CutSchedulerState,
    ),
    clock: &mut clock::DetClock,
) -> Result<(session::LpOutcome, Option<basis::BasisState>), branch::BranchError> {
    let (tree_cuts, cut_scheduler) = cut_state;
    tree_cuts.sync_reset_if_cleared(cut_scheduler);
    let cert_pol = cert_policy::CertificationPolicy::from_policy(req.mip.cert);
    let rc_raw_cutoff = (!cert_pol.emit_vipr_certificate)
        .then_some(req.incumbent_bound)
        .flatten()
        .map(|inc| {
            req.ctx
                .objective
                .strict_rc_cutoff(&req.ctx.problems.problem, inc)
                - number::Rational::from(req.ctx.objective.offset)
        });
    let lp_req = session::LpRequest::from_policy(&req.mip.lp_bridge)
        .with_cutoff(req.lp_cutoff)
        .with_reduced_costs(if rc_raw_cutoff.is_some() {
            policy::Switch::On
        } else {
            policy::Switch::Off
        });
    targets.metrics.lp_solves = targets.metrics.lp_solves.saturating_add(1);
    let lp_before = clock.spent_sub_ticks();
    let mut lp_outcome = lp
        .solve_with_rc_cutoff(lp_req, rc_raw_cutoff.as_ref(), req.cancel, clock)
        .map_err(branch::BranchError::Session)?;
    targets.metrics.simplex_pivots = targets
        .metrics
        .simplex_pivots
        .saturating_add(lp.last_solve_pivots());
    let lp_delta = clock.spent_sub_ticks().saturating_sub(lp_before);
    targets
        .metrics
        .add_phase_sub_ticks(metrics::Phase::NodeLp, lp_delta);
    targets.metrics.node_lp_sub_ticks = targets.metrics.node_lp_sub_ticks.saturating_add(lp_delta);
    tree_cuts.record_node_lp_work(lp_delta);

    let mut pre_cut_basis: Option<basis::BasisState> = None;
    if req.tree_cuts_enabled.is_on()
        && req.mip.cuts.enabled.is_on()
        && !cert_pol.require_certified_cuts
        && let session::LpOutcome::Optimal {
            ref primal,
            ref safe_bound,
            ..
        } = lp_outcome
    {
        let init_lb = safe_bound
            .map(|sb| req.ctx.objective.bound_from_safe(sb.value()))
            .max(req.node.bound.lower.clone());
        let dominated = is_bound_dominated(
            &req.ctx.problems.problem,
            req.ctx.objective.position,
            init_lb.as_ref(),
            req.incumbent_bound,
        );
        let has_fractional_lazy = candidate_lazy::LazyEvaluator::has_fractional_families(
            &req.ctx.problems.original_problem,
        );
        let mut decision = if dominated {
            None
        } else {
            Some(tree_cuts.evaluate_node(
                req.mip.cuts,
                req.node.tree.depth,
                init_lb.as_ref(),
                req.incumbent_bound,
                tree_cuts::incumbent_domination_mode(req.ctx),
                cut_scheduler,
            ))
        };
        let mut separate_cuts = decision.is_some_and(|dec| dec.is_eligible());
        if !dominated
            && (separate_cuts || has_fractional_lazy)
            && let Some(pool) = targets.cut_pool
        {
            if let Some(ref mut dec) = decision
                && dec.is_eligible()
            {
                let initial_rows = req.ctx.problems.problem.constraints().linear_count().max(1);
                let initial_nnz = req.ctx.problems.kernel_model.total_nnz().max(1);
                let (dyn_rows, dyn_nnz, scanned_slots) = lp.dynamic_cut_footprint();
                if scanned_slots > 0 {
                    let scan_ops = u64::try_from(scanned_slots)
                        .unwrap_or(u64::MAX)
                        .saturating_add(u64::try_from(dyn_nnz).unwrap_or(u64::MAX));
                    let scan_before = clock.spent_sub_ticks();
                    clock.record(clock::CounterFamily::Scan, scan_ops);
                    let scan_delta = clock.spent_sub_ticks().saturating_sub(scan_before);
                    targets
                        .metrics
                        .add_phase_sub_ticks(metrics::Phase::TreeCuts, scan_delta);
                    tree_cuts.record_tree_cut_scan_work(scan_delta);
                    dec.work_allowance_sub_ticks =
                        dec.work_allowance_sub_ticks.saturating_sub(scan_delta);
                }
                tree_cuts.update_lp_footprint(initial_rows, initial_nnz, dyn_rows, dyn_nnz);
                tree_cuts.refresh_density_decision(req.mip.cuts, dec);
                if dec.work_allowance_sub_ticks == 0 {
                    separate_cuts = false;
                }
            }
            let active_family_bits = if separate_cuts {
                decision
                    .filter(tree_policy::NodeCutDecision::is_eligible)
                    .map(|dec| dec.active_family_bits)
            } else {
                None
            };
            let mut eff_cuts_policy = req.mip.cuts;
            if let Some(bits) = active_family_bits {
                eff_cuts_policy.family_bits = bits;
            }
            let mut controller = tree_cuts.build_node_controller(
                eff_cuts_policy,
                req.node.tree.depth,
                req.ctx,
                lp_delta,
                init_lb.clone(),
                pool,
            );
            let budget = if separate_cuts
                && let Some(dec) = decision.filter(tree_policy::NodeCutDecision::is_eligible)
            {
                tree_cuts.node_round_budget(&controller, &dec, cut_scheduler)
            } else {
                scheduler::RoundBudget::new(0, 0, 0)
            };
            let mut runtime = tree_cuts::NodeCutRoundRuntime {
                cut_pool: pool,
                controller: &mut controller,
                budget,
                metrics_delta: targets.metrics,
                clock,
                rc_raw_cutoff: rc_raw_cutoff.clone(),
                ablation: Some(&tree_cuts.ablation),
            };
            let (round_res, round_stats, cut_basis) =
                tree_cuts::run_node_cut_round_with_controller(
                    NodeCutRoundRequest {
                        ctx: req.ctx,
                        node: req.node,
                        primals: primal,
                        cuts_policy: eff_cuts_policy,
                        lp_cutoff: req.lp_cutoff,
                        cancel: req.cancel,
                    },
                    trail,
                    lp,
                    &mut runtime,
                )?;
            if cut_basis.is_some() {
                pre_cut_basis = cut_basis;
            }
            if separate_cuts {
                tree_cuts.record_round_outcome(
                    req,
                    init_lb.as_ref(),
                    round_stats,
                    round_res.resolved_lp.as_ref(),
                    (&mut controller, cut_scheduler),
                );
            }
            targets.metrics.cuts_applied = targets
                .metrics
                .cuts_applied
                .saturating_add(round_res.cuts_applied_count);
            targets.emitted_cuts.extend(round_res.emitted_cuts);
            targets.applied_cut_refs.extend(round_res.applied_cut_refs);
            if let Some(updated_lp) = round_res.resolved_lp {
                lp_outcome = updated_lp;
            }
        }
    }

    Ok((lp_outcome, pre_cut_basis))
}

pub(super) fn build_column_sides(
    prob: &problem::Problem,
    trail: &trail::BranchTrail,
) -> Vec<exact::BoundSides> {
    prob.columns()
        .iter()
        .map(|(cid, c)| {
            if let Some(cb) = trail.box_of(cid)
                && let Ok(bounds) = domain::Bounds::steered(cb.lower, cb.upper)
            {
                let lo_auth =
                    if trail.origin_of(cid, domain::Side::Lower) == trail::BoxOrigin::Exact {
                        exact::SideAuthority::Exact
                    } else {
                        exact::SideAuthority::Steering
                    };
                let hi_auth =
                    if trail.origin_of(cid, domain::Side::Upper) == trail::BoxOrigin::Exact {
                        exact::SideAuthority::Exact
                    } else {
                        exact::SideAuthority::Steering
                    };
                exact::BoundSides::new(bounds, lo_auth, hi_auth)
            } else {
                exact::BoundSides::from_column(c)
            }
        })
        .collect()
}

pub(super) fn build_linear_row_sides(prob: &problem::Problem) -> Vec<exact::BoundSides> {
    prob.constraints()
        .iter()
        .map(|(_, con)| match con.as_linear() {
            Some(lin) => exact::BoundSides::from_linear_constraint(lin),
            None => exact::BoundSides::new(
                domain::Bounds::ZERO,
                exact::SideAuthority::Steering,
                exact::SideAuthority::Steering,
            ),
        })
        .collect()
}

#[cfg(test)]
mod tests;
