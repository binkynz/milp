//! Candidate evaluation, lazy separation conversion, validity joining, and fallback branching.

use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_core::model::{column, problem, row};
use milp_core::space::{lazy, point, validity};
use milp_cuts::cut;
use milp_exact::number;
use milp_lp::{basis, completion, solver};
use milp_presolve::postsolve;

use crate::config::types;
use crate::metrics;
use crate::node::{self, candidate, spawn, state, store, worker};

pub(crate) fn is_exact_integral_rejection(
    certified: types::CertifiedMode,
    rejection: Option<&candidate::RejectionReason>,
) -> bool {
    let exact_rejected = matches!(
        rejection,
        Some(
            candidate::RejectionReason::Completion(
                completion::CompletionStatus::Infeasible | completion::CompletionStatus::Cutoff
            ) | candidate::RejectionReason::ProblemViolation(_)
                | candidate::RejectionReason::Cutoff
                | candidate::RejectionReason::HeldLevelViolated { .. }
                | candidate::RejectionReason::LazyViolated
        )
    );
    exact_rejected
        && (!certified.is_on()
            || matches!(
                rejection,
                Some(
                    candidate::RejectionReason::Completion(
                        completion::CompletionStatus::Infeasible
                            | completion::CompletionStatus::Cutoff
                    ) | candidate::RejectionReason::Cutoff
                        | candidate::RejectionReason::ProblemViolation(_)
                )
            ))
}

pub(crate) fn fallback_or_pause_node(
    spec: &node::NodeRunSpec<'_>,
    node: &store::NodeRecord,
    worker: &mut worker::WorkerState,
    cancel: Option<&AtomicBool>,
    node_lb: Option<number::Rational>,
    emitted_cuts: &mut Vec<cut::Cut>,
) -> node::NodeStepKind {
    if let Some(children) = spawn::fallback_branch_children(
        &spec.ctx.problems.problem,
        &worker.relaxation.trail,
        node,
        node_lb.as_ref(),
        &mut worker.runtime.node_allocator,
    ) && (children.len() == 2 || (!spec.cfg.runtime.certified.is_on() && !children.is_empty()))
    {
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        worker.pending.metrics.tree.branched =
            worker.pending.metrics.tree.branched.saturating_add(1);
        return node::NodeStepKind::FallbackBranched { children };
    }

    // All integer variables are already fixed on the node trail: resolve exact continuous
    // completion directly rather than spinning across epochs on an unsolved LP.
    let int_vals: Vec<i64> = spec
        .ctx
        .problems
        .problem
        .columns()
        .iter()
        .map(|(col_id, col_def)| {
            if col_def.integrality() == column::Integrality::Integer {
                worker
                    .relaxation
                    .trail
                    .bounds(col_id)
                    .map_or(0, |b| b.lower())
            } else {
                0
            }
        })
        .collect();
    let res = evaluate_candidate_with_limit(
        spec.ctx,
        spec.shared.incumbent_bound,
        candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
        None,
        &mut worker.runtime.clock,
        cancel,
    );
    if let Some(inc) = res.incumbent {
        let converted = lazy_rows_to_cuts(
            &res.lazy_rows,
            &spec.ctx.problems.postsolve,
            spec.ctx.objective.base_validity,
        );
        let lazy_cuts = converted.cuts.len();
        emitted_cuts.extend(converted.cuts);
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        worker.pending.metrics.tree.pruned = worker.pending.metrics.tree.pruned.saturating_add(1);
        return node::NodeStepKind::IntegralAccepted {
            children: Vec::new(),
            incumbent: Some(inc),
            lazy_cuts,
        };
    }
    if !res.lazy_rows.is_empty() {
        let converted = lazy_rows_to_cuts(
            &res.lazy_rows,
            &spec.ctx.problems.postsolve,
            spec.ctx.objective.base_validity,
        );
        if converted.proved_infeasible {
            worker.pending.metrics.tree.processed =
                worker.pending.metrics.tree.processed.saturating_add(1);
            worker.pending.metrics.tree.pruned =
                worker.pending.metrics.tree.pruned.saturating_add(1);
            return node::NodeStepKind::IntegralRejected;
        }
        if !converted.cuts.is_empty() {
            emitted_cuts.extend(converted.cuts);
            let child_id = worker.runtime.node_allocator.next_id();
            let child_basis = worker
                .relaxation
                .node_lp
                .save_basis(basis::WeightRetention::Keep);
            let child = store::NodeRecord::new(
                child_id,
                node_lb,
                node.bound.estimate,
                node.tree.depth.saturating_add(1),
                node.tree.generation,
                node.tree.lineage.clone(),
                node.payload.deltas.clone(),
            )
            .with_basis(Some(child_basis));
            worker.pending.metrics.tree.processed =
                worker.pending.metrics.tree.processed.saturating_add(1);
            return node::NodeStepKind::LazyReenqueue { child };
        }
    }
    if is_exact_integral_rejection(spec.cfg.runtime.certified, res.rejection.as_ref()) {
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        worker.pending.metrics.tree.pruned = worker.pending.metrics.tree.pruned.saturating_add(1);
        return node::NodeStepKind::IntegralRejected;
    }

    let mut updated = node.clone();
    updated.bound.lower = node_lb.clone();
    updated.payload.basis = Some(
        worker
            .relaxation
            .node_lp
            .save_basis(basis::WeightRetention::Keep),
    );
    node::NodeStepKind::Paused {
        task: store::PausedTask::new(
            worker.runtime.worker_id,
            node.id,
            node_lb,
            node.tree.depth,
            node.tree.generation,
            store::PausedTaskKind::NodeLp,
        ),
        updated_node: updated,
    }
}

/// Evaluates an integral/reduced candidate against `ctx` and optional `incumbent_bound`.
pub(crate) fn evaluate_candidate_with_limit(
    ctx: &state::LevelContext,
    incumbent_bound: Option<&number::Rational>,
    cand: candidate::CandidatePoint,
    pivot_limit: Option<solver::PivotLimit>,
    work_clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> node::CandidateCheckResult {
    let mut eval_ctx = candidate::EvaluationContext::new(
        &ctx.problems.original_problem,
        &ctx.problems.postsolve,
        ctx.objective.active_level,
    )
    .with_held(&ctx.objective.held_limits)
    .with_exact_held(&ctx.objective.exact_held_limits)
    .with_cancel(cancel);
    eval_ctx.limits.pivot_limit = pivot_limit;
    if let (Some(rm), Some(rs)) = (&ctx.raw.raw_model, &ctx.raw.rescale) {
        eval_ctx = eval_ctx.with_raw(rm, rs);
    }
    if let Some(inc) = incumbent_bound {
        eval_ctx = eval_ctx.with_cutoff(inc.clone(), candidate::CutoffRule::AtMost);
    }
    match candidate::CandidateEvaluator::new().evaluate(&eval_ctx, cand, work_clock) {
        candidate::EvaluationOutcome::Accepted {
            candidate: acc,
            separated_lazy_rows,
        } => node::CandidateCheckResult {
            incumbent: Some(state::IncumbentState::from_accepted(
                &ctx.problems.original_problem,
                acc,
            )),
            lazy_rows: separated_lazy_rows,
            rejection: None,
        },
        candidate::EvaluationOutcome::Rejected {
            reason,
            violated_lazy_rows,
        } => node::CandidateCheckResult {
            incumbent: None,
            lazy_rows: violated_lazy_rows,
            rejection: Some(reason),
        },
    }
}

/// Reduced-space cuts and exact constant-contradiction flag converted from original-space
/// separated lazy rows via [`postsolve::Postsolve::crush_row`].
pub(crate) struct LazyCutConversion {
    pub(crate) cuts: Vec<cut::Cut>,
    pub(crate) proved_infeasible: bool,
}

/// Converts separated globally valid original-space lazy rows into canonical reduced-space
/// [`cut::Cut`] entries via `postsolve`.
#[must_use]
pub(crate) fn lazy_rows_to_cuts(
    rows: &[(lazy::Id, row::Row)],
    postsolve: &postsolve::Postsolve,
    base: validity::Validity,
) -> LazyCutConversion {
    let mut out = Vec::new();
    let mut proved_infeasible = false;
    let proof = cut::CutProof::combined(
        base,
        cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
    );
    for (_, r) in rows {
        let Some((crushed_terms, crushed_range)) = postsolve.crush_row(r.terms(), r.domain_range())
        else {
            continue;
        };
        let Some(summed) = row::Sum::new(
            crushed_terms
                .into_iter()
                .map(|(col, coeff)| (col, i128::from(coeff))),
        ) else {
            continue;
        };
        let sorted = summed.into_terms();
        let (lo, hi) = crushed_range.bounds();
        if sorted.is_empty() {
            if lo.is_some_and(|l| l > 0) || hi.is_some_and(|h| h < 0) {
                proved_infeasible = true;
            }
            continue;
        }
        if let Some(u) = hi
            && let Ok(c) = cut::Cut::new(sorted.clone(), u, cut::SeparatorSlot::Mir, proof.clone())
        {
            out.push(c);
        }
        if let Some(l) = lo
            && let Some(neg_l) = l.checked_neg()
        {
            let neg_terms: Option<Vec<(column::Id, i64)>> = sorted
                .iter()
                .map(|&(col, coeff)| coeff.checked_neg().map(|nc| (col, nc)))
                .collect();
            if let Some(nt) = neg_terms
                && let Ok(c) = cut::Cut::new(nt, neg_l, cut::SeparatorSlot::Mir, proof.clone())
            {
                out.push(c);
            }
        }
    }

    LazyCutConversion {
        cuts: out,
        proved_infeasible,
    }
}

/// Computes node validity joined along `node.lineage` back to `ctx.objective.base_validity`.
#[must_use]
pub(crate) fn node_validity(
    ctx: &state::LevelContext,
    node: &store::NodeRecord,
) -> validity::Validity {
    let local = node
        .tree
        .lineage
        .node()
        .map_or(ctx.objective.base_validity, validity::Validity::below);

    ctx.objective
        .base_validity
        .join_along(local, &node.tree.lineage)
        .unwrap_or(ctx.objective.base_validity)
}

/// Computes integer variable fractionality ratio in parts-per-million (`0..=1_000_000`).
#[must_use]
pub(crate) fn compute_fractionality_ppm(problem: &problem::MipProblem, primals: &[f64]) -> u64 {
    let mut total = 0_u64;
    let mut frac = 0_u64;
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        total = total.saturating_add(1);
        let val = primals.get(col_id.slot()).copied().unwrap_or(0.0);
        if val.is_finite() && (val - val.round()).abs() > node::INTEGRALITY_EPS {
            frac = frac.saturating_add(1);
        }
    }
    if total == 0 {
        return 0;
    }

    frac.saturating_mul(metrics::PPM_SCALE) / total
}
