//! Candidate evaluation, lazy separation conversion, validity joining, and fallback branching.

use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::clock;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{lazy, point, validity};
use milp_cuts::{cut, scheduler};
use milp_exact::number;
use milp_lp::{basis, completion, node as lp_node, solver, symmetry as lp_symmetry};
use milp_presolve::postsolve;

use crate::config::types;
use crate::metrics;
use crate::node::{self, candidate, reduced_costs, spawn, state, store, trail, worker};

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

/// Evaluates an integral/reduced candidate against `ctx` and optional `incumbent_bound` using
/// [`candidate::CutoffRule::AtMost`].
pub(crate) fn evaluate_candidate_with_limit(
    ctx: &state::LevelContext,
    incumbent_bound: Option<&number::Rational>,
    cand: candidate::CandidatePoint,
    pivot_limit: Option<solver::PivotLimit>,
    work_clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> node::CandidateCheckResult {
    evaluate_candidate_with_rule(
        ctx,
        incumbent_bound,
        candidate::CutoffRule::AtMost,
        cand,
        pivot_limit,
        work_clock,
        cancel,
    )
}

/// Evaluates an integral/reduced candidate against `ctx` and optional `incumbent_bound` with an
/// explicit [`candidate::CutoffRule`].
pub(crate) fn evaluate_candidate_with_rule(
    ctx: &state::LevelContext,
    incumbent_bound: Option<&number::Rational>,
    cutoff_rule: candidate::CutoffRule,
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
        eval_ctx = eval_ctx.with_cutoff(inc.clone(), cutoff_rule);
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

const DUAL_POLISH_GAP_INV_TOL: i128 = 10_000_000;

/// Outcome of an exact dual basis polish attempt on an optimal LP relaxation.
pub(crate) struct DualPolishOutcome {
    pub(crate) polished_raw: Option<number::Rational>,
    pub(crate) polished_lb: Option<number::Rational>,
    pub(crate) spent_raw: u64,
}

impl DualPolishOutcome {
    /// Raises `raw_sb` and `node_lb` monotonically when polishing produced a tighter valid bound.
    pub(crate) fn apply_monotone(
        &self,
        raw_sb: Option<&mut Option<number::Rational>>,
        node_lb: &mut Option<number::Rational>,
    ) {
        if let (Some(slot), Some(raw)) = (raw_sb, &self.polished_raw)
            && slot.as_ref().is_none_or(|cur| raw > cur)
        {
            *slot = Some(raw.clone());
        }
        if let Some(lb) = &self.polished_lb
            && node_lb.as_ref().is_none_or(|cur| lb > cur)
        {
            *node_lb = Some(lb.clone());
        }
    }
}

/// Returns `true` when `!certified.is_on()`, `incumbent` exists, and
/// `0 < inc - node_lb <= 1e-7 * max(1, |inc|)`.
#[must_use]
pub(crate) fn should_polish_dual_bound(
    certified: types::CertifiedMode,
    incumbent: Option<&number::Rational>,
    node_lb: Option<&number::Rational>,
) -> bool {
    if certified.is_on() {
        return false;
    }
    let (Some(inc), Some(lb)) = (incumbent, node_lb) else {
        return false;
    };
    let gap = inc.clone() - lb;
    if !gap.is_positive() {
        return false;
    }
    let scale = inc.abs().max(number::Rational::one());

    (gap * number::Rational::from(DUAL_POLISH_GAP_INV_TOL)) <= scale
}

/// Runs [`lp_node::NodeLp::exact_dual_polish`] when [`should_polish_dual_bound`] holds and
/// converts any recovered raw bound via `cutoff_config`.
pub(crate) fn polish_optimal_dual_bound(
    node_lp: &mut lp_node::NodeLp,
    cutoff_config: state::LevelCutoffConfig,
    certified: types::CertifiedMode,
    incumbent: Option<&number::Rational>,
    current_lb: Option<&number::Rational>,
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> DualPolishOutcome {
    if !should_polish_dual_bound(certified, incumbent, current_lb) {
        return DualPolishOutcome {
            polished_raw: None,
            polished_lb: None,
            spent_raw: 0,
        };
    }
    let before = clock.spent_raw();
    let polished_raw = node_lp.exact_dual_polish(clock, cancel);
    let spent_raw = clock.spent_raw().saturating_sub(before);
    let polished_lb = polished_raw
        .as_ref()
        .map(|raw| cutoff_config.bound_from_safe(raw));

    DualPolishOutcome {
        polished_raw,
        polished_lb,
        spent_raw,
    }
}

/// Returns `true` when `bound` proves `incumbent` dominates/closes the subproblem under `position`.
#[must_use]
pub(crate) fn is_bound_dominated(
    problem: &problem::MipProblem,
    position: level::Position,
    bound: Option<&number::Rational>,
    incumbent: Option<&number::Rational>,
) -> bool {
    match (bound, incumbent) {
        (Some(lb), Some(inc)) => match position {
            level::Position::Earlier => lb >= inc,
            level::Position::Last => lb > inc || (lb == inc && problem.tie().entries().is_empty()),
        },
        _ => false,
    }
}

/// Computes positive float magnitude estimate of the active incumbent-dual gap for cut scheduler
/// reward normalization (steering only).
#[must_use]
pub(crate) fn reference_gap_estimate(
    lower_bound: Option<&number::Rational>,
    incumbent: Option<&number::Rational>,
) -> f64 {
    let raw = match (incumbent, lower_bound) {
        (Some(inc), Some(lb)) if inc > lb => (inc.clone() - lb.clone())
            .to_big_rational()
            .to_f64()
            .unwrap_or(1.0)
            .abs(),
        (_, Some(lb)) => lb.to_big_rational().to_f64().unwrap_or(1.0).abs(),
        (Some(inc), None) => inc.to_big_rational().to_f64().unwrap_or(1.0).abs(),
        (None, None) => 1.0,
    };
    if raw.is_finite() && raw > 1.0 {
        raw
    } else {
        1.0
    }
}

/// Builds a [`scheduler::RoundOutcomeSummary`] from exact pre/post-round bounds (steering only).
#[must_use]
pub(crate) fn build_round_outcome_summary(
    lp_work: u64,
    prev_lb: Option<&number::Rational>,
    new_lb: Option<&number::Rational>,
    incumbent: Option<&number::Rational>,
    cutoff_config: &state::LevelCutoffConfig,
) -> scheduler::RoundOutcomeSummary {
    let reference_gap = reference_gap_estimate(prev_lb.or(new_lb), incumbent);
    let improved = match (prev_lb, new_lb) {
        (Some(prev), Some(next)) => next > prev,
        (None, Some(_)) => true,
        _ => false,
    };
    let dual_bound_delta = if improved {
        match (prev_lb, new_lb) {
            (Some(prev), Some(next)) => (next.clone() - prev.clone())
                .to_big_rational()
                .to_f64()
                .unwrap_or(0.0)
                .max(0.0),
            (None, Some(_)) => 1.0,
            _ => 0.0,
        }
    } else {
        0.0
    };
    let grid_step = if improved && cutoff_config.grid.is_some() {
        scheduler::GridStep::Stepped
    } else {
        scheduler::GridStep::None
    };

    scheduler::RoundOutcomeSummary::new(lp_work, dual_bound_delta, reference_gap, grid_step)
}

/// Builds a [`scheduler::RoundOutcomeSummary`] crediting full node-fathom progress when cuts
/// close an LP relaxation via infeasibility or cutoff dominance.
#[must_use]
pub(crate) fn fathom_round_outcome_summary(
    lp_work: u64,
    prev_lb: Option<&number::Rational>,
    incumbent: Option<&number::Rational>,
) -> scheduler::RoundOutcomeSummary {
    let reference_gap = reference_gap_estimate(prev_lb, incumbent);

    scheduler::RoundOutcomeSummary::new(
        lp_work,
        reference_gap,
        reference_gap,
        scheduler::GridStep::Stepped,
    )
}

/// Populates worker symmetry scratch buffers and dirty component flags for the active node.
///
/// Returns `false` when no symmetry component can possibly fire at this node.
pub(crate) fn prepare_symmetry_inputs(
    sym_model: &lp_symmetry::SymmetryModel,
    spec_ctx: &state::LevelContext,
    global_fixings: &[reduced_costs::GlobalFixing],
    node: &store::NodeRecord,
    worker: &mut worker::WorkerState,
) -> bool {
    let worker::WorkerRelaxation {
        ref trail,
        ref mut symmetry_scratch,
        ..
    } = worker.relaxation;

    let num_comps = sym_model.component_count();
    symmetry_scratch.dirty_components.resize(num_comps, false);
    if node.tree.depth == 0 {
        symmetry_scratch.dirty_components.fill(true);
    } else {
        for (idx, flag) in symmetry_scratch.dirty_components.iter_mut().enumerate() {
            *flag = sym_model.is_packing_orbitopal_component(idx);
        }
    }

    symmetry_scratch.branch_deltas.clear();
    for d in &node.payload.deltas {
        symmetry_scratch
            .branch_deltas
            .push((d.column, d.side, d.value));
        if let Some(comp_idx) = sym_model.component_index_of(d.column)
            && let Some(slot) = symmetry_scratch.dirty_components.get_mut(comp_idx)
        {
            *slot = true;
        }
    }

    symmetry_scratch.active_fixings.clear();
    for fixing in global_fixings {
        if fixing
            .validity
            .reach()
            .holds_at(spec_ctx.objective.active_level)
            && fixing.validity.region() == validity::Region::Global
            && let Some(comp_idx) = sym_model.component_index_of(fixing.column)
        {
            symmetry_scratch
                .active_fixings
                .push((fixing.column, fixing.side, fixing.value));
            if let Some(slot) = symmetry_scratch.dirty_components.get_mut(comp_idx) {
                *slot = true;
            }
        }
    }

    symmetry_scratch.extra_stabilized.clear();
    for entry in trail.entries() {
        if let Some(comp_idx) = sym_model.component_index_of(entry.column)
            && let Some(slot) = symmetry_scratch.dirty_components.get_mut(comp_idx)
        {
            *slot = true;
        }
        if entry.depth >= 1
            && matches!(
                entry.reason,
                trail::TrailReason::ReducedCost
                    | trail::TrailReason::Clause { .. }
                    | trail::TrailReason::StrongProbe
                    | trail::TrailReason::ObjectiveCutoff
            )
        {
            symmetry_scratch.extra_stabilized.push(entry.column);
        }
    }

    if !symmetry_scratch.dirty_components.iter().any(|&dirty| dirty) {
        return false;
    }

    let trail_bounds = trail.all_bounds();
    if !symmetry_scratch.bounds_initialized || symmetry_scratch.bounds.len() != trail_bounds.len() {
        symmetry_scratch.bounds.clear();
        symmetry_scratch.bounds.extend_from_slice(trail_bounds);
        symmetry_scratch.bounds_initialized = true;
    } else {
        let support = sym_model.support_columns();
        if support.len().saturating_mul(4) < trail_bounds.len() {
            for &col in support {
                if let (Some(dst), Some(&src)) = (
                    symmetry_scratch.bounds.get_mut(col.slot()),
                    trail_bounds.get(col.slot()),
                ) {
                    *dst = src;
                }
            }
        } else {
            symmetry_scratch.bounds.copy_from_slice(trail_bounds);
        }
    }

    true
}
