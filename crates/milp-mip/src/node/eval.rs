//! Candidate evaluation, lazy separation conversion, validity joining, and fallback branching.

use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem, row, value as model_value};
use milp_core::space::{lazy, point, validity};
use milp_core::{clock, row_origin};
use milp_cuts::{cut, pool, scheduler};
use milp_exact::number;
use milp_lp::{basis, completion, node as lp_node, solver, symmetry as lp_symmetry};
use milp_presolve::postsolve;

use crate::config::{self, types};
use crate::metrics;
use crate::node::{self, candidate, spawn, state, store, trail, worker};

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

/// Result of converting, checking against trail bounds, committing, and applying lazy rows into
/// a [`pool::CutPool`] and [`lp_node::NodeLp`].
pub(crate) enum LazyCutApplyOutcome {
    Applied {
        applied_refs: Vec<row_origin::RowRef>,
        newly_minted_cuts: Vec<cut::Cut>,
        generated_count: u64,
    },
    ProvedInfeasible,
}

/// Returns `true` when `sum(terms) <= upper` strictly contradicts exact trail bounds.
pub(crate) fn cut_contradicts_exact_trail(
    terms: &[(column::Id, i64)],
    upper: i64,
    trail: &trail::DomainTrail,
) -> bool {
    let mut min_act = 0_i128;
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(bounds) = trail.bounds(col) else {
            return false;
        };
        let Some(origin) = trail.origin(col) else {
            return false;
        };
        let contrib = if coeff > 0 {
            if origin.lower != trail::BoundOrigin::Exact {
                return false;
            }
            i128::from(coeff).checked_mul(i128::from(bounds.lower()))
        } else {
            if origin.upper != trail::BoundOrigin::Exact {
                return false;
            }
            i128::from(coeff).checked_mul(i128::from(bounds.upper()))
        };
        let Some(c) = contrib else {
            return false;
        };
        let Some(next) = min_act.checked_add(c) else {
            return false;
        };
        min_act = next;
    }

    min_act > i128::from(upper)
}

/// Converts globally valid original-space `lazy_rows` via [`lazy_rows_to_cuts`], checks trail
/// consistency, deduplicates into `cut_pool`, and appends or reactivates sticky cuts in `node_lp`.
pub(crate) fn apply_lazy_rows_to_lp(
    lazy_rows: &[(lazy::Id, row::Row)],
    ctx: &state::LevelContext,
    trail: &trail::DomainTrail,
    cut_pool: &mut pool::CutPool,
    node_lp: &mut lp_node::NodeLp,
    round_added: u64,
) -> Result<LazyCutApplyOutcome, cut::CutError> {
    if lazy_rows.is_empty() {
        return Ok(LazyCutApplyOutcome::Applied {
            applied_refs: Vec::new(),
            newly_minted_cuts: Vec::new(),
            generated_count: 0,
        });
    }
    let converted = lazy_rows_to_cuts(
        lazy_rows,
        &ctx.problems.postsolve,
        ctx.objective.base_validity,
    );
    if converted.proved_infeasible {
        return Ok(LazyCutApplyOutcome::ProvedInfeasible);
    }

    let generated_count = u64::try_from(converted.cuts.len()).unwrap_or(u64::MAX);
    let mut applied_refs = Vec::with_capacity(converted.cuts.len());
    let mut newly_minted_cuts = Vec::new();
    for cut_item in converted.cuts {
        if cut_contradicts_exact_trail(cut_item.terms(), cut_item.upper(), trail) {
            return Ok(LazyCutApplyOutcome::ProvedInfeasible);
        }
        let Some(rref) = cut_pool.commit_cut_dedup(cut_item.clone(), None, round_added) else {
            continue;
        };
        let is_newly_minted = rref
            .pool()
            .is_some_and(|pref| !cut_pool.is_inherited_slot(pref));
        let applied = match node_lp.is_cut_deactivated(rref) {
            Some(true) => {
                node_lp.reactivate_cuts(&[rref])?;
                node_lp.rescope_cut(rref, cut_item.validity());
                true
            }
            Some(false) => false,
            None => {
                let append_res = node_lp.append_cut(
                    cut_item.terms(),
                    cut_item.upper(),
                    cut_item.validity(),
                    rref,
                )?;
                cut_pool.settle_append(rref, append_res, pool::StickyMode::Sticky);
                matches!(append_res, lp_node::CutAppended::Applied(_))
            }
        };
        if applied {
            applied_refs.push(rref);
            if is_newly_minted {
                newly_minted_cuts.push(cut_item);
            }
        }
    }

    Ok(LazyCutApplyOutcome::Applied {
        applied_refs,
        newly_minted_cuts,
        generated_count,
    })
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

/// Populates worker symmetry scratch buffers, orbital gating, and dirty component flags for the
/// active node.
///
/// Returns `false` when no symmetry component can possibly fire at this node.
pub(crate) fn prepare_symmetry_inputs(
    sym_model: &lp_symmetry::SymmetryModel,
    spec: &node::NodeRunSpec<'_>,
    node: &store::NodeRecord,
    worker: &mut worker::WorkerState,
) -> bool {
    let nodes_processed = spec
        .shared
        .nodes_processed
        .saturating_add(worker.pending.metrics.tree.processed);
    let sym_cfg = &spec.cfg.search.symmetry;
    let orbital_allowed = sym_cfg.orbital.is_on()
        && sym_cfg
            .orbital_gate
            .allows(nodes_processed, node.tree.depth);

    let worker::WorkerRelaxation {
        ref trail,
        ref mut symmetry_scratch,
        ..
    } = worker.relaxation;

    let num_comps = sym_model.component_count();
    symmetry_scratch.dirty_components.resize(num_comps, false);
    symmetry_scratch
        .orbital_canonical_touched
        .resize(num_comps, false);
    symmetry_scratch.orbital_canonical_touched.fill(false);
    symmetry_scratch
        .component_backoff
        .resize(num_comps, worker::ComponentBackoff::default());
    if node.tree.depth == 0 {
        for (idx, flag) in symmetry_scratch.dirty_components.iter_mut().enumerate() {
            *flag = !sym_model.is_orbital_component(idx);
        }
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
        if let Some(comp_idx) = sym_model.component_index_of(d.column) {
            if let Some(canon_side) = sym_model.orbital_branch_side(comp_idx) {
                if d.side == canon_side
                    && let Some(slot) = symmetry_scratch.orbital_canonical_touched.get_mut(comp_idx)
                {
                    *slot = true;
                }
            } else if let Some(slot) = symmetry_scratch.dirty_components.get_mut(comp_idx) {
                *slot = true;
            }
        }
    }

    symmetry_scratch.active_fixings.clear();
    for fixing in spec.shared.global_fixings {
        if fixing
            .validity
            .reach()
            .holds_at(spec.ctx.objective.active_level)
            && fixing.validity.region() == validity::Region::Global
            && let Some(comp_idx) = sym_model.component_index_of(fixing.column)
        {
            symmetry_scratch
                .active_fixings
                .push((fixing.column, fixing.side, fixing.value));
            if !sym_model.is_orbital_component(comp_idx)
                && let Some(slot) = symmetry_scratch.dirty_components.get_mut(comp_idx)
            {
                *slot = true;
            }
        }
    }

    symmetry_scratch.extra_stabilized.clear();
    for entry in trail.entries() {
        if let Some(comp_idx) = sym_model.component_index_of(entry.column)
            && !sym_model.is_orbital_component(comp_idx)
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

    if orbital_allowed {
        let backoff_enabled = sym_cfg.orbital_backoff.enabled.is_on();
        for comp_idx in 0..num_comps {
            if !symmetry_scratch
                .orbital_canonical_touched
                .get(comp_idx)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            if backoff_enabled
                && let Some(backoff) = symmetry_scratch.component_backoff.get_mut(comp_idx)
                && backoff.cooldown_remaining > 0
            {
                backoff.cooldown_remaining = backoff.cooldown_remaining.saturating_sub(1);
                continue;
            }
            if let Some(slot) = symmetry_scratch.dirty_components.get_mut(comp_idx) {
                *slot = true;
            }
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

/// Minimum deterministic chunk stride after an expensive or refused free-column correction.
const MIN_CORRECTOR_STRIDE: u32 = 4;
/// Maximum deterministic chunk stride under repeated free-column correction refusals.
const MAX_CORRECTOR_STRIDE: u32 = 16;

/// Indicates whether a chunk is the final pivot-cap chunk of an LP relaxation loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FinalChunk {
    No,
    Yes,
}

impl FinalChunk {
    /// Converts a boolean final-chunk indicator into [`FinalChunk`].
    #[must_use]
    pub(crate) const fn from_last(is_last: bool) -> Self {
        if is_last { Self::Yes } else { Self::No }
    }
}

/// Policy controlling whether [`ChunkBoundTracker::finalize`] must preserve `Optimal`'s own
/// `safe_bound` when `reduced_costs` is non-empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReducedCostBoundPairing {
    /// Preserve `Optimal`'s own `safe_bound` whenever `reduced_costs` is non-empty.
    PreserveWhenPresent,
    /// Upgrade `Optimal.safe_bound` monotonically across all chunk bounds.
    MonotonicAll,
}

/// Accumulates the monotonic best `(safe_bound, safe_value)` across intermediate `Unsolved` LP
/// chunks so a later `Reading::Refused(Steering)` or `Cancelled` chunk never discards an earlier
/// certified dual bound.
#[derive(Clone, Debug, Default)]
pub(crate) struct ChunkBoundTracker {
    best_unsolved: Option<(number::Rational, Option<model_value::Value>)>,
}

impl ChunkBoundTracker {
    /// Records `outcome`'s certified `safe_bound` if it is `Unsolved` and strictly tighter than the
    /// best bound recorded so far.
    pub(crate) fn record(&mut self, outcome: &lp_node::NodeOutcome) {
        if let lp_node::NodeOutcome::Unsolved {
            safe_bound: Some(sb),
            safe_value,
            ..
        } = outcome
        {
            let upgrade = match &self.best_unsolved {
                None => true,
                Some((best_sb, best_sv)) => {
                    should_upgrade_bound(Some(best_sb), *best_sv, sb, *safe_value)
                }
            };
            if upgrade {
                self.best_unsolved = Some((sb.clone(), *safe_value));
            }
        }
    }

    /// Ensures the terminal chunk `outcome` retains the monotonic best `(safe_bound, safe_value)`
    /// seen across earlier `Unsolved` chunks.
    #[must_use]
    pub(crate) fn finalize(
        self,
        mut outcome: lp_node::NodeOutcome,
        pairing: ReducedCostBoundPairing,
    ) -> lp_node::NodeOutcome {
        let Some((best_sb, best_sv)) = self.best_unsolved else {
            return outcome;
        };
        match &mut outcome {
            lp_node::NodeOutcome::Unsolved {
                safe_bound,
                safe_value,
                ..
            } => {
                if should_upgrade_bound(safe_bound.as_ref(), *safe_value, &best_sb, best_sv) {
                    *safe_bound = Some(best_sb);
                    *safe_value = best_sv;
                }
            }
            lp_node::NodeOutcome::Optimal {
                safe_bound,
                safe_value,
                reduced_costs,
                ..
            } => {
                let can_replace = match pairing {
                    ReducedCostBoundPairing::MonotonicAll => true,
                    ReducedCostBoundPairing::PreserveWhenPresent => {
                        safe_bound.is_none() || reduced_costs.is_empty()
                    }
                };
                if can_replace
                    && should_upgrade_bound(safe_bound.as_ref(), *safe_value, &best_sb, best_sv)
                {
                    *safe_bound = Some(best_sb);
                    *safe_value = best_sv;
                }
            }
            lp_node::NodeOutcome::Infeasible { .. } | lp_node::NodeOutcome::Cutoff { .. } => {}
            _ => {}
        }

        outcome
    }
}

const fn should_upgrade_bound_value(
    cur_val: Option<model_value::Value>,
    cand_val: Option<model_value::Value>,
) -> bool {
    cur_val.is_none() && cand_val.is_some()
}

fn should_upgrade_bound(
    cur: Option<&number::Rational>,
    cur_val: Option<model_value::Value>,
    cand: &number::Rational,
    cand_val: Option<model_value::Value>,
) -> bool {
    match cur {
        None => true,
        Some(existing) => {
            cand > existing || (cand == existing && should_upgrade_bound_value(cur_val, cand_val))
        }
    }
}

/// Snapshot of deterministic cumulative work before running one LP chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkWorkMark {
    total_raw: u64,
    correction_raw: u64,
}

/// Deterministic cadence controller throttling expensive free-column correction (`Corrector::bound`)
/// across unfinished LP chunks without inspecting wall clock or remaining budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CorrectorThrottle {
    chunk_index: u32,
    next_full_chunk: u32,
    stride: u32,
}

impl Default for CorrectorThrottle {
    fn default() -> Self {
        Self::new()
    }
}

impl CorrectorThrottle {
    /// Creates a fresh throttle evaluating full correction on chunk `0` with initial stride `1`.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            chunk_index: 0,
            next_full_chunk: 0,
            stride: 1,
        }
    }

    /// Selects the deterministic [`lp_node::BoundEvaluationPolicy`] for the next chunk.
    #[must_use]
    pub(crate) const fn policy_for_chunk(
        &self,
        final_chunk: FinalChunk,
    ) -> lp_node::BoundEvaluationPolicy {
        if self.chunk_index == 0
            || self.chunk_index >= self.next_full_chunk
            || matches!(final_chunk, FinalChunk::Yes)
        {
            lp_node::BoundEvaluationPolicy::Each
        } else {
            lp_node::BoundEvaluationPolicy::Direct
        }
    }

    /// Captures cumulative deterministic total and correction work from `clock` prior to a chunk.
    #[must_use]
    pub(crate) fn snapshot_clock(clock: &clock::WorkClock) -> ChunkWorkMark {
        ChunkWorkMark {
            total_raw: clock.spent_raw(),
            correction_raw: correction_raw_work(clock),
        }
    }

    /// Updates deterministic throttling cadence from the chunk's observed correction work and
    /// certification outcome.
    pub(crate) fn finish_chunk(
        &mut self,
        policy: lp_node::BoundEvaluationPolicy,
        outcome: &lp_node::NodeOutcome,
        before: ChunkWorkMark,
        clock: &clock::WorkClock,
    ) {
        let cur_chunk = self.chunk_index;
        self.chunk_index = self.chunk_index.saturating_add(1);
        if policy != lp_node::BoundEvaluationPolicy::Each {
            return;
        }
        let after = Self::snapshot_clock(clock);
        let total_spent = after.total_raw.saturating_sub(before.total_raw);
        let corr_spent = after.correction_raw.saturating_sub(before.correction_raw);
        let simplex_spent = total_spent.saturating_sub(corr_spent);
        let has_bound = matches!(
            outcome,
            lp_node::NodeOutcome::Unsolved {
                safe_bound: Some(_),
                ..
            } | lp_node::NodeOutcome::Cutoff { .. }
                | lp_node::NodeOutcome::Optimal {
                    safe_bound: Some(_),
                    ..
                }
        );

        if corr_spent == 0 || (has_bound && corr_spent <= simplex_spent) {
            self.stride = 1;
            self.next_full_chunk = cur_chunk.saturating_add(1);
        } else if has_bound {
            self.stride = MIN_CORRECTOR_STRIDE;
            self.next_full_chunk = cur_chunk.saturating_add(self.stride);
        } else {
            self.stride = self
                .stride
                .saturating_mul(2)
                .clamp(MIN_CORRECTOR_STRIDE, MAX_CORRECTOR_STRIDE);
            self.next_full_chunk = cur_chunk.saturating_add(self.stride);
        }
    }
}

fn correction_raw_work(clock: &clock::WorkClock) -> u64 {
    let weights = clock.weights();
    let c384 = u128::from(clock.family_count(clock::CounterFamily::Correction384))
        * u128::from(weights.rate(clock::CounterFamily::Correction384));
    let cwide = u128::from(clock.family_count(clock::CounterFamily::CorrectionWide))
        * u128::from(weights.rate(clock::CounterFamily::CorrectionWide));
    let raw = (c384 + cwide).div_ceil(u128::from(clock::FamilyWeights::DENOMINATOR));

    u64::try_from(raw).unwrap_or(u64::MAX)
}

/// Updates deterministic per-component zero-yield backoff counters after orbital propagation.
pub(crate) fn update_symmetry_backoff(
    sym_model: &lp_symmetry::SymmetryModel,
    cfg: &config::SymmetryBackoffConfig,
    scratch: &mut worker::SymmetryScratch,
) {
    let trigger = cfg.trigger_rounds.get();
    let base = cfg.base_cooldown_calls.get();
    let max_shift = cfg.max_backoff_shift.get();

    for (comp_idx, &status) in scratch.component_statuses.iter().enumerate() {
        if !sym_model.is_orbital_component(comp_idx) {
            continue;
        }
        let Some(backoff) = scratch.component_backoff.get_mut(comp_idx) else {
            continue;
        };
        match status {
            lp_symmetry::ComponentStepStatus::Productive => {
                *backoff = worker::ComponentBackoff::default();
            }
            lp_symmetry::ComponentStepStatus::ZeroYield => {
                if cfg.enabled.is_off() {
                    *backoff = worker::ComponentBackoff::default();
                    continue;
                }
                let streak = backoff.zero_yield_streak.saturating_add(1);
                backoff.zero_yield_streak = streak;
                if trigger > 0 && base > 0 && streak >= trigger {
                    let shift = streak.saturating_sub(trigger).min(max_shift);
                    backoff.cooldown_remaining = base.checked_shl(shift).unwrap_or(u32::MAX);
                }
            }
            lp_symmetry::ComponentStepStatus::Skipped | _ => {}
        }
    }
}
