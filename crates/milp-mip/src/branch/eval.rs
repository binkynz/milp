//! Search-node evaluation utilities handling exact dual-bound domination, lazy inequality
//! conversion into canonical [`crate::cuts::cut::Cut`] entries, candidate extraction, and chunk tracking.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::{self, lazy, validity};
use milp_core::{clock, domain, row_origin};
use milp_exact::{number, value};

use crate::branch::{self, candidate, candidate_lazy, spawn, state, store, trail};
use crate::cuts::{cut, exact, pool, round, scheduler, separate, settings};
use crate::kernel::{metrics, model};
use crate::lp_bridge::{completion, session};
use crate::policy;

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

/// Extracts fractional integer branching candidates from relaxation `primals` and active `trail`.
#[must_use]
pub fn collect_fractional_candidates(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    conflict_scores: &BTreeMap<column::Id, f64>,
    inference_gains: &BTreeMap<column::Id, u64>,
) -> Vec<branch::BranchCandidate> {
    let priorities = prob.priorities();
    let mut out = Vec::new();

    for (col_id, col_def) in prob.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(bounds) = branch_trail.bounds(col_id) else {
            continue;
        };
        if bounds.is_fixed() {
            continue;
        }
        let Some(&lp_val) = primals.get(col_id.slot()) else {
            continue;
        };
        if !lp_val.is_finite() {
            continue;
        }
        let frac = (lp_val - lp_val.round()).abs();
        if frac <= branch::INTEGRALITY_EPS {
            continue;
        }
        let conflict_ppm = conflict_scores
            .get(&col_id)
            .map_or(0, |s| float_score_to_ppm(*s));
        let infer_ppm = inference_gains.get(&col_id).copied().unwrap_or(0);
        let p_class = priorities
            .class(col_id)
            .unwrap_or_else(|| problem::metadata::PriorityClass::new(u32::MAX / 2));

        out.push(branch::BranchCandidate {
            col: col_id,
            lp_value: lp_val,
            current_bounds: bounds,
            conflict_score_ppm: conflict_ppm,
            inference_gain_ppm: infer_ppm,
            priority_class: p_class,
        });
    }

    out
}

/// Builds a [`scheduler::WorkerRoundSummary`] recording cuts, nonzeros, and work after a cut round.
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
        && (!matches!(certified, policy::CertifiedMode::Vipr)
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

/// Bundled context for executing one tree-node separation and lazy-cut pass via [`run_node_cut_round`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct NodeCutRoundRequest<'a> {
    /// Immutable level context.
    pub ctx: &'a state::LevelContext,
    /// Active search node metadata.
    pub node: &'a store::StoredNode,
    /// Current LP relaxation primals.
    pub primals: &'a [f64],
    /// Active cuts policy governing round thresholds.
    pub cuts_policy: policy::CutsPolicy,
    /// Conservative integer LP cutoff applied on resolve.
    pub lp_cutoff: Option<i64>,
    /// Optional cooperative cancellation flag.
    pub cancel: Option<&'a AtomicBool>,
}

/// Output produced by [`run_node_cut_round`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct NodeCutRoundResult {
    /// Updated LP outcome if at least one cut triggered re-optimization.
    pub resolved_lp: Option<session::LpOutcome>,
    /// Newly emitted global cuts for barrier synchronization.
    pub emitted_cuts: Vec<cut::Cut>,
    /// Pool row references activated in the LP session.
    pub applied_cut_refs: Vec<row_origin::RowRef>,
    /// Count of accepted structural cuts applied during this round.
    pub cuts_applied_count: u64,
}

/// Executes one cutting-plane and fractional-lazy separation pass on `lp`, returning a resolved
/// LP outcome when any violated inequalities were appended.
pub fn run_node_cut_round(
    req: NodeCutRoundRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    cut_pool: &mut pool::CutPool,
    metrics_delta: &mut metrics::MetricsDelta,
    clock: &mut clock::DetClock,
) -> Result<NodeCutRoundResult, branch::BranchError> {
    let mut out = NodeCutRoundResult::default();
    let mut round_applied_any = false;
    let prob = &req.ctx.problems.problem;
    let model_ctx = separate::ModelContext::new(prob, &req.ctx.problems.structure);

    let col_sides = build_column_sides(prob, trail);
    let row_sides = build_linear_row_sides(prob);
    let relax_state = separate::RelaxationState::new(&col_sides, &row_sides, req.primals);
    let node_val = node_validity(req.ctx, req.node);
    let scope = separate::SeparationScope::root(node_val, req.ctx.objective.active_level)
        .with_lineage(Some(&req.node.tree.lineage));
    let cut_settings = settings::CutSettings::from_policy(req.cuts_policy);
    let budget =
        scheduler::RoundBudget::new(32, 4_096, clock::DetClock::work_units_to_sub_ticks(16_384));
    let round_driver = round::CutRound::new(req.cuts_policy);

    let sep_before = clock.spent_sub_ticks();
    let round_out = round_driver.run(
        round::CutRoundInput::new(model_ctx, relax_state, scope, budget, cut_settings),
        &[],
        None,
        cut_pool,
        clock,
    );
    metrics_delta.record_phase_elapsed(metrics::Phase::TreeCuts, sep_before, clock);

    for sref in &round_out.pool_hits {
        if let Some(entry) = cut_pool.entry(sref.row_ref) {
            match lp.append_integer_row(entry.cut.terms(), domain::Range::AtMost(entry.cut.upper()))
            {
                Ok(_) => {
                    cut_pool.mark_active(sref.row_ref);
                    out.applied_cut_refs.push(sref.row_ref);
                    round_applied_any = true;
                }
                Err(session::SessionError::CutRejected) => {}
                Err(err) => return Err(branch::BranchError::Session(err)),
            }
        }
    }
    let mut newly_applied = 0_u64;
    for (sref, acut) in round_out.pool_refs.iter().zip(round_out.accepted.iter()) {
        match lp.append_integer_row(acut.terms(), domain::Range::AtMost(acut.upper())) {
            Ok(_) => {
                cut_pool.mark_active(sref.row_ref);
                out.applied_cut_refs.push(sref.row_ref);
                round_applied_any = true;
                newly_applied = newly_applied.saturating_add(1);
                if acut.validity().region() == validity::Region::Global {
                    out.emitted_cuts.push(acut.clone());
                }
            }
            Err(session::SessionError::CutRejected) => {}
            Err(err) => return Err(branch::BranchError::Session(err)),
        }
    }
    out.cuts_applied_count = newly_applied;

    if candidate_lazy::LazyEvaluator::has_fractional_families(&req.ctx.problems.original_problem) {
        let relaxed_orig = req
            .ctx
            .problems
            .postsolve
            .uncrush_relaxed(&space::Relaxed::new(req.primals.to_vec()))
            .unwrap_or_else(|_| space::Relaxed::new(req.primals.to_vec()));
        let sep_lazy = candidate_lazy::LazyEvaluator::separate_fractional(
            &req.ctx.problems.original_problem,
            &relaxed_orig,
            clock,
        );
        if !sep_lazy.rows.is_empty() {
            match candidate_lazy::apply_lazy_rows_to_lp(
                &sep_lazy.rows,
                req.ctx,
                cut_pool,
                lp,
                req.node.tree.generation,
                clock,
            )? {
                candidate_lazy::LazyCutApplyOutcome::ProvedInfeasible => {
                    out.resolved_lp = Some(session::LpOutcome::Infeasible {
                        verified: true,
                        margin: value::Value::from_i128(1),
                    });
                    return Ok(out);
                }
                candidate_lazy::LazyCutApplyOutcome::Applied {
                    applied_refs,
                    newly_minted_cuts,
                    ..
                } => {
                    if !applied_refs.is_empty() {
                        round_applied_any = true;
                    }
                    out.applied_cut_refs.extend(applied_refs);
                    out.emitted_cuts.extend(newly_minted_cuts);
                }
            }
        }
    }

    if round_applied_any {
        let lp_pol = lp.policy();
        let lp_req = session::LpRequest::from_policy(&lp_pol).with_cutoff(req.lp_cutoff);
        let lp_before = clock.spent_sub_ticks();
        let next_outcome = lp
            .solve(lp_req, req.cancel, clock)
            .map_err(branch::BranchError::Session)?;
        let lp_delta = clock.spent_sub_ticks().saturating_sub(lp_before);
        metrics_delta.add_phase_sub_ticks(metrics::Phase::NodeLp, lp_delta);
        metrics_delta.node_lp_sub_ticks = metrics_delta.node_lp_sub_ticks.saturating_add(lp_delta);
        out.resolved_lp = Some(next_outcome);
    }

    Ok(out)
}

/// Request parameters for evaluating an LP-integral relaxation point inside a worker step.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct IntegralNodeRequest<'a> {
    /// Active level context and coordinate maps.
    pub ctx: &'a state::LevelContext,
    /// Active node record.
    pub node: &'a store::StoredNode,
    /// LP bridge policy governing exact completion.
    pub lp_policy: policy::LpBridgePolicy,
    /// Active verified incumbent objective bound at the active level.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Active verified full lexicographic rank when available.
    pub incumbent_rank: Option<&'a space::Rank>,
    /// Held exact upper limits from prior lexicographic levels.
    pub held_limits: &'a [number::Rational],
    /// Verified dual lower bound for the current node.
    pub node_lower: Option<&'a number::Rational>,
    /// Parent LP approximate objective value.
    pub objective_approx: f64,
    /// Cooperative cancellation flag.
    pub cancel: Option<&'a AtomicBool>,
}

/// Outcome of verifying an integral relaxation point at a search node.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum IntegralNodeDisposition {
    /// Integral candidate passed all checks, producing an incumbent and optional tie children.
    Accepted {
        /// Verified incumbent candidate.
        incumbent: state::IncumbentState,
        /// Optional tie-order branching children when ties are non-empty.
        children: Vec<store::StoredNode>,
    },
    /// Integral candidate failed lazy checks and produced a child node with appended cuts.
    LazyReenqueue {
        /// Child node inheriting parent basis and newly appended lazy cuts.
        child: Box<store::StoredNode>,
        /// Pool row references activated during this step.
        applied_cut_refs: Vec<row_origin::RowRef>,
        /// Globally valid cuts minted from separated lazy rows.
        emitted_cuts: Vec<cut::Cut>,
    },
    /// Candidate failed verification or completion without viable re-enqueue cuts.
    Rejected,
    /// Verified candidate failed objective dominance cutoff and safely closes this subtree.
    CutoffRejected,
    /// Candidate verification was cancelled or continuous completion remained undecided.
    Paused {
        /// Whether cancellation (rather than completion budget/numerical limit) stopped checks.
        cancelled: bool,
    },
}

/// Verifies an LP-integral point against exact problem, held-level, and lazy constraints,
/// emitting tie children or re-enqueue children with newly separated cuts.
pub fn evaluate_integral_node(
    req: IntegralNodeRequest<'_>,
    primals: &[f64],
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    cut_pool: Option<&mut pool::CutPool>,
    node_allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> Result<IntegralNodeDisposition, branch::BranchError> {
    let int_vals: Vec<i64> = req
        .ctx
        .problems
        .problem
        .columns()
        .iter()
        .map(|(col_id, col_def)| {
            if col_def.integrality() == column::Integrality::Integer {
                primals
                    .get(col_id.slot())
                    .copied()
                    .map_or(0, |v| v.round() as i64)
            } else {
                0
            }
        })
        .collect();

    let eval_res = candidate::CandidateEvaluator::evaluate(
        candidate::EvalRequest {
            ctx: req.ctx,
            lp_policy: &req.lp_policy,
            incumbent_bound: req.incumbent_bound,
            incumbent_rank: req.incumbent_rank,
            held_limits: req.held_limits,
            cutoff_rule: candidate::CutoffRule::AtMost,
            source: lazy::Source::Node,
        },
        candidate::CandidatePoint::ReducedIntegral(space::Point::new(int_vals)),
        req.cancel,
        clock,
    );

    if let Some(inc) = eval_res.incumbent {
        let parent_basis = lp.capture_basis(policy::Switch::On);
        let tie_children = spawn::tie_branch_children(
            spawn::TieBranchRequest {
                prob: &req.ctx.problems.problem,
                trail,
                parent_lower: req.node_lower,
                position: req.ctx.objective.position,
                incumbent_bound: req.incumbent_bound,
            },
            req.node,
            Some(&parent_basis),
            node_allocator,
            clock,
        )
        .unwrap_or_default();

        return Ok(IntegralNodeDisposition::Accepted {
            incumbent: inc,
            children: tie_children,
        });
    }

    if !eval_res.lazy_rows.is_empty()
        && let Some(pool) = cut_pool
        && let candidate_lazy::LazyCutApplyOutcome::Applied {
            applied_refs,
            newly_minted_cuts,
            ..
        } = candidate_lazy::apply_lazy_rows_to_lp(
            &eval_res.lazy_rows,
            req.ctx,
            pool,
            lp,
            req.node.tree.generation,
            clock,
        )?
        && !applied_refs.is_empty()
    {
        let child_id = node_allocator.next_id();
        let child_basis = lp.capture_basis(policy::Switch::On);
        let child = store::StoredNode::lazy_child(
            req.node,
            child_id,
            req.node_lower.cloned(),
            req.objective_approx,
            child_basis,
        );
        return Ok(IntegralNodeDisposition::LazyReenqueue {
            child: Box::new(child),
            applied_cut_refs: applied_refs,
            emitted_cuts: newly_minted_cuts,
        });
    }

    match eval_res.rejection {
        Some(candidate::RejectionReason::Cutoff) => {
            return Ok(IntegralNodeDisposition::CutoffRejected);
        }
        Some(candidate::RejectionReason::Cancelled) => {
            return Ok(IntegralNodeDisposition::Paused { cancelled: true });
        }
        Some(candidate::RejectionReason::Completion(
            crate::lp_bridge::completion::CompletionStatus::Undecided,
        )) => {
            return Ok(IntegralNodeDisposition::Paused { cancelled: false });
        }
        _ => {}
    }

    Ok(IntegralNodeDisposition::Rejected)
}

/// Spawns midpoint branching children when an LP-integral relaxation point failed feasibility or
/// indicator checks while unfixed discrete variables remain open in `trail`.
pub fn fallback_branch_rejected_integral(
    req: IntegralNodeRequest<'_>,
    primals: &[f64],
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    node_allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> Option<(Box<branch::BranchStep>, Vec<store::StoredNode>)> {
    let prob = &req.ctx.problems.problem;
    let km = &req.ctx.problems.kernel_model;
    let vals: Vec<i128> = prob
        .columns()
        .iter()
        .map(|(col_id, _)| {
            primals
                .get(col_id.slot())
                .copied()
                .filter(|v| v.is_finite())
                .map_or(0, |v| i128::from(v.round() as i64))
        })
        .collect();

    let fb_req = spawn::FallbackBranchRequest {
        prob,
        trail,
        parent_lower: req.node_lower,
        primals_approx: None,
    };
    let parent_basis = lp.capture_basis(policy::Switch::On);

    // Prefer branching directly on unfixed indicator literals (or payload integers) for violated indicators.
    for (slot, ind) in km.indicators().iter().enumerate() {
        let lit_val = vals.get(ind.literal.slot()).copied().unwrap_or(0);
        let lit_active = lit_val == i128::from(ind.active_on.value());
        let has_continuous_payload = km.indicator_terms(slot).iter().any(|t| {
            prob.columns()
                .get(t.column)
                .is_some_and(|c| c.integrality() == column::Integrality::Continuous)
        });
        let violated = if has_continuous_payload {
            true
        } else {
            model::Model::evaluate_terms_exact(km.indicator_terms(slot), &vals).is_none_or(|act| {
                let payload_ok = ind.range.contains(act);
                match ind.mode {
                    constraint::IndicatorMode::If => lit_active && !payload_ok,
                    constraint::IndicatorMode::OnlyIf => payload_ok && !lit_active,
                    constraint::IndicatorMode::Iff => lit_active != payload_ok,
                    _ => true,
                }
            })
        };
        if !violated {
            continue;
        }
        if let Some(children) = spawn::split_column_children(
            ind.literal,
            fb_req,
            req.node,
            Some(&parent_basis),
            node_allocator,
            clock,
        ) {
            let step = spawn::fallback_branch_step(&children, req.node_lower.cloned());
            return Some((Box::new(step), children));
        }
        for term in km.indicator_terms(slot) {
            if let Some(children) = spawn::split_column_children(
                term.column,
                fb_req,
                req.node,
                Some(&parent_basis),
                node_allocator,
                clock,
            ) {
                let step = spawn::fallback_branch_step(&children, req.node_lower.cloned());
                return Some((Box::new(step), children));
            }
        }
    }

    let children = spawn::fallback_branch_children(
        fb_req,
        req.node,
        Some(&parent_basis),
        node_allocator,
        clock,
    )?;
    let step = spawn::fallback_branch_step(&children, req.node_lower.cloned());

    Some((Box::new(step), children))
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
pub fn solve_relaxation_with_optional_cuts(
    req: RelaxSolveRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    targets: RelaxSolveTargets<'_>,
    clock: &mut clock::DetClock,
) -> Result<session::LpOutcome, branch::BranchError> {
    let lp_req = session::LpRequest::from_policy(&req.mip.lp_bridge).with_cutoff(req.lp_cutoff);
    targets.metrics.lp_solves = targets.metrics.lp_solves.saturating_add(1);
    let lp_before = clock.spent_sub_ticks();
    let mut lp_outcome = lp
        .solve(lp_req, req.cancel, clock)
        .map_err(branch::BranchError::Session)?;
    let lp_delta = clock.spent_sub_ticks().saturating_sub(lp_before);
    targets
        .metrics
        .add_phase_sub_ticks(metrics::Phase::NodeLp, lp_delta);
    targets.metrics.node_lp_sub_ticks = targets.metrics.node_lp_sub_ticks.saturating_add(lp_delta);

    if req.tree_cuts_enabled.is_on()
        && req.mip.cuts.enabled.is_on()
        && !matches!(req.mip.cert.mode, policy::CertifiedMode::Vipr)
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
        if !dominated && let Some(pool) = targets.cut_pool {
            let round_res = run_node_cut_round(
                NodeCutRoundRequest {
                    ctx: req.ctx,
                    node: req.node,
                    primals: primal,
                    cuts_policy: req.mip.cuts,
                    lp_cutoff: req.lp_cutoff,
                    cancel: req.cancel,
                },
                trail,
                lp,
                pool,
                targets.metrics,
                clock,
            )?;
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

    Ok(lp_outcome)
}

fn build_column_sides(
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

fn build_linear_row_sides(prob: &problem::Problem) -> Vec<exact::BoundSides> {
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

fn float_score_to_ppm(s: f64) -> u64 {
    if !s.is_finite() || s <= 0.0 {
        return 0;
    }
    let scaled = (s * 1_000_000.0).min((u64::MAX / 4) as f64);

    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled >= 0.0 is clamped strictly below u64::MAX / 4"
    )]
    {
        scaled.round() as u64
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::{node as space_node, validity};
    use milp_exact::number;

    use crate::branch::{eval, state, store};

    #[test]
    fn bound_dominance_checks_at_most_and_strictly_better_incumbent() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let _ = mb
            .add_linear_domain(
                vec![(x0, 1), (x1, 1)],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let lb_five = number::Rational::from(5_i128);
        assert!(eval::is_bound_dominated(
            &prob,
            objective::Position::Last,
            Some(&lb_five),
            Some(&lb_five),
        ));
    }

    #[test]
    fn node_validity_scopes_non_root_nodes_below_self() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let expected_global = prob.validity();
        let ctx = state::LevelContext::new(state::ProblemBundle::unreduced(prob).unwrap(), 0, None);

        let root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        assert_eq!(eval::node_validity(&ctx, &root), expected_global);

        let mut child = store::StoredNode::root(space_node::NodeId::new(0, 7), 0);
        child.tree.depth = 1;
        assert_eq!(
            eval::node_validity(&ctx, &child),
            validity::Validity::below(space_node::NodeId::new(0, 7))
        );
    }
}
