//! Integral relaxation node verification, fast-path exactness certification,
//! cutoff closure checking, and fallback integer branching.

use std::sync::atomic::AtomicBool;

use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::{self, lazy};
use milp_core::{clock, domain, row_origin};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::{cut, model};
use milp_model::lp_bridge::{basis, completion, completion_working, session};
use milp_model::policy;

use crate::branch::{self, candidate, candidate_lazy, eval, spawn, state, store, trail};

/// Whether a closed integral leaf carries a confirmed dual lower bound (or a fixed-singleton box).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LeafClosureProof {
    /// A safe dual bound was established for this node, or its column box is a fixed singleton.
    #[default]
    Proven,
    /// Feasibility of the integral incumbent was verified, but no safe dual bound could be confirmed
    /// for this node's relaxation (for example due to a 2^53 steering stand-in).
    Unproved,
}

impl LeafClosureProof {
    /// Merges two leaf closure proofs conservatively: `Unproved` dominates `Proven`.
    #[must_use]
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Proven, Self::Proven) => Self::Proven,
            (Self::Unproved, _) | (_, Self::Unproved) => Self::Unproved,
        }
    }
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
    /// Verified dual lower bound for the current node (may come from parent inheritance).
    pub node_lower: Option<&'a number::Rational>,
    /// Whether this node's own LP relaxation produced a safe dual bound.
    pub own_lower_proven: LeafClosureProof,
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
        /// Whether closing this leaf without children is backed by a dual proof.
        closure_proof: LeafClosureProof,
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
    /// Candidate failed cutoff dominance; `closure_proof` records whether the node's own
    /// relaxation/box proved the cutoff or only checked one stand-in point.
    CutoffRejected {
        /// Whether closing this subtree by cutoff is backed by a dual proof or singleton box.
        closure_proof: LeafClosureProof,
    },
    /// Candidate verification was cancelled, the fixed-integer completion re-solve stopped on its
    /// work budget and can resume from `resume_basis`, or the completion stayed undecided (no
    /// resume basis), which proves nothing about the subtree and must not close it.
    Paused {
        /// Whether cancellation (rather than the completion work budget) stopped checks.
        cancelled: bool,
        /// Basis reached by the interrupted fixed-integer completion LP, resumed on the next visit.
        resume_basis: Option<basis::BasisState>,
    },
}

/// Converts a rounded finite floating-point scalar into an `i64` without lossy truncation casts.
pub(super) fn rounded_f64_to_i64(value: f64) -> Option<i64> {
    if !value.is_finite() {
        return None;
    }
    let rounded = value.round();
    if rounded == 0.0 {
        return Some(0);
    }
    let bits = rounded.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_u64 = (bits >> 52) & 0x7ff;
    let exp = u32::try_from(exp_u64).ok()?.checked_sub(1023)?;
    let frac = bits & ((1_u64 << 52) - 1);
    if exp > 63 {
        return None;
    }
    if exp == 63 {
        return (neg && frac == 0).then_some(i64::MIN);
    }
    let mant = (1_u64 << 52) | frac;
    let abs_u64 = if exp >= 52 {
        mant << (exp - 52)
    } else {
        let shift = 52 - exp;
        if (mant & ((1_u64 << shift) - 1)) != 0 {
            return None;
        }
        mant >> shift
    };
    let mag = i64::try_from(abs_u64).ok()?;
    Some(if neg { -mag } else { mag })
}

/// Verifies an LP-integral point against exact problem, held-level, and lazy constraints,
/// emitting tie children or re-enqueue children with newly separated cuts.
///
/// When the model has continuous columns the candidate comes from the node LP itself: the node
/// basis is optimal for the continuous subproblem with the integer columns at their vertex
/// values, so its exact vertex is reconstructed and verified ([`completion_working::certify_lp_vertex`])
/// without building or solving another LP. Only when that exact certification fails (the
/// floating-point vertex was a hair off integral, or did not verify) are the integer columns
/// fixed on the working LP and the LP re-solved warm from the node basis; an interrupted
/// re-solve pauses the node with its reached basis so the next visit resumes it. All of this
/// work is charged to `clock`.
pub fn evaluate_integral_node(
    req: IntegralNodeRequest<'_>,
    primals: &[f64],
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    cut_pool: Option<&mut pool::CutPool>,
    node_allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> Result<IntegralNodeDisposition, branch::BranchError> {
    let prob = &req.ctx.problems.problem;
    if eval::is_bound_dominated(
        prob,
        req.ctx.objective.position,
        req.node_lower,
        req.incumbent_bound,
    ) {
        let closure_proof = confirm_leaf_closure(&req, req.incumbent_bound, trail, lp, clock);
        return Ok(IntegralNodeDisposition::CutoffRejected { closure_proof });
    }

    let mut int_vals = Vec::with_capacity(prob.columns().len());
    let mut all_int_fixed = true;
    for (col_id, col_def) in prob.columns().iter() {
        if col_def.integrality() == column::Integrality::Integer {
            let val = match primals.get(col_id.slot()).copied() {
                Some(raw) => match rounded_f64_to_i64(raw) {
                    Some(rounded) => rounded,
                    None => {
                        clock.record(
                            clock::CounterFamily::Scan,
                            u64::try_from(int_vals.len().max(1)).unwrap_or(u64::MAX),
                        );
                        return Ok(IntegralNodeDisposition::Rejected);
                    }
                },
                None => 0,
            };
            all_int_fixed &= trail.box_of(col_id).is_some_and(|cbox| {
                cbox.lower.finite() == Some(val) && cbox.upper.finite() == Some(val)
            });
            int_vals.push(val);
        } else {
            int_vals.push(0);
        }
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(int_vals.len().max(1)).unwrap_or(u64::MAX),
    );
    let km = &req.ctx.problems.kernel_model;

    let point = if km.num_continuous_cols() > 0 {
        if let Some(partial_lb) = partial_integer_objective_lower_bound(
            km,
            req.ctx.objective.active_slot,
            &int_vals,
            trail,
            clock,
        ) && is_exact_obj_dominated(prob, &req, &partial_lb)
        {
            if all_int_fixed {
                let closure_proof =
                    confirm_leaf_closure(&req, req.incumbent_bound, trail, lp, clock);
                return Ok(IntegralNodeDisposition::CutoffRejected { closure_proof });
            }
            return Ok(IntegralNodeDisposition::Rejected);
        }
        match node_lp_candidate(&req, &int_vals, lp, clock)? {
            NodeLpCandidate::Exact(values) => candidate::CandidatePoint::ReducedRational(values),
            NodeLpCandidate::CutoffDominated => {
                if all_int_fixed {
                    let closure_proof =
                        confirm_leaf_closure(&req, req.incumbent_bound, trail, lp, clock);
                    return Ok(IntegralNodeDisposition::CutoffRejected { closure_proof });
                }
                return Ok(IntegralNodeDisposition::Rejected);
            }
            NodeLpCandidate::Settled(disposition) => return Ok(*disposition),
        }
    } else {
        let vals_i128: Vec<i128> = int_vals.iter().map(|&v| i128::from(v)).collect();
        let (verdict, touched) = km.check_candidate_counted(&vals_i128);
        clock.record(clock::CounterFamily::Scan, touched.max(1));
        if verdict != model::CandidateVerdict::Satisfied {
            return Ok(IntegralNodeDisposition::Rejected);
        }
        let terms = km.level_terms(req.ctx.objective.active_slot);
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
        );
        if req.held_limits.is_empty()
            && req.ctx.problems.postsolve.is_identity()
            && req
                .ctx
                .problems
                .original_problem
                .families()
                .listed()
                .is_empty()
            && let Some(level_spec) = km.levels().get(req.ctx.objective.active_slot)
            && let Some(dot) = model::Model::evaluate_terms_exact(terms, &vals_i128)
            && let Some(obj_exact) = dot.checked_add(level_spec.offset)
            && is_exact_obj_dominated(prob, &req, &number::Rational::from(obj_exact))
        {
            if all_int_fixed {
                let closure_proof =
                    confirm_leaf_closure(&req, req.incumbent_bound, trail, lp, clock);
                return Ok(IntegralNodeDisposition::CutoffRejected { closure_proof });
            }
            return Ok(IntegralNodeDisposition::Rejected);
        }
        candidate::CandidatePoint::ReducedIntegral(space::Point::new(int_vals))
    };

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
        point,
        req.cancel,
        clock,
    );

    if let Some(inc) = eval_res.incumbent {
        let closure_proof =
            confirm_leaf_closure(&req, Some(&inc.candidate.active_value), trail, lp, clock);
        let parent_basis = lp.capture_basis(basis::CaptureWeights::Include);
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
            closure_proof,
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
        let child_basis = lp.capture_basis(basis::CaptureWeights::Include);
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
            if all_int_fixed {
                let closure_proof =
                    confirm_leaf_closure(&req, req.incumbent_bound, trail, lp, clock);
                Ok(IntegralNodeDisposition::CutoffRejected { closure_proof })
            } else {
                Ok(IntegralNodeDisposition::Rejected)
            }
        }
        Some(candidate::RejectionReason::Cancelled) => Ok(IntegralNodeDisposition::Paused {
            cancelled: true,
            resume_basis: None,
        }),
        _ => Ok(IntegralNodeDisposition::Rejected),
    }
}

/// Confirms whether a closing integral leaf has a proven dual bound dominating `target_bound`
/// (typically the leaf incumbent objective or cutoff bound) or a fixed-singleton column box.
fn confirm_leaf_closure(
    req: &IntegralNodeRequest<'_>,
    target_bound: Option<&number::Rational>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    clock: &mut clock::DetClock,
) -> LeafClosureProof {
    let dominates_target = |lb: &number::Rational| target_bound.is_none_or(|t| lb >= t);
    if req.own_lower_proven == LeafClosureProof::Proven
        && req.node_lower.is_some_and(dominates_target)
    {
        return LeafClosureProof::Proven;
    }
    let prob = &req.ctx.problems.problem;
    let num_cols = prob.columns().len();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(num_cols.max(1)).unwrap_or(u64::MAX),
    );
    let fixed_singleton = prob.columns().iter().all(|(col_id, _)| {
        trail.box_of(col_id).is_some_and(|cbox| {
            matches!(
                (cbox.lower, cbox.upper),
                (domain::Endpoint::Finite(lo), domain::Endpoint::Finite(hi)) if lo == hi
            )
        })
    });
    if fixed_singleton {
        return LeafClosureProof::Proven;
    }
    if let Some(raw) = lp.exact_dual_polish(
        &req.ctx.problems.kernel_model,
        lp.policy().node_work_cap,
        clock,
        req.cancel,
    ) {
        let polished = req.ctx.objective.snap_rational_to_lattice(&raw);
        if dominates_target(&polished) {
            return LeafClosureProof::Proven;
        }
    }

    LeafClosureProof::Unproved
}

#[must_use]
fn is_exact_obj_dominated(
    prob: &problem::Problem,
    req: &IntegralNodeRequest<'_>,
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

fn partial_integer_objective_lower_bound(
    km: &model::Model,
    obj_slot: usize,
    int_vals: &[i64],
    trail: &trail::BranchTrail,
    clock: &mut clock::DetClock,
) -> Option<number::Rational> {
    let terms = km.level_terms(obj_slot);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
    );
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

enum NodeLpCandidate {
    /// Exact completed point in reduced column order.
    Exact(Vec<number::Rational>),
    /// Safe LP or exact bounds proved the fixed-integer subproblem cannot beat the incumbent.
    CutoffDominated,
    /// The node is settled without a candidate (rejected or paused).
    Settled(Box<IntegralNodeDisposition>),
}

/// Builds the exact candidate of an LP-integral node with continuous columns from the node LP:
/// first by certifying the node basis vertex, then (only if that fails) by a warm, charged,
/// resumable fixed-integer re-solve on the working LP, and last by the reduced exact completion
/// when the working LP's vertex cannot satisfy rows it does not model (indicator payloads).
fn node_lp_candidate(
    req: &IntegralNodeRequest<'_>,
    int_vals: &[i64],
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

    let fixed: Vec<(column::Id, i64)> = prob
        .columns()
        .iter()
        .filter(|(_, c)| c.integrality() == column::Integrality::Integer)
        .filter_map(|(id, _)| int_vals.get(id.slot()).map(|&v| (id, v)))
        .collect();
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
        milp_model::lp_bridge::completion_working::CompletionCutoff {
            lp_cutoff,
            canonical_bound: inc,
            offset: req.ctx.objective.offset,
            ties_prune,
        }
    });
    let done = milp_model::lp_bridge::completion_working::complete_on_working_lp_with_cutoff(
        lp,
        km,
        &fixed,
        milp_model::lp_bridge::completion_working::WorkingCompletionOptions {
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
            if clock::CancelToken::flag_cancelled(req.cancel) =>
        {
            NodeLpCandidate::Settled(Box::new(IntegralNodeDisposition::Paused {
                cancelled: true,
                resume_basis: None,
            }))
        }
        completion::CompletionStatus::Undecided if done.resume_basis.is_some() => {
            NodeLpCandidate::Settled(Box::new(IntegralNodeDisposition::Paused {
                cancelled: false,
                resume_basis: done.resume_basis,
            }))
        }
        completion::CompletionStatus::Infeasible => {
            NodeLpCandidate::Settled(Box::new(IntegralNodeDisposition::Rejected))
        }
        completion::CompletionStatus::Undecided => {
            // The working LP relaxes indicator payloads, so its vertex can solve the fixed LP yet
            // fail exact verification. The reduced completion activates those payload rows,
            // charged and capped by the policy node budget. Only a proven infeasible assignment
            // rejects the point; an undecided verdict proves nothing about this subtree, so the
            // node pauses without a resume basis and the worker splits it by fallback branching
            // where it can, instead of closing a subtree that may hold the optimum.
            let comp_req = completion::CompletionRequest::new(km, &fixed, &req.lp_policy)
                .with_objective(req.ctx.objective.active_slot);
            match completion::solve_exact_completion(&comp_req, req.cancel, clock) {
                completion::CompletionStatus::OptimalExact { values } => {
                    NodeLpCandidate::Exact(values)
                }
                completion::CompletionStatus::Infeasible => {
                    NodeLpCandidate::Settled(Box::new(IntegralNodeDisposition::Rejected))
                }
                completion::CompletionStatus::Undecided => {
                    NodeLpCandidate::Settled(Box::new(IntegralNodeDisposition::Paused {
                        cancelled: clock::CancelToken::flag_cancelled(req.cancel),
                        resume_basis: None,
                    }))
                }
            }
        }
    })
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
    let parent_basis = lp.capture_basis(basis::CaptureWeights::Include);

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

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(prob.columns().len().max(1)).unwrap_or(u64::MAX),
    );
    let mut best_frac: Option<(f64, column::Id)> = None;
    for (col_id, col_def) in prob.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(cbox) = trail.box_of(col_id) else {
            continue;
        };
        let is_unfixed = match (cbox.lower.finite(), cbox.upper.finite()) {
            (Some(l), Some(h)) => l < h,
            _ => true,
        };
        if !is_unfixed {
            continue;
        }
        let Some(&val) = primals.get(col_id.slot()) else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let frac = (val - val.round()).abs();
        if frac > 0.0
            && best_frac.is_none_or(|(best_f, best_id)| match frac.total_cmp(&best_f) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => col_id < best_id,
                std::cmp::Ordering::Less => false,
            })
        {
            best_frac = Some((frac, col_id));
        }
    }
    if let Some((_, best_col)) = best_frac {
        let frac_req = spawn::FallbackBranchRequest {
            primals_approx: Some(primals),
            ..fb_req
        };
        if let Some(children) = spawn::split_column_children(
            best_col,
            frac_req,
            req.node,
            Some(&parent_basis),
            node_allocator,
            clock,
        ) {
            let step = spawn::fallback_branch_step(&children, req.node_lower.cloned());
            return Some((Box::new(step), children));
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
#[cfg(test)]
mod tests;
