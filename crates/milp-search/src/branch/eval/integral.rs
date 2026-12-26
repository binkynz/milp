//! Integral relaxation node verification, fast-path exactness certification,
//! cutoff closure checking, and fallback integer branching.

use std::ops::ControlFlow;

use milp_core::problem::{column, constraint};
use milp_core::space::{self, lazy};
use milp_core::{clock, row_origin};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::{cut, model};
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

use crate::branch::{self, candidate, candidate_lazy, eval, spawn, state, store, trail};

mod fallback;
mod lp_candidate;

pub use self::fallback::fallback_branch_rejected_integral;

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
    pub cancel: Option<&'a clock::CancelToken>,
}

/// Outcome of verifying an integral relaxation point at a search node.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum IntegralNodeDisposition {
    /// Integral candidate passed all checks, producing an incumbent and optional tie children.
    Accepted {
        /// Verified incumbent candidate.
        incumbent: Box<state::IncumbentState>,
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
    /// At least one crushed lazy row proved the subproblem infeasible.
    Infeasible,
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

/// Reusable per-worker scratch buffers for integral node verification.
#[derive(Debug, Default)]
pub(crate) struct IntegralScratch {
    int_vals: Vec<i64>,
    vals_i128: Vec<i128>,
    fixed: Vec<(column::Id, i64)>,
}

/// Verifies an LP-integral point against exact problem, held-level, and lazy constraints,
/// emitting tie children or re-enqueue children with newly separated cuts.
///
/// When the model has continuous columns the candidate comes from the node LP itself: the node
/// basis is optimal for the continuous subproblem with the integer columns at their vertex
/// values, so its exact vertex is reconstructed and verified ([`milp_model::lp_bridge::completion_working::certify_lp_vertex`])
/// without building or solving another LP. Only when that exact certification fails (the
/// floating-point vertex was a hair off integral, or did not verify) are the integer columns
/// fixed on the working LP and the LP re-solved warm from the node basis; an interrupted
/// re-solve pauses the node with its reached basis so the next visit resumes it. All of this
/// work is charged to `clock`.
///
/// Tree callers must not wrap this call in a `StopFrame`: an expired stop frame makes
/// `exact_dual_polish` return `None` in [`lp_candidate::confirm_leaf_closure`], turning a provable
/// leaf into sticky [`LeafClosureProof::Unproved`] on the open work and freezing the epoch dual
/// bound. The parallel root is the one exception: its closure never reaches the open work, so
/// `Unproved` only skips adopting the incumbent objective as the root bound, which the root dual
/// polish still certifies afterwards.
pub fn evaluate_integral_node(
    req: IntegralNodeRequest<'_>,
    primals: &[f64],
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    cut_pool: Option<&mut pool::CutPool>,
    node_allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> Result<IntegralNodeDisposition, branch::BranchError> {
    evaluate_integral_node_with_scratch(
        req,
        primals,
        IntegralNodeRuntime {
            trail,
            lp,
            cut_pool,
            node_allocator,
            scratch: &mut IntegralScratch::default(),
            clock,
        },
    )
}

/// Mutable worker state borrowed while one integral node is verified.
pub(crate) struct IntegralNodeRuntime<'a> {
    pub(crate) trail: &'a trail::BranchTrail,
    pub(crate) lp: &'a mut session::LpSession,
    pub(crate) cut_pool: Option<&'a mut pool::CutPool>,
    pub(crate) node_allocator: &'a mut store::NodeAllocator,
    pub(crate) scratch: &'a mut IntegralScratch,
    pub(crate) clock: &'a mut clock::DetClock,
}

/// Candidate point to verify, or the disposition that settled the node without one.
type PointStep = ControlFlow<IntegralNodeDisposition, candidate::CandidatePoint>;

/// Same as [`evaluate_integral_node`], reusing the scratch buffers owned by the caller.
pub(crate) fn evaluate_integral_node_with_scratch(
    req: IntegralNodeRequest<'_>,
    primals: &[f64],
    mut rt: IntegralNodeRuntime<'_>,
) -> Result<IntegralNodeDisposition, branch::BranchError> {
    if eval::is_node_bound_dominated(
        &req.ctx.problems.problem,
        req.ctx.objective.position,
        req.node_lower,
        req.incumbent_bound,
        req.incumbent_rank,
    ) {
        return rt.close_by_cutoff(&req);
    }

    let Some(all_int_fixed) = rt.round_integer_columns(&req, primals) else {
        return Ok(IntegralNodeDisposition::Rejected);
    };
    let point_step = if req.ctx.problems.kernel_model.num_continuous_cols() > 0 {
        rt.mixed_integer_point(&req, all_int_fixed)?
    } else {
        rt.pure_integer_point(&req, all_int_fixed)?
    };
    let point = match point_step {
        ControlFlow::Continue(point) => point,
        ControlFlow::Break(disposition) => return Ok(disposition),
    };

    let eval_res = candidate::CandidateEvaluator::try_evaluate(
        candidate::EvalRequest {
            ctx: req.ctx,
            lp_policy: &req.lp_policy,
            incumbent_bound: req.incumbent_bound,
            incumbent_rank: req.incumbent_rank,
            incumbent_exact_rank: None,
            held_limits: req.held_limits,
            cutoff_rule: candidate::CutoffRule::AtMost,
            source: lazy::Source::Node,
        },
        point,
        req.cancel,
        rt.clock,
    )?;

    if let Some(inc) = eval_res.incumbent {
        return rt.accept_incumbent(&req, inc);
    }
    if !eval_res.lazy_rows.is_empty()
        && let Some(disposition) = rt.apply_lazy_rows(&req, &eval_res.lazy_rows)?
    {
        return Ok(disposition);
    }

    match eval_res.rejection {
        Some(candidate::RejectionReason::Cutoff) => rt.reject_by_cutoff(&req, all_int_fixed),
        Some(candidate::RejectionReason::Cancelled) => Ok(IntegralNodeDisposition::Paused {
            cancelled: true,
            resume_basis: None,
        }),
        Some(candidate::RejectionReason::Invariant(err)) => Err(err.into()),
        _ => Ok(IntegralNodeDisposition::Rejected),
    }
}

impl IntegralNodeRuntime<'_> {
    /// Closes the node by cutoff, recording whether a dual proof backs it.
    fn close_by_cutoff(
        &mut self,
        req: &IntegralNodeRequest<'_>,
    ) -> Result<IntegralNodeDisposition, branch::BranchError> {
        let closure_proof = lp_candidate::confirm_leaf_closure(
            req,
            req.incumbent_bound,
            self.trail,
            self.lp,
            self.clock,
        )?;

        Ok(IntegralNodeDisposition::CutoffRejected { closure_proof })
    }

    /// Handles a point past the cutoff: the node closes only when that point is its whole box.
    fn reject_by_cutoff(
        &mut self,
        req: &IntegralNodeRequest<'_>,
        all_int_fixed: bool,
    ) -> Result<IntegralNodeDisposition, branch::BranchError> {
        if all_int_fixed {
            return self.close_by_cutoff(req);
        }

        Ok(IntegralNodeDisposition::Rejected)
    }

    /// Rounds the integer columns of `primals` into `scratch.int_vals` (`0` for continuous ones).
    ///
    /// Returns whether the node box fixes every integer column to its rounded value, or `None`
    /// when a value has no `i64` rounding.
    fn round_integer_columns(
        &mut self,
        req: &IntegralNodeRequest<'_>,
        primals: &[f64],
    ) -> Option<bool> {
        let columns = req.ctx.problems.problem.columns();
        let int_vals = &mut self.scratch.int_vals;
        int_vals.clear();
        int_vals.reserve(columns.len());
        let mut all_int_fixed = true;
        for (col_id, col_def) in columns.iter() {
            if col_def.integrality() != column::Integrality::Integer {
                int_vals.push(0);
                continue;
            }
            let val = match primals.get(col_id.slot()).copied() {
                Some(raw) => match rounded_f64_to_i64(raw) {
                    Some(rounded) => rounded,
                    None => {
                        self.clock.record_scan(int_vals.len().max(1));
                        return None;
                    }
                },
                None => 0,
            };
            all_int_fixed &= self.trail.box_of(col_id).is_some_and(|cbox| {
                cbox.lower.finite() == Some(val) && cbox.upper.finite() == Some(val)
            });
            int_vals.push(val);
        }
        self.clock.record_scan(int_vals.len().max(1));

        Some(all_int_fixed)
    }

    /// Completes the rounded integer columns into an exact mixed-integer point through the node LP.
    fn mixed_integer_point(
        &mut self,
        req: &IntegralNodeRequest<'_>,
        all_int_fixed: bool,
    ) -> Result<PointStep, branch::BranchError> {
        if let Some(partial_lb) = lp_candidate::partial_integer_objective_lower_bound(
            &req.ctx.problems.kernel_model,
            req.ctx.objective.active_slot,
            &self.scratch.int_vals,
            self.trail,
            self.clock,
        ) && lp_candidate::is_exact_obj_dominated(&req.ctx.problems.problem, req, &partial_lb)
        {
            return self
                .reject_by_cutoff(req, all_int_fixed)
                .map(ControlFlow::Break);
        }

        match lp_candidate::node_lp_candidate(
            req,
            &self.scratch.int_vals,
            &mut self.scratch.fixed,
            self.lp,
            self.clock,
        )? {
            lp_candidate::NodeLpCandidate::Exact(values) => Ok(ControlFlow::Continue(
                candidate::CandidatePoint::ReducedRational(values),
            )),
            lp_candidate::NodeLpCandidate::CutoffDominated => self
                .reject_by_cutoff(req, all_int_fixed)
                .map(ControlFlow::Break),
            lp_candidate::NodeLpCandidate::Settled(disposition) => {
                Ok(ControlFlow::Break(*disposition))
            }
        }
    }

    /// Checks the rounded point of a pure-integer model against the kernel rows and the cutoff.
    fn pure_integer_point(
        &mut self,
        req: &IntegralNodeRequest<'_>,
        all_int_fixed: bool,
    ) -> Result<PointStep, branch::BranchError> {
        let km = &req.ctx.problems.kernel_model;
        let vals = &mut self.scratch.vals_i128;
        vals.clear();
        vals.extend(self.scratch.int_vals.iter().map(|&v| i128::from(v)));
        let (verdict, touched) = km.check_candidate_counted(vals);
        self.clock
            .record(clock::CounterFamily::Scan, touched.max(1));
        if verdict != model::CandidateVerdict::Satisfied {
            return Ok(ControlFlow::Break(IntegralNodeDisposition::Rejected));
        }
        let terms = km.level_terms(req.ctx.objective.active_slot);
        self.clock.record_scan(terms.len().max(1));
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
            && let Some(dot) = model::Model::evaluate_terms_exact(terms, vals)
            && let Some(obj_exact) = dot.checked_add(level_spec.offset)
            && lp_candidate::is_exact_obj_dominated(
                &req.ctx.problems.problem,
                req,
                &number::Rational::from(obj_exact),
            )
        {
            return self
                .reject_by_cutoff(req, all_int_fixed)
                .map(ControlFlow::Break);
        }

        Ok(ControlFlow::Continue(
            candidate::CandidatePoint::ReducedIntegral(space::Point::new(std::mem::take(
                &mut self.scratch.int_vals,
            ))),
        ))
    }

    /// Confirms the closure proof of a verified incumbent and spawns its tie-order children.
    fn accept_incumbent(
        &mut self,
        req: &IntegralNodeRequest<'_>,
        inc: state::IncumbentState,
    ) -> Result<IntegralNodeDisposition, branch::BranchError> {
        let closure_proof = lp_candidate::confirm_leaf_closure(
            req,
            Some(&inc.candidate.active_value),
            self.trail,
            self.lp,
            self.clock,
        )?;
        let parent_basis = self.lp.capture_basis(basis::CaptureWeights::Include);
        let tie_children = spawn::tie_branch_children(
            spawn::TieBranchRequest {
                prob: &req.ctx.problems.problem,
                trail: self.trail,
                parent_lower: req.node_lower,
                position: req.ctx.objective.position,
                incumbent_bound: req.incumbent_bound,
            },
            req.node,
            Some(&parent_basis),
            self.node_allocator,
            self.clock,
        )
        .unwrap_or_default();

        Ok(IntegralNodeDisposition::Accepted {
            incumbent: Box::new(inc),
            children: tie_children,
            closure_proof,
        })
    }

    /// Appends separated lazy rows to the LP and re-enqueues the node when any row took effect.
    fn apply_lazy_rows(
        &mut self,
        req: &IntegralNodeRequest<'_>,
        rows: &[(lazy::Id, constraint::LinearConstraint)],
    ) -> Result<Option<IntegralNodeDisposition>, branch::BranchError> {
        let Some(pool) = self.cut_pool.as_deref_mut() else {
            return Ok(None);
        };
        match candidate_lazy::apply_lazy_rows_to_lp(
            rows,
            req.ctx,
            pool,
            self.lp,
            req.node.tree.generation,
            self.clock,
        )? {
            candidate_lazy::LazyCutApplyOutcome::ProvedInfeasible => {
                Ok(Some(IntegralNodeDisposition::Infeasible))
            }
            candidate_lazy::LazyCutApplyOutcome::Applied {
                applied_refs,
                newly_minted_cuts,
                appended_rows,
                ..
            } if appended_rows > 0 => {
                let child_id = self.node_allocator.next_id();
                let child_basis = self.lp.capture_basis(basis::CaptureWeights::Include);
                let child = store::StoredNode::lazy_child(
                    req.node,
                    child_id,
                    req.node_lower.cloned(),
                    req.objective_approx,
                    child_basis,
                );
                Ok(Some(IntegralNodeDisposition::LazyReenqueue {
                    child: Box::new(child),
                    applied_cut_refs: applied_refs,
                    emitted_cuts: newly_minted_cuts,
                }))
            }
            candidate_lazy::LazyCutApplyOutcome::Applied { .. }
            | candidate_lazy::LazyCutApplyOutcome::Unrepresentable => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests;
