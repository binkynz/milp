//! Midpoint/around-primal fallback branching and unsolved node continuation helpers.

use num_traits::ToPrimitive as _;

use milp_core::problem::{self, column};
use milp_core::{clock, domain, space};
use milp_exact::number;
use milp_model::lp_bridge::{basis, session};

use crate::branch::{self, eval, state, store, trail};

/// Parameter bundle for [`fallback_branch_children`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct FallbackBranchRequest<'a> {
    /// Canonical active working problem.
    pub prob: &'a problem::Problem,
    /// Reversible active domain trail.
    pub trail: &'a trail::BranchTrail,
    /// Conservative parent verified lower bound.
    pub parent_lower: Option<&'a number::Rational>,
    /// Optional relaxation primal vector guiding midpoint splits.
    pub primals_approx: Option<&'a [f64]>,
}

/// Spawns midpoint or around-primal fallback binary/integer children for the first unfixed integer
/// column on `trail` when an integral or stalled relaxation cannot close cleanly.
#[must_use]
pub fn fallback_branch_children(
    req: FallbackBranchRequest<'_>,
    parent: &store::StoredNode,
    parent_basis: Option<&basis::BasisState>,
    allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> Option<Vec<store::StoredNode>> {
    let mut scanned = 0_u64;
    let mut found = None;
    for (col_id, _) in req.prob.columns().iter() {
        scanned = scanned.saturating_add(1);
        found = split_column_children(col_id, req, parent, parent_basis, allocator, clock);
        if found.is_some() {
            break;
        }
    }
    // Every column visited by the first-open-integer sweep is a scanned element.
    clock.record(clock::CounterFamily::Scan, scanned);

    found
}

/// Spawns midpoint or around-primal branching children for `col_id` if it is an unfixed integer
/// column on `req.trail`.
#[must_use]
pub fn split_column_children(
    col_id: column::Id,
    req: FallbackBranchRequest<'_>,
    parent: &store::StoredNode,
    parent_basis: Option<&basis::BasisState>,
    allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> Option<Vec<store::StoredNode>> {
    let col_def = req.prob.columns().get(col_id)?;
    if col_def.integrality() != column::Integrality::Integer {
        return None;
    }
    let cbox = req.trail.box_of(col_id)?;
    let approx = req
        .primals_approx
        .and_then(|p| p.get(col_id.slot()).copied())
        .filter(|v| v.is_finite())
        .unwrap_or(f64::NAN);
    let (floor_val, ceil_val) = match (cbox.lower.finite(), cbox.upper.finite()) {
        (Some(l), Some(h)) if l < h => split_unfixed_interval(approx, l, h),
        (Some(l), None) => split_open_upper(approx, l)?,
        (None, Some(h)) => split_open_lower(approx, h)?,
        (None, None) => split_open_both(approx),
        _ => return None,
    };

    let down_step = branch::ChildBranchSpec {
        direction: branch::BranchDirection::Down,
        branching_change: branch::DomainBoundChange::new(col_id, domain::Side::Upper, floor_val),
        extra_fixings: Vec::new(),
        dual_bound_estimate: req
            .parent_lower
            .cloned()
            .unwrap_or_else(number::Rational::zero),
        child_node_id: None,
    };
    let up_step = branch::ChildBranchSpec {
        direction: branch::BranchDirection::Up,
        branching_change: branch::DomainBoundChange::new(col_id, domain::Side::Lower, ceil_val),
        extra_fixings: Vec::new(),
        dual_bound_estimate: req
            .parent_lower
            .cloned()
            .unwrap_or_else(number::Rational::zero),
        child_node_id: None,
    };
    let ctx = super::SpawnContext {
        candidate: None,
        parent_lower: req.parent_lower,
        parent_lp_obj: None,
        pseudocosts: None,
        steering: None,
        plunge_dir: branch::BranchDirection::Down,
        down_proved_lower: None,
        up_proved_lower: None,
    };
    let d = super::build_child(
        parent,
        &down_step,
        col_id,
        &ctx,
        parent_basis,
        allocator,
        clock,
    );
    let u = super::build_child(
        parent,
        &up_step,
        col_id,
        &ctx,
        parent_basis,
        allocator,
        clock,
    );

    Some(vec![d, u])
}

/// Builds a two-arm branching decision step directly from spawned `(down, up)` fallback children.
#[must_use]
pub fn fallback_branch_step(
    children: &[store::StoredNode],
    partial_lb: Option<number::Rational>,
) -> branch::BranchStep {
    let col = children
        .first()
        .and_then(|c| c.tree.last_branch_col)
        .unwrap_or_else(|| column::Id::new(0));
    let down_bound = children
        .first()
        .and_then(|c| c.payload.deltas.last())
        .map_or(0, |d| d.value);
    let up_bound = children
        .get(1)
        .and_then(|c| c.payload.deltas.last())
        .map_or(1, |d| d.value);

    branch::BranchStep {
        selected_col: col,
        score_ppm: 0,
        score_origin: branch::BranchScoreOrigin::PseudocostEstimate,
        down: branch::ChildBranchSpec {
            direction: branch::BranchDirection::Down,
            branching_change: branch::DomainBoundChange::new(col, domain::Side::Upper, down_bound),
            extra_fixings: Vec::new(),
            dual_bound_estimate: partial_lb.unwrap_or_else(number::Rational::zero),
            child_node_id: children.first().map(|c| c.id),
        },
        up: branch::ChildBranchSpec {
            direction: branch::BranchDirection::Up,
            branching_change: branch::DomainBoundChange::new(col, domain::Side::Lower, up_bound),
            extra_fixings: Vec::new(),
            dual_bound_estimate: number::Rational::zero(),
            child_node_id: children.get(1).map(|c| c.id),
        },
    }
}

fn split_unfixed_interval(approx: f64, lo: i64, hi: i64) -> (i64, i64) {
    if hi - lo <= 1 {
        return (lo, hi);
    }
    if !approx.is_finite() {
        let mid = lo + (hi - lo) / 2;
        return (mid, mid.saturating_add(1).min(hi));
    }
    milp_model::kernel::pseudocost::split_bounds_around_lp(approx, lo, hi)
}

enum RoundDir {
    Floor,
    Ceil,
}

fn exact_rounded_clamped(approx: f64, lo: i64, hi: i64, dir: RoundDir) -> Option<i64> {
    if !approx.is_finite() {
        return None;
    }
    let rat = num_rational::BigRational::from_float(approx)?;
    let num = number::Rational::from_big(rat);
    let rounded = match dir {
        RoundDir::Floor => num.floor_bigint(),
        RoundDir::Ceil => num.ceil_bigint(),
    };
    let clamped = rounded.clamp(num_bigint::BigInt::from(lo), num_bigint::BigInt::from(hi));
    clamped.to_i64()
}

#[derive(Clone, Copy)]
enum BoundSide {
    Positive,
    Negative,
}

fn is_approx_outside_limit(approx: f64, side: BoundSide) -> bool {
    let Some(rat) = approx
        .is_finite()
        .then(|| num_rational::BigRational::from_float(approx))
        .flatten()
    else {
        return true;
    };
    let limit =
        num_rational::BigRational::from_integer(num_bigint::BigInt::from(domain::BOUND_LIMIT));
    match side {
        BoundSide::Positive => rat >= limit,
        BoundSide::Negative => rat <= -limit,
    }
}

fn split_open_upper(approx: f64, lo: i64) -> Option<(i64, i64)> {
    let cap = domain::BOUND_LIMIT - 1;
    if lo >= cap {
        return None;
    }
    let floor_val = if is_approx_outside_limit(approx, BoundSide::Positive) {
        lo.saturating_add(cap.saturating_sub(lo) / 2)
    } else {
        exact_rounded_clamped(approx, lo, cap, RoundDir::Floor)
            .unwrap_or_else(|| lo.saturating_add(cap.saturating_sub(lo) / 2))
    };
    Some((floor_val, floor_val.saturating_add(1)))
}

fn split_open_lower(approx: f64, hi: i64) -> Option<(i64, i64)> {
    let min_lo = -domain::BOUND_LIMIT + 1;
    if hi <= min_lo {
        return None;
    }
    let ceil_val = if is_approx_outside_limit(approx, BoundSide::Negative) {
        hi.saturating_sub(hi.saturating_sub(min_lo) / 2)
    } else {
        exact_rounded_clamped(approx, min_lo, hi, RoundDir::Ceil)
            .unwrap_or_else(|| hi.saturating_sub(hi.saturating_sub(min_lo) / 2))
    };
    Some((ceil_val.saturating_sub(1), ceil_val))
}

fn split_open_both(approx: f64) -> (i64, i64) {
    let lim = domain::BOUND_LIMIT - 1;
    let floor_val = if is_approx_outside_limit(approx, BoundSide::Positive)
        || is_approx_outside_limit(approx, BoundSide::Negative)
    {
        0
    } else {
        exact_rounded_clamped(approx, -lim, lim, RoundDir::Floor).unwrap_or(0)
    };
    (floor_val, floor_val.saturating_add(1))
}

/// Disposition when a node's LP relaxation halts early without proving infeasibility or optimality.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum UnsolvedContinuation {
    /// Partial lower bound is already dominated by incumbent objective.
    ClosedDominated,
    /// Fallback branching selected an unfixed column to split the node immediately.
    Branched {
        /// Child nodes ordered by canonical fallback direction.
        children: Vec<store::StoredNode>,
    },
    /// Node must yield back to the open queue carrying partial bounds and warm basis.
    Paused {
        /// Checkpointed task descriptor.
        task: store::PausedTask,
        /// Updated node carrying tighter partial lower bound and warm basis.
        updated_node: Box<store::StoredNode>,
    },
}

/// Request inputs for [`resolve_unsolved_continuation`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct UnsolvedRequest<'a> {
    /// Active level context.
    pub ctx: &'a state::LevelContext,
    /// Active node record.
    pub node: &'a store::StoredNode,
    /// Active verified incumbent bound, if any.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Active verified full lexicographic rank when available.
    pub incumbent_rank: Option<&'a space::Rank>,
    /// Worker identifier recorded on paused tasks.
    pub worker_id: clock::WorkerId,
}

/// Resolves an LP budget/pause termination cleanly by checking bound dominance, attempting
/// deterministic midpoint fallback branching, or returning a checkpointed paused node.
pub fn resolve_unsolved_continuation(
    req: UnsolvedRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> UnsolvedContinuation {
    let partial_lb = req.node.bound.lower.clone();
    let strictly_bound_dominated = matches!(
        (partial_lb.as_ref(), req.incumbent_bound),
        (Some(lb), Some(inc)) if lb > inc
    );
    if strictly_bound_dominated
        || (req.incumbent_rank.is_none()
            && eval::is_bound_dominated(
                &req.ctx.problems.problem,
                req.ctx.objective.position,
                partial_lb.as_ref(),
                req.incumbent_bound,
            ))
    {
        return UnsolvedContinuation::ClosedDominated;
    }

    let parent_basis = lp.capture_basis(basis::CaptureWeights::Include);
    if let Some(children) = fallback_branch_children(
        FallbackBranchRequest {
            prob: &req.ctx.problems.problem,
            trail,
            parent_lower: partial_lb.as_ref(),
            primals_approx: None,
        },
        req.node,
        Some(&parent_basis),
        allocator,
        clock,
    ) {
        return UnsolvedContinuation::Branched { children };
    }

    let updated = req.node.clone().with_basis(Some(parent_basis));
    UnsolvedContinuation::Paused {
        task: store::PausedTask::new(
            req.worker_id,
            req.node.id,
            partial_lb,
            req.node.tree.depth,
            req.node.tree.generation,
            store::PausedTaskKind::NodeLp,
        ),
        updated_node: Box::new(updated),
    }
}
