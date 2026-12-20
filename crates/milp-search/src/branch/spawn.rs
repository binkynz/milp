//! Child node construction from branching steps, tie-order integer splitting, and
//! deterministic midpoint fallback branching when LP relaxations stop short of optimality.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive as _;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, objective};
use milp_exact::number;
use milp_model::lp_bridge::{basis, session};

use crate::branch::{self, eval, pseudocost, state, store, trail};

/// Weight in deterministic ops charged per child node spawned.
pub const SPAWN_NODE_OP_WEIGHT: u64 = 4;

/// Context bundled for spawning children cleanly from a parent [`store::StoredNode`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct SpawnContext<'a> {
    /// Active branching candidate metadata (optional for tie/fallback branches).
    pub candidate: Option<&'a branch::BranchCandidate>,
    /// Verified parent dual lower bound conservatively inherited by children.
    pub parent_lower: Option<&'a number::Rational>,
    /// Parent LP approximate objective (`f64`).
    pub parent_lp_obj: Option<f64>,
    /// Pseudocost table used to estimate child dual bounds when strong-branch bounds are absent.
    pub pseudocosts: Option<&'a branch::PseudocostTable>,
    /// Optional worker-local full-precision steering table consulted ahead of quantized ppm means.
    pub steering: Option<&'a pseudocost::SteeringTable>,
    /// Preferred plunge child direction.
    pub plunge_dir: branch::BranchDirection,
    /// Optional proved rational lower bound for the down child (`None` when unproved).
    pub(crate) down_proved_lower: Option<&'a number::Rational>,
    /// Optional proved rational lower bound for the up child (`None` when unproved).
    pub(crate) up_proved_lower: Option<&'a number::Rational>,
}

impl<'a> SpawnContext<'a> {
    /// Attaches a full-precision [`pseudocost::SteeringTable`] for child bound estimation.
    #[must_use]
    pub const fn with_steering(mut self, steering: Option<&'a pseudocost::SteeringTable>) -> Self {
        self.steering = steering;
        self
    }
}

/// Derives two child [`store::StoredNode`] instances (`plunge_child`, `other_child`) from a
/// selected [`branch::BranchStep`], inheriting conservative lower bounds and accumulating
/// parent domain deltas alongside warm-start basis state.
#[must_use]
pub fn spawn_branch_children(
    parent: &store::StoredNode,
    step: &branch::BranchStep,
    ctx: SpawnContext<'_>,
    parent_basis: Option<&basis::BasisState>,
    allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> [store::StoredNode; 2] {
    let down_child = build_child(
        parent,
        &step.down,
        step.selected_col,
        &ctx,
        parent_basis,
        allocator,
        clock,
    );
    let up_child = build_child(
        parent,
        &step.up,
        step.selected_col,
        &ctx,
        parent_basis,
        allocator,
        clock,
    );

    match ctx.plunge_dir {
        branch::BranchDirection::Down => [down_child, up_child],
        branch::BranchDirection::Up => [up_child, down_child],
    }
}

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
    let ctx = SpawnContext {
        candidate: None,
        parent_lower: req.parent_lower,
        parent_lp_obj: None,
        pseudocosts: None,
        steering: None,
        plunge_dir: branch::BranchDirection::Down,
        down_proved_lower: None,
        up_proved_lower: None,
    };
    let d = build_child(
        parent,
        &down_step,
        col_id,
        &ctx,
        parent_basis,
        allocator,
        clock,
    );
    let u = build_child(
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

/// Parameter bundle for [`tie_branch_children`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct TieBranchRequest<'a> {
    /// Canonical working problem defining tie-break coordinates.
    pub prob: &'a problem::Problem,
    /// Active domain trail.
    pub trail: &'a trail::BranchTrail,
    /// Conservative parent verified lower bound.
    pub parent_lower: Option<&'a number::Rational>,
    /// Active level lexicographic order position.
    pub position: objective::Position,
    /// Active verified incumbent objective bound.
    pub incumbent_bound: Option<&'a number::Rational>,
}

/// Checks whether unfixed integer columns participating in `prob.tie()` remain open at an integral
/// relaxation optimum that does not dominate equal-objective points, spawning tie-splitting children.
#[must_use]
pub fn tie_branch_children(
    req: TieBranchRequest<'_>,
    parent: &store::StoredNode,
    parent_basis: Option<&basis::BasisState>,
    allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> Option<Vec<store::StoredNode>> {
    if req.prob.tie().entries().is_empty() && req.position == objective::Position::Last {
        return None;
    }
    if eval::is_bound_dominated(
        req.prob,
        req.position,
        req.parent_lower,
        req.incumbent_bound,
    ) {
        return None;
    }

    let mut scanned = 0_u64;
    for entry in req.prob.tie().entries() {
        scanned = scanned.saturating_add(1);
        let col_id = entry.column();
        let Some(col_def) = req.prob.columns().get(col_id) else {
            continue;
        };
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(cbox) = req.trail.box_of(col_id) else {
            continue;
        };
        let (Some(lo), Some(hi)) = (cbox.lower.finite(), cbox.upper.finite()) else {
            continue;
        };
        if lo >= hi {
            continue;
        }
        let mid = lo + (hi - lo) / 2;
        let next = mid.saturating_add(1).min(hi);
        let down_step = branch::ChildBranchSpec {
            direction: branch::BranchDirection::Down,
            branching_change: branch::DomainBoundChange::new(col_id, domain::Side::Upper, mid),
            extra_fixings: Vec::new(),
            dual_bound_estimate: req
                .parent_lower
                .cloned()
                .unwrap_or_else(number::Rational::zero),
            child_node_id: None,
        };
        let up_step = branch::ChildBranchSpec {
            direction: branch::BranchDirection::Up,
            branching_change: branch::DomainBoundChange::new(col_id, domain::Side::Lower, next),
            extra_fixings: Vec::new(),
            dual_bound_estimate: req
                .parent_lower
                .cloned()
                .unwrap_or_else(number::Rational::zero),
            child_node_id: None,
        };
        let ctx = SpawnContext {
            candidate: None,
            parent_lower: req.parent_lower,
            parent_lp_obj: None,
            pseudocosts: None,
            steering: None,
            plunge_dir: branch::BranchDirection::Up,
            down_proved_lower: None,
            up_proved_lower: None,
        };
        let u = build_child(
            parent,
            &up_step,
            col_id,
            &ctx,
            parent_basis,
            allocator,
            clock,
        );
        let d = build_child(
            parent,
            &down_step,
            col_id,
            &ctx,
            parent_basis,
            allocator,
            clock,
        );
        clock.record(clock::CounterFamily::Scan, scanned);

        return Some(vec![u, d]);
    }
    // Tie entries visited while looking for an open integer coordinate.
    clock.record(clock::CounterFamily::Scan, scanned);

    None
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

/// Computes preferred plunge direction given candidate and pseudocost entry.
#[must_use]
pub fn choose_plunge_direction(
    cand: Option<&branch::BranchCandidate>,
    table: &branch::PseudocostTable,
) -> branch::BranchDirection {
    choose_plunge_direction_with_steering(cand, table, None)
}

/// Computes preferred plunge direction using full-precision [`pseudocost::SteeringTable`] records
/// ahead of quantized [`branch::PseudocostTable`] entries when available.
#[must_use]
pub(crate) fn choose_plunge_direction_with_steering(
    cand: Option<&branch::BranchCandidate>,
    table: &branch::PseudocostTable,
    steering: Option<&pseudocost::SteeringTable>,
) -> branch::BranchDirection {
    let Some(c) = cand else {
        return branch::BranchDirection::Down;
    };
    if steering.is_none() {
        return pseudocost::preferred_direction(c, table.entry(c.col));
    }
    let down_step = pseudocost::fractional_step(c.lp_value, branch::BranchDirection::Down);
    let up_step = pseudocost::fractional_step(c.lp_value, branch::BranchDirection::Up);
    let d_cost = pseudocost::estimate(
        table,
        steering,
        c.col,
        branch::BranchDirection::Down,
        down_step,
    );
    let u_cost = pseudocost::estimate(table, steering, c.col, branch::BranchDirection::Up, up_step);
    match d_cost.total_cmp(&u_cost) {
        std::cmp::Ordering::Less => branch::BranchDirection::Down,
        std::cmp::Ordering::Greater => branch::BranchDirection::Up,
        std::cmp::Ordering::Equal => {
            if down_step <= up_step {
                branch::BranchDirection::Down
            } else {
                branch::BranchDirection::Up
            }
        }
    }
}

fn build_child(
    parent: &store::StoredNode,
    arm: &branch::ChildBranchSpec,
    selected_col: column::Id,
    ctx: &SpawnContext<'_>,
    parent_basis: Option<&basis::BasisState>,
    allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> store::StoredNode {
    let child_id = arm.child_node_id.unwrap_or_else(|| allocator.next_id());
    let child_depth = parent.tree.depth.saturating_add(1);
    let mut deltas = parent.payload.deltas.clone();

    for f in &arm.extra_fixings {
        deltas.push(
            trail::PendingBoundDelta::new(f.col, f.side, f.bound, trail::BoxOrigin::Exact)
                .with_depth(parent.tree.depth),
        );
    }
    deltas.push(
        trail::PendingBoundDelta::new(
            arm.branching_change.col,
            arm.branching_change.side,
            arm.branching_change.bound,
            trail::BoxOrigin::Exact,
        )
        .with_depth(child_depth),
    );
    // One fixed node-creation charge plus one op per pending delta copied or appended, so
    // deep children (long inherited delta lists) pay for the clone they actually perform.
    clock.record(
        clock::CounterFamily::Node,
        SPAWN_NODE_OP_WEIGHT.saturating_add(u64::try_from(deltas.len()).unwrap_or(u64::MAX)),
    );

    // Lower bound is strictly conservative: keep parent's proved lower bound unless arm proved tighter.
    let proved_arm = match arm.direction {
        branch::BranchDirection::Down => ctx.down_proved_lower,
        branch::BranchDirection::Up => ctx.up_proved_lower,
    };
    let explicit_arm = proved_arm
        .or_else(|| (!arm.dual_bound_estimate.is_zero()).then_some(&arm.dual_bound_estimate));
    let conservative_lower = match (ctx.parent_lower, explicit_arm) {
        (Some(p_lb), None) => Some(p_lb.clone()),
        (Some(p_lb), Some(a_lb)) => Some(p_lb.max(a_lb).clone()),
        (None, None) => None,
        (None, Some(a_lb)) => Some(a_lb.clone()),
    };

    let estimate = if let Some(a_lb) = explicit_arm {
        match &conservative_lower {
            Some(lb) => a_lb.clone().max(lb.clone()),
            None => a_lb.clone(),
        }
    } else if let Some(ps_est) = pseudocost_child_estimate(ctx, arm) {
        match &conservative_lower {
            Some(lb) => ps_est.max(lb.clone()),
            None => ps_est,
        }
    } else {
        conservative_lower
            .clone()
            .unwrap_or_else(number::Rational::zero)
    };

    store::StoredNode::new(
        child_id,
        store::NodeTreeMeta {
            depth: child_depth,
            generation: parent.tree.generation,
            lineage: parent.tree.lineage.child(child_id),
            parent: Some(parent.id),
            last_branch_col: Some(selected_col),
        },
        store::NodeBoundMeta {
            lower: conservative_lower,
            estimate,
            parent_lp_obj: ctx.parent_lp_obj,
        },
        deltas,
    )
    .with_basis(parent_basis.cloned())
}

fn pseudocost_child_estimate(
    ctx: &SpawnContext<'_>,
    arm: &branch::ChildBranchSpec,
) -> Option<number::Rational> {
    let parent_obj = ctx.parent_lp_obj.filter(|v| v.is_finite())?;
    let cand = ctx.candidate?;
    let step = pseudocost::fractional_step(cand.lp_value, arm.direction);
    let gain = match (ctx.pseudocosts, ctx.steering) {
        (Some(table), steering) => {
            let has_obs = steering.is_some_and(|st| {
                st.side_mean(cand.col, arm.direction)
                    .is_some_and(|(_, cnt)| cnt > 0)
                    || st.global_mean(arm.direction).is_some()
            }) || table.entry(cand.col).is_some_and(|e| match arm.direction {
                branch::BranchDirection::Down => e.down_obs > 0,
                branch::BranchDirection::Up => e.up_obs > 0,
            }) || match arm.direction {
                branch::BranchDirection::Down => table.global_down_mean_ppm().is_some(),
                branch::BranchDirection::Up => table.global_up_mean_ppm().is_some(),
            };
            if has_obs {
                pseudocost::estimate(table, steering, cand.col, arm.direction, step)
            } else {
                0.0
            }
        }
        (None, Some(steering)) => {
            let per_unit = steering
                .side_mean(cand.col, arm.direction)
                .filter(|&(_, cnt)| cnt > 0)
                .or_else(|| steering.global_mean(arm.direction))
                .map_or(0.0, |(m, _)| m);
            (per_unit * step).max(0.0)
        }
        (None, None) => 0.0,
    };

    rational_from_approx(parent_obj + gain)
}

fn rational_from_approx(value: f64) -> Option<number::Rational> {
    if !value.is_finite() {
        return None;
    }
    const SCALE: f64 = 1_000_000.0;
    let scaled = (value * SCALE).round();
    if scaled.is_finite() && scaled.abs() < (i64::MAX as f64) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "scaled is finite and strictly within signed i64 range"
        )]
        let numer = i128::from(scaled as i64);

        return number::Rational::new(numer, 1_000_000).ok();
    }
    let whole = value.round();
    if whole.is_finite() && whole.abs() < (i64::MAX as f64) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "whole is finite and strictly within signed i64 range"
        )]
        let numer = i128::from(whole as i64);

        return Some(number::Rational::from(numer));
    }

    None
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
    let rat = BigRational::from_float(approx)?;
    let num = number::Rational::from_big(rat);
    let rounded = match dir {
        RoundDir::Floor => num.floor_bigint(),
        RoundDir::Ceil => num.ceil_bigint(),
    };
    let clamped = rounded.clamp(BigInt::from(lo), BigInt::from(hi));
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
        .then(|| BigRational::from_float(approx))
        .flatten()
    else {
        return true;
    };
    let limit = BigRational::from_integer(BigInt::from(domain::BOUND_LIMIT));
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
        /// Fallback branching step summary.
        step: Box<branch::BranchStep>,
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
    if eval::is_bound_dominated(
        &req.ctx.problems.problem,
        req.ctx.objective.position,
        partial_lb.as_ref(),
        req.incumbent_bound,
    ) {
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
        let step = fallback_branch_step(&children, partial_lb);
        return UnsolvedContinuation::Branched {
            step: Box::new(step),
            children,
        };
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

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::column;
    use milp_core::space::node as space_node;
    use milp_exact::number;

    use crate::branch::{self, spawn, store};

    #[test]
    fn spawn_preserves_conservative_lower_bound_and_accumulates_deltas() {
        let root_id = space_node::NodeId::new(0, 0);
        let root = store::StoredNode::new(
            root_id,
            store::NodeTreeMeta {
                depth: 0,
                generation: 1,
                lineage: space_node::Lineage::root(root_id),
                parent: None,
                last_branch_col: None,
            },
            store::NodeBoundMeta {
                lower: Some(number::Rational::from(12_i128)),
                estimate: number::Rational::from(12_i128),
                parent_lp_obj: Some(12.0),
            },
            Vec::new(),
        );

        let col = column::Id::new(3);
        let step = branch::BranchStep {
            selected_col: col,
            score_ppm: 1000,
            score_origin: branch::BranchScoreOrigin::PseudocostEstimate,
            down: branch::ChildBranchSpec {
                direction: branch::BranchDirection::Down,
                branching_change: branch::DomainBoundChange::new(col, domain::Side::Upper, 0),
                extra_fixings: Vec::new(),
                dual_bound_estimate: number::Rational::from(15_i128),
                child_node_id: None,
            },
            up: branch::ChildBranchSpec {
                direction: branch::BranchDirection::Up,
                branching_change: branch::DomainBoundChange::new(col, domain::Side::Lower, 1),
                extra_fixings: Vec::new(),
                dual_bound_estimate: number::Rational::from(0_i128),
                child_node_id: None,
            },
        };

        let mut alloc = store::NodeAllocator::new(1, 1);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let [first, second] = spawn::spawn_branch_children(
            &root,
            &step,
            spawn::SpawnContext {
                candidate: None,
                parent_lower: root.bound.lower.as_ref(),
                parent_lp_obj: Some(12.0),
                pseudocosts: None,
                steering: None,
                plunge_dir: branch::BranchDirection::Up,
                down_proved_lower: None,
                up_proved_lower: None,
            },
            None,
            &mut alloc,
            &mut clk,
        );

        assert_eq!(first.tree.depth, 1);
        assert_eq!(first.payload.deltas.len(), 1);
        assert_eq!(first.bound.lower, Some(number::Rational::from(12_i128)));
        assert_eq!(second.bound.lower, Some(number::Rational::from(15_i128)));
        assert_eq!(first.tree.parent, Some(root_id));
    }

    #[test]
    fn spawn_uses_pseudocost_estimates_when_arm_bound_is_zero_and_clamps_to_lower() {
        use milp_core::problem::metadata;

        let root_id = space_node::NodeId::new(0, 0);
        let root = store::StoredNode::new(
            root_id,
            store::NodeTreeMeta {
                depth: 0,
                generation: 1,
                lineage: space_node::Lineage::root(root_id),
                parent: None,
                last_branch_col: None,
            },
            store::NodeBoundMeta {
                lower: Some(number::Rational::from(12_i128)),
                estimate: number::Rational::from(12_i128),
                parent_lp_obj: Some(12.0),
            },
            Vec::new(),
        );

        let col = column::Id::new(2);
        let cand = branch::BranchCandidate {
            col,
            lp_value: 0.25,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let mut ptable = branch::PseudocostTable::new(7);
        let scoring = milp_model::policy::BranchScoringPolicy::default();
        // Down step = 0.25, unit gain 4.0 -> +1.0 (est = 13.0 > lower 12).
        // Up step = 0.75, unit gain 2.0 -> +1.5 (est = 13.5).
        ptable.record_observation(col, branch::BranchDirection::Down, 4_000_000, 10, scoring);
        ptable.record_observation(col, branch::BranchDirection::Up, 2_000_000, 10, scoring);

        let step = branch::BranchStep {
            selected_col: col,
            score_ppm: 1_000,
            score_origin: branch::BranchScoreOrigin::PseudocostEstimate,
            down: branch::ChildBranchSpec {
                direction: branch::BranchDirection::Down,
                branching_change: branch::DomainBoundChange::new(col, domain::Side::Upper, 0),
                extra_fixings: Vec::new(),
                dual_bound_estimate: number::Rational::zero(),
                child_node_id: None,
            },
            up: branch::ChildBranchSpec {
                direction: branch::BranchDirection::Up,
                branching_change: branch::DomainBoundChange::new(col, domain::Side::Lower, 1),
                extra_fixings: Vec::new(),
                dual_bound_estimate: number::Rational::zero(),
                child_node_id: None,
            },
        };

        let mut alloc = store::NodeAllocator::new(1, 1);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let [down, up] = spawn::spawn_branch_children(
            &root,
            &step,
            spawn::SpawnContext {
                candidate: Some(&cand),
                parent_lower: root.bound.lower.as_ref(),
                parent_lp_obj: Some(12.0),
                pseudocosts: Some(&ptable),
                steering: None,
                plunge_dir: branch::BranchDirection::Down,
                down_proved_lower: None,
                up_proved_lower: None,
            },
            None,
            &mut alloc,
            &mut clk,
        );

        assert_eq!(down.bound.lower, Some(number::Rational::from(12_i128)));
        assert_eq!(up.bound.lower, Some(number::Rational::from(12_i128)));
        assert_eq!(down.bound.estimate, number::Rational::from(13_i128));
        assert_eq!(up.bound.estimate, number::Rational::new(27, 2).unwrap());

        // When parent_lower exceeds LP obj + pseudocost, estimate stays clamped >= conservative_lower.
        let higher_lb = number::Rational::from(15_i128);
        let [clamped_down, _] = spawn::spawn_branch_children(
            &root,
            &step,
            spawn::SpawnContext {
                candidate: Some(&cand),
                parent_lower: Some(&higher_lb),
                parent_lp_obj: Some(12.0),
                pseudocosts: Some(&ptable),
                steering: None,
                plunge_dir: branch::BranchDirection::Down,
                down_proved_lower: None,
                up_proved_lower: None,
            },
            None,
            &mut alloc,
            &mut clk,
        );
        assert_eq!(clamped_down.bound.estimate, higher_lb);

        // Unobserved column falls back to global directional pseudocost priors.
        let unseen_col = column::Id::new(5);
        let unseen_cand = branch::BranchCandidate {
            col: unseen_col,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let unseen_step = branch::BranchStep {
            selected_col: unseen_col,
            score_ppm: 1_000,
            score_origin: branch::BranchScoreOrigin::PseudocostEstimate,
            down: branch::ChildBranchSpec {
                direction: branch::BranchDirection::Down,
                branching_change: branch::DomainBoundChange::new(
                    unseen_col,
                    domain::Side::Upper,
                    0,
                ),
                extra_fixings: Vec::new(),
                dual_bound_estimate: number::Rational::zero(),
                child_node_id: None,
            },
            up: branch::ChildBranchSpec {
                direction: branch::BranchDirection::Up,
                branching_change: branch::DomainBoundChange::new(
                    unseen_col,
                    domain::Side::Lower,
                    1,
                ),
                extra_fixings: Vec::new(),
                dual_bound_estimate: number::Rational::zero(),
                child_node_id: None,
            },
        };
        let [unseen_down, unseen_up] = spawn::spawn_branch_children(
            &root,
            &unseen_step,
            spawn::SpawnContext {
                candidate: Some(&unseen_cand),
                parent_lower: root.bound.lower.as_ref(),
                parent_lp_obj: Some(12.0),
                pseudocosts: Some(&ptable),
                steering: None,
                plunge_dir: branch::BranchDirection::Down,
                down_proved_lower: None,
                up_proved_lower: None,
            },
            None,
            &mut alloc,
            &mut clk,
        );
        // Global means are down=4.0 (*0.5 = +2.0 -> 14) and up=2.0 (*0.5 = +1.0 -> 13).
        assert_eq!(unseen_down.bound.estimate, number::Rational::from(14_i128));
        assert_eq!(unseen_up.bound.estimate, number::Rational::from(13_i128));

        // Full-precision SteeringTable overrides quantized PseudocostTable for both plunge direction
        // and child dual-bound estimates.
        use crate::branch::pseudocost;
        let mut steering = pseudocost::SteeringTable::new();
        steering.observe_per_unit(col, branch::BranchDirection::Down, 10.0);
        steering.observe_per_unit(col, branch::BranchDirection::Up, 2.0);
        let cand_half = branch::BranchCandidate {
            lp_value: 0.5,
            ..cand
        };
        assert_eq!(
            spawn::choose_plunge_direction_with_steering(
                Some(&cand_half),
                &ptable,
                Some(&steering)
            ),
            branch::BranchDirection::Up
        );
        let [s_up, s_down] = spawn::spawn_branch_children(
            &root,
            &step,
            spawn::SpawnContext {
                candidate: Some(&cand_half),
                parent_lower: root.bound.lower.as_ref(),
                parent_lp_obj: Some(12.0),
                pseudocosts: Some(&ptable),
                steering: Some(&steering),
                plunge_dir: branch::BranchDirection::Up,
                down_proved_lower: None,
                up_proved_lower: None,
            },
            None,
            &mut alloc,
            &mut clk,
        );
        assert_eq!(s_up.bound.estimate, number::Rational::from(13_i128));
        assert_eq!(s_down.bound.estimate, number::Rational::from(17_i128));

        // Genuine proved 0 child lower bound on a negative-objective parent (-5) must not be
        // discarded as unproved, whereas an unproved None bound inherits parent_lower (-5).
        let neg_root_id = space_node::NodeId::new(0, 99);
        let neg_parent_lb = number::Rational::from(-5_i128);
        let neg_root = store::StoredNode::new(
            neg_root_id,
            store::NodeTreeMeta {
                depth: 0,
                generation: 1,
                lineage: space_node::Lineage::root(neg_root_id),
                parent: None,
                last_branch_col: None,
            },
            store::NodeBoundMeta {
                lower: Some(neg_parent_lb.clone()),
                estimate: neg_parent_lb.clone(),
                parent_lp_obj: Some(-5.0),
            },
            Vec::new(),
        );
        let zero_lb = number::Rational::zero();
        let [neg_down, neg_up] = spawn::spawn_branch_children(
            &neg_root,
            &step,
            spawn::SpawnContext {
                candidate: Some(&cand),
                parent_lower: Some(&neg_parent_lb),
                parent_lp_obj: Some(-5.0),
                pseudocosts: Some(&ptable),
                steering: None,
                plunge_dir: branch::BranchDirection::Down,
                down_proved_lower: Some(&zero_lb),
                up_proved_lower: None,
            },
            None,
            &mut alloc,
            &mut clk,
        );
        assert_eq!(neg_down.bound.lower, Some(zero_lb.clone()));
        assert_eq!(neg_down.bound.estimate, zero_lb);
        assert_eq!(neg_up.bound.lower, Some(neg_parent_lb));
    }
}
