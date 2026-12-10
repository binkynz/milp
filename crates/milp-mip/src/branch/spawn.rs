//! Child node construction from branching steps, tie-order integer splitting, and
//! deterministic midpoint fallback branching when LP relaxations stop short of optimality.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, objective};
use milp_exact::number;

use crate::branch::{self, eval, probe, pseudocost, state, store, trail};
use crate::lp_bridge::{basis, session};
use crate::policy;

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
    /// Preferred plunge child direction.
    pub plunge_dir: branch::BranchDirection,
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
    );
    let up_child = build_child(
        parent,
        &step.up,
        step.selected_col,
        &ctx,
        parent_basis,
        allocator,
    );
    clock.record(
        clock::CounterFamily::Node,
        SPAWN_NODE_OP_WEIGHT.saturating_mul(2),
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
    for (col_id, _) in req.prob.columns().iter() {
        if let Some(children) =
            split_column_children(col_id, req, parent, parent_basis, allocator, clock)
        {
            return Some(children);
        }
    }

    None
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
    let (lo, hi) = match (cbox.lower.finite(), cbox.upper.finite()) {
        (Some(l), Some(h)) if l < h => (l, h),
        _ => return None,
    };
    let approx = req
        .primals_approx
        .and_then(|p| p.get(col_id.slot()).copied())
        .filter(|v| v.is_finite())
        .unwrap_or(f64::NAN);
    let (floor_val, ceil_val) = split_unfixed_interval(approx, lo, hi);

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
        plunge_dir: branch::BranchDirection::Down,
    };
    let d = build_child(parent, &down_step, col_id, &ctx, parent_basis, allocator);
    let u = build_child(parent, &up_step, col_id, &ctx, parent_basis, allocator);
    clock.record(
        clock::CounterFamily::Node,
        SPAWN_NODE_OP_WEIGHT.saturating_mul(2),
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

    for entry in req.prob.tie().entries() {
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
            plunge_dir: branch::BranchDirection::Up,
        };
        let u = build_child(parent, &up_step, col_id, &ctx, parent_basis, allocator);
        let d = build_child(parent, &down_step, col_id, &ctx, parent_basis, allocator);
        clock.record(
            clock::CounterFamily::Node,
            SPAWN_NODE_OP_WEIGHT.saturating_mul(2),
        );

        return Some(vec![u, d]);
    }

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
    match cand {
        Some(c) => pseudocost::preferred_direction(c, table.entry(c.col)),
        None => branch::BranchDirection::Down,
    }
}

fn build_child(
    parent: &store::StoredNode,
    arm: &branch::ChildBranchSpec,
    selected_col: column::Id,
    ctx: &SpawnContext<'_>,
    parent_basis: Option<&basis::BasisState>,
    allocator: &mut store::NodeAllocator,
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

    // Lower bound is strictly conservative: keep parent's proved lower bound unless arm proved tighter.
    let conservative_lower = match (ctx.parent_lower, arm.dual_bound_estimate.is_zero()) {
        (Some(p_lb), true) => Some(p_lb.clone()),
        (Some(p_lb), false) => Some(p_lb.max(&arm.dual_bound_estimate).clone()),
        (None, true) => None,
        (None, false) => Some(arm.dual_bound_estimate.clone()),
    };

    let estimate = if arm.dual_bound_estimate.is_zero() {
        conservative_lower
            .clone()
            .unwrap_or_else(number::Rational::zero)
    } else {
        arm.dual_bound_estimate.clone()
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

fn split_unfixed_interval(approx: f64, lo: i64, hi: i64) -> (i64, i64) {
    if hi - lo <= 1 {
        return (lo, hi);
    }
    if !approx.is_finite() {
        let mid = lo + (hi - lo) / 2;
        return (mid, mid.saturating_add(1).min(hi));
    }
    probe::split_bounds_around_lp(approx, lo, hi)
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

    let parent_basis = lp.capture_basis(policy::Switch::On);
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
                plunge_dir: branch::BranchDirection::Up,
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
}
