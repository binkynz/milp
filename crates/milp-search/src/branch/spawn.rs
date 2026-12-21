//! Child node construction from branching steps, tie-order integer splitting, and
//! deterministic midpoint fallback branching when LP relaxations stop short of optimality.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, objective};
use milp_exact::number;
use milp_model::lp_bridge::basis;

use crate::branch::{self, eval, pseudocost, store, trail};

mod fallback;

pub use self::fallback::{
    FallbackBranchRequest, UnsolvedContinuation, UnsolvedRequest, fallback_branch_children,
    fallback_branch_step, resolve_unsolved_continuation, split_column_children,
};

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
    #[expect(dead_code, reason = "retained spawn context builder")]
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

/// Computes preferred plunge direction given candidate and pseudocost entry.
#[expect(dead_code, reason = "retained plunge direction helper")]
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

pub(super) fn build_child(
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
