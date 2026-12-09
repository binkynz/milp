//! Branching choice tightening and child node record construction.

use std::borrow::Cow;
use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::{basis, propagation};

use crate::metrics;
use crate::node::{self, branch, branch_select, pseudocost, state, store, trail, worker};

/// Parent context passed to [`spawn_from_choice`].
#[non_exhaustive]
pub struct SpawnParent<'a> {
    /// Parent search-tree node record.
    pub parent: &'a store::NodeRecord,
    /// Exact dual lower bound valid for spawned children (`None` represents `-inf`).
    pub node_lb: Option<number::Rational>,
    /// Parent LP relaxation floating-point objective for pseudocost estimation.
    pub parent_obj: f64,
    /// Saved parent LP basis snapshot for child warm-starting.
    pub parent_basis: basis::BasisSnapshot,
}

impl<'a> SpawnParent<'a> {
    /// Creates a [`SpawnParent`] context from parent search-tree state.
    #[must_use]
    pub const fn new(
        parent: &'a store::NodeRecord,
        node_lb: Option<number::Rational>,
        parent_obj: f64,
        parent_basis: basis::BasisSnapshot,
    ) -> Self {
        Self {
            parent,
            node_lb,
            parent_obj,
            parent_basis,
        }
    }
}

/// Tightens child exact lower bounds from strong branching onto the level objective offset and
/// integer grid step.
#[must_use]
pub fn tighten_branch_choice(
    cutoff: &state::LevelCutoffConfig,
    choice: Option<branch::BranchChoice>,
) -> Option<branch::BranchChoice> {
    match choice {
        Some(branch::BranchChoice::Branch {
            candidate,
            down_bound,
            up_bound,
        }) => Some(branch::BranchChoice::Branch {
            candidate,
            down_bound: down_bound.map(|b| cutoff.bound_from_safe(&b)),
            up_bound: up_bound.map(|b| cutoff.bound_from_safe(&b)),
        }),
        other => other,
    }
}

/// Converts a [`branch::BranchChoice`] into child [`store::NodeRecord`]s, updating `worker` metrics.
pub fn spawn_from_choice(
    choice: Option<branch::BranchChoice>,
    parent_ctx: SpawnParent<'_>,
    pseudocosts: &pseudocost::PseudocostTable,
    worker: &mut worker::WorkerState,
    spawned: &mut Vec<store::NodeRecord>,
) {
    let SpawnParent {
        parent,
        node_lb,
        parent_obj,
        parent_basis,
    } = parent_ctx;
    match choice {
        None | Some(branch::BranchChoice::Prune) => {
            worker.pending.metrics.tree.pruned =
                worker.pending.metrics.tree.pruned.saturating_add(1);
        }
        Some(branch::BranchChoice::Fix(fixes)) => {
            let next_depth = parent.tree.depth.saturating_add(1);
            let mut deltas = parent.payload.deltas.clone();
            for f in fixes {
                deltas.push(
                    store::NodeBoundDelta::new(f.column, f.side, f.value).with_depth(next_depth),
                );
            }
            let child_id = worker.runtime.node_allocator.next_id();
            let child_lineage = parent
                .tree
                .lineage
                .child(child_id.to_space_node_id(u32::from(parent.tree.generation)));
            let child = store::NodeRecord::new(
                child_id,
                node_lb,
                parent_obj,
                next_depth,
                parent.tree.generation,
                child_lineage,
                deltas,
            )
            .with_basis(Some(parent_basis));
            worker.pending.metrics.tree.branched =
                worker.pending.metrics.tree.branched.saturating_add(1);
            spawned.push(child);
        }
        Some(branch::BranchChoice::Branch {
            candidate,
            down_bound,
            up_bound,
        }) => {
            let next_depth = parent.tree.depth.saturating_add(1);
            let mut down_deltas = parent.payload.deltas.clone();
            down_deltas.push(
                store::NodeBoundDelta::new(candidate.column, domain::Side::Upper, candidate.below)
                    .with_depth(next_depth),
            );
            let down_id = worker.runtime.node_allocator.next_id();
            let down_lineage = parent
                .tree
                .lineage
                .child(down_id.to_space_node_id(u32::from(parent.tree.generation)));
            let est_down = parent_obj
                + pseudocosts.estimate(
                    candidate.column,
                    pseudocost::BranchDirection::Down,
                    candidate.dist_down,
                );
            spawned.push(
                store::NodeRecord::new(
                    down_id,
                    down_bound.max(node_lb.clone()),
                    est_down,
                    next_depth,
                    parent.tree.generation,
                    down_lineage,
                    down_deltas,
                )
                .with_basis(Some(parent_basis.clone())),
            );

            if let Some(up_val) = candidate.below.checked_add(1) {
                let mut up_deltas = parent.payload.deltas.clone();
                up_deltas.push(
                    store::NodeBoundDelta::new(candidate.column, domain::Side::Lower, up_val)
                        .with_depth(next_depth),
                );
                let up_id = worker.runtime.node_allocator.next_id();
                let up_lineage = parent
                    .tree
                    .lineage
                    .child(up_id.to_space_node_id(u32::from(parent.tree.generation)));
                let est_up = parent_obj
                    + pseudocosts.estimate(
                        candidate.column,
                        pseudocost::BranchDirection::Up,
                        candidate.dist_up,
                    );
                spawned.push(
                    store::NodeRecord::new(
                        up_id,
                        up_bound.max(node_lb),
                        est_up,
                        next_depth,
                        parent.tree.generation,
                        up_lineage,
                        up_deltas,
                    )
                    .with_basis(Some(parent_basis)),
                );
            }
            worker.pending.metrics.tree.branched =
                worker.pending.metrics.tree.branched.saturating_add(1);
        }
    }
}

/// Input parameters for [`branch_fractional_inline`].
pub(crate) struct InlineBranchInput<'a> {
    pub spec: &'a node::NodeRunSpec<'a>,
    pub node: &'a store::NodeRecord,
    pub frac: node::FractionalNodeState,
    pub pseudocosts: &'a pseudocost::PseudocostTable,
    pub budget: branch::BranchBudget,
    pub ordered: Option<&'a [(branch::BranchCandidate, f64)]>,
    pub cancel: Option<&'a AtomicBool>,
}

/// Runs sequential reliability/strong branching and spawns child nodes for a fractional node.
pub(crate) fn branch_fractional_inline(
    input: InlineBranchInput<'_>,
    worker: &mut worker::WorkerState,
) -> (Vec<store::NodeRecord>, Option<branch::BranchCandidate>) {
    let InlineBranchInput {
        spec,
        node,
        frac,
        pseudocosts,
        budget,
        ordered,
        cancel,
    } = input;
    let sb_before = worker.runtime.clock.spent_raw();
    let certified = spec.cfg.runtime.certified.is_on();
    if !certified
        && let Some(lp_cutoff) = frac.lp.lp_cutoff
        && lp_cutoff < i64::MAX
        && worker.propagate_objective_cutoff(spec.ctx, spec.cfg, lp_cutoff, node.tree.depth)
            == propagation::activity::PropagationVerdict::Empty
    {
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        worker.pending.metrics.tree.pruned = worker.pending.metrics.tree.pruned.saturating_add(1);
        return (Vec::new(), None);
    }

    let max_clause_len = (!certified
        && spec.cfg.search.conflict.switches.clauses.is_on()
        && spec.cfg.search.conflict.switches.proofs.is_on())
    .then(|| {
        usize::try_from(spec.cfg.search.conflict.limits.max_learned_clause_len.get())
            .unwrap_or(0)
            .min(usize::try_from(spec.cfg.search.conflict.limits.max_width.get()).unwrap_or(0))
    })
    .filter(|&len| len > 0);
    let branch_req = branch::BranchRequest::new(
        &spec.cfg.search.branch,
        frac.lp.objective_approx,
        spec.ctx.objective.active_level,
        &node.tree.lineage,
        budget,
    )
    .with_parent_basis(Some(&frac.parent_basis))
    .with_cutoff_and_cancel(frac.lp.lp_cutoff, cancel)
    .with_max_learned_clause_len(max_clause_len)
    .with_trail(Some(&worker.relaxation.trail), node.tree.depth);
    let ordered: Cow<'_, [(branch::BranchCandidate, f64)]> = match ordered {
        Some(pre) => Cow::Borrowed(pre),
        None => Cow::Owned(worker.policies.branch_scheduler.order_candidates(
            &frac.candidates,
            pseudocosts,
            spec.cfg.search.branch.hybrid,
        )),
    };
    let (mut choice, pruned_cand, probes) =
        if ordered.len() > 1 && budget.lookahead > 0 && budget.max_probes > 0 {
            worker
                .policies
                .branch_scheduler
                .select_branch_ordered_into_delta(
                    &mut worker.relaxation.node_lp,
                    &ordered,
                    &branch_req,
                    pseudocosts,
                    branch_select::BranchLearningSink {
                        pseudocosts: &mut worker.pending.pseudocosts,
                        learned_clauses: Some(&mut worker.pending.learned_clauses),
                    },
                    &mut worker.runtime.clock,
                )
        } else {
            (
                ordered
                    .first()
                    .copied()
                    .map(|(cand, _)| branch::BranchChoice::Branch {
                        candidate: cand,
                        down_bound: None,
                        up_bound: None,
                    }),
                None,
                0_u64,
            )
        };
    if spec.cfg.runtime.certified.is_on()
        && let Some(branch::BranchChoice::Fix(ref fixes)) = choice
        && fixes.len() > 1
        && let Some(first_cand) = frac.candidates.first().copied()
    {
        choice = Some(branch::BranchChoice::Branch {
            candidate: first_cand,
            down_bound: None,
            up_bound: None,
        });
    }

    let sb_spent = worker.runtime.clock.spent_raw().saturating_sub(sb_before);
    worker
        .pending
        .metrics
        .record_phase(metrics::Phase::StrongBranching, sb_spent);
    worker.pending.metrics.tree.events.strong_probes = worker
        .pending
        .metrics
        .tree
        .events
        .strong_probes
        .saturating_add(probes);
    worker.pending.metrics.tree.processed = worker.pending.metrics.tree.processed.saturating_add(1);

    let choice = tighten_branch_choice(&spec.ctx.objective.cutoff_config, choice);
    let mut spawned = Vec::with_capacity(2);
    spawn_from_choice(
        choice,
        SpawnParent::new(
            node,
            frac.lp.node_lb,
            frac.lp.objective_approx,
            frac.parent_basis,
        ),
        pseudocosts,
        worker,
        &mut spawned,
    );

    (spawned, pruned_cand)
}

/// Branches on an unfixed integer variable participating in the final tie-breaking vector when
/// LP vertex integer values are integral but non-tie coordinates still have slack.
pub(crate) fn tie_branch_children(
    problem: &problem::MipProblem,
    trail: &trail::DomainTrail,
    node: &store::NodeRecord,
    node_lb: Option<&number::Rational>,
    cutoff_pos: level::Position,
    incumbent_bound: Option<&number::Rational>,
    allocator: &mut store::WorkerNodeAllocator,
) -> Option<Vec<store::NodeRecord>> {
    if cutoff_pos != level::Position::Last || problem.tie().entries().is_empty() {
        return None;
    }
    if let (Some(lb), Some(inc)) = (node_lb, incumbent_bound)
        && lb > inc
    {
        return None;
    }
    for entry in problem.tie().entries() {
        if entry.scale() == 0 {
            continue;
        }
        let col_id = entry.column();
        let Some(col_def) = problem.columns().get(col_id) else {
            continue;
        };
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(b) = trail.bounds(col_id) else {
            continue;
        };
        if b.is_fixed() {
            continue;
        }
        return Some(build_interval_branch_children(
            col_id, b, None, node, node_lb, allocator,
        ));
    }

    None
}

/// Falls back to interval branching on the first unfixed integer variable, splitting near
/// `primals_approx` when provided so wide domains isolate a rejected vertex quickly.
pub(crate) fn fallback_branch_children_around(
    problem: &problem::MipProblem,
    trail: &trail::DomainTrail,
    node: &store::NodeRecord,
    node_lb: Option<&number::Rational>,
    primals_approx: Option<&[f64]>,
    allocator: &mut store::WorkerNodeAllocator,
) -> Option<Vec<store::NodeRecord>> {
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(b) = trail.bounds(col_id) else {
            continue;
        };
        if b.is_fixed() {
            continue;
        }
        let target_split = primals_approx
            .and_then(|p| p.get(col_id.slot()).copied())
            .filter(|v| v.is_finite())
            .map(round_clamped_i64);
        return Some(build_interval_branch_children(
            col_id,
            b,
            target_split,
            node,
            node_lb,
            allocator,
        ));
    }

    None
}

/// Falls back to interval bisection on the first unfixed integer variable when no simplex
/// iterate or branching candidate is available.
pub(crate) fn fallback_branch_children(
    problem: &problem::MipProblem,
    trail: &trail::DomainTrail,
    node: &store::NodeRecord,
    node_lb: Option<&number::Rational>,
    allocator: &mut store::WorkerNodeAllocator,
) -> Option<Vec<store::NodeRecord>> {
    fallback_branch_children_around(problem, trail, node, node_lb, None, allocator)
}

/// Records canonical [`clock::NODE_BASE_OPS`], path delta ops, and child spawn ops once per processed
/// node step.
pub(crate) fn record_node_clock_ops(
    worker: &mut worker::WorkerState,
    node: &store::NodeRecord,
    spawned_len: usize,
) {
    let processed = worker.pending.metrics.tree.processed;
    if processed == 0 {
        return;
    }
    let path_ops = u64::try_from(node.payload.deltas.len())
        .unwrap_or(0)
        .saturating_mul(node::NODE_PATH_OP_WEIGHT);
    let child_ops = u64::try_from(spawned_len)
        .unwrap_or(0)
        .saturating_mul(node::NODE_SPAWN_OP_WEIGHT);
    worker.runtime.clock.record(
        clock::CounterFamily::Node,
        clock::NODE_BASE_OPS
            .saturating_mul(processed)
            .saturating_add(path_ops)
            .saturating_add(child_ops),
    );
}

fn build_interval_branch_children(
    col_id: column::Id,
    b: domain::Bounds,
    target_split: Option<i64>,
    node: &store::NodeRecord,
    node_lb: Option<&number::Rational>,
    allocator: &mut store::WorkerNodeAllocator,
) -> Vec<store::NodeRecord> {
    let below = match target_split {
        Some(v) => v.clamp(b.lower(), b.upper().saturating_sub(1)),
        None => {
            let sum = i128::from(b.lower()).saturating_add(i128::from(b.upper()));
            let mid_i128 = sum.div_euclid(2);
            i64::try_from(mid_i128)
                .unwrap_or(b.lower())
                .clamp(b.lower(), b.upper().saturating_sub(1))
        }
    };
    let next_depth = node.tree.depth.saturating_add(1);
    let mut children = Vec::with_capacity(2);

    let mut down_deltas = node.payload.deltas.clone();
    down_deltas.push(
        store::NodeBoundDelta::new(col_id, domain::Side::Upper, below).with_depth(next_depth),
    );
    let down_id = allocator.next_id();
    let down_lin = node
        .tree
        .lineage
        .child(down_id.to_space_node_id(u32::from(node.tree.generation)));
    children.push(store::NodeRecord::new(
        down_id,
        node_lb.cloned(),
        node.bound.estimate,
        next_depth,
        node.tree.generation,
        down_lin,
        down_deltas,
    ));

    if let Some(up_val) = below.checked_add(1) {
        let mut up_deltas = node.payload.deltas.clone();
        up_deltas.push(
            store::NodeBoundDelta::new(col_id, domain::Side::Lower, up_val).with_depth(next_depth),
        );
        let up_id = allocator.next_id();
        let up_lin = node
            .tree
            .lineage
            .child(up_id.to_space_node_id(u32::from(node.tree.generation)));
        children.push(store::NodeRecord::new(
            up_id,
            node_lb.cloned(),
            node.bound.estimate,
            next_depth,
            node.tree.generation,
            up_lin,
            up_deltas,
        ));
    }

    children
}

pub(crate) fn round_clamped_i64(val: f64) -> i64 {
    if !val.is_finite() {
        return 0;
    }
    val.round().to_i64().unwrap_or_else(|| {
        if val.is_sign_negative() {
            i64::MIN
        } else {
            i64::MAX
        }
    })
}
