//! Priority-index, memory-guard, plunging, and open-tree statistics backing [`super::FrontierQueue`].

use std::cmp::Reverse;
use std::collections::BTreeSet;

use milp_core::space::node as space_node;
use milp_exact::number;
use milp_model::kernel::{estimate, regime};

use super::{heap, selection};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExactBoundOrd(pub(super) Option<number::Rational>);

impl Ord for ExactBoundOrd {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (&self.0, &other.0) {
            (None, None) => std::cmp::Ordering::Equal,
            (None, Some(_)) => std::cmp::Ordering::Less,
            (Some(_), None) => std::cmp::Ordering::Greater,
            (Some(a), Some(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for ExactBoundOrd {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct LowerKey {
    pub(super) lower: ExactBoundOrd,
    pub(super) depth: Reverse<u32>,
    pub(super) est_bits: u64,
    pub(super) id: space_node::NodeId,
}

impl LowerKey {
    pub(super) fn of(node: &super::StoredNode) -> Self {
        Self {
            lower: ExactBoundOrd(node.bound.lower.clone()),
            depth: Reverse(node.tree.depth),
            est_bits: estimate_bits(node),
            id: node.id,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct EstimateKey {
    approx_bits: u64,
    depth: Reverse<u32>,
    lower: ExactBoundOrd,
    id: space_node::NodeId,
    seq: u64,
}

impl EstimateKey {
    pub(super) fn of(node: &super::StoredNode) -> Self {
        Self {
            approx_bits: estimate_bits(node),
            depth: Reverse(node.tree.depth),
            lower: ExactBoundOrd(node.bound.lower.clone()),
            id: node.id,
            seq: node.seq,
        }
    }
}

impl heap::OpenKey for EstimateKey {
    fn id(&self) -> space_node::NodeId {
        self.id
    }

    fn seq(&self) -> u64 {
        self.seq
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ProjectionKey {
    proj_bits: u64,
    depth: Reverse<u32>,
    lower: ExactBoundOrd,
    id: space_node::NodeId,
    seq: u64,
}

impl ProjectionKey {
    pub(super) fn of(node: &super::StoredNode, proj_bits: u64) -> Self {
        Self {
            proj_bits,
            depth: Reverse(node.tree.depth),
            lower: ExactBoundOrd(node.bound.lower.clone()),
            id: node.id,
            seq: node.seq,
        }
    }
}

impl heap::OpenKey for ProjectionKey {
    fn id(&self) -> space_node::NodeId {
        self.id
    }

    fn seq(&self) -> u64 {
        self.seq
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct DfsKey {
    neg_depth: u32,
    est_bits: u64,
    lower: ExactBoundOrd,
    neg_seq: u64,
    id: space_node::NodeId,
}

impl DfsKey {
    pub(super) fn of(node: &super::StoredNode) -> Self {
        Self {
            neg_depth: u32::MAX.saturating_sub(node.tree.depth),
            est_bits: estimate_bits(node),
            lower: ExactBoundOrd(node.bound.lower.clone()),
            neg_seq: u64::MAX.saturating_sub(node.seq),
            id: node.id,
        }
    }
}

impl heap::OpenKey for DfsKey {
    fn id(&self) -> space_node::NodeId {
        self.id
    }

    fn seq(&self) -> u64 {
        u64::MAX.saturating_sub(self.neg_seq)
    }
}

fn estimate_bits(node: &super::StoredNode) -> u64 {
    selection::ordered_f64_bits(node.bound.estimate.to_f64_lossy())
}

/// Active incumbent, gap context, and regime snapshot guiding frontier selection.
#[derive(Clone, Debug)]
pub(super) struct SelectionState {
    pub(super) incumbent_state: super::IncumbentState,
    pub(super) selection_ctx: super::SelectionContext,
    pub(super) regime: Option<regime::SearchRegime>,
}

impl Default for SelectionState {
    fn default() -> Self {
        Self {
            incumbent_state: super::IncumbentState::Absent,
            selection_ctx: super::SelectionContext::default(),
            regime: None,
        }
    }
}

/// Open nodes and their orders by lower bound, estimate, projection, and DFS. Only the lower
/// bounds are ever read past the first, so the others are heaps.
#[derive(Clone, Debug, Default)]
pub(super) struct FrontierIndices {
    pub(super) nodes: heap::OpenNodes,
    pub(super) by_lower: BTreeSet<LowerKey>,
    pub(super) by_estimate: heap::OpenHeap<EstimateKey>,
    pub(super) by_projection: heap::OpenHeap<ProjectionKey>,
    /// Kept only under memory pressure, the one time it is read.
    pub(super) by_dfs: heap::OpenHeap<DfsKey>,
}

impl FrontierIndices {
    /// Brings the heaps up to date with nodes removed since they were last read.
    pub(super) fn settle(&mut self) {
        self.by_estimate.settle(&self.nodes);
        self.by_projection.settle(&self.nodes);
        self.by_dfs.settle(&self.nodes);
    }
}

/// Hysteresis watermarks controlling temporary memory-pressure DFS plunging.
#[derive(Clone, Copy, Debug)]
pub(super) struct MemoryDfsGuard {
    pub(super) active: bool,
    pub(super) switch_limit: usize,
    pub(super) resume_limit: usize,
}

impl Default for MemoryDfsGuard {
    fn default() -> Self {
        Self {
            active: false,
            switch_limit: super::DEFAULT_MEMORY_SWITCH_NODES,
            resume_limit: super::DEFAULT_MEMORY_RESUME_NODES,
        }
    }
}

impl MemoryDfsGuard {
    pub(super) fn update(&mut self, open_len: usize) {
        if open_len >= self.switch_limit {
            self.active = true;
        } else if open_len <= self.resume_limit {
            self.active = false;
        }
    }
}

/// Deterministic plunging cadence, sequence counter, and last-popped lineage pointers.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PlungeTracker {
    pub(super) insert_seq: u64,
    pub(super) pop_count: u64,
    pub(super) plunge_run: u64,
    pub(super) dip_count: u64,
    pub(super) last_popped_id: Option<space_node::NodeId>,
    pub(super) last_children: [Option<space_node::NodeId>; 2],
    pub(super) last_sibling: Option<space_node::NodeId>,
}

/// Running root-bound, step-degradation, and O(1) open-tree weight/bound aggregates.
#[derive(Clone, Debug, Default)]
pub(super) struct OpenTreeStats {
    pub(super) root_dual_bound: Option<f64>,
    pub(super) avg_step_deg: f64,
    pub(super) step_deg_obs: u64,
    pub(super) open_weight: u128,
    pub(super) open_bounds: estimate::BoundSum,
}
