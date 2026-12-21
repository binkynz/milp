//! Priority-index, memory-guard, plunging, and open-tree statistics backing [`super::FrontierQueue`].

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::space::node as space_node;
use milp_exact::number;
use milp_model::kernel::{estimate, regime};

use super::{
    DEFAULT_MEMORY_RESUME_NODES, DEFAULT_MEMORY_SWITCH_NODES, IncumbentState, SelectionContext,
    StoredNode,
};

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

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct EstimateKey {
    pub(super) approx_bits: u64,
    pub(super) depth: Reverse<u32>,
    pub(super) lower: ExactBoundOrd,
    pub(super) id: space_node::NodeId,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ProjectionKey {
    pub(super) proj_bits: u64,
    pub(super) depth: Reverse<u32>,
    pub(super) lower: ExactBoundOrd,
    pub(super) id: space_node::NodeId,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct DfsKey {
    pub(super) neg_depth: u32,
    pub(super) est_bits: u64,
    pub(super) lower: ExactBoundOrd,
    pub(super) neg_seq: u64,
    pub(super) id: space_node::NodeId,
}

/// Active incumbent, gap context, and regime snapshot guiding frontier selection.
#[derive(Clone, Debug)]
pub(super) struct SelectionState {
    pub(super) incumbent_state: IncumbentState,
    pub(super) selection_ctx: SelectionContext,
    pub(super) regime: Option<regime::SearchRegime>,
}

impl Default for SelectionState {
    fn default() -> Self {
        Self {
            incumbent_state: IncumbentState::Absent,
            selection_ctx: SelectionContext::default(),
            regime: None,
        }
    }
}

/// Canonical ordered maps and sets indexing open nodes by lower bound, estimate, projection, and DFS.
#[derive(Clone, Debug, Default)]
pub(super) struct FrontierIndices {
    pub(super) nodes: BTreeMap<space_node::NodeId, StoredNode>,
    pub(super) by_lower: BTreeSet<LowerKey>,
    pub(super) by_estimate: BTreeSet<EstimateKey>,
    pub(super) by_projection: BTreeSet<ProjectionKey>,
    pub(super) by_dfs: BTreeSet<DfsKey>,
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
            switch_limit: DEFAULT_MEMORY_SWITCH_NODES,
            resume_limit: DEFAULT_MEMORY_RESUME_NODES,
        }
    }
}

impl MemoryDfsGuard {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    pub(super) const fn with_watermarks(mut self, switch_at: usize, resume_at: usize) -> Self {
        self.switch_limit = if switch_at < 2 { 2 } else { switch_at };
        self.resume_limit = if resume_at >= self.switch_limit {
            self.switch_limit.saturating_sub(1)
        } else {
            resume_at
        };
        self
    }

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
