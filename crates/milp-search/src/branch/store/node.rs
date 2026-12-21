//! Search-tree node identifiers, metadata, stored frontier records, and paused task descriptors.

use milp_core::problem::column;
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_model::lp_bridge::basis;

use crate::branch::{self, trail};

/// Deterministic epoch-local search-tree node identifier allocator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeAllocator {
    epoch: u32,
    next_sequence: u32,
}

impl NodeAllocator {
    /// Creates an allocator for `epoch` starting at sequence `start_sequence`.
    #[must_use]
    pub const fn new(epoch: u32, start_sequence: u32) -> Self {
        Self {
            epoch,
            next_sequence: start_sequence,
        }
    }

    /// Allocates the next unique [`space_node::NodeId`] deterministically.
    pub fn next_id(&mut self) -> space_node::NodeId {
        let id = space_node::NodeId::new(self.epoch, u64::from(self.next_sequence));
        self.next_sequence = self.next_sequence.saturating_add(1);

        id
    }

    /// Advances to a new synchronization epoch resetting sequence numbering cleanly.
    pub fn reset_epoch(&mut self, epoch: u32, start_sequence: u32) {
        self.epoch = epoch;
        self.next_sequence = start_sequence;
    }
}

/// Tree-structural coordinates and lineage metadata attached to a [`StoredNode`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeTreeMeta {
    /// Tree depth (`0` at root).
    pub depth: u32,
    /// Barrier epoch generation when this node was created or last refreshed.
    pub generation: u64,
    /// Immutable ancestry chain identifying subtree-local scope.
    pub lineage: space_node::Lineage,
    /// Parent node identifier (`None` at root).
    pub parent: Option<space_node::NodeId>,
    /// Last branching variable generating this child, if any.
    pub last_branch_col: Option<column::Id>,
}

/// Exact lower bound and heuristic plunge estimate attached to a [`StoredNode`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NodeBoundMeta {
    /// Verified valid lower bound (`None` only prior to root relaxation solve).
    pub lower: Option<number::Rational>,
    /// Heuristic objective estimate used strictly for selection steering.
    pub estimate: number::Rational,
    /// Parent LP approximate objective for steering diagnostics.
    pub parent_lp_obj: Option<f64>,
}

/// Mutable search payload carried with a queued child node.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NodePayload {
    /// Ordered domain deltas from root (or ancestor snapshot) to this child node.
    pub deltas: Vec<trail::PendingBoundDelta>,
    /// Warm-start simplex basis state captured at the parent node.
    pub basis: Option<basis::BasisState>,
    /// Parent LP primal value of the branching column that spawned this child.
    pub branch_lp_value: Option<f64>,
    /// Basis of an interrupted fixed-integer completion LP at this LP-integral node, resumed
    /// when the node is visited again instead of restarting the completion from the node basis.
    pub completion_basis: Option<basis::BasisState>,
}

/// Complete queued search-tree node stored inside [`FrontierQueue`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct StoredNode {
    /// Unique deterministic node identifier.
    pub id: space_node::NodeId,
    /// Tree depth, generation, lineage, and parent link.
    pub tree: NodeTreeMeta,
    /// Verified dual lower bound and heuristic estimate.
    pub bound: NodeBoundMeta,
    /// Cumulative bound changes and warm-start basis snapshot.
    pub payload: NodePayload,
    /// Queue-internal ordered projection score bits cached on insertion.
    pub(super) proj_bits: u64,
    /// Queue-internal insertion sequence cached on insertion for DFS key removal.
    pub(super) dfs_seq: u64,
}

impl StoredNode {
    /// Constructs a [`StoredNode`] with empty basis snapshot.
    #[must_use]
    pub fn new(
        id: space_node::NodeId,
        tree: NodeTreeMeta,
        bound: NodeBoundMeta,
        deltas: Vec<trail::PendingBoundDelta>,
    ) -> Self {
        Self {
            id,
            tree,
            bound,
            payload: NodePayload {
                deltas,
                basis: None,
                branch_lp_value: None,
                completion_basis: None,
            },
            proj_bits: 0,
            dfs_seq: 0,
        }
    }

    /// Constructs an empty root [`StoredNode`] at depth `0` for `generation`.
    #[must_use]
    pub fn root(id: space_node::NodeId, generation: u64) -> Self {
        Self::new(
            id,
            NodeTreeMeta {
                depth: 0,
                generation,
                lineage: space_node::Lineage::root(id),
                parent: None,
                last_branch_col: None,
            },
            NodeBoundMeta {
                lower: None,
                estimate: number::Rational::zero(),
                parent_lp_obj: None,
            },
            Vec::new(),
        )
    }

    /// Attaches a warm-start simplex [`basis::BasisState`].
    #[must_use]
    pub fn with_basis(mut self, state: Option<basis::BasisState>) -> Self {
        self.payload.basis = state;
        self
    }

    /// Attaches the basis of an interrupted fixed-integer completion LP for resumption.
    #[must_use]
    pub fn with_completion_basis(mut self, state: Option<basis::BasisState>) -> Self {
        self.payload.completion_basis = state;
        self
    }

    /// Attaches the parent LP column value of the branching variable spawning this child.
    #[must_use]
    pub const fn with_branch_lp_value(mut self, lp_value: Option<f64>) -> Self {
        self.payload.branch_lp_value = lp_value;
        self
    }

    /// Creates a re-enqueue child node inheriting parent basis and newly appended lazy cuts.
    #[must_use]
    pub fn lazy_child(
        parent: &Self,
        child_id: space_node::NodeId,
        lower: Option<number::Rational>,
        parent_lp_obj: f64,
        basis_state: basis::BasisState,
    ) -> Self {
        Self::new(
            child_id,
            NodeTreeMeta {
                depth: parent.tree.depth.saturating_add(1),
                generation: parent.tree.generation,
                lineage: parent.tree.lineage.child(child_id),
                parent: Some(parent.id),
                last_branch_col: parent.tree.last_branch_col,
            },
            NodeBoundMeta {
                lower,
                estimate: parent.bound.estimate.clone(),
                parent_lp_obj: Some(parent_lp_obj),
            },
            parent.payload.deltas.clone(),
        )
        .with_basis(Some(basis_state))
    }

    /// Converts this stored node into the public [`branch::NodeRecord`] summary view.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub fn to_node_record(&self) -> branch::NodeRecord {
        branch::NodeRecord {
            id: self.id,
            lineage: self.tree.lineage.clone(),
            depth: self.tree.depth,
            dual_bound: self
                .bound
                .lower
                .clone()
                .unwrap_or_else(number::Rational::zero),
            estimate_bound: self.bound.estimate.clone(),
            pending_bound_changes: self
                .payload
                .deltas
                .iter()
                .map(|d| branch::DomainBoundChange::new(d.column, d.side, d.value))
                .collect(),
        }
    }

    /// Wraps a [`branch::NodeRecord`] into a [`StoredNode`].
    #[expect(dead_code, reason = "retained node record conversion helper")]
    #[must_use]
    pub fn from_node_record(rec: branch::NodeRecord, generation: u64) -> Self {
        let deltas = rec
            .pending_bound_changes
            .into_iter()
            .map(|c| trail::PendingBoundDelta::new(c.col, c.side, c.bound, trail::BoxOrigin::Exact))
            .collect();

        Self {
            id: rec.id,
            tree: NodeTreeMeta {
                depth: rec.depth,
                generation,
                lineage: rec.lineage,
                parent: None,
                last_branch_col: None,
            },
            bound: NodeBoundMeta {
                lower: Some(rec.dual_bound),
                estimate: rec.estimate_bound,
                parent_lp_obj: None,
            },
            payload: NodePayload {
                deltas,
                basis: None,
                branch_lp_value: None,
                completion_basis: None,
            },
            proj_bits: 0,
            dfs_seq: 0,
        }
    }
}

/// Execution kind for a chunked paused worker task.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PausedTaskKind {
    /// Node LP relaxation interrupted by chunk work or pivot slice limits.
    NodeLp,
    /// Strong-branching probe interrupted at budget ceiling.
    #[expect(dead_code, reason = "reserved paused task variant")]
    Probe,
}

/// Resumable checkpoint descriptor for an interrupted node relaxation step.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PausedTask {
    /// Worker identifier owning this checkpoint.
    pub worker_id: milp_core::clock::WorkerId,
    /// Target search node identifier.
    pub node_id: space_node::NodeId,
    /// Best verified dual bound recovered so far.
    pub partial_lower: Option<number::Rational>,
    /// Search depth at pause time.
    pub depth: u32,
    /// Epoch generation at pause time.
    pub generation: u64,
    /// Suspended phase category.
    pub kind: PausedTaskKind,
}

impl PausedTask {
    /// Creates a new [`PausedTask`] record.
    #[must_use]
    pub const fn new(
        worker_id: milp_core::clock::WorkerId,
        node_id: space_node::NodeId,
        partial_lower: Option<number::Rational>,
        depth: u32,
        generation: u64,
        kind: PausedTaskKind,
    ) -> Self {
        Self {
            worker_id,
            node_id,
            partial_lower,
            depth,
            generation,
            kind,
        }
    }
}
