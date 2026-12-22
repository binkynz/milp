//! Search-tree node identifiers, metadata, stored frontier records, and paused task descriptors.

use milp_core::problem::column;
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_model::lp_bridge::basis;

use crate::branch::trail;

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

/// Complete queued search-tree node stored inside [`super::FrontierQueue`].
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

    /// Rewrites every node identifier through `remap_id` (own id, then lineage from the root down,
    /// then parent) and stamps `generation`, preserving everything else.
    ///
    /// Queue-internal ordering keys reset; [`super::FrontierQueue::push`] recomputes them.
    #[must_use]
    pub(crate) fn remap_node_ids(
        self,
        generation: u64,
        mut remap_id: impl FnMut(space_node::NodeId) -> space_node::NodeId,
    ) -> Self {
        // Exhaustive on purpose: a new field must state whether it holds node identifiers.
        let Self {
            id,
            tree:
                NodeTreeMeta {
                    depth,
                    generation: _,
                    lineage,
                    parent,
                    last_branch_col,
                },
            bound:
                NodeBoundMeta {
                    lower,
                    estimate,
                    parent_lp_obj,
                },
            payload:
                NodePayload {
                    deltas,
                    basis,
                    branch_lp_value,
                    completion_basis,
                },
            proj_bits: _,
            dfs_seq: _,
        } = self;
        let id = remap_id(id);
        let lineage = lineage
            .ids()
            .map(&mut remap_id)
            .fold(None, |chain: Option<space_node::Lineage>, mapped| {
                Some(chain.map_or_else(
                    || space_node::Lineage::root(mapped),
                    |above| above.child(mapped),
                ))
            })
            .unwrap_or_else(|| space_node::Lineage::root(id));

        Self {
            id,
            tree: NodeTreeMeta {
                depth,
                generation,
                lineage,
                parent: parent.map(remap_id),
                last_branch_col,
            },
            bound: NodeBoundMeta {
                lower,
                estimate,
                parent_lp_obj,
            },
            payload: NodePayload {
                deltas,
                basis,
                branch_lp_value,
                completion_basis,
            },
            proj_bits: 0,
            dfs_seq: 0,
        }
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
}

/// Execution kind for a chunked paused worker task.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PausedTaskKind {
    /// Node LP relaxation interrupted by chunk work or pivot slice limits.
    NodeLp,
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

#[cfg(test)]
mod tests {
    use milp_core::problem::column;
    use milp_core::space::node as space_node;
    use milp_exact::number;

    #[test]
    fn remap_rewrites_every_id_and_keeps_all_other_fields() {
        for depth in [0_u32, 1, 8] {
            let id_at = |seq: u32| space_node::NodeId::new(0, u64::from(seq));
            let lineage = (1..=depth).fold(space_node::Lineage::root(id_at(0)), |chain, seq| {
                chain.child(id_at(seq))
            });
            let mut node = super::StoredNode::new(
                id_at(depth),
                super::NodeTreeMeta {
                    depth,
                    generation: 3,
                    lineage,
                    parent: depth.checked_sub(1).map(id_at),
                    last_branch_col: Some(column::Id::new(5)),
                },
                super::NodeBoundMeta {
                    lower: Some(number::Rational::from(7_i64)),
                    estimate: number::Rational::from(9_i64),
                    parent_lp_obj: Some(6.5),
                },
                Vec::new(),
            )
            .with_branch_lp_value(Some(0.5));
            node.proj_bits = 11;
            node.dfs_seq = 12;

            let mut seen = Vec::new();
            let shift = |id: space_node::NodeId| space_node::NodeId::new(4, id.sequence() + 100);
            let out = node.clone().remap_node_ids(8, |id| {
                seen.push(id);
                shift(id)
            });

            assert_eq!(out.id, shift(node.id));
            assert_eq!(out.tree.parent, node.tree.parent.map(shift));
            assert_eq!(
                out.tree.lineage.ids().collect::<Vec<_>>(),
                node.tree.lineage.ids().map(shift).collect::<Vec<_>>()
            );
            assert_eq!(out.tree.generation, 8);
            assert_eq!((out.proj_bits, out.dfs_seq), (0, 0));
            assert_eq!(out.tree.depth, node.tree.depth);
            assert_eq!(out.tree.last_branch_col, node.tree.last_branch_col);
            assert_eq!(out.bound, node.bound);
            assert_eq!(out.payload, node.payload);

            // Fresh ids are allocated in call order: own id, lineage from the root, parent.
            let mut order = vec![node.id];
            order.extend(node.tree.lineage.ids());
            order.extend(node.tree.parent);
            assert_eq!(seen, order);
        }
    }

    #[test]
    fn remap_roots_an_empty_lineage_at_the_fresh_id() {
        let mut node = super::StoredNode::root(space_node::NodeId::new(0, 1), 0);
        node.tree.lineage = space_node::Lineage::default();
        let fresh = space_node::NodeId::new(2, 9);
        let out = node.remap_node_ids(1, |_| fresh);
        assert_eq!(out.tree.lineage, space_node::Lineage::root(fresh));
    }
}
