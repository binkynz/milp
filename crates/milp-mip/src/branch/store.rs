//! Deterministic open-node frontier storage supporting best-bound, best-estimate, plunging
//! depth-first, and automatic memory-pressure switching while tracking the exact global lower bound.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::column;
use milp_core::space::node as space_node;
use milp_exact::number;

use crate::branch::{self, trail};
use crate::lp_bridge::basis;
use crate::policy;

/// Default open-node watermark above which selection temporarily switches to DFS plunging.
pub const DEFAULT_MEMORY_SWITCH_NODES: usize = 16_384;
/// Default hysteresis watermark below which best-bound/hybrid selection resumes.
pub const DEFAULT_MEMORY_RESUME_NODES: usize = 12_288;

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
            },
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
            },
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EstimateKey {
    approx_bits: u64,
    depth: u32,
    id: space_node::NodeId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct DfsKey {
    neg_depth: u32,
    neg_seq: u64,
    id: space_node::NodeId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlungeRegime {
    PreIncumbent,
    PostIncumbent,
}

/// Deterministic open-node priority queue implementing best-bound tracking,
/// best-estimate / plunging hybrid selection, and memory-pressure DFS switching.
#[derive(Clone, Debug)]
pub struct FrontierQueue {
    policy: policy::NodeSelectionPolicy,
    plunge_regime: PlungeRegime,
    nodes: BTreeMap<space_node::NodeId, StoredNode>,
    by_lower: BTreeSet<(ExactBoundOrd, space_node::NodeId)>,
    by_estimate: BTreeSet<EstimateKey>,
    by_dfs: BTreeSet<DfsKey>,
    dfs_seqs: BTreeMap<space_node::NodeId, u64>,
    memory_dfs_active: bool,
    memory_switch_limit: usize,
    memory_resume_limit: usize,
    insert_seq: u64,
    pop_count: u64,
    last_popped_id: Option<space_node::NodeId>,
    last_children: [Option<space_node::NodeId>; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ExactBoundOrd(Option<number::Rational>);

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

impl FrontierQueue {
    /// Builds a [`FrontierQueue`] configured by `policy`.
    #[must_use]
    pub fn new(policy: policy::NodeSelectionPolicy) -> Self {
        Self {
            policy,
            plunge_regime: PlungeRegime::PreIncumbent,
            nodes: BTreeMap::new(),
            by_lower: BTreeSet::new(),
            by_estimate: BTreeSet::new(),
            by_dfs: BTreeSet::new(),
            dfs_seqs: BTreeMap::new(),
            memory_dfs_active: false,
            memory_switch_limit: DEFAULT_MEMORY_SWITCH_NODES,
            memory_resume_limit: DEFAULT_MEMORY_RESUME_NODES,
            insert_seq: 0,
            pop_count: 0,
            last_popped_id: None,
            last_children: [None, None],
        }
    }

    /// Updates whether a primal incumbent has been accepted so `HybridPlungeEstimate` transitions
    /// between `pre_incumbent_plunge_limit` and `post_incumbent_plunge_limit`.
    pub const fn set_incumbent_present(&mut self, present: policy::Switch) {
        self.plunge_regime = match present {
            policy::Switch::Off => PlungeRegime::PreIncumbent,
            policy::Switch::On => PlungeRegime::PostIncumbent,
        };
    }

    /// Configures deterministic open-node memory hysteresis watermarks `(switch_at, resume_at)`.
    #[must_use]
    pub const fn with_memory_watermarks(mut self, switch_at: usize, resume_at: usize) -> Self {
        self.memory_switch_limit = if switch_at < 2 { 2 } else { switch_at };
        self.memory_resume_limit = if resume_at >= self.memory_switch_limit {
            self.memory_switch_limit.saturating_sub(1)
        } else {
            resume_at
        };
        self
    }

    /// Returns whether memory-pressure DFS plunging mode is currently active.
    #[must_use]
    pub const fn is_memory_dfs_active(&self) -> bool {
        self.memory_dfs_active
    }

    /// Returns the number of open nodes waiting in the queue.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` when no open nodes remain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Exact minimum verified lower bound across all open nodes in `O(1)`.
    #[must_use]
    pub fn min_dual_bound(&self) -> Option<number::Rational> {
        self.by_lower.first().and_then(|(b, _)| b.0.clone())
    }

    /// Inserts a open child node into all deterministic priority indices.
    pub fn push(&mut self, node: StoredNode) {
        let id = node.id;
        if let Some(old) = self.nodes.remove(&id) {
            self.remove_index_entries(&old);
        }
        let seq = self.insert_seq;
        self.insert_seq = self.insert_seq.saturating_add(1);

        let est_bits = ordered_f64_bits(node.bound.estimate.to_f64_lossy());
        self.by_lower
            .insert((ExactBoundOrd(node.bound.lower.clone()), id));
        self.by_estimate.insert(EstimateKey {
            approx_bits: est_bits,
            depth: node.tree.depth,
            id,
        });
        self.by_dfs.insert(DfsKey {
            neg_depth: u32::MAX.saturating_sub(node.tree.depth),
            neg_seq: u64::MAX.saturating_sub(seq),
            id,
        });
        self.dfs_seqs.insert(id, seq);
        if node.tree.parent.is_some() && node.tree.parent == self.last_popped_id {
            if self.last_children[0].is_none() {
                self.last_children[0] = Some(id);
            } else if self.last_children[1].is_none() {
                self.last_children[1] = Some(id);
            }
        }
        self.nodes.insert(id, node);
        self.update_memory_state();
    }

    /// Selects and removes the next node to explore under the configured selection policy
    /// (falling back to DFS plunging while under memory pressure).
    pub fn pop_next(&mut self) -> Option<StoredNode> {
        if self.nodes.is_empty() {
            return None;
        }
        let id = self.pick_next_id()?;
        let node = self.nodes.remove(&id)?;
        self.remove_index_entries(&node);
        self.pop_count = self.pop_count.saturating_add(1);
        self.last_popped_id = Some(id);
        self.last_children = [None, None];
        self.update_memory_state();

        Some(node)
    }

    /// Removes and counts all queued nodes whose exact lower bound is dominated by `cutoff`.
    pub fn prune_dominated(
        &mut self,
        cutoff: &number::Rational,
        strict_equality_cutoff: bool,
    ) -> usize {
        let mut to_remove = Vec::new();
        // `by_lower` is sorted with `None` first, then ascending `Some(lb)`. Iterating in reverse
        // visits largest bounds first and stops cleanly at the first non-dominated node.
        for (b, id) in self.by_lower.iter().rev() {
            let Some(lb) = &b.0 else {
                break;
            };
            let dominated = if strict_equality_cutoff {
                lb >= cutoff
            } else {
                lb > cutoff
            };
            if dominated {
                to_remove.push(*id);
            } else {
                break;
            }
        }
        let mut pruned = 0_usize;
        for id in to_remove {
            if let Some(node) = self.nodes.remove(&id) {
                self.remove_index_entries(&node);
                pruned = pruned.saturating_add(1);
            }
        }
        self.update_memory_state();

        pruned
    }

    /// Steals up to `count` highest-value / best-bound nodes deterministically for parallel balancing.
    pub fn pop_best_bound_batch(&mut self, count: usize) -> Vec<StoredNode> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let Some((_, id)) = self.by_lower.first().cloned() else {
                break;
            };
            if let Some(node) = self.nodes.remove(&id) {
                self.remove_index_entries(&node);
                out.push(node);
            }
        }
        self.update_memory_state();

        out
    }

    fn pick_next_id(&self) -> Option<space_node::NodeId> {
        if self.memory_dfs_active {
            return self.by_dfs.first().map(|k| k.id);
        }

        match self.policy.mode {
            policy::NodeSelectionMode::BestBound => self.by_lower.first().map(|(_, id)| *id),
            policy::NodeSelectionMode::BestEstimate => self.by_estimate.first().map(|k| k.id),
            policy::NodeSelectionMode::HybridPlungeEstimate => {
                // Plunge by DFS up to plunge interval, switching to BestBound on dip steps.
                let limit = match self.plunge_regime {
                    PlungeRegime::PreIncumbent => self.policy.pre_incumbent_plunge_limit,
                    PlungeRegime::PostIncumbent => self.policy.post_incumbent_plunge_limit,
                };
                let interval = u64::from(limit.get().max(1));
                if self.pop_count.is_multiple_of(interval) {
                    self.by_lower.first().map(|(_, id)| *id)
                } else {
                    self.last_children
                        .iter()
                        .flatten()
                        .copied()
                        .find(|cid| self.nodes.contains_key(cid))
                        .or_else(|| self.by_dfs.first().map(|k| k.id))
                }
            }
        }
    }

    fn remove_index_entries(&mut self, node: &StoredNode) {
        self.by_lower
            .remove(&(ExactBoundOrd(node.bound.lower.clone()), node.id));
        let est_bits = ordered_f64_bits(node.bound.estimate.to_f64_lossy());
        self.by_estimate.remove(&EstimateKey {
            approx_bits: est_bits,
            depth: node.tree.depth,
            id: node.id,
        });
        let neg_depth = u32::MAX.saturating_sub(node.tree.depth);
        if let Some(seq) = self.dfs_seqs.remove(&node.id) {
            self.by_dfs.remove(&DfsKey {
                neg_depth,
                neg_seq: u64::MAX.saturating_sub(seq),
                id: node.id,
            });
        }
    }

    fn update_memory_state(&mut self) {
        if self.nodes.len() >= self.memory_switch_limit {
            self.memory_dfs_active = true;
        } else if self.nodes.len() <= self.memory_resume_limit {
            self.memory_dfs_active = false;
        }
    }
}

impl branch::NodeQueue for FrontierQueue {
    fn push(&mut self, node: branch::NodeRecord) {
        FrontierQueue::push(self, StoredNode::from_node_record(node, 0));
    }

    fn pop(&mut self) -> Option<branch::NodeRecord> {
        FrontierQueue::pop_next(self).map(|n| n.to_node_record())
    }

    fn best_dual_bound(&self) -> Option<number::Rational> {
        FrontierQueue::min_dual_bound(self)
    }

    fn len(&self) -> usize {
        FrontierQueue::len(self)
    }
}

fn ordered_f64_bits(v: f64) -> u64 {
    if v.is_nan() {
        return u64::MAX;
    }
    let bits = v.to_bits();
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::space::node as space_node;
    use milp_exact::number;

    use crate::branch::store;
    use crate::policy;

    fn sample_node(id_seq: u32, depth: u32, lb: i128, est: i128) -> store::StoredNode {
        let nid = space_node::NodeId::new(0, u64::from(id_seq));
        store::StoredNode::new(
            nid,
            store::NodeTreeMeta {
                depth,
                generation: 0,
                lineage: space_node::Lineage::root(nid),
                parent: None,
                last_branch_col: None,
            },
            store::NodeBoundMeta {
                lower: Some(number::Rational::from(lb)),
                estimate: number::Rational::from(est),
                parent_lp_obj: None,
            },
            Vec::new(),
        )
    }

    #[test]
    fn frontier_queue_conserves_min_bound_and_switches_to_dfs_under_memory_pressure() {
        let pol = policy::NodeSelectionPolicy::default();
        let mut q = store::FrontierQueue::new(pol).with_memory_watermarks(3, 1);
        q.push(sample_node(1, 1, 10, 12));
        q.push(sample_node(2, 3, 25, 30));
        assert!(!q.is_memory_dfs_active());
        assert_eq!(q.min_dual_bound(), Some(number::Rational::from(10_i128)));

        // Pushing a 3rd node hits switch_at = 3 -> activates DFS!
        q.push(sample_node(3, 5, 18, 20));
        assert!(q.is_memory_dfs_active());

        // Deepest node (depth=5) must pop first under DFS pressure, NOT smallest lower bound (lb=10).
        let first = q.pop_next().unwrap();
        assert_eq!(first.tree.depth, 5);
        assert_eq!(q.min_dual_bound(), Some(number::Rational::from(10_i128)));

        // Drain to 1 node -> hits resume_at = 1 -> exits memory DFS.
        let second = q.pop_next().unwrap();
        assert_eq!(second.tree.depth, 3);
        assert!(!q.is_memory_dfs_active());
    }

    #[test]
    fn prune_dominated_keeps_unbounded_none_and_prunes_strict_tail_cleanly() {
        let pol = policy::NodeSelectionPolicy::default();
        let mut q = store::FrontierQueue::new(pol);

        let unb_nid = space_node::NodeId::new(0, 99);
        let unb = store::StoredNode::new(
            unb_nid,
            store::NodeTreeMeta {
                depth: 1,
                generation: 0,
                lineage: space_node::Lineage::root(unb_nid),
                parent: None,
                last_branch_col: None,
            },
            store::NodeBoundMeta {
                lower: None,
                estimate: number::Rational::from(0_i128),
                parent_lp_obj: None,
            },
            Vec::new(),
        );
        q.push(unb);
        q.push(sample_node(1, 1, 5, 5));
        q.push(sample_node(2, 2, 10, 10));
        q.push(sample_node(3, 3, 10, 10));
        q.push(sample_node(4, 4, 15, 15));

        let cutoff = number::Rational::from(10_i128);
        assert_eq!(q.prune_dominated(&cutoff, false), 1);
        assert_eq!(q.len(), 4);

        assert_eq!(q.prune_dominated(&cutoff, true), 2);
        assert_eq!(q.len(), 2);

        let mut remaining_ids = Vec::new();
        while let Some(n) = q.pop_next() {
            remaining_ids.push(n.id);
        }
        assert_eq!(remaining_ids.len(), 2);
    }

    #[test]
    fn hybrid_plunge_honors_post_incumbent_plunge_limit() {
        let pol = policy::NodeSelectionPolicy {
            pre_incumbent_plunge_limit: policy::PositiveCount::const_new(2),
            post_incumbent_plunge_limit: policy::PositiveCount::const_new(4),
            ..Default::default()
        };

        let mut q = store::FrontierQueue::new(pol);
        q.set_incumbent_present(policy::Switch::On);

        let shallow_best_est = sample_node(1, 1, 1, 1);
        let deep_worse_est = sample_node(2, 3, 5, 100);
        q.push(shallow_best_est.clone());
        q.push(deep_worse_est);

        // pop_count = 0 (multiple of 4) picks BestEstimate (`id 1`), then repush at pop_count 1, 2
        // continues plunging DFS (`id 2`, `id 3`) rather than dipping back at `pop_count = 2`.
        assert_eq!(q.pop_next().unwrap().id.sequence(), 1);
        q.push(shallow_best_est);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 2);
        q.push(sample_node(3, 3, 6, 110));
        assert_eq!(q.pop_next().unwrap().id.sequence(), 3);
    }
}
