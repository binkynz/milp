//! Deterministic open-node frontier storage supporting best-bound, best-estimate, plunging
//! depth-first, and automatic memory-pressure switching while tracking the exact global lower bound.
//!
//! A closed plunge restarts from the best open node rather than backtracking depth-first, as in
//! Achterberg (2007), *Constraint Integer Programming*, PhD thesis, TU Berlin, Chapter 6.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::column;
use milp_core::space::node as space_node;
use milp_exact::number;

use crate::branch::{self, trail};
use crate::kernel::estimate;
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
                branch_lp_value: None,
                completion_basis: None,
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

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct LowerKey {
    lower: ExactBoundOrd,
    depth: Reverse<u32>,
    est_bits: u64,
    id: space_node::NodeId,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EstimateKey {
    approx_bits: u64,
    depth: Reverse<u32>,
    lower: ExactBoundOrd,
    id: space_node::NodeId,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct DfsKey {
    neg_depth: u32,
    est_bits: u64,
    lower: ExactBoundOrd,
    neg_seq: u64,
    id: space_node::NodeId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlungeRegime {
    PreIncumbent,
    PostIncumbent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlungePick {
    Plunge,
    Dip,
}

/// Deterministic open-node priority queue implementing best-bound tracking,
/// best-estimate / plunging hybrid selection, and memory-pressure DFS switching.
#[derive(Clone, Debug)]
pub struct FrontierQueue {
    policy: policy::NodeSelectionPolicy,
    plunge_regime: PlungeRegime,
    nodes: BTreeMap<space_node::NodeId, StoredNode>,
    by_lower: BTreeSet<LowerKey>,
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
    last_sibling: Option<space_node::NodeId>,
    open_weight: u128,
    open_bounds: estimate::BoundSum,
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
            last_sibling: None,
            open_weight: 0,
            open_bounds: estimate::BoundSum::default(),
        }
    }

    /// Updates whether a primal incumbent has been accepted so `HybridPlungeEstimate` transitions
    /// from pre-incumbent plunging to post-incumbent plunging with `BestBound` restarts.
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

    /// Exact fixed-point tree weight of all open nodes ([`estimate`]), maintained in `O(1)` per
    /// insertion and removal.
    #[must_use]
    pub(crate) const fn open_weight(&self) -> u128 {
        self.open_weight
    }

    /// Open-node count and compensated sum of open lower bounds ([`estimate`]), maintained in
    /// `O(1)` per insertion and removal.
    #[must_use]
    pub(crate) const fn open_bounds(&self) -> estimate::BoundSum {
        self.open_bounds
    }

    /// Exact minimum verified lower bound across all open nodes in `O(1)`.
    #[must_use]
    pub fn min_dual_bound(&self) -> Option<number::Rational> {
        self.by_lower.first().and_then(|k| k.lower.0.clone())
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
        let lower = ExactBoundOrd(node.bound.lower.clone());
        self.by_lower.insert(LowerKey {
            lower: lower.clone(),
            depth: Reverse(node.tree.depth),
            est_bits,
            id,
        });
        self.by_estimate.insert(EstimateKey {
            approx_bits: est_bits,
            depth: Reverse(node.tree.depth),
            lower: lower.clone(),
            id,
        });
        self.by_dfs.insert(DfsKey {
            neg_depth: u32::MAX.saturating_sub(node.tree.depth),
            est_bits,
            lower,
            neg_seq: u64::MAX.saturating_sub(seq),
            id,
        });
        self.dfs_seqs.insert(id, seq);
        self.open_weight = self
            .open_weight
            .saturating_add(estimate::node_weight(node.tree.depth));
        self.open_bounds
            .insert(estimate::bound_value(node.bound.lower.as_ref()));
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
        let (id, pick) = self.pick_next_id()?;
        let node = self.nodes.remove(&id)?;
        self.remove_index_entries(&node);
        self.pop_count = self.pop_count.saturating_add(1);
        self.last_sibling = self
            .last_children
            .contains(&Some(id))
            .then(|| {
                self.last_children
                    .iter()
                    .flatten()
                    .copied()
                    .find(|c| *c != id)
            })
            .flatten();
        if pick == PlungePick::Plunge || self.first_live_last_child().is_none() {
            self.last_popped_id = Some(id);
            self.last_children = [None, None];
        }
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
        for key in self.by_lower.iter().rev() {
            let Some(lb) = &key.lower.0 else {
                break;
            };
            let dominated = if strict_equality_cutoff {
                lb >= cutoff
            } else {
                lb > cutoff
            };
            if dominated {
                to_remove.push(key.id);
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
            let Some(id) = self.by_lower.first().map(|k| k.id) else {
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

    fn first_live_last_child(&self) -> Option<space_node::NodeId> {
        self.last_children
            .iter()
            .flatten()
            .copied()
            .find(|cid| self.nodes.contains_key(cid))
    }

    fn first_live_plunge_node(&self) -> Option<space_node::NodeId> {
        self.first_live_last_child()
            .or_else(|| self.last_sibling.filter(|s| self.nodes.contains_key(s)))
    }

    fn pick_next_id(&self) -> Option<(space_node::NodeId, PlungePick)> {
        if self.memory_dfs_active {
            return self.by_dfs.first().map(|k| (k.id, PlungePick::Plunge));
        }

        match self.policy.mode {
            policy::NodeSelectionMode::BestBound => {
                self.by_lower.first().map(|k| (k.id, PlungePick::Plunge))
            }
            policy::NodeSelectionMode::BestEstimate => {
                self.by_estimate.first().map(|k| (k.id, PlungePick::Plunge))
            }
            policy::NodeSelectionMode::HybridPlungeEstimate => match self.plunge_regime {
                // After an incumbent is found, plunge into a child of the last node, else its
                // sibling, until the plunge is fathomed, then restart from `BestBound`: plunge
                // nodes warm-start from their parent and reach the integral leaves that improve
                // the incumbent, while the restarts keep the dual bound moving.
                PlungeRegime::PostIncumbent => self
                    .first_live_plunge_node()
                    .or_else(|| self.by_lower.first().map(|k| k.id))
                    .map(|id| (id, PlungePick::Plunge)),
                PlungeRegime::PreIncumbent => {
                    // Before an incumbent is found, plunge into a child, else the sibling, and
                    // restart a closed plunge from `BestEstimate` rather than backtracking to the
                    // deepest open node, whose subtree just failed; periodic dips to BestLower /
                    // BestEstimate keep the active plunge anchor.
                    let interval = u64::from(self.policy.pre_incumbent_plunge_limit.get().max(1));
                    if self.pop_count.is_multiple_of(interval) {
                        let dip_index = self.pop_count / interval;
                        let id = if dip_index.is_multiple_of(4) {
                            self.by_lower.first().map(|k| k.id)
                        } else {
                            self.by_estimate.first().map(|k| k.id)
                        };
                        return id.map(|id| (id, PlungePick::Dip));
                    }

                    self.first_live_plunge_node()
                        .or_else(|| self.by_estimate.first().map(|k| k.id))
                        .map(|id| (id, PlungePick::Plunge))
                }
            },
        }
    }

    fn remove_index_entries(&mut self, node: &StoredNode) {
        self.open_weight = self
            .open_weight
            .saturating_sub(estimate::node_weight(node.tree.depth));
        self.open_bounds
            .remove(estimate::bound_value(node.bound.lower.as_ref()));
        let est_bits = ordered_f64_bits(node.bound.estimate.to_f64_lossy());
        let lower = ExactBoundOrd(node.bound.lower.clone());
        self.by_lower.remove(&LowerKey {
            lower: lower.clone(),
            depth: Reverse(node.tree.depth),
            est_bits,
            id: node.id,
        });
        self.by_estimate.remove(&EstimateKey {
            approx_bits: est_bits,
            depth: Reverse(node.tree.depth),
            lower: lower.clone(),
            id: node.id,
        });
        let neg_depth = u32::MAX.saturating_sub(node.tree.depth);
        if let Some(seq) = self.dfs_seqs.remove(&node.id) {
            self.by_dfs.remove(&DfsKey {
                neg_depth,
                est_bits,
                lower,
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
    fn open_weight_and_bounds_track_push_pop_replace_and_prune_across_sizes() {
        use crate::kernel::estimate;
        for n in [1_u32, 8, 64] {
            let mut q = store::FrontierQueue::new(policy::NodeSelectionPolicy::default());
            let mut expected = 0_u128;
            for i in 0..n {
                q.push(sample_node(i, i % 5 + 1, i128::from(i), 0));
                expected += estimate::node_weight(i % 5 + 1);
            }
            // Re-pushing an id replaces the node and its weight.
            q.push(sample_node(0, 2, 0, 0));
            expected = expected - estimate::node_weight(1) + estimate::node_weight(2);
            assert_eq!(q.open_weight(), expected);
            let mut bounds = estimate::BoundSum::default();
            for i in 1..n {
                bounds.insert(Some(f64::from(i)));
            }
            bounds.insert(Some(0.0));
            assert_eq!(q.open_bounds(), bounds);
            let _ = q.prune_dominated(&number::Rational::from(i128::from(n / 2)), true);
            let rest: u128 = std::iter::from_fn(|| q.pop_next())
                .map(|node| estimate::node_weight(node.tree.depth))
                .sum();
            assert_eq!(q.open_weight(), 0);
            assert_eq!(q.open_bounds(), estimate::BoundSum::default());
            assert!(rest <= expected);
        }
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
    fn hybrid_plunge_switches_to_best_bound_post_incumbent() {
        let pol = policy::NodeSelectionPolicy {
            pre_incumbent_plunge_limit: policy::PositiveCount::const_new(4),
            ..Default::default()
        };

        let mut q = store::FrontierQueue::new(pol);
        q.set_incumbent_present(policy::Switch::On);

        let shallow_best_bound = sample_node(1, 1, 1, 100);
        let deep_worse_bound = sample_node(2, 3, 5, 10);
        q.push(shallow_best_bound.clone());
        q.push(deep_worse_bound);

        // With an incumbent present, HybridPlungeEstimate always selects BestBound (`id 1`).
        assert_eq!(q.pop_next().unwrap().id.sequence(), 1);
        q.push(shallow_best_bound);
        q.push(sample_node(3, 4, 6, 1));
        assert_eq!(q.pop_next().unwrap().id.sequence(), 1);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 2);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 3);
    }

    #[test]
    fn dfs_key_prefers_stronger_estimate_and_lower_at_equal_depth() {
        let pol = policy::NodeSelectionPolicy::default();
        let mut q = store::FrontierQueue::new(pol).with_memory_watermarks(3, 1);

        // Push three equal-depth nodes: memory DFS activates at 3 nodes.
        // id 1: est=50, lb=10; id 2: est=30, lb=20; id 3: est=30, lb=15.
        q.push(sample_node(1, 4, 10, 50));
        q.push(sample_node(2, 4, 20, 30));
        q.push(sample_node(3, 4, 15, 30));
        assert!(q.is_memory_dfs_active());

        // Must pop id 3 first (est 30, lb 15), then id 2 (est 30, lb 20), then id 1 (est 50).
        assert_eq!(q.pop_next().unwrap().id.sequence(), 3);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 2);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 1);
    }

    #[test]
    fn tied_lower_bound_selects_deepest_and_strongest_estimate_over_lowest_id() {
        let best_bound_pol = policy::NodeSelectionPolicy {
            mode: policy::NodeSelectionMode::BestBound,
            ..Default::default()
        };
        let mut q = store::FrontierQueue::new(best_bound_pol);

        // Equal lower bound 10: id 1 is shallowest (depth 1, est 15); id 2 is deepest (depth 5,
        // weaker est 50); id 3 is deepest (depth 5, strongest est 20); id 4 has same depth 5 and
        // est 20 as id 3 so canonical NodeId breaks the final tie (id 3 < id 4).
        q.push(sample_node(1, 1, 10, 15));
        q.push(sample_node(2, 5, 10, 50));
        q.push(sample_node(4, 5, 10, 20));
        q.push(sample_node(3, 5, 10, 20));

        assert_eq!(q.pop_next().unwrap().id.sequence(), 3);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 4);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 2);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 1);

        // BestEstimate breaks tied estimates by deepest depth, then lowest dual bound, then id.
        let best_est_pol = policy::NodeSelectionPolicy {
            mode: policy::NodeSelectionMode::BestEstimate,
            ..Default::default()
        };
        let mut eq = store::FrontierQueue::new(best_est_pol);
        eq.push(sample_node(1, 1, 5, 30));
        eq.push(sample_node(2, 4, 20, 30));
        eq.push(sample_node(3, 4, 15, 30));

        assert_eq!(eq.pop_next().unwrap().id.sequence(), 3);
        assert_eq!(eq.pop_next().unwrap().id.sequence(), 2);
        assert_eq!(eq.pop_next().unwrap().id.sequence(), 1);
    }

    #[test]
    fn hybrid_plunge_uses_best_bound_post_incumbent_and_alternates_pre_incumbent() {
        let pol = policy::NodeSelectionPolicy {
            pre_incumbent_plunge_limit: policy::PositiveCount::const_new(2),
            ..Default::default()
        };
        let mut q = store::FrontierQueue::new(pol);
        q.set_incumbent_present(policy::Switch::On);

        // id 1 has smallest lower bound (lb=5, est=100); id 2 has smallest estimate (lb=20, est=25).
        // id 3 has intermediate (lb=10, est=50, depth=4).
        q.push(sample_node(1, 1, 5, 100));
        q.push(sample_node(2, 1, 20, 25));
        q.push(sample_node(3, 4, 10, 50));

        // PostIncumbent always selects by_lower (BestBound): id 1 (lb=5), then id 4 (lb=8), id 3 (lb=10), id 2 (lb=20).
        assert_eq!(q.pop_next().unwrap().id.sequence(), 1);
        q.push(sample_node(4, 1, 8, 200));
        assert_eq!(q.pop_next().unwrap().id.sequence(), 4);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 3);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 2);

        // PreIncumbent dips use by_lower when dip_index % 4 == 0, and by_estimate otherwise; with
        // no plunge child or sibling the plunge restarts from by_estimate, not the deepest node.
        let mut q_pre = store::FrontierQueue::new(pol);
        q_pre.push(sample_node(1, 1, 5, 100));
        q_pre.push(sample_node(2, 1, 20, 25));
        q_pre.push(sample_node(3, 4, 10, 50));
        assert_eq!(q_pre.pop_next().unwrap().id.sequence(), 1);
        assert_eq!(q_pre.pop_next().unwrap().id.sequence(), 2);
        q_pre.push(sample_node(4, 1, 8, 200));
        assert_eq!(q_pre.pop_next().unwrap().id.sequence(), 3);
    }

    #[test]
    fn pre_incumbent_plunge_preserves_anchor_across_dips_and_post_incumbent_plunge_order() {
        use milp_core::{domain, problem};

        use crate::branch::trail;

        let pol = policy::NodeSelectionPolicy::default();
        let mut q = store::FrontierQueue::new(pol);
        let col = problem::column::Id::new(0);

        let mk_child = |seq: u32, parent: space_node::NodeId, depth: u32, side: domain::Side| {
            let nid = space_node::NodeId::new(0, u64::from(seq));
            let val = i64::from(side == domain::Side::Lower);
            store::StoredNode::new(
                nid,
                store::NodeTreeMeta {
                    depth,
                    generation: 0,
                    lineage: space_node::Lineage::root(nid),
                    parent: Some(parent),
                    last_branch_col: Some(col),
                },
                store::NodeBoundMeta {
                    lower: Some(number::Rational::from(i128::from(depth))),
                    estimate: number::Rational::from(
                        i128::from(depth).saturating_add(i128::from(val)),
                    ),
                    parent_lp_obj: None,
                },
                vec![trail::PendingBoundDelta::new(
                    col,
                    side,
                    val,
                    trail::BoxOrigin::Exact,
                )],
            )
        };

        let root_id = space_node::NodeId::new(0, 0);
        q.push(sample_node(0, 0, 0, 0));
        // Pop 0 dips to by_lower (root), then plunge down 55 levels without shallow dip trapping.
        let mut cur = q.pop_next().expect("root");
        let mut next_seq = 1_u32;
        let mut max_depth = 0_u32;
        for _ in 0..60 {
            let d_next = cur.tree.depth.saturating_add(1);
            let down = mk_child(next_seq, cur.id, d_next, domain::Side::Upper);
            let up = mk_child(next_seq + 1, cur.id, d_next, domain::Side::Lower);
            next_seq += 2;
            q.push(down);
            q.push(up);
            cur = q.pop_next().expect("next");
            max_depth = max_depth.max(cur.tree.depth);
        }
        assert!(
            max_depth >= 50,
            "pre-incumbent plunge must reach deep leaves past dips (max_depth={max_depth})"
        );

        // Preferred plunge child pushed first (honoring `SpawnContext::plunge_dir`) is popped first.
        let mut q_pref = store::FrontierQueue::new(pol);
        q_pref.push(sample_node(0, 0, 0, 0));
        let popped_root = q_pref.pop_next().expect("dip");
        let preferred_up = mk_child(11, popped_root.id, 1, domain::Side::Lower);
        let secondary_down = mk_child(10, popped_root.id, 1, domain::Side::Upper);
        q_pref.push(preferred_up);
        q_pref.push(secondary_down);
        let picked = q_pref.pop_next().expect("preferred plunge child");
        assert_eq!(picked.id.sequence(), 11);

        // Post-incumbent plunging follows children, then the sibling, then BestBound, at every
        // plunge depth (no step count ends a plunge early).
        for plunge_depth in [1_u32, 4, 16, 64] {
            let mut q_post = store::FrontierQueue::new(pol);
            q_post.set_incumbent_present(policy::Switch::On);
            q_post.push(sample_node(1, 0, 1, 1));
            q_post.push(sample_node(2, 0, 2, 2));
            let mut cur = q_post.pop_next().expect("best bound pop");
            assert_eq!(cur.id.sequence(), 1);
            let mut seq = 100_u32;
            let mut last_sibling = None;
            for _ in 0..plunge_depth {
                let d_next = cur.tree.depth.saturating_add(1);
                // Child bounds exceed the open node `2`, yet the plunge continues.
                let first = mk_child(seq, cur.id, d_next.saturating_add(2), domain::Side::Lower);
                let second = mk_child(
                    seq + 1,
                    cur.id,
                    d_next.saturating_add(2),
                    domain::Side::Upper,
                );
                seq += 2;
                q_post.push(first);
                q_post.push(second);
                cur = q_post.pop_next().expect("plunge child");
                assert_eq!(
                    cur.id.sequence(),
                    u64::from(seq - 2),
                    "depth {plunge_depth}: child first"
                );
                last_sibling = Some(u64::from(seq - 1));
            }
            // The deepest node spawns nothing: its sibling continues the plunge.
            let sib = q_post.pop_next().expect("sibling");
            assert_eq!(Some(sib.id.sequence()), last_sibling);
            // The sibling spawns nothing either: the plunge restarts from BestBound.
            assert_eq!(q_post.pop_next().expect("best bound").id.sequence(), 2);
        }
        let _ = root_id;

        // Pre-incumbent plunges also follow children, then the sibling, and once closed restart
        // from the best-estimate node instead of the deepest open node, at every plunge depth.
        let pol_long = policy::NodeSelectionPolicy {
            pre_incumbent_plunge_limit: policy::PositiveCount::const_new(1024),
            ..Default::default()
        };
        for plunge_depth in [1_u32, 4, 16, 64] {
            let mut q_pre = store::FrontierQueue::new(pol_long);
            q_pre.push(sample_node(1, 0, 0, 0));
            let mut cur = q_pre.pop_next().expect("root dip");
            // Shallow node with the best estimate, outside the plunge.
            q_pre.push(sample_node(2, 1, 0, -1));
            let mut seq = 100_u32;
            let mut last_sibling = None;
            for _ in 0..plunge_depth {
                let d_next = cur.tree.depth.saturating_add(1);
                let first = mk_child(seq, cur.id, d_next, domain::Side::Lower);
                let second = mk_child(seq + 1, cur.id, d_next, domain::Side::Upper);
                seq += 2;
                q_pre.push(first);
                q_pre.push(second);
                cur = q_pre.pop_next().expect("plunge child");
                assert_eq!(
                    cur.id.sequence(),
                    u64::from(seq - 2),
                    "depth {plunge_depth}: child first"
                );
                last_sibling = Some(u64::from(seq - 1));
            }
            let sib = q_pre.pop_next().expect("sibling");
            assert_eq!(Some(sib.id.sequence()), last_sibling);
            // Deeper siblings stay open, yet the closed plunge restarts from the best estimate.
            assert_eq!(Some(q_pre.len()), usize::try_from(plunge_depth).ok());
            assert_eq!(q_pre.pop_next().expect("restart").id.sequence(), 2);
        }
    }
}
