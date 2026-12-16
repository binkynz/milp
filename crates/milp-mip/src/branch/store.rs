//! Deterministic open-node frontier storage supporting best-bound, best-estimate, continuous
//! gap-aware best-projection/plunging hybrid selection, and memory-pressure DFS switching while
//! tracking the exact global lower bound.
//!
//! Plunging follows Achterberg (2007), *Constraint Integer Programming*, PhD thesis, TU Berlin,
//! Chapter 6, combined with best-projection scoring (Forrest, J. J. H., Hirst, J. P. H., & Tomlin,
//! J. A. (1974). Practical solution of large mixed integer programming problems with UMPIRE.
//! Management Science 20(5):736-773) and continuous gap-scaled plunge bound tolerances.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::column;
use milp_core::space::node as space_node;
use milp_exact::number;

use crate::branch::{self, trail};
use crate::kernel::{estimate, regime};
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
struct ProjectionKey {
    proj_bits: u64,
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

/// Domain-named incumbent availability guiding continuous gap-aware frontier selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IncumbentState {
    /// No verified primal incumbent has been accepted yet.
    Absent,
    /// At least one verified primal incumbent is active.
    Present,
}

/// Deterministic gap, dual-progress, and workload context synchronizing [`FrontierQueue`]
/// node selection across epoch barriers without discontinuous regime switches.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SelectionContext {
    /// Approximate objective of the best verified incumbent, if present.
    pub(crate) incumbent_obj: Option<f64>,
    /// Approximate verified global dual lower bound, if known.
    pub(crate) best_dual_bound: Option<f64>,
    /// Cumulative processed tree nodes.
    pub(crate) nodes_processed: u64,
    /// Consecutive epochs without strict dual-bound improvement.
    pub(crate) dual_stall_epochs: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlungePick {
    Plunge,
    Dip,
    Backtrack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenPickReason {
    PeriodicDip,
    Backtrack,
}

/// Deterministic open-node priority queue implementing exact best-bound tracking,
/// continuous gap-aware best-projection / plunging selection, and memory-pressure DFS switching.
#[derive(Clone, Debug)]
pub struct FrontierQueue {
    policy: policy::NodeSelectionPolicy,
    incumbent_state: IncumbentState,
    selection_ctx: SelectionContext,
    regime: Option<regime::SearchRegime>,
    nodes: BTreeMap<space_node::NodeId, StoredNode>,
    by_lower: BTreeSet<LowerKey>,
    by_estimate: BTreeSet<EstimateKey>,
    by_projection: BTreeSet<ProjectionKey>,
    proj_bits: BTreeMap<space_node::NodeId, u64>,
    by_dfs: BTreeSet<DfsKey>,
    dfs_seqs: BTreeMap<space_node::NodeId, u64>,
    memory_dfs_active: bool,
    memory_switch_limit: usize,
    memory_resume_limit: usize,
    insert_seq: u64,
    pop_count: u64,
    plunge_run: u64,
    dip_count: u64,
    last_popped_id: Option<space_node::NodeId>,
    last_children: [Option<space_node::NodeId>; 2],
    last_sibling: Option<space_node::NodeId>,
    root_dual_bound: Option<f64>,
    avg_step_deg: f64,
    step_deg_obs: u64,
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
            incumbent_state: IncumbentState::Absent,
            selection_ctx: SelectionContext::default(),
            regime: None,
            nodes: BTreeMap::new(),
            by_lower: BTreeSet::new(),
            by_estimate: BTreeSet::new(),
            by_projection: BTreeSet::new(),
            proj_bits: BTreeMap::new(),
            by_dfs: BTreeSet::new(),
            dfs_seqs: BTreeMap::new(),
            memory_dfs_active: false,
            memory_switch_limit: DEFAULT_MEMORY_SWITCH_NODES,
            memory_resume_limit: DEFAULT_MEMORY_RESUME_NODES,
            insert_seq: 0,
            pop_count: 0,
            plunge_run: 0,
            dip_count: 0,
            last_popped_id: None,
            last_children: [None, None],
            last_sibling: None,
            root_dual_bound: None,
            avg_step_deg: 0.0,
            step_deg_obs: 0,
            open_weight: 0,
            open_bounds: estimate::BoundSum::default(),
        }
    }

    /// Updates incumbent availability for [`FrontierQueue`] node selection.
    pub const fn set_incumbent_present(&mut self, present: policy::Switch) {
        match present {
            policy::Switch::Off => {
                self.incumbent_state = IncumbentState::Absent;
                self.selection_ctx.incumbent_obj = None;
            }
            policy::Switch::On => {
                self.incumbent_state = IncumbentState::Present;
            }
        }
    }

    /// Synchronizes continuous gap, dual-stall, and processed-node context across barriers.
    pub(crate) fn sync_selection_context(&mut self, ctx: SelectionContext) {
        self.incumbent_state = if ctx.incumbent_obj.is_some() {
            IncumbentState::Present
        } else {
            IncumbentState::Absent
        };
        self.selection_ctx = ctx;
    }

    /// Synchronizes deterministic [`regime::SearchRegime`] snapshot for regime-scaled
    /// projection weighting and stall-sensitive plunge tolerances.
    pub(crate) const fn sync_regime(&mut self, search_regime: regime::SearchRegime) {
        self.regime = Some(search_regime);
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
        if let Some(lb) = node
            .bound
            .lower
            .as_ref()
            .map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite())
        {
            self.root_dual_bound = Some(self.root_dual_bound.map_or(lb, |cur| cur.min(lb)));
            if let Some(parent_lp) = node.bound.parent_lp_obj.filter(|v| v.is_finite()) {
                self.record_step_degradation((lb - parent_lp).max(0.0));
            } else {
                let est_f = node.bound.estimate.to_f64_lossy();
                if est_f.is_finite() && est_f > lb {
                    self.record_step_degradation(est_f - lb);
                }
            }
        }
        let proj_bits = ordered_f64_bits(self.compute_projection_score(&node));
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
        self.by_projection.insert(ProjectionKey {
            proj_bits,
            depth: Reverse(node.tree.depth),
            lower: lower.clone(),
            id,
        });
        self.proj_bits.insert(id, proj_bits);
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
        match pick {
            PlungePick::Plunge => {
                self.plunge_run = self.plunge_run.saturating_add(1);
                self.last_popped_id = Some(id);
                self.last_children = [None, None];
            }
            PlungePick::Dip => {
                self.plunge_run = 0;
                self.dip_count = self.dip_count.saturating_add(1);
                if self.first_live_last_child().is_none() {
                    self.last_popped_id = Some(id);
                    self.last_children = [None, None];
                }
            }
            PlungePick::Backtrack => {
                self.plunge_run = 0;
                self.dip_count = self.dip_count.saturating_add(1);
                self.last_popped_id = Some(id);
                self.last_children = [None, None];
            }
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

    fn record_step_degradation(&mut self, deg: f64) {
        if !deg.is_finite() || deg < 0.0 {
            return;
        }
        self.step_deg_obs = self.step_deg_obs.saturating_add(1);
        let alpha = if self.step_deg_obs <= 4 {
            1.0 / (self.step_deg_obs as f64)
        } else {
            0.15
        };
        self.avg_step_deg = (1.0 - alpha) * self.avg_step_deg + alpha * deg;
    }

    fn effective_best_dual_bound(&self) -> Option<f64> {
        let queue_lb = self
            .min_dual_bound()
            .map(|r| r.to_f64_lossy())
            .filter(|v| v.is_finite());
        let ctx_lb = self.selection_ctx.best_dual_bound.filter(|v| v.is_finite());
        match (ctx_lb, queue_lb) {
            (Some(c), Some(q)) => Some(c.max(q)),
            (c, q) => c.or(q),
        }
    }

    fn gap_fraction(&self) -> f64 {
        let Some(inc) = self.selection_ctx.incumbent_obj.filter(|v| v.is_finite()) else {
            return 1.0;
        };
        if self.incumbent_state == IncumbentState::Absent {
            return 1.0;
        }
        let Some(best_lb) = self.effective_best_dual_bound() else {
            return 1.0;
        };
        if inc <= best_lb {
            return 0.0;
        }
        let gap = inc - best_lb;
        if !gap.is_finite() {
            return 1.0;
        }
        let root_abs = self.root_dual_bound.map_or(0.0, f64::abs);
        let denom = best_lb.abs().max(root_abs).max(1.0);
        let rel = gap / denom;
        if !rel.is_finite() {
            return 1.0;
        }
        (rel / (1.0 + rel)).clamp(0.0, 1.0)
    }

    fn stall_factor(&self) -> f64 {
        let s = f64::from(self.selection_ctx.dual_stall_epochs);
        let dual_stall = (s / (s + 4.0)).clamp(0.0, 1.0);
        match self.regime {
            Some(reg) => dual_stall.max(0.5 * reg.primal_stall_ema()).clamp(0.0, 1.0),
            None => dual_stall,
        }
    }

    fn queue_pressure(&self) -> f64 {
        let open = self.nodes.len() as f64;
        let processed = self
            .selection_ctx
            .nodes_processed
            .max(self.pop_count)
            .max(1) as f64;
        let ratio = open / (open + processed);
        let mem_ratio = (open / (self.memory_switch_limit.max(1) as f64)).clamp(0.0, 1.0);
        ratio.max(mem_ratio).clamp(0.0, 1.0)
    }

    fn plunge_bound_tolerance(&self) -> f64 {
        let gap = self.gap_fraction();
        let stall = self.stall_factor();
        let pressure = self.queue_pressure();
        // Wide open gaps and absent incumbents explore deeply via plunging; narrowing gaps and
        // sustained dual-bound stalls progressively tighten back toward best-bound selection.
        let base_tol = 0.08 + 0.82 * gap;
        let stall_tighten = 1.0 - 0.35 * stall * (1.0 - gap);
        let tightened = base_tol * stall_tighten;
        (tightened + (1.0 - tightened) * 0.85 * pressure).clamp(0.05, 0.98)
    }

    fn plunge_cadence(&self) -> u64 {
        let gap_pm = fraction_to_per_mille(self.gap_fraction());
        let stall_epochs = u64::from(self.selection_ctx.dual_stall_epochs);
        let stall_pm = (stall_epochs.saturating_mul(1_000)) / stall_epochs.saturating_add(4);
        let open = u64::try_from(self.nodes.len()).unwrap_or(u64::MAX);
        let processed = self
            .selection_ctx
            .nodes_processed
            .max(self.pop_count)
            .max(1);
        let ratio_pm = open.saturating_mul(1_000) / open.saturating_add(processed);
        let mem_limit = u64::try_from(self.memory_switch_limit.max(1)).unwrap_or(u64::MAX);
        let mem_pm = (open.saturating_mul(1_000) / mem_limit).min(1_000);
        let pressure_pm = ratio_pm.max(mem_pm);

        let mult_pm = (1_000_u64
            .saturating_add(gap_pm / 4)
            .saturating_add(pressure_pm / 2))
        .saturating_sub(stall_pm.saturating_mul(1_000_u64.saturating_sub(gap_pm)) / 2_500)
        .clamp(600, 2_000);
        let base = u64::from(self.policy.pre_incumbent_plunge_limit.get().max(1));
        base.saturating_mul(mult_pm).div_ceil(1_000).max(1)
    }

    fn compute_projection_score(&self, node: &StoredNode) -> f64 {
        let Some(lb) = node
            .bound
            .lower
            .as_ref()
            .map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite())
        else {
            return f64::NEG_INFINITY;
        };
        let est = node.bound.estimate.to_f64_lossy();
        let local_deg = if est.is_finite() {
            let diff = est - lb;
            if diff.is_finite() { diff.max(0.0) } else { 0.0 }
        } else {
            0.0
        };
        let depth_f = f64::from(node.tree.depth);
        let root_slope = if node.tree.depth > 0
            && let Some(root_lb) = self.root_dual_bound
        {
            let diff = lb - root_lb;
            if diff.is_finite() {
                diff.max(0.0) / depth_f
            } else {
                0.0
            }
        } else {
            0.0
        };
        let blended_rate = if self.step_deg_obs > 0 {
            0.5 * self.avg_step_deg + 0.5 * root_slope
        } else {
            root_slope
        };
        // Shallow open nodes carry larger remaining branching degradation than deep nodes at the
        // same verified lower bound, decaying smoothly with tree depth.
        let rem_proxy = 1.0 / (1.0 + 0.25 * depth_f);
        let score = lb + local_deg + blended_rate * rem_proxy;
        if score.is_finite() { score } else { lb }
    }

    fn live_projection_score(&self, node: &StoredNode, reason: OpenPickReason) -> f64 {
        let Some(lb) = node
            .bound
            .lower
            .as_ref()
            .map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite())
        else {
            return f64::NEG_INFINITY;
        };
        let proj = self.compute_projection_score(node);
        let deg = proj - lb;
        if !deg.is_finite() || deg <= 0.0 {
            return lb;
        }
        let gap = self.gap_fraction();
        let stall_decay = 1.0 / (1.0 + 0.5 * f64::from(self.selection_ctx.dual_stall_epochs));
        let dip_scale = match reason {
            OpenPickReason::PeriodicDip => 0.5,
            OpenPickReason::Backtrack => 1.0,
        };
        let regime_scale = match self.regime {
            Some(reg) => (0.50 + reg.steering().primal_weight).clamp(0.50, 1.35),
            None => 1.0,
        };
        let proj_weight = (0.05 + 0.80 * gap) * stall_decay * dip_scale * regime_scale;
        let weighted = lb + proj_weight * deg;
        if weighted.is_finite() { weighted } else { lb }
    }

    fn within_plunge_tolerance(&self, cid: space_node::NodeId) -> bool {
        let Some(child) = self.nodes.get(&cid) else {
            return false;
        };
        let Some(child_lb) = child
            .bound
            .lower
            .as_ref()
            .map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite())
        else {
            return true;
        };
        let Some(best_lb) = self.effective_best_dual_bound() else {
            return true;
        };
        let Some(inc) = self.selection_ctx.incumbent_obj.filter(|v| v.is_finite()) else {
            return true;
        };
        if self.incumbent_state == IncumbentState::Absent {
            return true;
        }
        let span = inc - best_lb;
        if !span.is_finite() {
            return true;
        }
        let tol = self.plunge_bound_tolerance();
        let limit = best_lb + tol * span.max(0.0);
        if limit.is_finite() {
            child_lb <= limit
        } else {
            true
        }
    }

    fn try_pop_plunge_child(&self) -> Option<space_node::NodeId> {
        let cid = self.first_live_plunge_node()?;
        if self.plunge_run < self.plunge_cadence() && self.within_plunge_tolerance(cid) {
            Some(cid)
        } else {
            None
        }
    }

    fn best_bound_dip_period(&self) -> u64 {
        if self.incumbent_state == IncumbentState::Absent {
            return 4;
        }
        let gap = self.gap_fraction();
        let stall = self.stall_factor();
        let raw = 3.0 * gap * (1.0 - 0.5 * stall);
        if !raw.is_finite() || raw >= 2.5 {
            4
        } else if raw >= 1.5 {
            3
        } else if raw >= 0.5 {
            2
        } else {
            1
        }
    }

    fn pick_best_open(&self, reason: OpenPickReason) -> Option<space_node::NodeId> {
        let dip_period = self.best_bound_dip_period();
        if self.dip_count.saturating_add(1).is_multiple_of(dip_period) {
            return self.by_lower.first().map(|k| k.id);
        }

        let candidates = [
            self.by_lower.first().map(|k| k.id),
            self.by_projection.first().map(|k| k.id),
            self.by_estimate.first().map(|k| k.id),
        ];
        let mut best_node: Option<&StoredNode> = None;
        let mut best_score = f64::INFINITY;
        for cid in candidates.into_iter().flatten() {
            let Some(node) = self.nodes.get(&cid) else {
                continue;
            };
            let score = self.live_projection_score(node, reason);
            let better = match best_node {
                None => true,
                Some(prev) => {
                    score
                        .total_cmp(&best_score)
                        .then_with(|| Reverse(node.tree.depth).cmp(&Reverse(prev.tree.depth)))
                        .then_with(|| node.id.cmp(&prev.id))
                        == std::cmp::Ordering::Less
                }
            };
            if better {
                best_node = Some(node);
                best_score = score;
            }
        }

        best_node.map(|n| n.id)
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
            policy::NodeSelectionMode::HybridPlungeEstimate => {
                if let Some(cid) = self.try_pop_plunge_child() {
                    return Some((cid, PlungePick::Plunge));
                }
                if let Some(cid) = self.first_live_plunge_node()
                    && self.within_plunge_tolerance(cid)
                {
                    return self
                        .pick_best_open(OpenPickReason::PeriodicDip)
                        .map(|id| (id, PlungePick::Dip));
                }
                self.pick_best_open(OpenPickReason::Backtrack)
                    .map(|id| (id, PlungePick::Backtrack))
            }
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
        if let Some(p_bits) = self.proj_bits.remove(&node.id) {
            self.by_projection.remove(&ProjectionKey {
                proj_bits: p_bits,
                depth: Reverse(node.tree.depth),
                lower: lower.clone(),
                id: node.id,
            });
        }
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

fn fraction_to_per_mille(frac: f64) -> u64 {
    if !frac.is_finite() || frac >= 1.0 {
        return 1_000;
    }
    if frac <= 0.0 {
        return 0;
    }
    let target = frac * 1_000.0;
    let mut lo = 0_u32;
    let mut hi = 1_000_u32;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if f64::from(mid) <= target + 0.5 {
            lo = mid;
        } else {
            hi = mid.saturating_sub(1);
        }
    }
    u64::from(lo)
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
    fn continuous_gap_aware_selection_avoids_binary_incumbent_cliffs() {
        let pol = policy::NodeSelectionPolicy {
            pre_incumbent_plunge_limit: policy::PositiveCount::const_new(4),
            ..Default::default()
        };

        let mut q = store::FrontierQueue::new(pol);
        // Absent incumbent behaves continuously with a very wide incumbent gap.
        let gap_absent = q.gap_fraction();
        let tol_absent = q.plunge_bound_tolerance();
        q.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(1_000_000.0),
            best_dual_bound: Some(0.0),
            nodes_processed: 10,
            dual_stall_epochs: 0,
        });
        let gap_huge = q.gap_fraction();
        let tol_huge = q.plunge_bound_tolerance();
        assert!((gap_absent - gap_huge).abs() < 1e-3);
        assert!((tol_absent - tol_huge).abs() < 1e-3);

        // Narrowing gap monotonically tightens plunge tolerance while dual stall also tightens it
        // once an incumbent exists.
        q.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(11.0),
            best_dual_bound: Some(10.0),
            nodes_processed: 100,
            dual_stall_epochs: 0,
        });
        let tol_narrow = q.plunge_bound_tolerance();
        assert!(tol_narrow < tol_huge);

        q.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(100.0),
            best_dual_bound: Some(10.0),
            nodes_processed: 100,
            dual_stall_epochs: 0,
        });
        let tol_wide_nostall = q.plunge_bound_tolerance();
        assert!(tol_narrow < tol_wide_nostall);
        q.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(100.0),
            best_dual_bound: Some(10.0),
            nodes_processed: 100,
            dual_stall_epochs: 12,
        });
        let tol_wide_stalled = q.plunge_bound_tolerance();
        assert!(tol_wide_stalled < tol_wide_nostall);

        // Under heavy stall at wide gap, pick_best_open favors lowest verified bound (`id 1`).
        q.push(sample_node(1, 1, 10, 100));
        q.push(sample_node(2, 3, 25, 26));
        assert_eq!(q.pop_next().expect("best bound").id.sequence(), 1);
    }

    #[test]
    fn gap_scaled_plunge_tolerance_backtracks_bad_children_and_tightens_under_narrow_gap() {
        use milp_core::{domain, problem};

        use crate::branch::trail;

        let pol = policy::NodeSelectionPolicy::default();
        let col = problem::column::Id::new(0);
        let mk_child = |seq: u32, parent: space_node::NodeId, depth: u32, lb: i128| {
            let nid = space_node::NodeId::new(0, u64::from(seq));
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
                    lower: Some(number::Rational::from(lb)),
                    estimate: number::Rational::from(lb),
                    parent_lp_obj: Some(10.0),
                },
                vec![trail::PendingBoundDelta::new(
                    col,
                    domain::Side::Lower,
                    1,
                    trail::BoxOrigin::Exact,
                )],
            )
        };

        // Wide gap (best_lb = 10, inc = 110, span = 100): child with lb = 95 exceeds tolerance
        // -> backtracks to best_lb (id 2), while lb = 70 stays within wide-gap tolerance.
        let mut q = store::FrontierQueue::new(pol);
        q.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(110.0),
            best_dual_bound: Some(10.0),
            nodes_processed: 100,
            dual_stall_epochs: 4,
        });
        q.push(sample_node(1, 0, 10, 10));
        q.push(sample_node(2, 0, 11, 11));
        let root = q.pop_next().expect("root");
        assert_eq!(root.id.sequence(), 1);
        q.push(mk_child(3, root.id, 1, 95));
        q.push(mk_child(4, root.id, 1, 98));
        assert_eq!(q.pop_next().expect("backtrack to best_lb").id.sequence(), 2);

        // Narrow gap (best_lb = 90, inc = 110, span = 20): tight tolerance rejects child at
        // 102 (60% of span) while accepting 95 (25% of span).
        let mut q_narrow = store::FrontierQueue::new(pol);
        q_narrow.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(110.0),
            best_dual_bound: Some(90.0),
            nodes_processed: 100,
            dual_stall_epochs: 0,
        });
        q_narrow.push(sample_node(1, 0, 90, 90));
        q_narrow.push(sample_node(2, 0, 91, 91));
        let root_n = q_narrow.pop_next().expect("root");
        q_narrow.push(mk_child(3, root_n.id, 1, 102));
        q_narrow.push(mk_child(4, root_n.id, 1, 105));
        assert_eq!(
            q_narrow
                .pop_next()
                .expect("narrow gap tightens past 60% span")
                .id
                .sequence(),
            2
        );

        let mut q_narrow_ok = store::FrontierQueue::new(pol);
        q_narrow_ok.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(110.0),
            best_dual_bound: Some(90.0),
            nodes_processed: 100,
            dual_stall_epochs: 0,
        });
        q_narrow_ok.push(sample_node(1, 0, 90, 90));
        q_narrow_ok.push(sample_node(2, 0, 91, 91));
        let root_ok = q_narrow_ok.pop_next().expect("root_ok");
        q_narrow_ok.push(mk_child(3, root_ok.id, 1, 95));
        q_narrow_ok.push(mk_child(4, root_ok.id, 1, 96));
        assert_eq!(
            q_narrow_ok
                .pop_next()
                .expect("narrow gap plunges within tight tol")
                .id
                .sequence(),
            3
        );

        // Wide gap + high open-queue pressure relative to processed count relaxes tolerance smoothly
        // enough to accept child lb = 95 (otherwise rejected at low pressure).
        let mut q_press = store::FrontierQueue::new(pol);
        q_press.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(110.0),
            best_dual_bound: Some(10.0),
            nodes_processed: 1,
            dual_stall_epochs: 0,
        });
        for seq in 10..60_u32 {
            q_press.push(sample_node(seq, 2, 10 + i128::from(seq), 200));
        }
        q_press.push(sample_node(1, 0, 10, 10));
        let root_p = q_press.pop_next().expect("root_p");
        q_press.push(mk_child(3, root_p.id, 1, 95));
        assert_eq!(
            q_press
                .pop_next()
                .expect("pressure relaxes plunge")
                .id
                .sequence(),
            3
        );
    }

    #[test]
    fn best_projection_continuity_across_gap_fractions_and_queue_sizes() {
        use std::collections::BTreeMap;

        let pol = policy::NodeSelectionPolicy::default();
        let gaps: [Option<f64>; 6] = [
            None,
            Some(1_000.0),
            Some(100.0),
            Some(20.0),
            Some(11.0),
            Some(10.05),
        ];
        for &inc_opt in &gaps {
            let mut prev_tol = None;
            for queue_size in [4_u32, 32, 256] {
                let mut q = store::FrontierQueue::new(pol);
                q.sync_selection_context(store::SelectionContext {
                    incumbent_obj: inc_opt,
                    best_dual_bound: Some(10.0),
                    nodes_processed: 64,
                    dual_stall_epochs: 0,
                });
                let mut live: BTreeMap<space_node::NodeId, number::Rational> = BTreeMap::new();
                for i in 0..queue_size {
                    let lb = 10_i128 + i128::from(i % 17);
                    let est = lb + i128::from((queue_size - i) % 9);
                    let node = sample_node(i + 1, (i % 6) + 1, lb, est);
                    let r_lb = number::Rational::from(lb);
                    live.insert(node.id, r_lb);
                    q.push(node);
                    assert_eq!(q.min_dual_bound(), live.values().min().cloned());
                }
                let tol = q.plunge_bound_tolerance();
                assert!(tol.is_finite() && (0.05..=0.98).contains(&tol));
                if let Some(p) = prev_tol {
                    // Larger open queue at fixed processed count never tightens plunge tolerance.
                    assert!(tol >= p - 1e-12);
                }
                prev_tol = Some(tol);

                // Re-pushing node 1 with a tighter bound updates both projection and exact min_dual_bound.
                let replacement = sample_node(1, 2, 11, 13);
                live.insert(replacement.id, number::Rational::from(11_i128));
                q.push(replacement);
                assert_eq!(q.min_dual_bound(), live.values().min().cloned());

                // Exact min_dual_bound invariant holds after batch steals and every pop.
                let stolen = q.pop_best_bound_batch(2);
                assert_eq!(stolen.len(), 2);
                for s in stolen {
                    let _ = live.remove(&s.id);
                }
                assert_eq!(q.min_dual_bound(), live.values().min().cloned());

                while let Some(popped) = q.pop_next() {
                    let _ = live.remove(&popped.id);
                    assert_eq!(q.min_dual_bound(), live.values().min().cloned());
                }
                assert!(live.is_empty());
                assert_eq!(q.min_dual_bound(), None);
            }
        }
    }

    #[test]
    fn extreme_bounds_never_poison_gap_fraction_or_projection_with_nan() {
        use milp_core::{domain, problem};

        use crate::branch::trail;

        let pol = policy::NodeSelectionPolicy::default();
        let mut q = store::FrontierQueue::new(pol);
        q.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(1e308),
            best_dual_bound: Some(-1e308),
            nodes_processed: 10,
            dual_stall_epochs: 2,
        });
        assert_eq!(q.gap_fraction(), 1.0);
        assert!(q.plunge_bound_tolerance().is_finite());

        let col = problem::column::Id::new(0);
        let root_id = space_node::NodeId::new(0, 1);
        q.push(store::StoredNode::new(
            root_id,
            store::NodeTreeMeta {
                depth: 0,
                generation: 0,
                lineage: space_node::Lineage::root(root_id),
                parent: None,
                last_branch_col: None,
            },
            store::NodeBoundMeta {
                lower: Some(number::Rational::from(-1_000_i128)),
                estimate: number::Rational::from(1_000_i128),
                parent_lp_obj: None,
            },
            Vec::new(),
        ));
        let root = q.pop_next().expect("root");
        let cid = space_node::NodeId::new(0, 2);
        q.push(store::StoredNode::new(
            cid,
            store::NodeTreeMeta {
                depth: 1,
                generation: 0,
                lineage: space_node::Lineage::root(cid),
                parent: Some(root.id),
                last_branch_col: Some(col),
            },
            store::NodeBoundMeta {
                lower: Some(number::Rational::from(0_i128)),
                estimate: number::Rational::from(10_i128),
                parent_lp_obj: Some(-1_000.0),
            },
            vec![trail::PendingBoundDelta::new(
                col,
                domain::Side::Lower,
                1,
                trail::BoxOrigin::Exact,
            )],
        ));
        // Child must NOT be rejected by a NaN tolerance.
        let popped = q.pop_next().expect("child must pop");
        assert_eq!(popped.id, cid);
    }

    #[test]
    fn pick_best_open_is_continuous_across_stall_epochs_and_set_incumbent_switch() {
        let pol = policy::NodeSelectionPolicy::default();
        let mut q = store::FrontierQueue::new(pol);
        // set_incumbent_present(On) without sync_selection_context must not jump from 1.0 to 0.25.
        assert_eq!(q.gap_fraction(), 1.0);
        q.set_incumbent_present(policy::Switch::On);
        assert_eq!(q.gap_fraction(), 1.0);

        // Verify live_projection_score decays projection weight smoothly across stall_epochs 0..=12
        // with no step jump between stall_epochs = 3 and 4.
        let n_lo = sample_node(1, 1, 10, 100);
        let n_hi = sample_node(2, 1, 20, 22);
        let mut prev_diff: Option<f64> = None;
        for stall_epochs in 0..=12_u32 {
            q.sync_selection_context(store::SelectionContext {
                incumbent_obj: Some(100.0),
                best_dual_bound: Some(10.0),
                nodes_processed: 100,
                dual_stall_epochs: stall_epochs,
            });
            let s_lo = q.live_projection_score(&n_lo, store::OpenPickReason::Backtrack);
            let s_hi = q.live_projection_score(&n_hi, store::OpenPickReason::Backtrack);
            let d_lo = q.live_projection_score(&n_lo, store::OpenPickReason::PeriodicDip);
            let d_hi = q.live_projection_score(&n_hi, store::OpenPickReason::PeriodicDip);
            assert!(s_lo.is_finite() && s_hi.is_finite() && d_lo.is_finite() && d_hi.is_finite());
            let gap_scores = s_lo - s_hi;
            if let Some(prev) = prev_diff {
                assert!(
                    gap_scores <= prev + 1e-12,
                    "stall={stall_epochs}: score advantage of lower-bound node must vary smoothly"
                );
            }
            prev_diff = Some(gap_scores);
        }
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
    fn hybrid_plunge_scores_projection_and_breaks_ties_canonically_by_depth_and_node_id() {
        let pol = policy::NodeSelectionPolicy {
            pre_incumbent_plunge_limit: policy::PositiveCount::const_new(2),
            ..Default::default()
        };
        let mut q = store::FrontierQueue::new(pol);
        // On initial dips (dip_count = 0, 1, 2), best-projection ranks `id 2` (24.25), then
        // `id 3` (44.0), then `id 1` (85.75 < `id 4`'s 171.2), before the 4th dip (`dip_count = 3`)
        // switches to best lower bound (`id 4`, lb = 8).
        q.push(sample_node(1, 1, 5, 100));
        q.push(sample_node(2, 1, 20, 25));
        q.push(sample_node(3, 4, 10, 50));
        assert_eq!(q.pop_next().unwrap().id.sequence(), 2);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 3);
        q.push(sample_node(4, 1, 8, 200));
        assert_eq!(q.pop_next().unwrap().id.sequence(), 1);
        assert_eq!(q.pop_next().unwrap().id.sequence(), 4);

        // Tied projection scores break deterministically by deepest depth, then canonical NodeId.
        let mut q_tie = store::FrontierQueue::new(pol);
        q_tie.push(sample_node(10, 1, 10, 10));
        assert_eq!(q_tie.pop_next().unwrap().id.sequence(), 10);
        q_tie.push(sample_node(11, 2, 20, 20));
        q_tie.push(sample_node(13, 5, 20, 20));
        q_tie.push(sample_node(12, 5, 20, 20));
        assert_eq!(q_tie.pop_next().unwrap().id.sequence(), 12);
        assert_eq!(q_tie.pop_next().unwrap().id.sequence(), 13);
        assert_eq!(q_tie.pop_next().unwrap().id.sequence(), 11);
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

        // With an incumbent whose gap covers the plunge, plunging follows children then sibling,
        // then backtracks cleanly to best open node across plunge depths.
        let pol_plunge = policy::NodeSelectionPolicy {
            pre_incumbent_plunge_limit: policy::PositiveCount::const_new(128),
            ..Default::default()
        };
        for plunge_depth in [1_u32, 4, 16, 64] {
            let mut q_post = store::FrontierQueue::new(pol_plunge);
            q_post.sync_selection_context(store::SelectionContext {
                incumbent_obj: Some(1_000.0),
                best_dual_bound: Some(1.0),
                nodes_processed: 100,
                dual_stall_epochs: 0,
            });
            q_post.push(sample_node(1, 0, 1, 1));
            q_post.push(sample_node(2, 0, 2, 2));
            let mut cur = q_post.pop_next().expect("best bound pop");
            assert_eq!(cur.id.sequence(), 1);
            let mut seq = 100_u32;
            let mut last_sibling = None;
            for _ in 0..plunge_depth {
                let d_next = cur.tree.depth.saturating_add(1);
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
            // The sibling spawns nothing either: the plunge backtracks to best bound (`id 2`).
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

    #[test]
    fn plunge_tolerance_and_best_bound_dip_tighten_continuously_as_gap_closes() {
        let pol = policy::NodeSelectionPolicy::default();
        let mut q = store::FrontierQueue::new(pol);
        assert_eq!(q.best_bound_dip_period(), 4);

        let mut prev_tol = f64::INFINITY;
        let mut prev_period = 4_u64;
        for best_lb in [0.0_f64, 50.0, 90.0, 99.0, 99.9] {
            q.sync_selection_context(store::SelectionContext {
                incumbent_obj: Some(100.0),
                best_dual_bound: Some(best_lb),
                nodes_processed: 100,
                dual_stall_epochs: 0,
            });
            let tol = q.plunge_bound_tolerance();
            let period = q.best_bound_dip_period();
            assert!(tol <= prev_tol + 1e-12, "tol must tighten on lb={best_lb}");
            assert!(
                period <= prev_period,
                "dip period must decrease monotonically on lb={best_lb}"
            );
            prev_tol = tol;
            prev_period = period;
            if best_lb >= 99.0 {
                assert!(
                    tol < 0.15,
                    "tight-gap plunge tolerance must drop below 0.15 (lb={best_lb}, tol={tol})"
                );
                assert_eq!(
                    period, 1,
                    "tight-gap dip period must tighten to 1 (lb={best_lb})"
                );
            }
        }

        // Stall reduces dip period smoothly at moderate gaps too.
        q.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(100.0),
            best_dual_bound: Some(40.0),
            nodes_processed: 100,
            dual_stall_epochs: 0,
        });
        let p_unstalled = q.best_bound_dip_period();
        q.sync_selection_context(store::SelectionContext {
            incumbent_obj: Some(100.0),
            best_dual_bound: Some(40.0),
            nodes_processed: 100,
            dual_stall_epochs: 20,
        });
        assert!(q.best_bound_dip_period() <= p_unstalled);
    }
}
