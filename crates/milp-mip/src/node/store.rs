//! Memory-aware search-tree node store with global lower-bound conservation.
//!
//! Stores open branch-and-bound frontier nodes keyed by worker-strided [`NodeId`], tracks
//! declared record byte footprints against [`crate::config::MemoryConfig`], switches
//! deterministically between best-bound and depth-first selection under memory pressure, and
//! enforces global dual lower-bound conservation across both open frontier nodes and paused
//! intra-epoch worker tasks.
//!
//! # References
//!
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems.
//!   Econometrica 28(3):497-520.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::model::column;
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::basis;

use crate::config;
use crate::node::{store_keys, store_ops};

const NODE_HEADER_BYTES: u64 = 128;
const BOUND_DELTA_BYTES: u64 = 24;
const LINEAGE_LINK_BYTES: u64 = 32;
const BASIS_STATUS_BYTES_PER_SLOT: u64 = 1;
const BASIS_WEIGHT_BYTES_PER_SLOT: u64 = 8;
const PAUSED_TASK_BYTES: u64 = 96;

/// Worker-strided deterministic node identifier `(worker, local_seq)`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId {
    /// Logical worker that allocated this node (`WorkerId::MAIN` for coordinator root).
    pub worker: clock::WorkerId,
    /// Monotonic sequence number assigned by `worker` within the current generation.
    pub local_seq: u64,
}

impl NodeId {
    /// Root node identifier allocated on [`clock::WorkerId::MAIN`] at sequence `0`.
    pub const ROOT: Self = Self {
        worker: clock::WorkerId::MAIN,
        local_seq: 0,
    };

    /// Creates a worker-strided node identifier.
    #[must_use]
    pub const fn new(worker: clock::WorkerId, local_seq: u64) -> Self {
        Self { worker, local_seq }
    }

    /// Maps this node id into a [`milp_core::space::node::NodeId`] for lineage construction.
    #[must_use]
    pub fn to_space_node_id(self, epoch: u32) -> space_node::NodeId {
        let hi = u64::from(self.worker.get()) << 48;
        let lo = self.local_seq & 0x0000_FFFF_FFFF_FFFF;

        space_node::NodeId::new(epoch, hi | lo)
    }
}

/// Lifecycle state of a search node inside [`NodeStore`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NodeStatus {
    /// Stored in the open frontier awaiting worker dispatch.
    Frontier,
    /// Checked out to an active intra-epoch worker task.
    Active,
    /// Held by a paused intra-epoch worker task across an epoch barrier.
    Paused,
    /// Replaced by surviving child nodes.
    Branched,
    /// Closed by infeasibility, cutoff, or integrality.
    Fathomed,
    /// Subsumed by a [`config::types::RestartScope::RestartRoot`] formulation restart.
    Subsumed,
}

/// Active frontier selection rule used by [`NodeStore`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SelectionOrder {
    /// Select open node minimizing exact lower bound (ties: deeper depth, better estimate, canonical [`NodeId`]).
    #[default]
    BestBound,
    /// Select deepest open node first under memory pressure or plunging (ties: better estimate, smaller bound, canonical [`NodeId`]).
    SoftDfs,
}

/// Boundary rule when pruning nodes against an active objective cutoff.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CutPruneMode {
    /// Prune only nodes with lower bound strictly above `cutoff` (keep ties for later levels).
    StrictlyAbove,
    /// Prune nodes with lower bound at or above `cutoff` (ties already settled).
    AtOrAbove,
}

/// Strategy override when popping a node from [`NodeStore`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PopStrategy {
    /// Follow the store's active [`SelectionOrder`] policy.
    #[default]
    Policy,
    /// Temporarily plunge deepest-first (best estimate) while updating memory-pressure policy cleanly.
    Plunge,
    /// Temporarily plunge deepest-first preferring upward (`up`) children when seeking a first incumbent.
    PlungeUp,
}

/// Single branching/domain bound delta stored along a queued node's path.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeBoundDelta {
    /// Target column identifier.
    pub column: column::Id,
    /// Tightened bound side.
    pub side: domain::Side,
    /// Tightened exact integer bound value.
    pub value: i64,
    /// Decision depth at which this delta was introduced (`0` when unspecified).
    pub depth: u32,
}

impl NodeBoundDelta {
    /// Creates a bound delta `(column, side, value)`.
    #[must_use]
    pub const fn new(column: column::Id, side: domain::Side, value: i64) -> Self {
        Self {
            column,
            side,
            value,
            depth: 0,
        }
    }

    /// Attaches the decision depth at which this delta was introduced.
    #[must_use]
    pub const fn with_depth(mut self, depth: u32) -> Self {
        self.depth = depth;
        self
    }

    pub(crate) fn resolved_depth(self, idx: usize, prev_depth: u32, node_depth: u32) -> u32 {
        let raw = if self.depth > 0 {
            self.depth
        } else {
            u32::try_from(idx.saturating_add(1))
                .unwrap_or(node_depth)
                .min(node_depth)
        };

        raw.max(prev_depth).min(node_depth)
    }
}

/// Dual bound and steering estimate stored inside [`NodeRecord`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NodeBound {
    /// Exact dual lower bound inherited or computed for this node (`None` represents `-inf`).
    pub lower: Option<number::Rational>,
    /// Floating-point pseudo-objective estimate used purely for steering/plunging.
    pub estimate: f64,
}

/// Tree position, generation, ancestry lineage, and lifecycle state inside [`NodeRecord`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeTreeMeta {
    /// Tree depth below root (`0` at root).
    pub depth: u32,
    /// Formulation restart generation in which this node was created or refreshed.
    pub generation: u16,
    /// Persistent shared ancestry lineage.
    pub lineage: space_node::Lineage,
    /// Current lifecycle state.
    pub status: NodeStatus,
}

/// Branching bound deltas and optional warm-start LP basis inside [`NodeRecord`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NodePayload {
    /// Path bound tightenings from the current root generation down to this node.
    pub deltas: Vec<NodeBoundDelta>,
    /// Optional warm-start LP basis snapshot.
    pub basis: Option<basis::BasisSnapshot>,
}

/// Stored open node record inside [`NodeStore`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NodeRecord {
    /// Unique worker-strided identifier.
    pub id: NodeId,
    /// Exact dual lower bound and pseudo-objective steering estimate.
    pub bound: NodeBound,
    /// Tree depth, restart generation, shared ancestry lineage, and status.
    pub tree: NodeTreeMeta,
    /// Path bound tightenings and optional warm-start LP basis snapshot.
    pub payload: NodePayload,
}

impl NodeRecord {
    /// Constructs a new open frontier [`NodeRecord`].
    #[must_use]
    pub fn new(
        id: NodeId,
        lower_bound: Option<number::Rational>,
        estimate: f64,
        depth: u32,
        generation: u16,
        lineage: space_node::Lineage,
        deltas: Vec<NodeBoundDelta>,
    ) -> Self {
        Self {
            id,
            bound: NodeBound {
                lower: lower_bound,
                estimate,
            },
            tree: NodeTreeMeta {
                depth,
                generation,
                lineage,
                status: NodeStatus::Frontier,
            },
            payload: NodePayload {
                deltas,
                basis: None,
            },
        }
    }

    /// Attaches an optional warm-start [`basis::BasisSnapshot`] according to memory policy.
    #[must_use]
    pub fn with_basis(mut self, snapshot: Option<basis::BasisSnapshot>) -> Self {
        self.payload.basis = snapshot;
        self
    }

    /// Computes deterministic declared byte footprint for this node record.
    #[must_use]
    pub fn declared_bytes(&self) -> u64 {
        let delta_bytes = u64::try_from(self.payload.deltas.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(BOUND_DELTA_BYTES);
        let link_bytes = u64::try_from(self.tree.lineage.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(LINEAGE_LINK_BYTES);
        let basis_bytes = self.payload.basis.as_ref().map_or(0, |snap| {
            let (statuses, weights) = snap.footprint();
            u64::from(statuses)
                .saturating_mul(BASIS_STATUS_BYTES_PER_SLOT)
                .saturating_add(u64::from(weights).saturating_mul(BASIS_WEIGHT_BYTES_PER_SLOT))
        });

        NODE_HEADER_BYTES
            .saturating_add(delta_bytes)
            .saturating_add(link_bytes)
            .saturating_add(basis_bytes)
    }
}

/// Kind of intra-epoch node-owning task paused across an epoch barrier.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PausedTaskKind {
    /// Node LP solve yielding mid-chunk.
    NodeLp,
    /// Shallow strong-branching probe batch yielding mid-scan.
    StrongBranching,
    /// Disjunctive cut separation yielding mid-loop.
    Cglp,
}

/// Paused intra-epoch worker task whose node lower bound contributes to global dual bound
/// conservation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PausedTask {
    /// Worker holding this paused task.
    pub worker: clock::WorkerId,
    /// Owned node identifier.
    pub node_id: NodeId,
    /// Exact dual lower bound on the paused node (`None` represents `-inf`).
    pub lower_bound: Option<number::Rational>,
    /// Depth of the paused node.
    pub depth: u32,
    /// Restart generation in which the paused node was opened.
    pub generation: u16,
    /// Task category.
    pub kind: PausedTaskKind,
    /// Declared byte footprint of the paused task state.
    pub declared_bytes: u64,
}

impl PausedTask {
    /// Creates a paused node-owning task record.
    #[must_use]
    pub fn new(
        worker: clock::WorkerId,
        node_id: NodeId,
        lower_bound: Option<number::Rational>,
        depth: u32,
        generation: u16,
        kind: PausedTaskKind,
    ) -> Self {
        Self {
            worker,
            node_id,
            lower_bound,
            depth,
            generation,
            kind,
            declared_bytes: PAUSED_TASK_BYTES,
        }
    }
}

/// Deterministic worker-local sequence allocator for strided [`NodeId`] generation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerNodeAllocator {
    worker: clock::WorkerId,
    next_seq: u64,
}

impl WorkerNodeAllocator {
    /// Creates an allocator for `worker` starting at `start_seq`.
    #[must_use]
    pub const fn new(worker: clock::WorkerId, start_seq: u64) -> Self {
        Self {
            worker,
            next_seq: start_seq,
        }
    }

    /// Allocates the next deterministic [`NodeId`] for this worker.
    pub fn next_id(&mut self) -> NodeId {
        let id = NodeId::new(self.worker, self.next_seq);
        self.next_seq = self.next_seq.saturating_add(1);
        id
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct FrontierQueues {
    pub(super) frontier: BTreeMap<NodeId, NodeRecord>,
    pub(super) best_bound_idx: BTreeSet<store_keys::BestBoundKey>,
    pub(super) soft_dfs_idx: BTreeSet<store_keys::SoftDfsKey>,
    pub(super) plunge_up_idx: BTreeSet<store_keys::PlungeUpKey>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct InFlightNodes {
    pub(super) active: BTreeMap<NodeId, NodeRecord>,
    pub(super) paused: BTreeMap<clock::WorkerId, PausedTask>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct StoreBounds {
    pub(super) order: SelectionOrder,
    pub(super) published_global_lb: Option<number::Rational>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct StoreAccounting {
    pub(super) tree_bytes: u64,
    pub(super) peak_bytes: u64,
    pub(super) generation: u16,
    pub(super) plunge_switches: u64,
}

/// Memory-aware open-node frontier and paused-task store conserving the global dual lower bound.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct NodeStore {
    pub(super) queues: FrontierQueues,
    pub(super) in_flight: InFlightNodes,
    pub(super) bounds: StoreBounds,
    pub(super) accounting: StoreAccounting,
}

impl Default for NodeStore {
    fn default() -> Self {
        Self::new()
    }
}

impl NodeStore {
    /// Creates an empty [`NodeStore`] in [`SelectionOrder::BestBound`] mode.
    #[must_use]
    pub fn new() -> Self {
        Self {
            queues: FrontierQueues::default(),
            in_flight: InFlightNodes::default(),
            bounds: StoreBounds::default(),
            accounting: StoreAccounting::default(),
        }
    }

    /// Returns the active node selection rule ([`SelectionOrder::BestBound`] or [`SelectionOrder::SoftDfs`]).
    #[must_use]
    pub const fn selection_order(&self) -> SelectionOrder {
        self.bounds.order
    }

    /// Returns the number of queued open frontier nodes.
    #[must_use]
    pub fn frontier_len(&self) -> usize {
        self.queues.frontier.len()
    }

    /// Returns the number of currently active checked-out nodes.
    #[must_use]
    pub fn active_len(&self) -> usize {
        self.in_flight.active.len()
    }

    /// Returns the number of paused intra-epoch tasks holding open nodes.
    #[must_use]
    pub fn paused_len(&self) -> usize {
        self.in_flight.paused.len()
    }

    /// Returns `true` when frontier, active, and paused sets are all empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queues.frontier.is_empty()
            && self.in_flight.active.is_empty()
            && self.in_flight.paused.is_empty()
    }

    /// Returns declared live tree bytes across frontier, active, and paused records.
    #[must_use]
    pub const fn tree_bytes(&self) -> u64 {
        self.accounting.tree_bytes
    }

    /// Returns peak declared tree bytes observed so far.
    #[must_use]
    pub const fn peak_bytes(&self) -> u64 {
        self.accounting.peak_bytes
    }

    /// Returns how many times memory pressure triggered a switch to depth-first selection.
    #[must_use]
    pub const fn plunge_switches(&self) -> u64 {
        self.accounting.plunge_switches
    }

    /// Returns the current formulation restart generation.
    #[must_use]
    pub const fn generation(&self) -> u16 {
        self.accounting.generation
    }

    /// Returns `true` if declared [`Self::tree_bytes`] meets or exceeds the configured hard limit.
    #[must_use]
    pub const fn is_over_hard_limit(&self, memory: &config::MemoryConfig) -> bool {
        self.accounting.tree_bytes >= memory.limit.bytes()
    }

    /// Returns the minimum exact lower bound across all open frontier, active, and paused nodes
    /// (`None` if the store is empty or any open node still has an unproven `-inf` lower bound).
    #[must_use]
    pub fn min_open_lower_bound(&self) -> Option<number::Rational> {
        match self.open_lower_bound_status() {
            store_ops::OpenLowerBound::OpenFinite(lb) => Some(lb),
            store_ops::OpenLowerBound::EmptyTree | store_ops::OpenLowerBound::OpenUnproven => None,
        }
    }

    /// Returns the published global dual lower bound obeying `GlobalLowerBoundConservation`.
    #[must_use]
    pub fn global_lower_bound(&self) -> Option<number::Rational> {
        match self.open_lower_bound_status() {
            store_ops::OpenLowerBound::OpenUnproven => None,
            store_ops::OpenLowerBound::OpenFinite(min_open) => Some(
                self.bounds
                    .published_global_lb
                    .as_ref()
                    .filter(|sealed| **sealed > min_open)
                    .cloned()
                    .unwrap_or(min_open),
            ),
            store_ops::OpenLowerBound::EmptyTree => self.bounds.published_global_lb.clone(),
        }
    }

    /// Pushes an open frontier node into the store, applying `memory` basis-retention rules and
    /// updating declared bytes and selection order.
    pub fn push_frontier(&mut self, mut node: NodeRecord, memory: &config::MemoryConfig) {
        node.tree.status = NodeStatus::Frontier;
        if !self.should_retain_basis(memory) {
            node.payload.basis = None;
        }
        let bytes = node.declared_bytes();
        let b_key = store_keys::best_bound_key(&node);
        let d_key = store_keys::soft_dfs_key(&node);
        let u_key = store_keys::plunge_up_key(&node);
        if let Some(prev) = self.queues.frontier.insert(node.id, node) {
            self.queues
                .best_bound_idx
                .remove(&store_keys::best_bound_key(&prev));
            self.queues
                .soft_dfs_idx
                .remove(&store_keys::soft_dfs_key(&prev));
            self.queues
                .plunge_up_idx
                .remove(&store_keys::plunge_up_key(&prev));
            self.sub_bytes(prev.declared_bytes());
        }
        self.queues.best_bound_idx.insert(b_key);
        self.queues.soft_dfs_idx.insert(d_key);
        self.queues.plunge_up_idx.insert(u_key);
        self.add_bytes(bytes);
        self.update_selection_order(memory);
    }

    /// Pops the next frontier node according to [`Self::selection_order`], moving it into the
    /// active set and returning a clone.
    pub fn pop_next(&mut self, memory: &config::MemoryConfig) -> Option<NodeRecord> {
        self.pop_next_with(memory, PopStrategy::Policy)
    }

    /// Pops the next frontier node using `strategy`, moving it into the active set and returning a
    /// clone while keeping memory-pressure tracking current.
    pub fn pop_next_with(
        &mut self,
        memory: &config::MemoryConfig,
        strategy: PopStrategy,
    ) -> Option<NodeRecord> {
        self.update_selection_order(memory);
        let chosen_id = match strategy {
            PopStrategy::Policy => self.pick_next_id_with(self.bounds.order)?,
            PopStrategy::Plunge => self.pick_next_id_with(SelectionOrder::SoftDfs)?,
            PopStrategy::PlungeUp => self.queues.plunge_up_idx.first().map(|k| k.id.0)?,
        };
        let mut node = self.queues.frontier.remove(&chosen_id)?;
        self.queues
            .best_bound_idx
            .remove(&store_keys::best_bound_key(&node));
        self.queues
            .soft_dfs_idx
            .remove(&store_keys::soft_dfs_key(&node));
        self.queues
            .plunge_up_idx
            .remove(&store_keys::plunge_up_key(&node));
        node.tree.status = NodeStatus::Active;
        let cloned = node.clone();
        self.in_flight.active.insert(node.id, node);

        Some(cloned)
    }

    /// Marks an active node as branched/fathomed and removes it from the active set, releasing its
    /// declared bytes.
    pub fn complete_active(&mut self, node_id: NodeId) -> Option<NodeRecord> {
        let node = self.complete_active_deferred(node_id)?;
        self.recompute_global_lb(None);

        Some(node)
    }

    /// Removes a completed active node without recomputing `published_global_lb` yet (used inside
    /// atomic epoch barrier reduction after all spawned/returned replacements are inserted).
    pub(crate) fn complete_active_deferred(&mut self, node_id: NodeId) -> Option<NodeRecord> {
        let mut node = self.in_flight.active.remove(&node_id)?;
        self.sub_bytes(node.declared_bytes());
        node.tree.status = NodeStatus::Fathomed;

        Some(node)
    }

    /// Returns an active node back to the open frontier (for example, on an unsplit yield).
    pub fn return_active(&mut self, node_id: NodeId, memory: &config::MemoryConfig) -> bool {
        let Some(mut node) = self.in_flight.active.remove(&node_id) else {
            return false;
        };
        self.sub_bytes(node.declared_bytes());
        node.tree.status = NodeStatus::Frontier;
        self.push_frontier(node, memory);

        true
    }

    /// Registers or updates a paused intra-epoch task holding an open node across an epoch barrier.
    pub fn record_paused(&mut self, task: PausedTask) {
        self.record_paused_deferred(task);
        self.recompute_global_lb(None);
    }

    pub(crate) fn record_paused_deferred(&mut self, task: PausedTask) {
        if let Some(mut node) = self.in_flight.active.remove(&task.node_id) {
            self.sub_bytes(node.declared_bytes());
            node.tree.status = NodeStatus::Paused;
        }
        if let Some(prev) = self.in_flight.paused.insert(task.worker, task.clone()) {
            self.sub_bytes(prev.declared_bytes);
        }
        self.add_bytes(task.declared_bytes);
    }

    /// Moves a paused task back into the active set when resumed by a worker, conserving
    /// `published_global_lb` without advancing it prematurely.
    pub fn resume_paused(
        &mut self,
        worker: clock::WorkerId,
        mut node: NodeRecord,
    ) -> Option<PausedTask> {
        let task = self.in_flight.paused.remove(&worker)?;
        self.sub_bytes(task.declared_bytes);
        node.tree.status = NodeStatus::Active;
        let bytes = node.declared_bytes();
        if let Some(prev) = self.in_flight.active.insert(node.id, node) {
            self.sub_bytes(prev.declared_bytes());
        }
        self.add_bytes(bytes);

        Some(task)
    }
}
