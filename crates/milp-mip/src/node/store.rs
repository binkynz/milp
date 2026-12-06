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

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet};

use milp_core::model::column;
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::basis;

use crate::config;
use crate::config::types;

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
    /// Subsumed by a [`types::RestartScope::RestartRoot`] formulation restart.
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
}

impl NodeBoundDelta {
    /// Creates a bound delta `(column, side, value)`.
    #[must_use]
    pub const fn new(column: column::Id, side: domain::Side, value: i64) -> Self {
        Self {
            column,
            side,
            value,
        }
    }
}

/// Stored open node record inside [`NodeStore`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NodeRecord {
    /// Unique worker-strided identifier.
    pub id: NodeId,
    /// Exact dual lower bound inherited or computed for this node.
    pub lower_bound: number::Rational,
    /// Floating-point pseudo-objective estimate used purely for steering/plunging.
    pub estimate: f64,
    /// Tree depth below root (`0` at root).
    pub depth: u32,
    /// Formulation restart generation in which this node was created or refreshed.
    pub generation: u16,
    /// Persistent shared ancestry lineage.
    pub lineage: space_node::Lineage,
    /// Path bound tightenings from the current root generation down to this node.
    pub deltas: Vec<NodeBoundDelta>,
    /// Optional warm-start LP basis snapshot.
    pub basis: Option<basis::BasisSnapshot>,
    /// Current lifecycle state.
    pub status: NodeStatus,
}

impl NodeRecord {
    /// Constructs a new open frontier [`NodeRecord`].
    #[must_use]
    pub fn new(
        id: NodeId,
        lower_bound: number::Rational,
        estimate: f64,
        depth: u32,
        generation: u16,
        lineage: space_node::Lineage,
        deltas: Vec<NodeBoundDelta>,
    ) -> Self {
        Self {
            id,
            lower_bound,
            estimate,
            depth,
            generation,
            lineage,
            deltas,
            basis: None,
            status: NodeStatus::Frontier,
        }
    }

    /// Attaches an optional warm-start [`basis::BasisSnapshot`] according to memory policy.
    #[must_use]
    pub fn with_basis(mut self, snapshot: Option<basis::BasisSnapshot>) -> Self {
        self.basis = snapshot;
        self
    }

    /// Computes deterministic declared byte footprint for this node record.
    #[must_use]
    pub fn declared_bytes(&self) -> u64 {
        let delta_bytes = u64::try_from(self.deltas.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(BOUND_DELTA_BYTES);
        let link_bytes = u64::try_from(self.lineage.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(LINEAGE_LINK_BYTES);
        let basis_bytes = self.basis.as_ref().map_or(0, |snap| {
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
    /// Exact dual lower bound on the paused node.
    pub lower_bound: number::Rational,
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
        lower_bound: number::Rational,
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

#[derive(Clone, Copy, Debug)]
struct EstimateKey(f64);

impl PartialEq for EstimateKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for EstimateKey {}

impl PartialOrd for EstimateKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for EstimateKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct BestBoundKey {
    lower_bound: number::Rational,
    depth: Reverse<u32>,
    estimate: EstimateKey,
    id: NodeId,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SoftDfsKey {
    depth: Reverse<u32>,
    estimate: EstimateKey,
    lower_bound: number::Rational,
    id: Reverse<NodeId>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PlungeUpKey {
    depth: Reverse<u32>,
    id: Reverse<NodeId>,
    estimate: EstimateKey,
    lower_bound: number::Rational,
}

fn best_bound_key(node: &NodeRecord) -> BestBoundKey {
    BestBoundKey {
        lower_bound: node.lower_bound.clone(),
        depth: Reverse(node.depth),
        estimate: EstimateKey(node.estimate),
        id: node.id,
    }
}

fn soft_dfs_key(node: &NodeRecord) -> SoftDfsKey {
    SoftDfsKey {
        depth: Reverse(node.depth),
        estimate: EstimateKey(node.estimate),
        lower_bound: node.lower_bound.clone(),
        id: Reverse(node.id),
    }
}

fn plunge_up_key(node: &NodeRecord) -> PlungeUpKey {
    PlungeUpKey {
        depth: Reverse(node.depth),
        id: Reverse(node.id),
        estimate: EstimateKey(node.estimate),
        lower_bound: node.lower_bound.clone(),
    }
}

#[derive(Clone, Debug, Default)]
struct FrontierQueues {
    frontier: BTreeMap<NodeId, NodeRecord>,
    best_bound_idx: BTreeSet<BestBoundKey>,
    soft_dfs_idx: BTreeSet<SoftDfsKey>,
    plunge_up_idx: BTreeSet<PlungeUpKey>,
}

#[derive(Clone, Debug, Default)]
struct InFlightNodes {
    active: BTreeMap<NodeId, NodeRecord>,
    paused: BTreeMap<clock::WorkerId, PausedTask>,
}

#[derive(Clone, Debug, Default)]
struct StoreBounds {
    order: SelectionOrder,
    published_global_lb: Option<number::Rational>,
}

#[derive(Clone, Copy, Debug, Default)]
struct StoreAccounting {
    tree_bytes: u64,
    peak_bytes: u64,
    generation: u16,
    plunge_switches: u64,
}

/// Memory-aware open-node frontier and paused-task store conserving the global dual lower bound.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct NodeStore {
    queues: FrontierQueues,
    in_flight: InFlightNodes,
    bounds: StoreBounds,
    accounting: StoreAccounting,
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

    /// Returns the minimum exact lower bound across all open frontier, active, and paused nodes.
    #[must_use]
    pub fn min_open_lower_bound(&self) -> Option<number::Rational> {
        self.queues
            .best_bound_idx
            .first()
            .map(|k| &k.lower_bound)
            .into_iter()
            .chain(self.in_flight.active.values().map(|n| &n.lower_bound))
            .chain(self.in_flight.paused.values().map(|t| &t.lower_bound))
            .min()
            .cloned()
    }

    /// Returns the published global dual lower bound obeying `GlobalLowerBoundConservation`.
    #[must_use]
    pub fn global_lower_bound(&self) -> Option<number::Rational> {
        match (
            &self.bounds.published_global_lb,
            self.min_open_lower_bound(),
        ) {
            (Some(sealed), Some(min_open)) => Some(sealed.clone().max(min_open)),
            (Some(sealed), None) => Some(sealed.clone()),
            (None, min_open) => min_open,
        }
    }

    /// Pushes an open frontier node into the store, applying `memory` basis-retention rules and
    /// updating declared bytes and selection order.
    pub fn push_frontier(&mut self, mut node: NodeRecord, memory: &config::MemoryConfig) {
        node.status = NodeStatus::Frontier;
        if !self.should_retain_basis(memory) {
            node.basis = None;
        }
        let bytes = node.declared_bytes();
        let b_key = best_bound_key(&node);
        let d_key = soft_dfs_key(&node);
        let u_key = plunge_up_key(&node);
        if let Some(prev) = self.queues.frontier.insert(node.id, node) {
            self.queues.best_bound_idx.remove(&best_bound_key(&prev));
            self.queues.soft_dfs_idx.remove(&soft_dfs_key(&prev));
            self.queues.plunge_up_idx.remove(&plunge_up_key(&prev));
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
        self.queues.best_bound_idx.remove(&best_bound_key(&node));
        self.queues.soft_dfs_idx.remove(&soft_dfs_key(&node));
        self.queues.plunge_up_idx.remove(&plunge_up_key(&node));
        node.status = NodeStatus::Active;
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
        node.status = NodeStatus::Fathomed;

        Some(node)
    }

    /// Returns an active node back to the open frontier (for example, on an unsplit yield).
    pub fn return_active(&mut self, node_id: NodeId, memory: &config::MemoryConfig) -> bool {
        let Some(mut node) = self.in_flight.active.remove(&node_id) else {
            return false;
        };
        self.sub_bytes(node.declared_bytes());
        node.status = NodeStatus::Frontier;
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
            node.status = NodeStatus::Paused;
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
        node.status = NodeStatus::Active;
        let bytes = node.declared_bytes();
        if let Some(prev) = self.in_flight.active.insert(node.id, node) {
            self.sub_bytes(prev.declared_bytes());
        }
        self.add_bytes(bytes);

        Some(task)
    }

    /// Moves a paused task back into the open frontier (e.g., on restart or cancellation),
    /// conserving `published_global_lb`.
    pub fn return_paused_to_frontier(
        &mut self,
        worker: clock::WorkerId,
        mut node: NodeRecord,
        memory: &config::MemoryConfig,
    ) -> Option<PausedTask> {
        let task = self.in_flight.paused.remove(&worker)?;
        self.sub_bytes(task.declared_bytes);
        node.status = NodeStatus::Frontier;
        self.push_frontier(node, memory);

        Some(task)
    }

    /// Clears and returns a worker's paused task when resumed or completed.
    pub fn take_paused(&mut self, worker: clock::WorkerId) -> Option<PausedTask> {
        let task = self.in_flight.paused.remove(&worker)?;
        self.sub_bytes(task.declared_bytes);
        self.recompute_global_lb(None);

        Some(task)
    }

    /// Prunes all frontier and paused nodes dominated by `cutoff`, returning the count pruned and
    /// conserving the global lower bound.
    pub fn prune_above(&mut self, cutoff: &number::Rational, prune_equal: bool) -> usize {
        self.prune_above_collecting(cutoff, prune_equal).len()
    }

    /// Prunes all frontier and paused nodes dominated by `cutoff`, returning the pruned [`NodeId`]s
    /// in deterministic order while conserving the global lower bound.
    pub fn prune_above_collecting(
        &mut self,
        cutoff: &number::Rational,
        prune_equal: bool,
    ) -> Vec<NodeId> {
        let is_dominated = |lb: &number::Rational| -> bool {
            if prune_equal {
                lb >= cutoff
            } else {
                lb > cutoff
            }
        };

        let mut drop_frontier: Vec<NodeId> = self
            .queues
            .best_bound_idx
            .iter()
            .rev()
            .take_while(|k| is_dominated(&k.lower_bound))
            .map(|k| k.id)
            .collect();
        drop_frontier.sort();
        let mut pruned_ids = Vec::with_capacity(drop_frontier.len());
        for id in drop_frontier {
            if let Some(node) = self.queues.frontier.remove(&id) {
                self.queues.best_bound_idx.remove(&best_bound_key(&node));
                self.queues.soft_dfs_idx.remove(&soft_dfs_key(&node));
                self.queues.plunge_up_idx.remove(&plunge_up_key(&node));
                self.sub_bytes(node.declared_bytes());
                pruned_ids.push(id);
            }
        }

        let drop_paused: Vec<clock::WorkerId> = self
            .in_flight
            .paused
            .iter()
            .filter(|(_, task)| is_dominated(&task.lower_bound))
            .map(|(&w, _)| w)
            .collect();
        for w in drop_paused {
            if let Some(task) = self.in_flight.paused.remove(&w) {
                self.sub_bytes(task.declared_bytes);
                pruned_ids.push(task.node_id);
            }
        }

        self.recompute_global_lb(Some(cutoff));

        pruned_ids
    }

    /// Recomputes and returns the conserved global lower bound using optional `incumbent_bound`
    /// when no open or paused nodes remain.
    pub fn conserve_global_lower_bound(
        &mut self,
        incumbent_bound: Option<&number::Rational>,
    ) -> Option<number::Rational> {
        self.recompute_global_lb(incumbent_bound);
        self.bounds.published_global_lb.clone()
    }

    /// Applies a search-tree restart transition (`CleanFrontier` or `RestartRoot`), returning the
    /// number of nodes subsumed or refreshed.
    pub fn apply_restart(
        &mut self,
        scope: types::RestartScope,
        memory: &config::MemoryConfig,
        incumbent_bound: Option<&number::Rational>,
    ) -> usize {
        self.recompute_global_lb(incumbent_bound);
        self.accounting.generation = self.accounting.generation.saturating_add(1);

        match scope {
            types::RestartScope::CleanFrontier => {
                let mut touched = 0_usize;
                for node in self.queues.frontier.values_mut() {
                    node.generation = self.accounting.generation;
                    touched = touched.saturating_add(1);
                }
                for task in self.in_flight.paused.values_mut() {
                    task.generation = self.accounting.generation;
                    touched = touched.saturating_add(1);
                }
                touched
            }
            types::RestartScope::RestartRoot => {
                let subsumed = self
                    .queues
                    .frontier
                    .len()
                    .saturating_add(self.in_flight.paused.len())
                    .saturating_add(self.in_flight.active.len());
                let conserved_lb = self
                    .bounds
                    .published_global_lb
                    .clone()
                    .or_else(|| incumbent_bound.cloned())
                    .unwrap_or_else(number::Rational::zero);

                self.queues.frontier.clear();
                self.queues.best_bound_idx.clear();
                self.queues.soft_dfs_idx.clear();
                self.queues.plunge_up_idx.clear();
                self.in_flight.active.clear();
                self.in_flight.paused.clear();
                self.accounting.tree_bytes = 0;

                let root = NodeRecord::new(
                    NodeId::new(
                        clock::WorkerId::MAIN,
                        u64::from(self.accounting.generation) << 32,
                    ),
                    conserved_lb,
                    0.0,
                    0,
                    self.accounting.generation,
                    space_node::Lineage::default(),
                    Vec::new(),
                );
                self.push_frontier(root, memory);
                subsumed
            }
        }
    }

    /// Returns whether warm-start basis snapshots should be kept given current declared bytes.
    #[must_use]
    pub fn should_retain_basis(&self, memory: &config::MemoryConfig) -> bool {
        match memory.warm_retention {
            types::WarmBasisPolicy::Always => true,
            types::WarmBasisPolicy::Never => false,
            types::WarmBasisPolicy::BelowSoft => self.accounting.tree_bytes <= memory.soft_bytes(),
        }
    }

    fn pick_next_id_with(&self, order: SelectionOrder) -> Option<NodeId> {
        match order {
            SelectionOrder::BestBound => self.queues.best_bound_idx.first().map(|k| k.id),
            SelectionOrder::SoftDfs => self.queues.soft_dfs_idx.first().map(|k| k.id.0),
        }
    }

    fn update_selection_order(&mut self, memory: &config::MemoryConfig) {
        let soft = memory.soft_bytes();
        match (self.bounds.order, memory.switch_policy) {
            (_, types::DfsSwitchPolicy::Off) => {
                self.bounds.order = SelectionOrder::BestBound;
            }
            (
                SelectionOrder::BestBound,
                types::DfsSwitchPolicy::OneWay | types::DfsSwitchPolicy::Hysteretic,
            ) if self.accounting.tree_bytes > soft => {
                self.bounds.order = SelectionOrder::SoftDfs;
                self.accounting.plunge_switches = self.accounting.plunge_switches.saturating_add(1);
            }
            (SelectionOrder::SoftDfs, types::DfsSwitchPolicy::Hysteretic)
                if self.accounting.tree_bytes < soft / 2 =>
            {
                self.bounds.order = SelectionOrder::BestBound;
            }
            _ => {}
        }
    }

    fn add_bytes(&mut self, bytes: u64) {
        self.accounting.tree_bytes = self.accounting.tree_bytes.saturating_add(bytes);
        if self.accounting.tree_bytes > self.accounting.peak_bytes {
            self.accounting.peak_bytes = self.accounting.tree_bytes;
        }
    }

    fn sub_bytes(&mut self, bytes: u64) {
        self.accounting.tree_bytes = self.accounting.tree_bytes.saturating_sub(bytes);
    }

    fn recompute_global_lb(&mut self, incumbent_bound: Option<&number::Rational>) {
        let candidate = match (self.min_open_lower_bound(), incumbent_bound) {
            (Some(min_open), Some(inc)) => Some(min_open.min(inc.clone())),
            (Some(min_open), None) => Some(min_open),
            (None, Some(inc)) => Some(inc.clone()),
            (None, None) => None,
        };
        if let Some(next_lb) = candidate {
            let tighter = self
                .bounds
                .published_global_lb
                .as_ref()
                .is_none_or(|cur| next_lb > *cur);
            if tighter {
                self.bounds.published_global_lb = Some(next_lb);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::space::node as space_node;
    use milp_exact::number;

    use crate::config;
    use crate::config::types;
    use crate::node::store;

    #[test]
    fn global_lower_bound_conserves_across_frontier_and_paused_tasks() {
        let mem = config::MemoryConfig::default();
        let mut s = store::NodeStore::new();

        let n1 = store::NodeRecord::new(
            store::NodeId::new(clock::WorkerId::new(0), 1),
            number::Rational::from(10),
            10.0,
            1,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        );
        let n2 = store::NodeRecord::new(
            store::NodeId::new(clock::WorkerId::new(1), 1),
            number::Rational::from(6),
            6.0,
            2,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        );
        s.push_frontier(n1, &mem);
        s.push_frontier(n2, &mem);
        assert_eq!(s.global_lower_bound(), Some(number::Rational::from(6)));

        // Pop the lb=6 node onto worker 1 and pause it: global_lb MUST remain 6, NOT jump to 10!
        let popped = s.pop_next(&mem).unwrap();
        assert_eq!(popped.lower_bound, number::Rational::from(6));
        s.record_paused(store::PausedTask::new(
            clock::WorkerId::new(1),
            popped.id,
            popped.lower_bound,
            popped.depth,
            0,
            store::PausedTaskKind::NodeLp,
        ));
        assert_eq!(s.global_lower_bound(), Some(number::Rational::from(6)));
        assert_eq!(s.paused_len(), 1);

        // Once the paused task is taken and completed, global_lb advances to 10.
        let resumed = s.take_paused(clock::WorkerId::new(1)).unwrap();
        assert_eq!(resumed.node_id, popped.id);
        assert_eq!(s.global_lower_bound(), Some(number::Rational::from(10)));
    }

    #[test]
    fn memory_pressure_switches_to_soft_dfs_and_restart_conserves_bound() {
        let mut mem = config::MemoryConfig {
            limit: types::TreeMemoryLimit::new(1_024).unwrap(),
            soft_per_mille: types::PerMille::new(250).unwrap(),
            switch_policy: types::DfsSwitchPolicy::Hysteretic,
            ..config::MemoryConfig::default()
        };
        let _ = &mut mem;

        let mut s = store::NodeStore::new();
        for seq in 1..=5_u32 {
            let n = store::NodeRecord::new(
                store::NodeId::new(clock::WorkerId::MAIN, u64::from(seq)),
                number::Rational::from(i128::from(seq)),
                f64::from(seq),
                seq,
                0,
                space_node::Lineage::default(),
                Vec::new(),
            );
            s.push_frontier(n, &mem);
        }

        assert_eq!(s.selection_order(), store::SelectionOrder::SoftDfs);
        assert!(s.plunge_switches() >= 1);

        // RestartRoot subsumes all nodes into a single root carrying conserved lb=1.
        let subsumed = s.apply_restart(
            types::RestartScope::RestartRoot,
            &mem,
            Some(&number::Rational::from(100)),
        );
        assert_eq!(subsumed, 5);
        assert_eq!(s.frontier_len(), 1);
        assert_eq!(s.global_lower_bound(), Some(number::Rational::from(1)));
    }
}
