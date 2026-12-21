//! Deterministic open-node frontier storage supporting best-bound, best-estimate, continuous
//! gap-aware best-projection/plunging hybrid selection, and memory-pressure DFS switching while
//! tracking the exact global lower bound.
//!
//! Plunging follows Achterberg (2007), *Constraint Integer Programming*, PhD thesis, TU Berlin,
//! Chapter 6, combined with best-projection scoring (Forrest, J. J. H., Hirst, J. P. H., & Tomlin,
//! J. A. (1974). Practical solution of large mixed integer programming problems with UMPIRE.
//! Management Science 20(5):736-773) and continuous gap-scaled plunge bound tolerances.

use std::cmp::Reverse;

use milp_exact::number;
use milp_model::kernel::{estimate, regime};
use milp_model::policy;

mod node;
mod selection;
mod state;

pub use self::node::{
    NodeAllocator, NodeBoundMeta, NodeTreeMeta, PausedTask, PausedTaskKind, StoredNode,
};
use self::selection::{PlungePick, ordered_f64_bits};
use self::state::{
    DfsKey, EstimateKey, ExactBoundOrd, FrontierIndices, LowerKey, MemoryDfsGuard, OpenTreeStats,
    PlungeTracker, ProjectionKey, SelectionState,
};
use crate::branch;

/// Default open-node watermark above which selection temporarily switches to DFS plunging.
pub const DEFAULT_MEMORY_SWITCH_NODES: usize = 16_384;
/// Default hysteresis watermark below which best-bound/hybrid selection resumes.
pub const DEFAULT_MEMORY_RESUME_NODES: usize = 12_288;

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

/// Deterministic open-node priority queue implementing exact best-bound tracking,
/// continuous gap-aware best-projection / plunging selection, and memory-pressure DFS switching.
#[derive(Clone, Debug)]
pub struct FrontierQueue {
    policy: policy::NodeSelectionPolicy,
    selection: SelectionState,
    indices: FrontierIndices,
    memory: MemoryDfsGuard,
    plunge: PlungeTracker,
    stats: OpenTreeStats,
}

impl FrontierQueue {
    /// Builds a [`FrontierQueue`] configured by `policy`.
    #[must_use]
    pub fn new(policy: policy::NodeSelectionPolicy) -> Self {
        Self {
            policy,
            selection: SelectionState::default(),
            indices: FrontierIndices::default(),
            memory: MemoryDfsGuard::default(),
            plunge: PlungeTracker::default(),
            stats: OpenTreeStats::default(),
        }
    }

    /// Updates incumbent availability for [`FrontierQueue`] node selection.
    pub const fn set_incumbent_present(&mut self, present: policy::Switch) {
        match present {
            policy::Switch::Off => {
                self.selection.incumbent_state = IncumbentState::Absent;
                self.selection.selection_ctx.incumbent_obj = None;
            }
            policy::Switch::On => {
                self.selection.incumbent_state = IncumbentState::Present;
            }
            _ => {}
        }
    }

    /// Synchronizes continuous gap, dual-stall, and processed-node context across barriers.
    pub(crate) fn sync_selection_context(&mut self, ctx: SelectionContext) {
        self.selection.incumbent_state = if ctx.incumbent_obj.is_some() {
            IncumbentState::Present
        } else {
            IncumbentState::Absent
        };
        self.selection.selection_ctx = ctx;
    }

    /// Synchronizes deterministic [`regime::SearchRegime`] snapshot for regime-scaled
    /// projection weighting and stall-sensitive plunge tolerances.
    pub(crate) const fn sync_regime(&mut self, search_regime: regime::SearchRegime) {
        self.selection.regime = Some(search_regime);
    }

    /// Configures deterministic open-node memory hysteresis watermarks `(switch_at, resume_at)`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub const fn with_memory_watermarks(mut self, switch_at: usize, resume_at: usize) -> Self {
        self.memory = self.memory.with_watermarks(switch_at, resume_at);
        self
    }

    /// Returns whether memory-pressure DFS plunging mode is currently active.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub const fn is_memory_dfs_active(&self) -> bool {
        self.memory.active
    }

    /// Returns the number of open nodes waiting in the queue.
    #[must_use]
    pub fn len(&self) -> usize {
        self.indices.nodes.len()
    }

    /// Returns `true` when no open nodes remain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.nodes.is_empty()
    }

    /// Exact fixed-point tree weight of all open nodes ([`estimate`]), maintained in `O(1)` per
    /// insertion and removal.
    #[must_use]
    pub(crate) const fn open_weight(&self) -> u128 {
        self.stats.open_weight
    }

    /// Open-node count and compensated sum of open lower bounds ([`estimate`]), maintained in
    /// `O(1)` per insertion and removal.
    #[must_use]
    pub(crate) const fn open_bounds(&self) -> estimate::BoundSum {
        self.stats.open_bounds
    }

    /// Exact minimum verified lower bound across all open nodes in `O(1)`.
    #[must_use]
    pub fn min_dual_bound(&self) -> Option<number::Rational> {
        self.indices
            .by_lower
            .first()
            .and_then(|k| k.lower.0.clone())
    }

    /// Inserts a open child node into all deterministic priority indices.
    pub fn push(&mut self, mut node: StoredNode) {
        let id = node.id;
        if let Some(old) = self.indices.nodes.remove(&id) {
            self.remove_index_entries(&old);
        }
        let seq = self.plunge.insert_seq;
        self.plunge.insert_seq = self.plunge.insert_seq.saturating_add(1);

        let est_bits = ordered_f64_bits(node.bound.estimate.to_f64_lossy());
        if let Some(lb) = node
            .bound
            .lower
            .as_ref()
            .map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite())
        {
            self.stats.root_dual_bound =
                Some(self.stats.root_dual_bound.map_or(lb, |cur| cur.min(lb)));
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
        node.proj_bits = proj_bits;
        node.dfs_seq = seq;
        let lower = ExactBoundOrd(node.bound.lower.clone());
        self.indices.by_lower.insert(LowerKey {
            lower: lower.clone(),
            depth: Reverse(node.tree.depth),
            est_bits,
            id,
        });
        self.indices.by_estimate.insert(EstimateKey {
            approx_bits: est_bits,
            depth: Reverse(node.tree.depth),
            lower: lower.clone(),
            id,
        });
        self.indices.by_projection.insert(ProjectionKey {
            proj_bits,
            depth: Reverse(node.tree.depth),
            lower: lower.clone(),
            id,
        });
        self.indices.by_dfs.insert(DfsKey {
            neg_depth: u32::MAX.saturating_sub(node.tree.depth),
            est_bits,
            lower,
            neg_seq: u64::MAX.saturating_sub(seq),
            id,
        });
        self.stats.open_weight = self
            .stats
            .open_weight
            .saturating_add(estimate::node_weight(node.tree.depth));
        self.stats
            .open_bounds
            .insert(estimate::bound_value(node.bound.lower.as_ref()));
        if node.tree.parent.is_some() && node.tree.parent == self.plunge.last_popped_id {
            if self.plunge.last_children[0].is_none() {
                self.plunge.last_children[0] = Some(id);
            } else if self.plunge.last_children[1].is_none() {
                self.plunge.last_children[1] = Some(id);
            }
        }
        self.indices.nodes.insert(id, node);
        self.update_memory_state();
    }

    /// Selects and removes the next node to explore under the configured selection policy
    /// (falling back to DFS plunging while under memory pressure).
    pub fn pop_next(&mut self) -> Option<StoredNode> {
        if self.indices.nodes.is_empty() {
            return None;
        }
        let (id, pick) = self.pick_next_id()?;
        let node = self.indices.nodes.remove(&id)?;
        self.remove_index_entries(&node);
        self.plunge.pop_count = self.plunge.pop_count.saturating_add(1);
        self.plunge.last_sibling = self
            .plunge
            .last_children
            .contains(&Some(id))
            .then(|| {
                self.plunge
                    .last_children
                    .iter()
                    .flatten()
                    .copied()
                    .find(|c| *c != id)
            })
            .flatten();
        match pick {
            PlungePick::Plunge => {
                self.plunge.plunge_run = self.plunge.plunge_run.saturating_add(1);
                self.plunge.last_popped_id = Some(id);
                self.plunge.last_children = [None, None];
            }
            PlungePick::Dip => {
                self.plunge.plunge_run = 0;
                self.plunge.dip_count = self.plunge.dip_count.saturating_add(1);
                if self.first_live_last_child().is_none() {
                    self.plunge.last_popped_id = Some(id);
                    self.plunge.last_children = [None, None];
                }
            }
            PlungePick::Backtrack => {
                self.plunge.plunge_run = 0;
                self.plunge.dip_count = self.plunge.dip_count.saturating_add(1);
                self.plunge.last_popped_id = Some(id);
                self.plunge.last_children = [None, None];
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
        for key in self.indices.by_lower.iter().rev() {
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
            if let Some(node) = self.indices.nodes.remove(&id) {
                self.remove_index_entries(&node);
                pruned = pruned.saturating_add(1);
            }
        }
        self.update_memory_state();

        pruned
    }

    fn remove_index_entries(&mut self, node: &StoredNode) {
        self.stats.open_weight = self
            .stats
            .open_weight
            .saturating_sub(estimate::node_weight(node.tree.depth));
        self.stats
            .open_bounds
            .remove(estimate::bound_value(node.bound.lower.as_ref()));
        let est_bits = ordered_f64_bits(node.bound.estimate.to_f64_lossy());
        let lower = ExactBoundOrd(node.bound.lower.clone());
        self.indices.by_lower.remove(&LowerKey {
            lower: lower.clone(),
            depth: Reverse(node.tree.depth),
            est_bits,
            id: node.id,
        });
        self.indices.by_estimate.remove(&EstimateKey {
            approx_bits: est_bits,
            depth: Reverse(node.tree.depth),
            lower: lower.clone(),
            id: node.id,
        });
        self.indices.by_projection.remove(&ProjectionKey {
            proj_bits: node.proj_bits,
            depth: Reverse(node.tree.depth),
            lower: lower.clone(),
            id: node.id,
        });
        let neg_depth = u32::MAX.saturating_sub(node.tree.depth);
        self.indices.by_dfs.remove(&DfsKey {
            neg_depth,
            est_bits,
            lower,
            neg_seq: u64::MAX.saturating_sub(node.dfs_seq),
            id: node.id,
        });
    }

    fn update_memory_state(&mut self) {
        self.memory.update(self.indices.nodes.len());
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

#[cfg(test)]
mod tests {
    use milp_core::space::node as space_node;
    use milp_exact::number;
    use milp_model::policy;

    use super::selection::OpenPickReason;
    use crate::branch::store;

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
        use milp_model::kernel::estimate;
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
        let mut pol = policy::NodeSelectionPolicy::default();
        pol.pre_incumbent_plunge_limit = policy::PositiveCount::const_new(4);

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

                // Exact min_dual_bound invariant holds after every pop.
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
            let s_lo = q.live_projection_score(&n_lo, OpenPickReason::Backtrack);
            let s_hi = q.live_projection_score(&n_hi, OpenPickReason::Backtrack);
            let d_lo = q.live_projection_score(&n_lo, OpenPickReason::PeriodicDip);
            let d_hi = q.live_projection_score(&n_hi, OpenPickReason::PeriodicDip);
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
        let mut best_bound_pol = policy::NodeSelectionPolicy::default();
        best_bound_pol.mode = policy::NodeSelectionMode::BestBound;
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
        let mut best_est_pol = policy::NodeSelectionPolicy::default();
        best_est_pol.mode = policy::NodeSelectionMode::BestEstimate;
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
        let mut pol = policy::NodeSelectionPolicy::default();
        pol.pre_incumbent_plunge_limit = policy::PositiveCount::const_new(2);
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
        let mut pol_plunge = policy::NodeSelectionPolicy::default();
        pol_plunge.pre_incumbent_plunge_limit = policy::PositiveCount::const_new(128);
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
        let mut pol_long = policy::NodeSelectionPolicy::default();
        pol_long.pre_incumbent_plunge_limit = policy::PositiveCount::const_new(1024);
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
