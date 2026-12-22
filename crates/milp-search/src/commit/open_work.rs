//! Single owner of every open-work source bounding the global dual bound.
//!
//! Every method destructures [`OpenWork`] exhaustively, so a new open-work source fails to compile
//! until each bound, pruning, dispatch, and completion check states how it treats that source.

use milp_core::clock;
use milp_exact::number;
use milp_model::kernel::{estimate, regime};
use milp_model::policy;

use crate::branch::{eval, store};
use crate::epoch;

/// Open nodes pruned by [`OpenWork::prune_dominated`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrunedWork {
    /// Exact fixed-point tree weight of the pruned nodes.
    pub(crate) weight: u128,
    /// Number of pruned nodes.
    pub(crate) count: usize,
}

/// Queued nodes, paused worker tasks, and the closure proof of already closed leaves.
#[derive(Clone, Debug)]
pub(crate) struct OpenWork {
    frontier: store::FrontierQueue,
    paused: Vec<epoch::PausedNodeRecord>,
    leaf_closure: eval::LeafClosureProof,
}

impl OpenWork {
    /// Owns `frontier` with no paused task and every closed leaf proven.
    pub(crate) const fn new(frontier: store::FrontierQueue) -> Self {
        Self {
            frontier,
            paused: Vec::new(),
            leaf_closure: eval::LeafClosureProof::Proven,
        }
    }

    /// Returns `true` when no node is open and every closed leaf carried a dual proof, so the
    /// tree itself proves its incumbent (or infeasibility).
    pub(crate) fn is_exhausted(&self) -> bool {
        let Self {
            frontier,
            paused,
            leaf_closure,
        } = self;
        frontier.is_empty()
            && paused.is_empty()
            && matches!(leaf_closure, eval::LeafClosureProof::Proven)
    }

    /// Returns `true` when no node is queued or paused, whether or not closed leaves were proven.
    pub(crate) fn is_empty_ignoring_proof(&self) -> bool {
        let Self {
            frontier,
            paused,
            leaf_closure: _,
        } = self;
        frontier.is_empty() && paused.is_empty()
    }

    /// Returns `true` if any closed integral leaf lacked a confirmed dual bound.
    pub(crate) const fn has_unproved_leaf(&self) -> bool {
        let Self {
            frontier: _,
            paused: _,
            leaf_closure,
        } = self;
        matches!(leaf_closure, eval::LeafClosureProof::Unproved)
    }

    /// Exact minimum lower bound over all open work, or `None` when nothing is open, an open node
    /// lacks a bound, or a leaf closed without a dual proof.
    pub(crate) fn min_dual_bound(&self) -> Option<number::Rational> {
        let Self {
            frontier,
            paused,
            leaf_closure,
        } = self;
        match leaf_closure {
            eval::LeafClosureProof::Proven => {}
            eval::LeafClosureProof::Unproved => return None,
        }
        let mut min_lb = if frontier.is_empty() {
            None
        } else {
            Some(frontier.min_dual_bound()?)
        };
        for record in paused {
            let lb = record.node.bound.lower.as_ref()?;
            if min_lb.as_ref().is_none_or(|cur| lb < cur) {
                min_lb = Some(lb.clone());
            }
        }

        min_lb
    }

    /// Drops every open node whose lower bound is dominated by `cutoff` (`>=` under
    /// `strict_equality_cutoff`, `>` otherwise).
    pub(crate) fn prune_dominated(
        &mut self,
        cutoff: &number::Rational,
        strict_equality_cutoff: bool,
    ) -> PrunedWork {
        let Self {
            frontier,
            paused,
            leaf_closure: _,
        } = self;
        let open_before = frontier.open_weight();
        let mut pruned = PrunedWork {
            count: frontier.prune_dominated(cutoff, strict_equality_cutoff),
            weight: open_before.saturating_sub(frontier.open_weight()),
        };
        paused.retain(|record| {
            let dominated = record.node.bound.lower.as_ref().is_some_and(|lb| {
                if strict_equality_cutoff {
                    lb >= cutoff
                } else {
                    lb > cutoff
                }
            });
            if dominated {
                pruned.weight = pruned
                    .weight
                    .saturating_add(estimate::node_weight(record.node.tree.depth));
                pruned.count = pruned.count.saturating_add(1);
            }
            !dominated
        });

        pruned
    }

    /// Weight and lower bounds of all open nodes, as the tree estimator sees them.
    pub(crate) fn frontier_view(&self, incumbent: Option<f64>) -> estimate::FrontierView {
        let Self {
            frontier,
            paused,
            leaf_closure: _,
        } = self;
        let mut view = estimate::FrontierView {
            weight: frontier.open_weight(),
            bounds: frontier.open_bounds(),
            incumbent,
        };
        for record in paused {
            view.insert(
                record.node.tree.depth,
                estimate::bound_value(record.node.bound.lower.as_ref()),
            );
        }

        view
    }

    /// Number of queued nodes, excluding paused tasks.
    pub(crate) fn queued_len(&self) -> usize {
        let Self {
            frontier,
            paused: _,
            leaf_closure: _,
        } = self;
        frontier.len()
    }

    /// Paused worker tasks in commit order.
    pub(crate) fn paused(&self) -> &[epoch::PausedNodeRecord] {
        let Self {
            frontier: _,
            paused,
            leaf_closure: _,
        } = self;
        paused
    }

    /// Queues one spawned open node.
    pub(crate) fn push_spawned(&mut self, node: store::StoredNode) {
        let Self {
            frontier,
            paused: _,
            leaf_closure: _,
        } = self;
        frontier.push(node);
    }

    /// Parks one interrupted worker task until a later epoch resumes it.
    pub(crate) fn push_paused(&mut self, record: epoch::PausedNodeRecord) {
        let Self {
            frontier: _,
            paused,
            leaf_closure: _,
        } = self;
        paused.push(record);
    }

    /// Folds the closure proof of leaves closed by one worker task; `Unproved` is sticky.
    pub(crate) const fn record_leaf_closure(&mut self, proof: eval::LeafClosureProof) {
        let Self {
            frontier: _,
            paused: _,
            leaf_closure,
        } = self;
        *leaf_closure = leaf_closure.combine(proof);
    }

    /// Takes the paused task `worker_id` owns, or else the oldest paused task.
    pub(crate) fn take_paused_for(
        &mut self,
        worker_id: clock::WorkerId,
    ) -> Option<epoch::PausedNodeRecord> {
        let Self {
            frontier: _,
            paused,
            leaf_closure: _,
        } = self;
        let owned = paused.iter().position(|p| p.task.worker_id == worker_id);
        let pos = owned.or_else(|| (!paused.is_empty()).then_some(0))?;

        Some(paused.remove(pos))
    }

    /// Takes the next queued node under the frontier's selection policy.
    pub(crate) fn pop_queued(&mut self) -> Option<store::StoredNode> {
        let Self {
            frontier,
            paused: _,
            leaf_closure: _,
        } = self;
        frontier.pop_next()
    }

    /// Replaces all open work with `restarted`. Leaves that closed without a proof stay unproved.
    pub(crate) fn restart_with(&mut self, restarted: store::FrontierQueue) {
        let Self {
            frontier,
            paused,
            leaf_closure: _,
        } = self;
        *frontier = restarted;
        paused.clear();
    }

    /// Drops paused tasks whose formulation a root restart is about to replace.
    pub(crate) fn clear_paused(&mut self) {
        let Self {
            frontier: _,
            paused,
            leaf_closure: _,
        } = self;
        paused.clear();
    }

    /// Updates incumbent availability for node selection.
    pub(crate) const fn set_incumbent_present(&mut self, present: policy::Switch) {
        let Self {
            frontier,
            paused: _,
            leaf_closure: _,
        } = self;
        frontier.set_incumbent_present(present);
    }

    /// Synchronizes the gap, stall, and node-count context guiding node selection.
    pub(crate) fn sync_selection_context(&mut self, ctx: store::SelectionContext) {
        let Self {
            frontier,
            paused: _,
            leaf_closure: _,
        } = self;
        frontier.sync_selection_context(ctx);
    }

    /// Synchronizes the search regime guiding node selection.
    pub(crate) const fn sync_regime(&mut self, search_regime: regime::SearchRegime) {
        let Self {
            frontier,
            paused: _,
            leaf_closure: _,
        } = self;
        frontier.sync_regime(search_regime);
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::space::node;
    use milp_exact::number;
    use milp_model::kernel::estimate;
    use milp_model::policy;

    use crate::branch::{eval, store};
    use crate::epoch;

    fn open_node(seq: u64, depth: u32, lower: Option<i64>) -> store::StoredNode {
        let mut out = store::StoredNode::root(node::NodeId::new(0, seq), 0);
        out.tree.depth = depth;
        out.bound.lower = lower.map(number::Rational::from);
        out
    }

    fn paused_task(worker: u16, node: store::StoredNode) -> epoch::PausedNodeRecord {
        epoch::PausedNodeRecord {
            task: store::PausedTask::new(
                clock::WorkerId::new(worker),
                node.id,
                node.bound.lower.clone(),
                node.tree.depth,
                0,
                store::PausedTaskKind::NodeLp,
            ),
            node,
        }
    }

    type Bounds = &'static [Option<i64>];

    fn empty() -> super::OpenWork {
        super::OpenWork::new(store::FrontierQueue::new(
            policy::NodeSelectionPolicy::default(),
        ))
    }

    /// Open work with queued bounds `queued` and paused bounds `paused`, all at depth 2.
    fn open_work(queued: &[Option<i64>], paused: &[Option<i64>]) -> super::OpenWork {
        let mut open = empty();
        for (seq, lb) in (1..).zip(queued) {
            open.push_spawned(open_node(seq, 2, *lb));
        }
        for (seq, lb) in (100..).zip(paused) {
            open.push_paused(paused_task(0, open_node(seq, 2, *lb)));
        }
        open
    }

    #[test]
    fn min_dual_bound_covers_every_source() {
        let cases: [(Bounds, Bounds, Option<i64>); 7] = [
            (&[], &[], None),
            (&[Some(50), Some(60)], &[], Some(50)),
            (&[], &[Some(40), Some(30)], Some(30)),
            (&[Some(50)], &[Some(10)], Some(10)),
            (&[Some(5)], &[Some(10)], Some(5)),
            (&[None, Some(50)], &[Some(10)], None),
            (&[Some(50)], &[Some(10), None], None),
        ];
        for (queued, paused, want) in cases {
            let mut open = open_work(queued, paused);
            assert_eq!(
                open.min_dual_bound(),
                want.map(number::Rational::from),
                "queued={queued:?} paused={paused:?}"
            );
            open.record_leaf_closure(eval::LeafClosureProof::Unproved);
            assert_eq!(open.min_dual_bound(), None);
        }
    }

    #[test]
    fn exhaustion_requires_no_open_node_and_only_proven_leaves() {
        assert!(empty().is_exhausted());
        for open in [open_work(&[Some(1)], &[]), open_work(&[], &[Some(1)])] {
            assert!(!open.is_empty_ignoring_proof());
            assert!(!open.is_exhausted());
        }

        let mut unproved = empty();
        unproved.record_leaf_closure(eval::LeafClosureProof::Unproved);
        unproved.record_leaf_closure(eval::LeafClosureProof::Proven);
        assert!(unproved.has_unproved_leaf());
        assert!(unproved.is_empty_ignoring_proof());
        assert!(!unproved.is_exhausted());
    }

    #[test]
    fn pruning_conserves_weight_and_count_across_sources_and_sizes() {
        let cutoff = number::Rational::from(10_i64);
        for n in [1_usize, 3, 32] {
            for strict_eq in [false, true] {
                // Bounds cycle below, at, and above the cutoff, plus one unbounded class.
                let lbs: Vec<Option<i64>> = [Some(9), Some(10), Some(11), None]
                    .into_iter()
                    .cycle()
                    .take(n)
                    .collect();
                let mut open = open_work(&lbs, &lbs);
                let before = open.frontier_view(None);
                let pruned = open.prune_dominated(&cutoff, strict_eq);

                let dominated = lbs
                    .iter()
                    .flatten()
                    .filter(|&&lb| lb > 10 || (strict_eq && lb == 10))
                    .count();
                assert_eq!(pruned.count, 2 * dominated, "n={n} strict_eq={strict_eq}");
                assert_eq!(open.queued_len(), n - dominated);
                assert_eq!(open.paused().len(), n - dominated);
                assert_eq!(
                    pruned.weight,
                    estimate::node_weight(2) * u128::try_from(pruned.count).expect("count")
                );
                assert_eq!(
                    before.weight,
                    pruned.weight + open.frontier_view(None).weight
                );
            }
        }
    }

    #[test]
    fn frontier_view_counts_paused_tasks_like_queued_nodes() {
        let queued = open_work(&[Some(3), Some(7)], &[]).frontier_view(Some(9.0));
        let mixed = open_work(&[Some(3)], &[Some(7)]).frontier_view(Some(9.0));
        assert_eq!(mixed.weight, queued.weight);
        assert_eq!(mixed.bounds, queued.bounds);
        assert_eq!(mixed.incumbent, Some(9.0));
    }

    #[test]
    fn paused_tasks_resume_on_their_worker_before_the_oldest() {
        let mut open = empty();
        for (worker, seq) in [(2_u16, 1_u64), (0, 2), (1, 3)] {
            open.push_paused(paused_task(worker, open_node(seq, 1, None)));
        }
        let mut take = |worker| {
            open.take_paused_for(clock::WorkerId::new(worker))
                .map(|p| p.node.id.sequence())
        };
        assert_eq!(take(1), Some(3));
        assert_eq!(take(7), Some(1));
        assert_eq!(take(7), Some(2));
        assert_eq!(take(0), None);
    }

    #[test]
    fn restart_replaces_open_nodes_but_keeps_an_unproved_leaf() {
        let mut open = open_work(&[Some(1), Some(2)], &[Some(3)]);
        open.record_leaf_closure(eval::LeafClosureProof::Unproved);
        let mut restarted = store::FrontierQueue::new(policy::NodeSelectionPolicy::default());
        restarted.push(open_node(9, 0, Some(4)));
        open.restart_with(restarted);

        assert_eq!(open.queued_len(), 1);
        assert!(open.paused().is_empty());
        assert!(open.has_unproved_leaf());
        assert_eq!(open.pop_queued().map(|n| n.id.sequence()), Some(9));
    }
}
