//! Pruning, restart transitions, memory accounting, and global lower-bound conservation
//! helpers for [`crate::node::store::NodeStore`].

use milp_core::clock;
use milp_core::space::node as space_node;
use milp_exact::number;

use crate::config::{self, types};
use crate::node::{store, store_keys};

pub(super) enum OpenLowerBound {
    EmptyTree,
    OpenUnproven,
    OpenFinite(number::Rational),
}

impl store::NodeStore {
    /// Moves a paused task back into the open frontier (e.g., on restart or cancellation),
    /// conserving `published_global_lb`.
    pub fn return_paused_to_frontier(
        &mut self,
        worker: clock::WorkerId,
        mut node: store::NodeRecord,
        memory: &config::MemoryConfig,
    ) -> Option<store::PausedTask> {
        let task = self.in_flight.paused.remove(&worker)?;
        self.sub_bytes(task.declared_bytes);
        node.tree.status = store::NodeStatus::Frontier;
        self.push_frontier(node, memory);

        Some(task)
    }

    /// Clears and returns a worker's paused task when resumed or completed.
    pub fn take_paused(&mut self, worker: clock::WorkerId) -> Option<store::PausedTask> {
        let task = self.in_flight.paused.remove(&worker)?;
        self.sub_bytes(task.declared_bytes);
        self.recompute_global_lb(None);

        Some(task)
    }

    /// Prunes all frontier and paused nodes dominated by `cutoff`, returning the count pruned and
    /// conserving the global lower bound.
    pub fn prune_above(&mut self, cutoff: &number::Rational, mode: store::CutPruneMode) -> usize {
        self.prune_above_collecting(cutoff, mode).len()
    }

    /// Prunes all frontier and paused nodes dominated by `cutoff`, returning the pruned [`store::NodeId`]s
    /// in deterministic order while conserving the global lower bound.
    pub fn prune_above_collecting(
        &mut self,
        cutoff: &number::Rational,
        mode: store::CutPruneMode,
    ) -> Vec<store::NodeId> {
        let is_dominated = |lb: &Option<number::Rational>| -> bool {
            let Some(lb) = lb else {
                return false;
            };
            match mode {
                store::CutPruneMode::AtOrAbove => lb >= cutoff,
                store::CutPruneMode::StrictlyAbove => lb > cutoff,
            }
        };

        let mut drop_frontier: Vec<store::NodeId> = self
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
                self.queues
                    .best_bound_idx
                    .remove(&store_keys::best_bound_key(&node));
                self.queues
                    .soft_dfs_idx
                    .remove(&store_keys::soft_dfs_key(&node));
                self.queues
                    .plunge_up_idx
                    .remove(&store_keys::plunge_up_key(&node));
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
                    node.tree.generation = self.accounting.generation;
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
                let conserved_lb = self.bounds.published_global_lb.clone();

                self.queues.frontier.clear();
                self.queues.best_bound_idx.clear();
                self.queues.soft_dfs_idx.clear();
                self.queues.plunge_up_idx.clear();
                self.in_flight.active.clear();
                self.in_flight.paused.clear();
                self.accounting.tree_bytes = 0;

                let root = store::NodeRecord::new(
                    store::NodeId::new(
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

    pub(super) fn pick_next_id_with(&self, order: store::SelectionOrder) -> Option<store::NodeId> {
        match order {
            store::SelectionOrder::BestBound => self.queues.best_bound_idx.first().map(|k| k.id),
            store::SelectionOrder::SoftDfs => self.queues.soft_dfs_idx.first().map(|k| k.id.0),
        }
    }

    pub(super) fn update_selection_order(&mut self, memory: &config::MemoryConfig) {
        let soft = memory.soft_bytes();
        match (self.bounds.order, memory.switch_policy) {
            (_, types::DfsSwitchPolicy::Off) => {
                self.bounds.order = store::SelectionOrder::BestBound;
            }
            (
                store::SelectionOrder::BestBound,
                types::DfsSwitchPolicy::OneWay | types::DfsSwitchPolicy::Hysteretic,
            ) if self.accounting.tree_bytes > soft => {
                self.bounds.order = store::SelectionOrder::SoftDfs;
                self.accounting.plunge_switches = self.accounting.plunge_switches.saturating_add(1);
            }
            (store::SelectionOrder::SoftDfs, types::DfsSwitchPolicy::Hysteretic)
                if self.accounting.tree_bytes < soft / 2 =>
            {
                self.bounds.order = store::SelectionOrder::BestBound;
            }
            _ => {}
        }
    }

    pub(super) fn add_bytes(&mut self, bytes: u64) {
        self.accounting.tree_bytes = self.accounting.tree_bytes.saturating_add(bytes);
        if self.accounting.tree_bytes > self.accounting.peak_bytes {
            self.accounting.peak_bytes = self.accounting.tree_bytes;
        }
    }

    pub(super) fn sub_bytes(&mut self, bytes: u64) {
        self.accounting.tree_bytes = self.accounting.tree_bytes.saturating_sub(bytes);
    }

    pub(super) fn open_lower_bound_status(&self) -> OpenLowerBound {
        let min_entry = self
            .queues
            .best_bound_idx
            .first()
            .map(|k| &k.lower_bound)
            .into_iter()
            .chain(self.in_flight.active.values().map(|n| &n.bound.lower))
            .chain(self.in_flight.paused.values().map(|t| &t.lower_bound))
            .min();
        match min_entry {
            None => OpenLowerBound::EmptyTree,
            Some(None) => OpenLowerBound::OpenUnproven,
            Some(Some(lb)) => OpenLowerBound::OpenFinite(lb.clone()),
        }
    }

    pub(super) fn recompute_global_lb(&mut self, incumbent_bound: Option<&number::Rational>) {
        let candidate = match self.open_lower_bound_status() {
            OpenLowerBound::OpenUnproven => None,
            OpenLowerBound::OpenFinite(min_open) => Some(
                incumbent_bound
                    .filter(|inc| **inc < min_open)
                    .cloned()
                    .unwrap_or(min_open),
            ),
            OpenLowerBound::EmptyTree => incumbent_bound.cloned(),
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
