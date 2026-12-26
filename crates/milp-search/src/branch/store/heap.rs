//! Min-heap over open nodes whose removed entries leave when they reach the top.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use milp_core::space::node as space_node;

/// Priority-ordered key naming the one insertion of the node it ranks.
pub(super) trait OpenKey: Ord {
    fn id(&self) -> space_node::NodeId;
    fn seq(&self) -> u64;
}

/// Open nodes by identifier, boxed so that the map moves pointers and not whole nodes.
pub(super) type OpenNodes = BTreeMap<space_node::NodeId, Box<super::StoredNode>>;

/// Least key over the open nodes, without a search per removal.
#[derive(Clone, Debug)]
pub(super) struct OpenHeap<K: Ord> {
    keys: BinaryHeap<Reverse<K>>,
}

impl<K: Ord> Default for OpenHeap<K> {
    fn default() -> Self {
        Self {
            keys: BinaryHeap::new(),
        }
    }
}

impl<K: OpenKey> OpenHeap<K> {
    /// Removed keys tolerated beyond one per open node before all of them are dropped.
    const SLACK: usize = 64;

    pub(super) fn push(&mut self, key: K) {
        self.keys.push(Reverse(key));
    }

    /// Replaces every key at once.
    pub(super) fn rebuild(&mut self, keys: impl Iterator<Item = K>) {
        self.keys = keys.map(Reverse).collect();
    }

    pub(super) fn clear(&mut self) {
        self.keys = BinaryHeap::new();
    }

    /// Drops removed nodes from the top, and everywhere once they outnumber the open ones. Every
    /// removal from `nodes` must be followed by this before the next [`Self::first`].
    pub(super) fn settle(&mut self, nodes: &OpenNodes) {
        let is_open = |key: &K| nodes.get(&key.id()).is_some_and(|n| n.seq == key.seq());
        if self.keys.len() > nodes.len().saturating_mul(2).saturating_add(Self::SLACK) {
            self.keys.retain(|Reverse(key)| is_open(key));
        }
        while self.keys.peek().is_some_and(|Reverse(key)| !is_open(key)) {
            self.keys.pop();
        }
    }

    pub(super) fn first(&self) -> Option<space_node::NodeId> {
        self.keys.peek().map(|Reverse(key)| key.id())
    }
}
