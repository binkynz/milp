//! Deterministic priority-queue ordering keys (`BestBound`, `SoftDfs`, `PlungeUp`) for [`store::NodeStore`].

use std::cmp::{Ordering, Reverse};

use milp_exact::number;

use crate::node::store;

#[derive(Clone, Copy, Debug)]
pub(crate) struct EstimateKey(f64);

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
pub(crate) struct BestBoundKey {
    pub lower_bound: Option<number::Rational>,
    pub depth: Reverse<u32>,
    pub estimate: EstimateKey,
    pub id: store::NodeId,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SoftDfsKey {
    pub depth: Reverse<u32>,
    pub estimate: EstimateKey,
    pub lower_bound: Option<number::Rational>,
    pub id: Reverse<store::NodeId>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PlungeUpKey {
    pub depth: Reverse<u32>,
    pub id: Reverse<store::NodeId>,
    pub estimate: EstimateKey,
    pub lower_bound: Option<number::Rational>,
}

pub(crate) fn best_bound_key(node: &store::NodeRecord) -> BestBoundKey {
    BestBoundKey {
        lower_bound: node.bound.lower.clone(),
        depth: Reverse(node.tree.depth),
        estimate: EstimateKey(node.bound.estimate),
        id: node.id,
    }
}

pub(crate) fn soft_dfs_key(node: &store::NodeRecord) -> SoftDfsKey {
    SoftDfsKey {
        depth: Reverse(node.tree.depth),
        estimate: EstimateKey(node.bound.estimate),
        lower_bound: node.bound.lower.clone(),
        id: Reverse(node.id),
    }
}

pub(crate) fn plunge_up_key(node: &store::NodeRecord) -> PlungeUpKey {
    PlungeUpKey {
        depth: Reverse(node.tree.depth),
        id: Reverse(node.id),
        estimate: EstimateKey(node.bound.estimate),
        lower_bound: node.bound.lower.clone(),
    }
}
