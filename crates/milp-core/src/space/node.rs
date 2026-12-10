//! Search-tree node identifiers and persistent shared ancestry lineages.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::problem::objective;

/// Unique identifier for a search node within a solve: tree epoch plus monotonic sequence number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId {
    epoch: u32,
    sequence: u64,
}

impl NodeId {
    /// Packs `level` and `restarts` into a unique tree epoch identifier.
    pub fn epoch_of(level: objective::LevelId, restarts: u16) -> u32 {
        (level.get() << 16) | u32::from(restarts)
    }

    /// Creates a node identifier from tree `epoch` and creation `sequence`.
    pub fn new(epoch: u32, sequence: u64) -> NodeId {
        NodeId { epoch, sequence }
    }

    /// Returns the tree epoch.
    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Returns the node's creation sequence number within its tree.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
}

/// Persistent parent-linked ancestry chain from the tree root down to a node.
///
/// Children share their parent's `Arc` chain in `O(1)` space; equality compares node ids in order.
/// Dropping deep lineages is iterative and stack-safe.
#[derive(Clone, Debug, Default)]
pub struct Lineage {
    last: Option<Arc<Link>>,
}

impl Lineage {
    /// Creates a single-node root lineage.
    pub fn root(id: NodeId) -> Lineage {
        Lineage {
            last: Some(Arc::new(Link {
                id,
                parent: None,
                length: 1,
            })),
        }
    }

    /// Extends this lineage with child `id`.
    pub fn child(&self, id: NodeId) -> Lineage {
        Lineage::below(&self.fork(), id)
    }

    /// Clones a shared parent handle for creating sibling children.
    pub fn fork(&self) -> Lineage {
        self.clone()
    }

    /// Creates a child lineage descending from `fork`.
    pub fn below(fork: &Lineage, id: NodeId) -> Lineage {
        Lineage {
            last: Some(Arc::new(Link {
                id,
                parent: fork.last.clone(),
                length: fork.len().saturating_add(1),
            })),
        }
    }

    /// Returns the zero-based depth of `id` on this lineage, or `None` if absent.
    pub fn depth(&self, id: NodeId) -> Option<usize> {
        self.up()
            .find(|link| link.id == id)
            .map(|link| link.length.saturating_sub(1))
    }

    /// Returns `true` if `id` is an ancestor of (or equal to) this lineage's node.
    pub fn holds(&self, id: NodeId) -> bool {
        self.depth(id).is_some()
    }

    /// Returns the terminal node id of this lineage, or `None` if empty.
    pub fn node(&self) -> Option<NodeId> {
        self.last.as_ref().map(|link| link.id)
    }

    /// Iterates over node ids from root down to the terminal node.
    pub fn ids(&self) -> impl Iterator<Item = NodeId> + '_ {
        let mut ids: Vec<NodeId> = self.up().map(|link| link.id).collect();
        ids.reverse();
        ids.into_iter()
    }

    /// Returns the number of nodes in this lineage.
    pub fn len(&self) -> usize {
        self.last.as_ref().map_or(0, |link| link.length)
    }

    /// Returns `true` if this lineage is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterates over shared ancestor links `(node_id, 1)` for memory accounting.
    pub fn shared(&self) -> impl Iterator<Item = (NodeId, usize)> + '_ {
        self.up().skip(1).map(|link| (link.id, 1))
    }

    fn up(&self) -> impl Iterator<Item = &Link> + '_ {
        std::iter::successors(self.last.as_deref(), |link| link.parent.as_deref())
    }
}

impl PartialEq for Lineage {
    fn eq(&self, other: &Lineage) -> bool {
        self.len() == other.len()
            && self
                .up()
                .map(|link| link.id)
                .eq(other.up().map(|link| link.id))
    }
}

impl Eq for Lineage {}

impl Hash for Lineage {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        for id in self.ids() {
            id.hash(state);
        }
    }
}

#[derive(Debug)]
struct Link {
    id: NodeId,
    parent: Option<Arc<Link>>,
    length: usize,
}

// A long list is let go one link at a time, so a deep tree's lineage never recurses its depth.
impl Drop for Link {
    fn drop(&mut self) {
        let mut next = self.parent.take();
        while let Some(link) = next {
            next = match Arc::try_unwrap(link) {
                Ok(mut alone) => alone.parent.take(),
                Err(_) => None,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::space::node;

    fn id(sequence: u64) -> node::NodeId {
        node::NodeId::new(0, sequence)
    }

    #[test]
    fn a_lineage_answers_as_its_ids_in_order() {
        let root = node::Lineage::root(id(0));
        let parent = root.child(id(1)).child(id(4));
        let fork = parent.fork();
        let up = node::Lineage::below(&fork, id(7));
        let down = node::Lineage::below(&fork, id(8));

        assert_eq!(
            up.ids().collect::<Vec<_>>(),
            vec![id(0), id(1), id(4), id(7)]
        );
        assert_eq!(up.len(), 4);
        assert_eq!(up.depth(id(4)), Some(2));
        assert_eq!(up.depth(id(7)), Some(3));
        assert_eq!(up.depth(id(8)), None);
        assert!(down.holds(id(1)));
        assert!(!down.holds(id(7)));
        assert_eq!(down.node(), Some(id(8)));
        assert_eq!(up.shared().count(), 3);
        assert_eq!(up, root.child(id(1)).child(id(4)).child(id(7)));
        assert_ne!(up, down);
        assert_eq!(node::Lineage::default().node(), None);
        assert!(node::Lineage::default().is_empty());
    }

    #[test]
    fn a_deep_lineage_is_let_go_without_recursion() {
        let mut deep = node::Lineage::root(id(0));
        for sequence in 1..100_000 {
            deep = deep.child(id(sequence));
        }

        assert_eq!(deep.len(), 100_000);
        assert_eq!(deep.depth(id(0)), Some(0));
        drop(deep);
    }
}
