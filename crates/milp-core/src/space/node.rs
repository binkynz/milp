//! Search-tree node identifiers and persistent shared ancestry lineages.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
//! - Eugene W. Myers (1983). An applicative random-access stack. Information Processing Letters
//!   17(5):241-248.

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
/// Each link also keeps a skew-binary jump pointer, so ancestor queries on chains whose ids ascend
/// from the root (as tree-allocated ids do) take `O(log depth)`; other chains are walked linearly.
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
                jump: None,
                length: 1,
                ascending: true,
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
        let parent = fork.last.as_ref();
        // Myers' rule: jump twice as far as the parent when its two jump spans are equal.
        let jump = parent.map(|p| {
            match p
                .jump
                .as_ref()
                .and_then(|j| j.jump.as_ref().map(|jj| (j, jj)))
            {
                Some((j, jj))
                    if p.length.saturating_sub(j.length) == j.length.saturating_sub(jj.length) =>
                {
                    Arc::clone(jj)
                }
                _ => Arc::clone(p),
            }
        });
        Lineage {
            last: Some(Arc::new(Link {
                id,
                parent: parent.cloned(),
                jump,
                length: fork.len().saturating_add(1),
                ascending: parent.is_none_or(|p| p.ascending && p.id < id),
            })),
        }
    }

    /// Returns the zero-based depth of `id` on this lineage, or `None` if absent.
    pub fn depth(&self, id: NodeId) -> Option<usize> {
        self.find(id).map(|link| link.length.saturating_sub(1))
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

    fn find(&self, id: NodeId) -> Option<&Link> {
        let mut cur = self.last.as_deref();
        while let Some(link) = cur {
            if link.id == id {
                return Some(link);
            }
            if !link.ascending {
                cur = link.parent.as_deref();
                continue;
            }
            // Ids ascend from the root: everything above `link` is smaller, and every link skipped
            // by a jump that lands at or above `id` is larger than `id`.
            if link.id < id {
                return None;
            }
            cur = match link.jump.as_deref() {
                Some(jump) if jump.id >= id => Some(jump),
                _ => link.parent.as_deref(),
            };
        }
        None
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
    jump: Option<Arc<Link>>,
    length: usize,
    ascending: bool,
}

// A long list is let go one link at a time, so a deep tree's lineage never recurses its depth.
// A jump target is a strict ancestor still held through `parent`, so releasing it first frees
// nothing.
impl Drop for Link {
    fn drop(&mut self) {
        drop(self.jump.take());
        let mut next = self.parent.take();
        while let Some(link) = next {
            next = match Arc::try_unwrap(link) {
                Ok(mut alone) => {
                    drop(alone.jump.take());
                    alone.parent.take()
                }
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

    #[test]
    fn ancestor_queries_match_a_linear_walk_on_ascending_and_mixed_chains() {
        for (step, len) in [(1_u64, 1_u64), (1, 2), (2, 3), (3, 17), (1, 64), (5, 257)] {
            let mut chain = node::Lineage::root(id(0));
            let mut ids = vec![id(0)];
            for k in 1..len {
                chain = chain.child(id(k * step));
                ids.push(id(k * step));
            }
            // A sibling branch interleaves ids that never sit on `chain`.
            let mut mixed = chain.child(id(1));
            mixed = mixed.child(id(len * step + 7));
            let mixed_ids: Vec<node::NodeId> = mixed.ids().collect();
            for probe in 0..(len * step + 9) {
                let want = ids.iter().position(|&x| x == id(probe));
                assert_eq!(
                    chain.depth(id(probe)),
                    want,
                    "step {step} len {len} probe {probe}"
                );
                let mixed_want = mixed_ids.iter().rposition(|&x| x == id(probe));
                assert_eq!(mixed.depth(id(probe)), mixed_want, "mixed probe {probe}");
            }
        }
    }
}
