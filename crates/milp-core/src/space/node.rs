//! Ancestry of search nodes and withdrawal of subtrees.
//!
//! [`Ancestry`] is an arena of parent links that starts with [`NodeId::ROOT`]. Each link also
//! stores one longer jump upwards, so asking whether a node descends from another takes a number
//! of steps logarithmic in the depth. Identifiers are never reused, not even after their subtree
//! was withdrawn, so a stale identifier cannot come back to life as another node.
//!
//! # References
//!
//! - E. W. Myers (1983), "An applicative random-access stack", *Information Processing Letters*
//!   17(5):241-248 (jump pointers).

use std::collections::BTreeMap;

use super::Error;
use crate::coord::NodeId;

/// Upward links of one node; the root links to itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Link {
    parent: NodeId,
    jump: NodeId,
    depth: u64,
    is_withdrawn: bool,
}

/// Parent links of every node created so far.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ancestry {
    links: BTreeMap<NodeId, Link>,
}

impl Default for Ancestry {
    fn default() -> Ancestry {
        Ancestry::new()
    }
}

impl Ancestry {
    /// Creates a tree that consists of [`NodeId::ROOT`].
    #[must_use]
    pub fn new() -> Ancestry {
        let root = Link {
            parent: NodeId::ROOT,
            jump: NodeId::ROOT,
            depth: 0,
            is_withdrawn: false,
        };
        Ancestry {
            links: BTreeMap::from([(NodeId::ROOT, root)]),
        }
    }

    /// Creates `child` below `parent`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownNode`] or [`Error::WithdrawnNode`] when `parent` cannot be split,
    /// and [`Error::DuplicateNode`] when `child` was ever created before.
    pub fn split(&mut self, parent: NodeId, child: NodeId) -> Result<(), Error> {
        self.check_live(parent)?;
        if self.links.contains_key(&child) {
            return Err(Error::DuplicateNode { node: child });
        }
        let above = *self.link(parent)?;
        let first = *self.link(above.jump)?;
        let second = *self.link(first.jump)?;
        // Two jumps of equal length merge into one of twice the length.
        let is_balanced = above.depth - first.depth == first.depth - second.depth;
        let link = Link {
            parent,
            jump: if is_balanced { first.jump } else { parent },
            depth: above.depth + 1,
            is_withdrawn: false,
        };
        self.links.insert(child, link);
        Ok(())
    }

    /// Withdraws `node` and all its descendants for good.
    ///
    /// Withdrawing a subtree twice has no further effect. The cost is linear in the number of
    /// nodes, up to a logarithmic factor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RootNode`] for the root and [`Error::UnknownNode`] for an unknown node.
    pub fn withdraw(&mut self, node: NodeId) -> Result<(), Error> {
        if node == NodeId::ROOT {
            return Err(Error::RootNode);
        }
        let mut subtree = Vec::new();
        self.link(node)?;
        for &other in self.links.keys() {
            if self.is_ancestor(node, other)? {
                subtree.push(other);
            }
        }
        for other in subtree {
            if let Some(link) = self.links.get_mut(&other) {
                link.is_withdrawn = true;
            }
        }
        Ok(())
    }

    /// Checks that `node` exists and was not withdrawn.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownNode`] or [`Error::WithdrawnNode`] otherwise.
    pub fn check_live(&self, node: NodeId) -> Result<(), Error> {
        if self.link(node)?.is_withdrawn {
            return Err(Error::WithdrawnNode { node });
        }
        Ok(())
    }

    /// Returns `true` if `node` is `ancestor` or one of its descendants.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownNode`] when either node does not exist.
    pub fn is_ancestor(&self, ancestor: NodeId, node: NodeId) -> Result<bool, Error> {
        let depth = self.link(ancestor)?.depth;
        let mut current = node;
        let mut link = self.link(node)?;
        while link.depth > depth {
            let jump = self.link(link.jump)?;
            current = if jump.depth >= depth {
                link.jump
            } else {
                link.parent
            };
            link = self.link(current)?;
        }
        Ok(current == ancestor)
    }

    /// Returns whichever node lies below the other, or `None` when they are on different branches.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownNode`] when either node does not exist.
    pub fn deeper(&self, first: NodeId, second: NodeId) -> Result<Option<NodeId>, Error> {
        if self.is_ancestor(first, second)? {
            return Ok(Some(second));
        }
        Ok(self.is_ancestor(second, first)?.then_some(first))
    }

    /// Returns the parent of `node`, or `None` for the root.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownNode`] when `node` does not exist.
    pub fn parent(&self, node: NodeId) -> Result<Option<NodeId>, Error> {
        let link = self.link(node)?;
        Ok((link.depth > 0).then_some(link.parent))
    }

    fn link(&self, node: NodeId) -> Result<&Link, Error> {
        self.links.get(&node).ok_or(Error::UnknownNode { node })
    }
}
