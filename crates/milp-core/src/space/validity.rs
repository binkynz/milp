//! Derived level-reach and tree-region validity of cuts, fixings, and proofs.

use crate::problem::objective;
use crate::space::node;

/// Scope over which a derived claim (cut, fixing, or proof) holds: across lexicographic levels
/// ([`Reach`]) and within a search tree ([`Region`]).
///
/// Outside `milp-core`, validities are only obtained from input witnesses (problems, levels, nodes)
/// and combined through exact joins so a local or cutoff-dependent claim cannot be widened.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Validity {
    reach: Reach,
    region: Region,
}

impl Validity {
    pub(crate) fn new(reach: Reach) -> Validity {
        Validity {
            reach,
            region: Region::Global,
        }
    }

    /// Returns validity holding at and below `node` across all levels permitted by other inputs.
    pub fn below(node: node::NodeId) -> Validity {
        Validity {
            reach: Reach::AllLevels,
            region: Region::Below(node),
        }
    }

    /// Returns the lexicographic level reach of this validity.
    pub fn reach(&self) -> Reach {
        self.reach
    }

    /// Returns the search-tree region of this validity.
    pub fn region(&self) -> Region {
        self.region
    }

    /// Computes the intersection of `self` and `other` without tree ancestry, returning `None` if
    /// their reaches are disjoint or they depend on two distinct nodes.
    pub fn join(self, other: Validity) -> Option<Validity> {
        let reach = self.reach.join(other.reach)?;
        let region = match (self.region, other.region) {
            (Region::Global, region) | (region, Region::Global) => region,
            (own, theirs) => (own == theirs).then_some(own)?,
        };

        Some(Validity { reach, region })
    }

    /// Computes the intersection of `self` and `other` along `lineage`, keeping the deeper node
    /// when both are ancestors on `lineage`, or returning `None` if incomparable.
    pub fn join_along(self, other: Validity, lineage: &node::Lineage) -> Option<Validity> {
        let reach = self.reach.join(other.reach)?;
        let region = match (self.region, other.region) {
            (Region::Global, region) | (region, Region::Global) => region,
            (Region::Below(own), Region::Below(theirs)) => {
                match lineage.depth(own)? >= lineage.depth(theirs)? {
                    true => Region::Below(own),
                    false => Region::Below(theirs),
                }
            }
        };

        Some(Validity { reach, region })
    }

    /// Folds [`Validity::join`] over `first` and `rest`.
    pub fn joined(first: Validity, rest: impl IntoIterator<Item = Validity>) -> Option<Validity> {
        rest.into_iter().try_fold(first, Validity::join)
    }

    /// Folds [`Validity::join_along`] over `first` and `rest` along `lineage`.
    pub fn joined_along(
        first: Validity,
        rest: impl IntoIterator<Item = Validity>,
        lineage: &node::Lineage,
    ) -> Option<Validity> {
        rest.into_iter()
            .try_fold(first, |sum, next| sum.join_along(next, lineage))
    }

    /// Returns `true` if this validity holds at the node terminating `lineage`.
    pub fn holds_along(&self, lineage: &node::Lineage) -> bool {
        match self.region {
            Region::Global => true,
            Region::Below(node) => lineage.holds(node),
        }
    }

    /// Returns `true` iff `self` holds at every level and node where `other` holds, treating
    /// distinct [`Region::Below`] nodes as unrelated.
    pub fn covers(self, other: Validity) -> bool {
        self.reach.covers(other.reach)
            && (self.region == Region::Global || self.region == other.region)
    }
}

/// Sealed scope token carried by cuts and learned clauses: a [`Validity`] plus whether any premise
/// came from a symmetry-breaking step.
///
/// Every operation narrows. The taint only ever turns on, and nothing widens the scope back, so a
/// claim that depends on a node, a cutoff, or a symmetry step cannot be exported as global.
///
/// ```compile_fail,E0451
/// use milp_core::space::validity;
///
/// let validity = validity::ValidityGuard::global().validity();
/// let forged = validity::ValidityGuard { validity, sym_tainted: false };
/// ```
///
/// Node-local scopes cannot be stripped back to [`Region::Global`]:
///
/// ```compile_fail,E0599
/// use milp_core::space::{node, validity};
///
/// let widened = validity::Validity::below(node::NodeId::new(0, 1)).unscoped();
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValidityGuard {
    validity: Validity,
    sym_tainted: bool,
}

impl ValidityGuard {
    /// Guard for claims derived from the original model alone.
    #[must_use]
    pub fn global() -> ValidityGuard {
        ValidityGuard::from_authorized(Validity::new(Reach::AllLevels), false)
    }

    /// Guards a `validity` obtained from its premises, tainted when any of them was.
    #[must_use]
    pub const fn from_authorized(validity: Validity, sym_tainted: bool) -> ValidityGuard {
        ValidityGuard {
            validity,
            sym_tainted,
        }
    }

    /// Returns the guarded scope.
    #[must_use]
    pub const fn validity(&self) -> Validity {
        self.validity
    }

    /// Returns `true` when a premise came from a symmetry-breaking step.
    #[must_use]
    pub const fn is_sym_tainted(&self) -> bool {
        self.sym_tainted
    }

    /// Intersects both scopes (along `lineage` when given) and keeps either taint, or returns
    /// `None` when the scopes share no level or node.
    #[must_use]
    pub fn join(
        self,
        other: ValidityGuard,
        lineage: Option<&node::Lineage>,
    ) -> Option<ValidityGuard> {
        let validity = match lineage {
            Some(lineage) => self.validity.join_along(other.validity, lineage)?,
            None => self.validity.join(other.validity)?,
        };

        Some(ValidityGuard {
            validity,
            sym_tainted: self.sym_tainted || other.sym_tainted,
        })
    }

    /// Marks the claim as resting on a symmetry-breaking step.
    #[must_use]
    pub const fn mark_sym_tainted(self) -> ValidityGuard {
        ValidityGuard {
            sym_tainted: true,
            ..self
        }
    }

    /// Restricts the claim to `node` and its descendants, or returns `None` when it does not hold
    /// there.
    #[must_use]
    pub fn mark_node_local(
        self,
        node: node::NodeId,
        lineage: Option<&node::Lineage>,
    ) -> Option<ValidityGuard> {
        self.join(
            ValidityGuard::from_authorized(Validity::below(node), false),
            lineage,
        )
    }

    /// Returns `true` when the claim holds across the whole tree and may leave its node.
    #[must_use]
    pub fn can_emit_globally(&self) -> bool {
        self.validity.region == Region::Global && !self.sym_tainted
    }
}

/// Lexicographic levels at which a claim holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reach {
    /// Holds at every lexicographic level.
    AllLevels,
    /// Holds only at the specified level (used its objective cutoff).
    Level(objective::LevelId),
    /// Holds at every level strictly after the specified held level.
    After(objective::LevelId),
}

impl Reach {
    /// Returns whether this reach holds at `level`.
    pub fn holds_at(self, level: objective::LevelId) -> bool {
        match self {
            Reach::AllLevels => true,
            Reach::Level(own) => own == level,
            Reach::After(held) => level > held,
        }
    }

    /// Computes the intersection of two reaches, or `None` when disjoint.
    pub fn join(self, other: Reach) -> Option<Reach> {
        match (self, other) {
            (Reach::AllLevels, _) => Some(other),
            (_, Reach::AllLevels) => Some(self),
            (Reach::Level(own), Reach::Level(theirs)) => (own == theirs).then_some(self),
            (Reach::After(own), Reach::After(theirs)) => Some(Reach::After(own.max(theirs))),
            (Reach::After(held), Reach::Level(level))
            | (Reach::Level(level), Reach::After(held)) => {
                (level > held).then_some(Reach::Level(level))
            }
        }
    }

    /// Returns `true` iff `self` holds at every level where `other` holds.
    pub fn covers(self, other: Reach) -> bool {
        match (self, other) {
            (Reach::AllLevels, _) => true,
            (Reach::Level(_) | Reach::After(_), Reach::AllLevels) => false,
            (Reach::Level(own), Reach::Level(theirs)) => own == theirs,
            (Reach::Level(_), Reach::After(_)) => false,
            (Reach::After(own), Reach::After(theirs)) => own <= theirs,
            (Reach::After(held), Reach::Level(level)) => level > held,
        }
    }
}

/// Search-tree scope of a claim within a level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Region {
    /// Holds everywhere in the search tree.
    Global,
    /// Holds only at the named node and its descendants.
    Below(node::NodeId),
}

#[cfg(test)]
mod tests {
    use crate::problem::{self, objective};
    use crate::space::{node, validity};

    fn at(slot: u32) -> validity::Validity {
        objective::View::new(objective::LevelId::new(slot), objective::Position::Earlier)
            .at_cutoff()
    }

    #[test]
    fn the_join_keeps_one_level_and_refuses_two() {
        let every = problem::Problem::default().validity();

        assert_eq!(every.reach(), validity::Reach::AllLevels);
        assert_eq!(every.join(every), Some(every));
        assert_eq!(every.join(at(1)), Some(at(1)));
        assert_eq!(at(1).join(every), Some(at(1)));
        assert_eq!(at(1).join(at(1)), Some(at(1)));
        assert_eq!(at(1).join(at(2)), None);
        assert_eq!(at(2).join(at(1)), None);
        assert_eq!(
            at(1).reach(),
            validity::Reach::Level(objective::LevelId::new(1))
        );
    }

    #[test]
    fn the_join_of_a_list_folds_its_pairs() {
        let every = problem::Problem::default().validity();

        assert_eq!(validity::Validity::joined(every, []), Some(every));
        assert_eq!(validity::Validity::joined(at(2), []), Some(at(2)));
        assert_eq!(validity::Validity::joined(every, [every]), Some(every));
        assert_eq!(
            validity::Validity::joined(every, [at(2), every, at(2)]),
            Some(at(2))
        );
        assert_eq!(validity::Validity::joined(at(2), [every, at(3)]), None);
    }

    #[test]
    fn a_reach_covers_only_what_it_holds_wherever() {
        let every = problem::Problem::default().validity().reach();
        let one = at(1).reach();

        assert!(every.covers(every));
        assert!(every.covers(one));
        assert!(one.covers(one));
        assert!(!one.covers(every));
        assert!(!one.covers(at(2).reach()));
        assert!(one.holds_at(objective::LevelId::new(1)));
        assert!(!one.holds_at(objective::LevelId::new(2)));
        assert!(every.holds_at(objective::LevelId::new(2)));
    }

    fn nid(sequence: u64) -> node::NodeId {
        node::NodeId::new(
            node::NodeId::epoch_of(objective::LevelId::new(0), 0),
            sequence,
        )
    }

    #[test]
    fn the_join_keeps_one_node_and_refuses_two() {
        let every = problem::Problem::default().validity();
        let below = validity::Validity::below(nid(3));

        assert_eq!(below.region(), validity::Region::Below(nid(3)));
        assert_eq!(below.reach(), validity::Reach::AllLevels);
        assert_eq!(every.join(below), Some(below));
        assert_eq!(below.join(every), Some(below));
        assert_eq!(below.join(below), Some(below));
        assert_eq!(below.join(validity::Validity::below(nid(4))), None);
        let both = at(1).join(below).unwrap();
        assert_eq!(
            both.reach(),
            validity::Reach::Level(objective::LevelId::new(1))
        );
        assert_eq!(both.region(), validity::Region::Below(nid(3)));
        assert_eq!(both.join(at(2)), None);
    }

    #[test]
    fn the_join_along_a_lineage_takes_the_deeper_node() {
        let every = problem::Problem::default().validity();
        let lineage = node::Lineage::root(nid(0)).child(nid(2)).child(nid(5));
        let (root, middle, last) = (
            validity::Validity::below(nid(0)),
            validity::Validity::below(nid(2)),
            validity::Validity::below(nid(5)),
        );
        let off = validity::Validity::below(nid(1));

        assert_eq!(root.join_along(last, &lineage), Some(last));
        assert_eq!(last.join_along(root, &lineage), Some(last));
        assert_eq!(middle.join_along(middle, &lineage), Some(middle));
        assert_eq!(middle.join_along(off, &lineage), None);
        assert_eq!(off.join_along(off, &lineage), None);
        assert_eq!(every.join_along(off, &lineage), Some(off));
        assert_eq!(
            validity::Validity::joined_along(every, [root, at(1), last, middle], &lineage),
            at(1).join(last)
        );
        assert!(middle.holds_along(&lineage));
        assert!(!off.holds_along(&lineage));
        assert!(every.holds_along(&node::Lineage::default()));
        assert!(!root.holds_along(&node::Lineage::default()));
        assert_eq!(lineage.node(), Some(nid(5)));
        assert_eq!(lineage.depth(nid(2)), Some(1));
    }

    #[test]
    fn a_scope_covers_only_equal_or_narrower_scopes() {
        let every = validity::ValidityGuard::global().validity();
        let below = validity::Validity::below(nid(3));
        let both = at(1).join(below).unwrap();

        assert!(every.covers(both));
        assert!(below.covers(both));
        assert!(at(1).covers(both));
        assert!(both.covers(both));
        assert!(!both.covers(below));
        assert!(!both.covers(at(1)));
        assert!(!below.covers(every));
        assert!(!below.covers(validity::Validity::below(nid(4))));
    }

    #[test]
    fn a_guard_never_loses_its_taint_or_its_scope() {
        let lineage = node::Lineage::root(nid(0)).child(nid(2));
        let clean = validity::ValidityGuard::global();
        let tainted = clean.mark_sym_tainted();

        assert_eq!(clean.validity(), problem::Problem::default().validity());
        assert!(clean.can_emit_globally());
        assert!(!tainted.can_emit_globally());
        for joined in [clean.join(tainted, None), tainted.join(clean, None)] {
            assert_eq!(joined, Some(tainted));
        }

        let local = tainted.mark_node_local(nid(2), Some(&lineage)).unwrap();
        assert_eq!(local.validity(), validity::Validity::below(nid(2)));
        assert!(local.is_sym_tainted());
        assert_eq!(local.join(clean, Some(&lineage)), Some(local));
        assert_eq!(local.mark_node_local(nid(0), Some(&lineage)), Some(local));

        let untainted = clean.mark_node_local(nid(2), Some(&lineage)).unwrap();
        assert!(!untainted.can_emit_globally());
        assert_eq!(untainted.mark_node_local(nid(5), Some(&lineage)), None);
        let level = validity::ValidityGuard::from_authorized(at(1), false);
        let other = validity::ValidityGuard::from_authorized(at(2), false);
        assert_eq!(level.join(other, None), None);
    }

    #[test]
    fn epochs_of_levels_and_restarts_differ() {
        let epochs = [
            node::NodeId::epoch_of(objective::LevelId::new(0), 0),
            node::NodeId::epoch_of(objective::LevelId::new(0), 1),
            node::NodeId::epoch_of(objective::LevelId::new(1), 0),
            node::NodeId::epoch_of(objective::LevelId::new(1), 1),
        ];

        for (at, epoch) in epochs.iter().enumerate() {
            for other in epochs.iter().skip(at + 1) {
                assert_ne!(epoch, other);
                assert_ne!(node::NodeId::new(*epoch, 7), node::NodeId::new(*other, 7));
            }
        }
    }

    fn after(slot: u32) -> validity::Validity {
        objective::View::new(objective::LevelId::new(slot), objective::Position::Earlier).after()
    }

    #[test]
    fn a_run_of_later_levels_joins_and_covers_by_place() {
        let every = problem::Problem::default().validity();
        let past = after(1).reach();

        assert_eq!(past, validity::Reach::After(objective::LevelId::new(1)));
        assert!(!past.holds_at(objective::LevelId::new(0)));
        assert!(!past.holds_at(objective::LevelId::new(1)));
        assert!(past.holds_at(objective::LevelId::new(2)));
        assert_eq!(every.join(after(1)), Some(after(1)));
        assert_eq!(after(1).join(every), Some(after(1)));
        assert_eq!(after(1).join(after(3)), Some(after(3)));
        assert_eq!(after(3).join(after(1)), Some(after(3)));
        assert_eq!(after(1).join(at(2)), Some(at(2)));
        assert_eq!(at(2).join(after(1)), Some(at(2)));
        assert_eq!(after(1).join(at(1)), None);
        assert_eq!(at(0).join(after(1)), None);
        assert!(every.reach().covers(past));
        assert!(!past.covers(every.reach()));
        assert!(past.covers(past));
        assert!(past.covers(after(2).reach()));
        assert!(!after(2).reach().covers(past));
        assert!(past.covers(at(2).reach()));
        assert!(!past.covers(at(1).reach()));
        assert!(!at(2).reach().covers(past));
    }
}
