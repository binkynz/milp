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

    /// Returns the same [`Reach`] widened to [`Region::Global`] for rows boxed globally by the
    /// engine over problem bounds.
    pub fn unscoped(self) -> Validity {
        Validity {
            region: Region::Global,
            ..self
        }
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
        assert_eq!(both.unscoped(), at(1));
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
