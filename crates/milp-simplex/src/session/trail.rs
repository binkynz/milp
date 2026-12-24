//! Undo trail marks and trail-unwinding errors.
//!
//! Record bound and objective changes on a trail with never-reused stamps, so a popped sibling's mark goes stale instead of aliasing.

use crate::model::{column, objective};
use crate::slot;

/// Errors returned when unwinding or referencing an engine's undo trail.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The mark refers to a branch that has already been undone.
    #[error("{mark:?} names a branch that has been undone")]
    Stale {
        /// The stale mark.
        mark: Mark,
    },
    /// The mark was created by a different [`crate::session::Session`].
    #[error("{mark:?} was made by another engine")]
    Foreign {
        /// The foreign mark.
        mark: Mark,
    },
    /// An internal engine invariant failed while unwinding the trail.
    #[error(transparent)]
    Invariant(#[from] crate::session::InvariantError),
}

/// A copyable handle to a point in one [`crate::session::Session`]'s undo trail.
///
/// Remains valid across any number of [`crate::session::Session::undo`] calls to itself or
/// descendants, and permanently becomes stale once any entry beneath it is undone.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mark {
    engine: slot::Identity,
    top: Option<Top>,
}

impl Mark {
    fn new(engine: slot::Identity, top: Option<Top>) -> Mark {
        Mark { engine, top }
    }

    fn engine(self) -> slot::Identity {
        self.engine
    }

    // The newest entry the mark covers; None at the root.
    fn top(self) -> Option<Top> {
        self.top
    }
}

// The changes made since the root, newest last, each with the previous value that undoes it.
// Every push draws a stamp never drawn before, so a mark names one exact history: it stays
// valid through any number of undos to it or below it, and goes stale once the entry it ends at
// is popped, even if the trail later regrows past its length.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Trail {
    engine: slot::Identity,
    entries: Vec<Stamped>,
    next: Stamp,
}

// One change on the trail, holding what undoing it restores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Entry {
    Box {
        var: slot::Var,
        previous: column::Bounds,
    },
    Objective {
        previous: objective::Id,
    },
}

impl Trail {
    pub(crate) fn new(engine: slot::Identity) -> Trail {
        Trail {
            engine,
            entries: Vec::new(),
            next: Stamp::FIRST,
        }
    }

    pub(crate) fn mark(&self) -> Mark {
        let top = self.entries.len().checked_sub(1).and_then(|index| {
            self.entries
                .get(index)
                .map(|stamped| Top::new(index, stamped.stamp()))
        });

        Mark::new(self.engine, top)
    }

    /// Whether no change stands since the engine was built.
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn push(&mut self, entry: Entry) {
        self.entries.push(Stamped::new(entry, self.next));
        self.next = self.next.following();
    }

    // Hands `undo` the entries above the mark, newest first, and removes each only once it is
    // undone: an entry that fails stays on the trail with everything below it.
    pub(crate) fn unwind(
        &mut self,
        mark: Mark,
        mut undo: impl FnMut(Entry) -> Result<(), super::InvariantError>,
    ) -> Result<(), Error> {
        let length = self.length(mark)?;

        while let Some(newest) = self
            .entries
            .last()
            .copied()
            .filter(|_| self.entries.len() > length)
        {
            undo(newest.entry())?;
            self.entries.pop();
        }
        Ok(())
    }

    pub(crate) fn engine(&self) -> slot::Identity {
        self.engine
    }

    // The entries pushed since the mark, oldest first.
    pub(crate) fn since(&self, mark: Mark) -> Result<impl Iterator<Item = Entry> + '_, Error> {
        let length = self.length(mark)?;

        Ok(self
            .entries
            .iter()
            .skip(length)
            .map(|stamped| stamped.entry()))
    }

    pub(crate) fn owns(&self, mark: Mark) -> bool {
        mark.engine() == self.engine
    }

    // True when nothing has been pushed since the mark, or everything since has been undone.
    pub(crate) fn at(&self, mark: Mark) -> bool {
        self.length(mark) == Ok(self.entries.len())
    }

    pub(crate) fn validate(&self, mark: Mark) -> Result<(), Error> {
        self.length(mark).map(|_| ())
    }

    fn length(&self, mark: Mark) -> Result<usize, Error> {
        if !self.owns(mark) {
            return Err(Error::Foreign { mark });
        }

        match mark.top() {
            None => Ok(0),
            Some(top) => self
                .entries
                .get(top.index())
                .filter(|stamped| stamped.stamp() == top.stamp())
                .map(|_| top.index().saturating_add(1))
                .ok_or(Error::Stale { mark }),
        }
    }
}

// Drawn once per push and never reused; a u64 does not run out in practice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Stamp(u64);

impl Stamp {
    const FIRST: Stamp = Stamp(1);

    fn following(self) -> Stamp {
        Stamp(self.0.saturating_add(1))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Stamped {
    entry: Entry,
    stamp: Stamp,
}

impl Stamped {
    fn new(entry: Entry, stamp: Stamp) -> Stamped {
        Stamped { entry, stamp }
    }

    fn entry(self) -> Entry {
        self.entry
    }

    fn stamp(self) -> Stamp {
        self.stamp
    }
}

// The newest entry under a mark: where it sits and the stamp it was pushed with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Top {
    index: usize,
    stamp: Stamp,
}

impl Top {
    fn new(index: usize, stamp: Stamp) -> Top {
        Top { index, stamp }
    }

    fn index(self) -> usize {
        self.index
    }

    fn stamp(self) -> Stamp {
        self.stamp
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::model::column;
    use crate::session::{self, trail};
    use crate::slot;

    fn entry(slot: u32) -> trail::Entry {
        trail::Entry::Box {
            var: slot::Var::from_slot(slot),
            previous: column::Bounds::new(0, i64::from(slot)).unwrap(),
        }
    }

    fn unwind(
        trail: &mut trail::Trail,
        mark: trail::Mark,
    ) -> Result<Vec<trail::Entry>, trail::Error> {
        let mut undone = Vec::new();
        trail.unwind(mark, |entry| {
            undone.push(entry);
            Ok(())
        })?;
        Ok(undone)
    }

    #[test]
    fn undoing_to_the_same_ancestor_twice_succeeds_and_returns_the_newest_entry_first() {
        let mut trail = trail::Trail::new(slot::Identity::fresh());
        let root = trail.mark();
        trail.push(entry(1));
        let ancestor = trail.mark();
        trail.push(entry(2));
        trail.push(entry(3));

        assert_eq!(
            unwind(&mut trail, ancestor).unwrap(),
            vec![entry(3), entry(2)]
        );
        assert!(trail.at(ancestor));

        trail.push(entry(4));
        assert_eq!(unwind(&mut trail, ancestor).unwrap().len(), 1);
        assert_eq!(unwind(&mut trail, ancestor).unwrap().len(), 0);
        assert_eq!(unwind(&mut trail, root).unwrap().len(), 1);
        assert!(trail.at(root));
    }

    #[test]
    fn an_entry_that_fails_to_undo_stays_on_the_trail_with_everything_below_it() {
        let mut trail = trail::Trail::new(slot::Identity::fresh());
        let root = trail.mark();
        trail.push(entry(1));
        trail.push(entry(2));
        trail.push(entry(3));

        let failing = trail.unwind(root, |entry| {
            if entry == self::entry(2) {
                Err(session::InvariantError { at: &"test" })
            } else {
                Ok(())
            }
        });

        assert!(matches!(failing, Err(trail::Error::Invariant(_))));
        assert_eq!(unwind(&mut trail, root).unwrap(), vec![entry(2), entry(1)]);
    }

    #[test]
    fn a_sibling_mark_goes_stale_once_its_branch_is_popped_and_the_trail_regrows_to_its_length() {
        let mut trail = trail::Trail::new(slot::Identity::fresh());
        let root = trail.mark();
        trail.push(entry(1));
        let sibling = trail.mark();

        unwind(&mut trail, root).unwrap();
        trail.push(entry(2));

        assert!(matches!(
            unwind(&mut trail, sibling),
            Err(trail::Error::Stale { mark }) if mark == sibling
        ));
        assert!(!trail.at(sibling));
        assert_eq!(unwind(&mut trail, root).unwrap().len(), 1);
    }

    #[test]
    fn a_mark_beyond_the_trail_is_stale() {
        let mut trail = trail::Trail::new(slot::Identity::fresh());
        let root = trail.mark();
        trail.push(entry(1));
        let deeper = trail.mark();

        unwind(&mut trail, root).unwrap();

        assert!(matches!(
            unwind(&mut trail, deeper),
            Err(trail::Error::Stale { .. })
        ));
    }

    #[test]
    fn a_mark_from_another_trail_is_foreign_even_at_the_same_point() {
        let mine = trail::Trail::new(slot::Identity::fresh());
        let mut theirs = trail::Trail::new(slot::Identity::fresh());

        assert!(matches!(
            unwind(&mut theirs, mine.mark()),
            Err(trail::Error::Foreign { .. })
        ));
        assert!(!theirs.at(mine.mark()));
        assert!(!theirs.owns(mine.mark()));
    }
}
