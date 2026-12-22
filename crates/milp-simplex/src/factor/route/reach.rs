//! Reachable pivot discovery and ordering over a factor's dependency graph.

use milp_core::index::{self, Key as _};

use crate::sparse::bitmap;
use crate::{session, slot};

impl super::Reach {
    const MIN_HIER_PLACES: usize = 64;
    const SUMMARY_WORDS_PER_PLACE: usize = 2;

    pub(crate) fn new() -> super::Reach {
        super::Reach {
            mark: index::Vec::new(),
            generation: 0,
            frontier: Vec::new(),
            found: Vec::new(),
            order: bitmap::HierBitmap::default(),
        }
    }

    // As new, with a mark for each of `rows` rows.
    pub(crate) fn reset(&mut self, rows: u32) {
        self.mark.fill(rows, 0);
        self.generation = 0;
        self.found.clear();
        self.order.clear();
    }

    // Every mark cleared, as `reset` leaves them for the rows there are.
    pub(crate) fn rewind(&mut self) {
        self.reset(self.mark.count());
    }

    // Begins a search, clearing the previous result set.
    #[inline]
    pub(crate) fn start_explore(&mut self) {
        self.begin();
        self.found.clear();
    }

    // Searches breadth first from `seeds` through `successors` of each node, `enter` telling what
    // each one leads to, and lists the places found. Returns the nodes visited and the successors
    // read. Whether a row is already marked follows no pattern a processor can predict, so every
    // visit is written at the frontier's end and only a fresh one moves the end past it.
    #[inline]
    pub(crate) fn explore<'a, K: Copy + 'a>(
        &mut self,
        seeds: impl Iterator<Item = Option<super::Visit>>,
        successors: impl Fn(u32) -> Option<&'a [K]>,
        enter: impl Fn(K) -> Option<super::Visit>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: "reach::explore",
        };
        self.start_explore();
        let generation = self.generation;
        let marks = self.mark.values_mut();
        let room = marks.len().saturating_add(1);
        if self.frontier.len() < room {
            self.frontier.resize(
                room,
                super::Visit {
                    row: slot::Row::from_slot(0),
                    node: 0,
                    place: super::NO_PLACE,
                },
            );
        }
        let frontier = self.frontier.as_mut_slice();
        let mut end = 0_usize;
        for seed in seeds {
            let visit = seed.ok_or(missing)?;
            let mark = marks.get_mut(visit.row.slot()).ok_or(missing)?;
            *frontier.get_mut(end).ok_or(missing)? = visit;
            end += usize::from(*mark != generation);
            *mark = generation;
        }
        let mut read = 0_u64;
        let mut head = 0_usize;
        while head < end {
            let node = frontier.get(head).ok_or(missing)?.node;
            head += 1;
            let reached = successors(node).ok_or(missing)?;
            read = read.saturating_add(1 + reached.len() as u64);
            for &successor in reached {
                let visit = enter(successor).ok_or(missing)?;
                let mark = marks.get_mut(visit.row.slot()).ok_or(missing)?;
                *frontier.get_mut(end).ok_or(missing)? = visit;
                end += usize::from(*mark != generation);
                *mark = generation;
            }
        }
        let visited = frontier.get(..end).ok_or(missing)?;
        self.found.extend(
            visited
                .iter()
                .map(|visit| visit.place)
                .filter(|&place| place != super::NO_PLACE),
        );
        Ok(read)
    }

    // Puts the places found in the direction's order. Each row has a place of its own, so the
    // order is the same however it is made: by a pass over a 2-level summary bitmap when enough
    // places exist relative to summary words, else by an unstable sort. A place beyond `places`,
    // or one found twice, is an invariant error.
    pub(crate) fn sort(
        &mut self,
        direction: super::Direction,
        places: u32,
    ) -> Result<(), session::InvariantError> {
        if self.found.is_empty() {
            return Ok(());
        }
        let k = self.found.len();
        let summary_words = bitmap::HierBitmap::summary_words_for(places);
        if k <= super::Reach::MIN_HIER_PLACES
            || summary_words > k.saturating_mul(super::Reach::SUMMARY_WORDS_PER_PLACE)
        {
            match direction {
                super::Direction::Forward => self.found.sort_unstable(),
                super::Direction::Backward => self.found.sort_unstable_by(|a, b| b.cmp(a)),
            }
            let max_place = match direction {
                super::Direction::Forward => self.found.last().copied(),
                super::Direction::Backward => self.found.first().copied(),
            };
            if max_place.is_some_and(|p| p >= places)
                || self
                    .found
                    .iter()
                    .zip(self.found.iter().skip(1))
                    .any(|(a, b)| a == b)
            {
                return Err(session::InvariantError { at: "reach::sort" });
            }
            return Ok(());
        }

        self.order.reserve(places);
        let mut placed = true;
        for &place in &self.found {
            placed &= place < places && self.order.insert(place);
        }
        self.found.clear();
        let found = &mut self.found;
        self.order.drain(direction, |place| found.push(place));
        if placed {
            Ok(())
        } else {
            Err(session::InvariantError { at: "reach::sort" })
        }
    }

    pub(crate) fn places(&self) -> impl Iterator<Item = u32> + '_ {
        self.found.iter().copied()
    }

    fn begin(&mut self) {
        match self.generation.checked_add(1) {
            Some(generation) => self.generation = generation,
            None => {
                self.mark.values_mut().fill(0);
                self.generation = 1;
            }
        }
    }
}

// The frontier is scratch, so two searches that marked and found the same are the same.
impl PartialEq for super::Reach {
    fn eq(&self, other: &super::Reach) -> bool {
        self.mark == other.mark
            && self.generation == other.generation
            && self.found == other.found
            && self.order == other.order
    }
}

// Field by field, so that copying into an existing value reuses its buffers. The bitmap is
// empty between solves, and the frontier's contents are not copied.
impl Clone for super::Reach {
    fn clone(&self) -> super::Reach {
        super::Reach {
            mark: self.mark.clone(),
            generation: self.generation,
            frontier: Vec::new(),
            found: self.found.clone(),
            order: self.order.clone(),
        }
    }

    fn clone_from(&mut self, source: &super::Reach) {
        self.mark.clone_from(&source.mark);
        self.generation = source.generation;
        self.found.clone_from(&source.found);
        self.order.clone_from(&source.order);
    }
}
