//! Reachable pivot discovery and ordering over a factor's dependency graph.

use milp_core::index;

use crate::sparse::bitmap;
use crate::{session, slot};

impl super::Reach {
    const MIN_HIER_PLACES: usize = 64;
    const SUMMARY_WORDS_PER_PLACE: usize = 2;

    pub(crate) fn new() -> super::Reach {
        super::Reach {
            mark: index::Vec::new(),
            generation: 0,
            bfs: Vec::new(),
            bfs_head: 0,
            found: Vec::new(),
            order: bitmap::HierBitmap::default(),
        }
    }

    // As new, with a mark for each of `rows` rows.
    pub(crate) fn reset(&mut self, rows: u32) {
        self.mark.fill(rows, 0);
        self.generation = 0;
        self.bfs.clear();
        self.bfs_head = 0;
        self.found.clear();
        self.order.clear();
    }

    // Every mark cleared, as `reset` leaves them for the rows there are.
    pub(crate) fn rewind(&mut self) {
        self.reset(self.mark.count());
    }

    // Begins a slice-driven breadth-first exploration, clearing the previous result set.
    #[inline]
    pub(crate) fn start_explore(&mut self) {
        self.begin();
        self.found.clear();
        self.bfs.clear();
        self.bfs_head = 0;
    }

    // Begins an exploration and exposes disjoint mutable borrows of marks, generation, BFS
    // queue, and discovered places so callers can hoist them out of tight graph-traversal loops.
    #[inline]
    pub(crate) fn explore_parts_mut(
        &mut self,
    ) -> (&mut [u32], u32, &mut Vec<slot::Row>, &mut Vec<u32>) {
        self.start_explore();
        (
            self.mark.values_mut(),
            self.generation,
            &mut self.bfs,
            &mut self.found,
        )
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

// Field by field, so that copying into an existing value reuses its buffers. The bitmap is
// empty between solves.
impl Clone for super::Reach {
    fn clone(&self) -> super::Reach {
        super::Reach {
            mark: self.mark.clone(),
            generation: self.generation,
            bfs: self.bfs.clone(),
            bfs_head: self.bfs_head,
            found: self.found.clone(),
            order: self.order.clone(),
        }
    }

    fn clone_from(&mut self, source: &super::Reach) {
        self.mark.clone_from(&source.mark);
        self.generation = source.generation;
        self.bfs.clone_from(&source.bfs);
        self.bfs_head = source.bfs_head;
        self.found.clone_from(&source.found);
        self.order.clone_from(&source.order);
    }
}
