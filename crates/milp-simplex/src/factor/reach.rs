//! Hypersparse triangular solve by breadth-first reach and bitset walk queue.
//!
//! Reached pivots found by slice-driven breadth-first search and sorted into the factor's order instead of DFS topological order, so the result is bit-identical to a sweep; only the pivots the solve applies are listed, put in order by a bitmap of the factor's places when enough are found; paired with the bitset walk `Queue`.
//!
//! # References
//!
//! - John R. Gilbert, Tim Peierls (1988). Sparse partial pivoting in time proportional to arithmetic operations. SIAM Journal on Scientific and Statistical Computing 9(5):862-874.
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.

use crate::index::{self, Key as _};
use crate::sparse::bitmap;
use crate::{engine, slot};

// The pivots a sparse right-hand side reaches through a factor's dependency graph, found by a
// breadth-first search, then put in the order the solve must visit them, each by its
// place in the factor's order. Sorting by that place, rather than taking the search's
// topological order, makes every value come out bit for bit as a full sweep would compute it.
// A reached row with no place pivots nothing the solve applies, so it is searched through but
// not listed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Reach {
    mark: index::Vec<slot::Row, u32>,
    generation: u32,
    #[cfg(test)]
    stack: Vec<(slot::Row, usize)>,
    bfs: Vec<slot::Row>,
    bfs_head: usize,
    found: Vec<u32>,
    order: bitmap::Bitmap,
}

// Slots waiting to be taken in one direction, one bit each. A slot may only be added beyond the
// last one taken, which is where a triangular solve's writes land, so a single pass over the
// words in that direction takes every slot in order. A solve opens it and closes it again, so
// `words` stays zeroed between solves without re-zeroing on every `open`.
#[derive(Clone, Debug, Eq)]
pub(crate) struct Queue {
    words: Vec<u64>,
    active_len: usize,
    #[cfg(test)]
    direction: Direction,
    // Window `[min_word..=max_word]` of words that may hold set bits; `min_word > max_word` when
    // empty, and `cursor` tracks the current word once popping begins.
    min_word: usize,
    max_word: usize,
    cursor: usize,
    started: bool,
    last: Option<u32>,
}

impl PartialEq for Queue {
    fn eq(&self, other: &Queue) -> bool {
        self.active_len == other.active_len
            && self.last == other.last
            && self.words.get(..self.active_len) == other.words.get(..other.active_len)
    }
}

// The order a reached set of pivots is worked through, by their place in the factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Direction {
    Forward,
    Backward,
}

impl Reach {
    // A pass over the order's words costs about what a sort spends on this many places each,
    // so the places are put in order by the bitmap from that share of the words on.
    const WORDS_PER_PLACE: usize = 4;

    pub(crate) fn new() -> Reach {
        Reach {
            mark: index::Vec::new(),
            generation: 0,
            #[cfg(test)]
            stack: Vec::new(),
            bfs: Vec::new(),
            bfs_head: 0,
            found: Vec::new(),
            order: bitmap::Bitmap::default(),
        }
    }

    // As new, with a mark for each of `rows` rows.
    pub(crate) fn reset(&mut self, rows: u32) {
        self.mark.fill(rows, 0);
        self.generation = 0;
        self.bfs.clear();
        self.bfs_head = 0;
        self.found.clear();
        self.order = bitmap::Bitmap::default();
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

    // Marks `row` in the current exploration without enqueuing; false if already marked.
    #[inline]
    pub(crate) fn mark_row(&mut self, row: slot::Row) -> Result<bool, engine::InvariantError> {
        let mark = self
            .mark
            .get_mut(row)
            .ok_or(engine::InvariantError { at: "reach::visit" })?;
        if *mark == self.generation {
            return Ok(false);
        }
        *mark = self.generation;
        Ok(true)
    }

    // Marks `row` in the current exploration and enqueues it if not yet seen.
    #[inline]
    pub(crate) fn try_mark(&mut self, row: slot::Row) -> Result<bool, engine::InvariantError> {
        if !self.mark_row(row)? {
            return Ok(false);
        }
        self.bfs.push(row);
        Ok(true)
    }

    // Enqueues a raw slot key into the breadth-first queue.
    #[inline]
    pub(crate) fn push_bfs_slot(&mut self, slot: usize) {
        self.bfs.push(slot::Row::from_slot(
            u32::try_from(slot).unwrap_or(u32::MAX),
        ));
    }

    // Records a reached factor-order slot for the row just marked.
    #[inline]
    pub(crate) fn record_place(&mut self, place: u32) {
        self.found.push(place);
    }

    // Next row to expand in the breadth-first exploration.
    #[inline]
    pub(crate) fn pop_row(&mut self) -> Option<slot::Row> {
        let Some(&row) = self.bfs.get(self.bfs_head) else {
            self.bfs.clear();
            self.bfs_head = 0;
            return None;
        };
        self.bfs_head += 1;
        Some(row)
    }

    // Next raw slot key from the breadth-first queue.
    #[inline]
    pub(crate) fn pop_bfs_slot(&mut self) -> Option<u32> {
        self.pop_row()
            .map(|row| u32::try_from(row.slot()).unwrap_or(u32::MAX))
    }

    // Returns the rows and edges visited. `neighbour(row, i)` is the row's i-th successor, None
    // past the last; `place` puts a row in the factor's order, None for a row that pivots nothing
    // the solve applies.
    #[cfg(test)]
    pub(crate) fn explore(
        &mut self,
        starts: impl Iterator<Item = slot::Row>,
        neighbour: impl Fn(slot::Row, usize) -> Result<Option<slot::Row>, engine::InvariantError>,
        place: impl Fn(slot::Row) -> Result<Option<u32>, engine::InvariantError>,
    ) -> Result<u64, engine::InvariantError> {
        self.begin();
        self.found.clear();
        let mut visited: u64 = 0;

        for start in starts {
            if !self.visit(start, &place)? {
                continue;
            }
            self.stack.push((start, 0));

            while let Some(&(row, next)) = self.stack.last() {
                visited = visited.saturating_add(1);
                let Some(successor) = neighbour(row, next)? else {
                    self.stack.pop();
                    continue;
                };

                if let Some(top) = self.stack.last_mut() {
                    top.1 = next + 1;
                }
                if self.visit(successor, &place)? {
                    self.stack.push((successor, 0));
                }
            }
        }
        Ok(visited)
    }

    // Puts the places found in the direction's order. Each row has a place of its own, so the
    // order is the same however it is made: by a pass over a bitmap of the `places` the factor
    // gives out when enough were found, else by a sort. On the bitmap's pass a place beyond them,
    // or one found twice, is an invariant error.
    pub(crate) fn sort(
        &mut self,
        direction: Direction,
        places: u32,
    ) -> Result<(), engine::InvariantError> {
        if self.found.is_empty() {
            return Ok(());
        }
        let words = bitmap::Bitmap::words_for(places);
        if words > self.found.len().saturating_mul(Reach::WORDS_PER_PLACE) {
            match direction {
                Direction::Forward => self.found.sort_unstable(),
                Direction::Backward => self.found.sort_unstable_by(|a, b| b.cmp(a)),
            }
            return Ok(());
        }

        self.order.reserve(places);
        let mut placed = true;
        let mut min_word = usize::MAX;
        let mut max_word = 0_usize;
        for &place in &self.found {
            placed &= place < places && self.order.insert(place);
            let word = (place / bitmap::Bitmap::BITS) as usize;
            min_word = min_word.min(word);
            max_word = max_word.max(word);
        }
        self.found.clear();
        let found = &mut self.found;
        if min_word <= max_word {
            self.order
                .drain_range(direction, min_word, max_word + 1, |place| found.push(place));
        }
        if placed {
            Ok(())
        } else {
            Err(engine::InvariantError { at: "reach::sort" })
        }
    }

    pub(crate) fn places(&self) -> impl Iterator<Item = u32> + '_ {
        self.found.iter().copied()
    }

    // Marks the row; false when it already was.
    #[cfg(test)]
    fn visit(
        &mut self,
        row: slot::Row,
        place: &impl Fn(slot::Row) -> Result<Option<u32>, engine::InvariantError>,
    ) -> Result<bool, engine::InvariantError> {
        let mark = self
            .mark
            .get_mut(row)
            .ok_or(engine::InvariantError { at: "reach::visit" })?;
        if *mark == self.generation {
            return Ok(false);
        }

        *mark = self.generation;
        if let Some(place) = place(row)? {
            self.found.push(place);
        }
        Ok(true)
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
impl Clone for Reach {
    fn clone(&self) -> Reach {
        Reach {
            mark: self.mark.clone(),
            generation: self.generation,
            #[cfg(test)]
            stack: self.stack.clone(),
            bfs: self.bfs.clone(),
            bfs_head: self.bfs_head,
            found: self.found.clone(),
            order: self.order.clone(),
        }
    }

    fn clone_from(&mut self, source: &Reach) {
        self.mark.clone_from(&source.mark);
        self.generation = source.generation;
        #[cfg(test)]
        self.stack.clone_from(&source.stack);
        self.bfs.clone_from(&source.bfs);
        self.bfs_head = source.bfs_head;
        self.found.clone_from(&source.found);
        self.order.clone_from(&source.order);
    }
}

impl Queue {
    const BITS: u32 = u64::BITS;

    pub(crate) fn new() -> Queue {
        Queue {
            words: Vec::new(),
            active_len: 0,
            #[cfg(test)]
            direction: Direction::Forward,
            min_word: usize::MAX,
            max_word: 0,
            cursor: 0,
            started: false,
            last: None,
        }
    }

    // The words a queue of `slots` slots reads in a full pass.
    pub(crate) fn words(slots: u32) -> u64 {
        u64::from(slots.div_ceil(Queue::BITS))
    }

    pub(crate) fn open(
        &mut self,
        slots: u32,
        #[cfg_attr(
            not(test),
            expect(unused_variables, reason = "direction is checked in unit tests")
        )]
        direction: Direction,
    ) {
        let needed = slots.div_ceil(Queue::BITS) as usize;
        if self.words.len() < needed {
            self.words.resize(needed, 0);
        }
        self.active_len = needed;
        #[cfg(test)]
        {
            self.direction = direction;
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.cursor = 0;
        self.started = false;
        self.last = None;
    }

    #[inline]
    pub(crate) fn insert_forward(&mut self, slot: u32) -> Result<(), engine::InvariantError> {
        let misplaced = engine::InvariantError {
            at: "queue::insert",
        };
        if self.last.is_some_and(|last| slot <= last) {
            return Err(misplaced);
        }
        let w = (slot / Queue::BITS) as usize;
        if w >= self.active_len {
            return Err(misplaced);
        }
        let word = self.words.get_mut(w).ok_or(misplaced)?;
        *word |= 1 << (slot % Queue::BITS);
        if w < self.min_word {
            self.min_word = w;
        }
        if w > self.max_word {
            self.max_word = w;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn insert_backward(&mut self, slot: u32) -> Result<(), engine::InvariantError> {
        let misplaced = engine::InvariantError {
            at: "queue::insert",
        };
        if self.last.is_some_and(|last| slot >= last) {
            return Err(misplaced);
        }
        let w = (slot / Queue::BITS) as usize;
        if w >= self.active_len {
            return Err(misplaced);
        }
        let word = self.words.get_mut(w).ok_or(misplaced)?;
        *word |= 1 << (slot % Queue::BITS);
        if w < self.min_word {
            self.min_word = w;
        }
        if w > self.max_word {
            self.max_word = w;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn pop_forward(&mut self) -> Option<u32> {
        if self.min_word > self.max_word {
            return None;
        }
        if !self.started {
            self.cursor = self.min_word;
            self.started = true;
        }
        while self.cursor <= self.max_word {
            let word = self.words.get_mut(self.cursor)?;
            let bits = *word;
            if bits == 0 {
                self.cursor += 1;
                continue;
            }
            let bit = bits.trailing_zeros();
            *word = bits & (bits - 1);
            let slot = u32::try_from(self.cursor).ok()?.checked_mul(Queue::BITS)? + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        None
    }

    #[inline]
    pub(crate) fn pop_backward(&mut self) -> Option<u32> {
        if self.min_word > self.max_word {
            return None;
        }
        if !self.started {
            self.cursor = self.max_word;
            self.started = true;
        }
        loop {
            let word = self.words.get_mut(self.cursor)?;
            let bits = *word;
            if bits == 0 {
                if self.cursor <= self.min_word {
                    self.min_word = usize::MAX;
                    self.max_word = 0;
                    return None;
                }
                self.cursor -= 1;
                continue;
            }
            let bit = Queue::BITS - 1 - bits.leading_zeros();
            *word = bits & !(1 << bit);
            let slot = u32::try_from(self.cursor).ok()?.checked_mul(Queue::BITS)? + bit;
            self.last = Some(slot);
            return Some(slot);
        }
    }

    #[cfg(test)]
    pub(crate) fn insert(&mut self, slot: u32) -> Result<(), engine::InvariantError> {
        match self.direction {
            Direction::Forward => self.insert_forward(slot),
            Direction::Backward => self.insert_backward(slot),
        }
    }

    // The next slot in the queue's direction, None once every word is passed.
    #[cfg(test)]
    pub(crate) fn pop(&mut self) -> Option<u32> {
        match self.direction {
            Direction::Forward => self.pop_forward(),
            Direction::Backward => self.pop_backward(),
        }
    }

    // Empties the queue, as it was new, and returns the words its pass read.
    pub(crate) fn close(&mut self) -> u64 {
        let words = self.active_len as u64;
        if self.min_word <= self.max_word {
            let end = self.max_word.saturating_add(1).min(self.words.len());
            if let Some(slice) = self.words.get_mut(self.min_word..end) {
                slice.fill(0);
            }
        }
        self.active_len = 0;
        #[cfg(test)]
        {
            self.direction = Direction::Forward;
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.cursor = 0;
        self.started = false;
        self.last = None;
        words
    }
}

#[cfg(test)]
mod tests {
    use crate::index::Key as _;
    use crate::{engine, slot};

    // A chain of rows, each reaching the next, and every row placed at its slot reversed but
    // those `unplaced` holds.
    fn explored(reach: &mut super::Reach, rows: u32, starts: &[u32], unplaced: &[u32]) {
        reach.reset(rows);
        reach
            .explore(
                starts.iter().map(|&slot| slot::Row::from_slot(slot)),
                |row, next| {
                    let slot = u32::try_from(row.slot()).unwrap();
                    Ok::<_, engine::InvariantError>(
                        (next == 0 && slot % 3 == 0 && slot + 1 < rows)
                            .then(|| slot::Row::from_slot(slot + 1)),
                    )
                },
                |row| {
                    let slot = u32::try_from(row.slot()).unwrap();
                    Ok((!unplaced.contains(&slot)).then_some(rows - 1 - slot))
                },
            )
            .unwrap();
    }

    // The bitmap's order is the sort's whatever the share of places found, in either direction,
    // and a row without a place is passed over.
    #[test]
    fn the_bitmap_puts_the_places_in_the_order_the_sort_does() {
        let rows = 1000;
        let starts: Vec<u32> = (0..rows)
            .filter(|slot| slot % 7 == 0 || slot % 11 == 3)
            .collect();
        for direction in [super::Direction::Forward, super::Direction::Backward] {
            let mut listed = Vec::new();
            // Three starts among many places sort, every start passes over the bitmap of 1,000
            // places, and sorts again among a million.
            for (count, places) in [(3, 40_000), (starts.len(), rows), (starts.len(), 1_000_000)] {
                let mut reach = super::Reach::new();
                explored(&mut reach, rows, starts.get(..count).unwrap(), &[0, 21]);
                reach.sort(direction, places).unwrap();
                let got: Vec<u32> = reach.places().collect();

                let mut expected = got.clone();
                expected.sort_unstable();
                if direction == super::Direction::Backward {
                    expected.reverse();
                }
                assert_eq!(got, expected);
                assert!(!got.contains(&(rows - 1)) && !got.contains(&(rows - 1 - 21)));
                listed.push(got);
            }
            assert_eq!(listed.get(1), listed.get(2));
        }
    }

    #[test]
    fn a_place_beyond_the_factor_is_an_invariant_error() {
        let mut reach = super::Reach::new();
        explored(&mut reach, 1000, &(0..1000).collect::<Vec<_>>(), &[]);
        assert!(reach.sort(super::Direction::Forward, 10).is_err());
    }

    fn drain(queue: &mut super::Queue) -> Vec<u32> {
        std::iter::from_fn(|| queue.pop()).collect()
    }

    #[test]
    fn slots_come_out_in_the_queue_direction() {
        let mut queue = super::Queue::new();
        queue.open(200, super::Direction::Forward);
        for slot in [130, 3, 64, 63, 199, 0] {
            queue.insert(slot).unwrap();
        }
        assert_eq!(drain(&mut queue), vec![0, 3, 63, 64, 130, 199]);
        assert_eq!(queue.close(), 4);

        queue.open(200, super::Direction::Backward);
        for slot in [130, 3, 64, 63, 199, 0, 3] {
            queue.insert(slot).unwrap();
        }
        assert_eq!(drain(&mut queue), vec![199, 130, 64, 63, 3, 0]);
        queue.close();
        assert_eq!(queue, super::Queue::new());
    }

    #[test]
    fn a_slot_added_while_taking_is_taken_in_turn() {
        let mut queue = super::Queue::new();
        queue.open(300, super::Direction::Backward);
        queue.insert(290).unwrap();
        assert_eq!(queue.pop(), Some(290));
        queue.insert(5).unwrap();
        queue.insert(289).unwrap();
        assert_eq!(queue.pop(), Some(289));
        queue.insert(70).unwrap();
        assert_eq!(drain(&mut queue), vec![70, 5]);
    }

    #[test]
    fn a_slot_behind_the_last_taken_or_outside_is_an_invariant_error() {
        let mut queue = super::Queue::new();
        queue.open(100, super::Direction::Forward);
        queue.insert(10).unwrap();
        assert_eq!(queue.pop(), Some(10));
        assert!(queue.insert(10).is_err());
        assert!(queue.insert(9).is_err());
        assert!(queue.insert(128).is_err());
        assert!(queue.insert(11).is_ok());
    }

    #[test]
    fn queue_windowed_close_clears_unpopped_words_across_reuses() {
        let mut queue = super::Queue::new();
        queue.open(512, super::Direction::Forward);
        for slot in [65_u32, 130, 320, 450] {
            queue.insert(slot).unwrap();
        }
        assert_eq!(queue.pop(), Some(65));
        // Close with unpopped bits remaining across multiple high words.
        let words = queue.close();
        assert_eq!(words, super::Queue::words(512));

        // Reopen in backward direction and ensure no stale bits remain.
        queue.open(512, super::Direction::Backward);
        queue.insert(200).unwrap();
        queue.insert(10).unwrap();
        assert_eq!(drain(&mut queue), vec![200, 10]);
        queue.close();

        // Empty open/close must leave the queue clean and return word count.
        queue.open(128, super::Direction::Forward);
        assert_eq!(queue.pop(), None);
        assert_eq!(queue.close(), super::Queue::words(128));
    }
}
