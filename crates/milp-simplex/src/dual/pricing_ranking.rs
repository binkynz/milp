//! Indexed binary heap for CHUZR.
//!
//! Key δ²/w with −0 normalised and the smaller basic variable winning a tie, so the heap top equals the scan's choice; work returned per operation.
//!
//! # References
//!
//! - J. W. J. Williams (1964). Algorithm 232: Heapsort. Communications of the ACM 7(6):347-348.

use std::cmp::Ordering;

use milp_core::index;

use crate::dual::pivot;
use crate::{session, slot};

// The listed rows in a heap by score, for CHUZR on a large basis: the positions whose δ or
// weight changed since they were keyed, to key again at the next CHUZR, and the listed positions
// whose score is not a number, which have no place in the heap.
#[derive(Debug, PartialEq)]
pub(crate) struct Ranking {
    heap: Heap,
    pending: index::Vec<slot::Position, bool>,
    dirty: Vec<slot::Position>,
    unordered: index::Vec<slot::Position, bool>,
    nans: u32,
    upkeep: Upkeep,
    frontier: Vec<usize>,
}

impl Ranking {
    pub(crate) fn new(rows: u32) -> Ranking {
        let mut flags = index::Vec::new();
        flags.fill(rows, false);
        Ranking {
            heap: Heap::new(rows),
            pending: flags.clone(),
            dirty: Vec::new(),
            unordered: flags,
            nans: 0,
            upkeep: Upkeep::Rebuild,
            frontier: Vec::new(),
        }
    }

    pub(crate) fn append(&mut self) {
        self.heap.append();
        self.pending.push(false);
        self.unordered.push(false);
        self.upkeep = Upkeep::Rebuild;
    }

    // Every listed row is to be keyed again at the next CHUZR.
    pub(crate) fn forget(&mut self) {
        self.upkeep = Upkeep::Rebuild;
    }

    pub(crate) fn is_kept(&self) -> bool {
        self.upkeep == Upkeep::Kept
    }

    // Whether a listed row's score is not a number, so that only the list's order decides.
    pub(crate) fn is_unordered(&self) -> bool {
        self.nans > 0
    }

    // The δ or the weight of `position` changed.
    pub(crate) fn mark(&mut self, position: slot::Position) -> Result<(), session::InvariantError> {
        if !self.is_kept() {
            return Ok(());
        }
        let pending = self
            .pending
            .get_mut(position)
            .ok_or(session::InvariantError {
                at: &"ranking::mark",
            })?;
        if !*pending {
            *pending = true;
            self.dirty.push(position);
        }
        Ok(())
    }

    pub(crate) fn next_dirty(&mut self) -> Option<slot::Position> {
        let position = self.dirty.pop()?;
        if let Some(pending) = self.pending.get_mut(position) {
            *pending = false;
        }
        Some(position)
    }

    // An empty heap, to be staged from the whole list.
    pub(crate) fn clear(&mut self) {
        self.heap.clear();
        while self.next_dirty().is_some() {}
        self.unordered.values_mut().fill(false);
        self.nans = 0;
        self.upkeep = Upkeep::Kept;
    }

    // A listed row keyed afresh; returns the work.
    pub(crate) fn key(&mut self, entry: Entry) -> Result<u64, session::InvariantError> {
        let position = entry.position();
        self.order(position, entry.is_ordered())?;
        if entry.is_ordered() {
            self.heap.set(entry)
        } else {
            self.heap.remove(position)
        }
    }

    // A listed row keyed afresh while the heap is rebuilt, ordered by the next `heapify`.
    pub(crate) fn stage(&mut self, entry: Entry) -> Result<(), session::InvariantError> {
        self.order(entry.position(), entry.is_ordered())?;
        if entry.is_ordered() {
            self.heap.stage(entry)?;
        }
        Ok(())
    }

    pub(crate) fn heapify(&mut self) -> Result<u64, session::InvariantError> {
        self.heap.heapify()
    }

    // A row taken off the list; returns the work.
    pub(crate) fn unlist(
        &mut self,
        position: slot::Position,
    ) -> Result<u64, session::InvariantError> {
        self.order(position, true)?;
        self.heap.remove(position)
    }

    // The best entry `excluded` allows, found from the top through the excluded ones, and
    // whether another such entry has its score: those sit where every entry above them scores at
    // least as much. Returns the entries looked at as the work.
    pub(crate) fn top(
        &mut self,
        excluded: impl Fn(slot::Position) -> bool,
    ) -> (Option<(Entry, pivot::Tie)>, u64) {
        let mut work: u64 = 0;
        self.frontier.clear();
        let best = if let Some(&root) = self.heap.get(0) {
            work = 1;
            if !excluded(root.position()) {
                Some((0_usize, root))
            } else {
                self.children(0);
                let mut found = None;
                while let Some(at) = self.frontier_best() {
                    let slot = self.frontier.swap_remove(at);
                    work = work.saturating_add(1);
                    let Some(&entry) = self.heap.get(slot) else {
                        continue;
                    };
                    if !excluded(entry.position()) {
                        found = Some((slot, entry));
                        break;
                    }
                    self.children(slot);
                }
                found
            }
        } else {
            None
        };
        let Some((chosen, best)) = best else {
            self.frontier.clear();
            return (None, work);
        };

        let mut tie = pivot::Tie::Alone;
        if chosen == 0 {
            self.frontier.clear();
            for child in [1_usize, 2_usize] {
                let Some(&entry) = self.heap.get(child) else {
                    continue;
                };
                work = work.saturating_add(1);
                match entry.compare(&best) {
                    Ordering::Less => {}
                    Ordering::Equal if !excluded(entry.position()) => {
                        tie = pivot::Tie::Tied;
                        self.frontier.clear();
                        return (Some((best, tie)), work);
                    }
                    _ => self.frontier.push(child),
                }
            }
        } else {
            self.children(chosen);
        }
        while let Some(slot) = self.frontier.pop() {
            let Some(&entry) = self.heap.get(slot) else {
                continue;
            };
            work = work.saturating_add(1);
            match entry.compare(&best) {
                Ordering::Less => continue,
                Ordering::Equal if !excluded(entry.position()) => {
                    tie = pivot::Tie::Tied;
                    break;
                }
                _ => self.children(slot),
            }
        }
        self.frontier.clear();
        (Some((best, tie)), work)
    }

    // The frontier's place holding the entry that belongs highest.
    fn frontier_best(&self) -> Option<usize> {
        let mut best: Option<(usize, &Entry)> = None;
        for (at, &slot) in self.frontier.iter().enumerate() {
            let Some(entry) = self.heap.get(slot) else {
                continue;
            };
            if best.is_none_or(|(_, top)| entry.above(top)) {
                best = Some((at, entry));
            }
        }
        best.map(|(at, _)| at)
    }

    fn children(&mut self, slot: usize) {
        let left = slot.saturating_mul(2).saturating_add(1);
        for child in [left, left.saturating_add(1)] {
            if self.heap.get(child).is_some() {
                self.frontier.push(child);
            }
        }
    }

    // Records whether the score of `position` is a number.
    fn order(
        &mut self,
        position: slot::Position,
        ordered: bool,
    ) -> Result<(), session::InvariantError> {
        let unordered = self
            .unordered
            .get_mut(position)
            .ok_or(session::InvariantError {
                at: &"ranking::order",
            })?;
        match (*unordered, ordered) {
            (true, true) => self.nans = self.nans.saturating_sub(1),
            (false, false) => self.nans = self.nans.saturating_add(1),
            _ => {}
        }
        *unordered = !ordered;
        Ok(())
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Ranking {
    fn clone(&self) -> Ranking {
        Ranking {
            heap: self.heap.clone(),
            pending: self.pending.clone(),
            dirty: self.dirty.clone(),
            unordered: self.unordered.clone(),
            nans: self.nans,
            upkeep: self.upkeep,
            frontier: Vec::new(),
        }
    }

    fn clone_from(&mut self, source: &Ranking) {
        self.heap.clone_from(&source.heap);
        self.pending.clone_from(&source.pending);
        self.dirty.clone_from(&source.dirty);
        self.unordered.clone_from(&source.unordered);
        self.nans = source.nans;
        self.upkeep = source.upkeep;
        self.frontier.clear();
    }
}

// One listed row as CHUZR's heap orders it: its steepest-edge score δ²/w, its basic variable,
// which wins a tie when smaller, and the row as CHUZR returns it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Entry {
    score: f64,
    var: slot::Var,
    leaving: pivot::Leaving,
}

impl Entry {
    // Adding zero turns a score of −0 into +0, which `==` already holds equal to it, so the total
    // order below agrees with `>` and `==` on every score that is a number.
    pub(crate) fn new(leaving: pivot::Leaving, score: f64) -> Entry {
        Entry {
            score: score + 0.0,
            var: leaving.var,
            leaving,
        }
    }

    pub(crate) fn leaving(self) -> pivot::Leaving {
        self.leaving
    }

    // The larger score, ties to the smaller variable: the row `Choice::better` prefers.
    #[inline]
    fn above(&self, other: &Entry) -> bool {
        self.score > other.score || (self.score == other.score && self.var < other.var)
    }

    // How the scores compare, in the total order `above` uses.
    fn compare(&self, other: &Entry) -> Ordering {
        self.score.total_cmp(&other.score)
    }

    // A score that is not a number has no place in the order.
    fn is_ordered(&self) -> bool {
        !self.score.is_nan()
    }

    fn position(&self) -> slot::Position {
        self.leaving.position
    }
}

// A binary heap of entries, at most one per basis position, with the one `Entry::above` puts
// first on top, and each position's place in it, so that a position's entry is keyed again or
// taken out where it stands. Every operation returns its work: one unit, and one for each level
// an entry moves.
#[derive(Debug, PartialEq)]
struct Heap {
    entries: Vec<Entry>,
    slots: index::Vec<slot::Position, Option<u32>>,
}

impl Heap {
    fn new(rows: u32) -> Heap {
        let mut slots = index::Vec::new();
        slots.fill(rows, None);
        Heap {
            entries: Vec::new(),
            slots,
        }
    }

    fn append(&mut self) {
        self.slots.push(None);
    }

    fn get(&self, slot: usize) -> Option<&Entry> {
        self.entries.get(slot)
    }

    fn clear(&mut self) {
        for entry in &self.entries {
            if let Some(slot) = self.slots.get_mut(entry.position()) {
                *slot = None;
            }
        }
        self.entries.clear();
    }

    // The entry of a position, in place of any it had.
    fn set(&mut self, entry: Entry) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError { at: &"heap::set" };
        let position = entry.position();
        let (slot, direction) = match *self.slots.get(position).ok_or(missing)? {
            Some(slot) => {
                let slot = slot as usize;
                let dst = self.entries.get_mut(slot).ok_or(missing)?;
                let prev = *dst;
                *dst = entry;
                let direction = if entry.above(&prev) {
                    Move::Up
                } else if prev.above(&entry) {
                    Move::Down
                } else {
                    Move::Stay
                };
                (slot, direction)
            }
            None => {
                self.entries.push(entry);
                let slot = self.entries.len().saturating_sub(1);
                *self.slots.get_mut(position).ok_or(missing)? = Some(Heap::index(slot)?);
                (slot, Move::Up)
            }
        };
        let steps = match direction {
            Move::Up => self.sift_up(slot)?.1,
            Move::Down => self.sift_down(slot)?.1,
            Move::Stay => 0,
        };
        Ok(steps.saturating_add(1))
    }

    // Takes a position's entry out, if it has one.
    fn remove(&mut self, position: slot::Position) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"heap::remove",
        };
        let Some(slot) = self.slots.get_mut(position).ok_or(missing)?.take() else {
            return Ok(0);
        };
        let slot = slot as usize;
        let last = self.entries.len().saturating_sub(1);
        if slot > last {
            return Err(missing);
        }
        self.entries.swap_remove(slot);
        if slot == last {
            return Ok(1);
        }
        let moved = self.entries.get(slot).ok_or(missing)?.position();
        *self.slots.get_mut(moved).ok_or(missing)? = Some(Heap::index(slot)?);
        let (slot, up) = self.sift_up(slot)?;
        let down = if up == 0 { self.sift_down(slot)?.1 } else { 0 };
        Ok(up.saturating_add(down).saturating_add(1))
    }

    // An entry put in place by the next `heapify`, in any order until then.
    fn stage(&mut self, entry: Entry) -> Result<(), session::InvariantError> {
        let slot = Heap::index(self.entries.len())?;
        *self
            .slots
            .get_mut(entry.position())
            .ok_or(session::InvariantError { at: &"heap::stage" })? = Some(slot);
        self.entries.push(entry);
        Ok(())
    }

    fn heapify(&mut self) -> Result<u64, session::InvariantError> {
        let mut steps: u64 = 0;
        for slot in (0..self.entries.len() / 2).rev() {
            let (_, down) = self.sift_down(slot)?;
            steps = steps.saturating_add(down).saturating_add(1);
        }
        Ok(steps)
    }

    fn index(slot: usize) -> Result<u32, session::InvariantError> {
        u32::try_from(slot).map_err(|_| session::InvariantError { at: &"heap::index" })
    }

    fn sift_up(&mut self, mut slot: usize) -> Result<(usize, u64), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"heap::sift_up",
        };
        let _ = Heap::index(slot)?;
        let entries = self.entries.as_mut_slice();
        let moved = *entries.get(slot).ok_or(missing)?;
        let mut steps: u64 = 0;
        while slot > 0 {
            let parent = (slot - 1) / 2;
            let parent_entry = *entries.get(parent).ok_or(missing)?;
            if !moved.above(&parent_entry) {
                break;
            }
            *entries.get_mut(slot).ok_or(missing)? = parent_entry;
            *self.slots.get_mut(parent_entry.position()).ok_or(missing)? = Some(slot as u32);
            slot = parent;
            steps = steps.saturating_add(1);
        }
        if steps > 0 {
            *entries.get_mut(slot).ok_or(missing)? = moved;
            *self.slots.get_mut(moved.position()).ok_or(missing)? = Some(slot as u32);
        }
        Ok((slot, steps))
    }

    fn sift_down(&mut self, mut slot: usize) -> Result<(usize, u64), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"heap::sift_down",
        };
        let len = self.entries.len();
        let _ = Heap::index(len)?;
        let entries = self.entries.as_mut_slice();
        let moved = *entries.get(slot).ok_or(missing)?;
        let mut steps: u64 = 0;
        loop {
            let left = 2 * slot + 1;
            if left >= len {
                break;
            }
            let (child, child_entry) = match entries.get(left..left + 2) {
                Some(&[left_entry, right_entry]) => {
                    if right_entry.above(&left_entry) {
                        (left + 1, right_entry)
                    } else {
                        (left, left_entry)
                    }
                }
                _ => (left, *entries.get(left).ok_or(missing)?),
            };
            if !child_entry.above(&moved) {
                break;
            }
            *entries.get_mut(slot).ok_or(missing)? = child_entry;
            *self.slots.get_mut(child_entry.position()).ok_or(missing)? = Some(slot as u32);
            slot = child;
            steps = steps.saturating_add(1);
        }
        if steps > 0 {
            *entries.get_mut(slot).ok_or(missing)? = moved;
            *self.slots.get_mut(moved.position()).ok_or(missing)? = Some(slot as u32);
        }
        Ok((slot, steps))
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Heap {
    fn clone(&self) -> Heap {
        Heap {
            entries: self.entries.clone(),
            slots: self.slots.clone(),
        }
    }

    fn clone_from(&mut self, source: &Heap) {
        self.entries.clone_from(&source.entries);
        self.slots.clone_from(&source.slots);
    }
}

// Direction an updated heap entry can violate the heap property against its previous key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Move {
    Up,
    Down,
    Stay,
}

// Whether the heap holds the current key of every listed row whose score is a number, or is to be
// built again from the list at the next CHUZR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Upkeep {
    Kept,
    Rebuild,
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use milp_core::index::Key as _;

    use crate::dual::{pivot, pricing_ranking as ranking};
    use crate::slot;
    use crate::state::partition;

    fn entry(slot: u32, score: f64) -> ranking::Entry {
        let var = slot::Var::from_slot(slot);
        ranking::Entry::new(
            pivot::Leaving {
                position: slot::Position::from_slot(slot),
                var,
                infeasibility: 1.0,
            },
            score,
        )
    }

    fn drained(mut heap: ranking::Heap) -> Vec<ranking::Entry> {
        let mut out = Vec::new();
        while let Some(&entry) = heap.get(0) {
            out.push(entry);
            assert!(heap.remove(entry.position()).unwrap() >= 1);
        }
        out
    }

    // Pushed one by one or staged and heapified, entries come off in the order `above` gives, which
    // is a sort by score descending and then by variable, with ties among equal scores, −0 and +∞
    // included.
    #[test]
    fn entries_come_off_in_the_order_above_gives() {
        let scores = [0.0, -0.0, 1.0, f64::INFINITY, 2.5, 1.0, 1e-300, 7.0];
        for seed in 0..20_u64 {
            let entries: Vec<ranking::Entry> = (0..60_u32)
                .map(|slot| {
                    let draw = partition::SplitMix::mix(seed ^ u64::from(slot));
                    entry(
                        slot,
                        *scores.get((draw % scores.len() as u64) as usize).unwrap(),
                    )
                })
                .collect();

            let mut expected = entries.clone();
            expected.sort_by(|a, b| {
                if a.above(b) {
                    Ordering::Less
                } else if b.above(a) {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            });

            let mut pushed = ranking::Heap::new(60);
            let mut staged = ranking::Heap::new(60);
            for &entry in &entries {
                assert!(pushed.set(entry).unwrap() >= 1);
                staged.stage(entry).unwrap();
            }
            let _ = staged.heapify().unwrap();
            assert_eq!(drained(pushed), expected);
            assert_eq!(drained(staged), expected);
        }
    }

    // −0 is +0 to the order, as `==` holds them, so the variable decides between them.
    #[test]
    fn a_negative_zero_score_ties_with_zero() {
        let (low, high) = (entry(4, -0.0), entry(3, 0.0));
        assert_eq!(low.compare(&high), Ordering::Equal);
        assert!(high.above(&low));
        assert!(!low.above(&high));
    }

    // Keyed again or taken out where they stand, entries keep the order.
    #[test]
    fn entries_keyed_again_or_taken_out_keep_the_order() {
        let mut heap = ranking::Heap::new(30);
        for slot in 0..30_u32 {
            let _ = heap.set(entry(slot, f64::from(slot % 7))).unwrap();
        }
        for slot in 0..30_u32 {
            let draw = partition::SplitMix::mix(u64::from(slot));
            match draw % 3 {
                0 => {
                    let _ = heap.remove(slot::Position::from_slot(slot)).unwrap();
                }
                1 => {
                    let _ = heap.set(entry(slot, (draw % 11) as f64)).unwrap();
                }
                _ => {}
            }
        }
        let _ = heap.remove(slot::Position::from_slot(3)).unwrap();
        let left = drained(heap);
        assert!(
            left.windows(2)
                .all(|pair| !pair.get(1).unwrap().above(pair.first().unwrap()))
        );
        let mut slots: Vec<usize> = left.iter().map(|entry| entry.position().slot()).collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), left.len());
    }

    #[test]
    fn top_detects_ties_across_excluded_roots_and_frontiers() {
        let scores = [5.0, 5.0, 5.0, 3.0, 3.0, 3.0, 2.0, 1.0, 1.0, 0.5];
        for mask in 0_u32..(1_u32 << scores.len()) {
            let mut rank = ranking::Ranking::new(scores.len() as u32);
            rank.clear();
            let entries: Vec<ranking::Entry> = scores
                .iter()
                .enumerate()
                .map(|(slot, &score)| entry(slot as u32, score))
                .collect();
            for &item in &entries {
                rank.stage(item).unwrap();
            }
            let _ = rank.heapify().unwrap();

            let excluded = |pos: slot::Position| ((mask >> pos.slot()) & 1) != 0;
            let (got, _) = rank.top(excluded);

            let mut expected_best: Option<ranking::Entry> = None;
            for &item in &entries {
                if excluded(item.position()) {
                    continue;
                }
                if expected_best.is_none_or(|best| item.above(&best)) {
                    expected_best = Some(item);
                }
            }
            let expected = expected_best.map(|best| {
                let ties = entries
                    .iter()
                    .filter(|item| {
                        !excluded(item.position())
                            && item.position() != best.position()
                            && item.compare(&best) == Ordering::Equal
                    })
                    .count();
                let tie = if ties > 0 {
                    pivot::Tie::Tied
                } else {
                    pivot::Tie::Alone
                };
                (best, tie)
            });
            assert_eq!(got, expected, "mask {mask:#x}");
        }
    }
}
