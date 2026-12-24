//! Vector of primal infeasibilities for CHUZR.
//!
//! Staleness rules force a full look after any x_B move outside a pivot; rows found feasible are dropped; debug audit of the invariant.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use milp_core::index::{self, Key as _};

use crate::dual::{pivot, pricing_ranking as ranking};
use crate::sparse::scattered;
use crate::{counter, session, slot};

// The basis positions that may be primal infeasible: every infeasible one is listed. A pivot
// moves x_B only where α_q and the flips' column have entries, so those positions are listed
// after it; anything else that moves x_B makes the list stale, and the next CHUZR looks at every
// position again. CHUZR drops the positions it finds feasible. The list keeps the order rows were
// listed in; a position taken off it leaves its slot behind until the list is compacted. While
// CHUZR ranks them, the ranking keeps the listed rows in a heap by score as well.
#[derive(Debug, PartialEq)]
pub(crate) struct Candidates {
    listing: index::Vec<slot::Position, Listing>,
    list: Vec<slot::Position>,
    listed: u32,
    freshness: Freshness,
    ranking: ranking::Ranking,
}

impl Candidates {
    // The entries a copy of the candidates writes: each row's listing and the list itself.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([self.listing.len(), self.list.len()])
    }

    pub(crate) fn new(rows: u32) -> Candidates {
        let mut listing = index::Vec::new();
        listing.fill(rows, Listing::Unlisted);

        Candidates {
            listing,
            list: Vec::new(),
            listed: 0,
            freshness: Freshness::Stale,
            ranking: ranking::Ranking::new(rows),
        }
    }

    pub(crate) fn append(&mut self) {
        self.listing.push(Listing::Unlisted);
        self.ranking.append();
        self.freshness = Freshness::Stale;
    }

    pub(crate) fn invalidate(&mut self) {
        self.freshness = Freshness::Stale;
    }

    // Every listed row's weight changed, or the tolerance its δ is measured by: the next ranked
    // CHUZR keys every listed row again, and the list stays as it is.
    pub(crate) fn rekey(&mut self) {
        self.ranking.forget();
    }

    // The weight of `position` changed.
    pub(crate) fn mark(&mut self, position: slot::Position) -> Result<(), session::InvariantError> {
        self.ranking.mark(position)
    }

    // Returns the positions listed or listed again, or `0` on the early-return
    // fast paths (stale list, or unranked heap with every row already listed).
    pub(crate) fn touch(
        &mut self,
        moved: &[&scattered::Scattered<slot::Position>],
    ) -> Result<u64, session::InvariantError> {
        if self.freshness == Freshness::Stale {
            return Ok(0);
        }
        let kept = self.ranking.is_kept();
        if !kept && self.listed == self.listing.count() {
            return Ok(0);
        }

        let mut touched: u64 = 0;
        for &vector in moved {
            for &position in vector.keys_slice() {
                if kept {
                    self.list(position)?;
                } else {
                    self.list_unranked(position)?;
                }
                touched = touched.saturating_add(1);
            }
        }
        Ok(touched)
    }

    // Returns the positions listed or listed again.
    pub(crate) fn touch_position(
        &mut self,
        position: slot::Position,
    ) -> Result<u64, session::InvariantError> {
        if self.freshness == Freshness::Stale {
            return Ok(0);
        }

        self.list(position)?;
        Ok(1)
    }

    // Ready for a CHUZR: a stale list becomes every position, in position order, with the heap to
    // be built again. Returns whether it was made afresh.
    pub(crate) fn prepare(&mut self) -> bool {
        if self.freshness == Freshness::Fresh {
            return false;
        }
        self.ranking.forget();
        self.list.clear();
        for (slot, listing) in (0..).zip(self.listing.values_mut()) {
            *listing = Listing::Listed(slot);
            self.list.push(slot::Position::from_slot(slot));
        }
        self.listed = self.listing.count();
        self.freshness = Freshness::Fresh;
        true
    }

    pub(crate) fn rows(&self) -> u32 {
        self.listing.count()
    }

    pub(crate) fn listed(&self) -> u64 {
        u64::from(self.listed)
    }

    // Keeps the listed positions `keep` returns true for, in the order they were listed, and
    // stops asking once it fails.
    pub(crate) fn retain(
        &mut self,
        mut keep: impl FnMut(slot::Position) -> Result<bool, session::InvariantError>,
    ) -> Result<(), session::InvariantError> {
        self.compact(|_, position| keep(position))
    }

    // Keys the listed rows whose δ or weight changed, or every listed row when the heap is to be
    // rebuilt, and drops those `evaluate` finds feasible; returns the work, and the part of it
    // that ordered a rebuilt heap.
    pub(crate) fn rank(
        &mut self,
        evaluate: impl FnMut(slot::Position) -> Result<Option<ranking::Entry>, session::InvariantError>,
    ) -> Result<(u64, u64), session::InvariantError> {
        let ranked = self.keyed(evaluate);
        // A heap left part built or part keyed would steer a later CHUZR as if it held every
        // listed row's key: on a failure it is built again at the next.
        if ranked.is_err() {
            self.ranking.forget();
        }
        ranked
    }

    // Whether a listed row's score is not a number, so that only the list's order decides.
    pub(crate) fn is_unordered(&self) -> bool {
        self.ranking.is_unordered()
    }

    // The best listed entry `excluded` allows, by score and then rank, tied when another allowed
    // entry has its score; returns the work as well.
    pub(crate) fn top(
        &mut self,
        excluded: impl Fn(slot::Position) -> bool,
    ) -> (Option<(ranking::Entry, pivot::Tie)>, u64) {
        self.ranking.top(excluded)
    }

    // One pass over the list in its order that asks `keep` of every listed position, takes off
    // the ones it returns false for and moves the rest up into the slots left behind. Once `keep`
    // or a removal fails, the rest are kept without asking, and the first failure is returned.
    fn compact(
        &mut self,
        mut keep: impl FnMut(&mut Candidates, slot::Position) -> Result<bool, session::InvariantError>,
    ) -> Result<(), session::InvariantError> {
        let mut list = std::mem::take(&mut self.list);
        let mut failure = Ok(());
        let mut kept: u32 = 0;
        for read in 0..list.len() {
            let Some(&position) = list.get(read) else {
                break;
            };
            if !self.is_listed_at(position, read) {
                continue;
            }
            if failure.is_ok() {
                match keep(self, position) {
                    Ok(true) => {}
                    Ok(false) => {
                        failure = self.unlist(position).map(|_| ());
                        continue;
                    }
                    Err(error) => failure = Err(error),
                }
            }
            if kept as usize != read
                && let (Some(slot), Some(listing)) =
                    (list.get_mut(kept as usize), self.listing.get_mut(position))
            {
                *slot = position;
                *listing = Listing::Listed(kept);
            }
            kept = kept.saturating_add(1);
        }
        list.truncate(kept as usize);
        self.list = list;
        failure
    }

    fn keyed(
        &mut self,
        mut evaluate: impl FnMut(
            slot::Position,
        ) -> Result<Option<ranking::Entry>, session::InvariantError>,
    ) -> Result<(u64, u64), session::InvariantError> {
        let mut work: u64 = 0;
        let mut built: u64 = 0;
        if self.ranking.is_kept() {
            while let Some(position) = self.ranking.next_dirty() {
                if self.listing.get(position) == Some(&Listing::Unlisted) {
                    continue;
                }
                work = work.saturating_add(1);
                let keyed = match evaluate(position)? {
                    Some(entry) => self.ranking.key(entry)?,
                    None => self.unlist(position)?,
                };
                work = work.saturating_add(keyed);
            }
        } else {
            let restage_work = self.restage(evaluate)?;
            let heapify_work = self.ranking.heapify()?;
            built = restage_work.saturating_add(heapify_work);
            work = built;
        }

        let slots = self.list.len() as u64;
        if slots > self.listed().saturating_mul(2).saturating_add(64) {
            self.retain(|_| Ok(true))?;
            work = work.saturating_add(slots);
        }
        Ok((work, built))
    }

    // The heap built afresh from every listed row, in one pass that compacts the list as `retain`
    // does; returns the rows looked at.
    fn restage(
        &mut self,
        mut evaluate: impl FnMut(
            slot::Position,
        ) -> Result<Option<ranking::Entry>, session::InvariantError>,
    ) -> Result<u64, session::InvariantError> {
        self.ranking.clear();
        let mut looked: u64 = 0;
        self.compact(|candidates, position| {
            looked = looked.saturating_add(1);
            match evaluate(position)? {
                Some(entry) => candidates.ranking.stage(entry).map(|()| true),
                None => Ok(false),
            }
        })?;
        Ok(looked)
    }

    fn is_listed_at(&self, position: slot::Position, slot: usize) -> bool {
        self.listing.get(position).is_some_and(|&listing| {
            listing == Listing::Listed(u32::try_from(slot).unwrap_or(u32::MAX))
        })
    }

    fn list(&mut self, position: slot::Position) -> Result<(), session::InvariantError> {
        self.list_unranked(position)?;
        self.ranking.mark(position)
    }

    #[inline]
    fn list_unranked(&mut self, position: slot::Position) -> Result<(), session::InvariantError> {
        let listing = self
            .listing
            .get_mut(position)
            .ok_or(session::InvariantError {
                at: &"candidates::list",
            })?;

        if *listing == Listing::Unlisted {
            *listing = Listing::Listed(u32::try_from(self.list.len()).map_err(|_| {
                session::InvariantError {
                    at: &"candidates::list",
                }
            })?);
            self.list.push(position);
            self.listed = self.listed.saturating_add(1);
        }
        Ok(())
    }

    // Returns the work of taking its entry out of the heap.
    fn unlist(&mut self, position: slot::Position) -> Result<u64, session::InvariantError> {
        let listing = self
            .listing
            .get_mut(position)
            .ok_or(session::InvariantError {
                at: &"candidates::unlist",
            })?;
        if *listing != Listing::Unlisted {
            *listing = Listing::Unlisted;
            self.listed = self.listed.saturating_sub(1);
        }
        self.ranking.unlist(position)
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Candidates {
    fn clone(&self) -> Candidates {
        Candidates {
            listing: self.listing.clone(),
            list: self.list.clone(),
            listed: self.listed,
            freshness: self.freshness,
            ranking: self.ranking.clone(),
        }
    }

    fn clone_from(&mut self, source: &Candidates) {
        self.listing.clone_from(&source.listing);
        self.list.clone_from(&source.list);
        self.listed = source.listed;
        self.freshness = source.freshness;
        self.ranking.clone_from(&source.ranking);
    }
}

// Whether a basis position is on the list of rows that may be primal infeasible, and where in
// the list it stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Listing {
    Listed(u32),
    Unlisted,
}

// Whether the candidate list covers every infeasible row, or x_B changed outside a pivot and
// every row must be looked at again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Freshness {
    Fresh,
    Stale,
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::dual::{
        pivot, pricing_candidates as candidate, pricing_ranking as ranking,
        pricing_selection as selection,
    };
    use crate::slot;
    use crate::state::partition;

    const ROWS: u32 = 40;

    // A deterministic stream of draws.
    struct Draws(u64);

    impl Draws {
        fn next(&mut self, below: u64) -> u64 {
            self.0 = self.0.wrapping_add(1);
            partition::SplitMix::mix(self.0) % below
        }

        fn pick<T: Copy>(&mut self, from: &[T]) -> T {
            *from.get(self.next(from.len() as u64) as usize).unwrap()
        }
    }

    fn position(slot: u32) -> slot::Position {
        slot::Position::from_slot(slot)
    }

    // The row a scan of every infeasible, allowed position chooses, and whether the second key
    // decided it.
    fn scanned(rows: &[(f64, f64)], excluded: &[bool]) -> Option<(pivot::Leaving, pivot::Tie)> {
        let mut best = None;
        for (slot, &(infeasibility, weight)) in rows.iter().enumerate() {
            let slot = u32::try_from(slot).unwrap();
            if infeasibility != 0.0 && !excluded.get(slot as usize).unwrap() {
                let var = slot::Var::from_slot(slot);
                best = selection::scoring::Choice::better(
                    best,
                    position(slot),
                    var,
                    (infeasibility, weight),
                );
            }
        }
        best.map(|best| (best.leaving(), best.tie()))
    }

    // The heap's entry for a position, or none where it is feasible.
    fn entry(rows: &[(f64, f64)], position: slot::Position) -> Option<ranking::Entry> {
        let slot = position.slot();
        let (infeasibility, weight) = *rows.get(slot).unwrap();
        let var = slot::Var::from_slot(u32::try_from(slot).unwrap());
        (infeasibility != 0.0).then(|| {
            ranking::Entry::new(
                pivot::Leaving {
                    position,
                    var,
                    infeasibility,
                },
                selection::scoring::Choice::score(infeasibility, weight),
            )
        })
    }

    // Rows whose δ or weight change one at a time, all weights at once, or none, and exclusions
    // that differ at every choice: the heap's top and its tie are the scan's every time, with ties
    // common, infinite scores and zero ones among them.
    #[test]
    fn the_ranked_choice_is_the_scan_of_every_row() {
        let infeasibilities = [0.0, 0.0, 1.0, -1.0, 2.0, 0.5, -0.5, f64::INFINITY, 1e-200];
        let weights = [1.0, 2.0, 4.0, 0.25, f64::INFINITY];
        for seed in 1..=3_u64 {
            let mut draws = Draws(seed);
            let mut rows: Vec<(f64, f64)> = (0..ROWS)
                .map(|_| (draws.pick(&infeasibilities), draws.pick(&weights[..4])))
                .collect();
            let mut candidates = candidate::Candidates::new(ROWS);
            let mut chosen = 0;

            for _ in 0..2_000 {
                match draws.next(6) {
                    0 | 1 => {
                        let slot = draws.next(u64::from(ROWS)) as u32;
                        let row = rows.get_mut(slot as usize).unwrap();
                        row.0 = draws.pick(&infeasibilities);
                        if row.1.is_infinite() && row.0.is_infinite() {
                            row.1 = 1.0;
                        }
                        candidates.touch_position(position(slot)).unwrap();
                    }
                    2 => {
                        let slot = draws.next(u64::from(ROWS)) as u32;
                        let row = rows.get_mut(slot as usize).unwrap();
                        row.1 = draws.pick(&weights);
                        if row.1.is_infinite() && row.0.is_infinite() {
                            row.1 = 1.0;
                        }
                        candidates.mark(position(slot)).unwrap();
                    }
                    3 if draws.next(10) == 0 => {
                        for row in &mut rows {
                            row.1 = draws.pick(&weights[..4]);
                        }
                        candidates.rekey();
                    }
                    _ => {
                        let excluded: Vec<bool> = (0..ROWS).map(|_| draws.next(8) == 0).collect();
                        let _ = candidates.prepare();
                        let _ = candidates
                            .rank(|position| Ok(entry(&rows, position)))
                            .unwrap();
                        assert!(!candidates.is_unordered());
                        let infeasible = rows.iter().filter(|row| row.0 != 0.0).count() as u64;
                        assert_eq!(candidates.listed(), infeasible);

                        let (top, _) =
                            candidates.top(|position| *excluded.get(position.slot()).unwrap());
                        let top = top.map(|(entry, tie)| (entry.leaving(), tie));
                        assert_eq!(top, scanned(&rows, &excluded));
                        chosen += usize::from(top.is_some());
                    }
                }
            }
            assert!(chosen > 100);
        }
    }

    // The list keeps the order rows were listed in through removals and its compaction.
    #[test]
    fn the_list_keeps_its_order() {
        let mut candidates = candidate::Candidates::new(ROWS);
        let _ = candidates.prepare();
        let mut order = Vec::new();
        candidates
            .retain(|position| {
                order.push(position.slot());
                Ok(position.slot() % 3 == 0)
            })
            .unwrap();
        assert_eq!(order, (0..ROWS as usize).collect::<Vec<_>>());

        for slot in [7, 2, 5] {
            candidates.touch_position(position(slot)).unwrap();
        }
        let mut seen = Vec::new();
        candidates
            .retain(|position| {
                seen.push(position.slot());
                Ok(true)
            })
            .unwrap();
        let mut expected: Vec<usize> = (0..ROWS as usize).filter(|slot| slot % 3 == 0).collect();
        expected.extend([7, 2, 5]);
        assert_eq!(seen, expected);
        assert_eq!(candidates.listed(), expected.len() as u64);
    }

    // A keying that fails partway, while the heap is built or while marked rows are keyed again,
    // leaves no heap that a later CHUZR trusts: the next keying builds it again, and its top is the
    // scan's.
    #[test]
    fn a_failed_keying_builds_the_heap_again() {
        let mut draws = Draws(5);
        let mut rows: Vec<(f64, f64)> = (0..ROWS)
            .map(|_| {
                (
                    draws.pick(&[0.0, 1.0, -2.0, 0.5]),
                    draws.pick(&[1.0, 2.0, 4.0]),
                )
            })
            .collect();
        let mut candidates = candidate::Candidates::new(ROWS);
        let _ = candidates.prepare();
        let failing = |at: usize, rows: &[(f64, f64)]| {
            let rows = rows.to_vec();
            move |position: slot::Position| {
                if position.slot() == at {
                    return Err(crate::session::InvariantError { at: &"test" });
                }
                Ok(entry(&rows, position))
            }
        };
        let none = |_: slot::Position| false;

        assert!(candidates.rank(failing(ROWS as usize / 2, &rows)).is_err());
        candidates
            .rank(|position| Ok(entry(&rows, position)))
            .unwrap();
        let (top, _) = candidates.top(none);
        let top = top.map(|(entry, tie)| (entry.leaving(), tie));
        assert_eq!(top, scanned(&rows, &[false; ROWS as usize]));

        let best = top.unwrap().0.position.slot();
        for slot in [best, 3, 11, 29] {
            let row = rows.get_mut(slot).unwrap();
            *row = (row.0 + 8.0 * (slot as f64 + 1.0), 1.0);
            candidates
                .touch_position(position(u32::try_from(slot).unwrap()))
                .unwrap();
        }
        assert!(candidates.rank(failing(29, &rows)).is_err());
        candidates
            .rank(|position| Ok(entry(&rows, position)))
            .unwrap();
        let (top, _) = candidates.top(none);
        let top = top.map(|(entry, tie)| (entry.leaving(), tie));
        assert_eq!(top, scanned(&rows, &[false; ROWS as usize]));
        assert_eq!(top.unwrap().0.position.slot(), 29);
    }
}
