//! Row-wise U with Forrest-Tomlin replacement.
//!
//! Rank order with holes, zero-bitmap FTRAN/BTRAN sweeps with lazy reverse-order column packing on dense sweeps, and ordered passes over the rows a sparse right-hand side reaches that give the same bits as a sweep.
//!
//! # References
//!
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.

mod btran;
mod ftran;

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::index::{self, Key as _};

use crate::factor::{eta, upper_table as table};
use crate::slot;
use crate::sparse::scattered;
use crate::{policy, session};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackState {
    Unpacked,
    Packed,
}

// U by rows: its off-diagonal entries, each row's pivot, and the order the rows pivot in.
#[derive(Debug, PartialEq)]
pub(crate) struct Upper {
    entries: table::Entries,
    pivots: table::Pivots,
    order: table::Order,
    pending: Vec<Reverse<u32>>,
    small_pending: Vec<u32>,
    columns_packed: PackState,
    rows_packed: PackState,
}

// What a Forrest-Tomlin replacement produced: the new diagonal, the spike's ‖·‖∞, and the
// entries it read or wrote: the old column's and the leaving row's removals with their searches,
// the spike's entries, and each eliminated row's entries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Replaced {
    pub(crate) diagonal: f64,
    pub(crate) spike: f64,
    pub(crate) entries: u64,
}

impl Upper {
    pub(crate) fn new() -> Upper {
        Upper {
            entries: table::Entries::new(),
            pivots: table::Pivots::new(),
            order: table::Order::new(),
            pending: Vec::new(),
            small_pending: Vec::new(),
            columns_packed: PackState::Unpacked,
            rows_packed: PackState::Unpacked,
        }
    }

    pub(crate) fn reset(&mut self, size: u32) {
        self.entries.reset(size);
        self.pivots.reset(size);
        self.order.reset(size);
        self.columns_packed = PackState::Unpacked;
        self.rows_packed = PackState::Unpacked;
    }

    // Reserves each line's expected entries up front, on an emptied U.
    pub(crate) fn lay_out(
        &mut self,
        rows: &index::Vec<slot::Row, u32>,
        columns: &index::Vec<slot::Position, u32>,
    ) -> Result<(), session::InvariantError> {
        self.entries.lay_out(rows, columns)
    }

    fn pack_columns_if_needed(&mut self) -> Result<(), session::InvariantError> {
        if self.columns_packed == PackState::Unpacked && self.entries.nonzeros() >= 256 {
            self.order.ensure_dense();
            self.entries.pack_columns(
                self.order
                    .dense_slice()
                    .iter()
                    .rev()
                    .filter(|p| !p.is_hole())
                    .map(|p| p.position),
            )?;
            self.columns_packed = PackState::Packed;
        }
        Ok(())
    }

    fn pack_rows_if_needed(&mut self) -> Result<(), session::InvariantError> {
        if self.rows_packed == PackState::Unpacked && self.entries.nonzeros() >= 256 {
            self.order.ensure_dense();
            self.entries.pack_rows(
                self.order
                    .dense_slice()
                    .iter()
                    .filter(|p| !p.is_hole())
                    .map(|p| p.row),
            )?;
            self.rows_packed = PackState::Packed;
        }
        Ok(())
    }

    pub(crate) fn nonzeros(&self) -> usize {
        self.entries.nonzeros()
    }

    pub(crate) fn pivot(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        diagonal: f64,
    ) -> Result<(), session::InvariantError> {
        let rank = self.order.append(row, position, diagonal)?;
        self.pivots.set(row, position, rank)
    }

    pub(crate) fn push(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        self.entries.push(row, position, value)
    }

    // Holds an entry in its row alone until the row is settled or unstaged.
    #[inline]
    pub(crate) fn stage(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        self.entries.stage(row, position, value)
    }

    // Fails if any row was staged past the room it was laid out with.
    pub(crate) fn finish_staging(&self) -> Result<(), session::InvariantError> {
        if self.entries.staged() {
            Ok(())
        } else {
            Err(session::InvariantError {
                at: "upper::finish_staging",
            })
        }
    }

    // A staged entry's slot in its row, and its value.
    pub(crate) fn staged(&self, row: slot::Row, position: slot::Position) -> Option<(u32, f64)> {
        let (positions, values) = self.entries.row(row)?;
        let slot = positions.iter().position(|&entry| entry == position)?;

        Some((u32::try_from(slot).ok()?, *values.get(slot)?))
    }

    // Enters a staged row's entries into U, all but the pivot at `slot`, and visits their positions
    // in order.
    pub(crate) fn settle(
        &mut self,
        row: slot::Row,
        slot: u32,
        visit: impl FnMut(slot::Position) -> Result<(), session::InvariantError>,
    ) -> Result<(), session::InvariantError> {
        self.entries.settle(row, slot, visit)
    }

    // Drops a staged row's entries.
    pub(crate) fn unstage(&mut self, row: slot::Row) -> Result<(), session::InvariantError> {
        self.entries.unstage(row)
    }

    pub(crate) fn rank(&self, row: slot::Row) -> Option<u32> {
        self.order.rank(row)
    }

    // Forrest-Tomlin: the spike replaces the column at `position`, the leaving row is eliminated
    // with row etas against the rows after it, and it moves to the end of the order.
    pub(crate) fn replace(
        &mut self,
        position: slot::Position,
        spike: &[(slot::Row, f64)],
        work: &mut scattered::Scattered<slot::Position>,
        etas: &mut eta::Etas,
    ) -> Result<Replaced, session::InvariantError> {
        let missing = session::InvariantError {
            at: "upper::replace",
        };
        let leaving = self.pivots.row(position).ok_or(missing)?;

        let mut entries = self.entries.remove_column(position)?;

        let mut diagonal = 0.0;
        let mut spike_norm = 0.0_f64;
        for &(row, value) in spike {
            entries = entries.saturating_add(1);
            let mag = value.abs();
            if mag.is_nan() || mag > spike_norm {
                spike_norm = mag;
            }
            if row == leaving {
                diagonal = value;
            } else if mag >= policy::ZERO || mag.is_nan() {
                self.entries.push(row, position, value)?;
            }
        }

        if self.entries.row_keys(leaving).ok_or(missing)?.is_empty() {
            let rank = self.order.move_to_end(leaving, position, diagonal)?;
            self.pivots.set_rank(position, rank)?;
            return Ok(Replaced {
                diagonal,
                spike: spike_norm,
                entries,
            });
        }

        work.clear();
        let mut small = std::mem::take(&mut self.small_pending);
        small.clear();
        let mut heap: Option<BinaryHeap<Reverse<u32>>> = None;
        let push_rank = |rank: u32,
                         small: &mut Vec<u32>,
                         heap: &mut Option<BinaryHeap<Reverse<u32>>>,
                         pending: &mut Vec<Reverse<u32>>| {
            if let Some(h) = heap.as_mut() {
                h.push(Reverse(rank));
                return;
            }
            if small.len() < 32 {
                // Keep descending order so `pop()` yields the minimum rank in O(1).
                let pos = small.partition_point(|&r| r > rank);
                small.insert(pos, rank);
            } else {
                let mut h = BinaryHeap::from(std::mem::take(pending));
                h.clear();
                for r in small.drain(..) {
                    h.push(Reverse(r));
                }
                h.push(Reverse(rank));
                *heap = Some(h);
            }
        };

        let by_pos = self.pivots.by_position_slice();
        let (w_values, w_member, w_index) = work.sparse_parts_mut();
        let (positions, values) = self.entries.row(leaving).ok_or(missing)?;
        for (&after, &value) in positions.iter().zip(values) {
            entries = entries.saturating_add(1);
            let slot = after.slot();
            if let Some(dst) = w_values.get_mut(slot) {
                // A nonzero slot is already a member, so only a zero one needs the bitmap.
                if *dst == 0.0 && w_member.insert(u32::try_from(slot).unwrap_or(u32::MAX)) {
                    w_index.push(after);
                    let rank = by_pos.get(slot).ok_or(missing)?.1;
                    push_rank(rank, &mut small, &mut heap, &mut self.pending);
                }
                *dst += value;
            } else {
                return Err(missing);
            }
        }

        while let Some(next) = heap
            .as_mut()
            .map_or_else(|| small.pop(), |h| h.pop().map(|Reverse(r)| r))
        {
            let pivot = self.order.at(next).ok_or(missing)?;
            let w_slot = w_values.get_mut(pivot.position.slot()).ok_or(missing)?;
            let value = *w_slot;
            if value.to_bits() != 0 {
                *w_slot = 0.0;
            }
            if value.abs() < policy::ZERO {
                continue;
            }

            let multiplier = value / pivot.diagonal;
            etas.push(pivot.row, multiplier);
            let (positions, values) = self.entries.row(pivot.row).ok_or(missing)?;
            entries = entries.saturating_add(positions.len() as u64);
            let neg_mult = -multiplier;
            for (&after, &entry) in positions.iter().zip(values) {
                if after == position {
                    diagonal += neg_mult * entry;
                } else {
                    let slot = after.slot();
                    if let Some(dst) = w_values.get_mut(slot) {
                        if *dst == 0.0 && w_member.insert(u32::try_from(slot).unwrap_or(u32::MAX)) {
                            w_index.push(after);
                            let rank = by_pos.get(slot).ok_or(missing)?.1;
                            if rank <= next {
                                return Err(missing);
                            }
                            push_rank(rank, &mut small, &mut heap, &mut self.pending);
                        }
                        *dst += neg_mult * entry;
                    } else {
                        return Err(missing);
                    }
                }
            }
        }
        etas.finish(leaving)?;
        work.clear();
        self.small_pending = small;
        if let Some(h) = heap {
            self.pending = h.into_vec();
        }

        entries = entries.saturating_add(self.entries.remove_row(leaving)?);
        let rank = self.order.move_to_end(leaving, position, diagonal)?;
        self.pivots.set_rank(position, rank)?;

        Ok(Replaced {
            diagonal,
            spike: spike_norm,
            entries,
        })
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Upper {
    fn clone(&self) -> Upper {
        Upper {
            entries: self.entries.clone(),
            pivots: self.pivots.clone(),
            order: self.order.clone(),
            pending: self.pending.clone(),
            small_pending: self.small_pending.clone(),
            columns_packed: self.columns_packed,
            rows_packed: self.rows_packed,
        }
    }

    fn clone_from(&mut self, source: &Upper) {
        self.entries.clone_from(&source.entries);
        self.pivots.clone_from(&source.pivots);
        self.order.clone_from(&source.order);
        self.pending.clone_from(&source.pending);
        self.small_pending.clone_from(&source.small_pending);
        self.columns_packed = source.columns_packed;
        self.rows_packed = source.rows_packed;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use proptest::prelude::*;

    use milp_core::index::Key as _;

    use crate::factor::route::{self, queue};
    use crate::factor::tests;
    use crate::sparse::scattered;
    use crate::{session, slot};

    // An entry's row or position slot, its value's bits, and its twin's slot.
    pub(crate) type Entry = (usize, u64, u32);

    impl super::Upper {
        // The pivots in order with each pivot's row and column of U, diagonal and values as bits,
        // each entry with the slot of its twin.
        pub(crate) fn lines(&self) -> Vec<(slot::Row, slot::Position, u64, [Vec<Entry>; 2])> {
            self.order
                .pivots()
                .map(|pivot| {
                    (
                        pivot.row,
                        pivot.position,
                        pivot.diagonal.to_bits(),
                        self.entries.twinned(pivot.row, pivot.position),
                    )
                })
                .collect()
        }

        // Scales the last row's pivot, so solves through it come out wrong.
        pub(crate) fn corrupt(&mut self, times: f64) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "upper::corrupt",
            };
            let pivot = self.order.pivots().next_back().ok_or(missing)?;

            self.order.set_diagonal(pivot.row, pivot.diagonal * times)
        }
    }

    #[test]
    fn replace_preserves_nan_in_spike_norm_and_off_diagonal_entries() {
        use crate::factor::eta;

        let mut u = super::Upper::new();
        u.reset(2);
        let r0 = slot::Row::from_slot(0);
        let r1 = slot::Row::from_slot(1);
        let p0 = slot::Position::from_slot(0);
        let p1 = slot::Position::from_slot(1);
        u.pivot(r0, p0, 1.0).expect("pivot 0");
        u.pivot(r1, p1, 1.0).expect("pivot 1");

        let mut work = scattered::Scattered::new(2);
        let mut etas = eta::Etas::new();
        // p1 owns leaving row r1, so r0 is an off-diagonal spike entry and r1 is the diagonal.
        let spike = [(r0, f64::NAN), (r1, 1.0)];
        let replaced = u
            .replace(p1, &spike, &mut work, &mut etas)
            .expect("replace");
        assert!(replaced.spike.is_nan(), "spike norm must preserve NaN");
        let (cols, vals) = u.entries.row(r0).expect("row 0");
        assert_eq!(cols, &[p1]);
        assert_eq!(vals.len(), 1);
        assert!(
            vals.first().is_some_and(|v| v.is_nan()),
            "off-diagonal NaN must be preserved in U"
        );
    }

    // `size` unit pivots with position and row slots reversed, and the entries given by ranks.
    fn factor(size: u32, entries: &[(u32, u32, f64)]) -> super::Upper {
        let mut upper = super::Upper::new();
        upper.reset(size);
        for rank in 0..size {
            upper
                .pivot(slot::Row::from_slot(size - 1 - rank), position(rank), 2.0)
                .expect("pivot");
        }
        for &(row, column, value) in entries {
            upper
                .push(
                    slot::Row::from_slot(size - 1 - row),
                    position(column),
                    value,
                )
                .expect("push");
        }
        upper
    }

    fn position(slot: u32) -> slot::Position {
        slot::Position::from_slot(slot)
    }

    // The solution's bits by position, and the work done.
    fn solve(
        upper: &mut super::Upper,
        size: u32,
        rhs: &[(u32, f64)],
        route: route::Route,
        queue: &mut queue::Queue,
    ) -> Result<(Vec<u64>, u64), session::InvariantError> {
        let mut y = scattered::Scattered::new(size);
        let mut x = scattered::Scattered::new(size);
        for &(rank, value) in rhs {
            y.add_sparse(slot::Row::from_slot(size - 1 - rank), value)?;
        }
        let touched = upper.ftran(&mut y, &mut x, route, queue)?;
        assert!(y.values().iter().all(|value| *value == 0.0));
        Ok((
            x.values().iter().map(|value| value.to_bits()).collect(),
            touched,
        ))
    }

    // The transposed solve, with the right-hand side by rank and the solution's bits by row.
    fn solve_transposed(
        upper: &mut super::Upper,
        size: u32,
        rhs: &[(u32, f64)],
        route: route::Route,
        queue: &mut queue::Queue,
    ) -> Result<(Vec<u64>, u64), session::InvariantError> {
        let mut w = scattered::Scattered::new(size);
        let mut z = scattered::Scattered::new(size);
        for &(rank, value) in rhs {
            w.add_sparse(position(rank), value)?;
        }
        let touched = upper.btran(&mut w, &mut z, route, queue, size)?;
        assert!(w.values().iter().all(|value| *value == 0.0));
        Ok((
            z.values().iter().map(|value| value.to_bits()).collect(),
            touched,
        ))
    }

    // What a reached solve reads beyond the entries it applies: a search of every rank `rhs` leads
    // to, and then each one's value.
    fn search(size: u32, rhs: &[(u32, f64)], edges: impl Iterator<Item = (u32, u32)>) -> u64 {
        let mut leads = vec![Vec::new(); size as usize];
        for (from, to) in edges {
            leads.get_mut(from as usize).unwrap().push(to);
        }
        let lead = |rank: u32| leads.get(rank as usize).unwrap().as_slice();
        tests::reached(rhs.iter().map(|&(rank, _)| rank), lead)
            .into_iter()
            .map(|rank| 2 + lead(rank).len() as u64)
            .sum()
    }

    #[test]
    fn a_pass_rejects_an_entry_below_the_diagonal_and_leaves_the_queue_clear() {
        let mut queue = queue::Queue::new();
        // Column 1 fills rank 70, solved before it, in a later word; column 1 fills rank 5 in its
        // own; and column 5 closes a cycle.
        for entries in [
            &[(70, 1, 1.0)][..],
            &[(5, 1, 1.0)][..],
            &[(5, 1, 1.0), (1, 5, 1.0)][..],
        ] {
            for route in [route::Route::Walk, route::Route::Reach] {
                let mut broken = factor(100, entries);
                assert!(solve(&mut broken, 100, &[(1, 1.0)], route, &mut queue).is_err());
                assert_eq!(queue, queue::Queue::new());
            }

            let mut sound = factor(100, &[]);
            let (bits, touched) =
                solve(&mut sound, 100, &[(3, 4.0)], route::Route::Walk, &mut queue)
                    .expect("sound factor");
            // One pivot and the queue's two words.
            assert_eq!(touched, 3);
            assert_eq!(bits.iter().filter(|bits| **bits != 0).count(), 1);
        }
    }

    proptest! {
        // Sizes on both sides of a word and of the summary queue's threshold.
        #[test]
        fn a_walk_gives_the_bits_of_a_sweep(
            size in prop::sample::select(vec![1_u32, 63, 64, 65, 200, 66_000]),
            entries in prop::collection::vec((any::<u32>(), any::<u32>(), 1_i32..4), 0..300),
            rhs in prop::collection::vec((any::<u32>(), -4_i32..5), 1..6),
        ) {
            let entries: BTreeMap<(u32, u32), f64> = entries
                .into_iter()
                .map(|(a, b, value)| ((a % size).min(b % size), (a % size).max(b % size), value))
                .filter(|(row, column, _)| row < column)
                .map(|(row, column, value)| {
                    ((row, column), f64::from(value) * if value == 2 { -0.3 } else { 0.7 })
                })
                .collect();
            let entries: Vec<_> = entries
                .into_iter()
                .map(|((row, column), value)| (row, column, value))
                .collect();
            let rhs: Vec<_> = rhs
                .into_iter()
                .map(|(rank, value)| (rank % size, f64::from(value)))
                .collect();
            let mut upper = factor(size, &entries);
            let mut queue = queue::Queue::new();

            let walk = solve(&mut upper, size, &rhs, route::Route::Walk, &mut queue)?;
            prop_assert_eq!(&queue, &queue::Queue::new());
            for mode in [scattered::Mode::Sparse, scattered::Mode::Dense] {
                let sweep = solve(&mut upper, size, &rhs, route::Route::Sweep(mode), &mut queue)?;
                prop_assert_eq!(&walk.0, &sweep.0);
                prop_assert!(walk.1 <= sweep.1 + u64::from(size.div_ceil(64)));
            }

            // The sweep reads every pivot, and both apply the same entries.
            let sparse = route::Route::Sweep(scattered::Mode::Sparse);
            let sweep = solve(&mut upper, size, &rhs, sparse, &mut queue)?;
            let reach = solve(&mut upper, size, &rhs, route::Route::Reach, &mut queue)?;
            let searched = search(size, &rhs, entries.iter().map(|&(row, column, _)| (column, row)));
            prop_assert_eq!(&reach.0, &sweep.0);
            prop_assert_eq!(reach.1, searched + sweep.1 - u64::from(size));

            let sweep = solve_transposed(&mut upper, size, &rhs, sparse, &mut queue)?;
            let reach = solve_transposed(&mut upper, size, &rhs, route::Route::Reach, &mut queue)?;
            let walk = solve_transposed(&mut upper, size, &rhs, route::Route::Walk, &mut queue)?;
            let searched = search(size, &rhs, entries.iter().map(|&(row, column, _)| (row, column)));
            prop_assert_eq!(&reach.0, &sweep.0);
            prop_assert_eq!(&walk.0, &sweep.0);
            prop_assert_eq!(reach.1, searched + sweep.1 - u64::from(size));
            prop_assert!(walk.1 <= sweep.1 + u64::from(size.div_ceil(64)));
            prop_assert_eq!(&queue, &queue::Queue::new());
        }
    }
}
