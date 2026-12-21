//! Row-wise U with Forrest-Tomlin replacement.
//!
//! Rank order with holes, zero-bitmap FTRAN/BTRAN sweeps with lazy reverse-order column packing on dense sweeps, and a bitset walk over U's rows that gives the same bits as a sweep.
//!
//! # References
//!
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::factor::{eta, route, upper_table as table};
use crate::index::Key as _;
use crate::slot;
use crate::sparse::scattered;
use crate::{policy, session};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackState {
    Unpacked,
    Packed,
}

// U by rows: its off-diagonal entries, each row's pivot, the order the rows pivot in, and the
// search a sparse right-hand side's solve follows through them.
#[derive(Debug, PartialEq)]
pub(crate) struct Upper {
    entries: table::Entries,
    pivots: table::Pivots,
    order: table::Order,
    pending: Vec<Reverse<u32>>,
    small_pending: Vec<u32>,
    reach: route::Reach,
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
            reach: route::Reach::new(),
            columns_packed: PackState::Unpacked,
            rows_packed: PackState::Unpacked,
        }
    }

    pub(crate) fn reset(&mut self, size: u32) {
        self.entries.reset(size);
        self.pivots.reset(size);
        self.order.reset(size);
        self.reach.reset(size);
        self.columns_packed = PackState::Unpacked;
        self.rows_packed = PackState::Unpacked;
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

    // The search starts afresh, as after `reset`.
    pub(crate) fn rewind(&mut self) {
        self.reach.rewind();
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

    // U x = y, last pivot first. A reached set is worked through in the same order as the
    // sweep, so both give the same bits, and so is a walk, which takes the rows the pattern
    // holds through the queue as they are written: a row outside it holds zero, which the sweep
    // only reads. Every written row of `y` has strictly smaller rank and is taken and zeroed
    // before the solve finishes, so `y` does not track fill-in in its sparse index or bitmap.
    pub(crate) fn ftran(
        &mut self,
        y: &mut scattered::Scattered<slot::Row>,
        x: &mut scattered::Scattered<slot::Position>,
        route: route::Route,
        queue: &mut route::Queue,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError { at: "upper::ftran" };
        let mut touched: u64 = 0;
        self.pack_columns_if_needed()?;

        match route {
            route::Route::Sweep(scattered::Mode::Dense) => {
                self.order.ensure_dense();
                let x_values = x.begin_dense_only_tidy();
                y.set_lost();
                let y_values = y.values_mut();
                let mut dense_count = 0_usize;
                let cols = self.entries.columns_view();
                for &pivot in self.order.dense_slice().iter().rev() {
                    if pivot.is_hole() {
                        continue;
                    }
                    let y_slot = y_values.get_mut(pivot.row.slot()).ok_or(missing)?;
                    let value = *y_slot;
                    if value.to_bits() == 0 {
                        touched += 1;
                        continue;
                    }
                    *y_slot = 0.0;
                    if value.abs() < policy::ZERO {
                        touched += 1;
                        continue;
                    }
                    let solved = value / pivot.diagonal;
                    if solved.abs() >= policy::ZERO || solved.is_nan() {
                        *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                        dense_count += 1;
                    }
                    let neg_solved = -solved;
                    let (rows, values) = cols.line(pivot.position.slot()).ok_or(missing)?;
                    touched += 1 + rows.len() as u64;
                    for (&above, &entry) in rows.iter().zip(values) {
                        if let Some(dst) = y_values.get_mut(above.slot()) {
                            *dst += entry * neg_solved;
                        }
                    }
                }
                x.finish_dense_only_tidy(dense_count);
                if self.order.active() == y.values().len() {
                    y.mark_zeroed();
                }
                return Ok(touched);
            }
            route::Route::Sweep(scattered::Mode::Sparse) => {
                return self.ftran_sweep_sparse(y, x);
            }
            route::Route::Walk if y.tracking() != scattered::Index::Exact => {
                return self.ftran_sweep_sparse(y, x);
            }
            route::Route::Walk => {
                queue.open(self.order.ranks(), route::Direction::Backward);
                let cols = self.entries.columns_view();
                let seq = self.order.sequence_slice();
                let order_ranks = self.order.rank_slice();
                for &row in y.keys_slice() {
                    let rank = *order_ranks.get(row.slot()).ok_or(missing)?;
                    queue.insert_backward(rank)?;
                }
                let y_values = y.values_mut();
                let limit = y_values.len().min(order_ranks.len());
                let y_bounded = y_values.get_mut(..limit).ok_or(missing)?;
                let ranks_bounded = order_ranks.get(..limit).ok_or(missing)?;
                let (x_values, x_index) = x.listed_parts_mut();
                if queue.is_flat() {
                    while let Some(rank) = queue.pop_backward_flat() {
                        let Some(pivot) = seq.get(rank as usize).copied().filter(|p| !p.is_hole())
                        else {
                            return Err(missing);
                        };
                        let Some(y_slot) = y_bounded.get_mut(pivot.row.slot()) else {
                            return Err(missing);
                        };
                        let value = *y_slot;
                        if value.to_bits() != 0 {
                            *y_slot = 0.0;
                        }
                        if value.abs() < policy::ZERO {
                            touched += 1;
                            continue;
                        }
                        let solved = value / pivot.diagonal;
                        if solved.abs() >= policy::ZERO || solved.is_nan() {
                            *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                            x_index.push(pivot.position);
                        }
                        let neg_solved = -solved;
                        let Some((rows, values)) = cols.line(pivot.position.slot()) else {
                            return Err(missing);
                        };
                        touched += 1 + rows.len() as u64;
                        for (&above, &entry) in rows.iter().zip(values) {
                            let above_slot = above.slot();
                            if let Some(dst) = y_bounded.get_mut(above_slot) {
                                let prev = *dst;
                                let next = prev + entry * neg_solved;
                                *dst = next;
                                if (prev.to_bits() << 1) == 0
                                    && (next.to_bits() << 1) != 0
                                    && let Some(&above_rank) = ranks_bounded.get(above_slot)
                                {
                                    queue.insert_backward_flat(above_rank)?;
                                }
                            }
                        }
                    }
                } else {
                    while let Some(rank) = queue.pop_backward() {
                        let Some(pivot) = seq.get(rank as usize).copied().filter(|p| !p.is_hole())
                        else {
                            return Err(missing);
                        };
                        let Some(y_slot) = y_bounded.get_mut(pivot.row.slot()) else {
                            return Err(missing);
                        };
                        let value = *y_slot;
                        if value.to_bits() != 0 {
                            *y_slot = 0.0;
                        }
                        if value.abs() < policy::ZERO {
                            touched += 1;
                            continue;
                        }
                        let solved = value / pivot.diagonal;
                        if solved.abs() >= policy::ZERO || solved.is_nan() {
                            *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                            x_index.push(pivot.position);
                        }
                        let neg_solved = -solved;
                        let Some((rows, values)) = cols.line(pivot.position.slot()) else {
                            return Err(missing);
                        };
                        touched += 1 + rows.len() as u64;
                        for (&above, &entry) in rows.iter().zip(values) {
                            let above_slot = above.slot();
                            if let Some(dst) = y_bounded.get_mut(above_slot) {
                                let prev = *dst;
                                let next = prev + entry * neg_solved;
                                *dst = next;
                                if (prev.to_bits() << 1) == 0
                                    && (next.to_bits() << 1) != 0
                                    && let Some(&above_rank) = ranks_bounded.get(above_slot)
                                {
                                    queue.insert_backward(above_rank)?;
                                }
                            }
                        }
                    }
                }
                return Ok(touched + queue.close());
            }
            route::Route::Reach => {}
        }

        let by_row = self.pivots.by_row_slice();
        let cols = self.entries.columns_view();
        {
            let (marks, generation, bfs, found) = self.reach.explore_parts_mut();
            let limit = marks.len().min(by_row.len());
            let marks = marks.get_mut(..limit).ok_or(missing)?;
            let by_row = by_row.get(..limit).ok_or(missing)?;
            for &row in y.keys_slice() {
                let slot = row.slot();
                let mark = marks.get_mut(slot).ok_or(missing)?;
                if *mark != generation {
                    *mark = generation;
                    let &(position, rank) = by_row.get(slot).ok_or(missing)?;
                    bfs.push(slot::Row::from_slot(
                        u32::try_from(position.slot()).unwrap_or(u32::MAX),
                    ));
                    found.push(rank);
                }
            }
            let mut visited: u64 = 0;
            let mut head = 0_usize;
            while let Some(&node) = bfs.get(head) {
                head += 1;
                let Some(rows) = cols.keys(node.slot()) else {
                    bfs.clear();
                    return Err(missing);
                };
                visited = visited.saturating_add(1 + rows.len() as u64);
                for &above in rows {
                    let slot = above.slot();
                    let mark = marks.get_mut(slot).ok_or(missing)?;
                    if *mark != generation {
                        *mark = generation;
                        let &(next_pos, rank) = by_row.get(slot).ok_or(missing)?;
                        bfs.push(slot::Row::from_slot(
                            u32::try_from(next_pos.slot()).unwrap_or(u32::MAX),
                        ));
                        found.push(rank);
                    }
                }
            }
            bfs.clear();
            touched += visited;
        }
        self.reach
            .sort(route::Direction::Backward, self.order.ranks())?;
        let seq = self.order.sequence_slice();
        let y_values = y.values_mut();
        let (x_values, x_index) = x.listed_parts_mut();
        for rank in self.reach.places() {
            let Some(pivot) = seq.get(rank as usize).copied().filter(|p| !p.is_hole()) else {
                return Err(missing);
            };
            let Some(y_slot) = y_values.get_mut(pivot.row.slot()) else {
                return Err(missing);
            };
            let value = *y_slot;
            if value.to_bits() != 0 {
                *y_slot = 0.0;
            }
            if value.abs() < policy::ZERO {
                touched += 1;
                continue;
            }
            let solved = value / pivot.diagonal;
            if solved.abs() >= policy::ZERO || solved.is_nan() {
                *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                x_index.push(pivot.position);
            }
            let neg_solved = -solved;
            let Some((rows, values)) = cols.line(pivot.position.slot()) else {
                return Err(missing);
            };
            touched += 1 + rows.len() as u64;
            for (&above, &entry) in rows.iter().zip(values) {
                if let Some(dst) = y_values.get_mut(above.slot()) {
                    *dst += entry * neg_solved;
                }
            }
        }
        Ok(touched)
    }

    // Uᵀ z = w, first pivot first, walked like the FTRAN.
    pub(crate) fn btran(
        &mut self,
        w: &mut scattered::Scattered<slot::Position>,
        z: &mut scattered::Scattered<slot::Row>,
        route: route::Route,
        queue: &mut route::Queue,
        rows: u32,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError { at: "upper::btran" };
        let mut touched: u64 = 0;
        self.pack_rows_if_needed()?;

        match route {
            route::Route::Sweep(scattered::Mode::Dense) => {
                self.order.ensure_dense();
                let z_values = z.begin_dense_only_tidy();
                w.set_lost();
                let w_values = w.values_mut();
                let mut dense_count = 0_usize;
                let rows_view = self.entries.rows_view();
                for &pivot in self.order.dense_slice() {
                    if pivot.is_hole() {
                        continue;
                    }
                    let w_slot = w_values.get_mut(pivot.position.slot()).ok_or(missing)?;
                    let value = *w_slot;
                    if value.to_bits() == 0 {
                        touched += 1;
                        continue;
                    }
                    *w_slot = 0.0;
                    if value.abs() < policy::ZERO {
                        touched += 1;
                        continue;
                    }
                    let solved = value / pivot.diagonal;
                    if solved.abs() >= policy::ZERO || solved.is_nan() {
                        *z_values.get_mut(pivot.row.slot()).ok_or(missing)? = solved;
                        dense_count += 1;
                    }
                    let neg_solved = -solved;
                    let (positions, values) = rows_view.line(pivot.row.slot()).ok_or(missing)?;
                    touched += 1 + positions.len() as u64;
                    for (&after, &entry) in positions.iter().zip(values) {
                        if let Some(dst) = w_values.get_mut(after.slot()) {
                            *dst += entry * neg_solved;
                        }
                    }
                }
                z.finish_dense_only_tidy(dense_count);
                let z_len = z.values().len();
                let leading = usize::try_from(rows).unwrap_or(z_len).min(z_len);
                if dense_count.saturating_mul(8) < leading {
                    touched += u64::try_from(z_len).unwrap_or(u64::MAX);
                    z.rebuild_listed_from_tidy_dense();
                }
                if self.order.active() == w.values().len() {
                    w.mark_zeroed();
                }
                return Ok(touched);
            }
            route::Route::Sweep(scattered::Mode::Sparse) => {
                return self.btran_sweep_sparse(w, z);
            }
            route::Route::Walk if w.tracking() != scattered::Index::Exact => {
                return self.btran_sweep_sparse(w, z);
            }
            route::Route::Walk => {
                queue.open(self.order.ranks(), route::Direction::Forward);
                let rows_view = self.entries.rows_view();
                let seq = self.order.sequence_slice();
                let by_pos = self.pivots.by_position_slice();
                for &position in w.keys_slice() {
                    let &(_, rank) = by_pos.get(position.slot()).ok_or(missing)?;
                    queue.insert_forward(rank)?;
                }
                let w_values = w.values_mut();
                let limit = w_values.len().min(by_pos.len());
                let w_bounded = w_values.get_mut(..limit).ok_or(missing)?;
                let pos_bounded = by_pos.get(..limit).ok_or(missing)?;
                let (z_values, z_member, z_index) = z.sparse_parts_mut();
                if queue.is_flat() {
                    while let Some(rank) = queue.pop_forward_flat() {
                        let Some(pivot) = seq.get(rank as usize).copied().filter(|p| !p.is_hole())
                        else {
                            return Err(missing);
                        };
                        let Some(w_slot) = w_bounded.get_mut(pivot.position.slot()) else {
                            return Err(missing);
                        };
                        let value = *w_slot;
                        if value.to_bits() != 0 {
                            *w_slot = 0.0;
                        }
                        if value.abs() < policy::ZERO {
                            touched += 1;
                            continue;
                        }
                        let solved = value / pivot.diagonal;
                        let row_slot = pivot.row.slot();
                        *z_values.get_mut(row_slot).ok_or(missing)? = solved;
                        z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
                        z_index.push(pivot.row);
                        let neg_solved = -solved;
                        let Some((positions, values)) = rows_view.line(row_slot) else {
                            return Err(missing);
                        };
                        touched += 1 + positions.len() as u64;
                        for (&after, &entry) in positions.iter().zip(values) {
                            let after_slot = after.slot();
                            if let Some(dst) = w_bounded.get_mut(after_slot) {
                                let prev = *dst;
                                let next = prev + entry * neg_solved;
                                *dst = next;
                                if (prev.to_bits() << 1) == 0
                                    && (next.to_bits() << 1) != 0
                                    && let Some(&(_, after_rank)) = pos_bounded.get(after_slot)
                                {
                                    queue.insert_forward_flat(after_rank)?;
                                }
                            }
                        }
                    }
                } else {
                    while let Some(rank) = queue.pop_forward() {
                        let Some(pivot) = seq.get(rank as usize).copied().filter(|p| !p.is_hole())
                        else {
                            return Err(missing);
                        };
                        let Some(w_slot) = w_bounded.get_mut(pivot.position.slot()) else {
                            return Err(missing);
                        };
                        let value = *w_slot;
                        if value.to_bits() != 0 {
                            *w_slot = 0.0;
                        }
                        if value.abs() < policy::ZERO {
                            touched += 1;
                            continue;
                        }
                        let solved = value / pivot.diagonal;
                        let row_slot = pivot.row.slot();
                        *z_values.get_mut(row_slot).ok_or(missing)? = solved;
                        z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
                        z_index.push(pivot.row);
                        let neg_solved = -solved;
                        let Some((positions, values)) = rows_view.line(row_slot) else {
                            return Err(missing);
                        };
                        touched += 1 + positions.len() as u64;
                        for (&after, &entry) in positions.iter().zip(values) {
                            let after_slot = after.slot();
                            if let Some(dst) = w_bounded.get_mut(after_slot) {
                                let prev = *dst;
                                let next = prev + entry * neg_solved;
                                *dst = next;
                                if (prev.to_bits() << 1) == 0
                                    && (next.to_bits() << 1) != 0
                                    && let Some(&(_, after_rank)) = pos_bounded.get(after_slot)
                                {
                                    queue.insert_forward(after_rank)?;
                                }
                            }
                        }
                    }
                }
                return Ok(touched + queue.close());
            }
            route::Route::Reach => {}
        }

        let by_pos = self.pivots.by_position_slice();
        let rows_view = self.entries.rows_view();
        {
            let (marks, generation, bfs, found) = self.reach.explore_parts_mut();
            for &position in w.keys_slice() {
                let &(row, rank) = by_pos.get(position.slot()).ok_or(missing)?;
                let mark = marks.get_mut(row.slot()).ok_or(missing)?;
                if *mark != generation {
                    *mark = generation;
                    bfs.push(row);
                    found.push(rank);
                }
            }
            let mut visited: u64 = 0;
            let mut head = 0_usize;
            while let Some(&row) = bfs.get(head) {
                head += 1;
                let Some(positions) = rows_view.keys(row.slot()) else {
                    bfs.clear();
                    return Err(missing);
                };
                visited = visited.saturating_add(1 + positions.len() as u64);
                for &after in positions {
                    let &(next_row, rank) = by_pos.get(after.slot()).ok_or(missing)?;
                    let mark = marks.get_mut(next_row.slot()).ok_or(missing)?;
                    if *mark != generation {
                        *mark = generation;
                        bfs.push(next_row);
                        found.push(rank);
                    }
                }
            }
            bfs.clear();
            touched += visited;
        }
        self.reach
            .sort(route::Direction::Forward, self.order.ranks())?;
        let seq = self.order.sequence_slice();
        let w_values = w.values_mut();
        let (z_values, z_member, z_index) = z.sparse_parts_mut();
        for rank in self.reach.places() {
            let pivot = seq
                .get(rank as usize)
                .copied()
                .filter(|p| !p.is_hole())
                .ok_or(missing)?;
            let w_slot = w_values.get_mut(pivot.position.slot()).ok_or(missing)?;
            let value = *w_slot;
            if value.to_bits() != 0 {
                *w_slot = 0.0;
            }
            if value.abs() < policy::ZERO {
                touched += 1;
                continue;
            }
            let solved = value / pivot.diagonal;
            let row_slot = pivot.row.slot();
            z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
            z_index.push(pivot.row);
            *z_values.get_mut(row_slot).ok_or(missing)? = solved;
            let neg_solved = -solved;
            let (positions, values) = rows_view.line(row_slot).ok_or(missing)?;
            touched += 1 + positions.len() as u64;
            for (&after, &entry) in positions.iter().zip(values) {
                *w_values.get_mut(after.slot()).ok_or(missing)? += entry * neg_solved;
            }
        }
        Ok(touched)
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
            spike_norm = spike_norm.max(value.abs());
            if row == leaving {
                diagonal = value;
            } else if value.abs() >= policy::ZERO {
                self.entries.push(row, position, value)?;
            }
        }

        if self.entries.row_keys(leaving).ok_or(missing)?.is_empty() {
            let rank = self.order.move_to_end(leaving, position, diagonal)?;
            self.pivots.set_rank(leaving, position, rank)?;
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
                if w_member.insert(u32::try_from(slot).unwrap_or(u32::MAX)) {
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
                        if w_member.insert(u32::try_from(slot).unwrap_or(u32::MAX)) {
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
        self.pivots.set_rank(leaving, position, rank)?;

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
            reach: self.reach.clone(),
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
        self.reach.clone_from(&source.reach);
        self.columns_packed = source.columns_packed;
        self.rows_packed = source.rows_packed;
    }
}

impl Upper {
    pub(super) fn ftran_sweep_sparse(
        &mut self,
        y: &mut scattered::Scattered<slot::Row>,
        x: &mut scattered::Scattered<slot::Position>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError { at: "upper::ftran" };
        let mut touched: u64 = 0;
        self.order.ensure_dense();
        let y_values = y.values_mut();
        let (x_values, x_index) = x.listed_parts_mut();
        let cols = self.entries.columns_view();
        for &pivot in self.order.dense_slice().iter().rev() {
            if pivot.is_hole() {
                continue;
            }
            let Some(y_slot) = y_values.get_mut(pivot.row.slot()) else {
                return Err(missing);
            };
            let value = *y_slot;
            if value.to_bits() == 0 {
                touched += 1;
                continue;
            }
            *y_slot = 0.0;
            if value.abs() < policy::ZERO {
                touched += 1;
                continue;
            }
            let solved = value / pivot.diagonal;
            if solved.abs() >= policy::ZERO || solved.is_nan() {
                *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                x_index.push(pivot.position);
            }
            let neg_solved = -solved;
            let Some((rows, values)) = cols.line(pivot.position.slot()) else {
                return Err(missing);
            };
            touched += 1 + rows.len() as u64;
            for (&above, &entry) in rows.iter().zip(values) {
                if let Some(dst) = y_values.get_mut(above.slot()) {
                    *dst += entry * neg_solved;
                }
            }
        }
        Ok(touched)
    }

    pub(super) fn btran_sweep_sparse(
        &mut self,
        w: &mut scattered::Scattered<slot::Position>,
        z: &mut scattered::Scattered<slot::Row>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError { at: "upper::btran" };
        let mut touched: u64 = 0;
        self.order.ensure_dense();
        let w_values = w.values_mut();
        let (z_values, z_member, z_index) = z.sparse_parts_mut();
        let rows_view = self.entries.rows_view();
        for &pivot in self.order.dense_slice() {
            if pivot.is_hole() {
                continue;
            }
            let w_slot = w_values.get_mut(pivot.position.slot()).ok_or(missing)?;
            let value = *w_slot;
            if value.to_bits() == 0 {
                touched += 1;
                continue;
            }
            *w_slot = 0.0;
            if value.abs() < policy::ZERO {
                touched += 1;
                continue;
            }
            let solved = value / pivot.diagonal;
            let row_slot = pivot.row.slot();
            z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
            z_index.push(pivot.row);
            *z_values.get_mut(row_slot).ok_or(missing)? = solved;
            let neg_solved = -solved;
            let (positions, values) = rows_view.line(row_slot).ok_or(missing)?;
            touched += 1 + positions.len() as u64;
            for (&after, &entry) in positions.iter().zip(values) {
                if let Some(dst) = w_values.get_mut(after.slot()) {
                    *dst += entry * neg_solved;
                }
            }
        }
        Ok(touched)
    }
}

#[cfg(test)]
mod tests {
    use super::Upper;
    use crate::{session, slot};

    impl Upper {
        pub(crate) fn rank(&self, row: slot::Row) -> Option<u32> {
            self.order.rank(row)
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
}
