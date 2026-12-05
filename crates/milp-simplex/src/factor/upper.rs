//! Row-wise U with Forrest-Tomlin replacement.
//!
//! Rank order with holes, zero-bitmap FTRAN/BTRAN sweeps with lazy reverse-order column packing on dense sweeps, and a bitset walk over U's rows that gives the same bits as a sweep.
//!
//! # References
//!
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.

mod sweep {
    //! Sparse-output full-order sweeps for row-wise U FTRAN and BTRAN.
    //!
    //! # References
    //!
    //! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.

    use crate::index::Key as _;
    use crate::sparse::scattered;
    use crate::{index, invariant, tolerance};

    impl super::Upper {
        pub(super) fn ftran_sweep_sparse(
            &mut self,
            y: &mut scattered::Scattered<index::Row>,
            x: &mut scattered::Scattered<index::Position>,
        ) -> Result<u64, invariant::Error> {
            let missing = invariant::Error { at: "upper::ftran" };
            let mut touched: u64 = 0;
            self.order.ensure_dense();
            let y_values = y.values_mut();
            let (x_values, x_index) = x.listed_parts_mut();
            for &pivot in self.order.dense_slice().iter().rev() {
                let Some(y_slot) = y_values.get_mut(pivot.row.slot()) else {
                    return Err(missing);
                };
                let value = *y_slot;
                if value.to_bits() == 0 {
                    touched += 1;
                    continue;
                }
                *y_slot = 0.0;
                if value.abs() < tolerance::ZERO {
                    touched += 1;
                    continue;
                }
                let solved = value / pivot.diagonal;
                if solved.abs() >= tolerance::ZERO || solved.is_nan() {
                    *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                    x_index.push(pivot.position);
                }
                let neg_solved = -solved;
                let Some((rows, values)) = self.entries.column(pivot.position) else {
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
            w: &mut scattered::Scattered<index::Position>,
            z: &mut scattered::Scattered<index::Row>,
        ) -> Result<u64, invariant::Error> {
            let missing = invariant::Error { at: "upper::btran" };
            let mut touched: u64 = 0;
            self.order.ensure_dense();
            let w_values = w.values_mut();
            let (z_values, z_member, z_index) = z.sparse_parts_mut();
            for &pivot in self.order.dense_slice() {
                let w_slot = w_values.get_mut(pivot.position.slot()).ok_or(missing)?;
                let value = *w_slot;
                if value.to_bits() == 0 {
                    touched += 1;
                    continue;
                }
                *w_slot = 0.0;
                if value.abs() < tolerance::ZERO {
                    touched += 1;
                    continue;
                }
                let solved = value / pivot.diagonal;
                let row_slot = pivot.row.slot();
                z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
                z_index.push(pivot.row);
                *z_values.get_mut(row_slot).ok_or(missing)? = solved;
                let neg_solved = -solved;
                let (positions, values) = self.entries.row(pivot.row).ok_or(missing)?;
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
}
mod table {
    //! Row-wise U storage tables for pivots, entries, and elimination order.
    //!
    //! # References
    //!
    //! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.
    //! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.

    use crate::factor::arena;
    use crate::index::Key as _;
    use crate::{index, invariant};

    // U's off-diagonal entries, by row and by position, and how many there are.
    #[derive(Debug, PartialEq)]
    pub(super) struct Entries {
        rows: arena::Paired<index::Row, index::Position, f64>,
        columns: arena::Paired<index::Position, index::Row, f64>,
        nonzeros: usize,
    }

    impl Entries {
        pub(super) fn new() -> Entries {
            Entries {
                rows: arena::Paired::new(),
                columns: arena::Paired::new(),
                nonzeros: 0,
            }
        }

        pub(super) fn reset(&mut self, size: u32) {
            self.rows.reset(size);
            self.columns.reset(size);
            self.nonzeros = 0;
        }

        pub(super) fn nonzeros(&self) -> usize {
            self.nonzeros
        }

        #[inline]
        pub(super) fn row(&self, row: index::Row) -> Option<(&[index::Position], &[f64])> {
            self.rows.line(row)
        }

        #[inline]
        pub(super) fn row_keys(&self, row: index::Row) -> Option<&[index::Position]> {
            self.rows.keys(row)
        }

        #[inline]
        pub(super) fn column(&self, position: index::Position) -> Option<(&[index::Row], &[f64])> {
            self.columns.line(position)
        }

        #[inline]
        pub(super) fn column_keys(&self, position: index::Position) -> Option<&[index::Row]> {
            self.columns.keys(position)
        }

        pub(super) fn pack_columns(
            &mut self,
            order: impl Iterator<Item = index::Position>,
        ) -> Result<(), invariant::Error> {
            self.columns
                .compact_ordered(order, (index::Row::from_slot(0), 0.0), 2)
        }

        pub(super) fn pack_rows(
            &mut self,
            order: impl Iterator<Item = index::Row>,
        ) -> Result<(), invariant::Error> {
            self.rows
                .compact_ordered(order, (index::Position::from_slot(0), 0.0), 2)
        }

        pub(super) fn push(
            &mut self,
            row: index::Row,
            position: index::Position,
            value: f64,
        ) -> Result<(), invariant::Error> {
            let missing = invariant::Error {
                at: "entries::push",
            };
            let row_slot = self.rows.length(row).ok_or(missing)?;
            let col_slot = self.columns.length(position).ok_or(missing)?;
            self.rows.push_twin(row, position, value, col_slot)?;
            self.columns.push_twin(position, row, value, row_slot)?;
            self.nonzeros += 1;
            Ok(())
        }

        // Twin-indexed O(1) removal per entry.
        pub(super) fn remove_column(
            &mut self,
            position: index::Position,
        ) -> Result<u64, invariant::Error> {
            let missing = invariant::Error {
                at: "entries::remove_column",
            };

            let len = self.columns.length(position).ok_or(missing)? as usize;
            for slot in 0..len {
                let (row, twin_in_row) = self.columns.key_twin_at(position, slot).ok_or(missing)?;
                if let Some((moved_pos, moved_twin)) = self.rows.swap_remove_at(row, twin_in_row)? {
                    self.columns
                        .set_twin_at(moved_pos, moved_twin, twin_in_row)?;
                }
            }
            self.nonzeros = self.nonzeros.checked_sub(len).ok_or(missing)?;
            self.columns.clear(position)?;
            Ok(u64::try_from(len).unwrap_or(u64::MAX))
        }

        pub(super) fn remove_row(&mut self, row: index::Row) -> Result<u64, invariant::Error> {
            let missing = invariant::Error {
                at: "entries::remove_row",
            };

            let len = self.rows.length(row).ok_or(missing)? as usize;
            for slot in 0..len {
                let (position, twin_in_col) = self.rows.key_twin_at(row, slot).ok_or(missing)?;
                if let Some((moved_row, moved_twin)) =
                    self.columns.swap_remove_at(position, twin_in_col)?
                {
                    self.rows.set_twin_at(moved_row, moved_twin, twin_in_col)?;
                }
            }
            self.nonzeros = self.nonzeros.checked_sub(len).ok_or(missing)?;
            self.rows.clear(row)?;
            Ok(u64::try_from(len).unwrap_or(u64::MAX))
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Entries {
        fn clone(&self) -> Entries {
            Entries {
                rows: self.rows.clone(),
                columns: self.columns.clone(),
                nonzeros: self.nonzeros,
            }
        }

        fn clone_from(&mut self, source: &Entries) {
            self.rows.clone_from(&source.rows);
            self.columns.clone_from(&source.columns);
            self.nonzeros = source.nonzeros;
        }
    }

    // Each row's basis position and rank, and each position's row and rank in the elimination order.
    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct Pivots {
        by_row: index::Vec<index::Row, (index::Position, u32)>,
        by_position: index::Vec<index::Position, (index::Row, u32)>,
    }

    impl Pivots {
        pub(super) fn new() -> Pivots {
            Pivots {
                by_row: index::Vec::new(),
                by_position: index::Vec::new(),
            }
        }

        pub(super) fn reset(&mut self, size: u32) {
            self.by_row.fill(size, (index::Position::from_slot(0), 0));
            self.by_position.fill(size, (index::Row::from_slot(0), 0));
        }

        pub(super) fn set(
            &mut self,
            row: index::Row,
            position: index::Position,
            rank: u32,
        ) -> Result<(), invariant::Error> {
            let missing = invariant::Error { at: "pivots::set" };

            *self.by_row.get_mut(row).ok_or(missing)? = (position, rank);
            *self.by_position.get_mut(position).ok_or(missing)? = (row, rank);
            Ok(())
        }

        pub(super) fn set_rank(
            &mut self,
            row: index::Row,
            position: index::Position,
            rank: u32,
        ) -> Result<(), invariant::Error> {
            let missing = invariant::Error {
                at: "pivots::set_rank",
            };
            self.by_row.get_mut(row).ok_or(missing)?.1 = rank;
            self.by_position.get_mut(position).ok_or(missing)?.1 = rank;
            Ok(())
        }

        #[inline]
        pub(super) fn by_row_slice(&self) -> &[(index::Position, u32)] {
            self.by_row.values()
        }

        pub(super) fn row(&self, position: index::Position) -> Option<index::Row> {
            self.by_position.get(position).map(|&(row, _)| row)
        }

        #[inline]
        pub(super) fn by_position_slice(&self) -> &[(index::Row, u32)] {
            self.by_position.values()
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Pivots {
        fn clone(&self) -> Pivots {
            Pivots {
                by_row: self.by_row.clone(),
                by_position: self.by_position.clone(),
            }
        }

        fn clone_from(&mut self, source: &Pivots) {
            self.by_row.clone_from(&source.by_row);
            self.by_position.clone_from(&source.by_position);
        }
    }

    // One active pivot packed in rank order so solves read row, position, and diagonal together.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(super) struct RankPivot {
        pub(super) row: index::Row,
        pub(super) position: index::Position,
        pub(super) diagonal: f64,
    }

    impl RankPivot {
        #[inline]
        fn hole() -> RankPivot {
            RankPivot {
                row: index::Row::from_slot(u32::MAX),
                position: index::Position::from_slot(u32::MAX),
                diagonal: 0.0,
            }
        }

        #[inline]
        fn is_hole(self) -> bool {
            self.row == index::Row::from_slot(u32::MAX)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum DenseCache {
        Clean,
        Dirty,
    }

    // The order U's rows pivot in. A row that moves to the end leaves a hole at its old rank, so
    // ranks only grow and stay comparable within one factorisation.
    #[derive(Debug)]
    pub(super) struct Order {
        sequence: Vec<RankPivot>,
        dense: Vec<RankPivot>,
        rank: index::Vec<index::Row, u32>,
        active: usize,
        dense_cache: DenseCache,
    }

    impl Order {
        pub(super) fn new() -> Order {
            Order {
                sequence: Vec::new(),
                dense: Vec::new(),
                rank: index::Vec::new(),
                active: 0,
                dense_cache: DenseCache::Clean,
            }
        }

        pub(super) fn reset(&mut self, size: u32) {
            self.sequence.clear();
            self.dense.clear();
            self.rank.fill(size, 0);
            self.active = 0;
            self.dense_cache = DenseCache::Clean;
        }

        #[inline]
        pub(super) fn active(&self) -> usize {
            self.active
        }

        pub(super) fn ensure_dense(&mut self) {
            if self.sequence.len() != self.active && self.dense_cache == DenseCache::Dirty {
                self.dense.clear();
                self.dense.reserve(self.active);
                self.dense
                    .extend(self.sequence.iter().copied().filter(|p| !p.is_hole()));
                self.dense_cache = DenseCache::Clean;
            }
        }

        #[inline]
        pub(super) fn dense_slice(&self) -> &[RankPivot] {
            if self.sequence.len() == self.active {
                &self.sequence
            } else {
                &self.dense
            }
        }

        #[cfg(test)]
        pub(super) fn pivots(&self) -> impl DoubleEndedIterator<Item = RankPivot> + '_ {
            self.sequence
                .iter()
                .copied()
                .filter(|pivot| !pivot.is_hole())
        }

        // Every rank given out since the reset, holes included.
        pub(super) fn ranks(&self) -> u32 {
            u32::try_from(self.sequence.len()).unwrap_or(u32::MAX)
        }

        #[inline]
        pub(super) fn at(&self, rank: u32) -> Option<RankPivot> {
            let pivot = *self.sequence.get(rank as usize)?;

            (!pivot.is_hole()).then_some(pivot)
        }

        #[inline]
        pub(super) fn rank(&self, row: index::Row) -> Option<u32> {
            self.rank.get(row).copied()
        }

        #[inline]
        pub(super) fn rank_slice(&self) -> &[u32] {
            self.rank.values()
        }

        pub(super) fn append(
            &mut self,
            row: index::Row,
            position: index::Position,
            diagonal: f64,
        ) -> Result<u32, invariant::Error> {
            let missing = invariant::Error {
                at: "order::append",
            };
            let rank = u32::try_from(self.sequence.len()).map_err(|_| missing)?;

            *self.rank.get_mut(row).ok_or(missing)? = rank;
            self.sequence.push(RankPivot {
                row,
                position,
                diagonal,
            });
            self.active += 1;
            Ok(rank)
        }

        pub(super) fn move_to_end(
            &mut self,
            row: index::Row,
            position: index::Position,
            diagonal: f64,
        ) -> Result<u32, invariant::Error> {
            let missing = invariant::Error {
                at: "order::move_to_end",
            };
            let rank = self.rank(row).ok_or(missing)? as usize;

            *self.sequence.get_mut(rank).ok_or(missing)? = RankPivot::hole();
            self.active = self.active.saturating_sub(1);
            self.dense_cache = DenseCache::Dirty;
            self.append(row, position, diagonal)
        }

        #[cfg(test)]
        pub(super) fn set_diagonal(
            &mut self,
            row: index::Row,
            diagonal: f64,
        ) -> Result<(), invariant::Error> {
            let missing = invariant::Error {
                at: "order::set_diagonal",
            };
            let rank = self.rank(row).ok_or(missing)? as usize;
            let pivot = self.sequence.get_mut(rank).ok_or(missing)?;
            if pivot.is_hole() {
                return Err(missing);
            }
            pivot.diagonal = diagonal;
            self.dense_cache = DenseCache::Dirty;
            Ok(())
        }
    }

    impl PartialEq for Order {
        fn eq(&self, other: &Order) -> bool {
            self.sequence == other.sequence
                && self.rank == other.rank
                && self.active == other.active
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Order {
        fn clone(&self) -> Order {
            Order {
                sequence: self.sequence.clone(),
                dense: self.dense.clone(),
                rank: self.rank.clone(),
                active: self.active,
                dense_cache: self.dense_cache,
            }
        }

        fn clone_from(&mut self, source: &Order) {
            self.sequence.clone_from(&source.sequence);
            self.dense.clone_from(&source.dense);
            self.rank.clone_from(&source.rank);
            self.active = source.active;
            self.dense_cache = source.dense_cache;
        }
    }
}

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::factor::{eta, reach, route};
use crate::index::Key as _;
use crate::sparse::scattered;
use crate::{index, invariant, tolerance};

// U by rows: its off-diagonal entries, each row's pivot, the order the rows pivot in, and the
// search a sparse right-hand side's solve follows through them.
#[derive(Debug, PartialEq)]
pub(crate) struct Upper {
    entries: table::Entries,
    pivots: table::Pivots,
    order: table::Order,
    pending: Vec<Reverse<u32>>,
    small_pending: Vec<u32>,
    reach: reach::Reach,
    columns_packed: bool,
    rows_packed: bool,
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
            reach: reach::Reach::new(),
            columns_packed: false,
            rows_packed: false,
        }
    }

    pub(crate) fn reset(&mut self, size: u32) {
        self.entries.reset(size);
        self.pivots.reset(size);
        self.order.reset(size);
        self.reach.reset(size);
        self.columns_packed = false;
        self.rows_packed = false;
    }

    fn pack_columns_if_needed(&mut self) -> Result<(), invariant::Error> {
        if !self.columns_packed && self.entries.nonzeros() >= 256 {
            self.order.ensure_dense();
            self.entries
                .pack_columns(self.order.dense_slice().iter().rev().map(|p| p.position))?;
            self.columns_packed = true;
        }
        Ok(())
    }

    fn pack_rows_if_needed(&mut self) -> Result<(), invariant::Error> {
        if !self.rows_packed && self.entries.nonzeros() >= 256 {
            self.order.ensure_dense();
            self.entries
                .pack_rows(self.order.dense_slice().iter().map(|p| p.row))?;
            self.rows_packed = true;
        }
        Ok(())
    }

    // The search starts afresh, as after `reset`.
    pub(crate) fn rewind(&mut self) {
        self.reach.rewind();
    }

    #[cfg(test)]
    pub(crate) fn rank(&self, row: index::Row) -> Option<u32> {
        self.order.rank(row)
    }

    // Scales the last row's pivot, so solves through it come out wrong.
    #[cfg(test)]
    pub(crate) fn corrupt(&mut self, times: f64) -> Result<(), invariant::Error> {
        let missing = invariant::Error {
            at: "upper::corrupt",
        };
        let pivot = self.order.pivots().next_back().ok_or(missing)?;

        self.order.set_diagonal(pivot.row, pivot.diagonal * times)
    }

    pub(crate) fn nonzeros(&self) -> usize {
        self.entries.nonzeros()
    }

    pub(crate) fn pivot(
        &mut self,
        row: index::Row,
        position: index::Position,
        diagonal: f64,
    ) -> Result<(), invariant::Error> {
        let rank = self.order.append(row, position, diagonal)?;
        self.pivots.set(row, position, rank)
    }

    pub(crate) fn push(
        &mut self,
        row: index::Row,
        position: index::Position,
        value: f64,
    ) -> Result<(), invariant::Error> {
        self.entries.push(row, position, value)
    }

    // U x = y, last pivot first. A reached set is worked through in the same order as the
    // sweep, so both give the same bits, and so is a walk, which takes the rows the pattern
    // holds through the queue as they are written: a row outside it holds zero, which the sweep
    // only reads. Every written row of `y` has strictly smaller rank and is taken and zeroed
    // before the solve finishes, so `y` does not track fill-in in its sparse index or bitmap.
    pub(crate) fn ftran(
        &mut self,
        y: &mut scattered::Scattered<index::Row>,
        x: &mut scattered::Scattered<index::Position>,
        route: route::Route,
        queue: &mut reach::Queue,
    ) -> Result<u64, invariant::Error> {
        let missing = invariant::Error { at: "upper::ftran" };
        let mut touched: u64 = 0;
        self.pack_columns_if_needed()?;

        match route {
            route::Route::Sweep(scattered::Mode::Dense) => {
                self.order.ensure_dense();
                let x_values = x.begin_dense_only_tidy();
                y.set_lost();
                let y_values = y.values_mut();
                let mut dense_count = 0_usize;
                for &pivot in self.order.dense_slice().iter().rev() {
                    let y_slot = y_values.get_mut(pivot.row.slot()).ok_or(missing)?;
                    let value = *y_slot;
                    if value.to_bits() == 0 {
                        touched += 1;
                        continue;
                    }
                    *y_slot = 0.0;
                    if value.abs() < tolerance::ZERO {
                        touched += 1;
                        continue;
                    }
                    let solved = value / pivot.diagonal;
                    if solved.abs() >= tolerance::ZERO || solved.is_nan() {
                        *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                        dense_count += 1;
                    }
                    let neg_solved = -solved;
                    let (rows, values) = self.entries.column(pivot.position).ok_or(missing)?;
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
                queue.open(self.order.ranks(), reach::Direction::Backward);
                let order_ranks = self.order.rank_slice();
                for &row in y.keys_slice() {
                    let rank = *order_ranks.get(row.slot()).ok_or(missing)?;
                    queue.insert_backward(rank)?;
                }
                let y_values = y.values_mut();
                let (x_values, x_index) = x.listed_parts_mut();
                while let Some(rank) = queue.pop_backward() {
                    let Some(pivot) = self.order.at(rank) else {
                        return Err(missing);
                    };
                    let Some(y_slot) = y_values.get_mut(pivot.row.slot()) else {
                        return Err(missing);
                    };
                    let value = *y_slot;
                    if value.to_bits() != 0 {
                        *y_slot = 0.0;
                    }
                    if value.abs() < tolerance::ZERO {
                        touched += 1;
                        continue;
                    }
                    let solved = value / pivot.diagonal;
                    if solved.abs() >= tolerance::ZERO || solved.is_nan() {
                        *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                        x_index.push(pivot.position);
                    }
                    let neg_solved = -solved;
                    let Some((rows, values)) = self.entries.column(pivot.position) else {
                        return Err(missing);
                    };
                    touched += 1 + rows.len() as u64;
                    for (&above, &entry) in rows.iter().zip(values) {
                        let above_slot = above.slot();
                        if let Some(dst) = y_values.get_mut(above_slot) {
                            *dst += entry * neg_solved;
                            if let Some(&above_rank) = order_ranks.get(above_slot) {
                                queue.insert_backward(above_rank)?;
                            }
                        }
                    }
                }
                return Ok(touched + queue.close());
            }
            route::Route::Reach => {}
        }

        let by_row = self.pivots.by_row_slice();
        self.reach.start_explore();
        for &row in y.keys_slice() {
            if self.reach.mark_row(row)? {
                let &(position, rank) = by_row.get(row.slot()).ok_or(missing)?;
                self.reach.push_bfs_slot(position.slot());
                self.reach.record_place(rank);
            }
        }
        let mut visited: u64 = 0;
        while let Some(pos_slot) = self.reach.pop_bfs_slot() {
            let Some(rows) = self
                .entries
                .column_keys(index::Position::from_slot(pos_slot))
            else {
                return Err(missing);
            };
            visited = visited.saturating_add(1 + rows.len() as u64);
            for &above in rows {
                if self.reach.mark_row(above)?
                    && let Some(&(next_pos, rank)) = by_row.get(above.slot())
                {
                    self.reach.push_bfs_slot(next_pos.slot());
                    self.reach.record_place(rank);
                }
            }
        }
        touched += visited;
        self.reach
            .sort(reach::Direction::Backward, self.order.ranks())?;
        let y_values = y.values_mut();
        let (x_values, x_index) = x.listed_parts_mut();
        for rank in self.reach.places() {
            let Some(pivot) = self.order.at(rank) else {
                return Err(missing);
            };
            let Some(y_slot) = y_values.get_mut(pivot.row.slot()) else {
                return Err(missing);
            };
            let value = *y_slot;
            if value.to_bits() != 0 {
                *y_slot = 0.0;
            }
            if value.abs() < tolerance::ZERO {
                touched += 1;
                continue;
            }
            let solved = value / pivot.diagonal;
            if solved.abs() >= tolerance::ZERO || solved.is_nan() {
                *x_values.get_mut(pivot.position.slot()).ok_or(missing)? = solved;
                x_index.push(pivot.position);
            }
            let neg_solved = -solved;
            let Some((rows, values)) = self.entries.column(pivot.position) else {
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
        w: &mut scattered::Scattered<index::Position>,
        z: &mut scattered::Scattered<index::Row>,
        route: route::Route,
        queue: &mut reach::Queue,
    ) -> Result<u64, invariant::Error> {
        let missing = invariant::Error { at: "upper::btran" };
        let mut touched: u64 = 0;
        self.pack_rows_if_needed()?;

        match route {
            route::Route::Sweep(scattered::Mode::Dense) => {
                self.order.ensure_dense();
                z.set_lost();
                w.set_lost();
                let w_values = w.values_mut();
                let z_values = z.values_mut();
                for &pivot in self.order.dense_slice() {
                    let w_slot = w_values.get_mut(pivot.position.slot()).ok_or(missing)?;
                    let value = *w_slot;
                    if value.to_bits() == 0 {
                        touched += 1;
                        continue;
                    }
                    *w_slot = 0.0;
                    if value.abs() < tolerance::ZERO {
                        touched += 1;
                        continue;
                    }
                    let solved = value / pivot.diagonal;
                    *z_values.get_mut(pivot.row.slot()).ok_or(missing)? = solved;
                    let neg_solved = -solved;
                    let (positions, values) = self.entries.row(pivot.row).ok_or(missing)?;
                    touched += 1 + positions.len() as u64;
                    for (&after, &entry) in positions.iter().zip(values) {
                        if let Some(dst) = w_values.get_mut(after.slot()) {
                            *dst += entry * neg_solved;
                        }
                    }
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
                queue.open(self.order.ranks(), reach::Direction::Forward);
                let by_pos = self.pivots.by_position_slice();
                for &position in w.keys_slice() {
                    let &(_, rank) = by_pos.get(position.slot()).ok_or(missing)?;
                    queue.insert_forward(rank)?;
                }
                let w_values = w.values_mut();
                let (z_values, z_member, z_index) = z.sparse_parts_mut();
                while let Some(rank) = queue.pop_forward() {
                    let Some(pivot) = self.order.at(rank) else {
                        return Err(missing);
                    };
                    let Some(w_slot) = w_values.get_mut(pivot.position.slot()) else {
                        return Err(missing);
                    };
                    let value = *w_slot;
                    if value.to_bits() != 0 {
                        *w_slot = 0.0;
                    }
                    if value.abs() < tolerance::ZERO {
                        touched += 1;
                        continue;
                    }
                    let solved = value / pivot.diagonal;
                    let row_slot = pivot.row.slot();
                    *z_values.get_mut(row_slot).ok_or(missing)? = solved;
                    z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
                    z_index.push(pivot.row);
                    let neg_solved = -solved;
                    let Some((positions, values)) = self.entries.row(pivot.row) else {
                        return Err(missing);
                    };
                    touched += 1 + positions.len() as u64;
                    for (&after, &entry) in positions.iter().zip(values) {
                        let after_slot = after.slot();
                        if let Some(dst) = w_values.get_mut(after_slot) {
                            *dst += entry * neg_solved;
                            if let Some(&(_, after_rank)) = by_pos.get(after_slot) {
                                queue.insert_forward(after_rank)?;
                            }
                        }
                    }
                }
                return Ok(touched + queue.close());
            }
            route::Route::Reach => {}
        }

        let by_pos = self.pivots.by_position_slice();
        self.reach.start_explore();
        for &position in w.keys_slice() {
            let &(row, rank) = by_pos.get(position.slot()).ok_or(missing)?;
            if self.reach.try_mark(row)? {
                self.reach.record_place(rank);
            }
        }
        let mut visited: u64 = 0;
        while let Some(row) = self.reach.pop_row() {
            let positions = self.entries.row_keys(row).ok_or(missing)?;
            visited = visited.saturating_add(1 + positions.len() as u64);
            for &after in positions {
                let &(next_row, rank) = by_pos.get(after.slot()).ok_or(missing)?;
                if self.reach.try_mark(next_row)? {
                    self.reach.record_place(rank);
                }
            }
        }
        touched += visited;
        self.reach
            .sort(reach::Direction::Forward, self.order.ranks())?;
        let w_values = w.values_mut();
        let (z_values, z_member, z_index) = z.sparse_parts_mut();
        for rank in self.reach.places() {
            let pivot = self.order.at(rank).ok_or(missing)?;
            let w_slot = w_values.get_mut(pivot.position.slot()).ok_or(missing)?;
            let value = *w_slot;
            if value.to_bits() != 0 {
                *w_slot = 0.0;
            }
            if value.abs() < tolerance::ZERO {
                touched += 1;
                continue;
            }
            let solved = value / pivot.diagonal;
            let row_slot = pivot.row.slot();
            z_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
            z_index.push(pivot.row);
            *z_values.get_mut(row_slot).ok_or(missing)? = solved;
            let neg_solved = -solved;
            let (positions, values) = self.entries.row(pivot.row).ok_or(missing)?;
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
        position: index::Position,
        spike: &[(index::Row, f64)],
        work: &mut scattered::Scattered<index::Position>,
        etas: &mut eta::Etas,
    ) -> Result<Replaced, invariant::Error> {
        let missing = invariant::Error {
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
            } else if value.abs() >= tolerance::ZERO {
                self.entries.push(row, position, value)?;
            }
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
            if value.abs() < tolerance::ZERO {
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
