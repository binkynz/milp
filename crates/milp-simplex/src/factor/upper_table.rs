//! Row-wise U storage tables for pivots, entries, and elimination order.
//!
//! # References
//!
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.

use milp_core::index::{self, Key as _};

use crate::factor::arena::paired;
use crate::{session, slot};

// U's off-diagonal entries, by row and by position, and how many there are.
#[derive(Debug, PartialEq)]
pub(super) struct Entries {
    rows: paired::Paired<slot::Row, slot::Position, f64>,
    columns: paired::Paired<slot::Position, slot::Row, f64>,
    nonzeros: usize,
}

impl Entries {
    pub(super) fn new() -> Entries {
        Entries {
            rows: paired::Paired::new(),
            columns: paired::Paired::new(),
            nonzeros: 0,
        }
    }

    pub(super) fn reset(&mut self, size: u32) {
        self.rows.reset(size);
        self.columns.reset(size);
        self.nonzeros = 0;
    }

    pub(super) fn lay_out(
        &mut self,
        rows: &index::Vec<slot::Row, u32>,
        columns: &index::Vec<slot::Position, u32>,
    ) -> Result<(), session::InvariantError> {
        self.rows
            .lay_out(rows, (slot::Position::from_slot(0), 0.0))?;
        self.columns
            .lay_out(columns, (slot::Row::from_slot(0), 0.0))
    }

    pub(super) fn nonzeros(&self) -> usize {
        self.nonzeros
    }

    #[inline]
    pub(super) fn row(&self, row: slot::Row) -> Option<(&[slot::Position], &[f64])> {
        self.rows.line(row)
    }

    #[inline]
    pub(super) fn row_keys(&self, row: slot::Row) -> Option<&[slot::Position]> {
        self.rows.keys(row)
    }

    #[inline]
    pub(super) fn columns_view(&self) -> paired::LineView<'_, slot::Row, f64> {
        self.columns.view()
    }

    #[inline]
    pub(super) fn rows_view(&self) -> paired::LineView<'_, slot::Position, f64> {
        self.rows.view()
    }

    pub(super) fn pack_columns(
        &mut self,
        order: impl Iterator<Item = slot::Position>,
    ) -> Result<(), session::InvariantError> {
        self.columns
            .compact_ordered(order, (slot::Row::from_slot(0), 0.0), 2)
    }

    pub(super) fn pack_rows(
        &mut self,
        order: impl Iterator<Item = slot::Row>,
    ) -> Result<(), session::InvariantError> {
        self.rows
            .compact_ordered(order, (slot::Position::from_slot(0), 0.0), 2)
    }

    pub(super) fn push(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "entries::push",
        };
        let row_slot = self.rows.length(row).ok_or(missing)?;
        let col_slot = self.columns.length(position).ok_or(missing)?;
        self.rows.push_twin(row, position, value, col_slot)?;
        self.columns.push_twin(position, row, value, row_slot)?;
        self.nonzeros += 1;
        Ok(())
    }

    #[inline]
    pub(super) fn stage(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        self.rows.fill(row, position, value)
    }

    pub(super) fn staged(&self) -> bool {
        self.rows.filled()
    }

    pub(super) fn settle(
        &mut self,
        row: slot::Row,
        pivot: u32,
        mut visit: impl FnMut(slot::Position) -> Result<(), session::InvariantError>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "entries::settle",
        };
        let columns = &mut self.columns;
        let kept = self
            .rows
            .relink_without(row, pivot, |slot, position, value| {
                let twin = columns.length(position).ok_or(missing)?;
                columns.push_twin(position, row, value, slot)?;
                visit(position)?;
                Ok(twin)
            })?;
        self.nonzeros += kept as usize;
        Ok(())
    }

    pub(super) fn unstage(&mut self, row: slot::Row) -> Result<(), session::InvariantError> {
        self.rows.clear(row)
    }

    // Twin-indexed O(1) removal per entry.
    pub(super) fn remove_column(
        &mut self,
        position: slot::Position,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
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

    pub(super) fn remove_row(&mut self, row: slot::Row) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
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
    by_row: index::Vec<slot::Row, (slot::Position, u32)>,
    by_position: index::Vec<slot::Position, (slot::Row, u32)>,
}

impl Pivots {
    pub(super) fn new() -> Pivots {
        Pivots {
            by_row: index::Vec::new(),
            by_position: index::Vec::new(),
        }
    }

    pub(super) fn reset(&mut self, size: u32) {
        self.by_row.fill(size, (slot::Position::from_slot(0), 0));
        self.by_position.fill(size, (slot::Row::from_slot(0), 0));
    }

    pub(super) fn set(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        rank: u32,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "pivots::set" };

        *self.by_row.get_mut(row).ok_or(missing)? = (position, rank);
        *self.by_position.get_mut(position).ok_or(missing)? = (row, rank);
        Ok(())
    }

    pub(super) fn set_rank(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        rank: u32,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "pivots::set_rank",
        };
        self.by_row.get_mut(row).ok_or(missing)?.1 = rank;
        self.by_position.get_mut(position).ok_or(missing)?.1 = rank;
        Ok(())
    }

    #[inline]
    pub(super) fn by_row_slice(&self) -> &[(slot::Position, u32)] {
        self.by_row.values()
    }

    pub(super) fn row(&self, position: slot::Position) -> Option<slot::Row> {
        self.by_position.get(position).map(|&(row, _)| row)
    }

    #[inline]
    pub(super) fn by_position_slice(&self) -> &[(slot::Row, u32)] {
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
    pub(super) row: slot::Row,
    pub(super) position: slot::Position,
    pub(super) diagonal: f64,
}

impl RankPivot {
    #[inline]
    fn hole() -> RankPivot {
        RankPivot {
            row: slot::Row::from_slot(u32::MAX),
            position: slot::Position::from_slot(u32::MAX),
            diagonal: 0.0,
        }
    }

    #[inline]
    pub(super) fn is_hole(self) -> bool {
        self.row == slot::Row::from_slot(u32::MAX)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DenseSource {
    Sequence,
    Dense,
}

// The order U's rows pivot in. A row that moves to the end leaves a hole at its old rank, so
// ranks only grow and stay comparable within one factorisation. `dense` is materialized and
// compacted lazily only when holes exceed 25% of active pivots (`holes * 4 > active`), while
// dense sweeps skip inline holes directly.
#[derive(Debug)]
pub(super) struct Order {
    sequence: Vec<RankPivot>,
    dense: Vec<RankPivot>,
    dense_rank: index::Vec<slot::Row, u32>,
    rank: index::Vec<slot::Row, u32>,
    active: usize,
    source: DenseSource,
}

impl Order {
    pub(super) fn new() -> Order {
        Order {
            sequence: Vec::new(),
            dense: Vec::new(),
            dense_rank: index::Vec::new(),
            rank: index::Vec::new(),
            active: 0,
            source: DenseSource::Sequence,
        }
    }

    pub(super) fn reset(&mut self, size: u32) {
        self.sequence.clear();
        self.dense.clear();
        self.dense_rank.fill(0, 0);
        self.rank.fill(size, 0);
        self.active = 0;
        self.source = DenseSource::Sequence;
    }

    #[inline]
    pub(super) fn active(&self) -> usize {
        self.active
    }

    pub(super) fn ensure_dense(&mut self) {
        match self.source {
            DenseSource::Sequence => {
                let holes = self.sequence.len().saturating_sub(self.active);
                if holes.saturating_mul(4) > self.active {
                    self.dense.clear();
                    self.dense.reserve(self.active);
                    self.dense_rank.fill(self.rank.count(), 0);
                    for pivot in self.sequence.iter().copied().filter(|p| !p.is_hole()) {
                        let idx = u32::try_from(self.dense.len()).unwrap_or(u32::MAX);
                        if let Some(slot) = self.dense_rank.get_mut(pivot.row) {
                            *slot = idx;
                        }
                        self.dense.push(pivot);
                    }
                    self.source = DenseSource::Dense;
                }
            }
            DenseSource::Dense => {
                let holes = self.dense.len().saturating_sub(self.active);
                if holes.saturating_mul(4) > self.active {
                    let mut write = 0_usize;
                    for read in 0..self.dense.len() {
                        let Some(&pivot) = self.dense.get(read) else {
                            break;
                        };
                        if pivot.is_hole() {
                            continue;
                        }
                        if write != read
                            && let Some(dst) = self.dense.get_mut(write)
                        {
                            *dst = pivot;
                        }
                        if let Some(slot) = self.dense_rank.get_mut(pivot.row) {
                            *slot = u32::try_from(write).unwrap_or(u32::MAX);
                        }
                        write += 1;
                    }
                    self.dense.truncate(write);
                }
            }
        }
    }

    #[inline]
    pub(super) fn dense_slice(&self) -> &[RankPivot] {
        match self.source {
            DenseSource::Sequence => &self.sequence,
            DenseSource::Dense => &self.dense,
        }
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
    pub(super) fn rank(&self, row: slot::Row) -> Option<u32> {
        self.rank.get(row).copied()
    }

    #[inline]
    pub(super) fn rank_slice(&self) -> &[u32] {
        self.rank.values()
    }

    #[inline]
    pub(super) fn sequence_slice(&self) -> &[RankPivot] {
        &self.sequence
    }

    pub(super) fn append(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        diagonal: f64,
    ) -> Result<u32, session::InvariantError> {
        let missing = session::InvariantError {
            at: "order::append",
        };
        let rank = u32::try_from(self.sequence.len()).map_err(|_| missing)?;
        let pivot = RankPivot {
            row,
            position,
            diagonal,
        };

        *self.rank.get_mut(row).ok_or(missing)? = rank;
        self.sequence.push(pivot);
        if self.source == DenseSource::Dense {
            let dense_idx = u32::try_from(self.dense.len()).map_err(|_| missing)?;
            *self.dense_rank.get_mut(row).ok_or(missing)? = dense_idx;
            self.dense.push(pivot);
        }
        self.active += 1;
        Ok(rank)
    }

    pub(super) fn move_to_end(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        diagonal: f64,
    ) -> Result<u32, session::InvariantError> {
        let missing = session::InvariantError {
            at: "order::move_to_end",
        };
        let rank = self.rank(row).ok_or(missing)? as usize;

        *self.sequence.get_mut(rank).ok_or(missing)? = RankPivot::hole();
        if self.source == DenseSource::Dense {
            let dense_rank = *self.dense_rank.get(row).ok_or(missing)? as usize;
            *self.dense.get_mut(dense_rank).ok_or(missing)? = RankPivot::hole();
        }
        self.active = self.active.saturating_sub(1);
        self.append(row, position, diagonal)
    }
}

impl PartialEq for Order {
    fn eq(&self, other: &Order) -> bool {
        self.sequence == other.sequence && self.rank == other.rank && self.active == other.active
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Order {
    fn clone(&self) -> Order {
        Order {
            sequence: self.sequence.clone(),
            dense: self.dense.clone(),
            dense_rank: self.dense_rank.clone(),
            rank: self.rank.clone(),
            active: self.active,
            source: self.source,
        }
    }

    fn clone_from(&mut self, source: &Order) {
        self.sequence.clone_from(&source.sequence);
        self.dense.clone_from(&source.dense);
        self.dense_rank.clone_from(&source.dense_rank);
        self.rank.clone_from(&source.rank);
        self.active = source.active;
        self.source = source.source;
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index;

    use crate::factor::arena::paired;
    use crate::{session, slot};

    impl super::Entries {
        pub(in crate::factor) fn twinned(
            &self,
            row: slot::Row,
            position: slot::Position,
        ) -> [Vec<(usize, u64, u32)>; 2] {
            fn line<I: index::Key, K: index::Key>(
                lines: &paired::Paired<I, K, f64>,
                at: I,
            ) -> Vec<(usize, u64, u32)> {
                let (_, values) = lines.line(at).unwrap();
                let twins = (0..).map_while(|slot| lines.key_twin_at(at, slot));
                values
                    .iter()
                    .zip(twins)
                    .map(|(value, (key, twin))| (key.slot(), value.to_bits(), twin))
                    .collect()
            }
            [line(&self.rows, row), line(&self.columns, position)]
        }
    }

    impl super::Order {
        pub(in crate::factor) fn pivots(
            &self,
        ) -> impl DoubleEndedIterator<Item = super::RankPivot> + '_ {
            self.sequence
                .iter()
                .copied()
                .filter(|pivot| !pivot.is_hole())
        }

        pub(in crate::factor) fn set_diagonal(
            &mut self,
            row: slot::Row,
            diagonal: f64,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "order::set_diagonal",
            };
            let rank = self.rank(row).ok_or(missing)? as usize;
            let pivot = self.sequence.get_mut(rank).ok_or(missing)?;
            if pivot.is_hole() {
                return Err(missing);
            }
            pivot.diagonal = diagonal;
            if self.source == super::DenseSource::Dense
                && let Some(&dense_rank) = self.dense_rank.get(row)
                && let Some(dense_pivot) = self.dense.get_mut(dense_rank as usize)
            {
                dense_pivot.diagonal = diagonal;
            }
            Ok(())
        }
    }
}
