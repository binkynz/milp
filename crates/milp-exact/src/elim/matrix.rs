//! Peer-indexed sparse matrix storage and deterministic degree buckets for [`crate::elim`].

use std::collections::BTreeSet;

use super::{ColIdx, Error, RowIdx};
use crate::algebra::ExactScalar;

/// One nonzero entry in a row list, linked to its column peer.
pub(super) struct RowEntry<T> {
    pub(super) col: ColIdx,
    pub(super) val: T,
    pub(super) col_pos: usize,
}

/// One nonzero entry in a column list, linked to its row peer.
pub(super) struct ColEntry {
    pub(super) row: RowIdx,
    pub(super) row_pos: usize,
}

/// Deterministic bucket queue indexed by active degree.
pub(super) struct DegreeBuckets {
    buckets: Vec<BTreeSet<usize>>,
    degrees: Vec<usize>,
    min_deg: usize,
}

impl DegreeBuckets {
    pub(super) fn new(degrees: Vec<usize>) -> Self {
        let max_deg = degrees.iter().copied().max().unwrap_or(0);
        let mut buckets = vec![BTreeSet::new(); max_deg + 1];
        let mut min_deg = max_deg + 1;
        for (idx, &deg) in degrees.iter().enumerate() {
            if let Some(bucket) = buckets.get_mut(deg) {
                bucket.insert(idx);
                min_deg = min_deg.min(deg);
            }
        }
        Self {
            buckets,
            degrees,
            min_deg,
        }
    }

    pub(super) fn degree(&self, idx: usize) -> Option<usize> {
        self.degrees.get(idx).copied()
    }

    pub(super) fn remove(&mut self, idx: usize) {
        let Some(&deg) = self.degrees.get(idx) else {
            return;
        };
        if let Some(bucket) = self.buckets.get_mut(deg) {
            bucket.remove(&idx);
        }
    }

    pub(super) fn move_to(&mut self, idx: usize, new_deg: usize) {
        let Some(slot) = self.degrees.get_mut(idx) else {
            return;
        };
        let old_deg = *slot;
        if old_deg == new_deg {
            return;
        }
        if let Some(bucket) = self.buckets.get_mut(old_deg) {
            bucket.remove(&idx);
        }
        if new_deg >= self.buckets.len() {
            self.buckets.resize_with(new_deg + 1, BTreeSet::new);
        }
        if let Some(bucket) = self.buckets.get_mut(new_deg) {
            bucket.insert(idx);
        }
        *slot = new_deg;
        if new_deg < self.min_deg {
            self.min_deg = new_deg;
        }
    }

    pub(super) fn peek_min(&mut self) -> Option<(usize, usize)> {
        while let Some(bucket) = self.buckets.get(self.min_deg) {
            if let Some(&idx) = bucket.first() {
                return Some((self.min_deg, idx));
            }
            self.min_deg += 1;
        }
        None
    }

    pub(super) fn take_candidates(&self, limit: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(limit);
        for (deg, bucket) in self.buckets.iter().enumerate().skip(self.min_deg) {
            for &idx in bucket {
                out.push((deg, idx));
                if out.len() >= limit {
                    return out;
                }
            }
        }
        out
    }
}

/// Peer-indexed sparse matrix with degree buckets and reusable column marks.
pub(super) struct PeerMatrix<T> {
    pub(super) rows: Vec<Vec<RowEntry<T>>>,
    pub(super) cols: Vec<Vec<ColEntry>>,
    pub(super) row_buckets: DegreeBuckets,
    pub(super) col_buckets: DegreeBuckets,
    pub(super) col_marks: Vec<Option<usize>>,
}

impl<T: ExactScalar> PeerMatrix<T> {
    pub(super) fn from_sparse(
        input: &[Vec<(ColIdx, T)>],
        mut charge: impl FnMut(u64) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let dim = input.len();
        let mut rows: Vec<Vec<RowEntry<T>>> = (0..dim).map(|_| Vec::new()).collect();
        let mut cols: Vec<Vec<ColEntry>> = (0..dim).map(|_| Vec::new()).collect();
        let mut seen = vec![false; dim];

        for (r_raw, entries) in input.iter().enumerate() {
            charge(1)?;
            let row = RowIdx::new(r_raw);
            let mut touched = Vec::with_capacity(entries.len());
            for &(col, ref val) in entries {
                let c_raw = col.get();
                let Some(flag) = seen.get_mut(c_raw) else {
                    return Err(Error::ColOutOfRange { row, col });
                };
                if *flag {
                    return Err(Error::DuplicateCol { row, col });
                }
                *flag = true;
                touched.push(c_raw);
                charge(val.word_count())?;
                if val.is_zero() {
                    continue;
                }
                let (Some(row_vec), Some(col_vec)) = (rows.get_mut(r_raw), cols.get_mut(c_raw))
                else {
                    return Err(Error::ColOutOfRange { row, col });
                };
                let row_pos = row_vec.len();
                let col_pos = col_vec.len();
                row_vec.push(RowEntry {
                    col,
                    val: val.clone(),
                    col_pos,
                });
                col_vec.push(ColEntry { row, row_pos });
            }
            for c_raw in touched {
                if let Some(flag) = seen.get_mut(c_raw) {
                    *flag = false;
                }
            }
        }

        let row_degrees: Vec<usize> = rows.iter().map(Vec::len).collect();
        let col_degrees: Vec<usize> = cols.iter().map(Vec::len).collect();
        Ok(Self {
            rows,
            cols,
            row_buckets: DegreeBuckets::new(row_degrees),
            col_buckets: DegreeBuckets::new(col_degrees),
            col_marks: vec![None; dim],
        })
    }

    pub(super) fn insert_peer(&mut self, row: RowIdx, col: ColIdx, val: T) -> Option<()> {
        let row_vec = self.rows.get_mut(row.get())?;
        let col_vec = self.cols.get_mut(col.get())?;
        let row_pos = row_vec.len();
        let col_pos = col_vec.len();
        row_vec.push(RowEntry { col, val, col_pos });
        col_vec.push(ColEntry { row, row_pos });
        Some(())
    }

    /// Removes the entry at `row_pos` from `rows[row]` (and its peer in `cols`), returning
    /// `(removed_col, moved_col_if_swapped)`.
    pub(super) fn remove_entry(
        &mut self,
        row: RowIdx,
        row_pos: usize,
    ) -> Option<(ColIdx, Option<ColIdx>)> {
        let row_vec = self.rows.get_mut(row.get())?;
        let last_row_pos = row_vec.len().checked_sub(1)?;
        let removed = row_vec.swap_remove(row_pos);
        let moved_col = if row_pos < last_row_pos {
            let moved = row_vec.get(row_pos)?;
            if let Some(peer) = self
                .cols
                .get_mut(moved.col.get())
                .and_then(|v| v.get_mut(moved.col_pos))
            {
                peer.row_pos = row_pos;
            }
            Some(moved.col)
        } else {
            None
        };
        self.remove_col_peer(removed.col, removed.col_pos)?;
        Some((removed.col, moved_col))
    }

    /// Removes an entry from `rows[row]` at `row_pos` when its column list has already been taken.
    pub(super) fn remove_row_entry_detached(
        &mut self,
        row: RowIdx,
        row_pos: usize,
    ) -> Option<RowEntry<T>> {
        let row_vec = self.rows.get_mut(row.get())?;
        let last_row_pos = row_vec.len().checked_sub(1)?;
        let removed = row_vec.swap_remove(row_pos);
        if row_pos < last_row_pos {
            let moved = row_vec.get(row_pos)?;
            if let Some(peer) = self
                .cols
                .get_mut(moved.col.get())
                .and_then(|v| v.get_mut(moved.col_pos))
            {
                peer.row_pos = row_pos;
            }
        }
        Some(removed)
    }

    /// Removes an entry from `cols[col]` at `col_pos` and repairs the moved entry's `col_pos`.
    pub(super) fn remove_col_peer(&mut self, col: ColIdx, col_pos: usize) -> Option<()> {
        let col_vec = self.cols.get_mut(col.get())?;
        let last_col_pos = col_vec.len().checked_sub(1)?;
        col_vec.swap_remove(col_pos);
        if col_pos < last_col_pos {
            let moved = col_vec.get(col_pos)?;
            if let Some(peer) = self
                .rows
                .get_mut(moved.row.get())
                .and_then(|v| v.get_mut(moved.row_pos))
            {
                peer.col_pos = col_pos;
            }
        }
        Some(())
    }

    pub(super) fn decrement_col_degree(&mut self, col: ColIdx) {
        if let Some(deg) = self.col_buckets.degree(col.get()) {
            self.col_buckets.move_to(col.get(), deg.saturating_sub(1));
        }
    }

    pub(super) fn increment_col_degree(&mut self, col: ColIdx) {
        if let Some(deg) = self.col_buckets.degree(col.get()) {
            self.col_buckets.move_to(col.get(), deg.saturating_add(1));
        }
    }

    pub(super) fn decrement_row_degree(&mut self, row: RowIdx) {
        if let Some(deg) = self.row_buckets.degree(row.get()) {
            self.row_buckets.move_to(row.get(), deg.saturating_sub(1));
        }
    }
}
