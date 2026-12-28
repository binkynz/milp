//! Peer-indexed active submatrix, lazy degree buckets, singleton fast paths,
//! and deterministic Markowitz pivot selection.

use milp_core::index::IndexVec;
use milp_core::sparse::Lines;
use milp_core::units::Peak;
use milp_core::util::{f64_max, u32_to_usize};

use crate::error::Error;
use crate::slot::{Position, Row};
use crate::vector::Table;

/// Sentinel stored in `row_lookup` for columns absent from the current Schur row.
pub(super) const ABSENT: usize = usize::MAX;

#[derive(Clone, Copy, Debug)]
pub(super) struct RowEntry {
    pub(super) col: Position,
    pub(super) val: f64,
    pub(super) peer: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ColEntry {
    pub(super) row: Row,
    pub(super) val: f64,
    pub(super) peer: usize,
}

pub(super) struct Active {
    pub(super) dim: usize,
    pub(super) rows: IndexVec<Row, Vec<RowEntry>>,
    pub(super) cols: IndexVec<Position, Vec<ColEntry>>,
    pub(super) row_done: IndexVec<Row, bool>,
    pub(super) col_done: IndexVec<Position, bool>,
    pub(super) col_max: IndexVec<Position, f64>,
    pub(super) col_max_dirty: Vec<Position>,
    pub(super) col_dirty_flag: IndexVec<Position, bool>,
    /// Lazy degree buckets keyed by row/column active nonzero count (`1..=dim`).
    pub(super) row_buckets: Vec<Vec<Row>>,
    pub(super) col_buckets: Vec<Vec<Position>>,
    /// Reusable O(1) lookup table mapping `col -> index in rows[target_row]`.
    pub(super) row_lookup: IndexVec<Position, usize>,
    pub(super) max_initial: f64,
    pub(super) max_seen: f64,
}

impl Active {
    pub(super) fn from_columns(
        dim: usize,
        columns: &Lines<Row, f64>,
        zero_tol: f64,
    ) -> Result<Active, Error> {
        if u32_to_usize(columns.line_count()) != dim {
            return Err(Error::DimensionMismatch);
        }
        let mut rows: IndexVec<Row, Vec<RowEntry>> = IndexVec::with_capacity(dim);
        rows.fill(dim, Vec::new());
        let mut cols: IndexVec<Position, Vec<ColEntry>> = IndexVec::with_capacity(dim);
        cols.fill(dim, Vec::new());
        let mut row_done: IndexVec<Row, bool> = IndexVec::with_capacity(dim);
        row_done.fill(dim, false);
        let mut col_done: IndexVec<Position, bool> = IndexVec::with_capacity(dim);
        col_done.fill(dim, false);
        let mut col_max: IndexVec<Position, f64> = IndexVec::with_capacity(dim);
        col_max.fill(dim, 0.0);
        let mut col_dirty_flag: IndexVec<Position, bool> = IndexVec::with_capacity(dim);
        col_dirty_flag.fill(dim, false);
        let mut row_lookup: IndexVec<Position, usize> = IndexVec::with_capacity(dim);
        row_lookup.fill(dim, ABSENT);
        let mut seen_row: IndexVec<Row, usize> = IndexVec::with_capacity(dim);
        seen_row.fill(dim, ABSENT);

        let mut max_initial = Peak::ZERO;
        for col_u32 in 0..columns.line_count() {
            let Some((row_slice, val_slice)) = columns.line(col_u32) else {
                continue;
            };
            let pos = Position::new(col_u32);
            let mut local_max = Peak::ZERO;
            for (&row, &val) in row_slice.iter().zip(val_slice) {
                if row.index() >= dim {
                    return Err(Error::DimensionMismatch);
                }
                let stamp = seen_row.at_mut(row)?;
                if *stamp == pos.index() {
                    return Err(Error::DuplicateEntry);
                }
                *stamp = pos.index();
                if !val.is_finite() {
                    return Err(Error::NumericalFailure { stage: "lu_input" });
                }
                let mag = val.abs();
                if mag.total_cmp(&zero_tol).is_le() {
                    continue;
                }
                local_max.raise(mag);
                max_initial.raise(mag);
                let row_vec = rows.get_mut(row).ok_or(Error::DimensionMismatch)?;
                let col_vec = cols.get_mut(pos).ok_or(Error::DimensionMismatch)?;
                let r_idx = row_vec.len();
                let c_idx = col_vec.len();
                row_vec.push(RowEntry {
                    col: pos,
                    val,
                    peer: c_idx,
                });
                col_vec.push(ColEntry {
                    row,
                    val,
                    peer: r_idx,
                });
            }
            *col_max.at_mut(pos)? = local_max.get();
        }

        let mut row_buckets: Vec<Vec<Row>> = vec![Vec::new(); dim.saturating_add(1)];
        let mut col_buckets: Vec<Vec<Position>> = vec![Vec::new(); dim.saturating_add(1)];
        for (row, entries) in rows.iter() {
            let deg = entries.len();
            if deg > 0
                && let Some(bucket) = row_buckets.get_mut(deg)
            {
                bucket.push(row);
            }
        }
        for (col, entries) in cols.iter() {
            let deg = entries.len();
            if deg > 0
                && let Some(bucket) = col_buckets.get_mut(deg)
            {
                bucket.push(col);
            }
        }

        let init_peak = max_initial.get();
        Ok(Active {
            dim,
            rows,
            cols,
            row_done,
            col_done,
            col_max,
            col_max_dirty: Vec::new(),
            col_dirty_flag,
            row_buckets,
            col_buckets,
            row_lookup,
            max_initial: init_peak,
            max_seen: init_peak,
        })
    }

    #[inline]
    pub(super) fn mark_col_dirty(&mut self, col: Position) -> Result<(), Error> {
        let flag = self.col_dirty_flag.at_mut(col)?;
        if !*flag {
            *flag = true;
            self.col_max_dirty.push(col);
        }
        Ok(())
    }

    pub(super) fn flush_dirty_col_max(&mut self) -> Result<(), Error> {
        while let Some(col) = self.col_max_dirty.pop() {
            *self.col_dirty_flag.at_mut(col)? = false;
            if self.col_done.at(col)? {
                continue;
            }
            let mut peak = Peak::ZERO;
            if let Some(entries) = self.cols.get(col) {
                for entry in entries {
                    peak.raise_abs(entry.val);
                }
            }
            *self.col_max.at_mut(col)? = peak.get();
        }
        Ok(())
    }

    #[inline]
    pub(super) fn push_row_bucket(&mut self, row: Row, deg: usize) {
        if deg > 0
            && let Some(bucket) = self.row_buckets.get_mut(deg)
        {
            bucket.push(row);
        }
    }

    #[inline]
    pub(super) fn push_col_bucket(&mut self, col: Position, deg: usize) {
        if deg > 0
            && let Some(bucket) = self.col_buckets.get_mut(deg)
        {
            bucket.push(col);
        }
    }

    /// Removes `rows[row][r_idx]` and its mirrored entry in `cols` in O(1).
    pub(super) fn remove_at_row(&mut self, row: Row, r_idx: usize) -> Result<RowEntry, Error> {
        let row_vec = self.rows.get_mut(row).ok_or(Error::DimensionMismatch)?;
        let removed = row_vec.swap_remove(r_idx);
        if let Some(&moved) = row_vec.get(r_idx)
            && let Some(peer_col) = self.cols.get_mut(moved.col)
            && let Some(peer_entry) = peer_col.get_mut(moved.peer)
        {
            peer_entry.peer = r_idx;
        }
        let col_vec = self
            .cols
            .get_mut(removed.col)
            .ok_or(Error::DimensionMismatch)?;
        let _ = col_vec.swap_remove(removed.peer);
        if let Some(&moved) = col_vec.get(removed.peer)
            && let Some(peer_row) = self.rows.get_mut(moved.row)
            && let Some(peer_entry) = peer_row.get_mut(moved.peer)
        {
            peer_entry.peer = removed.peer;
        }
        Ok(removed)
    }

    /// Selects the next pivot deterministically: singleton fast path first, then
    /// degree-bucket Markowitz search with early pruning, then largest-magnitude fallback.
    pub(super) fn select_pivot(
        &mut self,
        markowitz_tol: f64,
        pivot_tol: f64,
    ) -> Result<Option<(Row, Position, f64)>, Error> {
        if let Some(piv) = self.select_singleton(markowitz_tol, pivot_tol)? {
            return Ok(Some(piv));
        }

        // Find minimum live row degree to bound Markowitz cost for early termination.
        let min_row_deg = self.min_live_row_deg()?;
        let mut best: Option<(usize, f64, Row, Position, f64)> = None;
        let mut best_cost = usize::MAX;
        let max_deg = self.col_buckets.len();
        for c_deg in 2..max_deg {
            let lower_bound = c_deg
                .saturating_sub(1)
                .saturating_mul(min_row_deg.saturating_sub(1));
            if lower_bound > best_cost {
                break;
            }
            let Some(bucket_len) = self.col_buckets.get(c_deg).map(Vec::len) else {
                continue;
            };
            if bucket_len == 0 {
                continue;
            }
            let mut idx = 0_usize;
            loop {
                let col = {
                    let Some(bucket) = self.col_buckets.get(c_deg) else {
                        break;
                    };
                    let Some(&col) = bucket.get(idx) else {
                        break;
                    };
                    col
                };
                let stale = self.col_done.at(col)?
                    || self.cols.get(col).ok_or(Error::DimensionMismatch)?.len() != c_deg;
                if stale {
                    if let Some(bucket) = self.col_buckets.get_mut(c_deg) {
                        let _ = bucket.swap_remove(idx);
                    }
                    continue;
                }
                idx = idx.saturating_add(1);
                let threshold = f64_max(markowitz_tol * self.col_max.at(col)?, pivot_tol);
                let entries = self.cols.get(col).ok_or(Error::DimensionMismatch)?;
                for entry in entries {
                    if self.row_done.at(entry.row)? {
                        continue;
                    }
                    let mag = entry.val.abs();
                    if mag.total_cmp(&threshold).is_lt() {
                        continue;
                    }
                    let r_len = self
                        .rows
                        .get(entry.row)
                        .ok_or(Error::DimensionMismatch)?
                        .len();
                    let cost = r_len
                        .saturating_sub(1)
                        .saturating_mul(c_deg.saturating_sub(1));
                    if Self::is_better_markowitz(best, cost, mag, entry.row, col) {
                        best = Some((cost, mag, entry.row, col, entry.val));
                        best_cost = cost;
                    }
                }
            }
        }
        if let Some((_, _, row, col, val)) = best {
            return Ok(Some((row, col, val)));
        }

        // Fallback: no entry passed the Markowitz threshold; pick largest >= pivot_tol.
        let mut fallback: Option<(f64, Row, Position, f64)> = None;
        for (col, entries) in self.cols.iter() {
            if self.col_done.at(col)? {
                continue;
            }
            for entry in entries {
                if self.row_done.at(entry.row)? {
                    continue;
                }
                let mag = entry.val.abs();
                if mag.total_cmp(&pivot_tol).is_lt() {
                    continue;
                }
                if Self::is_better_fallback(fallback, mag, entry.row, col) {
                    fallback = Some((mag, entry.row, col, entry.val));
                }
            }
        }
        Ok(fallback.map(|(_, row, col, val)| (row, col, val)))
    }

    fn select_singleton(
        &mut self,
        markowitz_tol: f64,
        pivot_tol: f64,
    ) -> Result<Option<(Row, Position, f64)>, Error> {
        let mut best: Option<(usize, f64, Row, Position, f64)> = None;

        let mut idx = 0_usize;
        loop {
            let row = {
                let Some(bucket) = self.row_buckets.get(1) else {
                    break;
                };
                let Some(&row) = bucket.get(idx) else {
                    break;
                };
                row
            };
            let entry = {
                let entries = self.rows.get(row).ok_or(Error::DimensionMismatch)?;
                if self.row_done.at(row)? || entries.len() != 1 {
                    None
                } else {
                    entries.first().copied()
                }
            };
            let Some(entry) = entry else {
                if let Some(bucket) = self.row_buckets.get_mut(1) {
                    let _ = bucket.swap_remove(idx);
                }
                continue;
            };
            idx = idx.saturating_add(1);
            if self.col_done.at(entry.col)? {
                continue;
            }
            let mag = entry.val.abs();
            if mag.total_cmp(&pivot_tol).is_lt() {
                continue;
            }
            let threshold = f64_max(markowitz_tol * self.col_max.at(entry.col)?, pivot_tol);
            if mag.total_cmp(&threshold).is_ge()
                && Self::is_better_markowitz(best, 0, mag, row, entry.col)
            {
                best = Some((0, mag, row, entry.col, entry.val));
            }
        }

        let mut idx = 0_usize;
        loop {
            let col = {
                let Some(bucket) = self.col_buckets.get(1) else {
                    break;
                };
                let Some(&col) = bucket.get(idx) else {
                    break;
                };
                col
            };
            let entry = {
                let entries = self.cols.get(col).ok_or(Error::DimensionMismatch)?;
                if self.col_done.at(col)? || entries.len() != 1 {
                    None
                } else {
                    entries.first().copied()
                }
            };
            let Some(entry) = entry else {
                if let Some(bucket) = self.col_buckets.get_mut(1) {
                    let _ = bucket.swap_remove(idx);
                }
                continue;
            };
            idx = idx.saturating_add(1);
            if self.row_done.at(entry.row)? {
                continue;
            }
            let mag = entry.val.abs();
            if mag.total_cmp(&pivot_tol).is_lt() {
                continue;
            }
            let threshold = f64_max(markowitz_tol * self.col_max.at(col)?, pivot_tol);
            if mag.total_cmp(&threshold).is_ge()
                && Self::is_better_markowitz(best, 0, mag, entry.row, col)
            {
                best = Some((0, mag, entry.row, col, entry.val));
            }
        }

        Ok(best.map(|(_, _, row, col, val)| (row, col, val)))
    }

    fn min_live_row_deg(&mut self) -> Result<usize, Error> {
        for deg in 1..self.row_buckets.len() {
            let idx = 0_usize;
            loop {
                let row = {
                    let Some(bucket) = self.row_buckets.get(deg) else {
                        break;
                    };
                    let Some(&row) = bucket.get(idx) else {
                        break;
                    };
                    row
                };
                let alive = !self.row_done.at(row)?
                    && self.rows.get(row).ok_or(Error::DimensionMismatch)?.len() == deg;
                if alive {
                    return Ok(deg);
                }
                if let Some(bucket) = self.row_buckets.get_mut(deg) {
                    let _ = bucket.swap_remove(idx);
                }
            }
        }
        Ok(self.dim)
    }

    fn is_better_fallback(
        current: Option<(f64, Row, Position, f64)>,
        mag: f64,
        row: Row,
        col: Position,
    ) -> bool {
        match current {
            None => true,
            Some((cur_mag, cur_row, cur_col, _)) => mag
                .total_cmp(&cur_mag)
                .then_with(|| cur_row.cmp(&row))
                .then_with(|| cur_col.cmp(&col))
                .is_gt(),
        }
    }

    fn is_better_markowitz(
        current: Option<(usize, f64, Row, Position, f64)>,
        cost: usize,
        mag: f64,
        row: Row,
        col: Position,
    ) -> bool {
        match current {
            None => true,
            Some((cur_cost, cur_mag, cur_row, cur_col, _)) => cur_cost
                .cmp(&cost)
                .then_with(|| mag.total_cmp(&cur_mag))
                .then_with(|| cur_row.cmp(&row))
                .then_with(|| cur_col.cmp(&col))
                .is_gt(),
        }
    }
}
