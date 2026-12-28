//! Peer-indexed active submatrix, lazy degree buckets, singleton fast paths,
//! and deterministic Markowitz pivot selection.

use milp_core::index::IndexVec;
use milp_core::sparse::Lines;
use milp_core::units::Peak;
use milp_core::util::{f64_max, u32_to_usize};

use crate::error::{Error, Stage};
use crate::slot::{LpRow, Position};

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
    pub(super) row: LpRow,
    pub(super) val: f64,
    pub(super) peer: usize,
}

/// Lazily refreshed column-maximum magnitudes during active elimination.
pub(super) struct ColMaxCache {
    values: IndexVec<Position, f64>,
    dirty: Vec<Position>,
    is_dirty: IndexVec<Position, bool>,
}

impl ColMaxCache {
    fn new(dim: usize) -> Self {
        Self {
            values: IndexVec::constant(dim, 0.0),
            dirty: Vec::new(),
            is_dirty: IndexVec::constant(dim, false),
        }
    }

    pub(super) fn get(&self, col: Position) -> Result<f64, Error> {
        self.values
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }

    pub(super) fn set(&mut self, col: Position, value: f64) -> Result<(), Error> {
        *self.values.get_mut(col).ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }

    pub(super) fn raise(&mut self, col: Position, mag: f64) -> Result<(), Error> {
        let slot = self.values.get_mut(col).ok_or(Error::DimensionMismatch)?;
        if mag.total_cmp(slot).is_gt() {
            *slot = mag;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn mark_dirty(&mut self, col: Position) -> Result<(), Error> {
        let flag = self.is_dirty.get_mut(col).ok_or(Error::DimensionMismatch)?;
        if !*flag {
            *flag = true;
            self.dirty.push(col);
        }
        Ok(())
    }
}

/// Lazy degree buckets keyed by row/column active nonzero count (`1..=dim`).
pub(super) struct DegreeBuckets {
    rows: Vec<Vec<LpRow>>,
    cols: Vec<Vec<Position>>,
}

impl DegreeBuckets {
    fn new(dim: usize) -> Self {
        let cap = dim.saturating_add(1);
        Self {
            rows: vec![Vec::new(); cap],
            cols: vec![Vec::new(); cap],
        }
    }

    #[inline]
    pub(super) fn push_row(&mut self, row: LpRow, deg: usize) {
        if deg > 0
            && let Some(bucket) = self.rows.get_mut(deg)
        {
            bucket.push(row);
        }
    }

    #[inline]
    pub(super) fn push_col(&mut self, col: Position, deg: usize) {
        if deg > 0
            && let Some(bucket) = self.cols.get_mut(deg)
        {
            bucket.push(col);
        }
    }
}

/// Peak initial and intermediate Schur-complement element magnitudes.
#[derive(Clone, Copy, Debug)]
pub(super) struct GrowthTracker {
    pub(super) max_initial: f64,
    pub(super) max_seen: f64,
}

impl GrowthTracker {
    pub(super) fn observe(&mut self, mag: f64) {
        if mag.total_cmp(&self.max_seen).is_gt() {
            self.max_seen = mag;
        }
    }
}

pub(super) struct Active {
    pub(super) rows: IndexVec<LpRow, Vec<RowEntry>>,
    pub(super) cols: IndexVec<Position, Vec<ColEntry>>,
    pub(super) row_done: IndexVec<LpRow, bool>,
    pub(super) col_done: IndexVec<Position, bool>,
    pub(super) col_max: ColMaxCache,
    pub(super) buckets: DegreeBuckets,
    /// Reusable O(1) lookup table mapping `col -> index in rows[target_row]`.
    pub(super) row_lookup: IndexVec<Position, usize>,
    pub(super) growth: GrowthTracker,
}

impl Active {
    pub(super) fn from_columns(
        dim: usize,
        columns: &Lines<LpRow, f64>,
        zero_tol: f64,
    ) -> Result<Active, Error> {
        if u32_to_usize(columns.line_count()) != dim {
            return Err(Error::DimensionMismatch);
        }
        let mut rows: IndexVec<LpRow, Vec<RowEntry>> = IndexVec::with_capacity(dim);
        rows.fill(dim, Vec::new());
        let mut cols: IndexVec<Position, Vec<ColEntry>> = IndexVec::with_capacity(dim);
        cols.fill(dim, Vec::new());
        let row_done: IndexVec<LpRow, bool> = IndexVec::constant(dim, false);
        let col_done: IndexVec<Position, bool> = IndexVec::constant(dim, false);
        let mut col_max = ColMaxCache::new(dim);
        let row_lookup: IndexVec<Position, usize> = IndexVec::constant(dim, ABSENT);
        let mut seen_row: IndexVec<LpRow, usize> = IndexVec::constant(dim, ABSENT);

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
                let stamp = seen_row.get_mut(row).ok_or(Error::DimensionMismatch)?;
                if *stamp == pos.index() {
                    return Err(Error::DuplicateEntry);
                }
                *stamp = pos.index();
                if !val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::LuInput,
                    });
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
            col_max.set(pos, local_max.get())?;
        }

        let mut buckets = DegreeBuckets::new(dim);
        for (row, entries) in rows.iter() {
            buckets.push_row(row, entries.len());
        }
        for (col, entries) in cols.iter() {
            buckets.push_col(col, entries.len());
        }

        let init_peak = max_initial.get();
        Ok(Active {
            rows,
            cols,
            row_done,
            col_done,
            col_max,
            buckets,
            row_lookup,
            growth: GrowthTracker {
                max_initial: init_peak,
                max_seen: init_peak,
            },
        })
    }

    pub(super) fn flush_dirty_col_max(&mut self) -> Result<(), Error> {
        while let Some(col) = self.col_max.dirty.pop() {
            *self
                .col_max
                .is_dirty
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = false;
            if self
                .col_done
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?
            {
                continue;
            }
            let mut peak = Peak::ZERO;
            if let Some(entries) = self.cols.get(col) {
                for entry in entries {
                    peak.raise_abs(entry.val);
                }
            }
            self.col_max.set(col, peak.get())?;
        }
        Ok(())
    }

    /// Removes `rows[row][r_idx]` and its mirrored entry in `cols` in O(1).
    pub(super) fn remove_at_row(&mut self, row: LpRow, r_idx: usize) -> Result<RowEntry, Error> {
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
    ) -> Result<Option<(LpRow, Position, f64)>, Error> {
        if let Some(piv) = self.select_singleton(markowitz_tol, pivot_tol)? {
            return Ok(Some(piv));
        }

        let min_row_deg = self.min_live_row_deg()?;
        let mut best: Option<(usize, f64, LpRow, Position, f64)> = None;
        let mut best_cost = usize::MAX;
        let max_deg = self.buckets.cols.len();
        for c_deg in 2..max_deg {
            let lower_bound = c_deg
                .saturating_sub(1)
                .saturating_mul(min_row_deg.saturating_sub(1));
            if lower_bound > best_cost {
                break;
            }
            let Some(bucket_len) = self.buckets.cols.get(c_deg).map(Vec::len) else {
                continue;
            };
            if bucket_len == 0 {
                continue;
            }
            let mut idx = 0_usize;
            loop {
                let col = {
                    let Some(bucket) = self.buckets.cols.get(c_deg) else {
                        break;
                    };
                    let Some(&col) = bucket.get(idx) else {
                        break;
                    };
                    col
                };
                let done = self
                    .col_done
                    .get(col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                let stale =
                    done || self.cols.get(col).ok_or(Error::DimensionMismatch)?.len() != c_deg;
                if stale {
                    if let Some(bucket) = self.buckets.cols.get_mut(c_deg) {
                        let _ = bucket.swap_remove(idx);
                    }
                    continue;
                }
                idx = idx.saturating_add(1);
                let col_max = self.col_max.get(col)?;
                let threshold = f64_max(markowitz_tol * col_max, pivot_tol);
                let entries = self.cols.get(col).ok_or(Error::DimensionMismatch)?;
                for entry in entries {
                    if self
                        .row_done
                        .get(entry.row)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?
                    {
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

        let mut fallback: Option<(f64, LpRow, Position, f64)> = None;
        for (col, entries) in self.cols.iter() {
            if self
                .col_done
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?
            {
                continue;
            }
            for entry in entries {
                if self
                    .row_done
                    .get(entry.row)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?
                {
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
    ) -> Result<Option<(LpRow, Position, f64)>, Error> {
        let mut best: Option<(usize, f64, LpRow, Position, f64)> = None;

        let mut idx = 0_usize;
        loop {
            let row = {
                let Some(bucket) = self.buckets.rows.get(1) else {
                    break;
                };
                let Some(&row) = bucket.get(idx) else {
                    break;
                };
                row
            };
            let entry = {
                let entries = self.rows.get(row).ok_or(Error::DimensionMismatch)?;
                let done = self
                    .row_done
                    .get(row)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                if done || entries.len() != 1 {
                    None
                } else {
                    entries.first().copied()
                }
            };
            let Some(entry) = entry else {
                if let Some(bucket) = self.buckets.rows.get_mut(1) {
                    let _ = bucket.swap_remove(idx);
                }
                continue;
            };
            idx = idx.saturating_add(1);
            if self
                .col_done
                .get(entry.col)
                .copied()
                .ok_or(Error::DimensionMismatch)?
            {
                continue;
            }
            let mag = entry.val.abs();
            if mag.total_cmp(&pivot_tol).is_lt() {
                continue;
            }
            let col_max = self.col_max.get(entry.col)?;
            let threshold = f64_max(markowitz_tol * col_max, pivot_tol);
            if mag.total_cmp(&threshold).is_ge()
                && Self::is_better_markowitz(best, 0, mag, row, entry.col)
            {
                best = Some((0, mag, row, entry.col, entry.val));
            }
        }

        let mut idx = 0_usize;
        loop {
            let col = {
                let Some(bucket) = self.buckets.cols.get(1) else {
                    break;
                };
                let Some(&col) = bucket.get(idx) else {
                    break;
                };
                col
            };
            let entry = {
                let entries = self.cols.get(col).ok_or(Error::DimensionMismatch)?;
                let done = self
                    .col_done
                    .get(col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                if done || entries.len() != 1 {
                    None
                } else {
                    entries.first().copied()
                }
            };
            let Some(entry) = entry else {
                if let Some(bucket) = self.buckets.cols.get_mut(1) {
                    let _ = bucket.swap_remove(idx);
                }
                continue;
            };
            idx = idx.saturating_add(1);
            if self
                .row_done
                .get(entry.row)
                .copied()
                .ok_or(Error::DimensionMismatch)?
            {
                continue;
            }
            let mag = entry.val.abs();
            if mag.total_cmp(&pivot_tol).is_lt() {
                continue;
            }
            let col_max = self.col_max.get(col)?;
            let threshold = f64_max(markowitz_tol * col_max, pivot_tol);
            if mag.total_cmp(&threshold).is_ge()
                && Self::is_better_markowitz(best, 0, mag, entry.row, col)
            {
                best = Some((0, mag, entry.row, col, entry.val));
            }
        }

        Ok(best.map(|(_, _, row, col, val)| (row, col, val)))
    }

    fn min_live_row_deg(&mut self) -> Result<usize, Error> {
        for deg in 1..self.buckets.rows.len() {
            let idx = 0_usize;
            loop {
                let row = {
                    let Some(bucket) = self.buckets.rows.get(deg) else {
                        break;
                    };
                    let Some(&row) = bucket.get(idx) else {
                        break;
                    };
                    row
                };
                let done = self
                    .row_done
                    .get(row)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                let alive =
                    !done && self.rows.get(row).ok_or(Error::DimensionMismatch)?.len() == deg;
                if alive {
                    return Ok(deg);
                }
                if let Some(bucket) = self.buckets.rows.get_mut(deg) {
                    let _ = bucket.swap_remove(idx);
                }
            }
        }
        Ok(self.rows.len())
    }

    fn is_better_fallback(
        current: Option<(f64, LpRow, Position, f64)>,
        mag: f64,
        row: LpRow,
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
        current: Option<(usize, f64, LpRow, Position, f64)>,
        cost: usize,
        mag: f64,
        row: LpRow,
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
