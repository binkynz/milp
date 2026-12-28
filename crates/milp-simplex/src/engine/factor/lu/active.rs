//! Peer-indexed active submatrix backed by flat arenas, intrusive degree lists,
//! O(1) singleton eviction, and bounded Markowitz pivot selection.

use milp_core::index::IndexVec;
use milp_core::sparse::Lines;
use milp_core::units::Peak;
use milp_core::util::{f64_max, u32_to_usize};

use super::super::arena::PeerSlots;
use crate::error::{Error, Stage, TableKind};
use crate::slot::{LpRow, Position};

/// Sentinel stored in lookup and degree-list arrays for absent entries.
pub(super) const ABSENT: usize = usize::MAX;

/// Maximum Markowitz row/column candidates inspected after finding a valid pivot.
const MAX_SEARCH_CANDIDATES: usize = 5;

/// Lazily refreshed column-maximum magnitudes during active elimination.
#[derive(Clone, Debug, Default)]
pub(super) struct ColMaxCache {
    values: IndexVec<Position, f64>,
    dirty: Vec<Position>,
    is_dirty: IndexVec<Position, bool>,
}

impl ColMaxCache {
    fn reset(&mut self, dim: usize) {
        self.values.clear();
        self.values.fill(dim, 0.0);
        self.dirty.clear();
        self.is_dirty.clear();
        self.is_dirty.fill(dim, false);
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

/// Intrusive flat doubly-linked degree lists keyed by active nonzero count (`1..=dim`).
#[derive(Clone, Debug, Default)]
struct DegreeList {
    head: Vec<usize>,
    prev: Vec<usize>,
    next: Vec<usize>,
    cur_deg: Vec<usize>,
}

impl DegreeList {
    fn reset(&mut self, dim: usize) {
        let cap = dim.saturating_add(1);
        self.head.clear();
        self.head.resize(cap, ABSENT);
        self.prev.clear();
        self.prev.resize(dim, ABSENT);
        self.next.clear();
        self.next.resize(dim, ABSENT);
        self.cur_deg.clear();
        self.cur_deg.resize(dim, 0);
    }

    fn remove(&mut self, id: usize) {
        let Some(&deg) = self.cur_deg.get(id) else {
            return;
        };
        if deg == 0 {
            return;
        }
        let prev_id = self.prev.get(id).copied().unwrap_or(ABSENT);
        let next_id = self.next.get(id).copied().unwrap_or(ABSENT);
        if prev_id == ABSENT {
            if let Some(slot) = self.head.get_mut(deg) {
                *slot = next_id;
            }
        } else if let Some(slot) = self.next.get_mut(prev_id) {
            *slot = next_id;
        }
        if next_id != ABSENT
            && let Some(slot) = self.prev.get_mut(next_id)
        {
            *slot = prev_id;
        }
        if let Some(slot) = self.prev.get_mut(id) {
            *slot = ABSENT;
        }
        if let Some(slot) = self.next.get_mut(id) {
            *slot = ABSENT;
        }
        if let Some(slot) = self.cur_deg.get_mut(id) {
            *slot = 0;
        }
    }

    fn insert(&mut self, id: usize, deg: usize) {
        self.remove(id);
        if deg == 0 {
            return;
        }
        let Some(head_slot) = self.head.get_mut(deg) else {
            return;
        };
        let old_head = *head_slot;
        *head_slot = id;
        if let Some(slot) = self.prev.get_mut(id) {
            *slot = ABSENT;
        }
        if let Some(slot) = self.next.get_mut(id) {
            *slot = old_head;
        }
        if old_head != ABSENT
            && let Some(slot) = self.prev.get_mut(old_head)
        {
            *slot = id;
        }
        if let Some(slot) = self.cur_deg.get_mut(id) {
            *slot = deg;
        }
    }

    #[inline]
    fn pop_deg_one(&mut self) -> Option<usize> {
        let id = self.head.get(1).copied().unwrap_or(ABSENT);
        if id == ABSENT {
            return None;
        }
        self.remove(id);
        Some(id)
    }

    #[inline]
    fn head(&self, deg: usize) -> usize {
        self.head.get(deg).copied().unwrap_or(ABSENT)
    }

    #[inline]
    fn next(&self, id: usize) -> usize {
        self.next.get(id).copied().unwrap_or(ABSENT)
    }

    fn min_live_deg(&self) -> usize {
        for (deg, &head_id) in self.head.iter().enumerate().skip(1) {
            if head_id != ABSENT {
                return deg;
            }
        }
        self.next.len()
    }
}

/// Paired row and column intrusive degree lists.
#[derive(Clone, Debug, Default)]
pub(super) struct DegreeBuckets {
    rows: DegreeList,
    cols: DegreeList,
}

impl DegreeBuckets {
    fn reset(&mut self, dim: usize) {
        self.rows.reset(dim);
        self.cols.reset(dim);
    }

    #[inline]
    pub(super) fn set_row(&mut self, row: LpRow, deg: usize) {
        self.rows.insert(row.index(), deg);
    }

    #[inline]
    pub(super) fn set_col(&mut self, col: Position, deg: usize) {
        self.cols.insert(col.index(), deg);
    }

    #[inline]
    pub(super) fn remove_row(&mut self, row: LpRow) {
        self.rows.remove(row.index());
    }

    #[inline]
    pub(super) fn remove_col(&mut self, col: Position) {
        self.cols.remove(col.index());
    }
}

/// Peak initial and intermediate Schur-complement element magnitudes.
#[derive(Clone, Copy, Debug, Default)]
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

/// Reusable coordinate counts and index maps shared by active loading and dense fallback.
#[derive(Clone, Debug, Default)]
pub(super) struct LoadBuffers {
    pub(super) rows: Vec<LpRow>,
    pub(super) cols: Vec<Position>,
    pub(super) row_counts: Vec<usize>,
    pub(super) col_counts: Vec<usize>,
    pub(super) row_map: IndexVec<LpRow, usize>,
    pub(super) col_map: IndexVec<Position, usize>,
}

/// Tracks the best Markowitz candidate and bounded-search termination state.
struct SearchState {
    best: Option<(usize, f64, LpRow, Position, f64)>,
    best_cost: usize,
    after_best: usize,
    stopped: bool,
}

impl SearchState {
    fn new() -> SearchState {
        SearchState {
            best: None,
            best_cost: usize::MAX,
            after_best: 0,
            stopped: false,
        }
    }

    fn note_candidate_checked(&mut self) {
        if self.best.is_some() {
            self.after_best = self.after_best.saturating_add(1);
            if self.after_best >= MAX_SEARCH_CANDIDATES {
                self.stopped = true;
            }
        }
    }

    fn consider(&mut self, deg: usize, cost: usize, row: LpRow, col: Position, val: f64) {
        let mag = val.abs();
        if Active::is_better_markowitz(self.best, cost, mag, row, col) {
            self.best = Some((cost, mag, row, col, val));
            self.best_cost = cost;
            let deg_minus = deg.saturating_sub(1);
            let deg_sq = deg_minus.saturating_mul(deg_minus);
            if cost <= 1 || cost <= deg_sq {
                self.stopped = true;
            }
        }
    }
}

/// Reusable peer-indexed active submatrix for Markowitz LU elimination.
#[derive(Clone, Debug, Default)]
pub(super) struct Active {
    pub(super) rows: PeerSlots<LpRow, Position>,
    pub(super) cols: PeerSlots<Position, LpRow>,
    pub(super) row_done: IndexVec<LpRow, bool>,
    pub(super) col_done: IndexVec<Position, bool>,
    pub(super) col_max: ColMaxCache,
    pub(super) buckets: DegreeBuckets,
    /// Reusable O(1) lookup table mapping `col -> offset in rows[target_row]`.
    pub(super) row_lookup: IndexVec<Position, usize>,
    pub(super) growth: GrowthTracker,
}

impl Active {
    /// Returns the number of live nonzero entries remaining in the active submatrix.
    #[inline]
    pub(super) const fn live_nnz(&self) -> usize {
        self.rows.nnz()
    }

    /// Rebuilds the active submatrix from `columns`, reusing all backing allocations.
    pub(super) fn load_from_columns(
        &mut self,
        dim: usize,
        columns: &Lines<LpRow, f64>,
        zero_tol: f64,
        bufs: &mut LoadBuffers,
    ) -> Result<(), Error> {
        if u32_to_usize(columns.line_count()) != dim {
            return Err(Error::DimensionMismatch);
        }
        bufs.row_counts.clear();
        bufs.row_counts.resize(dim, 0);
        bufs.col_counts.clear();
        bufs.col_counts.resize(dim, 0);
        bufs.row_map.clear();
        bufs.row_map.fill(dim, ABSENT);
        self.col_max.reset(dim);

        let mut max_initial = Peak::ZERO;
        for col_u32 in 0..columns.line_count() {
            let Some((row_slice, val_slice)) = columns.line(col_u32) else {
                continue;
            };
            let pos = Position::new(col_u32);
            let mut local_max = Peak::ZERO;
            let mut col_nnz = 0_usize;
            for (&row, &val) in row_slice.iter().zip(val_slice) {
                if row.index() >= dim {
                    return Err(Error::DimensionMismatch);
                }
                let stamp = bufs.row_map.get_mut(row).ok_or(Error::DimensionMismatch)?;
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
                col_nnz = col_nnz.saturating_add(1);
                if let Some(rc) = bufs.row_counts.get_mut(row.index()) {
                    *rc = rc.saturating_add(1);
                }
            }
            if let Some(cc) = bufs.col_counts.get_mut(pos.index()) {
                *cc = col_nnz;
            }
            self.col_max.set(pos, local_max.get())?;
        }

        self.rows.reset_with_counts(&bufs.row_counts)?;
        self.cols.reset_with_counts(&bufs.col_counts)?;
        self.row_done.clear();
        self.row_done.fill(dim, false);
        self.col_done.clear();
        self.col_done.fill(dim, false);
        self.row_lookup.clear();
        self.row_lookup.fill(dim, ABSENT);

        for col_u32 in 0..columns.line_count() {
            let Some((row_slice, val_slice)) = columns.line(col_u32) else {
                continue;
            };
            let pos = Position::new(col_u32);
            for (&row, &val) in row_slice.iter().zip(val_slice) {
                if val.abs().total_cmp(&zero_tol).is_le() {
                    continue;
                }
                let r_off = self.rows.push_within_cap(row, pos, val, 0)?;
                let c_off = self.cols.push_within_cap(pos, row, val, r_off)?;
                self.rows.set_peer(row, r_off, c_off)?;
            }
        }

        self.buckets.reset(dim);
        for (idx, &deg) in bufs.row_counts.iter().enumerate() {
            if deg > 0 {
                self.buckets.rows.insert(idx, deg);
            }
        }
        for (idx, &deg) in bufs.col_counts.iter().enumerate() {
            if deg > 0 {
                self.buckets.cols.insert(idx, deg);
            }
        }

        let init_peak = max_initial.get();
        self.growth = GrowthTracker {
            max_initial: init_peak,
            max_seen: init_peak,
        };
        Ok(())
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
            if let Some((_, vals)) = self.cols.slot(col) {
                for &val in vals {
                    peak.raise_abs(val);
                }
            }
            self.col_max.set(col, peak.get())?;
        }
        Ok(())
    }

    /// Removes `rows[row][r_off]` and its mirrored entry in `cols` in O(1).
    pub(super) fn remove_at_row(
        &mut self,
        row: LpRow,
        r_off: usize,
    ) -> Result<(Position, f64), Error> {
        let (col, val, c_off, moved_in_row) = self.rows.swap_remove_at(row, r_off)?;
        if let Some((moved_col, moved_peer)) = moved_in_row {
            self.cols.set_peer(moved_col, moved_peer, r_off)?;
        }
        let (_, _, _, moved_in_col) = self.cols.swap_remove_at(col, c_off)?;
        if let Some((moved_row, moved_peer)) = moved_in_col {
            self.rows.set_peer(moved_row, moved_peer, c_off)?;
        }
        Ok((col, val))
    }

    /// Selects the next pivot deterministically: O(1) singleton fast path first, then
    /// bounded degree-list Markowitz search with early stop, then largest-magnitude fallback.
    pub(super) fn select_pivot(
        &mut self,
        markowitz_tol: f64,
        pivot_tol: f64,
    ) -> Result<Option<(LpRow, Position, f64)>, Error> {
        if let Some(piv) = self.select_singleton(markowitz_tol, pivot_tol)? {
            return Ok(Some(piv));
        }

        let min_row_deg = self.buckets.rows.min_live_deg();
        let min_col_deg = self.buckets.cols.min_live_deg();
        let max_deg = self.buckets.cols.head.len();
        let mut state = SearchState::new();
        for deg in 2..max_deg {
            let deg_minus = deg.saturating_sub(1);
            let col_lb = deg_minus.saturating_mul(min_row_deg.saturating_sub(1));
            let row_lb = deg_minus.saturating_mul(min_col_deg.saturating_sub(1));
            if col_lb > state.best_cost && row_lb > state.best_cost {
                break;
            }
            if col_lb <= state.best_cost {
                self.search_col_bucket(deg, markowitz_tol, pivot_tol, &mut state)?;
                if state.stopped {
                    break;
                }
            }
            if row_lb <= state.best_cost {
                self.search_row_bucket(deg, markowitz_tol, pivot_tol, &mut state)?;
                if state.stopped {
                    break;
                }
            }
        }
        if let Some((_, _, row, col, val)) = state.best {
            return Ok(Some((row, col, val)));
        }

        self.select_fallback(pivot_tol)
    }

    fn search_col_bucket(
        &self,
        deg: usize,
        markowitz_tol: f64,
        pivot_tol: f64,
        state: &mut SearchState,
    ) -> Result<(), Error> {
        let mut col_id = self.buckets.cols.head(deg);
        while col_id != ABSENT {
            let next_id = self.buckets.cols.next(col_id);
            let col = TableKind::FactorCols.key_from_usize::<Position>(col_id)?;
            let col_max = self.col_max.get(col)?;
            let threshold = f64_max(markowitz_tol * col_max, pivot_tol);
            let (rows, vals) = self.cols.slot(col).ok_or(Error::DimensionMismatch)?;
            for (&row, &val) in rows.iter().zip(vals) {
                let mag = val.abs();
                if mag.total_cmp(&threshold).is_lt() {
                    continue;
                }
                let r_len = self.rows.slot_len(row);
                let cost = r_len
                    .saturating_sub(1)
                    .saturating_mul(deg.saturating_sub(1));
                state.consider(deg, cost, row, col, val);
                if state.stopped {
                    return Ok(());
                }
            }
            state.note_candidate_checked();
            if state.stopped {
                return Ok(());
            }
            col_id = next_id;
        }
        Ok(())
    }

    fn search_row_bucket(
        &self,
        deg: usize,
        markowitz_tol: f64,
        pivot_tol: f64,
        state: &mut SearchState,
    ) -> Result<(), Error> {
        let mut row_id = self.buckets.rows.head(deg);
        while row_id != ABSENT {
            let next_id = self.buckets.rows.next(row_id);
            let row = TableKind::FactorRows.key_from_usize::<LpRow>(row_id)?;
            let (cols, vals) = self.rows.slot(row).ok_or(Error::DimensionMismatch)?;
            for (&col, &val) in cols.iter().zip(vals) {
                let col_max = self.col_max.get(col)?;
                let threshold = f64_max(markowitz_tol * col_max, pivot_tol);
                let mag = val.abs();
                if mag.total_cmp(&threshold).is_lt() {
                    continue;
                }
                let c_len = self.cols.slot_len(col);
                let cost = deg
                    .saturating_sub(1)
                    .saturating_mul(c_len.saturating_sub(1));
                state.consider(deg, cost, row, col, val);
                if state.stopped {
                    return Ok(());
                }
            }
            state.note_candidate_checked();
            if state.stopped {
                return Ok(());
            }
            row_id = next_id;
        }
        Ok(())
    }

    /// Immediately pops and returns the first valid row-1 or col-1 singleton,
    /// leaving rejected singular singletons evicted from bucket 1.
    pub(super) fn select_singleton(
        &mut self,
        markowitz_tol: f64,
        pivot_tol: f64,
    ) -> Result<Option<(LpRow, Position, f64)>, Error> {
        while let Some(row_idx) = self.buckets.rows.pop_deg_one() {
            let row = TableKind::FactorRows.key_from_usize::<LpRow>(row_idx)?;
            if self
                .row_done
                .get(row)
                .copied()
                .ok_or(Error::DimensionMismatch)?
                || self.rows.slot_len(row) != 1
            {
                continue;
            }
            let (col, val, _) = self.rows.entry(row, 0)?;
            if self
                .col_done
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?
            {
                continue;
            }
            let mag = val.abs();
            if mag.total_cmp(&pivot_tol).is_lt() {
                continue;
            }
            let col_max = self.col_max.get(col)?;
            let threshold = f64_max(markowitz_tol * col_max, pivot_tol);
            if mag.total_cmp(&threshold).is_ge() {
                return Ok(Some((row, col, val)));
            }
        }

        while let Some(col_idx) = self.buckets.cols.pop_deg_one() {
            let col = TableKind::FactorCols.key_from_usize::<Position>(col_idx)?;
            if self
                .col_done
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?
                || self.cols.slot_len(col) != 1
            {
                continue;
            }
            let (row, val, _) = self.cols.entry(col, 0)?;
            if self
                .row_done
                .get(row)
                .copied()
                .ok_or(Error::DimensionMismatch)?
            {
                continue;
            }
            let mag = val.abs();
            if mag.total_cmp(&pivot_tol).is_lt() {
                continue;
            }
            let col_max = self.col_max.get(col)?;
            let threshold = f64_max(markowitz_tol * col_max, pivot_tol);
            if mag.total_cmp(&threshold).is_ge() {
                return Ok(Some((row, col, val)));
            }
        }

        Ok(None)
    }

    fn select_fallback(&self, pivot_tol: f64) -> Result<Option<(LpRow, Position, f64)>, Error> {
        let mut fallback: Option<(f64, LpRow, Position, f64)> = None;
        for (col, &done) in self.col_done.iter() {
            if done {
                continue;
            }
            let (rows, vals) = self.cols.slot(col).ok_or(Error::DimensionMismatch)?;
            for (&row, &val) in rows.iter().zip(vals) {
                if self
                    .row_done
                    .get(row)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?
                {
                    continue;
                }
                let mag = val.abs();
                if mag.total_cmp(&pivot_tol).is_lt() {
                    continue;
                }
                if Self::is_better_fallback(fallback, mag, row, col) {
                    fallback = Some((mag, row, col, val));
                }
            }
        }
        Ok(fallback.map(|(_, row, col, val)| (row, col, val)))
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

    /// Returns `true` when at least one row remains in degree bucket 1.
    #[cfg(test)]
    pub(super) fn has_deg_one_row(&self) -> bool {
        self.buckets.rows.head(1) != ABSENT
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
