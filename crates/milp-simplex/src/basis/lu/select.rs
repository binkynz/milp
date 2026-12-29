//! Bounded degree-bucket Markowitz pivot selection, O(1) singleton eviction, and fallback scan.

use milp_core::coord::LpRow;
use milp_core::util::f64_max;

use super::active::Active;
use crate::error::Error;
use crate::lp::Position;

/// Maximum Markowitz row/column candidates checked after finding a valid pivot.
const MAX_SEARCH_CANDIDATES: usize = 5;

#[derive(Clone, Copy)]
struct MarkowitzPivot {
    cost: usize,
    mag: f64,
    row: LpRow,
    col: Position,
    val: f64,
}

#[derive(Clone, Copy)]
struct FallbackPivot {
    mag: f64,
    row: LpRow,
    col: Position,
    val: f64,
}

struct SearchState {
    best: Option<MarkowitzPivot>,
    best_cost: usize,
    after_best: usize,
    stopped: bool,
}

impl SearchState {
    fn new() -> Self {
        Self {
            best: None,
            best_cost: usize::MAX,
            after_best: 0,
            stopped: false,
        }
    }

    fn note_checked(&mut self) {
        if self.best.is_some() {
            self.after_best = self.after_best.saturating_add(1);
            if self.after_best >= MAX_SEARCH_CANDIDATES {
                self.stopped = true;
            }
        }
    }

    fn consider(&mut self, deg: usize, cost: usize, row: LpRow, col: Position, val: f64) {
        let mag = val.abs();
        let better = self.best.is_none_or(|cur| {
            cur.cost
                .cmp(&cost)
                .then_with(|| mag.total_cmp(&cur.mag))
                .then_with(|| cur.row.cmp(&row))
                .then_with(|| cur.col.cmp(&col))
                .is_gt()
        });
        if better {
            self.best = Some(MarkowitzPivot {
                cost,
                mag,
                row,
                col,
                val,
            });
            self.best_cost = cost;
            let dm = deg.saturating_sub(1);
            if cost <= 1 || cost <= dm.saturating_mul(dm) {
                self.stopped = true;
            }
        }
    }
}

impl Active {
    /// Selects the next pivot: O(1) singleton eviction first, bounded Markowitz search next,
    /// and largest-magnitude fallback last.
    pub(super) fn select_pivot(
        &mut self,
        markowitz_tol: f64,
        pivot_tol: f64,
    ) -> Result<Option<(LpRow, Position, f64)>, Error> {
        if let Some(piv) = self.select_singleton(markowitz_tol, pivot_tol)? {
            return Ok(Some(piv));
        }
        let min_r = self.row_deg.min_live_deg();
        let min_c = self.col_deg.min_live_deg();
        let mut state = SearchState::new();
        for deg in 2..self.col_deg.max_bucket() {
            let dm = deg.saturating_sub(1);
            let col_lb = dm.saturating_mul(min_r.saturating_sub(1));
            let row_lb = dm.saturating_mul(min_c.saturating_sub(1));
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
        if let Some(piv) = state.best {
            return Ok(Some((piv.row, piv.col, piv.val)));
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
        let mut cursor = self.col_deg.head(deg);
        while let Some(col) = cursor {
            let next = self.col_deg.next(col);
            let threshold = f64_max(markowitz_tol * self.col_max.get(col)?, pivot_tol);
            let (rows, vals) = self
                .matrix
                .col_entries(col)
                .ok_or(Error::DimensionMismatch)?;
            for (&row, &val) in rows.iter().zip(vals) {
                if val.abs().total_cmp(&threshold).is_lt() {
                    continue;
                }
                let cost = self
                    .matrix
                    .row_len(row)
                    .saturating_sub(1)
                    .saturating_mul(deg.saturating_sub(1));
                state.consider(deg, cost, row, col, val);
                if state.stopped {
                    return Ok(());
                }
            }
            state.note_checked();
            if state.stopped {
                return Ok(());
            }
            cursor = next;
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
        let mut cursor = self.row_deg.head(deg);
        while let Some(row) = cursor {
            let next = self.row_deg.next(row);
            let (cols, vals) = self
                .matrix
                .row_entries(row)
                .ok_or(Error::DimensionMismatch)?;
            for (&col, &val) in cols.iter().zip(vals) {
                let threshold = f64_max(markowitz_tol * self.col_max.get(col)?, pivot_tol);
                if val.abs().total_cmp(&threshold).is_lt() {
                    continue;
                }
                let cost = deg
                    .saturating_sub(1)
                    .saturating_mul(self.matrix.col_len(col).saturating_sub(1));
                state.consider(deg, cost, row, col, val);
                if state.stopped {
                    return Ok(());
                }
            }
            state.note_checked();
            if state.stopped {
                return Ok(());
            }
            cursor = next;
        }
        Ok(())
    }

    pub(crate) fn select_singleton(
        &mut self,
        markowitz_tol: f64,
        pivot_tol: f64,
    ) -> Result<Option<(LpRow, Position, f64)>, Error> {
        let mut cursor = self.row_deg.head(1);
        while let Some(row) = cursor {
            let next = self.row_deg.next(row);
            if self.row_done.contains(row) || self.matrix.row_len(row) != 1 {
                self.row_deg.remove(row);
                cursor = next;
                continue;
            }
            let (col, val) = self
                .matrix
                .row_entry(row, 0)
                .ok_or(Error::DimensionMismatch)?;
            if self.col_done.contains(col) {
                self.row_deg.remove(row);
                cursor = next;
                continue;
            }
            let mag = val.abs();
            let threshold = f64_max(markowitz_tol * self.col_max.get(col)?, pivot_tol);
            if mag.total_cmp(&pivot_tol).is_ge() && mag.total_cmp(&threshold).is_ge() {
                self.row_deg.remove(row);
                return Ok(Some((row, col, val)));
            }
            cursor = next;
        }
        let mut cursor = self.col_deg.head(1);
        while let Some(col) = cursor {
            let next = self.col_deg.next(col);
            if self.col_done.contains(col) || self.matrix.col_len(col) != 1 {
                self.col_deg.remove(col);
                cursor = next;
                continue;
            }
            let (rows, vals) = self
                .matrix
                .col_entries(col)
                .ok_or(Error::DimensionMismatch)?;
            let (Some(&row), Some(&val)) = (rows.first(), vals.first()) else {
                self.col_deg.remove(col);
                cursor = next;
                continue;
            };
            if self.row_done.contains(row) {
                self.col_deg.remove(col);
                cursor = next;
                continue;
            }
            let mag = val.abs();
            let threshold = f64_max(markowitz_tol * self.col_max.get(col)?, pivot_tol);
            if mag.total_cmp(&pivot_tol).is_ge() && mag.total_cmp(&threshold).is_ge() {
                self.col_deg.remove(col);
                return Ok(Some((row, col, val)));
            }
            cursor = next;
        }
        Ok(None)
    }

    fn select_fallback(&self, pivot_tol: f64) -> Result<Option<(LpRow, Position, f64)>, Error> {
        let mut best: Option<FallbackPivot> = None;
        for raw in 0..self.col_done.len() {
            let col = Position::new(raw);
            if self.col_done.contains(col) {
                continue;
            }
            let (rows, vals) = self
                .matrix
                .col_entries(col)
                .ok_or(Error::DimensionMismatch)?;
            for (&row, &val) in rows.iter().zip(vals) {
                if self.row_done.contains(row) {
                    continue;
                }
                let mag = val.abs();
                if mag.total_cmp(&pivot_tol).is_lt() {
                    continue;
                }
                let better = best.is_none_or(|cur| {
                    mag.total_cmp(&cur.mag)
                        .then_with(|| cur.row.cmp(&row))
                        .then_with(|| cur.col.cmp(&col))
                        .is_gt()
                });
                if better {
                    best = Some(FallbackPivot { mag, row, col, val });
                }
            }
        }
        Ok(best.map(|piv| (piv.row, piv.col, piv.val)))
    }
}
