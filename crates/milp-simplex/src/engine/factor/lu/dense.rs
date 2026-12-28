//! Contiguous row-major dense trailing LU factorization with partial pivoting.
//!
//! Switches away from sparse Markowitz elimination once the remaining active
//! submatrix is small and dense enough that contiguous row-major arithmetic
//! outperforms sparse lookup and fill-in maintenance.

use milp_core::index::IndexVec;
use milp_core::util::{u64_to_f64, usize_to_u64};

use super::active::{ABSENT, Active};
use super::{FactorAttempt, Factors};
use crate::engine::factor::arena::FlatLines;
use crate::error::{Error, Stage, TableKind};
use crate::slot::{LpRow, Position};

const DENSE_MIN_DIM: usize = 16;
const DENSE_SMALL_MAX_DIM: usize = 64;
const DENSE_MAX_DIM: usize = 512;
const DENSE_TINY_FLOOR: usize = 8;
const DENSE_HIGH_THRESHOLD: f64 = 0.4;
const DENSE_SMALL_THRESHOLD: f64 = 0.25;

/// Output factor destinations written by [`DenseTrailingLu::factorize_and_emit`].
pub(super) struct RawFactorSink<'a> {
    pub(super) factors: &'a mut Factors,
    pub(super) raw_lower: &'a mut FlatLines<LpRow>,
    pub(super) raw_upper_rows: &'a mut FlatLines<Position>,
}

/// Numerical tolerances and growth bounds forwarded to dense trailing elimination.
#[derive(Clone, Copy, Debug)]
pub(super) struct DenseLimits {
    pub(super) pivot_tol: f64,
    pub(super) zero_tol: f64,
    pub(super) max_initial: f64,
    pub(super) growth_limit: f64,
}

/// Reusable contiguous row-major LU workspace for dense trailing submatrices.
#[derive(Clone, Debug, Default)]
pub(super) struct DenseTrailingLu {
    data: Vec<f64>,
    row_ids: Vec<LpRow>,
    col_ids: Vec<Position>,
}

impl DenseTrailingLu {
    /// Returns `true` when the active submatrix should switch to dense row-major LU.
    #[inline]
    #[must_use]
    pub(super) fn should_switch(active_dim: usize, active_nnz: usize) -> bool {
        if !(DENSE_TINY_FLOOR..=DENSE_MAX_DIM).contains(&active_dim) {
            return false;
        }
        let side = usize_to_u64(active_dim);
        let total = u64_to_f64(side.saturating_mul(side));
        let density = u64_to_f64(usize_to_u64(active_nnz)) / total;
        (active_dim >= DENSE_MIN_DIM && density.total_cmp(&DENSE_HIGH_THRESHOLD).is_ge())
            || (active_dim <= DENSE_SMALL_MAX_DIM
                && density.total_cmp(&DENSE_SMALL_THRESHOLD).is_ge())
    }

    /// Extracts the live submatrix from `active` into contiguous row-major storage.
    pub(super) fn load_from_active(
        &mut self,
        active: &Active,
        row_map: &mut IndexVec<LpRow, usize>,
        col_map: &mut IndexVec<Position, usize>,
    ) -> Result<(), Error> {
        let dim = active.row_done.len();
        self.row_ids.clear();
        self.col_ids.clear();
        for (row, &done) in active.row_done.iter() {
            if !done {
                self.row_ids.push(row);
            }
        }
        for (col, &done) in active.col_done.iter() {
            if !done {
                self.col_ids.push(col);
            }
        }
        let side = self.row_ids.len();
        if side != self.col_ids.len() {
            return Err(Error::DimensionMismatch);
        }
        let total = side.checked_mul(side).ok_or(Error::CapacityExceeded {
            kind: TableKind::Nonzeros,
            count: usize::MAX,
            max: u32::MAX,
        })?;
        self.data.clear();
        self.data.resize(total, 0.0);

        row_map.clear();
        row_map.fill(dim, ABSENT);
        col_map.clear();
        col_map.fill(dim, ABSENT);
        for (r_idx, &row) in self.row_ids.iter().enumerate() {
            *row_map.get_mut(row).ok_or(Error::DimensionMismatch)? = r_idx;
        }
        for (c_idx, &col) in self.col_ids.iter().enumerate() {
            *col_map.get_mut(col).ok_or(Error::DimensionMismatch)? = c_idx;
        }
        for (r_idx, &row) in self.row_ids.iter().enumerate() {
            let row_base = r_idx.saturating_mul(side);
            let Some((cols, vals)) = active.rows.slot(row) else {
                return Err(Error::DimensionMismatch);
            };
            for (&col, &val) in cols.iter().zip(vals) {
                let c_idx = col_map.get(col).copied().ok_or(Error::DimensionMismatch)?;
                if c_idx == ABSENT {
                    return Err(Error::DimensionMismatch);
                }
                *self
                    .data
                    .get_mut(row_base.saturating_add(c_idx))
                    .ok_or(Error::DimensionMismatch)? = val;
            }
        }
        Ok(())
    }

    /// Runs in-place partial-pivoting LU on the loaded dense block and appends output
    /// factors to `factors`, `raw_lower`, and `raw_upper_rows`.
    ///
    /// Returns `Some(FactorAttempt::Singular { .. })` when rank deficiency is encountered.
    pub(super) fn factorize_and_emit(
        &mut self,
        base_step: usize,
        limits: DenseLimits,
        max_seen: &mut f64,
        sink: RawFactorSink<'_>,
    ) -> Result<Option<FactorAttempt>, Error> {
        let side = self.row_ids.len();
        for p in 0..side {
            let best_r = self.select_pivot_row(p, side)?;
            if best_r != p {
                self.swap_rows(p, best_r, side)?;
            }
            let piv_val = self
                .data
                .get(p.saturating_mul(side).saturating_add(p))
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if !piv_val.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::LuPivot,
                });
            }
            if piv_val.abs().total_cmp(&limits.pivot_tol).is_lt() {
                let missing_rows = self
                    .row_ids
                    .get(p..)
                    .ok_or(Error::DimensionMismatch)?
                    .to_vec();
                let singular_cols = self
                    .col_ids
                    .get(p..)
                    .ok_or(Error::DimensionMismatch)?
                    .to_vec();
                return Ok(Some(FactorAttempt::Singular {
                    rank: base_step.saturating_add(p),
                    missing_rows,
                    singular_cols,
                }));
            }
            let inv_piv = 1.0 / piv_val;
            if !inv_piv.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::LuPivot,
                });
            }
            self.eliminate_panel(p, side, inv_piv, limits, max_seen)?;
        }

        self.emit_factors(base_step, limits.zero_tol, sink)?;
        Ok(None)
    }

    fn select_pivot_row(&self, col: usize, side: usize) -> Result<usize, Error> {
        let mut best_r = col;
        let mut best_mag = -1.0_f64;
        let mut best_id = *self.row_ids.get(col).ok_or(Error::DimensionMismatch)?;
        for r in col..side {
            let val = self
                .data
                .get(r.saturating_mul(side).saturating_add(col))
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let mag = val.abs();
            let row_id = *self.row_ids.get(r).ok_or(Error::DimensionMismatch)?;
            let is_better = mag
                .total_cmp(&best_mag)
                .then_with(|| best_id.cmp(&row_id))
                .is_gt();
            if is_better {
                best_r = r;
                best_mag = mag;
                best_id = row_id;
            }
        }
        Ok(best_r)
    }

    fn swap_rows(&mut self, row_a: usize, row_b: usize, side: usize) -> Result<(), Error> {
        self.row_ids.swap(row_a, row_b);
        let split = row_b.saturating_mul(side);
        let (left, right) = self.data.split_at_mut(split);
        let a_start = row_a.saturating_mul(side);
        let slice_a = left
            .get_mut(a_start..a_start.saturating_add(side))
            .ok_or(Error::DimensionMismatch)?;
        let slice_b = right.get_mut(..side).ok_or(Error::DimensionMismatch)?;
        slice_a.swap_with_slice(slice_b);
        Ok(())
    }

    fn eliminate_panel(
        &mut self,
        p: usize,
        side: usize,
        inv_piv: f64,
        limits: DenseLimits,
        max_seen: &mut f64,
    ) -> Result<(), Error> {
        let split = p.saturating_add(1).saturating_mul(side);
        let (upper_part, lower_part) = self.data.split_at_mut(split);
        let piv_tail = upper_part
            .get(p.saturating_mul(side).saturating_add(p.saturating_add(1))..split)
            .ok_or(Error::DimensionMismatch)?;
        for row_slice in lower_part.chunks_exact_mut(side) {
            let mult_slot = row_slice.get_mut(p).ok_or(Error::DimensionMismatch)?;
            let mult = *mult_slot * inv_piv;
            if !mult.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::LuPivot,
                });
            }
            if mult.abs().total_cmp(&limits.zero_tol).is_le() {
                *mult_slot = 0.0;
                continue;
            }
            *mult_slot = mult;
            let target = row_slice
                .get_mut(p.saturating_add(1)..)
                .ok_or(Error::DimensionMismatch)?;
            for (dst, &u_val) in target.iter_mut().zip(piv_tail) {
                let next = *dst - mult * u_val;
                if !next.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::LuGrowth,
                    });
                }
                let mag = next.abs();
                if limits.max_initial.total_cmp(&0.0).is_gt()
                    && mag.total_cmp(&limits.max_initial).is_gt()
                    && (mag / limits.max_initial)
                        .total_cmp(&limits.growth_limit)
                        .is_gt()
                {
                    return Err(Error::NumericalFailure {
                        stage: Stage::LuGrowth,
                    });
                }
                if mag.total_cmp(max_seen).is_gt() {
                    *max_seen = mag;
                }
                *dst = next;
            }
        }
        Ok(())
    }

    fn emit_factors(
        &self,
        base_step: usize,
        zero_tol: f64,
        sink: RawFactorSink<'_>,
    ) -> Result<(), Error> {
        let RawFactorSink {
            factors,
            raw_lower,
            raw_upper_rows,
        } = sink;
        let side = self.row_ids.len();
        for p in 0..side {
            let step_pos =
                TableKind::FactorSteps.key_from_usize::<Position>(base_step.saturating_add(p))?;
            let piv_row = *self.row_ids.get(p).ok_or(Error::DimensionMismatch)?;
            let piv_col = *self.col_ids.get(p).ok_or(Error::DimensionMismatch)?;
            let row_start = p.saturating_mul(side);
            let row_slice = self
                .data
                .get(row_start..row_start.saturating_add(side))
                .ok_or(Error::DimensionMismatch)?;
            let piv_val = *row_slice.get(p).ok_or(Error::DimensionMismatch)?;
            factors.record_pivot(step_pos, piv_row, piv_col, piv_val)?;

            raw_lower.begin_slot(step_pos)?;
            for r in p.saturating_add(1)..side {
                let mult = *self
                    .data
                    .get(r.saturating_mul(side).saturating_add(p))
                    .ok_or(Error::DimensionMismatch)?;
                if mult.abs().total_cmp(&zero_tol).is_gt() {
                    let row_id = *self.row_ids.get(r).ok_or(Error::DimensionMismatch)?;
                    raw_lower.push_entry(row_id, mult);
                }
            }
            raw_lower.finish_slot(step_pos)?;

            raw_upper_rows.begin_slot(step_pos)?;
            let tail = row_slice
                .get(p.saturating_add(1)..)
                .ok_or(Error::DimensionMismatch)?;
            for (c_off, &val) in tail.iter().enumerate() {
                if val.abs().total_cmp(&zero_tol).is_gt() {
                    let col_idx = p.saturating_add(1).saturating_add(c_off);
                    let col_id = *self.col_ids.get(col_idx).ok_or(Error::DimensionMismatch)?;
                    raw_upper_rows.push_entry(col_id, val);
                }
            }
            raw_upper_rows.finish_slot(step_pos)?;
        }
        Ok(())
    }
}
