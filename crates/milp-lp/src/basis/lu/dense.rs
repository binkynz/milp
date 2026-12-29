//! Compact flat row-major dense trailing LU factorization with partial pivoting and rank-4 panel
//! blocking.
//!
//! Switches away from sparse Markowitz elimination once the remaining active submatrix becomes
//! dense enough for contiguous row-major loops to outperform sparse adjacency maintenance.

use milp_core::clock::RunControl;
use milp_core::coord::LpRow;
use milp_core::index::{CapacityError, IndexVec, PackedOpt, TableKind};
use milp_core::kernel::KernelDispatch;
use milp_core::util::{f64_max, u32_to_usize, u64_to_f64, usize_to_u64};

use super::super::types::{DenseCol, LuStep, PivotDiag, RawLines};
use super::{Active, SingularInfo};
use crate::error::{Error, Stage};
use crate::lp::{FACTOR_CHARGE_FLUSH_FLOPS, Position, charge_factor_flops};

const DENSE_TINY_FLOOR: usize = 8;
const DENSE_MAX_BYTES: usize = 32 * 1024 * 1024;
const DENSE_THRESHOLD: f64 = 0.20;
const PANEL_WIDTH: usize = 4;

/// Parameters for one dense elimination panel column.
#[derive(Clone, Copy)]
struct PanelColStep {
    k: usize,
    p0: usize,
    p1: usize,
    side: usize,
    inv_piv: f64,
    zero_tol: f64,
    growth_abs_cap: f64,
}

/// Recorded pivot metadata emitted by [`DenseTrailingLu::factorize_and_emit`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DensePivot {
    pub(crate) step: LuStep,
    pub(crate) row: LpRow,
    pub(crate) col: Position,
    pub(crate) diag: f64,
}

/// Output factor destinations written by [`DenseTrailingLu::factorize_and_emit`].
pub(crate) struct DenseSink<'a> {
    pub(crate) raw_lower: &'a mut RawLines<LpRow>,
    pub(crate) raw_upper: &'a mut RawLines<Position>,
    pub(crate) pivots: &'a mut Vec<DensePivot>,
}

/// Numerical tolerances and growth bounds applied during dense trailing elimination.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseLimits {
    pub(crate) base_step: usize,
    pub(crate) pivot_tol: f64,
    pub(crate) zero_tol: f64,
    pub(crate) max_initial: f64,
    pub(crate) growth_limit: f64,
}

impl DenseLimits {
    /// Computes `max_initial * growth_limit` once outside inner loops, saturating to `+inf`.
    pub(super) fn growth_abs_limit(max_initial: f64, growth_limit: f64) -> f64 {
        if max_initial.total_cmp(&0.0).is_gt() {
            let cap = max_initial * growth_limit;
            if cap.is_finite() { cap } else { f64::INFINITY }
        } else {
            f64::INFINITY
        }
    }
}

/// Reusable contiguous row-major LU workspace for dense trailing submatrices.
#[derive(Clone, Debug, Default)]
pub(crate) struct DenseTrailingLu {
    data: Vec<f64>,
    row_ids: Vec<LpRow>,
    col_ids: Vec<Position>,
    emit_lower: Vec<(LpRow, f64)>,
    emit_upper: Vec<(Position, f64)>,
}

impl DenseTrailingLu {
    /// Returns `true` when the active submatrix should switch to dense row-major LU.
    #[must_use]
    pub(crate) fn should_switch(active_dim: usize, active_nnz: usize) -> bool {
        if active_dim < DENSE_TINY_FLOOR {
            return false;
        }
        let fits_budget = active_dim
            .checked_mul(active_dim)
            .and_then(|cells| cells.checked_mul(std::mem::size_of::<f64>()))
            .is_some_and(|bytes| bytes <= DENSE_MAX_BYTES);
        if !fits_budget {
            return false;
        }
        let side = usize_to_u64(active_dim);
        let density = u64_to_f64(usize_to_u64(active_nnz)) / u64_to_f64(side.saturating_mul(side));
        density.total_cmp(&DENSE_THRESHOLD).is_ge()
    }

    /// Validates finiteness and growth cap for an updated dense row, returning the row maximum.
    fn validate_updated_row(target: &[f64], growth_abs_cap: f64) -> Result<f64, Error> {
        let mut row_max = 0.0_f64;
        for &val in target {
            let mag = val.abs();
            if !mag.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Factorization,
                });
            }
            if mag.total_cmp(&row_max).is_gt() {
                row_max = mag;
            }
        }
        if row_max.total_cmp(&growth_abs_cap).is_gt() {
            return Err(Error::NumericalFailure {
                stage: Stage::Factorization,
            });
        }
        Ok(row_max)
    }

    fn raise_checked_max(
        row_max: Option<f64>,
        growth_abs_cap: f64,
        max_seen: &mut f64,
    ) -> Result<(), Error> {
        let peak = row_max.ok_or(Error::NumericalFailure {
            stage: Stage::Factorization,
        })?;
        if peak.total_cmp(&growth_abs_cap).is_gt() {
            return Err(Error::NumericalFailure {
                stage: Stage::Factorization,
            });
        }
        if peak.total_cmp(max_seen).is_gt() {
            *max_seen = peak;
        }
        Ok(())
    }

    /// Extracts the live submatrix from `active` into contiguous row-major storage.
    pub(crate) fn load_from_active(
        &mut self,
        active: &Active,
        col_map: &mut IndexVec<Position, PackedOpt<DenseCol>>,
    ) -> Result<(), Error> {
        self.row_ids.clear();
        self.col_ids.clear();
        for raw in 0..active.row_done.len() {
            let row = LpRow::new(raw);
            if !active.row_done.contains(row) {
                self.row_ids.push(row);
            }
        }
        for raw in 0..active.col_done.len() {
            let col = Position::new(raw);
            if !active.col_done.contains(col) {
                self.col_ids.push(col);
            }
        }
        let side = self.row_ids.len();
        if side != self.col_ids.len() {
            return Err(Error::DimensionMismatch);
        }
        let total = side
            .checked_mul(side)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
        self.data.clear();
        self.data.resize(total, 0.0);

        col_map.clear();
        col_map.try_fill(u32_to_usize(active.col_done.len()), PackedOpt::NONE)?;
        for (c_idx, &col) in self.col_ids.iter().enumerate() {
            let raw = u32::try_from(c_idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, c_idx))?;
            let packed = PackedOpt::some(DenseCol::new(raw))
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, c_idx))?;
            *col_map.get_mut(col).ok_or(Error::DimensionMismatch)? = packed;
        }
        for (&row, dst_row) in self.row_ids.iter().zip(self.data.chunks_exact_mut(side)) {
            let (cols, vals) = active
                .matrix
                .row_entries(row)
                .ok_or(Error::DimensionMismatch)?;
            for (&col, &val) in cols.iter().zip(vals) {
                let dcol = col_map
                    .get(col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?
                    .get()
                    .ok_or(Error::DimensionMismatch)?;
                *dst_row
                    .get_mut(dcol.index())
                    .ok_or(Error::DimensionMismatch)? = val;
            }
        }
        Ok(())
    }

    /// Runs in-place rank-4 panel-blocked partial-pivoting LU (with column pivoting fallback when
    /// a column lacks an admissible pivot) and appends the resulting factors to `sink`.
    ///
    /// Returns `Ok(Some(info))` when a trailing block is rank-deficient.
    pub(crate) fn factorize_and_emit(
        &mut self,
        limits: DenseLimits,
        max_seen: &mut f64,
        pending_flops: &mut u64,
        control: &mut RunControl<'_>,
        sink: DenseSink<'_>,
    ) -> Result<Option<SingularInfo>, Error> {
        let kd = KernelDispatch::new();
        let base_step = limits.base_step;
        let side = self.row_ids.len();
        let growth_cap = DenseLimits::growth_abs_limit(limits.max_initial, limits.growth_limit);
        let mut p0 = 0_usize;
        while p0 < side {
            let p1 = p0.saturating_add(PANEL_WIDTH).min(side);
            let mut p_end = p0;
            let mut restarted = false;

            for k in p0..p1 {
                let (mut best_r, mut piv_val, _) = self
                    .select_pivot_row(k, side)?
                    .ok_or(Error::DimensionMismatch)?;
                if !piv_val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                if piv_val.abs().total_cmp(&limits.pivot_tol).is_lt() {
                    if k > p0 {
                        // Flush partial panel so trailing pivot search sees finalized entries.
                        self.flush_panel_trailing(
                            p0,
                            k,
                            p1,
                            side,
                            growth_cap,
                            max_seen,
                            pending_flops,
                            control,
                            kd,
                        )?;
                        p_end = k;
                        restarted = true;
                        break;
                    }
                    let Some((alt_r, alt_c, alt_val)) =
                        self.select_trailing_pivot(k, side, limits.pivot_tol)?
                    else {
                        return Ok(Some(SingularInfo {
                            rank: base_step.saturating_add(k),
                            missing_rows: self
                                .row_ids
                                .get(k..)
                                .ok_or(Error::DimensionMismatch)?
                                .to_vec(),
                            singular_cols: self
                                .col_ids
                                .get(k..)
                                .ok_or(Error::DimensionMismatch)?
                                .to_vec(),
                        }));
                    };
                    if alt_c != k {
                        self.swap_cols(k, alt_c, side);
                    }
                    best_r = alt_r;
                    piv_val = alt_val;
                }
                if best_r != k {
                    self.swap_rows(k, best_r, side)?;
                }
                let inv_piv = PivotDiag::new(piv_val)?.inv();
                let step = PanelColStep {
                    k,
                    p0,
                    p1,
                    side,
                    inv_piv,
                    zero_tol: limits.zero_tol,
                    growth_abs_cap: growth_cap,
                };
                self.finalize_panel_row(step, max_seen, pending_flops, kd)?;
                self.eliminate_panel_col(step, max_seen, pending_flops, control, kd)?;
                p_end = k.saturating_add(1);
            }
            if !restarted && p_end < side && p1 < side {
                self.flush_panel_trailing(
                    p0,
                    p_end,
                    p1,
                    side,
                    growth_cap,
                    max_seen,
                    pending_flops,
                    control,
                    kd,
                )?;
            }
            p0 = p_end;
            if *pending_flops >= FACTOR_CHARGE_FLUSH_FLOPS {
                let charge = *pending_flops;
                *pending_flops = 0;
                charge_factor_flops(charge, control)?;
            }
        }

        self.emit_factors(base_step, limits.zero_tol, sink)?;
        Ok(None)
    }

    /// Applies delayed panel rows `p0..k` to row `k`'s trailing slice `p1..side` before pivot
    /// scaling so `row_scale` and `U[k, p1..side]` are exact.
    fn finalize_panel_row(
        &mut self,
        step: PanelColStep,
        max_seen: &mut f64,
        pending_flops: &mut u64,
        kd: KernelDispatch,
    ) -> Result<(), Error> {
        let PanelColStep {
            k,
            p0,
            p1,
            side,
            growth_abs_cap,
            ..
        } = step;
        if k <= p0 || p1 >= side {
            return Ok(());
        }
        let split = k.checked_mul(side).ok_or(Error::DimensionMismatch)?;
        let (prev_rows, cur_and_after) = self.data.split_at_mut(split);
        let cur_row = cur_and_after
            .get_mut(..side)
            .ok_or(Error::DimensionMismatch)?;
        let (cur_prefix, cur_tail) = cur_row.split_at_mut(p1);
        for j in p0..k {
            let mult = *cur_prefix.get(j).ok_or(Error::DimensionMismatch)?;
            if mult == 0.0 {
                continue;
            }
            let u_start = j.saturating_mul(side).saturating_add(p1);
            let u_tail = prev_rows
                .get(u_start..j.saturating_mul(side).saturating_add(side))
                .ok_or(Error::DimensionMismatch)?;
            let row_max = kd.axpy_sub_max_abs(cur_tail, u_tail, mult);
            *pending_flops =
                pending_flops.saturating_add(usize_to_u64(cur_tail.len().saturating_mul(2)));
            Self::raise_checked_max(row_max, growth_abs_cap, max_seen)?;
        }
        Ok(())
    }

    fn eliminate_panel_col(
        &mut self,
        step: PanelColStep,
        max_seen: &mut f64,
        pending_flops: &mut u64,
        control: &mut RunControl<'_>,
        kd: KernelDispatch,
    ) -> Result<(), Error> {
        let PanelColStep {
            k,
            p1,
            side,
            inv_piv,
            zero_tol,
            growth_abs_cap,
            ..
        } = step;
        let next_row = k.saturating_add(1);
        let split = next_row.checked_mul(side).ok_or(Error::DimensionMismatch)?;
        let (upper_part, lower_part) = self.data.split_at_mut(split);
        let piv_start = k.saturating_mul(side).saturating_add(next_row);
        let piv_end = k.saturating_mul(side).saturating_add(side);
        let piv_full_tail = upper_part
            .get(piv_start..piv_end)
            .ok_or(Error::DimensionMismatch)?;
        let row_scale = piv_full_tail
            .iter()
            .fold(1.0_f64, |acc, &v| f64_max(acc, v.abs()));
        let panel_tail_len = p1.saturating_sub(next_row);
        let piv_panel_tail = piv_full_tail
            .get(..panel_tail_len)
            .ok_or(Error::DimensionMismatch)?;

        for row_slice in lower_part.chunks_exact_mut(side) {
            let mult_slot = row_slice.get_mut(k).ok_or(Error::DimensionMismatch)?;
            let mult = *mult_slot * inv_piv;
            if !mult.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Factorization,
                });
            }
            if (mult.abs() * row_scale).total_cmp(&zero_tol).is_le() {
                *mult_slot = 0.0;
                continue;
            }
            *mult_slot = mult;
            if panel_tail_len > 0 {
                let target = row_slice
                    .get_mut(next_row..p1)
                    .ok_or(Error::DimensionMismatch)?;
                let row_max = kd.axpy_sub_max_abs(target, piv_panel_tail, mult);
                *pending_flops =
                    pending_flops.saturating_add(usize_to_u64(target.len().saturating_mul(2)));
                Self::raise_checked_max(row_max, growth_abs_cap, max_seen)?;
                if *pending_flops >= FACTOR_CHARGE_FLUSH_FLOPS {
                    let charge = *pending_flops;
                    *pending_flops = 0;
                    charge_factor_flops(charge, control)?;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dense panel flush passes explicit bounds, dispatcher, and metering counters"
    )]
    fn flush_panel_trailing(
        &mut self,
        p0: usize,
        p_end: usize,
        p1: usize,
        side: usize,
        growth_abs_cap: f64,
        max_seen: &mut f64,
        pending_flops: &mut u64,
        control: &mut RunControl<'_>,
        kd: KernelDispatch,
    ) -> Result<(), Error> {
        let width = p_end.saturating_sub(p0);
        if width == 0 || p_end >= side || p1 >= side {
            return Ok(());
        }
        let split = p_end.checked_mul(side).ok_or(Error::DimensionMismatch)?;
        let (upper_part, lower_part) = self.data.split_at_mut(split);
        let tail_len = side.saturating_sub(p1);

        if width == PANEL_WIDTH {
            let u_row = |offset: usize| -> Result<&[f64], Error> {
                let r = p0.saturating_add(offset);
                let start = r.saturating_mul(side).saturating_add(p1);
                upper_part
                    .get(start..r.saturating_mul(side).saturating_add(side))
                    .ok_or(Error::DimensionMismatch)
            };
            let cols = [u_row(0)?, u_row(1)?, u_row(2)?, u_row(3)?];
            let panel_flops = usize_to_u64(tail_len.saturating_mul(PANEL_WIDTH.saturating_mul(2)));
            for row_slice in lower_part.chunks_exact_mut(side) {
                let scales = [
                    *row_slice.get(p0).ok_or(Error::DimensionMismatch)?,
                    *row_slice
                        .get(p0.saturating_add(1))
                        .ok_or(Error::DimensionMismatch)?,
                    *row_slice
                        .get(p0.saturating_add(2))
                        .ok_or(Error::DimensionMismatch)?,
                    *row_slice
                        .get(p0.saturating_add(3))
                        .ok_or(Error::DimensionMismatch)?,
                ];
                if scales.iter().all(|&m| m == 0.0) {
                    continue;
                }
                let target = row_slice.get_mut(p1..).ok_or(Error::DimensionMismatch)?;
                kd.rank4_panel_sub(target, cols, scales);
                *pending_flops = pending_flops.saturating_add(panel_flops);
                let row_max = Self::validate_updated_row(target, growth_abs_cap)?;
                if row_max.total_cmp(max_seen).is_gt() {
                    *max_seen = row_max;
                }
                if *pending_flops >= FACTOR_CHARGE_FLUSH_FLOPS {
                    let charge = *pending_flops;
                    *pending_flops = 0;
                    charge_factor_flops(charge, control)?;
                }
            }
            return Ok(());
        }

        let row_flops = usize_to_u64(tail_len.saturating_mul(2));
        for row_slice in lower_part.chunks_exact_mut(side) {
            let (prefix, target) = row_slice.split_at_mut(p1);
            for j in p0..p_end {
                let mult = *prefix.get(j).ok_or(Error::DimensionMismatch)?;
                if mult == 0.0 {
                    continue;
                }
                let u_start = j.saturating_mul(side).saturating_add(p1);
                let u_tail = upper_part
                    .get(u_start..j.saturating_mul(side).saturating_add(side))
                    .ok_or(Error::DimensionMismatch)?;
                let row_max = kd.axpy_sub_max_abs(target, u_tail, mult);
                *pending_flops = pending_flops.saturating_add(row_flops);
                Self::raise_checked_max(row_max, growth_abs_cap, max_seen)?;
            }
            if *pending_flops >= FACTOR_CHARGE_FLUSH_FLOPS {
                let charge = *pending_flops;
                *pending_flops = 0;
                charge_factor_flops(charge, control)?;
            }
        }
        Ok(())
    }

    fn select_trailing_pivot(
        &self,
        start: usize,
        side: usize,
        pivot_tol: f64,
    ) -> Result<Option<(usize, usize, f64)>, Error> {
        let mut best: Option<(usize, usize, f64, f64, LpRow, Position)> = None;
        for (r, row_slice) in self.data.chunks_exact(side).enumerate().skip(start) {
            let row_id = *self.row_ids.get(r).ok_or(Error::DimensionMismatch)?;
            for (c, &val) in row_slice.iter().enumerate().skip(start.saturating_add(1)) {
                if !val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                let mag = val.abs();
                if mag.total_cmp(&pivot_tol).is_lt() {
                    continue;
                }
                let col_id = *self.col_ids.get(c).ok_or(Error::DimensionMismatch)?;
                let better = best.is_none_or(|(_, _, _, best_mag, best_r, best_c)| {
                    mag.total_cmp(&best_mag)
                        .then_with(|| best_r.cmp(&row_id))
                        .then_with(|| best_c.cmp(&col_id))
                        .is_gt()
                });
                if better {
                    best = Some((r, c, val, mag, row_id, col_id));
                }
            }
        }
        Ok(best.map(|(r, c, val, _, _, _)| (r, c, val)))
    }

    fn swap_cols(&mut self, col_a: usize, col_b: usize, side: usize) {
        self.col_ids.swap(col_a, col_b);
        for row_slice in self.data.chunks_exact_mut(side) {
            row_slice.swap(col_a, col_b);
        }
    }

    fn select_pivot_row(
        &self,
        col: usize,
        side: usize,
    ) -> Result<Option<(usize, f64, LpRow)>, Error> {
        let mut best: Option<(usize, f64, f64, LpRow)> = None;
        for (r, row_slice) in self.data.chunks_exact(side).enumerate().skip(col) {
            let val = row_slice
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let mag = val.abs();
            let row_id = *self.row_ids.get(r).ok_or(Error::DimensionMismatch)?;
            let better = best.is_none_or(|(_, _, best_mag, best_id)| {
                mag.total_cmp(&best_mag)
                    .then_with(|| best_id.cmp(&row_id))
                    .is_gt()
            });
            if better {
                best = Some((r, val, mag, row_id));
            }
        }
        Ok(best.map(|(r, val, _, row_id)| (r, val, row_id)))
    }

    fn swap_rows(&mut self, row_a: usize, row_b: usize, side: usize) -> Result<(), Error> {
        self.row_ids.swap(row_a, row_b);
        let split = row_b.checked_mul(side).ok_or(Error::DimensionMismatch)?;
        let (left, right) = self.data.split_at_mut(split);
        let slice_a = left
            .chunks_exact_mut(side)
            .nth(row_a)
            .ok_or(Error::DimensionMismatch)?;
        let slice_b = right.get_mut(..side).ok_or(Error::DimensionMismatch)?;
        slice_a.swap_with_slice(slice_b);
        Ok(())
    }

    fn emit_factors(
        &mut self,
        base_step: usize,
        zero_tol: f64,
        sink: DenseSink<'_>,
    ) -> Result<(), Error> {
        let DenseSink {
            raw_lower,
            raw_upper,
            pivots,
        } = sink;
        let side = self.row_ids.len();
        for p in 0..side {
            let next_idx = p.saturating_add(1);
            let step_raw = u32::try_from(base_step.saturating_add(p)).map_err(|_| {
                CapacityError::u32_overflow(TableKind::Columns, base_step.saturating_add(p))
            })?;
            let piv_row = *self.row_ids.get(p).ok_or(Error::DimensionMismatch)?;
            let piv_col = *self.col_ids.get(p).ok_or(Error::DimensionMismatch)?;
            let row_start = p.saturating_mul(side);
            let row_slice = self
                .data
                .get(row_start..row_start.saturating_add(side))
                .ok_or(Error::DimensionMismatch)?;
            let piv_val = *row_slice.get(p).ok_or(Error::DimensionMismatch)?;
            pivots.push(DensePivot {
                step: LuStep::new(step_raw),
                row: piv_row,
                col: piv_col,
                diag: piv_val,
            });

            self.emit_lower.clear();
            for (r, sub_row) in self.data.chunks_exact(side).enumerate().skip(next_idx) {
                let mult = *sub_row.get(p).ok_or(Error::DimensionMismatch)?;
                if mult != 0.0 {
                    let row_id = *self.row_ids.get(r).ok_or(Error::DimensionMismatch)?;
                    self.emit_lower.push((row_id, mult));
                }
            }
            raw_lower.push_line(&self.emit_lower)?;

            self.emit_upper.clear();
            let tail = row_slice.get(next_idx..).ok_or(Error::DimensionMismatch)?;
            for (c_off, &val) in tail.iter().enumerate() {
                if val.abs().total_cmp(&zero_tol).is_gt() {
                    let col_id = *self
                        .col_ids
                        .get(next_idx.saturating_add(c_off))
                        .ok_or(Error::DimensionMismatch)?;
                    self.emit_upper.push((col_id, val));
                }
            }
            raw_upper.push_line(&self.emit_upper)?;
        }
        Ok(())
    }
}
