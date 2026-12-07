//! Contiguous row-major dense trailing-block LU elimination workspace.
//!
//! # References
//!
//! - Harry M. Markowitz (1957). The elimination form of the inverse and its application to linear programming. Management Science 3(3):255-269.
//! - Qi Huangfu, J. A. Julian Hall (2018). Parallelizing the dual revised simplex method. Mathematical Programming Computation 10(1):119-142.

use crate::engine::{self, tolerance};
use crate::factor::{active, elimination, eta, upper};
use crate::index::Key as _;
use crate::slot;

// Reusable contiguous row-major trailing-block LU elimination workspace.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct DenseBump {
    matrix: Vec<f64>,
    row_ids: Vec<slot::Row>,
    col_pos: Vec<slot::Position>,
    pos_to_col: Vec<u32>,
}

impl DenseBump {
    pub(super) fn run(
        &mut self,
        threshold: f64,
        active: &mut active::Active,
        upper: &mut upper::Upper,
        lower: &mut eta::Etas,
        cancel: &mut elimination::Cancel<'_>,
    ) -> Result<(elimination::Completion, u64), engine::InvariantError> {
        let missing = engine::InvariantError {
            at: "dense_bump::run",
        };
        let k = active.remaining() as usize;
        if k == 0 {
            return Ok((elimination::Completion::Complete, 0));
        }
        let Some(k_sq) = k.checked_mul(k) else {
            return Err(missing);
        };

        self.row_ids.clear();
        self.row_ids.extend(active.live_rows());
        self.col_pos.clear();
        self.col_pos.extend(active.live_columns());
        if self.row_ids.len() != k || self.col_pos.len() != k {
            return Err(missing);
        }

        self.matrix.clear();
        self.matrix.resize(k_sq, 0.0);

        let max_slot = self.col_pos.iter().map(|pos| pos.slot()).max().unwrap_or(0);
        if self.pos_to_col.len() <= max_slot {
            self.pos_to_col.resize(max_slot.saturating_add(1), u32::MAX);
        }
        for (c_idx, &pos) in self.col_pos.iter().enumerate() {
            let slot = self.pos_to_col.get_mut(pos.slot()).ok_or(missing)?;
            *slot = u32::try_from(c_idx).map_err(|_| missing)?;
        }

        let load_res = self.load_from_active(k, active, missing);
        for &pos in &self.col_pos {
            if let Some(slot) = self.pos_to_col.get_mut(pos.slot()) {
                *slot = u32::MAX;
            }
        }
        load_res?;

        let mut scanned = 0_u64;
        for step in 0..k {
            if (step & 63) == 0 && cancel.poll() {
                return Ok((elimination::Completion::Cancelled, scanned));
            }
            let (found, step_scanned) = self.find_pivot(step, k, threshold, missing)?;
            scanned = scanned.saturating_add(step_scanned);
            let Some((best_r, best_c)) = found else {
                return Ok((elimination::Completion::Stuck, scanned));
            };

            self.swap_lines(step, best_r, best_c, k, missing)?;
            let piv_row_id = *self.row_ids.get(step).ok_or(missing)?;
            let piv_col_pos = *self.col_pos.get(step).ok_or(missing)?;
            let piv_val = *self.matrix.get(step * k + step).ok_or(missing)?;

            upper.pivot(piv_row_id, piv_col_pos, piv_val)?;
            self.emit_upper_row(step, k, piv_row_id, upper, missing)?;
            self.eliminate_step(step, k, piv_row_id, piv_val, lower, missing)?;
            active.retire_line(piv_row_id, piv_col_pos)?;
        }

        Ok((elimination::Completion::Complete, scanned))
    }

    fn load_from_active(
        &mut self,
        k: usize,
        active: &active::Active,
        missing: engine::InvariantError,
    ) -> Result<(), engine::InvariantError> {
        for (r_idx, &row_id) in self.row_ids.iter().enumerate() {
            let entries = active.row(row_id).ok_or(missing)?;
            let row_slice = self
                .matrix
                .get_mut(r_idx * k..r_idx * k + k)
                .ok_or(missing)?;

            for &(pos, value, _) in entries {
                if value.abs() < tolerance::ZERO {
                    continue;
                }
                let c_u32 = *self.pos_to_col.get(pos.slot()).ok_or(missing)?;
                let c_idx = usize::try_from(c_u32).map_err(|_| missing)?;
                *row_slice.get_mut(c_idx).ok_or(missing)? = value;
            }
        }
        Ok(())
    }

    // Partial pivoting on the leading nonzero column whose maximum also meets the rowwise
    // Markowitz threshold (`|piv| >= threshold * row_max`), falling back to the global maximum
    // entry in the remaining trailing block when no column passes immediately.
    fn find_pivot(
        &self,
        step: usize,
        k: usize,
        threshold: f64,
        missing: engine::InvariantError,
    ) -> Result<(Option<(usize, usize)>, u64), engine::InvariantError> {
        let mut scanned = 0_u64;
        let mut fallback: Option<(f64, slot::Row, slot::Position, usize, usize)> = None;
        for c in step..k {
            let mut best: Option<(f64, slot::Row, usize)> = None;
            for r in step..k {
                let abs_val = self.matrix.get(r * k + c).ok_or(missing)?.abs();
                scanned = scanned.saturating_add(1);
                if !abs_val.is_finite() || abs_val < tolerance::LU_PIVOT_ABSOLUTE {
                    continue;
                }
                let row_id = *self.row_ids.get(r).ok_or(missing)?;
                let better = match best {
                    None => true,
                    Some((b_abs, b_id, _)) => {
                        abs_val > b_abs || (abs_val == b_abs && row_id < b_id)
                    }
                };
                if better {
                    best = Some((abs_val, row_id, r));
                }
            }
            let Some((col_max, best_row_id, best_r)) = best else {
                continue;
            };
            let row_slice = self
                .matrix
                .get(best_r * k + step..best_r * k + k)
                .ok_or(missing)?;
            let mut row_max = col_max;
            let mut row_finite = true;
            for &v in row_slice {
                let a = v.abs();
                if !a.is_finite() {
                    row_finite = false;
                    break;
                }
                if a > row_max {
                    row_max = a;
                }
            }
            scanned = scanned.saturating_add((k - step) as u64);
            if !row_finite {
                return Ok((None, scanned));
            }
            if col_max >= threshold * row_max {
                return Ok((Some((best_r, c)), scanned));
            }
            let col_pos = *self.col_pos.get(c).ok_or(missing)?;
            let better_fb = match fallback {
                None => true,
                Some((f_abs, f_id, f_pos, _, _)) => {
                    col_max > f_abs || (col_max == f_abs && (best_row_id, col_pos) < (f_id, f_pos))
                }
            };
            if better_fb {
                fallback = Some((col_max, best_row_id, col_pos, best_r, c));
            }
        }
        Ok((fallback.map(|(_, _, _, r, c)| (r, c)), scanned))
    }

    fn swap_lines(
        &mut self,
        step: usize,
        best_r: usize,
        best_c: usize,
        k: usize,
        missing: engine::InvariantError,
    ) -> Result<(), engine::InvariantError> {
        if best_r != step {
            let (lo, hi) = if step < best_r {
                (step, best_r)
            } else {
                (best_r, step)
            };
            let (head, tail) = self.matrix.split_at_mut(hi * k);
            let slice_a = head.get_mut(lo * k + step..lo * k + k).ok_or(missing)?;
            let slice_b = tail.get_mut(step..k).ok_or(missing)?;
            slice_a.swap_with_slice(slice_b);

            let (r_head, r_tail) = self.row_ids.split_at_mut(hi);
            if let (Some(a), Some(b)) = (r_head.get_mut(lo), r_tail.first_mut()) {
                std::mem::swap(a, b);
            }
        }
        if best_c != step {
            let (lo, hi) = if step < best_c {
                (step, best_c)
            } else {
                (best_c, step)
            };
            for row in self
                .matrix
                .get_mut(step * k..k * k)
                .ok_or(missing)?
                .chunks_exact_mut(k)
            {
                let (left, right) = row.split_at_mut(hi);
                if let (Some(a), Some(b)) = (left.get_mut(lo), right.first_mut()) {
                    std::mem::swap(a, b);
                }
            }
            let (p_head, p_tail) = self.col_pos.split_at_mut(hi);
            if let (Some(a), Some(b)) = (p_head.get_mut(lo), p_tail.first_mut()) {
                std::mem::swap(a, b);
            }
        }
        Ok(())
    }

    fn emit_upper_row(
        &self,
        step: usize,
        k: usize,
        piv_row_id: slot::Row,
        upper: &mut upper::Upper,
        missing: engine::InvariantError,
    ) -> Result<(), engine::InvariantError> {
        let piv_slice = self
            .matrix
            .get(step * k + step + 1..step * k + k)
            .ok_or(missing)?;
        let pos_tail = self.col_pos.get(step + 1..k).ok_or(missing)?;

        for (&val, &col_pos) in piv_slice.iter().zip(pos_tail) {
            if val.abs() >= tolerance::ZERO {
                upper.push(piv_row_id, col_pos, val)?;
            }
        }
        Ok(())
    }

    fn eliminate_step(
        &mut self,
        step: usize,
        k: usize,
        piv_row_id: slot::Row,
        piv_val: f64,
        lower: &mut eta::Etas,
        missing: engine::InvariantError,
    ) -> Result<(), engine::InvariantError> {
        let tail_start = (step + 1) * k;
        let (piv_block, rest_rows) = self.matrix.split_at_mut(tail_start);
        let piv_tail = piv_block
            .get(step * k + step + 1..step * k + k)
            .ok_or(missing)?;

        let mut r0: Option<(&mut [f64], f64)> = None;
        let mut r1: Option<(&mut [f64], f64)> = None;
        let mut r2: Option<(&mut [f64], f64)> = None;

        for (offset, dst_row) in rest_rows.chunks_exact_mut(k).enumerate() {
            let r = step + 1 + offset;
            let entry_slot = dst_row.get_mut(step).ok_or(missing)?;
            let entry = *entry_slot;
            *entry_slot = 0.0;
            if entry.abs() < tolerance::ZERO {
                continue;
            }

            let mult = entry / piv_val;
            let row_id = *self.row_ids.get(r).ok_or(missing)?;
            lower.push(row_id, mult);

            let dst_tail = dst_row.get_mut(step + 1..k).ok_or(missing)?;
            if r0.is_none() {
                r0 = Some((dst_tail, mult));
            } else if r1.is_none() {
                r1 = Some((dst_tail, mult));
            } else if r2.is_none() {
                r2 = Some((dst_tail, mult));
            } else if let (Some(a), Some(b), Some(c)) = (r0.take(), r1.take(), r2.take()) {
                eliminate_block_4(piv_tail, a, b, c, (dst_tail, mult));
            }
        }
        if let Some(a) = r0.take() {
            if let Some(b) = r1.take() {
                if let Some(c) = r2.take() {
                    eliminate_block_3(piv_tail, a, b, c);
                } else {
                    eliminate_block_2(piv_tail, a, b);
                }
            } else {
                eliminate_block_1(piv_tail, a);
            }
        }
        lower.finish(piv_row_id)
    }
}

#[inline]
fn eliminate_block_4(
    piv_tail: &[f64],
    (d0, m0): (&mut [f64], f64),
    (d1, m1): (&mut [f64], f64),
    (d2, m2): (&mut [f64], f64),
    (d3, m3): (&mut [f64], f64),
) {
    for ((((v0, v1), v2), v3), &p) in d0
        .iter_mut()
        .zip(d1.iter_mut())
        .zip(d2.iter_mut())
        .zip(d3.iter_mut())
        .zip(piv_tail)
    {
        *v0 -= m0 * p;
        *v1 -= m1 * p;
        *v2 -= m2 * p;
        *v3 -= m3 * p;
    }
}

#[inline]
fn eliminate_block_3(
    piv_tail: &[f64],
    (d0, m0): (&mut [f64], f64),
    (d1, m1): (&mut [f64], f64),
    (d2, m2): (&mut [f64], f64),
) {
    for (((v0, v1), v2), &p) in d0
        .iter_mut()
        .zip(d1.iter_mut())
        .zip(d2.iter_mut())
        .zip(piv_tail)
    {
        *v0 -= m0 * p;
        *v1 -= m1 * p;
        *v2 -= m2 * p;
    }
}

#[inline]
fn eliminate_block_2(piv_tail: &[f64], (d0, m0): (&mut [f64], f64), (d1, m1): (&mut [f64], f64)) {
    for ((v0, v1), &p) in d0.iter_mut().zip(d1.iter_mut()).zip(piv_tail) {
        *v0 -= m0 * p;
        *v1 -= m1 * p;
    }
}

#[inline]
fn eliminate_block_1(piv_tail: &[f64], (d0, m0): (&mut [f64], f64)) {
    for (v0, &p) in d0.iter_mut().zip(piv_tail) {
        *v0 -= m0 * p;
    }
}
