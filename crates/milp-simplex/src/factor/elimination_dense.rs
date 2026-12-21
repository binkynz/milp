//! Contiguous column-major cache-tiled dense trailing-block LU elimination workspace.
//!
//! # References
//!
//! - Harry M. Markowitz (1957). The elimination form of the inverse and its application to
//!   linear programming. Management Science 3(3):255-269.
//! - Qi Huangfu, J. A. Julian Hall (2018). Parallelizing the dual revised simplex method.
//!   Mathematical Programming Computation 10(1):119-142.

use milp_core::index::Key as _;

use crate::factor::{active, elimination, eta, upper};
use crate::{policy, session, slot};

// Cache tile edge matching dense-bump tile cap for L1-resident blocked panel updates.
const PANEL_TILE: usize = 16;

// Reusable contiguous column-major trailing-block LU elimination workspace.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct DenseBump {
    // Column-major (`col * k + row`) trailing matrix storage for unit-stride column updates.
    matrix: Vec<f64>,
    row_ids: Vec<slot::Row>,
    col_pos: Vec<slot::Position>,
    pos_to_col: Vec<u32>,
    col_done: Vec<usize>,
    l_row: [f64; PANEL_TILE],
}

#[derive(Clone, Copy)]
struct PanelBounds {
    jb: usize,
    pb: usize,
    k: usize,
}

impl DenseBump {
    pub(super) fn run(
        &mut self,
        threshold: f64,
        active: &mut active::Active,
        upper: &mut upper::Upper,
        lower: &mut eta::Etas,
        cancel: &mut elimination::Cancel<'_>,
    ) -> Result<(elimination::Completion, u64), session::InvariantError> {
        let missing = session::InvariantError {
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
        self.col_done.clear();
        self.col_done.resize(k, 0);

        let max_slot = self.col_pos.iter().map(|pos| pos.slot()).max().unwrap_or(0);
        if self.pos_to_col.len() <= max_slot {
            self.pos_to_col.resize(max_slot.saturating_add(1), u32::MAX);
        }
        for (c_idx, &pos) in self.col_pos.iter().enumerate() {
            let slot = self.pos_to_col.get_mut(pos.slot()).ok_or(missing)?;
            *slot = u32::try_from(c_idx).map_err(|_| missing)?;
        }

        let mut scanned = u64::try_from(k_sq)
            .unwrap_or(u64::MAX)
            .saturating_add(active.nonzeros());
        let load_res = self.load_from_active(k, active, missing);
        for &pos in &self.col_pos {
            if let Some(slot) = self.pos_to_col.get_mut(pos.slot()) {
                *slot = u32::MAX;
            }
        }
        let initial_max = load_res?;
        if initial_max < policy::LU_PIVOT_ABSOLUTE {
            return Ok((elimination::Completion::Stuck, scanned));
        }

        let growth_cap = initial_max * policy::DENSE_BUMP_GROWTH;
        let mut growth_escalated = false;

        for jb in (0..k).step_by(PANEL_TILE) {
            let pb = (jb + PANEL_TILE).min(k);
            let bounds = PanelBounds { jb, pb, k };
            if let Some(done) = self.col_done.get_mut(jb..k) {
                done.fill(jb);
            }

            for step in jb..pb {
                if (step & 63) == 0 && cancel.poll() {
                    return Ok((elimination::Completion::Cancelled, scanned));
                }
                let eff_threshold = if growth_escalated { 1.0 } else { threshold };
                let (found, step_scanned) = self.find_pivot(
                    step,
                    bounds,
                    (eff_threshold, growth_cap),
                    growth_escalated,
                    &mut growth_escalated,
                    missing,
                )?;
                scanned = scanned.saturating_add(step_scanned);
                let Some((best_r, best_c)) = found else {
                    return Ok((elimination::Completion::Stuck, scanned));
                };

                self.swap_lines(step, best_r, best_c, bounds, missing)?;
                if !self.finalize_row(step, k, growth_cap, &mut growth_escalated, missing)? {
                    return Ok((elimination::Completion::Stuck, scanned));
                }

                let piv_row_id = *self.row_ids.get(step).ok_or(missing)?;
                let piv_col_pos = *self.col_pos.get(step).ok_or(missing)?;
                let piv_val = *self.matrix.get(step * k + step).ok_or(missing)?;
                if !piv_val.is_finite() || piv_val.abs() < policy::LU_PIVOT_ABSOLUTE {
                    return Ok((elimination::Completion::Stuck, scanned));
                }

                upper.pivot(piv_row_id, piv_col_pos, piv_val)?;
                self.emit_upper_row(step, k, piv_row_id, upper, missing)?;
                if !self.eliminate_col(step, k, piv_row_id, piv_val, lower, missing)? {
                    return Ok((elimination::Completion::Stuck, scanned));
                }
                scanned = scanned.saturating_add((k - step) as u64);
                active.retire_line(piv_row_id, piv_col_pos)?;
            }

            if pb < k {
                if !self.apply_trailing_schur(bounds, growth_cap, &mut growth_escalated, missing)? {
                    return Ok((elimination::Completion::Stuck, scanned));
                }
                let panel_w = (pb - jb) as u64;
                let rem = (k - pb) as u64;
                scanned = scanned.saturating_add(rem.saturating_mul(rem).saturating_mul(panel_w));
            }
        }

        Ok((elimination::Completion::Complete, scanned))
    }

    fn load_from_active(
        &mut self,
        k: usize,
        active: &active::Active,
        missing: session::InvariantError,
    ) -> Result<f64, session::InvariantError> {
        let mut initial_max = 0.0_f64;
        for (r_idx, &row_id) in self.row_ids.iter().enumerate() {
            let entries = active.row(row_id).ok_or(missing)?;
            for &(pos, value, _) in entries {
                let abs = value.abs();
                if abs < policy::ZERO {
                    continue;
                }
                if abs > initial_max {
                    initial_max = abs;
                }
                let c_u32 = *self.pos_to_col.get(pos.slot()).ok_or(missing)?;
                let c_idx = usize::try_from(c_u32).map_err(|_| missing)?;
                *self.matrix.get_mut(c_idx * k + r_idx).ok_or(missing)? = value;
            }
        }
        Ok(initial_max)
    }

    // Applies deferred panel steps `[col_done[c]..target)` lazily to column `c` (`rows target..k`).
    // Returns `false` if non-finite arithmetic occurs.
    fn update_col(
        &mut self,
        c: usize,
        target: usize,
        k: usize,
        growth_cap: f64,
        growth_escalated: &mut bool,
        missing: session::InvariantError,
    ) -> Result<bool, session::InvariantError> {
        let from = *self.col_done.get(c).ok_or(missing)?;
        if from >= target {
            return Ok(true);
        }

        let col_base = c * k;
        for p in from..target {
            let u_pc = *self.matrix.get(col_base + p).ok_or(missing)?;
            if u_pc == 0.0 {
                continue;
            }
            let p_base = p * k;
            let (l_part, c_part) = if p < c {
                let (head, tail) = self.matrix.split_at_mut(col_base);
                (
                    head.get(p_base + target..p_base + k).ok_or(missing)?,
                    tail.get_mut(target..k).ok_or(missing)?,
                )
            } else {
                let (head, tail) = self.matrix.split_at_mut(p_base);
                (
                    tail.get(target..k).ok_or(missing)?,
                    head.get_mut(col_base + target..col_base + k)
                        .ok_or(missing)?,
                )
            };
            for (dst, &l_val) in c_part.iter_mut().zip(l_part) {
                if l_val != 0.0 {
                    let next = *dst - l_val * u_pc;
                    if !next.is_finite() {
                        return Ok(false);
                    }
                    if next.abs() > growth_cap {
                        *growth_escalated = true;
                    }
                    *dst = next;
                }
            }
        }
        *self.col_done.get_mut(c).ok_or(missing)? = target;
        Ok(true)
    }

    // Evaluates `row_max` on `best_r` across columns `step..k` without mutating un-updated columns.
    fn row_max_at_step(
        &mut self,
        best_r: usize,
        step: usize,
        jb: usize,
        k: usize,
        missing: session::InvariantError,
    ) -> Result<Option<f64>, session::InvariantError> {
        let depth = step - jb;
        for (q_idx, q) in (jb..step).enumerate() {
            let l_val = *self.matrix.get(q * k + best_r).ok_or(missing)?;
            if let Some(slot) = self.l_row.get_mut(q_idx) {
                *slot = l_val;
            }
        }

        let mut row_max = 0.0_f64;
        for c in step..k {
            let from = *self.col_done.get(c).ok_or(missing)?;
            let col_base = c * k;
            let mut val = *self.matrix.get(col_base + best_r).ok_or(missing)?;
            if from < step && depth > 0 {
                for q in from..step {
                    let l_val = *self.l_row.get(q - jb).ok_or(missing)?;
                    if l_val != 0.0 {
                        let u_qc = *self.matrix.get(col_base + q).ok_or(missing)?;
                        val -= l_val * u_qc;
                    }
                }
            }
            let a = val.abs();
            if !a.is_finite() {
                return Ok(None);
            }
            if a > row_max {
                row_max = a;
            }
        }
        Ok(Some(row_max))
    }

    // Partial/rook pivoting on the leading column whose maximum meets the rowwise threshold,
    // falling back to complete global-maximum pivoting when threshold or growth escalation
    // requires.
    fn find_pivot(
        &mut self,
        step: usize,
        bounds: PanelBounds,
        (threshold, growth_cap): (f64, f64),
        complete_scan: bool,
        growth_escalated: &mut bool,
        missing: session::InvariantError,
    ) -> Result<(Option<(usize, usize)>, u64), session::InvariantError> {
        let k = bounds.k;
        let jb = bounds.jb;
        let mut scanned = 0_u64;
        let mut fallback: Option<(f64, slot::Row, slot::Position, usize, usize)> = None;

        for c in step..k {
            if !self.update_col(c, step, k, growth_cap, growth_escalated, missing)? {
                return Ok((None, scanned));
            }
            let col_slice = self.matrix.get(c * k + step..c * k + k).ok_or(missing)?;
            let mut best: Option<(f64, slot::Row, usize)> = None;
            for (offset, &raw) in col_slice.iter().enumerate() {
                let r = step + offset;
                let abs_val = raw.abs();
                scanned = scanned.saturating_add(1);
                if !abs_val.is_finite() {
                    return Ok((None, scanned));
                }
                if abs_val < policy::LU_PIVOT_ABSOLUTE {
                    continue;
                }
                let row_id = *self.row_ids.get(r).ok_or(missing)?;
                let better = match best {
                    None => true,
                    Some((best_val, best_row, _)) => {
                        abs_val > best_val || (abs_val == best_val && row_id < best_row)
                    }
                };
                if better {
                    best = Some((abs_val, row_id, r));
                }
            }

            let Some((col_max, best_row_id, best_r)) = best else {
                continue;
            };

            if !complete_scan {
                let Some(row_max) = self.row_max_at_step(best_r, step, jb, k, missing)? else {
                    return Ok((None, scanned));
                };
                scanned = scanned.saturating_add((k - step) as u64);
                let row_max = row_max.max(col_max);
                if col_max >= threshold * row_max {
                    return Ok((Some((best_r, c)), scanned));
                }
            }

            let col_pos = *self.col_pos.get(c).ok_or(missing)?;
            let better_fb = match fallback {
                None => true,
                Some((fb_val, fb_row, fb_col, _, _)) => {
                    col_max > fb_val
                        || (col_max == fb_val
                            && (best_row_id < fb_row
                                || (best_row_id == fb_row && col_pos < fb_col)))
                }
            };
            if better_fb {
                fallback = Some((col_max, best_row_id, col_pos, best_r, c));
            }
        }

        if let Some((_, _, _, best_r, best_c)) = fallback {
            return Ok((Some((best_r, best_c)), scanned));
        }

        Ok((None, scanned))
    }

    fn swap_lines(
        &mut self,
        step: usize,
        best_r: usize,
        best_c: usize,
        bounds: PanelBounds,
        missing: session::InvariantError,
    ) -> Result<(), session::InvariantError> {
        let k = bounds.k;
        let jb = bounds.jb;
        if best_r != step {
            for c in jb..k {
                let base = c * k;
                let (lo, hi) = if step < best_r {
                    (step, best_r)
                } else {
                    (best_r, step)
                };
                let (head, tail) = self.matrix.split_at_mut(base + hi);
                if let (Some(a), Some(b)) = (head.get_mut(base + lo), tail.first_mut()) {
                    std::mem::swap(a, b);
                } else {
                    return Err(missing);
                }
            }
            let (lo, hi) = if step < best_r {
                (step, best_r)
            } else {
                (best_r, step)
            };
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
            let (head, tail) = self.matrix.split_at_mut(hi * k);
            let slice_a = head.get_mut(lo * k + jb..lo * k + k).ok_or(missing)?;
            let slice_b = tail.get_mut(jb..k).ok_or(missing)?;
            slice_a.swap_with_slice(slice_b);

            let (p_head, p_tail) = self.col_pos.split_at_mut(hi);
            if let (Some(a), Some(b)) = (p_head.get_mut(lo), p_tail.first_mut()) {
                std::mem::swap(a, b);
            }
            let (d_head, d_tail) = self.col_done.split_at_mut(hi);
            if let (Some(a), Some(b)) = (d_head.get_mut(lo), d_tail.first_mut()) {
                std::mem::swap(a, b);
            }
        }
        Ok(())
    }

    // Brings `U[step, step+1..k]` up to step `step` across columns with deferred updates.
    fn finalize_row(
        &mut self,
        step: usize,
        k: usize,
        growth_cap: f64,
        growth_escalated: &mut bool,
        missing: session::InvariantError,
    ) -> Result<bool, session::InvariantError> {
        for c in step + 1..k {
            let from = *self.col_done.get(c).ok_or(missing)?;
            if from >= step {
                continue;
            }
            let col_base = c * k;
            let mut val = *self.matrix.get(col_base + step).ok_or(missing)?;
            for q in from..step {
                let l_val = *self.matrix.get(q * k + step).ok_or(missing)?;
                if l_val != 0.0 {
                    let u_qc = *self.matrix.get(col_base + q).ok_or(missing)?;
                    val -= l_val * u_qc;
                }
            }
            if !val.is_finite() {
                return Ok(false);
            }
            if val.abs() > growth_cap {
                *growth_escalated = true;
            }
            *self.matrix.get_mut(col_base + step).ok_or(missing)? = val;
        }
        Ok(true)
    }

    fn emit_upper_row(
        &self,
        step: usize,
        k: usize,
        piv_row_id: slot::Row,
        upper: &mut upper::Upper,
        missing: session::InvariantError,
    ) -> Result<(), session::InvariantError> {
        for c in step + 1..k {
            let val = *self.matrix.get(c * k + step).ok_or(missing)?;
            if val.abs() >= policy::ZERO {
                let col_pos = *self.col_pos.get(c).ok_or(missing)?;
                upper.push(piv_row_id, col_pos, val)?;
            }
        }
        Ok(())
    }

    fn eliminate_col(
        &mut self,
        step: usize,
        k: usize,
        piv_row_id: slot::Row,
        piv_val: f64,
        lower: &mut eta::Etas,
        missing: session::InvariantError,
    ) -> Result<bool, session::InvariantError> {
        let base = step * k;
        for r in step + 1..k {
            let slot = self.matrix.get_mut(base + r).ok_or(missing)?;
            let entry = *slot;
            if entry.abs() < policy::ZERO {
                *slot = 0.0;
                continue;
            }
            let mult = entry / piv_val;
            if !mult.is_finite() {
                return Ok(false);
            }
            *slot = mult;
            let row_id = *self.row_ids.get(r).ok_or(missing)?;
            lower.push(row_id, mult);
        }
        lower.finish(piv_row_id)?;
        Ok(true)
    }

    // Applies `A[pb..k, pb..k] -= L[pb..k, jb..pb] * U[jb..pb, pb..k]` in `16x16` L1 tiles.
    fn apply_trailing_schur(
        &mut self,
        bounds: PanelBounds,
        growth_cap: f64,
        growth_escalated: &mut bool,
        missing: session::InvariantError,
    ) -> Result<bool, session::InvariantError> {
        let PanelBounds { jb, pb, k } = bounds;
        for c in pb..k {
            let from = *self.col_done.get(c).ok_or(missing)?;
            if from > jb
                && from < pb
                && !self.update_col(c, pb, k, growth_cap, growth_escalated, missing)?
            {
                return Ok(false);
            }
        }

        for rb in (pb..k).step_by(PANEL_TILE) {
            let r_end = (rb + PANEL_TILE).min(k);
            for cb in (pb..k).step_by(PANEL_TILE) {
                let c_end = (cb + PANEL_TILE).min(k);
                for c in cb..c_end {
                    let from = *self.col_done.get(c).ok_or(missing)?;
                    if from != jb {
                        continue;
                    }
                    let c_base = c * k;
                    let (head, tail) = self.matrix.split_at_mut(c_base);
                    let (u_head, dst_tail) = tail.split_at_mut(pb);
                    let dst_tile = dst_tail.get_mut(rb - pb..r_end - pb).ok_or(missing)?;
                    let u_col = u_head.get(jb..pb).ok_or(missing)?;

                    let mut p_off = 0_usize;
                    while p_off + 4 <= u_col.len() {
                        let u0 = *u_col.get(p_off).ok_or(missing)?;
                        let u1 = *u_col.get(p_off + 1).ok_or(missing)?;
                        let u2 = *u_col.get(p_off + 2).ok_or(missing)?;
                        let u3 = *u_col.get(p_off + 3).ok_or(missing)?;
                        let p0 = (jb + p_off) * k;
                        let p1 = (jb + p_off + 1) * k;
                        let p2 = (jb + p_off + 2) * k;
                        let p3 = (jb + p_off + 3) * k;
                        let l0 = head.get(p0 + rb..p0 + r_end).ok_or(missing)?;
                        let l1 = head.get(p1 + rb..p1 + r_end).ok_or(missing)?;
                        let l2 = head.get(p2 + rb..p2 + r_end).ok_or(missing)?;
                        let l3 = head.get(p3 + rb..p3 + r_end).ok_or(missing)?;
                        for (dst, (((&a0, &a1), &a2), &a3)) in dst_tile
                            .iter_mut()
                            .zip(l0.iter().zip(l1.iter()).zip(l2.iter()).zip(l3.iter()))
                        {
                            let mut next = *dst - a0 * u0;
                            next -= a1 * u1;
                            next -= a2 * u2;
                            next -= a3 * u3;
                            if !next.is_finite() {
                                return Ok(false);
                            }
                            if next.abs() > growth_cap {
                                *growth_escalated = true;
                            }
                            *dst = next;
                        }
                        p_off += 4;
                    }
                    for rel_p in p_off..u_col.len() {
                        let u_val = *u_col.get(rel_p).ok_or(missing)?;
                        if u_val == 0.0 {
                            continue;
                        }
                        let p_base = (jb + rel_p) * k;
                        let l_slice = head.get(p_base + rb..p_base + r_end).ok_or(missing)?;
                        for (dst, &l_val) in dst_tile.iter_mut().zip(l_slice) {
                            let next = *dst - l_val * u_val;
                            if !next.is_finite() {
                                return Ok(false);
                            }
                            if next.abs() > growth_cap {
                                *growth_escalated = true;
                            }
                            *dst = next;
                        }
                    }
                }
            }
        }

        if let Some(done) = self.col_done.get_mut(pb..k) {
            done.fill(pb);
        }
        Ok(true)
    }
}
