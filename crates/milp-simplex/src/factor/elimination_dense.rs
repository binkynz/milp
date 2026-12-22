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
                if !self.finalize_row(step, jb, k, growth_cap, &mut growth_escalated, missing)? {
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
        let mut escalated = false;
        if target <= c {
            let (head, tail) = self.matrix.split_at_mut(col_base);
            let (u_head, c_tail) = tail.split_at_mut(target);
            let u_slice = u_head.get(from..target).ok_or(missing)?;
            let c_part = c_tail.get_mut(..k - target).ok_or(missing)?;
            for (p_off, &u_pc) in u_slice.iter().enumerate() {
                if u_pc == 0.0 {
                    continue;
                }
                let p_base = (from + p_off) * k;
                let l_part = head.get(p_base + target..p_base + k).ok_or(missing)?;
                for (dst, &l_val) in c_part.iter_mut().zip(l_part) {
                    if l_val != 0.0 {
                        let next = *dst - l_val * u_pc;
                        if !next.is_finite() {
                            return Ok(false);
                        }
                        if next.abs() > growth_cap {
                            escalated = true;
                        }
                        *dst = next;
                    }
                }
            }
        } else {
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
                            escalated = true;
                        }
                        *dst = next;
                    }
                }
            }
        }
        if escalated {
            *growth_escalated = true;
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
        let l_row = self.l_row.get_mut(..depth).ok_or(missing)?;
        let panel_cols = self.matrix.get(jb * k..step * k).ok_or(missing)?;
        for (slot, col) in l_row.iter_mut().zip(panel_cols.chunks_exact(k)) {
            *slot = *col.get(best_r).ok_or(missing)?;
        }

        let mut row_max = 0.0_f64;
        let done_tail = self.col_done.get(step..k).ok_or(missing)?;
        let trail_cols = self.matrix.get(step * k..k * k).ok_or(missing)?;
        for (&from, col) in done_tail.iter().zip(trail_cols.chunks_exact(k)) {
            let mut val = *col.get(best_r).ok_or(missing)?;
            if from < step && depth > 0 {
                let l_off = from.checked_sub(jb).ok_or(missing)?;
                let l_slice = l_row.get(l_off..depth).ok_or(missing)?;
                let u_slice = col.get(from..step).ok_or(missing)?;
                for (&l_val, &u_qc) in l_slice.iter().zip(u_slice) {
                    if l_val != 0.0 {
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
            let row_ids = self.row_ids.get(step..k).ok_or(missing)?;
            let mut best: Option<(f64, slot::Row, usize)> = None;
            let mut best_val = policy::LU_PIVOT_ABSOLUTE;
            for (offset, (&raw, &row_id)) in col_slice.iter().zip(row_ids).enumerate() {
                let abs_val = raw.abs();
                if !abs_val.is_finite() {
                    scanned = scanned.saturating_add(offset as u64 + 1);
                    return Ok((None, scanned));
                }
                if abs_val < best_val {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((_, best_row, _)) => abs_val > best_val || row_id < best_row,
                };
                if better {
                    best_val = abs_val;
                    best = Some((abs_val, row_id, step + offset));
                }
            }
            scanned = scanned.saturating_add(col_slice.len() as u64);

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
            let (lo, hi) = if step < best_r {
                (step, best_r)
            } else {
                (best_r, step)
            };
            if hi >= k {
                return Err(missing);
            }
            let cols = self.matrix.get_mut(jb * k..k * k).ok_or(missing)?;
            for col in cols.chunks_exact_mut(k) {
                col.swap(lo, hi);
            }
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
        jb: usize,
        k: usize,
        growth_cap: f64,
        growth_escalated: &mut bool,
        missing: session::InvariantError,
    ) -> Result<bool, session::InvariantError> {
        let depth = step - jb;
        if depth > 0 {
            let l_row = self.l_row.get_mut(..depth).ok_or(missing)?;
            let panel_cols = self.matrix.get(jb * k..step * k).ok_or(missing)?;
            for (slot, col) in l_row.iter_mut().zip(panel_cols.chunks_exact(k)) {
                *slot = *col.get(step).ok_or(missing)?;
            }
        }
        let l_row = self.l_row.get(..depth).ok_or(missing)?;
        let mut escalated = false;
        let done_tail = self.col_done.get(step + 1..k).ok_or(missing)?;
        let trail_cols = self.matrix.get_mut((step + 1) * k..k * k).ok_or(missing)?;
        for (&from, col) in done_tail.iter().zip(trail_cols.chunks_exact_mut(k)) {
            if from >= step {
                continue;
            }
            let mut val = *col.get(step).ok_or(missing)?;
            let l_off = from.checked_sub(jb).ok_or(missing)?;
            let l_slice = l_row.get(l_off..depth).ok_or(missing)?;
            let u_slice = col.get(from..step).ok_or(missing)?;
            for (&l_val, &u_qc) in l_slice.iter().zip(u_slice) {
                if l_val != 0.0 {
                    val -= l_val * u_qc;
                }
            }
            if !val.is_finite() {
                return Ok(false);
            }
            if val.abs() > growth_cap {
                escalated = true;
            }
            *col.get_mut(step).ok_or(missing)? = val;
        }
        if escalated {
            *growth_escalated = true;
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
        let cols = self.matrix.get((step + 1) * k..k * k).ok_or(missing)?;
        let positions = self.col_pos.get(step + 1..k).ok_or(missing)?;
        for (col, &col_pos) in cols.chunks_exact(k).zip(positions) {
            let val = *col.get(step).ok_or(missing)?;
            if val.abs() >= policy::ZERO {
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
        let col_tail = self
            .matrix
            .get_mut(base + step + 1..base + k)
            .ok_or(missing)?;
        let row_tail = self.row_ids.get(step + 1..k).ok_or(missing)?;
        for (slot, &row_id) in col_tail.iter_mut().zip(row_tail) {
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

        let mut escalated = false;
        let k2 = k * 2;
        let k3 = k * 3;
        let k4 = k * 4;
        for rb in (pb..k).step_by(PANEL_TILE) {
            let r_end = (rb + PANEL_TILE).min(k);
            let r_len = r_end - rb;
            for cb in (pb..k).step_by(PANEL_TILE) {
                let c_end = (cb + PANEL_TILE).min(k);
                let done_slice = self.col_done.get(cb..c_end).ok_or(missing)?;
                for (c_off, &from) in done_slice.iter().enumerate() {
                    if from != jb {
                        continue;
                    }
                    let c = cb + c_off;
                    let c_base = c * k;
                    let (head, tail) = self.matrix.split_at_mut(c_base);
                    let (u_head, dst_tail) = tail.split_at_mut(pb);
                    let dst_tile = dst_tail.get_mut(rb - pb..r_end - pb).ok_or(missing)?;
                    let u_col = u_head.get(jb..pb).ok_or(missing)?;

                    let mut u_chunks = u_col.chunks_exact(4);
                    let mut p_base = jb * k;
                    for u4 in &mut u_chunks {
                        let &[u0, u1, u2, u3] = u4 else {
                            return Err(missing);
                        };
                        let l0 = head.get(p_base + rb..p_base + rb + r_len).ok_or(missing)?;
                        let l1 = head
                            .get(p_base + k + rb..p_base + k + rb + r_len)
                            .ok_or(missing)?;
                        let l2 = head
                            .get(p_base + k2 + rb..p_base + k2 + rb + r_len)
                            .ok_or(missing)?;
                        let l3 = head
                            .get(p_base + k3 + rb..p_base + k3 + rb + r_len)
                            .ok_or(missing)?;
                        if let (Ok(dst_arr), Ok(a0_arr), Ok(a1_arr), Ok(a2_arr), Ok(a3_arr)) = (
                            <&mut [f64; PANEL_TILE]>::try_from(&mut *dst_tile),
                            <&[f64; PANEL_TILE]>::try_from(l0),
                            <&[f64; PANEL_TILE]>::try_from(l1),
                            <&[f64; PANEL_TILE]>::try_from(l2),
                            <&[f64; PANEL_TILE]>::try_from(l3),
                        ) {
                            for (dst, (((&a0, &a1), &a2), &a3)) in dst_arr.iter_mut().zip(
                                a0_arr
                                    .iter()
                                    .zip(a1_arr.iter())
                                    .zip(a2_arr.iter())
                                    .zip(a3_arr.iter()),
                            ) {
                                let mut next = *dst - a0 * u0;
                                next -= a1 * u1;
                                next -= a2 * u2;
                                next -= a3 * u3;
                                *dst = next;
                            }
                            let mut non_finite = false;
                            for &val in dst_arr.iter() {
                                non_finite |= !val.is_finite();
                                escalated |= val.abs() > growth_cap;
                            }
                            if non_finite {
                                return Ok(false);
                            }
                        } else {
                            for (dst, (((&a0, &a1), &a2), &a3)) in dst_tile
                                .iter_mut()
                                .zip(l0.iter().zip(l1.iter()).zip(l2.iter()).zip(l3.iter()))
                            {
                                let mut next = *dst - a0 * u0;
                                next -= a1 * u1;
                                next -= a2 * u2;
                                next -= a3 * u3;
                                *dst = next;
                            }
                            let mut non_finite = false;
                            for &val in dst_tile.iter() {
                                non_finite |= !val.is_finite();
                                escalated |= val.abs() > growth_cap;
                            }
                            if non_finite {
                                return Ok(false);
                            }
                        }
                        p_base += k4;
                    }
                    for &u_val in u_chunks.remainder() {
                        if u_val != 0.0 {
                            let l_slice =
                                head.get(p_base + rb..p_base + rb + r_len).ok_or(missing)?;
                            for (dst, &l_val) in dst_tile.iter_mut().zip(l_slice) {
                                *dst -= l_val * u_val;
                            }
                            let mut non_finite = false;
                            for &val in dst_tile.iter() {
                                non_finite |= !val.is_finite();
                                escalated |= val.abs() > growth_cap;
                            }
                            if non_finite {
                                return Ok(false);
                            }
                        }
                        p_base += k;
                    }
                }
            }
        }
        if escalated {
            *growth_escalated = true;
        }

        if let Some(done) = self.col_done.get_mut(pb..k) {
            done.fill(pb);
        }
        Ok(true)
    }
}
