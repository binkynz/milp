//! Blocked panel updates and tiled trailing Schur complement for [`super::DenseBump`].

use crate::session;

type LTileGroup<'a> = [&'a [f64; super::PANEL_TILE]; 4];

impl super::DenseBump {
    // Applies deferred panel steps `[col_done[c]..target)` lazily to column `c` (`rows target..k`).
    // Returns `false` if non-finite arithmetic occurs.
    pub(super) fn update_col(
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
    pub(super) fn row_max_at_step(
        &mut self,
        best_r: usize,
        step: usize,
        jb: usize,
        k: usize,
        missing: session::InvariantError,
    ) -> Result<Option<f64>, session::InvariantError> {
        let depth = step - jb;
        if depth > 0 {
            let l_row = self.l_row.get_mut(..depth).ok_or(missing)?;
            let panel_cols = self.matrix.get(jb * k..step * k).ok_or(missing)?;
            for (slot, col) in l_row.iter_mut().zip(panel_cols.chunks_exact(k)) {
                *slot = *col.get(best_r).ok_or(missing)?;
            }
        }

        let mut row_max = 0.0_f64;
        let done_tail = self.col_done.get(step..k).ok_or(missing)?;
        let trail_cols = self.matrix.get(step * k..k * k).ok_or(missing)?;
        if depth == 0 {
            for col in trail_cols.chunks_exact(k) {
                let a = col.get(best_r).ok_or(missing)?.abs();
                if !a.is_finite() {
                    return Ok(None);
                }
                if a > row_max {
                    row_max = a;
                }
            }
            return Ok(Some(row_max));
        }

        let l_row = self.l_row.get(..depth).ok_or(missing)?;
        let mut l_nz = [(0_usize, 0.0_f64); super::PANEL_TILE];
        let mut l_nz_len = 0_usize;
        for (off, &l_val) in l_row.iter().enumerate() {
            if l_val != 0.0 {
                if let Some(slot) = l_nz.get_mut(l_nz_len) {
                    *slot = (off, l_val);
                }
                l_nz_len += 1;
            }
        }
        let l_nz = l_nz.get(..l_nz_len).ok_or(missing)?;
        for (&from, col) in done_tail.iter().zip(trail_cols.chunks_exact(k)) {
            let mut val = *col.get(best_r).ok_or(missing)?;
            if from < step {
                let l_off = from.checked_sub(jb).ok_or(missing)?;
                let u_slice = col.get(jb..step).ok_or(missing)?;
                for &(off, l_val) in l_nz {
                    if off >= l_off
                        && let Some(&u_qc) = u_slice.get(off)
                    {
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

    // Brings `U[step, step+1..k]` up to step `step` across columns with deferred updates.
    pub(super) fn finalize_row(
        &mut self,
        step: usize,
        jb: usize,
        k: usize,
        growth_cap: f64,
        growth_escalated: &mut bool,
        missing: session::InvariantError,
    ) -> Result<bool, session::InvariantError> {
        let depth = step - jb;
        if depth == 0 {
            return Ok(true);
        }
        let l_row = self.l_row.get_mut(..depth).ok_or(missing)?;
        let panel_cols = self.matrix.get(jb * k..step * k).ok_or(missing)?;
        for (slot, col) in l_row.iter_mut().zip(panel_cols.chunks_exact(k)) {
            *slot = *col.get(step).ok_or(missing)?;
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

    // Applies `A[pb..k, pb..k] -= L[pb..k, jb..pb] * U[jb..pb, pb..k]` in `16x16` L1 tiles.
    pub(super) fn apply_trailing_schur(
        &mut self,
        bounds: super::PanelBounds,
        growth_cap: f64,
        growth_escalated: &mut bool,
        missing: session::InvariantError,
    ) -> Result<bool, session::InvariantError> {
        let super::PanelBounds { jb, pb, k } = bounds;
        for c in pb..k {
            let from = *self.col_done.get(c).ok_or(missing)?;
            if from > jb
                && from < pb
                && !self.update_col(c, pb, k, growth_cap, growth_escalated, missing)?
            {
                return Ok(false);
            }
        }

        let (l_all, trailing) = self.matrix.split_at_mut(pb * k);
        let l_panel = l_all.get(jb * k..pb * k).ok_or(missing)?;
        let done_tail = self.col_done.get(pb..k).ok_or(missing)?;
        let panel_w = pb - jb;
        let full_groups = panel_w / 4;
        let mut escalated = false;

        for rb in (pb..k).step_by(super::PANEL_TILE) {
            let r_end = (rb + super::PANEL_TILE).min(k);
            let r_len = r_end - rb;

            if panel_w == super::PANEL_TILE && r_len == super::PANEL_TILE {
                let Some(l_groups) = extract_full_l_tile(l_panel, k, rb) else {
                    return Err(missing);
                };
                for (&from, col) in done_tail.iter().zip(trailing.chunks_exact_mut(k)) {
                    if from != jb {
                        continue;
                    }
                    let (u_head, dst_tail) = col.split_at_mut(pb);
                    let u_col = u_head.get(jb..pb).ok_or(missing)?;
                    let Ok(u_arr) = <&[f64; super::PANEL_TILE]>::try_from(u_col) else {
                        return Err(missing);
                    };
                    let dst_slice = dst_tail.get_mut(rb - pb..r_end - pb).ok_or(missing)?;
                    let Ok(dst_arr) = <&mut [f64; super::PANEL_TILE]>::try_from(dst_slice) else {
                        return Err(missing);
                    };
                    if !apply_full_tile_col(dst_arr, u_arr, &l_groups, growth_cap, &mut escalated) {
                        return Ok(false);
                    }
                }
                continue;
            }

            for (&from, col) in done_tail.iter().zip(trailing.chunks_exact_mut(k)) {
                if from != jb {
                    continue;
                }
                let (u_head, dst_tail) = col.split_at_mut(pb);
                let dst_tile = dst_tail.get_mut(rb - pb..r_end - pb).ok_or(missing)?;
                let u_col = u_head.get(jb..pb).ok_or(missing)?;
                let mut u_chunks = u_col.chunks_exact(4);
                let mut l_cols = l_panel.chunks_exact(k);
                for _ in 0..full_groups {
                    let Some(&[u0, u1, u2, u3]) = u_chunks.next() else {
                        return Err(missing);
                    };
                    let l0 = l_cols
                        .next()
                        .and_then(|c| c.get(rb..r_end))
                        .ok_or(missing)?;
                    let l1 = l_cols
                        .next()
                        .and_then(|c| c.get(rb..r_end))
                        .ok_or(missing)?;
                    let l2 = l_cols
                        .next()
                        .and_then(|c| c.get(rb..r_end))
                        .ok_or(missing)?;
                    let l3 = l_cols
                        .next()
                        .and_then(|c| c.get(rb..r_end))
                        .ok_or(missing)?;
                    if u0 == 0.0 && u1 == 0.0 && u2 == 0.0 && u3 == 0.0 {
                        continue;
                    }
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
                for &u_val in u_chunks.remainder() {
                    let l_col = l_cols
                        .next()
                        .and_then(|c| c.get(rb..r_end))
                        .ok_or(missing)?;
                    if u_val != 0.0 {
                        for (dst, &l_val) in dst_tile.iter_mut().zip(l_col) {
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

#[inline]
fn extract_full_l_tile(l_panel: &[f64], k: usize, rb: usize) -> Option<[LTileGroup<'_>; 4]> {
    let mut cols = l_panel.chunks_exact(k);
    let mut next_arr = || -> Option<&[f64; super::PANEL_TILE]> {
        let slice = cols.next()?.get(rb..rb + super::PANEL_TILE)?;
        <&[f64; super::PANEL_TILE]>::try_from(slice).ok()
    };
    Some([
        [next_arr()?, next_arr()?, next_arr()?, next_arr()?],
        [next_arr()?, next_arr()?, next_arr()?, next_arr()?],
        [next_arr()?, next_arr()?, next_arr()?, next_arr()?],
        [next_arr()?, next_arr()?, next_arr()?, next_arr()?],
    ])
}

#[inline]
fn apply_full_tile_col(
    dst_arr: &mut [f64; super::PANEL_TILE],
    u_arr: &[f64; super::PANEL_TILE],
    l_groups: &[LTileGroup<'_>; 4],
    growth_cap: f64,
    escalated: &mut bool,
) -> bool {
    let (u_chunks, _) = u_arr.as_chunks::<4>();
    for (&[u0, u1, u2, u3], &[a0_arr, a1_arr, a2_arr, a3_arr]) in u_chunks.iter().zip(l_groups) {
        if u0 == 0.0 && u1 == 0.0 && u2 == 0.0 && u3 == 0.0 {
            continue;
        }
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
            *escalated |= val.abs() > growth_cap;
        }
        if non_finite {
            return false;
        }
    }
    true
}
