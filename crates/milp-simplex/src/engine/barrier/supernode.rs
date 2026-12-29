//! Fundamental supernode detection (Ng & Peyton 1993) and blocked left-looking panel `LDL^T`
//! kernels in pure safe Rust.

use milp_core::util::{f64_max, f64_min, usize_to_u64};

use crate::engine::types::Error;

/// Static fundamental-supernode layout and column-major panel offsets derived from CSC `L`.
#[derive(Clone, Debug)]
pub(super) struct SupernodePattern {
    /// Column ranges: supernode `s` owns permuted columns `sup_ptr[s]..sup_ptr[s + 1]`.
    pub(super) sup_ptr: Vec<usize>,
    /// Mapping from permuted column `j` to its owning supernode `s`.
    pub(super) col_to_sup: Vec<usize>,
    /// Off-diagonal row-list offsets into `sup_rows` (length `n_sup + 1`).
    pub(super) sup_row_ptr: Vec<usize>,
    /// Strictly sorted off-diagonal row indices `i >= sup_ptr[s + 1]` for each supernode `s`.
    pub(super) sup_rows: Vec<usize>,
    /// Flat offset of supernode `s`'s column-major panel inside numeric `l_val` (length `n_sup + 1`).
    pub(super) panel_ptr: Vec<usize>,
    /// Maximum panel leading dimension `w_s + h_s` across all supernodes.
    pub(super) max_ld: usize,
    /// Maximum supernode width `w_s` across all supernodes.
    pub(super) max_width: usize,
    /// Maximum off-diagonal row count `h_s` across all supernodes.
    pub(super) max_off_rows: usize,
}

/// Column, off-diagonal row, and flat panel offsets for one fundamental supernode.
#[derive(Clone, Copy, Debug)]
pub(super) struct SupernodeGeom {
    pub(super) sup: usize,
    pub(super) c0: usize,
    pub(super) c1: usize,
    pub(super) w: usize,
    pub(super) r0: usize,
    pub(super) r1: usize,
    pub(super) ld: usize,
    pub(super) p0: usize,
    pub(super) p1: usize,
}

impl SupernodePattern {
    /// Number of fundamental supernodes.
    #[must_use]
    pub(super) fn count(&self) -> usize {
        self.sup_ptr.len().saturating_sub(1)
    }

    /// Total number of `f64` entries across all dense column-major panels.
    #[must_use]
    pub(super) fn panel_nnz(&self) -> usize {
        self.panel_ptr.last().copied().unwrap_or(0)
    }

    /// Returns geometry and row/panel offsets for supernode `s`.
    pub(super) fn bounds(&self, s: usize) -> Result<SupernodeGeom, Error> {
        let s1 = s.saturating_add(1);
        let c0 = *self.sup_ptr.get(s).ok_or(Error::DimensionMismatch)?;
        let c1 = *self.sup_ptr.get(s1).ok_or(Error::DimensionMismatch)?;
        let r0 = *self.sup_row_ptr.get(s).ok_or(Error::DimensionMismatch)?;
        let r1 = *self.sup_row_ptr.get(s1).ok_or(Error::DimensionMismatch)?;
        let p0 = *self.panel_ptr.get(s).ok_or(Error::DimensionMismatch)?;
        let p1 = *self.panel_ptr.get(s1).ok_or(Error::DimensionMismatch)?;
        let w = c1.saturating_sub(c0);
        let h = r1.saturating_sub(r0);
        let ld = w.checked_add(h).ok_or(Error::DimensionMismatch)?;
        Ok(SupernodeGeom {
            sup: s,
            c0,
            c1,
            w,
            r0,
            r1,
            ld,
            p0,
            p1,
        })
    }

    /// Detects fundamental supernodes from `parent`, `l_col_ptr`, and strictly sorted `l_row_idx`.
    ///
    /// Consecutive columns `j - 1` and `j` merge iff `parent[j - 1] == Some(j)`, `j` has exactly
    /// one elimination-tree child, and `|L_{*, j - 1}| == |L_{*, j}| + 1`.
    pub(super) fn build(
        dim: usize,
        parent: &[Option<usize>],
        l_col_ptr: &[usize],
        l_row_idx: &[usize],
    ) -> Result<Self, Error> {
        if parent.len() != dim || l_col_ptr.len() != dim.saturating_add(1) {
            return Err(Error::DimensionMismatch);
        }
        let mut child_count = vec![0_usize; dim];
        for &p_opt in parent {
            if let Some(p) = p_opt {
                let slot = child_count.get_mut(p).ok_or(Error::DimensionMismatch)?;
                *slot = slot.saturating_add(1);
            }
        }

        let mut sup_ptr = Vec::with_capacity(dim.saturating_add(1));
        let mut col_to_sup = vec![0_usize; dim];
        let mut sup_row_ptr = Vec::with_capacity(dim.saturating_add(1));
        let mut sup_rows = Vec::new();
        let mut panel_ptr = Vec::with_capacity(dim.saturating_add(1));
        let (mut max_ld, mut max_width, mut max_off_rows, mut total_panel) = (0, 0, 0, 0_usize);
        sup_row_ptr.push(0);
        panel_ptr.push(0);

        let mut c_start = 0_usize;
        while c_start < dim {
            let sup_id = sup_ptr.len();
            sup_ptr.push(c_start);
            *col_to_sup
                .get_mut(c_start)
                .ok_or(Error::DimensionMismatch)? = sup_id;
            let c_end = extend_supernode(
                c_start,
                sup_id,
                parent,
                &child_count,
                l_col_ptr,
                &mut col_to_sup,
            )?;
            let last_col = c_end.saturating_sub(1);
            let r_start = *l_col_ptr.get(last_col).ok_or(Error::DimensionMismatch)?;
            let r_end = *l_col_ptr.get(c_end).ok_or(Error::DimensionMismatch)?;
            let off_rows = l_row_idx
                .get(r_start..r_end)
                .ok_or(Error::DimensionMismatch)?;
            sup_rows.extend_from_slice(off_rows);
            sup_row_ptr.push(sup_rows.len());

            let w = c_end.saturating_sub(c_start);
            let h = off_rows.len();
            let ld = w.checked_add(h).ok_or(Error::DimensionMismatch)?;
            let block = ld.checked_mul(w).ok_or(Error::DimensionMismatch)?;
            total_panel = total_panel
                .checked_add(block)
                .ok_or(Error::DimensionMismatch)?;
            panel_ptr.push(total_panel);
            max_ld = max_ld.max(ld);
            max_width = max_width.max(w);
            max_off_rows = max_off_rows.max(h);
            c_start = c_end;
        }
        sup_ptr.push(dim);

        Ok(Self {
            sup_ptr,
            col_to_sup,
            sup_row_ptr,
            sup_rows,
            panel_ptr,
            max_ld,
            max_width,
            max_off_rows,
        })
    }
}

fn extend_supernode(
    c_start: usize,
    sup_id: usize,
    parent: &[Option<usize>],
    child_count: &[usize],
    l_col_ptr: &[usize],
    col_to_sup: &mut [usize],
) -> Result<usize, Error> {
    let dim = parent.len();
    let mut c_end = c_start.saturating_add(1);
    while c_end < dim {
        let prev = c_end.saturating_sub(1);
        let prev_parent = *parent.get(prev).ok_or(Error::DimensionMismatch)?;
        let c_children = *child_count.get(c_end).ok_or(Error::DimensionMismatch)?;
        let prev_len = col_len(l_col_ptr, prev)?;
        let cur_len = col_len(l_col_ptr, c_end)?;
        if prev_parent == Some(c_end) && c_children == 1 && prev_len == cur_len.saturating_add(1) {
            *col_to_sup.get_mut(c_end).ok_or(Error::DimensionMismatch)? = sup_id;
            c_end = c_end.saturating_add(1);
        } else {
            break;
        }
    }
    Ok(c_end)
}

fn col_len(l_col_ptr: &[usize], col: usize) -> Result<usize, Error> {
    let a = *l_col_ptr.get(col).ok_or(Error::DimensionMismatch)?;
    let b = *l_col_ptr
        .get(col.saturating_add(1))
        .ok_or(Error::DimensionMismatch)?;
    b.checked_sub(a).ok_or(Error::DimensionMismatch)
}

/// Parameters controlling pivot clamping and diagonal tracking during panel factorization.
pub(super) struct PanelPivotCfg {
    pub(super) c_start: usize,
    pub(super) w: usize,
    pub(super) ld: usize,
    pub(super) pivot_floor: f64,
    pub(super) num_shifts: usize,
    pub(super) max_shift: f64,
    pub(super) min_diag: f64,
    pub(super) max_diag: f64,
}

/// Source panel view passed into [`apply_supernode_update`].
pub(super) struct SrcPanelView<'a> {
    pub(super) l_src: &'a [f64],
    pub(super) d_src: &'a [f64],
    pub(super) src_w: usize,
    pub(super) src_ld: usize,
    pub(super) pos_start: usize,
    pub(super) n_diag: usize,
    pub(super) m_rows: usize,
}

/// Scratch slices consumed by [`apply_supernode_update`].
pub(super) struct UpdateScratch<'a> {
    pub(super) upd_map: &'a [usize],
    pub(super) upd_cols: &'a [usize],
    pub(super) scaled_src: &'a mut [f64],
    pub(super) upd_col: &'a mut [f64],
}

/// Applies the dense supernodal rank-`src_w` update `panel_s -= L_src * D_src * L_src^T` for
/// the active rows intersecting supernode `s`. All bounds are validated once at entry.
#[expect(
    clippy::indexing_slicing,
    reason = "all slice lengths and mapped row/col indices are validated at entry"
)]
pub(super) fn apply_supernode_update(
    src: &SrcPanelView<'_>,
    dst_panel: &mut [f64],
    dst_w: usize,
    dst_ld: usize,
    scratch: &mut UpdateScratch<'_>,
) -> Result<u64, Error> {
    let SrcPanelView {
        l_src,
        d_src,
        src_w,
        src_ld,
        pos_start,
        n_diag,
        m_rows,
    } = *src;
    if src_w == 0 || n_diag == 0 || m_rows < n_diag {
        return Ok(0);
    }
    let row_off = src_w.saturating_add(pos_start);
    if d_src.len() < src_w
        || l_src.len() < src_w.saturating_mul(src_ld)
        || row_off.saturating_add(m_rows) > src_ld
        || dst_panel.len() < dst_w.saturating_mul(dst_ld)
        || scratch.upd_map.len() < m_rows
        || scratch.upd_cols.len() < n_diag
        || scratch.scaled_src.len() < src_w
        || scratch.upd_col.len() < m_rows
    {
        return Err(Error::DimensionMismatch);
    }
    let map = &scratch.upd_map[..m_rows];
    let cols = &scratch.upd_cols[..n_diag];
    let base_row = map[0];
    let is_contig = map[m_rows - 1] == base_row.saturating_add(m_rows - 1);
    if (is_contig && base_row.saturating_add(m_rows) > dst_ld)
        || (!is_contig && map.iter().any(|&r| r >= dst_ld))
        || cols.iter().any(|&c| c >= dst_w)
    {
        return Err(Error::DimensionMismatch);
    }

    let mut flops = 0_u64;
    if src_w == 1 {
        let d0 = d_src[0];
        let src_col = &l_src[row_off..row_off + m_rows];
        for (t, &lc) in cols.iter().enumerate() {
            let alpha = d0 * src_col[t];
            let dst_col = &mut dst_panel[lc * dst_ld..(lc + 1) * dst_ld];
            let src_tail = &src_col[t..m_rows];
            if is_contig {
                sub_scaled_slice(
                    &mut dst_col[base_row + t..base_row + m_rows],
                    src_tail,
                    alpha,
                );
            } else {
                for (&lr, &lv) in map[t..m_rows].iter().zip(src_tail) {
                    dst_col[lr] -= alpha * lv;
                }
            }
            flops = flops.saturating_add(usize_to_u64((m_rows - t).saturating_mul(2)));
        }
        return Ok(flops);
    }

    let upd_col = &mut scratch.upd_col[..m_rows];
    let scaled_src = &mut scratch.scaled_src[..src_w];
    for (t, &lc) in cols.iter().enumerate() {
        let rem = m_rows - t;
        for (p, slot) in scaled_src.iter_mut().enumerate() {
            *slot = d_src[p] * l_src[p * src_ld + row_off + t];
        }
        let acc = &mut upd_col[..rem];
        accumulate_rank_k(
            acc,
            l_src,
            scaled_src,
            src_ld,
            row_off + t,
            row_off + m_rows,
        );
        let dst_col = &mut dst_panel[lc * dst_ld..(lc + 1) * dst_ld];
        if is_contig {
            for (dst, &u) in dst_col[base_row + t..base_row + m_rows]
                .iter_mut()
                .zip(acc.iter())
            {
                *dst -= u;
            }
        } else {
            for (&lr, &u) in map[t..m_rows].iter().zip(acc.iter()) {
                dst_col[lr] -= u;
            }
        }
        flops = flops.saturating_add(usize_to_u64(rem.saturating_mul(src_w).saturating_mul(2)));
    }
    Ok(flops)
}

#[expect(
    clippy::indexing_slicing,
    reason = "caller validated l_src, src_ld, row_lo, row_hi, and scaled_src bounds"
)]
fn accumulate_rank_k(
    acc: &mut [f64],
    l_src: &[f64],
    scaled_src: &[f64],
    src_ld: usize,
    row_lo: usize,
    row_hi: usize,
) {
    acc.fill(0.0);
    let src_w = scaled_src.len();
    let mut p = 0_usize;
    while p + 4 <= src_w {
        let (s0, s1, s2, s3) = (
            scaled_src[p],
            scaled_src[p + 1],
            scaled_src[p + 2],
            scaled_src[p + 3],
        );
        let c0 = &l_src[p * src_ld + row_lo..p * src_ld + row_hi];
        let c1 = &l_src[(p + 1) * src_ld + row_lo..(p + 1) * src_ld + row_hi];
        let c2 = &l_src[(p + 2) * src_ld + row_lo..(p + 2) * src_ld + row_hi];
        let c3 = &l_src[(p + 3) * src_ld + row_lo..(p + 3) * src_ld + row_hi];
        for (dst, (((&v0, &v1), &v2), &v3)) in acc.iter_mut().zip(c0.iter().zip(c1).zip(c2).zip(c3))
        {
            *dst += v0 * s0 + v1 * s1 + v2 * s2 + v3 * s3;
        }
        p += 4;
    }
    while p < src_w {
        let sp = scaled_src[p];
        let cp = &l_src[p * src_ld + row_lo..p * src_ld + row_hi];
        for (dst, &vp) in acc.iter_mut().zip(cp) {
            *dst += vp * sp;
        }
        p += 1;
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "loop bound is min(dst.len(), src.len())"
)]
#[inline]
fn sub_scaled_slice(dst: &mut [f64], src: &[f64], alpha: f64) {
    let mut i = 0_usize;
    let len = dst.len().min(src.len());
    while i + 4 <= len {
        dst[i] -= alpha * src[i];
        dst[i + 1] -= alpha * src[i + 1];
        dst[i + 2] -= alpha * src[i + 2];
        dst[i + 3] -= alpha * src[i + 3];
        i += 4;
    }
    while i < len {
        dst[i] -= alpha * src[i];
        i += 1;
    }
}

/// Factors a supernode's dense column-major panel in place with shift tracking and returns
/// `(singular, flops)`. Bounds are validated once at entry.
#[expect(
    clippy::indexing_slicing,
    reason = "panel, diagonal, and scratch lengths are validated once at entry"
)]
pub(super) fn factor_panel_ldlt(
    panel: &mut [f64],
    d_out: &mut [f64],
    d_inv_out: &mut [f64],
    diag_orig: &[f64],
    scaled_col: &mut [f64],
    cfg: &mut PanelPivotCfg,
) -> Result<(bool, u64), Error> {
    let (w, ld) = (cfg.w, cfg.ld);
    if panel.len() < w.saturating_mul(ld)
        || d_out.len() < cfg.c_start.saturating_add(w)
        || d_inv_out.len() < cfg.c_start.saturating_add(w)
        || diag_orig.len() < w
        || scaled_col.len() < w
    {
        return Err(Error::DimensionMismatch);
    }

    let mut flops = 0_u64;
    for k in 0..w {
        let mut d_k = panel[k * ld + k];
        for p in 0..k {
            let l_kp = panel[p * ld + k];
            let sc = l_kp * d_out[cfg.c_start + p];
            scaled_col[p] = sc;
            d_k -= l_kp * sc;
        }
        flops = flops.saturating_add(usize_to_u64(k.saturating_mul(3)));
        if !d_k.is_finite() {
            return Ok((true, flops));
        }
        let min_piv = f64_max(
            cfg.pivot_floor,
            1e-14 * f64_max(diag_orig[k].abs(), cfg.max_diag),
        );
        if d_k.total_cmp(&min_piv).is_le() {
            if min_piv.total_cmp(&0.0).is_le() {
                return Ok((true, flops));
            }
            cfg.num_shifts = cfg.num_shifts.saturating_add(1);
            cfg.max_shift = f64_max(cfg.max_shift, (min_piv - d_k).abs());
            d_k = min_piv;
        }
        let inv_d = 1.0 / d_k;
        if d_k.total_cmp(&0.0).is_le() || !inv_d.is_finite() {
            return Ok((true, flops));
        }
        d_out[cfg.c_start + k] = d_k;
        d_inv_out[cfg.c_start + k] = inv_d;
        cfg.min_diag = f64_min(cfg.min_diag, d_k);
        cfg.max_diag = f64_max(cfg.max_diag, d_k);

        let r0 = k + 1;
        if r0 < ld {
            let (left, right) = panel.split_at_mut(k * ld);
            let col_k = &mut right[r0..ld];
            update_panel_col(col_k, left, &scaled_col[..k], ld, r0);
            for dst in col_k.iter_mut() {
                *dst *= inv_d;
            }
            let rem = ld - r0;
            flops = flops.saturating_add(usize_to_u64(
                rem.saturating_mul(k.saturating_mul(2).saturating_add(1)),
            ));
        }
    }
    Ok((false, flops))
}

#[expect(
    clippy::indexing_slicing,
    reason = "caller split panel at k * ld so all left columns 0..k are in bounds"
)]
fn update_panel_col(col_k: &mut [f64], left: &[f64], scaled: &[f64], ld: usize, r0: usize) {
    let k = scaled.len();
    let mut p = 0_usize;
    while p + 4 <= k {
        let (s0, s1, s2, s3) = (scaled[p], scaled[p + 1], scaled[p + 2], scaled[p + 3]);
        let c0 = &left[p * ld + r0..p * ld + ld];
        let c1 = &left[(p + 1) * ld + r0..(p + 1) * ld + ld];
        let c2 = &left[(p + 2) * ld + r0..(p + 2) * ld + ld];
        let c3 = &left[(p + 3) * ld + r0..(p + 3) * ld + ld];
        for (dst, (((&v0, &v1), &v2), &v3)) in
            col_k.iter_mut().zip(c0.iter().zip(c1).zip(c2).zip(c3))
        {
            *dst -= v0 * s0 + v1 * s1 + v2 * s2 + v3 * s3;
        }
        p += 4;
    }
    while p < k {
        sub_scaled_slice(col_k, &left[p * ld + r0..p * ld + ld], scaled[p]);
        p += 1;
    }
}
