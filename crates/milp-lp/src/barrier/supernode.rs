//! Fundamental supernode detection (Ng & Peyton 1993) and blocked left-looking panel `LDL^T`
//! kernels in pure safe Rust with 2D 4x4 panel blocking and hoisted safe-SIMD dispatch.

use milp_core::index::{IndexVec, TableKind, define_index_id};
use milp_core::kernel::KernelDispatch;
use milp_core::util::{f64_max, f64_min, usize_to_u64};

use super::ordering::PermRow;
use crate::error::Error;

define_index_id! {
    /// Identifier for a fundamental supernode inside [`SupernodePattern`].
    pub(super) struct SupId;
}

/// Column (`c0..c1`), off-diagonal row (`r0..r1`), and flat panel (`p0..p1`) offsets.
#[derive(Clone, Copy, Debug)]
pub(super) struct SupernodeMeta {
    pub(super) c0: PermRow,
    pub(super) c1: usize,
    pub(super) r0: usize,
    pub(super) r1: usize,
    pub(super) p0: usize,
    pub(super) p1: usize,
}

/// Static fundamental-supernode layout and column-major panel offsets derived from CSC `L`.
#[derive(Clone, Debug)]
pub(super) struct SupernodePattern {
    /// Per-supernode column, off-diagonal row, and flat panel offsets.
    pub(super) meta: IndexVec<SupId, SupernodeMeta>,
    /// Mapping from permuted column `j` to its owning supernode `s`.
    pub(super) col_to_sup: IndexVec<PermRow, SupId>,
    /// Strictly sorted off-diagonal row indices `i >= c1` for each supernode.
    pub(super) sup_rows: Vec<PermRow>,
    /// Total number of `f64` entries across all dense column-major panels.
    pub(super) total_panel_nnz: usize,
    /// Maximum panel leading dimension `w_s + h_s` across all supernodes.
    pub(super) max_ld: usize,
    /// Maximum supernode width `w_s` across all supernodes.
    pub(super) max_width: usize,
    /// Maximum off-diagonal row count `h_s` across all supernodes.
    pub(super) max_off_rows: usize,
}

/// Expanded geometry and row/panel offsets for one fundamental supernode.
#[derive(Clone, Copy, Debug)]
pub(super) struct SupernodeGeom {
    pub(super) sup: SupId,
    pub(super) c0: usize,
    pub(super) c1: usize,
    pub(super) w: usize,
    pub(super) r0: usize,
    pub(super) r1: usize,
    pub(super) ld: usize,
    pub(super) p0: usize,
    pub(super) p1: usize,
}

/// Immutable pivot and layout configuration for one panel factorization.
#[derive(Clone, Copy, Debug)]
pub(super) struct PanelGeom {
    pub(super) c_start: usize,
    pub(super) w: usize,
    pub(super) ld: usize,
    pub(super) pivot_floor: f64,
}

/// Mutable pivot-shift and diagonal-range accumulator across panel and SMW factorizations.
#[derive(Clone, Copy, Debug)]
pub(super) struct FactorStats {
    pub(super) num_shifts: usize,
    pub(super) max_shift: f64,
    pub(super) min_diag: f64,
    pub(super) max_diag: f64,
}

impl FactorStats {
    /// Initializes empty statistics before a factorization begins.
    #[must_use]
    pub(super) const fn new() -> Self {
        Self {
            num_shifts: 0,
            max_shift: 0.0,
            min_diag: f64::INFINITY,
            max_diag: 0.0,
        }
    }

    /// Records a pivot shift of magnitude `shift`.
    pub(super) fn record_shift(&mut self, shift: f64) {
        self.num_shifts = self.num_shifts.saturating_add(1);
        self.max_shift = f64_max(self.max_shift, shift);
    }

    /// Updates observed post-shift diagonal extrema with `d_k`.
    pub(super) fn record_diag(&mut self, d_k: f64) {
        self.min_diag = f64_min(self.min_diag, d_k);
        self.max_diag = f64_max(self.max_diag, d_k);
    }

    /// Merges statistics from another factor block (e.g. dense SMW complement).
    pub(super) fn merge(&mut self, other: Self) {
        self.num_shifts = self.num_shifts.saturating_add(other.num_shifts);
        self.max_shift = f64_max(self.max_shift, other.max_shift);
        self.min_diag = f64_min(self.min_diag, other.min_diag);
        self.max_diag = f64_max(self.max_diag, other.max_diag);
    }
}

/// Outcome returned by [`PanelOut::factor_ldlt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PanelFactorResult {
    /// All panel columns factored cleanly.
    Factored { flops: u64 },
    /// Non-finite entry or unrecoverable non-positive pivot encountered.
    Singular { flops: u64 },
}

impl SupernodePattern {
    /// Number of fundamental supernodes.
    #[must_use]
    pub(super) fn count(&self) -> usize {
        self.meta.len()
    }

    /// Total number of `f64` entries across all dense column-major panels.
    #[must_use]
    pub(super) const fn panel_nnz(&self) -> usize {
        self.total_panel_nnz
    }

    /// Returns geometry and row/panel offsets for supernode `s`.
    pub(super) fn bounds(&self, s: SupId) -> Result<SupernodeGeom, Error> {
        let m = *self.meta.get(s).ok_or(Error::DimensionMismatch)?;
        let c0 = m.c0.index();
        let w = m.c1.saturating_sub(c0);
        let h = m.r1.saturating_sub(m.r0);
        let ld = w.checked_add(h).ok_or(Error::DimensionMismatch)?;
        Ok(SupernodeGeom {
            sup: s,
            c0,
            c1: m.c1,
            w,
            r0: m.r0,
            r1: m.r1,
            ld,
            p0: m.p0,
            p1: m.p1,
        })
    }

    /// Detects fundamental supernodes from `parent`, `l_col_ptr`, and strictly sorted `l_row_idx`.
    ///
    /// Consecutive columns `j - 1` and `j` merge iff `parent[j - 1] == Some(j)`, `j` has exactly
    /// one elimination-tree child, and `|L_{*, j - 1}| == |L_{*, j}| + 1`.
    pub(super) fn build(
        dim: usize,
        parent: &[Option<PermRow>],
        l_col_ptr: &[usize],
        l_row_idx: &[PermRow],
    ) -> Result<Self, Error> {
        if parent.len() != dim || l_col_ptr.len() != dim.saturating_add(1) {
            return Err(Error::DimensionMismatch);
        }
        let mut child_count = vec![0_usize; dim];
        for &p_opt in parent {
            if let Some(p) = p_opt {
                let slot = child_count
                    .get_mut(p.index())
                    .ok_or(Error::DimensionMismatch)?;
                *slot = slot.saturating_add(1);
            }
        }

        let mut meta: IndexVec<SupId, SupernodeMeta> = IndexVec::with_capacity(dim);
        let mut col_to_sup: IndexVec<PermRow, SupId> = IndexVec::try_constant(dim, SupId::new(0))?;
        let mut sup_rows = Vec::new();
        let (mut max_ld, mut max_width, mut max_off_rows, mut total_panel) = (0, 0, 0, 0_usize);

        let mut c_start = 0_usize;
        while c_start < dim {
            let sup_id = SupId::new(TableKind::IndexTable.check_u32(meta.len())?);
            let c0_key = PermRow::new(TableKind::Rows.check_u32(c_start)?);
            *col_to_sup.get_mut(c0_key).ok_or(Error::DimensionMismatch)? = sup_id;
            let c_end = Self::extend_supernode(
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
            let r0 = sup_rows.len();
            sup_rows.extend_from_slice(off_rows);
            let r1 = sup_rows.len();

            let w = c_end.saturating_sub(c_start);
            let h = off_rows.len();
            let ld = w.checked_add(h).ok_or(Error::DimensionMismatch)?;
            let block = ld.checked_mul(w).ok_or(Error::DimensionMismatch)?;
            let p0 = total_panel;
            total_panel = total_panel
                .checked_add(block)
                .ok_or(Error::DimensionMismatch)?;
            let _ = meta.push(SupernodeMeta {
                c0: c0_key,
                c1: c_end,
                r0,
                r1,
                p0,
                p1: total_panel,
            })?;
            max_ld = max_ld.max(ld);
            max_width = max_width.max(w);
            max_off_rows = max_off_rows.max(h);
            c_start = c_end;
        }

        Ok(Self {
            meta,
            col_to_sup,
            sup_rows,
            total_panel_nnz: total_panel,
            max_ld,
            max_width,
            max_off_rows,
        })
    }

    fn extend_supernode(
        c_start: usize,
        sup_id: SupId,
        parent: &[Option<PermRow>],
        child_count: &[usize],
        l_col_ptr: &[usize],
        col_to_sup: &mut IndexVec<PermRow, SupId>,
    ) -> Result<usize, Error> {
        let dim = parent.len();
        let mut c_end = c_start.saturating_add(1);
        while c_end < dim {
            let prev = c_end.saturating_sub(1);
            let prev_parent = *parent.get(prev).ok_or(Error::DimensionMismatch)?;
            let c_children = *child_count.get(c_end).ok_or(Error::DimensionMismatch)?;
            let prev_len = Self::col_len(l_col_ptr, prev)?;
            let cur_len = Self::col_len(l_col_ptr, c_end)?;
            let c_end_key = PermRow::new(TableKind::Rows.check_u32(c_end)?);
            if prev_parent == Some(c_end_key)
                && c_children == 1
                && prev_len == cur_len.saturating_add(1)
            {
                *col_to_sup
                    .get_mut(c_end_key)
                    .ok_or(Error::DimensionMismatch)? = sup_id;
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
}

/// Source panel view passed into [`SrcPanelView::apply_update`].
pub(super) struct SrcPanelView<'a> {
    pub(super) l_src: &'a [f64],
    pub(super) d_src: &'a [f64],
    pub(super) src_w: usize,
    pub(super) src_ld: usize,
    pub(super) pos_start: usize,
    pub(super) n_diag: usize,
    pub(super) m_rows: usize,
}
/// Scratch slices consumed by [`SrcPanelView::apply_update`].
pub(super) struct UpdateScratch<'a> {
    pub(super) upd_map: &'a [usize],
    pub(super) upd_cols: &'a [usize],
    pub(super) scaled_src: &'a mut [f64],
    pub(super) upd_col: &'a mut [f64],
}
/// Mutable diagonal outputs and scratch slices consumed by [`PanelOut::factor_ldlt`].
pub(super) struct PanelOut<'a> {
    pub(super) d: &'a mut [f64],
    pub(super) d_inv: &'a mut [f64],
    pub(super) diag_orig: &'a [f64],
    pub(super) scaled_col: &'a mut [f64],
}
impl SrcPanelView<'_> {
    /// Applies dense rank-`src_w` update `panel_s -= L_src * D_src * L_src^T` via a 2D 4x4 kernel.
    #[expect(
        clippy::indexing_slicing,
        reason = "all slice lengths and mapped row/col indices are validated at entry"
    )]
    pub(super) fn apply_update(
        &self,
        dst_panel: &mut [f64],
        dst_w: usize,
        dst_ld: usize,
        scratch: &mut UpdateScratch<'_>,
        kd: KernelDispatch,
    ) -> Result<u64, Error> {
        let Self {
            l_src,
            d_src,
            src_w,
            src_ld,
            pos_start,
            n_diag,
            m_rows,
        } = *self;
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
        if src_w == 1 {
            let d0 = d_src[0];
            let src_col = &l_src[row_off..row_off + m_rows];
            let mut flops = 0_u64;
            for (t, &lc) in cols.iter().enumerate() {
                let alpha = d0 * src_col[t];
                let dst_col = &mut dst_panel[lc * dst_ld..(lc + 1) * dst_ld];
                let src_tail = &src_col[t..m_rows];
                if is_contig {
                    kd.axpy_sub(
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
        if is_contig {
            return Ok(self.apply_update_contig_4x4(dst_panel, dst_ld, cols, base_row, kd));
        }
        let mut flops = 0_u64;
        let upd_col = &mut scratch.upd_col[..m_rows];
        let scaled_src = &mut scratch.scaled_src[..src_w];
        for (t, &lc) in cols.iter().enumerate() {
            let rem = m_rows - t;
            for (p, slot) in scaled_src.iter_mut().enumerate() {
                *slot = d_src[p] * l_src[p * src_ld + row_off + t];
            }
            let acc = &mut upd_col[..rem];
            Self::accumulate_rank_k(
                acc,
                l_src,
                scaled_src,
                src_ld,
                (row_off + t, row_off + m_rows),
                kd,
            );
            let dst_col = &mut dst_panel[lc * dst_ld..(lc + 1) * dst_ld];
            for (&lr, &u) in map[t..m_rows].iter().zip(acc.iter()) {
                dst_col[lr] -= u;
            }
            flops = flops.saturating_add(usize_to_u64(rem.saturating_mul(src_w).saturating_mul(2)));
        }
        Ok(flops)
    }
    #[expect(
        clippy::indexing_slicing,
        reason = "caller validated all source and destination bounds"
    )]
    #[inline]
    fn apply_rank4(&self, dst: &mut [f64], p: usize, t: usize, kd: KernelDispatch) {
        let off = self.src_w + self.pos_start;
        let (l_src, d_src, src_ld, m_rows) = (self.l_src, self.d_src, self.src_ld, self.m_rows);
        let cp = [
            p * src_ld + off,
            (p + 1) * src_ld + off,
            (p + 2) * src_ld + off,
            (p + 3) * src_ld + off,
        ];
        let scales = [
            d_src[p] * l_src[cp[0] + t],
            d_src[p + 1] * l_src[cp[1] + t],
            d_src[p + 2] * l_src[cp[2] + t],
            d_src[p + 3] * l_src[cp[3] + t],
        ];
        let cols = [
            &l_src[cp[0] + t..cp[0] + m_rows],
            &l_src[cp[1] + t..cp[1] + m_rows],
            &l_src[cp[2] + t..cp[2] + m_rows],
            &l_src[cp[3] + t..cp[3] + m_rows],
        ];
        kd.rank4_panel_sub(dst, cols, scales);
    }
    #[expect(
        clippy::indexing_slicing,
        reason = "caller validated all source, destination, row, and column bounds at entry"
    )]
    fn apply_update_contig_4x4(
        &self,
        dst_panel: &mut [f64],
        dst_ld: usize,
        cols: &[usize],
        base_row: usize,
        kd: KernelDispatch,
    ) -> u64 {
        let (src_w, src_ld, n_diag, m_rows) = (self.src_w, self.src_ld, self.n_diag, self.m_rows);
        let row_off = src_w + self.pos_start;
        let mut flops = 0_u64;
        let mut t0 = 0_usize;
        while t0 + 4 <= n_diag {
            let mut p = 0_usize;
            while p + 4 <= src_w {
                for q in 0..4 {
                    let t = t0 + q;
                    let lc = cols[t];
                    let dst =
                        &mut dst_panel[lc * dst_ld + base_row + t..lc * dst_ld + base_row + m_rows];
                    self.apply_rank4(dst, p, t, kd);
                }
                p += 4;
            }
            while p < src_w {
                let (dp, cp) = (self.d_src[p], p * src_ld + row_off);
                for q in 0..4 {
                    let t = t0 + q;
                    let lc = cols[t];
                    let dst =
                        &mut dst_panel[lc * dst_ld + base_row + t..lc * dst_ld + base_row + m_rows];
                    kd.axpy_sub(
                        dst,
                        &self.l_src[cp + t..cp + m_rows],
                        dp * self.l_src[cp + t],
                    );
                }
                p += 1;
            }
            for q in 0..4 {
                let rem = m_rows - (t0 + q);
                flops =
                    flops.saturating_add(usize_to_u64(rem.saturating_mul(src_w).saturating_mul(2)));
            }
            t0 += 4;
        }
        for (off, &lc) in cols[t0..n_diag].iter().enumerate() {
            let t = t0 + off;
            let dst = &mut dst_panel[lc * dst_ld + base_row + t..lc * dst_ld + base_row + m_rows];
            let mut p = 0_usize;
            while p + 4 <= src_w {
                self.apply_rank4(dst, p, t, kd);
                p += 4;
            }
            while p < src_w {
                let cp = p * src_ld + row_off;
                kd.axpy_sub(
                    dst,
                    &self.l_src[cp + t..cp + m_rows],
                    self.d_src[p] * self.l_src[cp + t],
                );
                p += 1;
            }
            flops = flops.saturating_add(usize_to_u64(
                (m_rows - t).saturating_mul(src_w).saturating_mul(2),
            ));
        }
        flops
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
        rows: (usize, usize),
        kd: KernelDispatch,
    ) {
        let (row_lo, row_hi) = rows;
        acc.fill(0.0);
        let src_w = scaled_src.len();
        let mut p = 0_usize;
        while p + 4 <= src_w {
            let sc = [
                scaled_src[p],
                scaled_src[p + 1],
                scaled_src[p + 2],
                scaled_src[p + 3],
            ];
            let c = [
                &l_src[p * src_ld + row_lo..p * src_ld + row_hi],
                &l_src[(p + 1) * src_ld + row_lo..(p + 1) * src_ld + row_hi],
                &l_src[(p + 2) * src_ld + row_lo..(p + 2) * src_ld + row_hi],
                &l_src[(p + 3) * src_ld + row_lo..(p + 3) * src_ld + row_hi],
            ];
            kd.rank4_panel_add(acc, c, sc);
            p += 4;
        }
        while p < src_w {
            kd.axpy_sub(
                acc,
                &l_src[p * src_ld + row_lo..p * src_ld + row_hi],
                -scaled_src[p],
            );
            p += 1;
        }
    }
}
impl PanelOut<'_> {
    /// Factors a supernode's dense column-major panel in place with shift tracking.
    #[expect(
        clippy::indexing_slicing,
        reason = "panel, diagonal, and scratch lengths are validated once at entry"
    )]
    pub(super) fn factor_ldlt(
        &mut self,
        panel: &mut [f64],
        geom: PanelGeom,
        stats: &mut FactorStats,
        kd: KernelDispatch,
    ) -> Result<PanelFactorResult, Error> {
        let (w, ld) = (geom.w, geom.ld);
        if panel.len() < w.saturating_mul(ld)
            || self.d.len() < geom.c_start.saturating_add(w)
            || self.d_inv.len() < geom.c_start.saturating_add(w)
            || self.diag_orig.len() < w
            || self.scaled_col.len() < w
        {
            return Err(Error::DimensionMismatch);
        }
        let mut flops = 0_u64;
        for k in 0..w {
            let mut d_k = panel[k * ld + k];
            for p in 0..k {
                let l_kp = panel[p * ld + k];
                let sc = l_kp * self.d[geom.c_start + p];
                self.scaled_col[p] = sc;
                d_k -= l_kp * sc;
            }
            flops = flops.saturating_add(usize_to_u64(k.saturating_mul(3)));
            if !d_k.is_finite() {
                return Ok(PanelFactorResult::Singular { flops });
            }
            let min_piv = f64_max(
                geom.pivot_floor,
                1e-14 * f64_max(self.diag_orig[k].abs(), stats.max_diag),
            );
            if d_k.total_cmp(&min_piv).is_le() {
                if min_piv.total_cmp(&0.0).is_le() {
                    return Ok(PanelFactorResult::Singular { flops });
                }
                stats.record_shift((min_piv - d_k).abs());
                d_k = min_piv;
            }
            let inv_d = 1.0 / d_k;
            if d_k.total_cmp(&0.0).is_le() || !inv_d.is_finite() {
                return Ok(PanelFactorResult::Singular { flops });
            }
            self.d[geom.c_start + k] = d_k;
            self.d_inv[geom.c_start + k] = inv_d;
            stats.record_diag(d_k);
            let r0 = k + 1;
            if r0 < ld {
                let (left, right) = panel.split_at_mut(k * ld);
                let col_k = &mut right[r0..ld];
                Self::update_panel_col(col_k, left, &self.scaled_col[..k], ld, r0, kd);
                kd.scale_slice(col_k, inv_d);
                let rem = ld - r0;
                flops = flops.saturating_add(usize_to_u64(
                    rem.saturating_mul(k.saturating_mul(2).saturating_add(1)),
                ));
            }
        }
        Ok(PanelFactorResult::Factored { flops })
    }
    #[expect(
        clippy::indexing_slicing,
        reason = "caller split panel at k * ld so all left columns 0..k are in bounds"
    )]
    fn update_panel_col(
        col_k: &mut [f64],
        left: &[f64],
        scaled: &[f64],
        ld: usize,
        r0: usize,
        kd: KernelDispatch,
    ) {
        let k = scaled.len();
        let mut p = 0_usize;
        while p + 4 <= k {
            let (s0, s1, s2, s3) = (scaled[p], scaled[p + 1], scaled[p + 2], scaled[p + 3]);
            let c0 = &left[p * ld + r0..p * ld + ld];
            let c1 = &left[(p + 1) * ld + r0..(p + 1) * ld + ld];
            let c2 = &left[(p + 2) * ld + r0..(p + 2) * ld + ld];
            let c3 = &left[(p + 3) * ld + r0..(p + 3) * ld + ld];
            kd.rank4_panel_sub(col_k, [c0, c1, c2, c3], [s0, s1, s2, s3]);
            p += 4;
        }
        while p < k {
            kd.axpy_sub(col_k, &left[p * ld + r0..p * ld + ld], scaled[p]);
            p += 1;
        }
    }
}
