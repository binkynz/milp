//! Single-pass lower-triangle panel assembly, RAII `row_map` guard, and pending-supernode
//! update scheduling for left-looking supernodal `LDL^T`.

use milp_core::clock::RunControl;
use milp_core::index::{IndexVec, PackedOpt, TableKind};
use milp_core::kernel::KernelDispatch;
use milp_core::util::usize_to_u64;

use super::super::ordering::PermRow;
use super::super::standard::StdCol;
use super::super::supernode::{SrcPanelView, SupernodeGeom, UpdateScratch};
use super::super::symbolic::SymbolicFactor;
use super::{PanelScratch, PanelSlot, WorkLists};
use crate::error::Error;
use crate::lp::{FACTOR_CHARGE_FLUSH_FLOPS, charge_factor_flops};

/// RAII guard populating `row_map` for one active supernode and unconditionally resetting
/// every written entry back to [`PackedOpt::NONE`] on drop.
pub(super) struct RowMapGuard<'a> {
    row_map: &'a mut [PackedOpt<PanelSlot>],
    c0: usize,
    w: usize,
    off_rows: &'a [PermRow],
}

impl<'a> RowMapGuard<'a> {
    /// Validates bounds and populates `row_map` for supernode columns `c0..c0+w` and `off_rows`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] or [`Error::Capacity`] without modifying `row_map`
    /// if any index falls outside bounds.
    #[expect(
        clippy::indexing_slicing,
        reason = "all column, row, and PanelSlot bounds are validated before writing"
    )]
    pub(super) fn acquire(
        row_map: &'a mut IndexVec<PermRow, PackedOpt<PanelSlot>>,
        c0: usize,
        w: usize,
        off_rows: &'a [PermRow],
    ) -> Result<Self, Error> {
        let slice = row_map.as_mut_slice();
        let dim = slice.len();
        let total_slots = w
            .checked_add(off_rows.len())
            .ok_or(Error::DimensionMismatch)?;
        let _ = TableKind::IndexTable.check_u32(total_slots)?;
        if c0.saturating_add(w) > dim || off_rows.iter().any(|&r| r.index() >= dim) {
            return Err(Error::DimensionMismatch);
        }
        for k in 0..w {
            let slot = PanelSlot::new(TableKind::IndexTable.check_u32(k)?);
            slice[c0 + k] = PackedOpt::try_from(Some(slot))?;
        }
        for (idx, &r) in off_rows.iter().enumerate() {
            let slot = PanelSlot::new(TableKind::IndexTable.check_u32(w + idx)?);
            slice[r.index()] = PackedOpt::try_from(Some(slot))?;
        }
        Ok(Self {
            row_map: slice,
            c0,
            w,
            off_rows,
        })
    }

    /// Read-only view of the active `row_map` slice.
    #[must_use]
    pub(super) const fn as_slice(&self) -> &[PackedOpt<PanelSlot>] {
        self.row_map
    }
}

impl Drop for RowMapGuard<'_> {
    #[expect(
        clippy::indexing_slicing,
        reason = "bounds were validated by RowMapGuard::acquire before construction"
    )]
    fn drop(&mut self) {
        for k in 0..self.w {
            self.row_map[self.c0 + k] = PackedOpt::NONE;
        }
        for &r in self.off_rows {
            self.row_map[r.index()] = PackedOpt::NONE;
        }
    }
}

impl WorkLists {
    pub(super) fn link_initial_columns(&mut self, symbolic: &SymbolicFactor) -> Result<(), Error> {
        let n_cols = symbolic.sparse_cols.line_count();
        let col_to_sup = &symbolic.supernodes.col_to_sup;
        for raw_col in 0..n_cols {
            let std_col = StdCol::new(raw_col);
            let Some((rows, _)) = symbolic.sparse_cols.line(raw_col) else {
                return Err(Error::DimensionMismatch);
            };
            if let Some(&first_row) = rows.first() {
                let s = *col_to_sup.get(first_row).ok_or(Error::DimensionMismatch)?;
                *self
                    .col_pos
                    .get_mut(std_col)
                    .ok_or(Error::DimensionMismatch)? = 0;
                let head = self.col_head.get_mut(s).ok_or(Error::DimensionMismatch)?;
                *self
                    .col_next
                    .get_mut(std_col)
                    .ok_or(Error::DimensionMismatch)? = *head;
                *head = PackedOpt::try_from(Some(std_col))?;
            }
        }
        Ok(())
    }
}

/// Borrowed mutable assembly state passed into [`Self::assemble_panel`].
pub(super) struct AssembleState<'a> {
    pub(super) l_val: &'a mut [f64],
    pub(super) row_map: &'a [PackedOpt<PanelSlot>],
    pub(super) lists: &'a mut WorkLists,
}

impl AssembleState<'_> {
    /// Assembles `A_s D_s A_s^T + reg_d I` into panel `s` visiting every lower-triangle pair once.
    #[expect(
        clippy::indexing_slicing,
        reason = "panel, sparse CSC, and row_map indices are validated at entry"
    )]
    pub(super) fn assemble_panel(
        &mut self,
        symbolic: &SymbolicFactor,
        diag_d: &[f64],
        reg_d: f64,
        geom: SupernodeGeom,
    ) -> Result<u64, Error> {
        let Self {
            l_val,
            row_map,
            lists,
        } = self;
        let SupernodeGeom {
            sup: s,
            c0,
            c1,
            w,
            ld,
            p0,
            p1,
            ..
        } = geom;
        let panel = l_val.get_mut(p0..p1).ok_or(Error::DimensionMismatch)?;
        if panel.len() != w.saturating_mul(ld) {
            return Err(Error::DimensionMismatch);
        }
        panel.fill(0.0);
        for k in 0..w {
            panel[k * ld + k] = reg_d;
        }
        let col_to_sup = &symbolic.supernodes.col_to_sup;
        let col_next = lists.col_next.as_mut_slice();
        let col_pos = lists.col_pos.as_mut_slice();
        let col_head = lists.col_head.as_mut_slice();
        let mut flops = 0_u64;
        let mut cur_opt = col_head[s.index()].take();
        while let Some(cur) = cur_opt {
            let cur_idx = cur.index();
            let next_col = col_next[cur_idx].get();
            let rel_start = col_pos[cur_idx];
            let (all_rows, all_vals) = symbolic
                .sparse_cols
                .line(cur.get())
                .ok_or(Error::DimensionMismatch)?;
            let rows = &all_rows[rel_start..];
            let vals = &all_vals[rel_start..];
            let mut mid = 0_usize;
            while mid < rows.len() && rows[mid].index() < c1 {
                mid += 1;
            }
            let dj = diag_d[cur_idx];
            if dj.total_cmp(&0.0).is_ne() {
                for p in 0..mid {
                    let lc = rows[p].index() - c0;
                    let dc = dj * vals[p];
                    let dst_col = &mut panel[lc * ld..(lc + 1) * ld];
                    for (&r, &av) in rows[p..].iter().zip(&vals[p..]) {
                        let lr = row_map[r.index()]
                            .get()
                            .ok_or(Error::DimensionMismatch)?
                            .index();
                        dst_col[lr] += dc * av;
                    }
                    flops = flops.saturating_add(usize_to_u64((rows.len() - p).saturating_mul(2)));
                }
            }
            let next_pos = rel_start + mid;
            col_pos[cur_idx] = next_pos;
            if next_pos < all_rows.len() {
                let next_sup = *col_to_sup
                    .get(all_rows[next_pos])
                    .ok_or(Error::DimensionMismatch)?;
                let ns = next_sup.index();
                col_next[cur_idx] = col_head[ns];
                col_head[ns] = PackedOpt::try_from(Some(cur))?;
            }
            cur_opt = next_col;
        }
        Ok(flops)
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "panel and diag_orig bounds checked at entry"
    )]
    pub(super) fn save_panel_diag(
        l_val: &[f64],
        p0: usize,
        w: usize,
        ld: usize,
        diag_orig: &mut [f64],
    ) -> Result<(), Error> {
        if diag_orig.len() < w || l_val.len() < p0.saturating_add(w.saturating_mul(ld)) {
            return Err(Error::DimensionMismatch);
        }
        for (k, slot) in diag_orig.iter_mut().enumerate().take(w) {
            *slot = l_val[p0 + k * ld + k];
        }
        Ok(())
    }

    /// Applies all queued ancestor supernode updates intersecting supernode `s`.
    #[expect(
        clippy::indexing_slicing,
        clippy::too_many_arguments,
        reason = "symbolic supernode offsets and row_map indices are validated"
    )]
    pub(super) fn apply_pending_updates(
        l_val: &mut [f64],
        d_vals: &[f64],
        symbolic: &SymbolicFactor,
        geom: SupernodeGeom,
        row_map: &[PackedOpt<PanelSlot>],
        lists: &mut WorkLists,
        panel_buf: &mut PanelScratch,
        flop_acc: &mut u64,
        kd: KernelDispatch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let SupernodeGeom {
            sup: s,
            c0,
            c1,
            w: dst_w,
            ld: dst_ld,
            p0,
            p1,
            ..
        } = geom;
        let sup = &symbolic.supernodes;
        let meta = sup.meta.as_slice();
        let sup_head = lists.sup_head.as_mut_slice();
        let sup_next = lists.sup_next.as_mut_slice();
        let sup_pos = lists.sup_pos.as_mut_slice();
        let mut cur_opt = sup_head[s.index()].take();
        while let Some(cur) = cur_opt {
            let cur_idx = cur.index();
            let next_sup = sup_next[cur_idx].get();
            let pos_start = sup_pos[cur_idx];
            let jm = meta[cur_idx];
            let j_rows = &sup.sup_rows[jm.r0..jm.r1];
            let mut pos_mid = pos_start;
            while pos_mid < j_rows.len() && j_rows[pos_mid].index() < c1 {
                pos_mid += 1;
            }
            let n_diag = pos_mid - pos_start;
            let m_rows = j_rows.len() - pos_start;
            for (idx, &r) in j_rows[pos_start..].iter().enumerate() {
                let lr = row_map[r.index()]
                    .get()
                    .ok_or(Error::DimensionMismatch)?
                    .index();
                if lr >= dst_ld {
                    return Err(Error::DimensionMismatch);
                }
                panel_buf.upd_map[idx] = lr;
            }
            for (idx, &r) in j_rows[pos_start..pos_mid].iter().enumerate() {
                panel_buf.upd_cols[idx] = r.index() - c0;
            }
            let jc0 = jm.c0.index();
            let src_w = jm.c1 - jc0;
            let src_ld = src_w + j_rows.len();
            let (left, right) = l_val.split_at_mut(p0);
            let src = SrcPanelView {
                l_src: &left[jm.p0..jm.p1],
                d_src: &d_vals[jc0..jm.c1],
                src_w,
                src_ld,
                pos_start,
                n_diag,
                m_rows,
            };
            let mut scratch = UpdateScratch {
                upd_map: &panel_buf.upd_map[..m_rows],
                upd_cols: &panel_buf.upd_cols[..n_diag],
                scaled_src: &mut panel_buf.scaled_col[..src_w],
                upd_col: &mut panel_buf.upd_col[..m_rows],
            };
            *flop_acc = flop_acc.saturating_add(src.apply_update(
                &mut right[..p1 - p0],
                dst_w,
                dst_ld,
                &mut scratch,
                kd,
            )?);
            if *flop_acc >= FACTOR_CHARGE_FLUSH_FLOPS {
                let charge = *flop_acc;
                *flop_acc = 0;
                charge_factor_flops(charge, control)?;
            }
            sup_pos[cur_idx] = pos_mid;
            if pos_mid < j_rows.len() {
                let target = *sup
                    .col_to_sup
                    .get(j_rows[pos_mid])
                    .ok_or(Error::DimensionMismatch)?;
                let ts = target.index();
                sup_next[cur_idx] = sup_head[ts];
                sup_head[ts] = PackedOpt::try_from(Some(cur))?;
            }
            cur_opt = next_sup;
        }
        Ok(())
    }
}
