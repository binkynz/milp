//! Single-pass lower-triangle panel assembly and pending-supernode update scheduling for
//! left-looking supernodal `LDL^T`.

use milp_core::util::usize_to_u64;

use super::{SrcPanelView, SupernodePattern, UpdateScratch, apply_supernode_update};
use crate::engine::barrier::cholesky::{CholeskyWork, charge_factor_flops};
use crate::engine::barrier::symbolic::SymbolicFactor;
use crate::engine::types::{Error, FACTOR_CHARGE_FLUSH_FLOPS, RunControl};

/// Named geometry descriptor for one supernode column-major dense panel.
#[derive(Clone, Copy, Debug)]
pub(in crate::engine::barrier) struct SupernodeGeom {
    pub(in crate::engine::barrier) sup: usize,
    pub(in crate::engine::barrier) c0: usize,
    pub(in crate::engine::barrier) c1: usize,
    pub(in crate::engine::barrier) w: usize,
    pub(in crate::engine::barrier) ld: usize,
    pub(in crate::engine::barrier) p0: usize,
    pub(in crate::engine::barrier) p1: usize,
}

pub(in crate::engine::barrier) fn supernode_bounds(
    sup: &SupernodePattern,
    s: usize,
) -> Result<(SupernodeGeom, usize, usize), Error> {
    let s1 = s.saturating_add(1);
    let c0 = *sup.sup_ptr.get(s).ok_or(Error::DimensionMismatch)?;
    let c1 = *sup.sup_ptr.get(s1).ok_or(Error::DimensionMismatch)?;
    let r0 = *sup.sup_row_ptr.get(s).ok_or(Error::DimensionMismatch)?;
    let r1 = *sup.sup_row_ptr.get(s1).ok_or(Error::DimensionMismatch)?;
    let p0 = *sup.panel_ptr.get(s).ok_or(Error::DimensionMismatch)?;
    let p1 = *sup.panel_ptr.get(s1).ok_or(Error::DimensionMismatch)?;
    let w = c1.saturating_sub(c0);
    Ok((
        SupernodeGeom {
            sup: s,
            c0,
            c1,
            w,
            ld: 0,
            p0,
            p1,
        },
        r0,
        r1,
    ))
}

pub(in crate::engine::barrier) fn link_initial_columns(
    symbolic: &SymbolicFactor,
    work: &mut CholeskyWork,
) -> Result<(), Error> {
    let n_cols = symbolic.sparse_col_ptr.len().saturating_sub(1);
    let col_to_sup = &symbolic.supernodes.col_to_sup;
    for j in 0..n_cols {
        let start = *symbolic
            .sparse_col_ptr
            .get(j)
            .ok_or(Error::DimensionMismatch)?;
        let end = *symbolic
            .sparse_col_ptr
            .get(j.saturating_add(1))
            .ok_or(Error::DimensionMismatch)?;
        if start < end {
            let first_row = *symbolic
                .sparse_col_row
                .get(start)
                .ok_or(Error::DimensionMismatch)?;
            let s = *col_to_sup.get(first_row).ok_or(Error::DimensionMismatch)?;
            *work.col_pos.get_mut(j).ok_or(Error::DimensionMismatch)? = start;
            let head = work.col_head.get_mut(s).ok_or(Error::DimensionMismatch)?;
            *work.col_next.get_mut(j).ok_or(Error::DimensionMismatch)? = *head;
            *head = j;
        }
    }
    Ok(())
}

#[expect(
    clippy::indexing_slicing,
    reason = "row_map sized to dim and supernode columns/rows validated at symbolic build"
)]
pub(in crate::engine::barrier) fn set_row_map(
    row_map: &mut [usize],
    c0: usize,
    w: usize,
    off_rows: &[usize],
) -> Result<(), Error> {
    let dim = row_map.len();
    if c0.saturating_add(w) > dim || off_rows.iter().any(|&r| r >= dim) {
        return Err(Error::DimensionMismatch);
    }
    for k in 0..w {
        row_map[c0 + k] = k;
    }
    for (idx, &r) in off_rows.iter().enumerate() {
        row_map[r] = w + idx;
    }
    Ok(())
}

#[expect(
    clippy::indexing_slicing,
    reason = "caller validated row_map bounds via set_row_map"
)]
pub(in crate::engine::barrier) fn clear_row_map(
    row_map: &mut [usize],
    c0: usize,
    w: usize,
    off_rows: &[usize],
) {
    for k in 0..w {
        row_map[c0 + k] = usize::MAX;
    }
    for &r in off_rows {
        row_map[r] = usize::MAX;
    }
}

/// Assembles `A_s D_s A_s^T + reg_d I` into panel `s` visiting every lower-triangle pair once.
#[expect(
    clippy::indexing_slicing,
    reason = "panel, sparse CSC, and row_map indices are validated at entry"
)]
pub(in crate::engine::barrier) fn assemble_panel(
    symbolic: &SymbolicFactor,
    diag_d: &[f64],
    reg_d: f64,
    geom: SupernodeGeom,
    l_val: &mut [f64],
    work: &mut CholeskyWork,
) -> Result<u64, Error> {
    let SupernodeGeom {
        sup: s,
        c0,
        c1,
        w,
        ld,
        p0,
        p1,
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
    let mut flops = 0_u64;
    let mut cur = *work.col_head.get(s).ok_or(Error::DimensionMismatch)?;
    *work.col_head.get_mut(s).ok_or(Error::DimensionMismatch)? = usize::MAX;
    while cur != usize::MAX {
        let next_col = work.col_next[cur];
        let p_start = work.col_pos[cur];
        let p_end = symbolic.sparse_col_ptr[cur + 1];
        let rows = &symbolic.sparse_col_row[p_start..p_end];
        let vals = &symbolic.sparse_col_val[p_start..p_end];
        let mut mid = 0_usize;
        while mid < rows.len() && rows[mid] < c1 {
            mid += 1;
        }
        let dj = diag_d[cur];
        if dj.total_cmp(&0.0).is_ne() {
            for p in 0..mid {
                let lc = rows[p] - c0;
                let dc = dj * vals[p];
                let dst_col = &mut panel[lc * ld..(lc + 1) * ld];
                for (&r, &av) in rows[p..].iter().zip(&vals[p..]) {
                    let lr = work.row_map[r];
                    dst_col[lr] += dc * av;
                }
                flops = flops.saturating_add(usize_to_u64((rows.len() - p).saturating_mul(2)));
            }
        }
        let next_pos = p_start + mid;
        work.col_pos[cur] = next_pos;
        if next_pos < p_end {
            let next_sup = col_to_sup[symbolic.sparse_col_row[next_pos]];
            work.col_next[cur] = work.col_head[next_sup];
            work.col_head[next_sup] = cur;
        }
        cur = next_col;
    }
    Ok(flops)
}

#[expect(
    clippy::indexing_slicing,
    reason = "panel and diag_orig bounds checked at entry"
)]
pub(in crate::engine::barrier) fn save_panel_diag(
    l_val: &[f64],
    p0: usize,
    w: usize,
    ld: usize,
    diag_orig: &mut [f64],
) -> Result<(), Error> {
    if diag_orig.len() < w || l_val.len() < p0.saturating_add(w.saturating_mul(ld)) {
        return Err(Error::DimensionMismatch);
    }
    for k in 0..w {
        diag_orig[k] = l_val[p0 + k * ld + k];
    }
    Ok(())
}

/// Borrowed factor slices updated by [`apply_pending_updates`].
pub(in crate::engine::barrier) struct PanelArrays<'a> {
    pub(in crate::engine::barrier) l_val: &'a mut [f64],
    pub(in crate::engine::barrier) d: &'a [f64],
}

/// Applies all queued ancestor supernode updates intersecting supernode `s`.
#[expect(
    clippy::indexing_slicing,
    reason = "symbolic supernode offsets and row_map indices are validated"
)]
pub(in crate::engine::barrier) fn apply_pending_updates(
    symbolic: &SymbolicFactor,
    geom: SupernodeGeom,
    arrays: PanelArrays<'_>,
    work: &mut CholeskyWork,
    flop_acc: &mut u64,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    let PanelArrays { l_val, d } = arrays;
    let SupernodeGeom {
        sup: s,
        c0,
        c1,
        w: dst_w,
        ld: dst_ld,
        p0,
        p1,
    } = geom;
    let sup = &symbolic.supernodes;
    let mut cur = *work.sup_head.get(s).ok_or(Error::DimensionMismatch)?;
    *work.sup_head.get_mut(s).ok_or(Error::DimensionMismatch)? = usize::MAX;
    while cur != usize::MAX {
        let next_sup = work.sup_next[cur];
        let pos_start = work.sup_pos[cur];
        let jr0 = sup.sup_row_ptr[cur];
        let jr1 = sup.sup_row_ptr[cur + 1];
        let j_rows = &sup.sup_rows[jr0..jr1];
        let mut pos_mid = pos_start;
        while pos_mid < j_rows.len() && j_rows[pos_mid] < c1 {
            pos_mid += 1;
        }
        let n_diag = pos_mid - pos_start;
        let m_rows = j_rows.len() - pos_start;
        for (idx, &r) in j_rows[pos_start..].iter().enumerate() {
            let lr = work.row_map[r];
            if lr >= dst_ld {
                return Err(Error::DimensionMismatch);
            }
            work.upd_map[idx] = lr;
        }
        for (idx, &r) in j_rows[pos_start..pos_mid].iter().enumerate() {
            work.upd_cols[idx] = r - c0;
        }
        let jc0 = sup.sup_ptr[cur];
        let jc1 = sup.sup_ptr[cur + 1];
        let src_w = jc1 - jc0;
        let src_ld = src_w + j_rows.len();
        let jp0 = sup.panel_ptr[cur];
        let jp1 = sup.panel_ptr[cur + 1];
        let (left, right) = l_val.split_at_mut(p0);
        let src = SrcPanelView {
            l_src: &left[jp0..jp1],
            d_src: &d[jc0..jc1],
            src_w,
            src_ld,
            pos_start,
            n_diag,
            m_rows,
        };
        let mut scratch = UpdateScratch {
            upd_map: &work.upd_map[..m_rows],
            upd_cols: &work.upd_cols[..n_diag],
            scaled_src: &mut work.scaled_col[..src_w],
            upd_col: &mut work.upd_col[..m_rows],
        };
        *flop_acc = flop_acc.saturating_add(apply_supernode_update(
            &src,
            &mut right[..p1 - p0],
            dst_w,
            dst_ld,
            &mut scratch,
        )?);
        if *flop_acc >= FACTOR_CHARGE_FLUSH_FLOPS {
            let charge = *flop_acc;
            *flop_acc = 0;
            charge_factor_flops(charge, control)?;
        }
        work.sup_pos[cur] = pos_mid;
        if pos_mid < j_rows.len() {
            let target = sup.col_to_sup[j_rows[pos_mid]];
            work.sup_next[cur] = work.sup_head[target];
            work.sup_head[target] = cur;
        }
        cur = next_sup;
    }
    Ok(())
}
