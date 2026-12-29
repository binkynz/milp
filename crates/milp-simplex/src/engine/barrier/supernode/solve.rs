//! Single- and multi-RHS supernodal triangular solves in pure safe Rust.

use super::super::symbolic::SymbolicFactor;
use crate::engine::types::Error;

/// Maximum number of RHS columns solved together to amortize `L` panel memory traffic.
pub(in crate::engine::barrier) const RHS_BATCH: usize = 8;

/// Solves a single RHS against the supernodal `LDL^T` factor.
#[expect(
    clippy::indexing_slicing,
    reason = "dimensions validated at entry and symbolic panel ranges are strictly in bounds"
)]
pub(in crate::engine::barrier) fn solve_supernodal_single(
    symbolic: &SymbolicFactor,
    l_val: &[f64],
    d_inv: &[f64],
    rhs: &[f64],
    out: &mut [f64],
    tmp: &mut [f64],
) -> Result<(), Error> {
    let dim = symbolic.dim;
    let sup = &symbolic.supernodes;
    let perm = symbolic.ordering.perm();
    if rhs.len() != dim
        || out.len() != dim
        || tmp.len() != dim
        || d_inv.len() != dim
        || l_val.len() != sup.panel_nnz()
    {
        return Err(Error::DimensionMismatch);
    }
    for (slot, &old_i) in tmp.iter_mut().zip(perm) {
        *slot = *rhs.get(old_i).ok_or(Error::DimensionMismatch)?;
    }
    let n_sup = sup.count();
    for s in 0..n_sup {
        let (c0, c1) = (sup.sup_ptr[s], sup.sup_ptr[s + 1]);
        let w = c1 - c0;
        let off_rows = &sup.sup_rows[sup.sup_row_ptr[s]..sup.sup_row_ptr[s + 1]];
        let ld = w + off_rows.len();
        let panel = &l_val[sup.panel_ptr[s]..sup.panel_ptr[s + 1]];
        for k in 0..w {
            let zk = tmp[c0 + k];
            if zk.total_cmp(&0.0).is_eq() {
                continue;
            }
            let col = &panel[k * ld..(k + 1) * ld];
            for i in k + 1..w {
                tmp[c0 + i] -= col[i] * zk;
            }
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                tmp[row] -= lv * zk;
            }
        }
    }
    for (slot, &inv_d) in tmp.iter_mut().zip(d_inv) {
        *slot *= inv_d;
    }
    for s in (0..n_sup).rev() {
        let (c0, c1) = (sup.sup_ptr[s], sup.sup_ptr[s + 1]);
        let w = c1 - c0;
        let off_rows = &sup.sup_rows[sup.sup_row_ptr[s]..sup.sup_row_ptr[s + 1]];
        let ld = w + off_rows.len();
        let panel = &l_val[sup.panel_ptr[s]..sup.panel_ptr[s + 1]];
        for k in (0..w).rev() {
            let col = &panel[k * ld..(k + 1) * ld];
            let mut xk = tmp[c0 + k];
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                xk -= lv * tmp[row];
            }
            for i in k + 1..w {
                xk -= col[i] * tmp[c0 + i];
            }
            tmp[c0 + k] = xk;
        }
    }
    for (&val, &old_i) in tmp.iter().zip(perm) {
        *out.get_mut(old_i).ok_or(Error::DimensionMismatch)? = val;
    }
    Ok(())
}

/// Solves up to [`RHS_BATCH`] RHS columns simultaneously so each `L` panel is streamed once.
#[expect(
    clippy::indexing_slicing,
    reason = "dimensions validated at entry and symbolic panel ranges are strictly in bounds"
)]
pub(in crate::engine::barrier) fn solve_supernodal_batch(
    symbolic: &SymbolicFactor,
    l_val: &[f64],
    d_inv: &[f64],
    batch: &mut [[f64; RHS_BATCH]],
    active: usize,
) -> Result<(), Error> {
    let dim = symbolic.dim;
    let sup = &symbolic.supernodes;
    if batch.len() != dim
        || d_inv.len() != dim
        || l_val.len() != sup.panel_nnz()
        || active == 0
        || active > RHS_BATCH
    {
        return Err(Error::DimensionMismatch);
    }
    let n_sup = sup.count();
    for s in 0..n_sup {
        let (c0, c1) = (sup.sup_ptr[s], sup.sup_ptr[s + 1]);
        let w = c1 - c0;
        let off_rows = &sup.sup_rows[sup.sup_row_ptr[s]..sup.sup_row_ptr[s + 1]];
        let ld = w + off_rows.len();
        let panel = &l_val[sup.panel_ptr[s]..sup.panel_ptr[s + 1]];
        for k in 0..w {
            let zk = batch[c0 + k];
            let col = &panel[k * ld..(k + 1) * ld];
            for i in k + 1..w {
                sub_lane_scaled(&mut batch[c0 + i], &zk, col[i], active);
            }
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                sub_lane_scaled(&mut batch[row], &zk, lv, active);
            }
        }
    }
    for (dst, &inv_d) in batch.iter_mut().zip(d_inv) {
        for slot in &mut dst[..active] {
            *slot *= inv_d;
        }
    }
    for s in (0..n_sup).rev() {
        let (c0, c1) = (sup.sup_ptr[s], sup.sup_ptr[s + 1]);
        let w = c1 - c0;
        let off_rows = &sup.sup_rows[sup.sup_row_ptr[s]..sup.sup_row_ptr[s + 1]];
        let ld = w + off_rows.len();
        let panel = &l_val[sup.panel_ptr[s]..sup.panel_ptr[s + 1]];
        for k in (0..w).rev() {
            let col = &panel[k * ld..(k + 1) * ld];
            let mut xk = batch[c0 + k];
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                sub_lane_scaled(&mut xk, &batch[row], lv, active);
            }
            for i in k + 1..w {
                sub_lane_scaled(&mut xk, &batch[c0 + i], col[i], active);
            }
            batch[c0 + k] = xk;
        }
    }
    Ok(())
}

#[expect(
    clippy::indexing_slicing,
    reason = "active <= RHS_BATCH checked at entry"
)]
#[inline]
fn sub_lane_scaled(dst: &mut [f64; RHS_BATCH], src: &[f64; RHS_BATCH], lv: f64, active: usize) {
    for lane in 0..active {
        dst[lane] -= lv * src[lane];
    }
}
