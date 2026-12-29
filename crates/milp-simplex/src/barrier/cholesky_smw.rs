//! Dense Sherman-Morrison-Woodbury (SMW) complement for columns split out of the sparse
//! barrier normal equations: `W = M_s^{-1} A_d` and `C = D_d^{-1} + A_d^T W = L_c D_c L_c^T`.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::util::{f64_max, f64_min, usize_to_u64};

use super::cholesky::{CholeskyWork, FactorStatus};
use super::ordering::charge_if_large;
use super::standard::StandardForm;
use super::symbolic::SymbolicFactor;
use crate::types::{Error, RunControl};

/// Dense Sherman-Morrison-Woodbury complement stored in flat column-major buffers.
#[derive(Clone, Debug)]
pub(super) struct DenseSmw {
    kd: usize,
    dim: usize,
    w_cols: Vec<f64>,
    l_dense: Vec<f64>,
    d_inv: Vec<f64>,
}

impl DenseSmw {
    /// Allocates SMW buffers when `symbolic.dense.cols` is non-empty.
    #[must_use]
    pub(super) fn new(symbolic: &SymbolicFactor) -> Option<Self> {
        let kd = symbolic.dense.cols().len();
        let dim = symbolic.dim;
        (kd > 0).then(|| Self {
            kd,
            dim,
            w_cols: vec![0.0; kd.saturating_mul(dim)],
            l_dense: vec![0.0; kd.saturating_mul(kd)],
            d_inv: vec![0.0; kd],
        })
    }

    /// Assembles `W = M_s^{-1} A_d` and factors `C = D_d^{-1} + A_d^T W = L_c D_c L_c^T`.
    #[expect(
        clippy::too_many_arguments,
        reason = "disjoint borrows avoid packing scratch buffers into factor state"
    )]
    pub(super) fn build(
        &mut self,
        std_lp: &StandardForm,
        symbolic: &SymbolicFactor,
        diag_d: &[f64],
        pivot_floor: f64,
        work: &mut CholeskyWork,
        solve_sparse: impl Fn(&[f64], &mut [f64], &mut [f64]) -> Result<(), Error>,
        control: &mut RunControl<'_>,
    ) -> Result<FactorStatus, Error> {
        let kd = self.kd;
        let dim = self.dim;
        for (a, &col_idx) in symbolic.dense.cols().iter().enumerate() {
            let dj = *diag_d.get(col_idx).ok_or(Error::DimensionMismatch)?;
            if !dj.is_finite() || dj.total_cmp(&0.0).is_le() {
                return Ok(FactorStatus::Singular);
            }
            work.smw_rhs.fill(0.0);
            let (rows, vals) = std_lp.col(col_idx)?;
            for (&r, &v) in rows.iter().zip(vals) {
                *work
                    .smw_rhs
                    .get_mut(r.index())
                    .ok_or(Error::DimensionMismatch)? = v;
            }
            let start = a.saturating_mul(dim);
            let w_col = self
                .w_cols
                .get_mut(start..start.saturating_add(dim))
                .ok_or(Error::DimensionMismatch)?;
            solve_sparse(&work.smw_rhs, w_col, &mut work.tmp)?;
            if !control.charge_ops(
                CounterFamily::Factorisation,
                Ops::new(usize_to_u64(symbolic.l_nnz().saturating_mul(2).max(dim))),
            ) {
                return Err(Error::LimitReached);
            }
        }

        // Assemble symmetric complement C = D_d^{-1} + A_d^T W in lower triangle of l_dense.
        self.l_dense.fill(0.0);
        let mut ops_acc = 0_u64;
        for (a, &col_a) in symbolic.dense.cols().iter().enumerate() {
            let da = *diag_d.get(col_a).ok_or(Error::DimensionMismatch)?;
            let (rows_a, vals_a) = std_lp.col(col_a)?;
            let row_ops = usize_to_u64(rows_a.len().max(1));
            for b in 0..=a {
                let start_b = b.saturating_mul(dim);
                let w_b = self
                    .w_cols
                    .get(start_b..start_b.saturating_add(dim))
                    .ok_or(Error::DimensionMismatch)?;
                let mut acc = if a == b { 1.0 / da } else { 0.0 };
                for (&r, &va) in rows_a.iter().zip(vals_a) {
                    acc += va * (*w_b.get(r.index()).ok_or(Error::DimensionMismatch)?);
                }
                *self
                    .l_dense
                    .get_mut(a.saturating_mul(kd).saturating_add(b))
                    .ok_or(Error::DimensionMismatch)? = acc;
                ops_acc = ops_acc.saturating_add(row_ops);
                charge_if_large(&mut ops_acc, 2048, CounterFamily::Factorisation, control)?;
            }
        }

        // Dense LDL^T of C (in-place lower triangle).
        let mut num_shifts = 0_usize;
        let mut max_shift = 0.0_f64;
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;
        for j in 0..kd {
            let diag_raw = *self
                .l_dense
                .get(j.saturating_mul(kd).saturating_add(j))
                .ok_or(Error::DimensionMismatch)?;
            let mut sum = diag_raw;
            for k in 0..j {
                let l_jk = *self
                    .l_dense
                    .get(j.saturating_mul(kd).saturating_add(k))
                    .ok_or(Error::DimensionMismatch)?;
                let inv_dk = *self.d_inv.get(k).ok_or(Error::DimensionMismatch)?;
                if inv_dk == 0.0 {
                    return Ok(FactorStatus::Singular);
                }
                sum -= (l_jk * l_jk) / inv_dk;
            }
            ops_acc = ops_acc.saturating_add(usize_to_u64(j.max(1)));
            charge_if_large(&mut ops_acc, 2048, CounterFamily::Factorisation, control)?;
            if !sum.is_finite() {
                return Ok(FactorStatus::Singular);
            }
            let min_piv = f64_max(pivot_floor, 1e-14 * diag_raw.abs());
            if sum.total_cmp(&min_piv).is_le() {
                if min_piv.total_cmp(&0.0).is_le() {
                    return Ok(FactorStatus::Singular);
                }
                num_shifts = num_shifts.saturating_add(1);
                max_shift = f64_max(max_shift, (min_piv - sum).abs());
                sum = min_piv;
            }
            let inv_sum = 1.0 / sum;
            if sum.total_cmp(&0.0).is_le() || !inv_sum.is_finite() {
                return Ok(FactorStatus::Singular);
            }
            *self.d_inv.get_mut(j).ok_or(Error::DimensionMismatch)? = inv_sum;
            min_diag = f64_min(min_diag, sum);
            max_diag = f64_max(max_diag, sum);
            let col_ops = usize_to_u64(j.max(1));
            for i in j.saturating_add(1)..kd {
                let mut acc = *self
                    .l_dense
                    .get(i.saturating_mul(kd).saturating_add(j))
                    .ok_or(Error::DimensionMismatch)?;
                for k in 0..j {
                    let row_l = *self
                        .l_dense
                        .get(i.saturating_mul(kd).saturating_add(k))
                        .ok_or(Error::DimensionMismatch)?;
                    let col_l = *self
                        .l_dense
                        .get(j.saturating_mul(kd).saturating_add(k))
                        .ok_or(Error::DimensionMismatch)?;
                    let inv_dk = *self.d_inv.get(k).ok_or(Error::DimensionMismatch)?;
                    acc -= (row_l * col_l) / inv_dk;
                }
                let l_ij = acc / sum;
                if !l_ij.is_finite() {
                    return Ok(FactorStatus::Singular);
                }
                *self
                    .l_dense
                    .get_mut(i.saturating_mul(kd).saturating_add(j))
                    .ok_or(Error::DimensionMismatch)? = l_ij;
                ops_acc = ops_acc.saturating_add(col_ops);
                charge_if_large(&mut ops_acc, 2048, CounterFamily::Factorisation, control)?;
            }
        }
        if ops_acc > 0 && !control.charge_ops(CounterFamily::Factorisation, Ops::new(ops_acc)) {
            return Err(Error::LimitReached);
        }
        Ok(FactorStatus::Ok {
            num_shifts,
            max_shift,
            min_diag,
            max_diag,
        })
    }

    /// Applies the SMW correction `out -= W C^{-1} A_d^T out`.
    pub(super) fn apply(
        &self,
        std_lp: &StandardForm,
        symbolic: &SymbolicFactor,
        out: &mut [f64],
        work: &mut CholeskyWork,
    ) -> Result<(), Error> {
        let kd = self.kd;
        let dim = self.dim;
        for (a, &col_idx) in symbolic.dense.cols().iter().enumerate() {
            let (rows, vals) = std_lp.col(col_idx)?;
            let mut acc = 0.0_f64;
            for (&r, &v) in rows.iter().zip(vals) {
                acc += v * (*out.get(r.index()).ok_or(Error::DimensionMismatch)?);
            }
            *work.smw_t.get_mut(a).ok_or(Error::DimensionMismatch)? = acc;
        }
        for i in 0..kd {
            let mut acc = *work.smw_t.get(i).ok_or(Error::DimensionMismatch)?;
            for k in 0..i {
                let l_ik = *self
                    .l_dense
                    .get(i.saturating_mul(kd).saturating_add(k))
                    .ok_or(Error::DimensionMismatch)?;
                acc -= l_ik * (*work.smw_u.get(k).ok_or(Error::DimensionMismatch)?);
            }
            *work.smw_u.get_mut(i).ok_or(Error::DimensionMismatch)? = acc;
        }
        for i in 0..kd {
            let u = work.smw_u.get_mut(i).ok_or(Error::DimensionMismatch)?;
            *u *= *self.d_inv.get(i).ok_or(Error::DimensionMismatch)?;
        }
        for i in (0..kd).rev() {
            let mut acc = *work.smw_u.get(i).ok_or(Error::DimensionMismatch)?;
            for k in i.saturating_add(1)..kd {
                let l_ki = *self
                    .l_dense
                    .get(k.saturating_mul(kd).saturating_add(i))
                    .ok_or(Error::DimensionMismatch)?;
                acc -= l_ki * (*work.smw_u.get(k).ok_or(Error::DimensionMismatch)?);
            }
            *work.smw_u.get_mut(i).ok_or(Error::DimensionMismatch)? = acc;
        }
        for a in 0..kd {
            let ua = *work.smw_u.get(a).ok_or(Error::DimensionMismatch)?;
            if ua == 0.0 {
                continue;
            }
            let start = a.saturating_mul(dim);
            let w_col = self
                .w_cols
                .get(start..start.saturating_add(dim))
                .ok_or(Error::DimensionMismatch)?;
            for (dst, &wv) in out.iter_mut().zip(w_col) {
                *dst -= wv * ua;
            }
        }
        Ok(())
    }
}
