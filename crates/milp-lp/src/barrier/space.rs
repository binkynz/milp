//! Homogeneous self-dual (HSD) iterate vectors, residual computation, complementarity `mu`,
//! and single-pass normal-equations RHS assembly with hoisted safe-SIMD kernels.

use milp_core::coord::LpRow;
use milp_core::index::{IndexVec, TableKind};
use milp_core::kernel::KernelDispatch;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min};

use super::standard::{BoxIdx, StandardForm, StdCol, VarKind};
use crate::error::{Error, Stage};

/// Strictly interior HSD primal/dual/homogenizing state.
#[derive(Clone, Debug)]
pub(crate) struct HsdPoint {
    pub(crate) x: IndexVec<StdCol, f64>,
    pub(crate) w: IndexVec<BoxIdx, f64>,
    pub(crate) y: IndexVec<LpRow, f64>,
    pub(crate) z: IndexVec<StdCol, f64>,
    pub(crate) v: IndexVec<BoxIdx, f64>,
    pub(crate) tau: f64,
    pub(crate) kappa: f64,
}

impl HsdPoint {
    /// Deterministic strictly positive starting point scaled safely from problem norms.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] or [`Error::Capacity`] if indices are invalid.
    pub(super) fn initial(std_lp: &StandardForm) -> Result<Self, Error> {
        let cols = std_lp.col_count();
        let rows = std_lp.row_count;
        let boxed = std_lp.boxed_count();

        let scale_x = f64_min(f64_max((1.0 + std_lp.b_norm).sqrt(), 1.0), 1e3);
        let scale_z = f64_min(f64_max((1.0 + std_lp.c_norm).sqrt(), 1.0), 1e3);

        let mut x: IndexVec<StdCol, f64> = IndexVec::try_constant(cols, 0.0_f64)?;
        let mut w: IndexVec<BoxIdx, f64> = IndexVec::try_constant(boxed, 0.0_f64)?;
        let mut z: IndexVec<StdCol, f64> = IndexVec::try_constant(cols, 0.0_f64)?;
        let v: IndexVec<BoxIdx, f64> = IndexVec::try_constant(boxed, scale_z)?;

        for ((&kind, xj), zj) in std_lp
            .kinds
            .as_slice()
            .iter()
            .zip(x.as_mut_slice())
            .zip(z.as_mut_slice())
        {
            match kind {
                VarKind::Lower => {
                    *xj = scale_x;
                    *zj = scale_z;
                }
                VarKind::Boxed { upper, box_idx } => {
                    let half = 0.5 * upper;
                    let init_x = if scale_x.total_cmp(&half).is_lt() {
                        scale_x
                    } else {
                        half
                    };
                    *xj = init_x;
                    *w.get_mut(box_idx).ok_or(Error::DimensionMismatch)? = upper - init_x;
                    *zj = scale_z;
                }
                VarKind::Free => {
                    *xj = 0.0;
                    *zj = 0.0;
                }
            }
        }

        Ok(Self {
            x,
            w,
            y: IndexVec::try_constant(rows, 0.0_f64)?,
            z,
            v,
            tau: 1.0,
            kappa: scale_x * scale_z,
        })
    }

    /// Number of complementarity pairs `(x_j z_j)`, `(w_k v_k)`, and `(tau kappa)`.
    #[must_use]
    pub(super) fn comp_count(std_lp: &StandardForm) -> usize {
        let lb = std_lp
            .kinds
            .as_slice()
            .iter()
            .filter(|k| !matches!(k, VarKind::Free))
            .count();
        lb.saturating_add(std_lp.boxed_count()).saturating_add(1)
    }

    /// Computes complementarity average `mu` and verifies all barrier variables are finite.
    pub(super) fn complementarity(
        &self,
        std_lp: &StandardForm,
        kd: KernelDispatch,
    ) -> Result<f64, Error> {
        let mut sum = self.tau * self.kappa;
        for (&kind, (&xj, &zj)) in std_lp
            .kinds
            .as_slice()
            .iter()
            .zip(self.x.as_slice().iter().zip(self.z.as_slice()))
        {
            if !matches!(kind, VarKind::Free) {
                sum += xj * zj;
            }
        }
        sum += kd.dot_det(self.w.as_slice(), self.v.as_slice());
        let count = Self::comp_count(std_lp);
        let mu = sum / f64::from(TableKind::IndexTable.check_u32(count)?);
        if !mu.is_finite() || mu.total_cmp(&0.0).is_lt() {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        Ok(mu)
    }
}

/// Reusable residual buffers and summary norms for one HSD iterate.
#[derive(Clone, Debug)]
pub(crate) struct HsdResiduals {
    pub(crate) r_p: IndexVec<LpRow, f64>,
    pub(crate) r_d: IndexVec<StdCol, f64>,
    pub(crate) r_u: IndexVec<BoxIdx, f64>,
    pub(crate) r_g: f64,
    pub(crate) p_norm: f64,
    pub(crate) d_norm: f64,
    pub(crate) u_norm: f64,
    pub(crate) mu: f64,
}

impl HsdResiduals {
    /// Allocates reusable residual buffers sized for `std_lp`.
    #[must_use]
    pub(crate) fn new(std_lp: &StandardForm) -> Self {
        Self {
            r_p: IndexVec::constant(std_lp.row_count, 0.0_f64),
            r_d: IndexVec::constant(std_lp.col_count(), 0.0_f64),
            r_u: IndexVec::constant(std_lp.boxed_count(), 0.0_f64),
            r_g: 0.0,
            p_norm: 0.0,
            d_norm: 0.0,
            u_norm: 0.0,
            mu: 0.0,
        }
    }

    /// Evaluates `r_p = tau*b - A*x`, `r_d = tau*c - A^T*y - z + I_B^T*v`,
    /// `r_u = tau*u - I_B*x - w`, `r_g = kappa + c^T*x - b^T*y + u^T*v`, and `mu`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] or [`Error::NumericalFailure`] on non-finite state.
    pub(crate) fn evaluate(
        &mut self,
        std_lp: &StandardForm,
        pt: &HsdPoint,
        kd: KernelDispatch,
    ) -> Result<(), Error> {
        let tau = pt.tau;

        // r_p = tau * b - A * x
        if self.r_p.len() != std_lp.rhs.len() {
            return Err(Error::DimensionMismatch);
        }
        self.r_p
            .as_mut_slice()
            .copy_from_slice(std_lp.rhs.as_slice());
        kd.scale_slice(self.r_p.as_mut_slice(), tau);

        // r_d = tau * c - A^T * y - z (+ v for boxed)
        for (j, (((dst, &c), &zj), &kind)) in self
            .r_d
            .as_mut_slice()
            .iter_mut()
            .zip(std_lp.costs.as_slice())
            .zip(pt.z.as_slice())
            .zip(std_lp.kinds.as_slice())
            .enumerate()
        {
            let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
            let mut val = tau * c;
            if let VarKind::Boxed { box_idx, .. } = kind {
                val += *pt.v.get(box_idx).ok_or(Error::DimensionMismatch)?;
            }
            if !matches!(kind, VarKind::Free) {
                val -= zj;
            }
            let (rows, coeffs) = std_lp.col(std_col)?;
            let xj = *pt.x.get(std_col).ok_or(Error::DimensionMismatch)?;
            for (&r, &a) in rows.iter().zip(coeffs) {
                let yr = *pt.y.get(r).ok_or(Error::DimensionMismatch)?;
                val -= a * yr;
                let rp = self.r_p.get_mut(r).ok_or(Error::DimensionMismatch)?;
                *rp -= a * xj;
            }
            *dst = val;
        }

        // r_u = tau * u - x_B - w
        let mut u_peak = Peak::ZERO;
        let mut uv_dot = 0.0_f64;
        for ((box_idx, bv), (&wk, &vk)) in std_lp
            .boxed
            .iter()
            .zip(pt.w.as_slice().iter().zip(pt.v.as_slice()))
        {
            let xj = *pt.x.get(bv.col).ok_or(Error::DimensionMismatch)?;
            let val = tau * bv.upper - xj - wk;
            *self.r_u.get_mut(box_idx).ok_or(Error::DimensionMismatch)? = val;
            u_peak.raise(val.abs());
            uv_dot += bv.upper * vk;
        }

        let mut p_peak = Peak::ZERO;
        for &rp in self.r_p.as_slice() {
            p_peak.raise(rp.abs());
        }
        let mut d_peak = Peak::ZERO;
        for &rd in self.r_d.as_slice() {
            d_peak.raise(rd.abs());
        }
        let by_dot = kd.dot_det(std_lp.rhs.as_slice(), pt.y.as_slice());
        let cx_dot = kd.dot_det(std_lp.costs.as_slice(), pt.x.as_slice());

        self.r_g = pt.kappa + cx_dot - by_dot + uv_dot;
        self.p_norm = p_peak.get();
        self.d_norm = d_peak.get();
        self.u_norm = u_peak.get();
        self.mu = pt.complementarity(std_lp, kd)?;

        if !self.r_g.is_finite()
            || !self.p_norm.is_finite()
            || !self.d_norm.is_finite()
            || !self.u_norm.is_finite()
        {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        Ok(())
    }
}

/// Computes `out = A * (diag_d * (A^T * x)) + reg_d * x` directly from unfactored `std_lp`.
pub(crate) fn apply_normal_op(
    std_lp: &StandardForm,
    diag_d: &[f64],
    reg_d: f64,
    x: &[f64],
    out: &mut [f64],
    kd: KernelDispatch,
) -> Result<(), Error> {
    if out.len() != x.len() {
        return Err(Error::DimensionMismatch);
    }
    out.copy_from_slice(x);
    kd.scale_slice(out, reg_d);
    for (j, &dj) in diag_d.iter().enumerate() {
        let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
        let (rows, coeffs) = std_lp.col(std_col)?;
        let mut atx = 0.0_f64;
        for (&r, &a) in rows.iter().zip(coeffs) {
            atx += a * (*x.get(r.index()).ok_or(Error::DimensionMismatch)?);
        }
        let s = dj * atx;
        if s == 0.0 {
            continue;
        }
        for (&r, &a) in rows.iter().zip(coeffs) {
            let slot = out.get_mut(r.index()).ok_or(Error::DimensionMismatch)?;
            *slot += a * s;
        }
    }
    Ok(())
}

/// Computes `rhs = base_p + A * (diag_d * vec_d)` in a single pass.
pub(super) fn assemble_normal_rhs(
    std_lp: &StandardForm,
    base_p: &IndexVec<LpRow, f64>,
    diag_d: &IndexVec<StdCol, f64>,
    vec_d: &IndexVec<StdCol, f64>,
    out: &mut IndexVec<LpRow, f64>,
) -> Result<(), Error> {
    if out.len() != base_p.len() {
        return Err(Error::DimensionMismatch);
    }
    out.as_mut_slice().copy_from_slice(base_p.as_slice());
    for (j, (&dj, &vj)) in diag_d.as_slice().iter().zip(vec_d.as_slice()).enumerate() {
        let s = dj * vj;
        if s == 0.0 {
            continue;
        }
        let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
        let (rows, coeffs) = std_lp.col(std_col)?;
        for (&r, &a) in rows.iter().zip(coeffs) {
            let slot = out.get_mut(r).ok_or(Error::DimensionMismatch)?;
            *slot += a * s;
        }
    }
    Ok(())
}
