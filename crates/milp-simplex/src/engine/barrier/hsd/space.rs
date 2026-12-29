//! Homogeneous self-dual (HSD) iterate vectors, residual computation, complementarity `mu`,
//! and single-pass normal-equations RHS assembly.

use milp_core::index::TableKind;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min};

use crate::engine::barrier::standard::{StandardForm, VarKind};
use crate::engine::types::{Error, Stage, checked_u32};

/// Strictly interior HSD primal/dual/homogenizing state.
#[derive(Clone, Debug)]
pub(in crate::engine::barrier) struct HsdPoint {
    pub(in crate::engine::barrier) x: Vec<f64>,
    pub(in crate::engine::barrier) w: Vec<f64>,
    pub(in crate::engine::barrier) y: Vec<f64>,
    pub(in crate::engine::barrier) z: Vec<f64>,
    pub(in crate::engine::barrier) v: Vec<f64>,
    pub(in crate::engine::barrier) tau: f64,
    pub(in crate::engine::barrier) kappa: f64,
}

impl HsdPoint {
    /// Deterministic strictly positive starting point scaled safely from problem norms.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if any boxed variable index is out of bounds.
    pub(in crate::engine::barrier) fn initial(std_lp: &StandardForm) -> Result<Self, Error> {
        let cols = std_lp.col_count();
        let rows = std_lp.row_count;
        let boxed = std_lp.boxed_count();

        let scale_x = f64_min(f64_max((1.0 + std_lp.b_norm).sqrt(), 1.0), 1e3);
        let scale_z = f64_min(f64_max((1.0 + std_lp.c_norm).sqrt(), 1.0), 1e3);

        let mut x = vec![0.0_f64; cols];
        let mut w = vec![0.0_f64; boxed];
        let mut z = vec![0.0_f64; cols];
        let v = vec![scale_z; boxed];

        for ((&kind, xj), zj) in std_lp.kinds.iter().zip(&mut x).zip(&mut z) {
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
            y: vec![0.0_f64; rows],
            z,
            v,
            tau: 1.0,
            kappa: scale_x * scale_z,
        })
    }

    /// Number of complementarity pairs `(x_j z_j)`, `(w_k v_k)`, and `(tau kappa)`.
    #[must_use]
    pub(in crate::engine::barrier) fn comp_count(std_lp: &StandardForm) -> usize {
        let lb = std_lp
            .kinds
            .iter()
            .filter(|k| !matches!(k, VarKind::Free))
            .count();
        lb.saturating_add(std_lp.boxed_count()).saturating_add(1)
    }

    /// Computes complementarity average `mu` and verifies all barrier variables are finite.
    pub(in crate::engine::barrier) fn complementarity(
        &self,
        std_lp: &StandardForm,
    ) -> Result<f64, Error> {
        let mut sum = self.tau * self.kappa;
        for (&kind, (&xj, &zj)) in std_lp.kinds.iter().zip(self.x.iter().zip(&self.z)) {
            if !matches!(kind, VarKind::Free) {
                sum += xj * zj;
            }
        }
        for (&wk, &vk) in self.w.iter().zip(&self.v) {
            sum += wk * vk;
        }
        let count = Self::comp_count(std_lp);
        let mu = sum / f64::from(checked_u32(count, TableKind::IndexTable)?);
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
pub(in crate::engine::barrier) struct HsdResiduals {
    pub(in crate::engine::barrier) r_p: Vec<f64>,
    pub(in crate::engine::barrier) r_d: Vec<f64>,
    pub(in crate::engine::barrier) r_u: Vec<f64>,
    pub(in crate::engine::barrier) r_g: f64,
    pub(in crate::engine::barrier) p_norm: f64,
    pub(in crate::engine::barrier) d_norm: f64,
    pub(in crate::engine::barrier) u_norm: f64,
    pub(in crate::engine::barrier) mu: f64,
}

impl HsdResiduals {
    /// Allocates reusable residual buffers sized for `std_lp`.
    #[must_use]
    pub(in crate::engine::barrier) fn new(std_lp: &StandardForm) -> Self {
        Self {
            r_p: vec![0.0_f64; std_lp.row_count],
            r_d: vec![0.0_f64; std_lp.col_count()],
            r_u: vec![0.0_f64; std_lp.boxed_count()],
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
    pub(in crate::engine::barrier) fn evaluate(
        &mut self,
        std_lp: &StandardForm,
        pt: &HsdPoint,
    ) -> Result<(), Error> {
        let tau = pt.tau;

        // r_p = tau * b - A * x
        for (dst, &b) in self.r_p.iter_mut().zip(&std_lp.rhs) {
            *dst = tau * b;
        }
        // r_d = tau * c - A^T * y - z (+ v for boxed)
        for (j, (((dst, &c), &zj), &kind)) in self
            .r_d
            .iter_mut()
            .zip(&std_lp.costs)
            .zip(&pt.z)
            .zip(&std_lp.kinds)
            .enumerate()
        {
            let mut val = tau * c;
            if let VarKind::Boxed { box_idx, .. } = kind {
                val += *pt.v.get(box_idx).ok_or(Error::DimensionMismatch)?;
            }
            if !matches!(kind, VarKind::Free) {
                val -= zj;
            }
            let (rows, coeffs) = std_lp.col(j)?;
            let xj = *pt.x.get(j).ok_or(Error::DimensionMismatch)?;
            for (&r, &a) in rows.iter().zip(coeffs) {
                let ri = r.index();
                let yr = *pt.y.get(ri).ok_or(Error::DimensionMismatch)?;
                val -= a * yr;
                let rp = self.r_p.get_mut(ri).ok_or(Error::DimensionMismatch)?;
                *rp -= a * xj;
            }
            *dst = val;
        }

        // r_u = tau * u - x_B - w
        let mut u_peak = Peak::ZERO;
        let mut uv_dot = 0.0_f64;
        for (k, ((&col_idx, &uk), (&wk, &vk))) in std_lp
            .boxed_cols
            .iter()
            .zip(&std_lp.boxed_upper)
            .zip(pt.w.iter().zip(&pt.v))
            .enumerate()
        {
            let xj = *pt.x.get(col_idx).ok_or(Error::DimensionMismatch)?;
            let val = tau * uk - xj - wk;
            *self.r_u.get_mut(k).ok_or(Error::DimensionMismatch)? = val;
            u_peak.raise(val.abs());
            uv_dot += uk * vk;
        }

        let mut p_peak = Peak::ZERO;
        let mut by_dot = 0.0_f64;
        for (&rp, (&b, &y)) in self.r_p.iter().zip(std_lp.rhs.iter().zip(&pt.y)) {
            p_peak.raise(rp.abs());
            by_dot += b * y;
        }
        let mut d_peak = Peak::ZERO;
        let mut cx_dot = 0.0_f64;
        for (&rd, (&c, &x)) in self.r_d.iter().zip(std_lp.costs.iter().zip(&pt.x)) {
            d_peak.raise(rd.abs());
            cx_dot += c * x;
        }

        self.r_g = pt.kappa + cx_dot - by_dot + uv_dot;
        self.p_norm = p_peak.get();
        self.d_norm = d_peak.get();
        self.u_norm = u_peak.get();
        self.mu = pt.complementarity(std_lp)?;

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
pub(in crate::engine::barrier) fn apply_normal_op(
    std_lp: &StandardForm,
    diag_d: &[f64],
    reg_d: f64,
    x: &[f64],
    out: &mut [f64],
) -> Result<(), Error> {
    for (dst, &xr) in out.iter_mut().zip(x) {
        *dst = reg_d * xr;
    }
    for (j, &dj) in diag_d.iter().enumerate() {
        let (rows, coeffs) = std_lp.col(j)?;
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
pub(in crate::engine::barrier) fn assemble_normal_rhs(
    std_lp: &StandardForm,
    base_p: &[f64],
    diag_d: &[f64],
    vec_d: &[f64],
    out: &mut [f64],
) -> Result<(), Error> {
    out.copy_from_slice(base_p);
    for (j, (&dj, &vj)) in diag_d.iter().zip(vec_d).enumerate() {
        let s = dj * vj;
        if s == 0.0 {
            continue;
        }
        let (rows, coeffs) = std_lp.col(j)?;
        for (&r, &a) in rows.iter().zip(coeffs) {
            let slot = out.get_mut(r.index()).ok_or(Error::DimensionMismatch)?;
            *slot += a * s;
        }
    }
    Ok(())
}
