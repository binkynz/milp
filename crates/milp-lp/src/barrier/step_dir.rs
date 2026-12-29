//! Direction storage, step-length ratio tests, complementarity projection, and single-layer
//! outer KKT iterative refinement helpers for [`super::step::StepState`].

use milp_core::clock::RunControl;
use milp_core::coord::LpRow;
use milp_core::index::{IndexVec, TableKind};
use milp_core::kernel::KernelDispatch;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min, usize_to_u64};

use super::space::{HsdPoint, apply_normal_op};
use crate::barrier::cholesky::{FactorCtx, FactoredCholesky};
use crate::barrier::standard::{BoxIdx, StandardForm, StdCol, VarKind};
use crate::error::{Error, Stage};
use crate::lp::charge_factor_flops;

const MAX_REFINE_ITERS: usize = 3;
const REFINE_REL_TOL: f64 = 1e-12;

/// Primal/dual Newton direction in full HSD variable space.
#[derive(Clone, Debug)]
pub(crate) struct StepDirection {
    pub(crate) dx: IndexVec<StdCol, f64>,
    pub(crate) dw: IndexVec<BoxIdx, f64>,
    pub(crate) dy: IndexVec<LpRow, f64>,
    pub(crate) dz: IndexVec<StdCol, f64>,
    pub(crate) dv: IndexVec<BoxIdx, f64>,
    pub(crate) dtau: f64,
    pub(crate) dkappa: f64,
}

impl StepDirection {
    /// Allocates reusable direction buffers sized for `std_lp`.
    #[must_use]
    pub(super) fn new(std_lp: &StandardForm) -> Self {
        Self {
            dx: IndexVec::constant(std_lp.col_count(), 0.0),
            dw: IndexVec::constant(std_lp.boxed_count(), 0.0),
            dy: IndexVec::constant(std_lp.row_count, 0.0),
            dz: IndexVec::constant(std_lp.col_count(), 0.0),
            dv: IndexVec::constant(std_lp.boxed_count(), 0.0),
            dtau: 0.0,
            dkappa: 0.0,
        }
    }
}

/// Reusable iterative-refinement scratch arrays.
#[derive(Clone, Debug)]
pub(crate) struct RefineBuffers {
    op: Vec<f64>,
    res: Vec<f64>,
    ds: Vec<f64>,
}

/// Borrowed right-hand side and solution buffers for [`RefineBuffers::solve_refined`].
pub(super) struct RefineIo<'a> {
    pub(super) rhs: &'a [f64],
    pub(super) sol: &'a mut [f64],
}

impl RefineBuffers {
    #[must_use]
    pub(super) fn new(dim: usize) -> Self {
        Self {
            op: vec![0.0; dim],
            res: vec![0.0; dim],
            ds: vec![0.0; dim],
        }
    }

    /// Single-layer outer KKT iterative refinement directly against unfactored `A, D, reg_d`.
    pub(super) fn solve_refined(
        &mut self,
        ctx: FactorCtx<'_>,
        factored: &mut FactoredCholesky<'_>,
        sys: (&[f64], f64),
        io: RefineIo<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let kd = factored.kd();
        let (diag_d, reg_d) = sys;
        let RefineIo { rhs, sol } = io;
        let std_lp = ctx.std_lp;
        let symbolic = ctx.symbolic;
        factored.solve(ctx, rhs, sol)?;
        let smw_k = symbolic.dense.cols().len();
        let smw_flops = if smw_k > 0 {
            usize_to_u64(
                smw_k
                    .saturating_mul(symbolic.dim)
                    .saturating_add(smw_k.saturating_mul(smw_k))
                    .saturating_add(symbolic.dense_nnz)
                    .saturating_mul(2),
            )
        } else {
            0
        };
        let solve_flops = usize_to_u64(
            symbolic
                .supernodes
                .panel_nnz()
                .saturating_mul(2)
                .max(symbolic.dim),
        )
        .saturating_add(smw_flops);
        charge_factor_flops(solve_flops, control)?;

        let mut rhs_peak = Peak::ZERO;
        for &r in rhs {
            rhs_peak.raise(r.abs());
        }
        let tol = REFINE_REL_TOL * (1.0 + rhs_peak.get());
        let mut prev_res = f64::INFINITY;

        for _ in 0..MAX_REFINE_ITERS {
            apply_normal_op(std_lp, diag_d, reg_d, sol, &mut self.op, kd)?;
            let mut peak = Peak::ZERO;
            for ((dst, &b), &ax) in self.res.iter_mut().zip(rhs).zip(&self.op) {
                let err = b - ax;
                *dst = err;
                peak.raise(err.abs());
            }
            let norm = peak.get();
            if !norm.is_finite()
                || norm.total_cmp(&tol).is_le()
                || norm.total_cmp(&prev_res).is_ge()
            {
                break;
            }
            prev_res = norm;
            factored.solve(ctx, &self.res, &mut self.ds)?;
            charge_factor_flops(solve_flops, control)?;
            if self.ds.iter().any(|v| !v.is_finite()) {
                break;
            }
            kd.axpy_sub(sol, &self.ds, -1.0);
        }
        Ok(())
    }
}

pub(super) fn build_scaling(
    std_lp: &StandardForm,
    pt: &HsdPoint,
    reg_p: f64,
    diag_d: &mut [f64],
    c_dual_hat_out: &mut IndexVec<StdCol, f64>,
) -> Result<(), Error> {
    if diag_d.len() != std_lp.col_count() {
        return Err(Error::DimensionMismatch);
    }
    for (j, (((&kind, &cj), (&xj, &zj)), d_slot)) in std_lp
        .kinds
        .as_slice()
        .iter()
        .zip(std_lp.costs.as_slice())
        .zip(pt.x.as_slice().iter().zip(pt.z.as_slice()))
        .zip(diag_d.iter_mut())
        .enumerate()
    {
        let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
        let (theta, c_dual_hat) = match kind {
            VarKind::Lower => {
                if xj.total_cmp(&0.0).is_le() || zj.total_cmp(&0.0).is_le() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Barrier,
                    });
                }
                (zj / xj + reg_p, cj)
            }
            VarKind::Boxed { upper, box_idx } => {
                let wk = *pt.w.get(box_idx).ok_or(Error::DimensionMismatch)?;
                let vk = *pt.v.get(box_idx).ok_or(Error::DimensionMismatch)?;
                if xj.total_cmp(&0.0).is_le()
                    || zj.total_cmp(&0.0).is_le()
                    || wk.total_cmp(&0.0).is_le()
                    || vk.total_cmp(&0.0).is_le()
                {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Barrier,
                    });
                }
                let ratio_u = vk / wk;
                (zj / xj + ratio_u + reg_p, cj - ratio_u * upper)
            }
            VarKind::Free => (reg_p, cj),
        };
        let dj = 1.0 / theta;
        if !dj.is_finite() || dj.total_cmp(&0.0).is_le() {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        *d_slot = dj;
        *c_dual_hat_out
            .get_mut(std_col)
            .ok_or(Error::DimensionMismatch)? = c_dual_hat;
    }
    Ok(())
}

pub(super) fn compute_dx_component(
    std_lp: &StandardForm,
    diag_d: &IndexVec<StdCol, f64>,
    y_vec: &IndexVec<LpRow, f64>,
    d_rhs: &IndexVec<StdCol, f64>,
    out: &mut IndexVec<StdCol, f64>,
) -> Result<(), Error> {
    for (j, ((dst, &dj), &rj)) in out
        .as_mut_slice()
        .iter_mut()
        .zip(diag_d.as_slice())
        .zip(d_rhs.as_slice())
        .enumerate()
    {
        let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
        let (rows, coeffs) = std_lp.col(std_col)?;
        let mut aty = 0.0_f64;
        for (&r, &a) in rows.iter().zip(coeffs) {
            aty += a * (*y_vec.get(r).ok_or(Error::DimensionMismatch)?);
        }
        *dst = dj * (aty - rj);
    }
    Ok(())
}

/// Computes the cancellation-free positive-definite homogenizing denominator
/// `kappa/tau + reg_d * ||p||^2 + sum_{non-boxed} (A^T p - c_j) d_xp_j`
/// plus `sum_{boxed} [(v/w) (u - d_xp_j)^2 + (z/x + reg_p) d_xp_j^2]`.
pub(super) fn compute_homog_denom(
    std_lp: &StandardForm,
    pt: &HsdPoint,
    p_vec: &IndexVec<LpRow, f64>,
    d_xp: &IndexVec<StdCol, f64>,
    regs: (f64, f64),
    kd: KernelDispatch,
) -> Result<f64, Error> {
    let (reg_p, reg_d) = regs;
    let p_norm_sq = kd.dot_det(p_vec.as_slice(), p_vec.as_slice());
    let mut denom = pt.kappa / pt.tau + reg_d * p_norm_sq;
    for (j, (&kind, &dxp)) in std_lp
        .kinds
        .as_slice()
        .iter()
        .zip(d_xp.as_slice())
        .enumerate()
    {
        let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
        match kind {
            VarKind::Boxed { upper, box_idx } => {
                let xj = *pt.x.get(std_col).ok_or(Error::DimensionMismatch)?;
                let zj = *pt.z.get(std_col).ok_or(Error::DimensionMismatch)?;
                let wk = *pt.w.get(box_idx).ok_or(Error::DimensionMismatch)?;
                let vk = *pt.v.get(box_idx).ok_or(Error::DimensionMismatch)?;
                let diff = upper - dxp;
                denom += (vk / wk) * diff * diff + (zj / xj + reg_p) * dxp * dxp;
            }
            VarKind::Lower | VarKind::Free => {
                let (rows, coeffs) = std_lp.col(std_col)?;
                let mut atp = 0.0_f64;
                for (&r, &a) in rows.iter().zip(coeffs) {
                    atp += a * (*p_vec.get(r).ok_or(Error::DimensionMismatch)?);
                }
                let cj = *std_lp.costs.get(std_col).ok_or(Error::DimensionMismatch)?;
                denom += (atp - cj) * dxp;
            }
        }
    }
    Ok(denom)
}

impl HsdPoint {
    pub(super) fn max_step_lengths(
        &self,
        std_lp: &StandardForm,
        dir: &StepDirection,
        frac: f64,
    ) -> (f64, f64) {
        let mut ap = 1.0_f64;
        let mut ad = 1.0_f64;
        for ((&kind, (&xj, &zj)), (&dxj, &dzj)) in std_lp
            .kinds
            .as_slice()
            .iter()
            .zip(self.x.as_slice().iter().zip(self.z.as_slice()))
            .zip(dir.dx.as_slice().iter().zip(dir.dz.as_slice()))
        {
            if matches!(kind, VarKind::Free) {
                continue;
            }
            if dxj.total_cmp(&0.0).is_lt() {
                ap = f64_min(ap, -xj / dxj);
            }
            if dzj.total_cmp(&0.0).is_lt() {
                ad = f64_min(ad, -zj / dzj);
            }
        }
        for ((&wk, &vk), (&dwk, &dvk)) in self
            .w
            .as_slice()
            .iter()
            .zip(self.v.as_slice())
            .zip(dir.dw.as_slice().iter().zip(dir.dv.as_slice()))
        {
            if dwk.total_cmp(&0.0).is_lt() {
                ap = f64_min(ap, -wk / dwk);
            }
            if dvk.total_cmp(&0.0).is_lt() {
                ad = f64_min(ad, -vk / dvk);
            }
        }
        if dir.dtau.total_cmp(&0.0).is_lt() {
            ap = f64_min(ap, -self.tau / dir.dtau);
        }
        if dir.dkappa.total_cmp(&0.0).is_lt() {
            ad = f64_min(ad, -self.kappa / dir.dkappa);
        }
        (
            f64_min(f64_max(frac * ap, 0.0), 1.0),
            f64_min(f64_max(frac * ad, 0.0), 1.0),
        )
    }

    pub(super) fn projected_mu(
        &self,
        std_lp: &StandardForm,
        dir: &StepDirection,
        ap: f64,
        ad: f64,
    ) -> Result<f64, Error> {
        let mut sum =
            f64_max(self.tau + ap * dir.dtau, 0.0) * f64_max(self.kappa + ad * dir.dkappa, 0.0);
        for ((&kind, (&xj, &zj)), (&dxj, &dzj)) in std_lp
            .kinds
            .as_slice()
            .iter()
            .zip(self.x.as_slice().iter().zip(self.z.as_slice()))
            .zip(dir.dx.as_slice().iter().zip(dir.dz.as_slice()))
        {
            if !matches!(kind, VarKind::Free) {
                sum += f64_max(xj + ap * dxj, 0.0) * f64_max(zj + ad * dzj, 0.0);
            }
        }
        for ((&wk, &vk), (&dwk, &dvk)) in self
            .w
            .as_slice()
            .iter()
            .zip(self.v.as_slice())
            .zip(dir.dw.as_slice().iter().zip(dir.dv.as_slice()))
        {
            sum += f64_max(wk + ap * dwk, 0.0) * f64_max(vk + ad * dvk, 0.0);
        }
        let count = HsdPoint::comp_count(std_lp);
        Ok(sum / f64::from(TableKind::IndexTable.check_u32(count)?))
    }

    pub(super) fn apply_step(
        &mut self,
        std_lp: &StandardForm,
        dir: &StepDirection,
        ap: f64,
        ad: f64,
        kd: KernelDispatch,
    ) -> Result<(), Error> {
        kd.axpy_sub(self.x.as_mut_slice(), dir.dx.as_slice(), -ap);
        kd.axpy_sub(self.w.as_mut_slice(), dir.dw.as_slice(), -ap);
        kd.axpy_sub(self.y.as_mut_slice(), dir.dy.as_slice(), -ad);
        if self.y.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        for ((z, &dz), &kind) in self
            .z
            .as_mut_slice()
            .iter_mut()
            .zip(dir.dz.as_slice())
            .zip(std_lp.kinds.as_slice())
        {
            if !matches!(kind, VarKind::Free) {
                *z += ad * dz;
            }
        }
        kd.axpy_sub(self.v.as_mut_slice(), dir.dv.as_slice(), -ad);
        self.tau += ap * dir.dtau;
        self.kappa += ad * dir.dkappa;
        if !self.tau.is_finite()
            || !self.kappa.is_finite()
            || self.tau.total_cmp(&0.0).is_le()
            || self.kappa.total_cmp(&0.0).is_le()
        {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        Ok(())
    }
}
