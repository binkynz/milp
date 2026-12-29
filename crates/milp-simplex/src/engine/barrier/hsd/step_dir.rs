//! Direction storage, step-length ratio tests, complementarity projection, and single-layer
//! outer KKT iterative refinement helpers for [`super::step::StepState`].

use milp_core::index::TableKind;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min, usize_to_u64};

use super::space::{HsdPoint, apply_normal_op};
use crate::engine::barrier::cholesky::{CholeskySolver, FactorCtx, charge_factor_flops};
use crate::engine::barrier::standard::{StandardForm, VarKind};
use crate::engine::types::{Error, RunControl, Stage, checked_u32};

const MAX_REFINE_ITERS: usize = 3;
const REFINE_REL_TOL: f64 = 1e-12;

/// Primal/dual Newton direction in full HSD variable space.
#[derive(Clone, Debug)]
pub(in crate::engine::barrier) struct StepDirection {
    pub(in crate::engine::barrier) dx: Vec<f64>,
    pub(in crate::engine::barrier) dw: Vec<f64>,
    pub(in crate::engine::barrier) dy: Vec<f64>,
    pub(in crate::engine::barrier) dz: Vec<f64>,
    pub(in crate::engine::barrier) dv: Vec<f64>,
    pub(in crate::engine::barrier) dtau: f64,
    pub(in crate::engine::barrier) dkappa: f64,
}

impl StepDirection {
    /// Allocates reusable direction buffers sized for `std_lp`.
    #[must_use]
    pub(in crate::engine::barrier) fn new(std_lp: &StandardForm) -> Self {
        Self {
            dx: vec![0.0; std_lp.col_count()],
            dw: vec![0.0; std_lp.boxed_count()],
            dy: vec![0.0; std_lp.row_count],
            dz: vec![0.0; std_lp.col_count()],
            dv: vec![0.0; std_lp.boxed_count()],
            dtau: 0.0,
            dkappa: 0.0,
        }
    }
}

/// Reusable iterative-refinement scratch arrays.
#[derive(Clone, Debug)]
pub(in crate::engine::barrier) struct RefineBuffers {
    op: Vec<f64>,
    res: Vec<f64>,
    ds: Vec<f64>,
}

/// Borrowed right-hand side and solution buffers for [`RefineBuffers::solve_refined`].
pub(in crate::engine::barrier) struct RefineIo<'a> {
    pub(in crate::engine::barrier) rhs: &'a [f64],
    pub(in crate::engine::barrier) sol: &'a mut [f64],
}

impl RefineBuffers {
    #[must_use]
    pub(in crate::engine::barrier) fn new(dim: usize) -> Self {
        Self {
            op: vec![0.0; dim],
            res: vec![0.0; dim],
            ds: vec![0.0; dim],
        }
    }

    /// Single-layer outer KKT iterative refinement directly against unfactored `A, D, reg_d`.
    pub(in crate::engine::barrier) fn solve_refined(
        &mut self,
        ctx: FactorCtx<'_>,
        solver: &mut CholeskySolver,
        sys: (&[f64], f64),
        io: RefineIo<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let (diag_d, reg_d) = sys;
        let RefineIo { rhs, sol } = io;
        let std_lp = ctx.std_lp;
        let symbolic = ctx.symbolic;
        solver.solve(ctx, rhs, sol)?;
        let kd = symbolic.dense.cols().len();
        let smw_flops = if kd > 0 {
            usize_to_u64(
                kd.saturating_mul(symbolic.dim)
                    .saturating_add(kd.saturating_mul(kd))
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
            apply_normal_op(std_lp, diag_d, reg_d, sol, &mut self.op)?;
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
            solver.solve(ctx, &self.res, &mut self.ds)?;
            charge_factor_flops(solve_flops, control)?;
            if self.ds.iter().any(|v| !v.is_finite()) {
                break;
            }
            for (dst, &ds) in sol.iter_mut().zip(&self.ds) {
                *dst += ds;
            }
        }
        Ok(())
    }
}

pub(in crate::engine::barrier) fn build_scaling(
    std_lp: &StandardForm,
    pt: &HsdPoint,
    reg_p: f64,
    diag_d: &mut [f64],
    c_dual_hat_out: &mut [f64],
) -> Result<(), Error> {
    for (j, ((&kind, &cj), (&xj, &zj))) in std_lp
        .kinds
        .iter()
        .zip(&std_lp.costs)
        .zip(pt.x.iter().zip(&pt.z))
        .enumerate()
    {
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
        *diag_d.get_mut(j).ok_or(Error::DimensionMismatch)? = dj;
        *c_dual_hat_out.get_mut(j).ok_or(Error::DimensionMismatch)? = c_dual_hat;
    }
    Ok(())
}

pub(in crate::engine::barrier) fn compute_dx_component(
    std_lp: &StandardForm,
    diag_d: &[f64],
    y_vec: &[f64],
    d_rhs: &[f64],
    out: &mut [f64],
) -> Result<(), Error> {
    for (j, ((dst, &dj), &rj)) in out.iter_mut().zip(diag_d).zip(d_rhs).enumerate() {
        let (rows, coeffs) = std_lp.col(j)?;
        let mut aty = 0.0_f64;
        for (&r, &a) in rows.iter().zip(coeffs) {
            aty += a * (*y_vec.get(r.index()).ok_or(Error::DimensionMismatch)?);
        }
        *dst = dj * (aty - rj);
    }
    Ok(())
}

/// Computes the cancellation-free positive-definite homogenizing denominator
/// `kappa/tau + reg_d * ||p||^2 + sum_{non-boxed} (A^T p - c_j) d_xp_j`
/// plus `sum_{boxed} [(v/w) (u - d_xp_j)^2 + (z/x + reg_p) d_xp_j^2]`.
pub(in crate::engine::barrier) fn compute_homog_denom(
    std_lp: &StandardForm,
    pt: &HsdPoint,
    p_vec: &[f64],
    d_xp: &[f64],
    reg_p: f64,
    reg_d: f64,
) -> Result<f64, Error> {
    let mut denom = pt.kappa / pt.tau;
    for &pr in p_vec {
        denom += reg_d * pr * pr;
    }
    for (j, (&kind, &dxp)) in std_lp.kinds.iter().zip(d_xp).enumerate() {
        match kind {
            VarKind::Boxed { upper, box_idx } => {
                let xj = *pt.x.get(j).ok_or(Error::DimensionMismatch)?;
                let zj = *pt.z.get(j).ok_or(Error::DimensionMismatch)?;
                let wk = *pt.w.get(box_idx).ok_or(Error::DimensionMismatch)?;
                let vk = *pt.v.get(box_idx).ok_or(Error::DimensionMismatch)?;
                let diff = upper - dxp;
                denom += (vk / wk) * diff * diff + (zj / xj + reg_p) * dxp * dxp;
            }
            VarKind::Lower | VarKind::Free => {
                let (rows, coeffs) = std_lp.col(j)?;
                let mut atp = 0.0_f64;
                for (&r, &a) in rows.iter().zip(coeffs) {
                    atp += a * (*p_vec.get(r.index()).ok_or(Error::DimensionMismatch)?);
                }
                let cj = *std_lp.costs.get(j).ok_or(Error::DimensionMismatch)?;
                denom += (atp - cj) * dxp;
            }
        }
    }
    Ok(denom)
}

pub(in crate::engine::barrier) fn max_step_lengths(
    std_lp: &StandardForm,
    pt: &HsdPoint,
    dir: &StepDirection,
    frac: f64,
) -> (f64, f64) {
    let mut ap = 1.0_f64;
    let mut ad = 1.0_f64;
    for ((&kind, (&xj, &zj)), (&dxj, &dzj)) in std_lp
        .kinds
        .iter()
        .zip(pt.x.iter().zip(&pt.z))
        .zip(dir.dx.iter().zip(&dir.dz))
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
    for ((&wk, &vk), (&dwk, &dvk)) in pt.w.iter().zip(&pt.v).zip(dir.dw.iter().zip(&dir.dv)) {
        if dwk.total_cmp(&0.0).is_lt() {
            ap = f64_min(ap, -wk / dwk);
        }
        if dvk.total_cmp(&0.0).is_lt() {
            ad = f64_min(ad, -vk / dvk);
        }
    }
    if dir.dtau.total_cmp(&0.0).is_lt() {
        ap = f64_min(ap, -pt.tau / dir.dtau);
    }
    if dir.dkappa.total_cmp(&0.0).is_lt() {
        ad = f64_min(ad, -pt.kappa / dir.dkappa);
    }
    (
        f64_min(f64_max(frac * ap, 0.0), 1.0),
        f64_min(f64_max(frac * ad, 0.0), 1.0),
    )
}

pub(in crate::engine::barrier) fn projected_mu(
    std_lp: &StandardForm,
    pt: &HsdPoint,
    dir: &StepDirection,
    ap: f64,
    ad: f64,
) -> Result<f64, Error> {
    let mut sum = f64_max(pt.tau + ap * dir.dtau, 0.0) * f64_max(pt.kappa + ad * dir.dkappa, 0.0);
    for ((&kind, (&xj, &zj)), (&dxj, &dzj)) in std_lp
        .kinds
        .iter()
        .zip(pt.x.iter().zip(&pt.z))
        .zip(dir.dx.iter().zip(&dir.dz))
    {
        if !matches!(kind, VarKind::Free) {
            sum += f64_max(xj + ap * dxj, 0.0) * f64_max(zj + ad * dzj, 0.0);
        }
    }
    for ((&wk, &vk), (&dwk, &dvk)) in pt.w.iter().zip(&pt.v).zip(dir.dw.iter().zip(&dir.dv)) {
        sum += f64_max(wk + ap * dwk, 0.0) * f64_max(vk + ad * dvk, 0.0);
    }
    let count = HsdPoint::comp_count(std_lp);
    Ok(sum / f64::from(checked_u32(count, TableKind::IndexTable)?))
}

pub(in crate::engine::barrier) fn apply_step(
    std_lp: &StandardForm,
    pt: &mut HsdPoint,
    dir: &StepDirection,
    ap: f64,
    ad: f64,
) -> Result<(), Error> {
    for (x, &dx) in pt.x.iter_mut().zip(&dir.dx) {
        *x += ap * dx;
    }
    for (w, &dw) in pt.w.iter_mut().zip(&dir.dw) {
        *w += ap * dw;
    }
    for (y, &dy) in pt.y.iter_mut().zip(&dir.dy) {
        let next_y = *y + ad * dy;
        if !next_y.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        *y = next_y;
    }
    for ((z, &dz), &kind) in pt.z.iter_mut().zip(&dir.dz).zip(&std_lp.kinds) {
        if !matches!(kind, VarKind::Free) {
            *z += ad * dz;
        }
    }
    for (v, &dv) in pt.v.iter_mut().zip(&dir.dv) {
        *v += ad * dv;
    }
    pt.tau += ap * dir.dtau;
    pt.kappa += ad * dir.dkappa;
    if !pt.tau.is_finite()
        || !pt.kappa.is_finite()
        || pt.tau.total_cmp(&0.0).is_le()
        || pt.kappa.total_cmp(&0.0).is_le()
    {
        return Err(Error::NumericalFailure {
            stage: Stage::Barrier,
        });
    }
    Ok(())
}
