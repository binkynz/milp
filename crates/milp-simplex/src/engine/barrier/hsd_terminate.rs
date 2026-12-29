//! Scale-invariant optimality and HSD infeasibility/unboundedness certificate detection.

use milp_core::index::TableKind;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min};

use super::hsd_space::{HsdPoint, HsdResiduals};
use crate::engine::barrier::point::BarrierOutcome;
use crate::engine::barrier::standard::{StandardForm, VarKind};
use crate::engine::lp::ScaledLp;
use crate::engine::types::{ColumnKind, Error, LpCol, LpRow, Policy, checked_u32, classify_col};

const RAY_ZERO_TOL: f64 = 1e-10;
const INFEAS_REL_TOL: f64 = 1e-7;
const INFEAS_TAU_RATIO: f64 = 1e-7;

/// Checks whether `(pt, res)` satisfies scale-invariant optimality or HSD infeasibility
/// termination conditions, returning `Some(outcome)` when ready to terminate.
pub(super) fn check_termination(
    lp: &ScaledLp,
    std_lp: &StandardForm,
    pt: &HsdPoint,
    res: &HsdResiduals,
    policy: &Policy,
    init_tau_kappa: f64,
) -> Result<Option<BarrierOutcome>, Error> {
    let opt_tol = f64_min(f64_max(policy.primal_tol(), policy.dual_tol()), 1e-8);
    let tau = pt.tau;

    if tau.total_cmp(&0.0).is_gt() {
        let p_rel = f64_max(res.p_norm, res.u_norm) / (tau * (1.0 + std_lp.b_norm + std_lp.u_norm));
        let d_rel = res.d_norm / (tau * (1.0 + std_lp.c_norm));

        let mut cx = 0.0_f64;
        for (&c, &x) in std_lp.costs.as_slice().iter().zip(&pt.x) {
            cx += c * x;
        }
        let mut by = 0.0_f64;
        for (&b, &y) in std_lp.rhs.as_slice().iter().zip(&pt.y) {
            by += b * y;
        }
        let mut uv = 0.0_f64;
        for (&u, &v) in std_lp.boxed_upper.iter().zip(&pt.v) {
            uv += u * v;
        }
        let d_obj = by - uv;
        let gap_rel = (cx - d_obj).abs() / (tau + cx.abs() + d_obj.abs());

        if p_rel.total_cmp(&opt_tol).is_le()
            && d_rel.total_cmp(&opt_tol).is_le()
            && gap_rel.total_cmp(&opt_tol).is_le()
        {
            let point = std_lp.to_barrier_point(lp, &pt.x, &pt.y, tau)?;
            return Ok(Some(BarrierOutcome::Solved(point)));
        }

        // HSD infeasibility detection when tau becomes negligible relative to kappa.
        let tk_ratio = pt.tau / f64_max(pt.kappa, 1e-300);
        if tk_ratio
            .total_cmp(&(INFEAS_TAU_RATIO * f64_min(1.0, init_tau_kappa)))
            .is_le()
        {
            if d_obj.total_cmp(&0.0).is_gt() {
                let d_ray_res = dual_ray_residual(std_lp, pt)?;
                if (d_ray_res / d_obj).total_cmp(&INFEAS_REL_TOL).is_le() {
                    let hint = build_dual_ray_hint(&pt.y)?;
                    return Ok(Some(BarrierOutcome::PrimalInfeasible {
                        ray_hint: hint.map(Into::into),
                    }));
                }
            }
            if cx.total_cmp(&0.0).is_lt() {
                let p_ray_res = primal_ray_residual(std_lp, pt)?;
                if (p_ray_res / (-cx)).total_cmp(&INFEAS_REL_TOL).is_le() {
                    let hint = build_primal_ray_hint(lp, std_lp, &pt.x);
                    return Ok(Some(BarrierOutcome::DualInfeasible {
                        ray_hint: hint.map(Into::into),
                    }));
                }
            }
        }
    }

    Ok(None)
}

fn dual_ray_residual(std_lp: &StandardForm, pt: &HsdPoint) -> Result<f64, Error> {
    let mut peak = Peak::ZERO;
    for (j, (&zj, &kind)) in pt.z.iter().zip(std_lp.kinds.as_slice()).enumerate() {
        let mut val = -zj;
        if let VarKind::Boxed { box_idx, .. } = kind {
            val += *pt.v.get(box_idx).ok_or(Error::DimensionMismatch)?;
        }
        let (rows, coeffs) = std_lp.col(j)?;
        for (&r, &a) in rows.iter().zip(coeffs) {
            val -= a * (*pt.y.get(r.index()).ok_or(Error::DimensionMismatch)?);
        }
        peak.raise(val.abs());
    }
    Ok(peak.get())
}

fn primal_ray_residual(std_lp: &StandardForm, pt: &HsdPoint) -> Result<f64, Error> {
    let mut ax = vec![0.0_f64; std_lp.row_count];
    for (j, &xj) in pt.x.iter().enumerate() {
        let (rows, coeffs) = std_lp.col(j)?;
        for (&r, &a) in rows.iter().zip(coeffs) {
            *ax.get_mut(r.index()).ok_or(Error::DimensionMismatch)? += a * xj;
        }
    }
    let mut peak = Peak::ZERO;
    for &v in &ax {
        peak.raise(v.abs());
    }
    for &col_idx in &std_lp.boxed_cols {
        peak.raise(
            pt.x.get(col_idx)
                .copied()
                .ok_or(Error::DimensionMismatch)?
                .abs(),
        );
    }
    Ok(peak.get())
}

fn build_dual_ray_hint(y: &[f64]) -> Result<Option<Vec<(LpRow, f64)>>, Error> {
    let mut peak = Peak::ZERO;
    for &v in y {
        if !v.is_finite() {
            return Ok(None);
        }
        peak.raise(v.abs());
    }
    let norm = peak.get();
    if norm.total_cmp(&RAY_ZERO_TOL).is_le() {
        return Ok(None);
    }
    let mut ray = Vec::new();
    for (idx, &v) in y.iter().enumerate() {
        let s = v / norm;
        if s.abs().total_cmp(&RAY_ZERO_TOL).is_gt() {
            let raw = checked_u32(idx, TableKind::IndexTable)?;
            ray.push((LpRow::new(raw), s));
        }
    }
    Ok((!ray.is_empty()).then_some(ray))
}

fn build_primal_ray_hint(
    lp: &ScaledLp,
    std_lp: &StandardForm,
    x_std: &[f64],
) -> Option<Vec<(LpCol, f64)>> {
    let var_count = lp.var_count();
    let row_count = lp.row_count();
    let mut peak = Peak::ZERO;
    for (&x, &(orig_col, _)) in x_std.iter().zip(std_lp.std_to_orig.as_slice()) {
        if !x.is_finite() {
            return None;
        }
        if matches!(
            classify_col(var_count, row_count, orig_col),
            Some(ColumnKind::Structural(_))
        ) {
            peak.raise(x.abs());
        }
    }
    let norm = peak.get();
    if norm.total_cmp(&RAY_ZERO_TOL).is_le() {
        return None;
    }
    let mut ray = Vec::new();
    for (&x, &(orig_col, sign)) in x_std.iter().zip(std_lp.std_to_orig.as_slice()) {
        if let Some(ColumnKind::Structural(lp_col)) = classify_col(var_count, row_count, orig_col) {
            let s = (sign * x) / norm;
            if s.abs().total_cmp(&RAY_ZERO_TOL).is_gt() {
                ray.push((lp_col, s));
            }
        }
    }
    (!ray.is_empty()).then_some(ray)
}
