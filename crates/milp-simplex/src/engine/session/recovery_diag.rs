//! Metered scaled-vs-unscaled residual diagnosis for warm recovery.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::units::Peak;
use milp_core::util::{f64_max, i64_to_f64, usize_to_u64};

use super::certify::{unscale_dual_vec, unscale_primal_vec};
use super::recovery::ProblemFrame;
use super::warm::WarmEngine;
use crate::engine::lp::{ScaledLp, Scaling, WorkingView};
use crate::engine::types::{Col, Error, LpCol, LpRow, RunControl, logical_col};

/// Returns `true` when scaled primal/dual residuals are tight (`<= 1e-6`) while unscaled
/// residuals are large (`> 1e-4` and `> 100x` scaled), indicating scaling amplification.
pub(super) fn diagnose_scaling_mismatch(
    frame: ProblemFrame<'_>,
    warm: &WarmEngine,
    control: &mut RunControl<'_>,
) -> Result<bool, Error> {
    let scan_ops = frame
        .ctx
        .lp
        .by_col()
        .nnz()
        .saturating_add(frame.ctx.lp.row_count())
        .saturating_add(frame.ctx.lp.var_count())
        .saturating_mul(2)
        .max(1);
    control.charge_ops_or_stop(CounterFamily::Scan, Ops::new(usize_to_u64(scan_ops)))?;
    let Some(scaled_res) = scaled_max_rel_residual(frame.ctx.lp, warm)? else {
        return Ok(true);
    };
    let Some(unscaled_res) = unscaled_max_rel_residual(frame.ctx.view, frame.scaling, warm) else {
        return Ok(true);
    };
    Ok(scaled_res.total_cmp(&1e-6).is_le()
        && unscaled_res.total_cmp(&1e-4).is_gt()
        && unscaled_res
            .total_cmp(&(100.0 * f64_max(scaled_res, 1e-12)))
            .is_gt())
}

fn scaled_max_rel_residual(lp: &ScaledLp, warm: &WarmEngine) -> Result<Option<f64>, Error> {
    let var_count = lp.var_count();
    let row_count = lp.row_count();
    let it = warm.iterate();
    let mut p_peak = Peak::ZERO;
    let mut d_peak = Peak::ZERO;
    let mut c_peak = Peak::ZERO;
    for r in 0..row_count {
        let Ok(row_u32) = u32::try_from(r) else {
            return Ok(None);
        };
        let row = LpRow::new(row_u32);
        let log_col = logical_col(var_count, row)?;
        let (Some(&slack), Some((cols, vals))) = (it.primal.get(log_col), lp.row(row)) else {
            return Ok(None);
        };
        let mut act = -slack;
        for (&lp_col, &a) in cols.iter().zip(vals) {
            let Some(&xv) = it.primal.get(Col::new(lp_col.get())) else {
                return Ok(None);
            };
            act += a * xv;
        }
        p_peak.raise(act.abs());
    }
    for c in 0..var_count {
        let Ok(col_u32) = u32::try_from(c) else {
            return Ok(None);
        };
        let lp_col = LpCol::new(col_u32);
        let col = Col::new(lp_col.get());
        let (Some(cost), Some((rows, vals)), Some(&rc_cur)) =
            (lp.min_cost(col), lp.col(lp_col), it.reduced_costs.get(col))
        else {
            return Ok(None);
        };
        c_peak.raise(cost.abs());
        let mut rc = cost;
        for (&row, &a) in rows.iter().zip(vals) {
            let Some(&yv) = it.dual.get(row) else {
                return Ok(None);
            };
            rc -= a * yv;
        }
        d_peak.raise((rc - rc_cur).abs());
    }
    let res = f64_max(p_peak.get(), d_peak.get() / (1.0 + c_peak.get()));
    Ok(res.is_finite().then_some(res))
}

fn unscaled_max_rel_residual(
    view: WorkingView<'_>,
    scaling: &Scaling,
    warm: &WarmEngine,
) -> Option<f64> {
    let model = view.model();
    let primal = unscale_primal_vec(scaling, warm.engine())?;
    let dual = unscale_dual_vec(scaling, warm.engine())?;
    let mut p_peak = Peak::ZERO;
    let mut b_peak = Peak::ZERO;
    let mut d_peak = Peak::ZERO;
    let mut c_peak = Peak::ZERO;
    for row in model.all_row_bounds().keys() {
        let (cols, coeffs) = model.row(row)?;
        let mut act = 0.0_f64;
        for (&col, &a) in cols.iter().zip(coeffs) {
            act += i64_to_f64(a.get()) * (*primal.get(col)?);
        }
        let iv = view.row_bounds(row)?;
        if let Some(lo) = iv.lower().as_finite() {
            let lv = i64_to_f64(lo.get());
            b_peak.raise(lv.abs());
            p_peak.raise(f64_max(lv - act, 0.0));
        }
        if let Some(hi) = iv.upper().as_finite() {
            let hv = i64_to_f64(hi.get());
            b_peak.raise(hv.abs());
            p_peak.raise(f64_max(act - hv, 0.0));
        }
    }
    for col in model.all_var_bounds().keys() {
        let cost = i64_to_f64(view.min_var_obj(col)?.get());
        c_peak.raise(cost.abs());
        let mut rc = cost;
        let (rows, coeffs) = model.col(col)?;
        for (&row, &a) in rows.iter().zip(coeffs) {
            rc -= i64_to_f64(a.get()) * (*dual.get(row)?);
        }
        let iv = view.var_bounds(col)?;
        if iv.lower().as_finite().is_some() && iv.upper().as_finite().is_none() {
            d_peak.raise(f64_max(-rc, 0.0));
        } else if iv.upper().as_finite().is_some() && iv.lower().as_finite().is_none() {
            d_peak.raise(f64_max(rc, 0.0));
        } else if iv.lower().as_finite().is_none() && iv.upper().as_finite().is_none() {
            d_peak.raise(rc.abs());
        }
    }
    let res = f64_max(
        p_peak.get() / (1.0 + b_peak.get()),
        d_peak.get() / (1.0 + c_peak.get()),
    );
    res.is_finite().then_some(res)
}
