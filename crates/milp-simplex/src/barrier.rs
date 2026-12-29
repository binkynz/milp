//! Rank-3 interior-point barrier solver using homogeneous self-dual (HSD) Mehrotra
//! predictor-corrector iterations over sparse `LDL^T` normal equations with dense-column SMW
//! updates.
//!
//! Strictly depends only on [`crate::error`], [`crate::policy`], and [`crate::lp`] — zero lateral
//! imports from `basis`, `cert`, `presolve`, `simplex`, `crossover`, or `session`.

mod cholesky;
mod ordering;
mod space;
mod standard;
mod step;
mod step_dir;
mod supernode;
mod symbolic;
#[cfg(test)]
mod tests;

use milp_core::clock::RunControl;
use milp_core::coord::{LpCol, LpRow};
use milp_core::index::{IndexVec, TableKind};
use milp_core::units::Peak;
use milp_core::util::{canonical_zero, f64_max, f64_min, total_eq_slice};

use self::cholesky::{CholeskySolver, FactorCtx};
use self::space::{HsdPoint, HsdResiduals};
use self::standard::{StandardForm, StandardResult, VarKind};
use self::step::StepState;
use self::symbolic::SymbolicFactor;
use crate::error::{EngineOutcome, Error, RayHint, Stage};
use crate::lp::{Col, ColumnKind, ScaledLp};
use crate::policy::Policy;

fn require_nonneg_finite(v: f64) -> Result<f64, Error> {
    let v = canonical_zero(v);
    if v.is_finite() && v.total_cmp(&0.0).is_ge() {
        Ok(v)
    } else {
        Err(Error::NumericalFailure {
            stage: Stage::Barrier,
        })
    }
}

/// Converged interior-point iterate expressed directly in [`crate::lp::ScaledLp`] extended
/// `(Col, LpRow)` space with minimization-oriented dual multipliers and reduced costs.
///
/// Structural columns occupy `0..var_count` and logical row slacks occupy
/// `var_count..var_count + row_count`, satisfying `A x_s - x_l ≈ 0` and
/// `rc ≈ c - [A, -I]^T y` (`rc_l ≈ y`).
#[derive(Clone, Debug)]
pub(crate) struct BarrierPoint {
    primal: IndexVec<Col, f64>,
    dual: IndexVec<LpRow, f64>,
    reduced_costs: IndexVec<Col, f64>,
    primal_residual: f64,
    dual_residual: f64,
    gap_residual: f64,
}

impl BarrierPoint {
    /// Constructs a validated [`BarrierPoint`], rejecting dimension mismatches, non-finite
    /// vector entries, and negative or non-finite residuals.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if vector lengths are incompatible or
    /// [`Error::NumericalFailure`] with [`Stage::Barrier`] if any value is non-finite or any
    /// residual is negative.
    pub(crate) fn new(
        primal: IndexVec<Col, f64>,
        dual: IndexVec<LpRow, f64>,
        reduced_costs: IndexVec<Col, f64>,
        primal_residual: f64,
        dual_residual: f64,
        gap_residual: f64,
    ) -> Result<Self, Error> {
        if primal.len() != reduced_costs.len() || primal.len() < dual.len() {
            return Err(Error::DimensionMismatch);
        }
        if !(primal.as_slice().iter().all(|v| v.is_finite())
            && dual.as_slice().iter().all(|v| v.is_finite())
            && reduced_costs.as_slice().iter().all(|v| v.is_finite()))
        {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        Ok(Self {
            primal,
            dual,
            reduced_costs,
            primal_residual: require_nonneg_finite(primal_residual)?,
            dual_residual: require_nonneg_finite(dual_residual)?,
            gap_residual: require_nonneg_finite(gap_residual)?,
        })
    }

    /// Extended primal vector (`structural` followed by `logical`) in `ScaledLp` space.
    #[must_use]
    pub(crate) const fn primal(&self) -> &IndexVec<Col, f64> {
        &self.primal
    }

    /// Minimization-oriented dual row multipliers in `ScaledLp` space.
    #[must_use]
    pub(crate) const fn dual(&self) -> &IndexVec<LpRow, f64> {
        &self.dual
    }

    /// Minimization-oriented reduced costs (`c - [A, -I]^T y`) in `ScaledLp` space.
    #[must_use]
    pub(crate) const fn reduced_costs(&self) -> &IndexVec<Col, f64> {
        &self.reduced_costs
    }

    /// Relative primal feasibility residual measured in `ScaledLp` space.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn primal_residual(&self) -> f64 {
        self.primal_residual
    }

    /// Relative dual feasibility residual measured in `ScaledLp` space.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn dual_residual(&self) -> f64 {
        self.dual_residual
    }

    /// Relative complementarity / duality gap residual.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn gap_residual(&self) -> f64 {
        self.gap_residual
    }

    /// Number of extended columns (`var_count + row_count`).
    #[must_use]
    pub(crate) fn col_count(&self) -> usize {
        self.primal.len()
    }

    /// Number of constraint rows.
    #[must_use]
    pub(crate) fn row_count(&self) -> usize {
        self.dual.len()
    }
}

impl PartialEq for BarrierPoint {
    fn eq(&self, other: &Self) -> bool {
        total_eq_slice(self.primal.as_slice(), other.primal.as_slice())
            && total_eq_slice(self.dual.as_slice(), other.dual.as_slice())
            && total_eq_slice(
                self.reduced_costs.as_slice(),
                other.reduced_costs.as_slice(),
            )
            && self
                .primal_residual
                .total_cmp(&other.primal_residual)
                .is_eq()
            && self.dual_residual.total_cmp(&other.dual_residual).is_eq()
            && self.gap_residual.total_cmp(&other.gap_residual).is_eq()
    }
}

/// Result returned by the Rank-2 interior-point barrier solver.
pub(crate) type BarrierOutcome = EngineOutcome<BarrierPoint>;

const MAX_IPM_ITERS: usize = 1_000;

/// Solves `lp` with the HSD Mehrotra predictor-corrector interior-point method.
///
/// # Errors
///
/// Propagates structural errors (`DimensionMismatch`, `Capacity`, `Sparse`); cooperative limits
/// and numerical breakdowns return [`BarrierOutcome::Stopped`] or [`BarrierOutcome::Breakdown`].
pub(crate) fn solve_barrier(
    lp: &ScaledLp,
    policy: &Policy,
    control: &mut RunControl<'_>,
) -> Result<BarrierOutcome, Error> {
    if lp.row_count() == 0 {
        return solve_empty_rows(lp, policy);
    }

    let std_lp = match StandardForm::from_scaled(lp, f64_max(policy.primal_tol(), 1e-9), control) {
        Ok(StandardResult::PrimalInfeasible { ray_hint }) => {
            return Ok(BarrierOutcome::PrimalInfeasible {
                ray_hint: Some(RayHint::new(ray_hint)),
            });
        }
        Ok(StandardResult::Ready(s)) => s,
        Err(Error::LimitReached(kind)) => return Ok(BarrierOutcome::Stopped(kind)),
        Err(err) => return Err(err),
    };

    if std_lp.col_count() == 0 {
        let point = std_lp.to_barrier_point(lp, &[], &vec![0.0; std_lp.row_count], 1.0)?;
        return Ok(BarrierOutcome::Solved(point));
    }

    let symbolic = match SymbolicFactor::build(&std_lp, control) {
        Ok(s) => s,
        Err(Error::LimitReached(kind)) => return Ok(BarrierOutcome::Stopped(kind)),
        Err(err) => return Err(err),
    };

    let mut solver = CholeskySolver::new(&symbolic);
    let factor_ctx = FactorCtx {
        std_lp: &std_lp,
        symbolic: &symbolic,
    };
    let mut pt = HsdPoint::initial(&std_lp)?;
    let mut res = HsdResiduals::new(&std_lp);
    let mut step = StepState::new(&std_lp);
    let init_tau_kappa = pt.tau / f64_max(pt.kappa, 1e-300);

    for _iter in 0..MAX_IPM_ITERS {
        if let Some(stop) = control.check_stop() {
            return Ok(BarrierOutcome::Stopped(stop));
        }
        if res.evaluate(&std_lp, &pt).is_err() {
            return Ok(BarrierOutcome::Breakdown(Stage::Barrier));
        }
        match pt.check_termination(lp, &std_lp, &res, policy, init_tau_kappa) {
            Ok(Some(outcome)) => return Ok(outcome),
            Ok(None) => {}
            Err(Error::NumericalFailure { .. }) => {
                return Ok(BarrierOutcome::Breakdown(Stage::Barrier));
            }
            Err(err) => return Err(err),
        }

        let step_res = step.compute_and_apply(factor_ctx, &mut solver, &mut pt, &res, control);
        match step_res {
            Ok(true) => {}
            Ok(false) | Err(Error::NumericalFailure { .. }) => {
                return Ok(BarrierOutcome::Breakdown(Stage::Barrier));
            }
            Err(Error::LimitReached(kind)) => return Ok(BarrierOutcome::Stopped(kind)),
            Err(err) => return Err(err),
        }

        if let Err(kind) = control.record_iteration() {
            // Allow converging right on the final iteration budget check.
            if res.evaluate(&std_lp, &pt).is_ok() {
                match pt.check_termination(lp, &std_lp, &res, policy, init_tau_kappa) {
                    Ok(Some(outcome)) => return Ok(outcome),
                    Ok(None) | Err(Error::NumericalFailure { .. }) => {}
                    Err(e) => return Err(e),
                }
            }
            return Ok(BarrierOutcome::Stopped(kind));
        }
    }

    Ok(BarrierOutcome::Breakdown(Stage::Barrier))
}

fn solve_empty_rows(lp: &ScaledLp, policy: &Policy) -> Result<BarrierOutcome, Error> {
    let var_count = lp.var_count();
    let mut primal = IndexVec::with_capacity(var_count);
    let mut reduced_costs = IndexVec::with_capacity(var_count);
    let tol = policy.dual_tol();
    let mut dual_peak = Peak::ZERO;
    let mut c_peak = Peak::ZERO;

    for idx in 0..var_count {
        let lp_col = LpCol::new(TableKind::Columns.check_u32(idx)?);
        let col = Col::new(lp_col.get());
        let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
        c_peak.raise(cost.abs());
        let x = match (range.is_lower_finite(), range.is_upper_finite()) {
            (true, true) if cost.total_cmp(&0.0).is_lt() => range.upper(),
            (true, false) if cost.total_cmp(&(-tol)).is_lt() => {
                return Ok(BarrierOutcome::DualInfeasible {
                    ray_hint: Some(RayHint::new(vec![(lp_col, 1.0)])),
                });
            }
            (true, false) => {
                dual_peak.raise(f64_max(-cost, 0.0));
                range.lower()
            }
            (true, true) => range.lower(),
            (false, true) if cost.total_cmp(&tol).is_gt() => {
                return Ok(BarrierOutcome::DualInfeasible {
                    ray_hint: Some(RayHint::new(vec![(lp_col, -1.0)])),
                });
            }
            (false, true) => {
                dual_peak.raise(f64_max(cost, 0.0));
                range.upper()
            }
            (false, false) if cost.abs().total_cmp(&tol).is_gt() => {
                let sign = if cost.total_cmp(&0.0).is_lt() {
                    1.0
                } else {
                    -1.0
                };
                return Ok(BarrierOutcome::DualInfeasible {
                    ray_hint: Some(RayHint::new(vec![(lp_col, sign)])),
                });
            }
            (false, false) => {
                dual_peak.raise(cost.abs());
                0.0
            }
        };
        let _ = primal.push(x)?;
        let _ = reduced_costs.push(cost)?;
    }

    let dual_residual = dual_peak.get() / (1.0 + c_peak.get());
    let point = BarrierPoint::new(
        primal,
        IndexVec::new(),
        reduced_costs,
        0.0,
        dual_residual,
        0.0,
    )?;
    Ok(BarrierOutcome::Solved(point))
}

const RAY_ZERO_TOL: f64 = 1e-10;
const INFEAS_REL_TOL: f64 = 1e-7;
const INFEAS_TAU_RATIO: f64 = 1e-7;

/// Checks whether `(pt, res)` satisfies scale-invariant optimality or HSD infeasibility
/// termination conditions, returning `Some(outcome)` when ready to terminate.
impl HsdPoint {
    fn check_termination(
        &self,
        lp: &ScaledLp,
        std_lp: &StandardForm,
        res: &HsdResiduals,
        policy: &Policy,
        init_tau_kappa: f64,
    ) -> Result<Option<BarrierOutcome>, Error> {
        let pt = self;
        let opt_tol = f64_min(f64_max(policy.primal_tol(), policy.dual_tol()), 1e-8);
        let tau = pt.tau;

        if tau.total_cmp(&0.0).is_gt() {
            let p_rel =
                f64_max(res.p_norm, res.u_norm) / (tau * (1.0 + std_lp.b_norm + std_lp.u_norm));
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
            let raw = TableKind::IndexTable.check_u32(idx)?;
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
            orig_col.classify(var_count, row_count),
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
        if let Some(ColumnKind::Structural(lp_col)) = orig_col.classify(var_count, row_count) {
            let s = (sign * x) / norm;
            if s.abs().total_cmp(&RAY_ZERO_TOL).is_gt() {
                ray.push((lp_col, s));
            }
        }
    }
    (!ray.is_empty()).then_some(ray)
}
