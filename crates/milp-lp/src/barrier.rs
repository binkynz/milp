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
use milp_core::kernel::KernelDispatch;
use milp_core::units::{NonNegFiniteF64, Peak};
use milp_core::util::{canonical_zero, f64_max, f64_min, total_eq_slice};

use self::cholesky::{CholeskySolver, FactorCtx};
use self::space::{HsdPoint, HsdResiduals};
use self::standard::{StandardForm, StandardResult, StdCol, VarKind};
use self::step::{StepOutcome, StepState};
use self::symbolic::SymbolicFactor;
use crate::error::{Error, Stage};
use crate::lp::{Col, ColumnKind, EngineOutcome, RayHint, ScaledLp};
use crate::policy::Policy;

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
    primal_residual: NonNegFiniteF64,
    dual_residual: NonNegFiniteF64,
    gap_residual: NonNegFiniteF64,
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
            primal_residual: Self::require_nonneg_finite(primal_residual)?,
            dual_residual: Self::require_nonneg_finite(dual_residual)?,
            gap_residual: Self::require_nonneg_finite(gap_residual)?,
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
        self.primal_residual.get()
    }

    /// Relative dual feasibility residual measured in `ScaledLp` space.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn dual_residual(&self) -> f64 {
        self.dual_residual.get()
    }

    /// Relative complementarity / duality gap residual.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn gap_residual(&self) -> f64 {
        self.gap_residual.get()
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

    fn require_nonneg_finite(v: f64) -> Result<NonNegFiniteF64, Error> {
        let v = canonical_zero(v);
        NonNegFiniteF64::new(v).map_err(|_| Error::NumericalFailure {
            stage: Stage::Barrier,
        })
    }

    /// Solves `lp` with the HSD Mehrotra predictor-corrector interior-point method.
    ///
    /// # Errors
    ///
    /// Propagates structural errors (`DimensionMismatch`, `Capacity`, `Sparse`); cooperative
    /// limits and numerical breakdowns return [`BarrierOutcome::Stopped`] or
    /// [`BarrierOutcome::Breakdown`].
    pub(crate) fn solve(
        lp: &ScaledLp,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<BarrierOutcome, Error> {
        if lp.row_count() == 0 {
            return Self::solve_empty_rows(lp, policy);
        }

        let std_lp =
            match StandardForm::from_scaled(lp, f64_max(policy.primal_tol(), 1e-9), control) {
                Ok(StandardResult::PrimalInfeasible { ray_hint }) => {
                    return Ok(BarrierOutcome::PrimalInfeasible {
                        ray_hint: RayHint::try_new(ray_hint),
                    });
                }
                Ok(StandardResult::Ready(s)) => s,
                Err(Error::LimitReached(kind)) => return Ok(BarrierOutcome::Stopped(kind)),
                Err(err) => return Err(err),
            };

        if std_lp.col_count() == 0 {
            let empty_x: IndexVec<StdCol, f64> = IndexVec::new();
            let zero_y: IndexVec<LpRow, f64> = IndexVec::try_constant(std_lp.row_count, 0.0)?;
            let point = std_lp.to_barrier_point(lp, &empty_x, &zero_y, 1.0)?;
            return Ok(BarrierOutcome::Solved(point));
        }

        let symbolic = match SymbolicFactor::build(&std_lp, control) {
            Ok(s) => s,
            Err(Error::LimitReached(kind)) => return Ok(BarrierOutcome::Stopped(kind)),
            Err(err) => return Err(err),
        };

        let kd = KernelDispatch::new();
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
            if res.evaluate(&std_lp, &pt, kd).is_err() {
                return Ok(BarrierOutcome::Breakdown(Stage::Barrier));
            }
            match pt.check_termination(
                lp,
                &std_lp,
                &res,
                TermCfg {
                    policy,
                    init_tau_kappa,
                    kd,
                },
            ) {
                Ok(Some(outcome)) => return Ok(outcome),
                Ok(None) => {}
                Err(Error::NumericalFailure { .. }) => {
                    return Ok(BarrierOutcome::Breakdown(Stage::Barrier));
                }
                Err(err) => return Err(err),
            }

            let step_res = step.compute_and_apply(factor_ctx, &mut solver, &mut pt, &res, control);
            match step_res {
                Ok(StepOutcome::Applied) => {}
                Ok(StepOutcome::Breakdown) | Err(Error::NumericalFailure { .. }) => {
                    return Ok(BarrierOutcome::Breakdown(Stage::Barrier));
                }
                Err(Error::LimitReached(kind)) => return Ok(BarrierOutcome::Stopped(kind)),
                Err(err) => return Err(err),
            }

            if let Err(kind) = control.record_iteration() {
                // Allow converging right on the final iteration budget check.
                if res.evaluate(&std_lp, &pt, kd).is_ok() {
                    match pt.check_termination(
                        lp,
                        &std_lp,
                        &res,
                        TermCfg {
                            policy,
                            init_tau_kappa,
                            kd,
                        },
                    ) {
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
                        ray_hint: RayHint::try_new(vec![(lp_col, 1.0)]),
                    });
                }
                (true, false) => {
                    dual_peak.raise(f64_max(-cost, 0.0));
                    range.lower()
                }
                (true, true) => range.lower(),
                (false, true) if cost.total_cmp(&tol).is_gt() => {
                    return Ok(BarrierOutcome::DualInfeasible {
                        ray_hint: RayHint::try_new(vec![(lp_col, -1.0)]),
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
                        ray_hint: RayHint::try_new(vec![(lp_col, sign)]),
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
        let point = Self::new(
            primal,
            IndexVec::new(),
            reduced_costs,
            0.0,
            dual_residual,
            0.0,
        )?;
        Ok(BarrierOutcome::Solved(point))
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
            && self.primal_residual == other.primal_residual
            && self.dual_residual == other.dual_residual
            && self.gap_residual == other.gap_residual
    }
}

/// Result returned by the Rank-2 interior-point barrier solver.
pub(crate) type BarrierOutcome = EngineOutcome<BarrierPoint>;

const MAX_IPM_ITERS: usize = 1_000;

const RAY_ZERO_TOL: f64 = 1e-10;
const INFEAS_REL_TOL: f64 = 1e-7;
const INFEAS_TAU_RATIO: f64 = 1e-7;

#[derive(Clone, Copy)]
struct TermCfg<'a> {
    policy: &'a Policy,
    init_tau_kappa: f64,
    kd: KernelDispatch,
}

/// Checks whether `(pt, res)` satisfies scale-invariant optimality or HSD infeasibility
/// termination conditions, returning `Some(outcome)` when ready to terminate.
impl HsdPoint {
    fn check_termination(
        &self,
        lp: &ScaledLp,
        std_lp: &StandardForm,
        res: &HsdResiduals,
        cfg: TermCfg<'_>,
    ) -> Result<Option<BarrierOutcome>, Error> {
        let TermCfg {
            policy,
            init_tau_kappa,
            kd,
        } = cfg;
        let opt_tol = f64_min(f64_max(policy.primal_tol(), policy.dual_tol()), 1e-8);
        let tau = self.tau;

        if tau.total_cmp(&0.0).is_gt() {
            let p_rel =
                f64_max(res.p_norm, res.u_norm) / (tau * (1.0 + std_lp.b_norm + std_lp.u_norm));
            let d_rel = res.d_norm / (tau * (1.0 + std_lp.c_norm));

            let cx = kd.dot_det(std_lp.costs.as_slice(), self.x.as_slice());
            let by = kd.dot_det(std_lp.rhs.as_slice(), self.y.as_slice());
            let mut uv = 0.0_f64;
            for ((_, bv), &v) in std_lp.boxed.iter().zip(self.v.as_slice()) {
                uv += bv.upper * v;
            }
            let d_obj = by - uv;
            let gap_rel = (cx - d_obj).abs() / (tau + cx.abs() + d_obj.abs());

            if p_rel.total_cmp(&opt_tol).is_le()
                && d_rel.total_cmp(&opt_tol).is_le()
                && gap_rel.total_cmp(&opt_tol).is_le()
            {
                let point = std_lp.to_barrier_point(lp, &self.x, &self.y, tau)?;
                return Ok(Some(BarrierOutcome::Solved(point)));
            }

            // HSD infeasibility detection when tau becomes negligible relative to kappa.
            let tk_ratio = self.tau / f64_max(self.kappa, 1e-300);
            if tk_ratio
                .total_cmp(&(INFEAS_TAU_RATIO * f64_min(1.0, init_tau_kappa)))
                .is_le()
            {
                if d_obj.total_cmp(&0.0).is_gt() {
                    let d_ray_res = self.dual_ray_residual(std_lp)?;
                    if (d_ray_res / d_obj).total_cmp(&INFEAS_REL_TOL).is_le() {
                        let hint = Self::build_dual_ray_hint(&self.y);
                        return Ok(Some(BarrierOutcome::PrimalInfeasible {
                            ray_hint: hint.and_then(RayHint::try_new),
                        }));
                    }
                }
                if cx.total_cmp(&0.0).is_lt() {
                    let p_ray_res = self.primal_ray_residual(std_lp)?;
                    if (p_ray_res / (-cx)).total_cmp(&INFEAS_REL_TOL).is_le() {
                        let hint = Self::build_primal_ray_hint(lp, std_lp, &self.x);
                        return Ok(Some(BarrierOutcome::DualInfeasible {
                            ray_hint: hint.and_then(RayHint::try_new),
                        }));
                    }
                }
            }
        }

        Ok(None)
    }

    fn dual_ray_residual(&self, std_lp: &StandardForm) -> Result<f64, Error> {
        let mut peak = Peak::ZERO;
        for (j, (&zj, &kind)) in self
            .z
            .as_slice()
            .iter()
            .zip(std_lp.kinds.as_slice())
            .enumerate()
        {
            let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
            let mut val = -zj;
            if let VarKind::Boxed { box_idx, .. } = kind {
                val += *self.v.get(box_idx).ok_or(Error::DimensionMismatch)?;
            }
            let (rows, coeffs) = std_lp.col(std_col)?;
            for (&r, &a) in rows.iter().zip(coeffs) {
                val -= a * (*self.y.get(r).ok_or(Error::DimensionMismatch)?);
            }
            peak.raise(val.abs());
        }
        Ok(peak.get())
    }

    fn primal_ray_residual(&self, std_lp: &StandardForm) -> Result<f64, Error> {
        let mut ax: IndexVec<LpRow, f64> = IndexVec::try_constant(std_lp.row_count, 0.0_f64)?;
        for (std_col, &xj) in self.x.iter() {
            let (rows, coeffs) = std_lp.col(std_col)?;
            for (&r, &a) in rows.iter().zip(coeffs) {
                *ax.get_mut(r).ok_or(Error::DimensionMismatch)? += a * xj;
            }
        }
        let mut peak = Peak::ZERO;
        for &v in ax.as_slice() {
            peak.raise(v.abs());
        }
        for (_, bv) in std_lp.boxed.iter() {
            peak.raise(
                self.x
                    .get(bv.col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?
                    .abs(),
            );
        }
        Ok(peak.get())
    }

    fn build_dual_ray_hint(y: &IndexVec<LpRow, f64>) -> Option<Vec<(LpRow, f64)>> {
        let mut peak = Peak::ZERO;
        for &v in y.as_slice() {
            if !v.is_finite() {
                return None;
            }
            peak.raise(v.abs());
        }
        let norm = peak.get();
        if norm.total_cmp(&RAY_ZERO_TOL).is_le() {
            return None;
        }
        let mut ray = Vec::new();
        for (lp_row, &v) in y.iter() {
            let s = v / norm;
            if s.abs().total_cmp(&RAY_ZERO_TOL).is_gt() {
                ray.push((lp_row, s));
            }
        }
        (!ray.is_empty()).then_some(ray)
    }

    fn build_primal_ray_hint(
        lp: &ScaledLp,
        std_lp: &StandardForm,
        x_std: &IndexVec<StdCol, f64>,
    ) -> Option<Vec<(LpCol, f64)>> {
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let mut peak = Peak::ZERO;
        for (&x, &(orig_col, _)) in x_std.as_slice().iter().zip(std_lp.std_to_orig.as_slice()) {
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
        for (&x, &(orig_col, sign)) in x_std.as_slice().iter().zip(std_lp.std_to_orig.as_slice()) {
            if let Some(ColumnKind::Structural(lp_col)) = orig_col.classify(var_count, row_count) {
                let s = (sign.as_f64() * x) / norm;
                if s.abs().total_cmp(&RAY_ZERO_TOL).is_gt() {
                    ray.push((lp_col, s));
                }
            }
        }
        (!ray.is_empty()).then_some(ray)
    }
}
