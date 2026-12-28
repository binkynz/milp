//! Exact certificate reconstruction from floating-point LP outcomes.
//!
//! Reconstruction only ever proposes candidates; every returned proof is verified in
//! full 384-bit [`Value`] arithmetic by [`OptimalityCertificate::verify`],
//! [`FarkasCertificate::verify`], or [`UnboundedRayCertificate::verify`].

use milp_core::domain::Endpoint;
use milp_core::index::IndexVec;
use milp_exact::dyadic::Dyadic;
use milp_exact::value::Value;
use milp_exact::wide::Wide;

use crate::basis::SimplexCore;
use crate::cert::{
    FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate, exact_primal_activity,
};
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;
use crate::slot::{Row, Var};
use crate::solve::exact_lu::{ExactBasis, FactorOutcome};
use crate::state::{self, Status};
use crate::vector::{Peak, Table};

/// Maximum continued-fraction iterations before abandoning reconstruction.
const MAX_CF_STEPS: usize = 64;
/// Default denominator cap for fast continued-fraction reconstruction.
const DEFAULT_MAX_DENOM: i64 = 1_000_000;
/// Default relative tolerance for continued-fraction reconstruction.
const DEFAULT_CF_TOL: f64 = 1e-9;
/// Magnitude below which floating-point values snap directly to exact zero.
const ZERO_SNAP_TOL: f64 = 1e-13;
/// Upper bound on values accepted for continued-fraction integer parts (`< 2^60`).
const MAX_CF_MAG: f64 = 1e18;

/// Verified unbounded ray paired with its exact primal-feasible base point.
pub(super) struct UnboundedProof {
    pub(super) cert: UnboundedRayCertificate,
    pub(super) base: IndexVec<Var, Value>,
}

/// Outcome of attempting to construct and verify an exact certificate.
#[derive(Debug)]
pub(super) enum CertifyResult<T> {
    /// Candidate reconstructed and verified exactly against the model.
    Certified(T),
    /// All reconstruction strategies failed or did not verify.
    Failed,
    /// Cooperative stop condition fired during exact basis factorization.
    Stopped(StopKind),
}

/// Bounded continued-fraction rational approximator over 384-bit [`Value`].
pub(super) struct RationalApprox;

impl RationalApprox {
    /// Approximates finite `value` by a small-denominator [`Value`] within `tol`.
    pub(super) fn reconstruct(value: f64, max_denom: i64, tol: f64) -> Option<Value> {
        if !value.is_finite() || max_denom <= 0 || !tol.is_finite() || tol < 0.0 {
            return None;
        }
        let abs_val = value.abs();
        if abs_val <= ZERO_SNAP_TOL {
            return Some(Value::ZERO);
        }
        if abs_val > MAX_CF_MAG {
            return None;
        }
        let negative = value.is_sign_negative();
        let scale = 1.0 + abs_val;
        let max_d = i128::from(max_denom);

        let mut x = abs_val;
        let mut p_prev = 0_i128;
        let mut p_curr = 1_i128;
        let mut q_prev = 1_i128;
        let mut q_curr = 0_i128;

        for _ in 0..MAX_CF_STEPS {
            let floor_val = x.floor();
            let Some(a) = Self::floor_to_i128(floor_val) else {
                break;
            };
            let Some(p_next) = a.checked_mul(p_curr).and_then(|t| t.checked_add(p_prev)) else {
                break;
            };
            let Some(q_next) = a.checked_mul(q_curr).and_then(|t| t.checked_add(q_prev)) else {
                break;
            };
            if q_next > max_d {
                break;
            }
            p_prev = p_curr;
            p_curr = p_next;
            q_prev = q_curr;
            q_curr = q_next;

            if let Some(approx) = Self::ratio_to_f64(p_curr, q_curr)
                && (approx - abs_val).abs() <= tol * scale
            {
                let signed_p = if negative {
                    p_curr.checked_neg()?
                } else {
                    p_curr
                };
                return Value::new(Wide::from_i128(signed_p), Wide::from_i128(q_curr));
            }
            let frac = x - floor_val;
            if frac <= ZERO_SNAP_TOL {
                break;
            }
            x = 1.0 / frac;
            if !x.is_finite() || x > MAX_CF_MAG {
                break;
            }
        }

        if q_curr > 0
            && let Some(approx) = Self::ratio_to_f64(p_curr, q_curr)
            && (approx - abs_val).abs() <= tol * scale
        {
            let signed_p = if negative {
                p_curr.checked_neg()?
            } else {
                p_curr
            };
            return Value::new(Wide::from_i128(signed_p), Wide::from_i128(q_curr));
        }
        None
    }

    fn floor_to_i128(value: f64) -> Option<i128> {
        if !(0.0..=MAX_CF_MAG).contains(&value) {
            return None;
        }
        Dyadic::from_f64(value)?.scaled_i128(0)
    }

    fn ratio_to_f64(num: i128, den: i128) -> Option<f64> {
        if den <= 0 {
            return None;
        }
        let n = Wide::from_i128(num).to_f64();
        let d = Wide::from_i128(den).to_f64();
        if !n.is_finite() || !d.is_finite() || d <= 0.0 {
            return None;
        }
        Some(n / d)
    }
}

/// Exact certificate builder backed by fast reconstruction and sparse exact LU fallback.
pub(super) struct Certifier<'a> {
    model: &'a Model,
}

impl<'a> Certifier<'a> {
    pub(super) const fn new(model: &'a Model) -> Certifier<'a> {
        Certifier { model }
    }

    /// Reconstructs and verifies an exact [`OptimalityCertificate`] from `core`.
    pub(super) fn certify_optimal(
        &self,
        core: &SimplexCore,
        control: &mut RunControl<'_>,
    ) -> Result<CertifyResult<OptimalityCertificate>, Error> {
        // 1. Fast O(nnz) continued-fraction reconstruction with exact nonbasic bounds.
        if let (Some(primal), Some(dual)) = (
            self.reconstruct_primal(core, ReconMode::Rational)?,
            self.reconstruct_dual(core, ReconMode::Rational)?,
        ) && let Ok(cert) = OptimalityCertificate::verify(self.model, primal, dual)
        {
            return Ok(CertifyResult::Certified(cert));
        }

        // 2. Exact sparse Markowitz LU solve of the active basis.
        match ExactBasis::factor(self.model, core.state().partition(), control)? {
            FactorOutcome::Stopped(stop) => return Ok(CertifyResult::Stopped(stop)),
            FactorOutcome::Factored(basis) => {
                if let (Some(primal), Some(dual)) = (
                    basis.solve_primal(self.model, core.state(), core.scaling())?,
                    basis.solve_dual(self.model)?,
                ) && let Ok(cert) = OptimalityCertificate::verify(self.model, primal, dual)
                {
                    return Ok(CertifyResult::Certified(cert));
                }
            }
            FactorOutcome::Singular | FactorOutcome::Overflow => {}
        }

        // 3. Exact dyadic fallback for already-exact binary-fraction solutions.
        if let (Some(primal), Some(dual)) = (
            self.reconstruct_primal(core, ReconMode::Dyadic)?,
            self.reconstruct_dual(core, ReconMode::Dyadic)?,
        ) && let Ok(cert) = OptimalityCertificate::verify(self.model, primal, dual)
        {
            return Ok(CertifyResult::Certified(cert));
        }

        Ok(CertifyResult::Failed)
    }

    /// Reconstructs and verifies an exact [`FarkasCertificate`] from `farkas`.
    pub(super) fn certify_infeasible(
        &self,
        core: &SimplexCore,
        farkas: &IndexVec<Row, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<CertifyResult<FarkasCertificate>, Error> {
        if farkas.len() != self.model.row_count() {
            return Err(Error::DimensionMismatch);
        }
        let max_abs = Self::max_finite_abs(farkas.as_slice());
        if max_abs <= 0.0 {
            return Ok(CertifyResult::Failed);
        }
        // 1. Fast dyadic conversion with row-bound sign masking.
        let dyadic_mults = self.build_masked_farkas(farkas, max_abs, ReconMode::Dyadic)?;
        if !dyadic_mults.is_empty()
            && let Ok(cert) = FarkasCertificate::verify(self.model, &dyadic_mults)
        {
            return Ok(CertifyResult::Certified(cert));
        }
        // 2. Fast continued-fraction conversion on normalized multipliers.
        let cf_mults = self.build_masked_farkas(farkas, max_abs, ReconMode::Rational)?;
        if !cf_mults.is_empty()
            && let Ok(cert) = FarkasCertificate::verify(self.model, &cf_mults)
        {
            return Ok(CertifyResult::Certified(cert));
        }

        // 3. Exact basis transpose solve with snapped {-1, 0, +1} RHS.
        match ExactBasis::factor(self.model, core.state().partition(), control)? {
            FactorOutcome::Stopped(stop) => return Ok(CertifyResult::Stopped(stop)),
            FactorOutcome::Factored(basis) => {
                if let Some(mults) = basis.solve_farkas(self.model, farkas)?
                    && let Ok(cert) = FarkasCertificate::verify(self.model, &mults)
                {
                    return Ok(CertifyResult::Certified(cert));
                }
            }
            FactorOutcome::Singular | FactorOutcome::Overflow => {}
        }

        Ok(CertifyResult::Failed)
    }

    /// Reconstructs an exact feasible base point and improving recession ray.
    pub(super) fn certify_unbounded(
        &self,
        core: &SimplexCore,
        ray: &IndexVec<Var, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<CertifyResult<UnboundedProof>, Error> {
        if ray.len() != self.model.var_count() {
            return Err(Error::DimensionMismatch);
        }

        // Obtain an exact primal-feasible base point first.
        let mut cached_basis: Option<ExactBasis> = None;
        let base_primal = if let Some(candidate) =
            self.reconstruct_primal(core, ReconMode::Rational)?
            && self.is_primal_feasible_safe(&candidate)?
        {
            Some(candidate)
        } else if let Some(candidate) = self.reconstruct_primal(core, ReconMode::Dyadic)?
            && self.is_primal_feasible_safe(&candidate)?
        {
            Some(candidate)
        } else {
            match ExactBasis::factor(self.model, core.state().partition(), control)? {
                FactorOutcome::Stopped(stop) => return Ok(CertifyResult::Stopped(stop)),
                FactorOutcome::Factored(basis) => {
                    let solved = basis.solve_primal(self.model, core.state(), core.scaling())?;
                    cached_basis = Some(basis);
                    match solved {
                        Some(candidate) if self.is_primal_feasible_safe(&candidate)? => {
                            Some(candidate)
                        }
                        _ => None,
                    }
                }
                FactorOutcome::Singular | FactorOutcome::Overflow => None,
            }
        };
        let Some(base_primal) = base_primal else {
            return Ok(CertifyResult::Failed);
        };

        let max_abs = Self::max_finite_abs(ray.as_slice());
        if max_abs > 0.0 {
            // 1. Fast continued-fraction ray on normalized entries.
            let cf_dir = Self::build_ray(ray, max_abs, ReconMode::Rational);
            if !cf_dir.is_empty()
                && let Ok(cert) = UnboundedRayCertificate::verify(self.model, &base_primal, &cf_dir)
            {
                return Ok(CertifyResult::Certified(UnboundedProof {
                    cert,
                    base: base_primal,
                }));
            }
            // 2. Dyadic ray on unscaled entries.
            let dyadic_dir = Self::build_ray(ray, 1.0, ReconMode::Dyadic);
            if !dyadic_dir.is_empty()
                && let Ok(cert) =
                    UnboundedRayCertificate::verify(self.model, &base_primal, &dyadic_dir)
            {
                return Ok(CertifyResult::Certified(UnboundedProof {
                    cert,
                    base: base_primal,
                }));
            }
        }

        // 3. Exact basis solve on normalized nonbasic ray entries.
        let basis = match cached_basis {
            Some(b) => Some(b),
            None => match ExactBasis::factor(self.model, core.state().partition(), control)? {
                FactorOutcome::Stopped(stop) => return Ok(CertifyResult::Stopped(stop)),
                FactorOutcome::Factored(b) => Some(b),
                FactorOutcome::Singular | FactorOutcome::Overflow => None,
            },
        };
        if let Some(basis) = basis
            && let Some(exact_dir) = basis.solve_recession_ray(self.model, ray)?
            && let Ok(cert) = UnboundedRayCertificate::verify(self.model, &base_primal, &exact_dir)
        {
            return Ok(CertifyResult::Certified(UnboundedProof {
                cert,
                base: base_primal,
            }));
        }

        Ok(CertifyResult::Failed)
    }

    fn reconstruct_primal(
        &self,
        core: &SimplexCore,
        mode: ReconMode,
    ) -> Result<Option<IndexVec<Var, Value>>, Error> {
        let state = core.state();
        let scaling = core.scaling();
        let mut out: IndexVec<Var, Value> = IndexVec::with_capacity(self.model.var_count());

        for var in self.model.bounds().keys() {
            let col = state::structural_col(var);
            let status = state
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            let interval = self.model.var_bounds(var).ok_or(Error::DimensionMismatch)?;
            let val = match status {
                Status::AtLower | Status::Fixed => match *interval.lower() {
                    Endpoint::Finite(lo) => Some(Value::from_i64(lo)),
                    Endpoint::Unbounded => None,
                },
                Status::AtUpper => match *interval.upper() {
                    Endpoint::Finite(hi) => Some(Value::from_i64(hi)),
                    Endpoint::Unbounded => None,
                },
                Status::Basic { .. } | Status::SuperBasic => {
                    let raw = state.primal().at(col)?;
                    let unscaled = scaling.unscale_primal(var, raw);
                    mode.convert(unscaled)
                }
            };
            let Some(exact) = val else {
                return Ok(None);
            };
            let _ = out.push(exact)?;
        }
        Ok(Some(out))
    }

    fn reconstruct_dual(
        &self,
        core: &SimplexCore,
        mode: ReconMode,
    ) -> Result<Option<IndexVec<Row, Value>>, Error> {
        let state = core.state();
        let scaling = core.scaling();
        let var_count = self.model.var_count();
        let mut out: IndexVec<Row, Value> = IndexVec::with_capacity(self.model.row_count());

        for row in self.model.row_bounds().keys() {
            let logical_col = state::logical_col(var_count, row)?;
            let status = state
                .partition()
                .status(logical_col)
                .ok_or(Error::DimensionMismatch)?;
            let interval = self.model.row_bound(row).ok_or(Error::DimensionMismatch)?;
            let val = if status.is_basic()
                || (interval.lower().is_unbounded() && interval.upper().is_unbounded())
            {
                Some(Value::ZERO)
            } else {
                let raw = state.dual().at(row)?;
                let unscaled = scaling.unscale_dual(row, raw);
                mode.convert(unscaled)
            };
            let Some(exact) = val else {
                return Ok(None);
            };
            let _ = out.push(exact)?;
        }
        Ok(Some(out))
    }

    fn build_masked_farkas(
        &self,
        farkas: &IndexVec<Row, f64>,
        max_abs: f64,
        mode: ReconMode,
    ) -> Result<Vec<(Row, Value)>, Error> {
        let cutoff = ZERO_SNAP_TOL * max_abs;
        let mut out: Vec<(Row, Value)> = Vec::new();
        for (row, &raw) in farkas.iter() {
            if !raw.is_finite() || raw.abs() <= cutoff {
                continue;
            }
            let interval = self.model.row_bound(row).ok_or(Error::DimensionMismatch)?;
            let lo_fin = interval.lower().is_finite();
            let hi_fin = interval.upper().is_finite();
            let wrong_side = (raw > 0.0 && !lo_fin) || (raw < 0.0 && !hi_fin);
            if wrong_side {
                continue;
            }
            let scaled = match mode {
                ReconMode::Rational => raw / max_abs,
                ReconMode::Dyadic => raw,
            };
            if let Some(exact) = mode.convert(scaled)
                && !exact.is_zero()
            {
                out.push((row, exact));
            }
        }
        Ok(out)
    }

    fn build_ray(ray: &IndexVec<Var, f64>, divisor: f64, mode: ReconMode) -> Vec<(Var, Value)> {
        let cutoff = ZERO_SNAP_TOL * divisor;
        let mut out: Vec<(Var, Value)> = Vec::new();
        for (var, &raw) in ray.iter() {
            if !raw.is_finite() || raw.abs() <= cutoff {
                continue;
            }
            let scaled = raw / divisor;
            if let Some(exact) = mode.convert(scaled)
                && !exact.is_zero()
            {
                out.push((var, exact));
            }
        }
        out
    }

    fn is_primal_feasible_safe(&self, primal: &IndexVec<Var, Value>) -> Result<bool, Error> {
        match self.is_primal_feasible(primal) {
            Ok(feasible) => Ok(feasible),
            Err(Error::NumericalFailure { .. }) => Ok(false),
            Err(err) => Err(err),
        }
    }

    fn is_primal_feasible(&self, primal: &IndexVec<Var, Value>) -> Result<bool, Error> {
        for (var, x) in primal.iter() {
            let interval = self.model.var_bounds(var).ok_or(Error::DimensionMismatch)?;
            if let Endpoint::Finite(lo) = *interval.lower()
                && x < &Value::from_i64(lo)
            {
                return Ok(false);
            }
            if let Endpoint::Finite(hi) = *interval.upper()
                && x > &Value::from_i64(hi)
            {
                return Ok(false);
            }
        }
        for (row, interval) in self.model.row_bounds().iter() {
            let activity = exact_primal_activity(self.model, primal, row)?;
            if let Endpoint::Finite(lo) = *interval.lower()
                && activity < Value::from_i64(lo)
            {
                return Ok(false);
            }
            if let Endpoint::Finite(hi) = *interval.upper()
                && activity > Value::from_i64(hi)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Largest finite absolute value (`0.0` when all entries are zero or non-finite).
    /// Intentionally skips non-finite entries so callers can still mask/reconstruct rays.
    fn max_finite_abs(values: &[f64]) -> f64 {
        let mut peak = Peak::ZERO;
        for &v in values {
            if v.is_finite() {
                peak.raise(v.abs());
            }
        }
        peak.get()
    }
}

#[derive(Clone, Copy, Debug)]
enum ReconMode {
    Rational,
    Dyadic,
}

impl ReconMode {
    fn convert(self, value: f64) -> Option<Value> {
        match self {
            ReconMode::Rational => {
                RationalApprox::reconstruct(value, DEFAULT_MAX_DENOM, DEFAULT_CF_TOL)
            }
            ReconMode::Dyadic => {
                if !value.is_finite() {
                    return None;
                }
                if value.abs() <= ZERO_SNAP_TOL {
                    Some(Value::ZERO)
                } else {
                    Value::from_f64(value)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_exact::value::Value;
    use milp_exact::wide::Wide;

    use super::RationalApprox;

    #[test]
    fn reconstructs_common_rationals_and_rejects_non_finite() {
        let third = RationalApprox::reconstruct(1.0 / 3.0, 1_000, 1e-9);
        assert_eq!(third, Value::new(Wide::from_i64(1), Wide::from_i64(3)));

        let neg_seventh = RationalApprox::reconstruct(-2.0 / 7.0, 1_000, 1e-9);
        assert_eq!(
            neg_seventh,
            Value::new(Wide::from_i64(-2), Wide::from_i64(7))
        );

        assert_eq!(
            RationalApprox::reconstruct(-0.0, 1_000, 1e-9),
            Some(Value::ZERO)
        );
        assert_eq!(
            RationalApprox::reconstruct(1e-15, 1_000, 1e-9),
            Some(Value::ZERO)
        );
        assert_eq!(RationalApprox::reconstruct(f64::NAN, 1_000, 1e-9), None);
        assert_eq!(
            RationalApprox::reconstruct(f64::INFINITY, 1_000, 1e-9),
            None
        );
        assert_eq!(
            RationalApprox::reconstruct(f64::NEG_INFINITY, 1_000, 1e-9),
            None
        );
        assert_eq!(RationalApprox::reconstruct(1e154, 1_000, 1e-9), None);
    }

    #[test]
    fn reconstruct_handles_full_ieee_edge_alphabet_without_panic() {
        for &value in milp_testkit::numeric::IEEE_EDGE_F64 {
            let result = RationalApprox::reconstruct(value, 1_000_000, 1e-9);
            if !value.is_finite() || value.abs() > 1e18 {
                assert_eq!(result, None, "value={value:?}");
            } else if value.abs() <= 1e-13 {
                assert_eq!(result, Some(Value::ZERO), "value={value:?}");
            } else if let Some(exact) = result {
                assert!(exact.denominator() >= Wide::ONE);
            }
        }
    }
}
