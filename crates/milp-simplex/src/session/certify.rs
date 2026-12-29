//! Unified exact certification pipeline converting uncertified simplex outcomes into
//! self-verifying LP proof certificates and sound stopped dual bounds.
//!
//! Reconstruction order for `Optimal`, `PrimalInfeasible`, and `DualInfeasible`:
//! continued-fraction convergent -> exact basis linear solve -> exact dyadic decoding.

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::{IndexVec, Key};
use milp_exact::dyadic::mul_pow2;

use super::LpOutcome;
use super::certify_basis::{
    solve_basis_farkas, solve_basis_optimal, solve_basis_unbounded, try_exact_dual_bound,
};
use crate::basis::Status;
use crate::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, ReconMode, UnboundedRayCertificate,
    reconstruct_f64_cert,
};
use crate::lp::{Scaling, WorkingView};
use crate::simplex::{EngineState, PhaseOutcome};
use crate::types::{Coeff, Error, LpCol, LpRow, RunControl, Stage, StopKind, structural_col};

/// Internal classification returned by [`certify_phase_outcome`].
pub(super) enum CertResolution {
    /// Terminal outcome ready to return directly to the caller.
    Done(LpOutcome),
    /// Solver reported `Optimal` but exact verification failed.
    OptimalCertFailed,
    /// Solver reported `DualInfeasible` without a verified unbounded ray certificate.
    DualInfeasibleUncertified,
    /// Numerical or certification breakdown prevented producing a valid outcome.
    Breakdown(Stage),
    /// Fixed-width exact arithmetic overflowed without arbitrary-precision support.
    ExactOverflow,
}

/// Certifies `phase` against `view`, `scaling`, and `state`.
/// # Errors
/// Propagates non-recoverable structural errors (`Invariant`, `DimensionMismatch`, `Capacity`).
pub(super) fn certify_phase_outcome(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    phase: PhaseOutcome,
    control: &mut RunControl<'_>,
) -> Result<CertResolution, Error> {
    match phase {
        PhaseOutcome::Optimal => certify_optimal(view, scaling, state, control),
        PhaseOutcome::PrimalInfeasible { ray_hint } => {
            certify_infeasible(view, scaling, state, ray_hint.as_deref(), control)
        }
        PhaseOutcome::DualInfeasible { ray_hint } => {
            certify_unbounded(view, scaling, state, ray_hint.as_deref(), control)
        }
        PhaseOutcome::Stopped(kind) => Ok(CertResolution::Done(build_stopped(
            view, scaling, state, kind, control,
        )?)),
        PhaseOutcome::Breakdown(brk_stage) => Ok(CertResolution::Breakdown(brk_stage)),
    }
}

/// Unscales all structural primal values when every entry is finite.
pub(super) fn unscale_primal_vec(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
) -> Option<IndexVec<LpCol, f64>> {
    let mut out = IndexVec::with_capacity(view.model().var_count());
    for lp_col in view.model().all_var_bounds().keys() {
        let scaled = *state.iterate.primal.get(structural_col(lp_col))?;
        let val = scaling.unscale_primal(lp_col, scaled)?;
        if !val.is_finite() {
            return None;
        }
        out.push(val).ok()?;
    }
    Some(out)
}

pub(super) fn unscale_dual_vec(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
) -> Option<IndexVec<LpRow, f64>> {
    let mut out = IndexVec::with_capacity(view.model().row_count());
    for lp_row in view.model().all_row_bounds().keys() {
        let scaled = *state.iterate.dual.get(lp_row)?;
        let val = scaling.unscale_dual(lp_row, scaled)?;
        if !val.is_finite() {
            return None;
        }
        out.push(val).ok()?;
    }
    Some(out)
}

pub(super) fn reconstruct_vec<K: Key>(
    values: &IndexVec<K, f64>,
    mode: ReconMode,
) -> Option<IndexVec<K, CertValue>> {
    let mut out = IndexVec::with_capacity(values.len());
    for (_, &v) in values.iter() {
        out.push(reconstruct_f64_cert(v, mode)?).ok()?;
    }
    Some(out)
}

pub(super) fn nonbasic_exact_value(bounds: Interval<Coeff>, status: Status) -> CertValue {
    match status {
        Status::AtLower | Status::Fixed => bounds
            .lower()
            .as_finite()
            .map_or(CertValue::ZERO, |v| CertValue::from_i64(v.get())),
        Status::AtUpper => bounds
            .upper()
            .as_finite()
            .map_or(CertValue::ZERO, |v| CertValue::from_i64(v.get())),
        Status::Basic(_) | Status::Free | Status::SuperBasic => CertValue::ZERO,
    }
}

fn build_stopped(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    kind: StopKind,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let dual_bound = try_exact_dual_bound(view, scaling, state, control)?;
    let primal = unscale_primal_vec(view, scaling, state);
    Ok(LpOutcome::Stopped {
        kind,
        dual_bound,
        primal,
    })
}

fn stopped_on_limit(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    control: &mut RunControl<'_>,
) -> Result<CertResolution, Error> {
    match control.stop_reason().or_else(|| control.check_stop()) {
        Some(kind) => Ok(CertResolution::Done(build_stopped(
            view, scaling, state, kind, control,
        )?)),
        None => Err(Error::LimitReached),
    }
}

fn certify_optimal(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    control: &mut RunControl<'_>,
) -> Result<CertResolution, Error> {
    if view.model().row_count() == 0 {
        return certify_empty_rows_optimal(view, scaling, state);
    }
    if let Some(res) = try_recon_optimal(view, scaling, state, ReconMode::Rational)? {
        return Ok(res);
    }
    match solve_basis_optimal(view, state.basis.partition(), control) {
        Ok(Some(cert)) => return Ok(CertResolution::Done(LpOutcome::Optimal(cert))),
        Ok(None) | Err(Error::SingularBasis | Error::NumericalFailure { .. }) => {}
        Err(Error::ExactOverflow) => return Ok(CertResolution::ExactOverflow),
        Err(Error::LimitReached) => return stopped_on_limit(view, scaling, state, control),
        Err(err) => return Err(err),
    }
    if let Some(res) = try_recon_optimal(view, scaling, state, ReconMode::Dyadic)? {
        return Ok(res);
    }
    Ok(CertResolution::OptimalCertFailed)
}

fn certify_empty_rows_optimal(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
) -> Result<CertResolution, Error> {
    let dual = IndexVec::new();
    let mut primal = IndexVec::with_capacity(view.model().var_count());
    for lp_col in view.model().all_var_bounds().keys() {
        let status = state
            .basis
            .partition()
            .status(structural_col(lp_col))
            .ok_or(Error::DimensionMismatch)?;
        let bounds = view.var_bounds(lp_col).ok_or(Error::DimensionMismatch)?;
        let _ = primal.push(nonbasic_exact_value(bounds, status))?;
    }
    match OptimalityCertificate::verify(view, primal, dual) {
        Ok(cert) => return Ok(CertResolution::Done(LpOutcome::Optimal(cert))),
        Err(Error::ExactOverflow) => return Ok(CertResolution::ExactOverflow),
        Err(Error::InvalidCertificate(_)) => {}
        Err(err) => return Err(err),
    }
    for mode in [ReconMode::Rational, ReconMode::Dyadic] {
        if let Some(res) = try_recon_optimal(view, scaling, state, mode)? {
            return Ok(res);
        }
    }
    Ok(CertResolution::OptimalCertFailed)
}

fn try_recon_optimal(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    mode: ReconMode,
) -> Result<Option<CertResolution>, Error> {
    let (Some(p_f64), Some(d_f64)) = (
        unscale_primal_vec(view, scaling, state),
        unscale_dual_vec(view, scaling, state),
    ) else {
        return Ok(None);
    };
    let (Some(primal), Some(dual)) = (reconstruct_vec(&p_f64, mode), reconstruct_vec(&d_f64, mode))
    else {
        return Ok(None);
    };
    match OptimalityCertificate::verify(view, primal, dual) {
        Ok(cert) => Ok(Some(CertResolution::Done(LpOutcome::Optimal(cert)))),
        Err(Error::ExactOverflow) => Ok(Some(CertResolution::ExactOverflow)),
        Err(Error::InvalidCertificate(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

fn certify_infeasible(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    ray_hint: Option<&[(LpRow, f64)]>,
    control: &mut RunControl<'_>,
) -> Result<CertResolution, Error> {
    if view.model().var_count() == 0 {
        for row in view.model().all_row_bounds().keys() {
            let iv = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            let ray = if matches!(*iv.lower(), Endpoint::Finite(lo) if lo.get() > 0) {
                Some(vec![(row, CertValue::ONE)])
            } else if matches!(*iv.upper(), Endpoint::Finite(hi) if hi.get() < 0) {
                Some(vec![(row, CertValue::from_i64(-1))])
            } else {
                None
            };
            if let Some(dual_ray) = ray {
                match FarkasCertificate::verify(view, dual_ray) {
                    Ok(cert) => return Ok(CertResolution::Done(LpOutcome::Infeasible(cert))),
                    Err(Error::ExactOverflow) => return Ok(CertResolution::ExactOverflow),
                    Err(Error::InvalidCertificate(_)) => {}
                    Err(err) => return Err(err),
                }
            }
        }
    }
    if let Some(hint) = ray_hint
        && let Some(res) = try_recon_farkas(view, scaling, hint, ReconMode::Rational)?
    {
        return Ok(res);
    }
    if view.model().row_count() > 0 {
        match solve_basis_farkas(view, scaling, state, control) {
            Ok(Some(cert)) => return Ok(CertResolution::Done(LpOutcome::Infeasible(cert))),
            Ok(None) | Err(Error::SingularBasis | Error::NumericalFailure { .. }) => {}
            Err(Error::ExactOverflow) => return Ok(CertResolution::ExactOverflow),
            Err(Error::LimitReached) => {
                return Ok(CertResolution::Done(build_stopped(
                    view,
                    scaling,
                    state,
                    control.stop_reason().unwrap_or(StopKind::IterLimit),
                    control,
                )?));
            }
            Err(err) => return Err(err),
        }
    }
    if let Some(hint) = ray_hint
        && let Some(res) = try_recon_farkas(view, scaling, hint, ReconMode::Dyadic)?
    {
        return Ok(res);
    }
    Ok(CertResolution::Breakdown(Stage::Certification))
}

fn try_recon_farkas(
    view: WorkingView<'_>,
    scaling: &Scaling,
    hint: &[(LpRow, f64)],
    mode: ReconMode,
) -> Result<Option<CertResolution>, Error> {
    let mut ray = Vec::with_capacity(hint.len());
    for &(row, val) in hint {
        let Some(r_exp) = scaling.row_exp(row) else {
            return Ok(None);
        };
        let unscaled = mul_pow2(val, i32::from(r_exp));
        if !unscaled.is_finite() {
            return Ok(None);
        }
        let Some(exact) = reconstruct_f64_cert(unscaled, mode) else {
            return Ok(None);
        };
        if !exact.is_zero() {
            ray.push((row, exact));
        }
    }
    if ray.is_empty() {
        return Ok(None);
    }
    match FarkasCertificate::verify(view, ray) {
        Ok(cert) => Ok(Some(CertResolution::Done(LpOutcome::Infeasible(cert)))),
        Err(Error::ExactOverflow) => Ok(Some(CertResolution::ExactOverflow)),
        Err(Error::InvalidCertificate(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

fn certify_unbounded(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    ray_hint: Option<&[(LpCol, f64)]>,
    control: &mut RunControl<'_>,
) -> Result<CertResolution, Error> {
    if let Some(hint) = ray_hint
        && let Some(res) = try_recon_unbounded(view, scaling, state, hint, ReconMode::Rational)?
    {
        return Ok(res);
    }
    if view.model().row_count() > 0 {
        match solve_basis_unbounded(view, state.basis.partition(), ray_hint, control) {
            Ok(Some(cert)) => return Ok(CertResolution::Done(LpOutcome::Unbounded(cert))),
            Ok(None) | Err(Error::SingularBasis | Error::NumericalFailure { .. }) => {}
            Err(Error::ExactOverflow) => return Ok(CertResolution::ExactOverflow),
            Err(Error::LimitReached) => {
                return Ok(CertResolution::Done(build_stopped(
                    view,
                    scaling,
                    state,
                    control.stop_reason().unwrap_or(StopKind::IterLimit),
                    control,
                )?));
            }
            Err(err) => return Err(err),
        }
    }
    if let Some(hint) = ray_hint
        && let Some(res) = try_recon_unbounded(view, scaling, state, hint, ReconMode::Dyadic)?
    {
        return Ok(res);
    }
    Ok(CertResolution::DualInfeasibleUncertified)
}

fn try_recon_unbounded(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    hint: &[(LpCol, f64)],
    mode: ReconMode,
) -> Result<Option<CertResolution>, Error> {
    let Some(base_f64) = unscale_primal_vec(view, scaling, state) else {
        return Ok(None);
    };
    let Some(base_point) = reconstruct_vec(&base_f64, mode) else {
        return Ok(None);
    };
    let mut ray = Vec::with_capacity(hint.len());
    for &(col, val) in hint {
        let Some(unscaled) = scaling.unscale_primal(col, val) else {
            return Ok(None);
        };
        if !unscaled.is_finite() {
            return Ok(None);
        }
        let Some(exact) = reconstruct_f64_cert(unscaled, mode) else {
            return Ok(None);
        };
        if !exact.is_zero() {
            ray.push((col, exact));
        }
    }
    if ray.is_empty() {
        return Ok(None);
    }
    match UnboundedRayCertificate::verify(view, base_point, ray) {
        Ok(cert) => Ok(Some(CertResolution::Done(LpOutcome::Unbounded(cert)))),
        Err(Error::ExactOverflow) => Ok(Some(CertResolution::ExactOverflow)),
        Err(Error::InvalidCertificate(_)) => Ok(None),
        Err(err) => Err(err),
    }
}
