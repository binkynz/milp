//! Unified exact certification pipeline converting uncertified simplex outcomes into
//! self-verifying LP proof certificates and sound stopped dual bounds.
//!
//! Reconstruction order for `Optimal`, `PrimalInfeasible`, and `DualInfeasible`:
//! continued-fraction convergent -> exact basis linear solve -> exact dyadic decoding.

use milp_core::clock::{RunControl, StopKind};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Interval};
use milp_core::index::{IndexVec, Key};
use milp_exact::dyadic::mul_pow2;

use super::LpOutcome;
pub(super) mod basis;

use self::basis::{
    solve_basis_farkas, solve_basis_optimal, solve_basis_unbounded, try_exact_dual_bound,
};
use crate::basis::{NonbasicStatus, Status};
use crate::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, ReconMode, UnboundedRayCertificate,
    reconstruct_f64_cert,
};
use crate::error::{Error, Stage};
use crate::lp::{Col, Scaling, WorkingView};
use crate::simplex::{EngineState, PhaseOutcome};

/// Internal classification returned by [`Certifier::certify`].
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
        Status::Nonbasic(NonbasicStatus::AtLower | NonbasicStatus::Fixed) => bounds
            .lower()
            .as_finite()
            .map_or(CertValue::ZERO, |v| CertValue::from_i64(v.get())),
        Status::Nonbasic(NonbasicStatus::AtUpper) => bounds
            .upper()
            .as_finite()
            .map_or(CertValue::ZERO, |v| CertValue::from_i64(v.get())),
        Status::Basic(_) | Status::Nonbasic(NonbasicStatus::Free | NonbasicStatus::SuperBasic) => {
            CertValue::ZERO
        }
    }
}

/// Exact certification runner converting uncertified simplex outcomes into proof certificates.
pub(super) struct Certifier<'a> {
    view: WorkingView<'a>,
    scaling: &'a Scaling,
    state: &'a EngineState,
}

impl<'a> Certifier<'a> {
    /// Creates a certifier borrowed over `view`, `scaling`, and `state`.
    #[must_use]
    pub(super) const fn new(
        view: WorkingView<'a>,
        scaling: &'a Scaling,
        state: &'a EngineState,
    ) -> Self {
        Self {
            view,
            scaling,
            state,
        }
    }

    /// Certifies `phase` against `self.view`, `self.scaling`, and `self.state`.
    /// # Errors
    /// Propagates non-recoverable structural errors (`Invariant`, `DimensionMismatch`, `Capacity`).
    pub(super) fn certify(
        &self,
        phase: PhaseOutcome,
        control: &mut RunControl<'_>,
    ) -> Result<CertResolution, Error> {
        match phase {
            PhaseOutcome::Solved(()) => self.certify_optimal(control),
            PhaseOutcome::PrimalInfeasible { ray_hint } => {
                self.certify_infeasible(ray_hint.as_deref(), control)
            }
            PhaseOutcome::DualInfeasible { ray_hint } => {
                self.certify_unbounded(ray_hint.as_deref(), control)
            }
            PhaseOutcome::Stopped(kind) => {
                Ok(CertResolution::Done(self.build_stopped(kind, control)?))
            }
            PhaseOutcome::Breakdown(brk_stage) => Ok(CertResolution::Breakdown(brk_stage)),
        }
    }
    fn build_stopped(
        &self,
        kind: StopKind,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        let dual_bound = try_exact_dual_bound(self.view, self.scaling, self.state, control)?;
        let primal = self.scaling.unscale_primal_vec(&self.state.iterate.primal);
        Ok(LpOutcome::stopped(kind, dual_bound, primal))
    }

    /// Executes the shared 3-stage certification ladder:
    /// `ReconMode::Rational` -> exact basis linear solve -> `ReconMode::Dyadic`.
    fn ladder(
        &self,
        control: &mut RunControl<'_>,
        fallback: CertResolution,
        try_recon: impl Fn(ReconMode) -> Result<Option<CertResolution>, Error>,
        try_basis: impl FnOnce(&mut RunControl<'_>) -> Result<Option<LpOutcome>, Error>,
    ) -> Result<CertResolution, Error> {
        if let Some(res) = try_recon(ReconMode::Rational)? {
            return Ok(res);
        }
        match try_basis(control) {
            Ok(Some(outcome)) => return Ok(CertResolution::Done(outcome)),
            Ok(None) | Err(Error::SingularBasis | Error::NumericalFailure { .. }) => {}
            Err(Error::ExactOverflow) => return Ok(CertResolution::ExactOverflow),
            Err(Error::LimitReached(kind)) => {
                return Ok(CertResolution::Done(self.build_stopped(kind, control)?));
            }
            Err(err) => return Err(err),
        }
        if let Some(res) = try_recon(ReconMode::Dyadic)? {
            return Ok(res);
        }
        Ok(fallback)
    }

    fn certify_optimal(&self, control: &mut RunControl<'_>) -> Result<CertResolution, Error> {
        if self.view.model().row_count() == 0 {
            return self.certify_empty_rows_optimal();
        }
        self.ladder(
            control,
            CertResolution::OptimalCertFailed,
            |mode| self.try_recon_optimal(mode),
            |ctrl| {
                Ok(
                    solve_basis_optimal(self.view, self.state.basis.partition(), ctrl)?
                        .map(LpOutcome::Optimal),
                )
            },
        )
    }

    fn certify_empty_rows_optimal(&self) -> Result<CertResolution, Error> {
        let dual = IndexVec::new();
        let mut primal = IndexVec::with_capacity(self.view.model().var_count());
        for lp_col in self.view.model().all_var_bounds().keys() {
            let status = self
                .state
                .basis
                .partition()
                .status(Col::structural(lp_col))
                .ok_or(Error::DimensionMismatch)?;
            let bounds = self
                .view
                .var_bounds(lp_col)
                .ok_or(Error::DimensionMismatch)?;
            let _ = primal.push(nonbasic_exact_value(bounds, status))?;
        }
        match OptimalityCertificate::verify(self.view, primal, dual) {
            Ok(cert) => return Ok(CertResolution::Done(LpOutcome::Optimal(cert))),
            Err(Error::ExactOverflow) => return Ok(CertResolution::ExactOverflow),
            Err(Error::InvalidCertificate(_)) => {}
            Err(err) => return Err(err),
        }
        for mode in [ReconMode::Rational, ReconMode::Dyadic] {
            if let Some(res) = self.try_recon_optimal(mode)? {
                return Ok(res);
            }
        }
        Ok(CertResolution::OptimalCertFailed)
    }

    fn try_recon_optimal(&self, mode: ReconMode) -> Result<Option<CertResolution>, Error> {
        let (Some(p_f64), Some(d_f64)) = (
            self.scaling.unscale_primal_vec(&self.state.iterate.primal),
            self.scaling.unscale_dual_vec(&self.state.iterate.dual),
        ) else {
            return Ok(None);
        };
        let (Some(primal), Some(dual)) =
            (reconstruct_vec(&p_f64, mode), reconstruct_vec(&d_f64, mode))
        else {
            return Ok(None);
        };
        match OptimalityCertificate::verify(self.view, primal, dual) {
            Ok(cert) => Ok(Some(CertResolution::Done(LpOutcome::Optimal(cert)))),
            Err(Error::ExactOverflow) => Ok(Some(CertResolution::ExactOverflow)),
            Err(Error::InvalidCertificate(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn certify_infeasible(
        &self,
        ray_hint: Option<&[(LpRow, f64)]>,
        control: &mut RunControl<'_>,
    ) -> Result<CertResolution, Error> {
        if self.view.model().var_count() == 0 {
            for row in self.view.model().all_row_bounds().keys() {
                let iv = self.view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
                let ray = if matches!(*iv.lower(), Endpoint::Finite(lo) if lo.get() > 0) {
                    Some(vec![(row, CertValue::ONE)])
                } else if matches!(*iv.upper(), Endpoint::Finite(hi) if hi.get() < 0) {
                    Some(vec![(row, CertValue::from_i64(-1))])
                } else {
                    None
                };
                if let Some(dual_ray) = ray {
                    match FarkasCertificate::verify(self.view, dual_ray) {
                        Ok(cert) => return Ok(CertResolution::Done(LpOutcome::Infeasible(cert))),
                        Err(Error::ExactOverflow) => return Ok(CertResolution::ExactOverflow),
                        Err(Error::InvalidCertificate(_)) => {}
                        Err(err) => return Err(err),
                    }
                }
            }
        }
        self.ladder(
            control,
            CertResolution::Breakdown(Stage::Certification),
            |mode| match ray_hint {
                Some(hint) => self.try_recon_farkas(hint, mode),
                None => Ok(None),
            },
            |ctrl| {
                if self.view.model().row_count() == 0 {
                    Ok(None)
                } else {
                    Ok(
                        solve_basis_farkas(self.view, self.scaling, self.state, ctrl)?
                            .map(LpOutcome::Infeasible),
                    )
                }
            },
        )
    }

    fn try_recon_farkas(
        &self,
        hint: &[(LpRow, f64)],
        mode: ReconMode,
    ) -> Result<Option<CertResolution>, Error> {
        let mut ray = Vec::with_capacity(hint.len());
        for &(row, val) in hint {
            let Some(r_exp) = self.scaling.row_exp(row) else {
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
        match FarkasCertificate::verify(self.view, ray) {
            Ok(cert) => Ok(Some(CertResolution::Done(LpOutcome::Infeasible(cert)))),
            Err(Error::ExactOverflow) => Ok(Some(CertResolution::ExactOverflow)),
            Err(Error::InvalidCertificate(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn certify_unbounded(
        &self,
        ray_hint: Option<&[(LpCol, f64)]>,
        control: &mut RunControl<'_>,
    ) -> Result<CertResolution, Error> {
        self.ladder(
            control,
            CertResolution::DualInfeasibleUncertified,
            |mode| match ray_hint {
                Some(hint) => self.try_recon_unbounded(hint, mode),
                None => Ok(None),
            },
            |ctrl| {
                if self.view.model().row_count() == 0 {
                    Ok(None)
                } else {
                    Ok(solve_basis_unbounded(
                        self.view,
                        self.state.basis.partition(),
                        ray_hint,
                        ctrl,
                    )?
                    .map(LpOutcome::Unbounded))
                }
            },
        )
    }

    fn try_recon_unbounded(
        &self,
        hint: &[(LpCol, f64)],
        mode: ReconMode,
    ) -> Result<Option<CertResolution>, Error> {
        let Some(base_f64) = self.scaling.unscale_primal_vec(&self.state.iterate.primal) else {
            return Ok(None);
        };
        let Some(base_point) = reconstruct_vec(&base_f64, mode) else {
            return Ok(None);
        };
        let mut ray = Vec::with_capacity(hint.len());
        for &(col, val) in hint {
            let Some(unscaled) = self.scaling.unscale_primal(col, val) else {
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
        match UnboundedRayCertificate::verify(self.view, base_point, ray) {
            Ok(cert) => Ok(Some(CertResolution::Done(LpOutcome::Unbounded(cert)))),
            Err(Error::ExactOverflow) => Ok(Some(CertResolution::ExactOverflow)),
            Err(Error::InvalidCertificate(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }
}
