//! Rank-4 exact certification pipeline converting uncertified LP engine outcomes into
//! self-verifying proof certificates and sound stopped dual bounds.
//!
//! Reconstruction order for `Optimal`, `PrimalInfeasible`, and `DualInfeasible`:
//! continued-fraction convergent -> exact basis linear solve -> exact dyadic decoding.
//! Depends strictly on [`crate::error`], [`crate::lp`], [`crate::basis`], and [`crate::cert`] —
//! zero coupling to `simplex`, `barrier`, `crossover`, `engine`, or `session`.

mod basis;
#[cfg(test)]
mod tests;

use milp_core::clock::{RunControl, StopKind};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Sign};
use milp_core::index::IndexVec;
use milp_core::units::FiniteF64;
use milp_exact::dyadic::mul_pow2;

pub(crate) use self::basis::{BasisRhs, CertInput};
use crate::basis::{NonbasicStatus, Status};
use crate::cert::{
    CertValue, DualFarkasCertificate, FarkasCertificate, LpOutcome, OptimalityCertificate,
    ReconMode, UnboundedRayCertificate, Verifier,
};
use crate::error::{Error, Stage};
use crate::lp::{Col, EngineOutcome, Scaling, WorkingView};

/// Internal classification returned by [`Certifier::certify`].
pub(crate) enum CertResolution {
    /// Certified terminal or stopped outcome ready to return directly to the caller.
    Done(LpOutcome),
    /// Solver reported `Optimal` but exact verification failed.
    OptimalCertFailed,
    /// Solver reported `DualInfeasible` without a verified unbounded or dual-Farkas certificate.
    DualInfeasibleUncertified,
    /// Numerical or certification breakdown prevented producing a valid outcome.
    Breakdown(Stage),
    /// Fixed-width exact arithmetic overflowed without arbitrary-precision support.
    ExactOverflow,
}

/// Exact certification runner converting uncertified engine outcomes into proof certificates.
pub(crate) struct Certifier<'a> {
    view: WorkingView<'a>,
    scaling: &'a Scaling,
    input: Option<CertInput<'a>>,
}

impl<'a> Certifier<'a> {
    /// Creates a certifier backed by a simplex partition and scaled primal/dual iterate.
    #[must_use]
    pub(crate) const fn new(
        view: WorkingView<'a>,
        scaling: &'a Scaling,
        input: CertInput<'a>,
    ) -> Self {
        Self {
            view,
            scaling,
            input: Some(input),
        }
    }

    /// Creates a ray-only certifier (e.g., for barrier infeasibility/unboundedness hints) with
    /// no simplex basis or iterate attached.
    #[must_use]
    pub(crate) const fn ray_only(view: WorkingView<'a>, scaling: &'a Scaling) -> Self {
        Self {
            view,
            scaling,
            input: None,
        }
    }

    /// Certifies `phase` against `self.view`, `self.scaling`, and optional `self.input`.
    /// # Errors
    /// Propagates non-recoverable structural errors (`Invariant`, `DimensionMismatch`, `Capacity`).
    pub(crate) fn certify(
        &self,
        phase: EngineOutcome<()>,
        control: &mut RunControl<'_>,
    ) -> Result<CertResolution, Error> {
        match phase {
            EngineOutcome::Solved(()) => self.certify_optimal(control),
            EngineOutcome::PrimalInfeasible { ray_hint } => {
                self.certify_infeasible(ray_hint.as_deref(), control)
            }
            EngineOutcome::DualInfeasible { ray_hint } => {
                self.certify_unbounded(ray_hint.as_deref(), control)
            }
            EngineOutcome::Stopped(kind) => {
                Ok(CertResolution::Done(self.build_stopped(kind, control)?))
            }
            EngineOutcome::Breakdown(brk_stage) => Ok(CertResolution::Breakdown(brk_stage)),
        }
    }

    fn build_stopped(
        &self,
        kind: StopKind,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        let Some(input) = self.input else {
            return Ok(LpOutcome::stopped(kind, None, None));
        };
        let dual_bound = BasisRhs::try_exact_dual_bound(self.view, self.scaling, input, control)?;
        let primal = self.scaling.unscale_primal_vec(input.primal);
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
        let Some(input) = self.input else {
            return Ok(CertResolution::OptimalCertFailed);
        };
        if self.view.model().row_count() == 0 {
            return self.certify_empty_rows_optimal(input);
        }
        self.ladder(
            control,
            CertResolution::OptimalCertFailed,
            |mode| self.try_recon_optimal(input, mode),
            |ctrl| {
                Ok(BasisRhs::solve_optimal(self.view, input.partition, ctrl)?
                    .map(LpOutcome::Optimal))
            },
        )
    }

    fn certify_empty_rows_optimal(&self, input: CertInput<'_>) -> Result<CertResolution, Error> {
        let dual = IndexVec::new();
        let primal = self.empty_rows_exact_base_point(input)?;
        match OptimalityCertificate::verify_view(self.view, primal, dual) {
            Ok(cert) => return Ok(CertResolution::Done(LpOutcome::Optimal(cert))),
            Err(Error::ExactOverflow) => return Ok(CertResolution::ExactOverflow),
            Err(Error::InvalidCertificate(_)) => {}
            Err(err) => return Err(err),
        }
        for mode in [ReconMode::Rational, ReconMode::Dyadic] {
            if let Some(res) = self.try_recon_optimal(input, mode)? {
                return Ok(res);
            }
        }
        Ok(CertResolution::OptimalCertFailed)
    }

    fn empty_rows_exact_base_point(
        &self,
        input: CertInput<'_>,
    ) -> Result<IndexVec<LpCol, CertValue>, Error> {
        let mut primal = IndexVec::with_capacity(self.view.model().var_count());
        for lp_col in self.view.model().all_var_bounds().keys() {
            let status = input
                .partition
                .status(Col::structural(lp_col))
                .ok_or(Error::DimensionMismatch)?;
            let nb = match status {
                Status::Nonbasic(nb) => nb,
                Status::Basic(_) => NonbasicStatus::Free,
            };
            let bounds = self
                .view
                .var_bounds(lp_col)
                .ok_or(Error::DimensionMismatch)?;
            let _ = primal.push(CertValue::from_i64(
                nb.resting_endpoint(bounds, Coeff::ZERO)?.get(),
            ))?;
        }
        Ok(primal)
    }

    fn empty_rows_unbounded_candidate_ray(
        &self,
        ray_hint: Option<&[(LpCol, FiniteF64)]>,
    ) -> Result<Option<Vec<(LpCol, CertValue)>>, Error> {
        if let Some(hint) = ray_hint {
            let verifier = Verifier::new(self.view);
            for &(col, val) in hint {
                if val.get() == 0.0 {
                    continue;
                }
                let dir = Sign::from_bool(val.get().total_cmp(&0.0).is_gt());
                let ray = vec![(col, CertValue::from_i64(dir.as_i64()))];
                if verifier.verify_dual_farkas(&ray).is_ok() {
                    return Ok(Some(ray));
                }
            }
        }
        for lp_col in self.view.model().all_var_bounds().keys() {
            let Some(c) = self.view.min_var_obj(lp_col) else {
                continue;
            };
            if c.is_zero() {
                continue;
            }
            let dir = Sign::from_bool(c.get() < 0);
            let iv = self
                .view
                .var_bounds(lp_col)
                .ok_or(Error::DimensionMismatch)?;
            let can_move = match dir {
                Sign::Pos => !iv.upper().is_finite(),
                Sign::Neg => !iv.lower().is_finite(),
            };
            if can_move {
                return Ok(Some(vec![(lp_col, CertValue::from_i64(dir.as_i64()))]));
            }
        }
        Ok(None)
    }

    fn try_empty_rows_unbounded(
        &self,
        input: CertInput<'_>,
        ray_hint: Option<&[(LpCol, FiniteF64)]>,
    ) -> Result<Option<LpOutcome>, Error> {
        let Some(ray) = self.empty_rows_unbounded_candidate_ray(ray_hint)? else {
            return Ok(None);
        };
        let base_point = self.empty_rows_exact_base_point(input)?;
        match UnboundedRayCertificate::verify_view(self.view, base_point, ray.clone()) {
            Ok(cert) => return Ok(Some(LpOutcome::Unbounded(cert))),
            Err(Error::InvalidCertificate(_)) => {}
            Err(err) => return Err(err),
        }
        match DualFarkasCertificate::verify_view(self.view, ray) {
            Ok(cert) => Ok(Some(LpOutcome::DualInfeasible(cert))),
            Err(Error::InvalidCertificate(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn try_recon_optimal(
        &self,
        input: CertInput<'_>,
        mode: ReconMode,
    ) -> Result<Option<CertResolution>, Error> {
        let (Some(p_f64), Some(d_f64)) = (
            self.scaling.unscale_primal_vec(input.primal),
            self.scaling.unscale_dual_vec(input.dual),
        ) else {
            return Ok(None);
        };
        let (Some(primal), Some(dual)) =
            (mode.reconstruct_vec(&p_f64), mode.reconstruct_vec(&d_f64))
        else {
            return Ok(None);
        };
        match OptimalityCertificate::verify_view(self.view, primal, dual) {
            Ok(cert) => Ok(Some(CertResolution::Done(LpOutcome::Optimal(cert)))),
            Err(Error::ExactOverflow) => Ok(Some(CertResolution::ExactOverflow)),
            Err(Error::InvalidCertificate(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn certify_infeasible(
        &self,
        ray_hint: Option<&[(LpRow, FiniteF64)]>,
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
                    match FarkasCertificate::verify_view(self.view, dual_ray) {
                        Ok(cert) => return Ok(CertResolution::Done(LpOutcome::Infeasible(cert))),
                        Err(Error::ExactOverflow) => return Ok(CertResolution::ExactOverflow),
                        Err(Error::InvalidCertificate(_)) => {}
                        Err(err) => return Err(err),
                    }
                }
            }
        }
        let input = self.input;
        self.ladder(
            control,
            CertResolution::Breakdown(Stage::Certification),
            |mode| match ray_hint {
                Some(hint) => self.try_recon_farkas(hint, mode),
                None => Ok(None),
            },
            |ctrl| {
                let Some(inp) = input else {
                    return Ok(None);
                };
                if self.view.model().row_count() == 0 {
                    Ok(None)
                } else {
                    Ok(BasisRhs::solve_farkas(self.view, self.scaling, inp, ctrl)?
                        .map(LpOutcome::Infeasible))
                }
            },
        )
    }

    fn try_recon_farkas(
        &self,
        hint: &[(LpRow, FiniteF64)],
        mode: ReconMode,
    ) -> Result<Option<CertResolution>, Error> {
        let mut ray = Vec::with_capacity(hint.len());
        for &(row, val) in hint {
            let Some(r_exp) = self.scaling.row_exp(row) else {
                return Ok(None);
            };
            let unscaled = mul_pow2(val.get(), i32::from(r_exp));
            if !unscaled.is_finite() {
                return Ok(None);
            }
            let Some(exact) = mode.reconstruct_cert(unscaled) else {
                return Ok(None);
            };
            if !exact.is_zero() {
                ray.push((row, exact));
            }
        }
        if ray.is_empty() {
            return Ok(None);
        }
        match FarkasCertificate::verify_view(self.view, ray) {
            Ok(cert) => Ok(Some(CertResolution::Done(LpOutcome::Infeasible(cert)))),
            Err(Error::ExactOverflow) => Ok(Some(CertResolution::ExactOverflow)),
            Err(Error::InvalidCertificate(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn certify_unbounded(
        &self,
        ray_hint: Option<&[(LpCol, FiniteF64)]>,
        control: &mut RunControl<'_>,
    ) -> Result<CertResolution, Error> {
        let Some(input) = self.input else {
            return self.ladder(
                control,
                CertResolution::DualInfeasibleUncertified,
                |mode| match ray_hint {
                    Some(hint) => self.try_recon_dual_farkas(hint, mode),
                    None => Ok(None),
                },
                |_| Ok(None),
            );
        };
        let primary = self.ladder(
            control,
            CertResolution::DualInfeasibleUncertified,
            |mode| match ray_hint {
                Some(hint) => self.try_recon_unbounded(input, hint, mode),
                None => Ok(None),
            },
            |ctrl| {
                if self.view.model().row_count() == 0 {
                    self.try_empty_rows_unbounded(input, ray_hint)
                } else {
                    Ok(
                        BasisRhs::solve_unbounded(self.view, input.partition, ray_hint, ctrl)?
                            .map(LpOutcome::Unbounded),
                    )
                }
            },
        )?;
        if !matches!(primary, CertResolution::DualInfeasibleUncertified) {
            return Ok(primary);
        }
        self.ladder(
            control,
            CertResolution::DualInfeasibleUncertified,
            |mode| match ray_hint {
                Some(hint) => self.try_recon_dual_farkas(hint, mode),
                None => Ok(None),
            },
            |ctrl| {
                if self.view.model().row_count() == 0 {
                    Ok(None)
                } else {
                    Ok(
                        BasisRhs::solve_dual_farkas(self.view, input.partition, ray_hint, ctrl)?
                            .map(LpOutcome::DualInfeasible),
                    )
                }
            },
        )
    }

    fn unscale_reconstruct_ray(
        &self,
        hint: &[(LpCol, FiniteF64)],
        mode: ReconMode,
    ) -> Option<Vec<(LpCol, CertValue)>> {
        let mut ray = Vec::with_capacity(hint.len());
        for &(col, val) in hint {
            let unscaled = self.scaling.unscale_primal(col, val.get())?;
            if !unscaled.is_finite() {
                return None;
            }
            let exact = mode.reconstruct_cert(unscaled)?;
            if !exact.is_zero() {
                ray.push((col, exact));
            }
        }
        (!ray.is_empty()).then_some(ray)
    }

    fn try_recon_unbounded(
        &self,
        input: CertInput<'_>,
        hint: &[(LpCol, FiniteF64)],
        mode: ReconMode,
    ) -> Result<Option<CertResolution>, Error> {
        let Some(base_f64) = self.scaling.unscale_primal_vec(input.primal) else {
            return Ok(None);
        };
        let Some(base_point) = mode.reconstruct_vec(&base_f64) else {
            return Ok(None);
        };
        let Some(ray) = self.unscale_reconstruct_ray(hint, mode) else {
            return Ok(None);
        };
        match UnboundedRayCertificate::verify_view(self.view, base_point, ray) {
            Ok(cert) => Ok(Some(CertResolution::Done(LpOutcome::Unbounded(cert)))),
            Err(Error::ExactOverflow) => Ok(Some(CertResolution::ExactOverflow)),
            Err(Error::InvalidCertificate(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn try_recon_dual_farkas(
        &self,
        hint: &[(LpCol, FiniteF64)],
        mode: ReconMode,
    ) -> Result<Option<CertResolution>, Error> {
        let Some(ray) = self.unscale_reconstruct_ray(hint, mode) else {
            return Ok(None);
        };
        match DualFarkasCertificate::verify_view(self.view, ray) {
            Ok(cert) => Ok(Some(CertResolution::Done(LpOutcome::DualInfeasible(cert)))),
            Err(Error::ExactOverflow) => Ok(Some(CertResolution::ExactOverflow)),
            Err(Error::InvalidCertificate(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }
}
