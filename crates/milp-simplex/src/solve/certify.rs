//! Exact certificate reconstruction backed by `milp_exact::elim` and optional `bigint`
//! Dixon-first `SquareSystem::<i64>::solve_pair` escalation.
//!
//! Reconstruction order is unified across optimal, infeasible, and unbounded outcomes:
//! 1. Exact at-bound values + fast `O(nnz)` continued-fraction conversion via
//!    [`milp_exact::value::Value::from_convergent_exact`].
//! 2. Exact zero-dependency sparse elimination via [`milp_exact::elim::solve_sparse`].
//! 3. Under `#[cfg(feature = "bigint")]`, escalation of [`milp_exact::elim::Error::Overflow`]
//!    to `milp_exact::linear::SquareSystem::<i64>::solve_pair`, preserving exact >384-bit
//!    coordinates in [`CertValue::Big`].
//! 4. Exact dyadic conversion fallback via [`milp_exact::value::Value::from_f64`].
//!
//! Structural errors and `ExactOverflow` (when `bigint` is disabled) always propagate
//! distinctly rather than triggering floating-point retry.

mod basis_matrix;
mod basis_solve;
#[cfg(feature = "bigint")]
mod bigint;
mod phase;
mod recon;
#[cfg(test)]
mod tests;

use milp_core::index::IndexVec;
#[cfg(test)]
use milp_exact::value::Value;

use self::basis_solve::{BasisSolve, BasisSolver};
pub(super) use self::phase::{PhaseResolution, certify_phase_outcome};
use self::recon::{
    ReconMode, build_masked_farkas, build_ray, reconstruct_dual, reconstruct_primal,
};
use crate::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate, lift_pairs,
    lift_vec,
};
use crate::counter::{RunControl, StopKind};
use crate::engine::bound::WorkingView;
use crate::engine::scale::Scaling;
use crate::engine::state::{Iterate, Partition};
use crate::error::Error;
use crate::slot::{LpCol, LpRow};

/// Outcome of attempting to construct and verify an exact certificate.
#[derive(Debug)]
pub(super) enum CertifyResult<T> {
    /// Candidate reconstructed and verified exactly against the active working view.
    Certified(T),
    /// All reconstruction strategies failed or did not verify.
    Failed,
    /// Exact arithmetic overflowed 384 bits (propagated distinctly when `bigint` is off).
    ExactOverflow,
    /// Cooperative stop condition fired during exact basis solving.
    Stopped(StopKind),
}

enum VerifyStep<T> {
    Certified(T),
    Invalid,
    Overflow,
}

/// Exact certificate builder backed by CF reconstruction, `elim::solve_sparse`, and
/// optional `bigint` Dixon escalation.
pub(super) struct Certifier<'a> {
    view: WorkingView<'a>,
}

impl<'a> Certifier<'a> {
    pub(super) const fn new(view: WorkingView<'a>) -> Certifier<'a> {
        Certifier { view }
    }

    /// Reconstructs a small-denominator [`Value`] approximating finite `value` via exact
    /// continued-fraction convergents within relative tolerance `tol * (1 + |value|)`.
    #[cfg(test)]
    pub(crate) fn reconstruct_f64(value: f64, max_denom: i64, tol: f64) -> Option<Value> {
        ReconMode::reconstruct_f64(value, max_denom, tol)
    }

    /// Reconstructs and verifies an exact [`OptimalityCertificate`].
    pub(super) fn certify_optimal(
        &self,
        partition: &Partition,
        iterate: &Iterate,
        scaling: &Scaling,
        control: &mut RunControl<'_>,
    ) -> Result<CertifyResult<OptimalityCertificate>, Error> {
        let mut saw_overflow = false;
        if let (Some(primal), Some(dual)) = (
            reconstruct_primal(self.view, partition, iterate, scaling, ReconMode::Rational)?,
            reconstruct_dual(self.view, partition, iterate, scaling, ReconMode::Rational)?,
        ) && let Some(cert) = Self::check_verify(
            OptimalityCertificate::verify_view_exact(
                self.view,
                lift_vec(&primal)?,
                lift_vec(&dual)?,
            ),
            &mut saw_overflow,
        )? {
            return Ok(CertifyResult::Certified(cert));
        }
        let solver = BasisSolver::new(self.view, partition);
        match solver.solve_optimal_pair(iterate, scaling, control)? {
            BasisSolve::Stopped(stop) => return Ok(CertifyResult::Stopped(stop)),
            BasisSolve::Solved((primal, dual)) => {
                if let Some(cert) = Self::check_verify(
                    OptimalityCertificate::verify_view_exact(self.view, primal, dual),
                    &mut saw_overflow,
                )? {
                    return Ok(CertifyResult::Certified(cert));
                }
            }
            BasisSolve::Overflow => saw_overflow = true,
            BasisSolve::Singular => {}
        }
        if let (Some(primal), Some(dual)) = (
            reconstruct_primal(self.view, partition, iterate, scaling, ReconMode::Dyadic)?,
            reconstruct_dual(self.view, partition, iterate, scaling, ReconMode::Dyadic)?,
        ) && let Some(cert) = Self::check_verify(
            OptimalityCertificate::verify_view_exact(
                self.view,
                lift_vec(&primal)?,
                lift_vec(&dual)?,
            ),
            &mut saw_overflow,
        )? {
            return Ok(CertifyResult::Certified(cert));
        }
        Ok(overflow_or_failed(saw_overflow))
    }

    /// Reconstructs and verifies an exact [`FarkasCertificate`].
    pub(super) fn certify_infeasible(
        &self,
        partition: &Partition,
        farkas: &IndexVec<LpRow, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<CertifyResult<FarkasCertificate>, Error> {
        if farkas.len() != self.view.row_count() {
            return Err(Error::DimensionMismatch);
        }
        let max_abs = milp_core::util::max_finite_abs(farkas.as_slice());
        if max_abs <= 0.0 {
            return Ok(CertifyResult::Failed);
        }
        let mut saw_overflow = false;
        let cf_mults = build_masked_farkas(self.view, farkas, max_abs, ReconMode::Rational)?;
        if !cf_mults.is_empty()
            && let Some(cert) = Self::check_verify(
                FarkasCertificate::verify_view_exact(self.view, &lift_pairs(&cf_mults)),
                &mut saw_overflow,
            )?
        {
            return Ok(CertifyResult::Certified(cert));
        }
        let solver = BasisSolver::new(self.view, partition);
        match solver.solve_farkas(farkas, control)? {
            BasisSolve::Stopped(stop) => return Ok(CertifyResult::Stopped(stop)),
            BasisSolve::Solved(mults) if !mults.is_empty() => {
                if let Some(cert) = Self::check_verify(
                    FarkasCertificate::verify_view_exact(self.view, &mults),
                    &mut saw_overflow,
                )? {
                    return Ok(CertifyResult::Certified(cert));
                }
            }
            BasisSolve::Overflow => saw_overflow = true,
            BasisSolve::Solved(_) | BasisSolve::Singular => {}
        }
        let dyadic_mults = build_masked_farkas(self.view, farkas, max_abs, ReconMode::Dyadic)?;
        if !dyadic_mults.is_empty()
            && let Some(cert) = Self::check_verify(
                FarkasCertificate::verify_view_exact(self.view, &lift_pairs(&dyadic_mults)),
                &mut saw_overflow,
            )?
        {
            return Ok(CertifyResult::Certified(cert));
        }
        Ok(overflow_or_failed(saw_overflow))
    }

    /// Reconstructs a self-contained exact [`UnboundedRayCertificate`].
    pub(super) fn certify_unbounded(
        &self,
        partition: &Partition,
        iterate: &Iterate,
        scaling: &Scaling,
        ray: &IndexVec<LpCol, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<CertifyResult<UnboundedRayCertificate>, Error> {
        if ray.len() != self.view.var_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut saw_overflow = false;
        let base_primal = match self.resolve_feasible_base(partition, iterate, scaling, control)? {
            BasisSolve::Stopped(stop) => return Ok(CertifyResult::Stopped(stop)),
            BasisSolve::Solved(base) => base,
            BasisSolve::Overflow => return Ok(CertifyResult::ExactOverflow),
            BasisSolve::Singular => return Ok(CertifyResult::Failed),
        };
        let max_abs = milp_core::util::max_finite_abs(ray.as_slice());
        if max_abs > 0.0 {
            let cf_dir = build_ray(ray, max_abs, ReconMode::Rational);
            if !cf_dir.is_empty()
                && let Some(cert) = Self::check_verify(
                    UnboundedRayCertificate::verify_view_exact(
                        self.view,
                        &base_primal,
                        &lift_pairs(&cf_dir),
                    ),
                    &mut saw_overflow,
                )?
            {
                return Ok(CertifyResult::Certified(cert));
            }
        }
        let solver = BasisSolver::new(self.view, partition);
        match solver.solve_recession_ray(ray, control)? {
            BasisSolve::Stopped(stop) => return Ok(CertifyResult::Stopped(stop)),
            BasisSolve::Solved(exact_dir) if !exact_dir.is_empty() => {
                if let Some(cert) = Self::check_verify(
                    UnboundedRayCertificate::verify_view_exact(self.view, &base_primal, &exact_dir),
                    &mut saw_overflow,
                )? {
                    return Ok(CertifyResult::Certified(cert));
                }
            }
            BasisSolve::Overflow => saw_overflow = true,
            BasisSolve::Solved(_) | BasisSolve::Singular => {}
        }
        if max_abs > 0.0 {
            let dyadic_dir = build_ray(ray, max_abs, ReconMode::Dyadic);
            if !dyadic_dir.is_empty()
                && let Some(cert) = Self::check_verify(
                    UnboundedRayCertificate::verify_view_exact(
                        self.view,
                        &base_primal,
                        &lift_pairs(&dyadic_dir),
                    ),
                    &mut saw_overflow,
                )?
            {
                return Ok(CertifyResult::Certified(cert));
            }
        }
        Ok(overflow_or_failed(saw_overflow))
    }

    fn resolve_feasible_base(
        &self,
        partition: &Partition,
        iterate: &Iterate,
        scaling: &Scaling,
        control: &mut RunControl<'_>,
    ) -> Result<BasisSolve<IndexVec<LpCol, CertValue>>, Error> {
        let mut saw_overflow = false;
        if let Some(candidate) =
            reconstruct_primal(self.view, partition, iterate, scaling, ReconMode::Rational)?
        {
            let lifted = lift_vec(&candidate)?;
            match phase::is_primal_feasible(self.view, &lifted) {
                Ok(true) => return Ok(BasisSolve::Solved(lifted)),
                Ok(false) => {}
                Err(Error::ExactOverflow) => saw_overflow = true,
                Err(err) => return Err(err),
            }
        }
        let solver = BasisSolver::new(self.view, partition);
        match solver.solve_optimal_primal(iterate, scaling, control)? {
            BasisSolve::Stopped(stop) => return Ok(BasisSolve::Stopped(stop)),
            BasisSolve::Solved(candidate) => match phase::is_primal_feasible(self.view, &candidate)
            {
                Ok(true) => return Ok(BasisSolve::Solved(candidate)),
                Ok(false) => {}
                Err(Error::ExactOverflow) => saw_overflow = true,
                Err(err) => return Err(err),
            },
            BasisSolve::Overflow => saw_overflow = true,
            BasisSolve::Singular => {}
        }
        if let Some(candidate) =
            reconstruct_primal(self.view, partition, iterate, scaling, ReconMode::Dyadic)?
        {
            let lifted = lift_vec(&candidate)?;
            match phase::is_primal_feasible(self.view, &lifted) {
                Ok(true) => return Ok(BasisSolve::Solved(lifted)),
                Ok(false) => {}
                Err(Error::ExactOverflow) => saw_overflow = true,
                Err(err) => return Err(err),
            }
        }
        Ok(if saw_overflow {
            BasisSolve::Overflow
        } else {
            BasisSolve::Singular
        })
    }
    fn check_verify<T>(res: Result<T, Error>, saw_overflow: &mut bool) -> Result<Option<T>, Error> {
        match accept_verify(res)? {
            VerifyStep::Certified(cert) => Ok(Some(cert)),
            VerifyStep::Overflow => {
                *saw_overflow = true;
                Ok(None)
            }
            VerifyStep::Invalid => Ok(None),
        }
    }
}

const fn overflow_or_failed<T>(saw_overflow: bool) -> CertifyResult<T> {
    if saw_overflow {
        CertifyResult::ExactOverflow
    } else {
        CertifyResult::Failed
    }
}

fn accept_verify<T>(res: Result<T, Error>) -> Result<VerifyStep<T>, Error> {
    match res {
        Ok(cert) => Ok(VerifyStep::Certified(cert)),
        Err(Error::InvalidCertificate { .. }) => Ok(VerifyStep::Invalid),
        Err(Error::ExactOverflow) => Ok(VerifyStep::Overflow),
        Err(err) => Err(err),
    }
}
