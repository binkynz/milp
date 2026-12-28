//! Phase-level certificate dispatch and exact primal feasibility verification.

use milp_core::domain::Endpoint;
use milp_core::index::IndexVec;
use milp_exact::value::Value;

#[cfg(feature = "bigint")]
use super::bigint;
use super::{Certifier, CertifyResult};
use crate::cert::{CertValue, exact_primal_activity};
use crate::counter::RunControl;
use crate::engine::bound::WorkingView;
use crate::engine::phase::PhaseOutcome;
use crate::engine::scale::Scaling;
use crate::engine::state::{Basis, Iterate};
use crate::error::Error;
use crate::outcome::LpOutcome;
use crate::slot::LpCol;

/// Resolution of attempting to certify a single floating-point phase outcome.
pub(in crate::solve) enum PhaseResolution {
    Done(LpOutcome),
    DualInfeasibleUncertified,
    OptimalCertFailed,
    ExactOverflow,
    Retry,
}

/// Certifies a floating-point [`PhaseOutcome`] against `view`.
pub(in crate::solve) fn certify_phase_outcome(
    view: WorkingView<'_>,
    scaling: &Scaling,
    basis: &Basis,
    iterate: &Iterate,
    phase: PhaseOutcome,
    control: &mut RunControl<'_>,
) -> Result<PhaseResolution, Error> {
    let certifier = Certifier::new(view);
    match phase {
        PhaseOutcome::Stopped(stop) => Ok(PhaseResolution::Done(LpOutcome::Stopped(stop))),
        PhaseOutcome::Optimal => {
            match certifier.certify_optimal(basis.partition(), iterate, scaling, control)? {
                CertifyResult::Certified(cert) => {
                    Ok(PhaseResolution::Done(LpOutcome::Optimal(cert)))
                }
                CertifyResult::Stopped(stop) => Ok(PhaseResolution::Done(LpOutcome::Stopped(stop))),
                CertifyResult::ExactOverflow => Ok(PhaseResolution::ExactOverflow),
                CertifyResult::Failed => Ok(PhaseResolution::OptimalCertFailed),
            }
        }
        PhaseOutcome::PrimalInfeasible { farkas } => {
            match certifier.certify_infeasible(basis.partition(), &farkas, control)? {
                CertifyResult::Certified(cert) => {
                    Ok(PhaseResolution::Done(LpOutcome::Infeasible(cert)))
                }
                CertifyResult::Stopped(stop) => Ok(PhaseResolution::Done(LpOutcome::Stopped(stop))),
                CertifyResult::ExactOverflow => Ok(PhaseResolution::ExactOverflow),
                CertifyResult::Failed => Ok(PhaseResolution::Retry),
            }
        }
        PhaseOutcome::DualInfeasible { ray } => {
            match certifier.certify_unbounded(basis.partition(), iterate, scaling, &ray, control)? {
                CertifyResult::Certified(cert) => {
                    Ok(PhaseResolution::Done(LpOutcome::Unbounded(cert)))
                }
                CertifyResult::Stopped(stop) => Ok(PhaseResolution::Done(LpOutcome::Stopped(stop))),
                CertifyResult::ExactOverflow => Ok(PhaseResolution::ExactOverflow),
                CertifyResult::Failed => Ok(PhaseResolution::DualInfeasibleUncertified),
            }
        }
        PhaseOutcome::NumericalLimit => Ok(PhaseResolution::Retry),
    }
}

/// Checks exact primal feasibility of `primal` against `view`, escalating to rational
/// arithmetic under `feature = "bigint"` when 384-bit values overflow or exceed precision.
pub(super) fn is_primal_feasible(
    view: WorkingView<'_>,
    primal: &IndexVec<LpCol, CertValue>,
) -> Result<bool, Error> {
    let mut small: Option<IndexVec<LpCol, Value>> = Some(IndexVec::with_capacity(primal.len()));
    for (_, value) in primal.iter() {
        if let (Some(buf), Some(v)) = (&mut small, value.as_value()) {
            let _ = buf.push(v)?;
        } else {
            small = None;
            break;
        }
    }
    if let Some(p_small) = small {
        let model = view.model();
        let check_value = || -> Result<bool, Error> {
            for (col, x) in p_small.iter() {
                let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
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
            for row in model.row_bounds().keys() {
                let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
                let activity = exact_primal_activity(model, &p_small, row)?;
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
        };
        match check_value() {
            Ok(feasible) => return Ok(feasible),
            Err(Error::ExactOverflow) => {}
            Err(err) => return Err(err),
        }
    }
    #[cfg(feature = "bigint")]
    {
        bigint::is_primal_feasible_rational(view, primal)
    }
    #[cfg(not(feature = "bigint"))]
    {
        Err(Error::ExactOverflow)
    }
}
