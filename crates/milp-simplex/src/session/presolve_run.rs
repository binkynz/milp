//! Presolve-then-solve orchestration for cold [`super::solve`] calls with strict certification
//! against the original unpresolved [`Model`] and warm/cold fallback on recoverable failures.
//!
//! Structural and invariant errors are always propagated; only certificate rejections, exact
//! overflow, and recoverable numerical failures fall back to solving the original model.

use milp_core::exec::Execution;

use super::{LpOutcome, Session};
use crate::basis::BasisSnapshot;
use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
use crate::lp::{Model, WorkingView};
use crate::presolve::{
    Orientation, Postsolve, PresolveResult, PresolvedLp, RawFarkas, RawRay, RawSolution, presolve,
};
use crate::types::{Error, Policy, RunControl};

/// Attempts presolve, solves any reduced model, postsolves, and certifies against the original
/// `model`. Returns `Ok(None)` whenever presolve or postsolve certification cannot produce a
/// verified certificate so the caller falls back cleanly to solving the original model directly.
pub(super) fn solve_with_presolve(
    model: &Model,
    policy: &Policy,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<Option<LpOutcome>, Error> {
    let Some(presolve_res) = opt_cert(presolve(model, Orientation::Primal, control))? else {
        return Ok(None);
    };
    let presolved = match presolve_res {
        PresolveResult::Stopped(kind) => return Ok(Some(LpOutcome::stopped(kind, None, None))),
        PresolveResult::Solved(raw) => return certify_raw_solution(model, raw),
        PresolveResult::Infeasible(raw) => return certify_raw_farkas(model, raw),
        PresolveResult::Unbounded(raw) => return certify_raw_ray(model, raw),
        PresolveResult::Reduced(lp) => *lp,
    };

    if presolved.orientation != Orientation::Primal
        || (presolved.model.row_count() >= model.row_count()
            && presolved.model.var_count() >= model.var_count())
    {
        return Ok(None);
    }

    solve_reduced_and_certify(model, policy, exec, presolved, control)
}

fn is_recoverable_fallback(err: &Error) -> bool {
    matches!(
        err,
        Error::ExactOverflow
            | Error::InvalidCertificate(_)
            | Error::NumericalFailure { .. }
            | Error::SingularBasis
    )
}

fn opt_cert<T>(res: Result<T, Error>) -> Result<Option<T>, Error> {
    match res {
        Ok(val) => Ok(Some(val)),
        Err(ref err) if is_recoverable_fallback(err) => Ok(None),
        Err(err) => Err(err),
    }
}

fn has_basis_progress(snap: &BasisSnapshot, var_count: usize) -> bool {
    snap.basic_cols()
        .iter()
        .any(|(_, &col)| col.index() < var_count)
}

#[derive(Clone, Copy)]
pub(super) struct WarmFallbackTarget<'a> {
    pub(super) orig_model: &'a Model,
    pub(super) policy: &'a Policy,
    pub(super) exec: &'a Execution,
    pub(super) post: &'a Postsolve,
    pub(super) red_var_count: usize,
}

pub(super) fn warm_fallback_or_stop(
    target: WarmFallbackTarget<'_>,
    child_snap: &BasisSnapshot,
    require_progress: bool,
    control: &mut RunControl<'_>,
) -> Result<Option<LpOutcome>, Error> {
    if let Some(kind) = control.check_stop() {
        return Ok(Some(LpOutcome::stopped(kind, None, None)));
    }
    if require_progress && !has_basis_progress(child_snap, target.red_var_count) {
        return Ok(None);
    }
    uncrush_warm_fallback(
        target.orig_model,
        target.policy,
        target.exec,
        target.post,
        child_snap,
        control,
    )
}

fn solve_reduced_and_certify(
    orig_model: &Model,
    policy: &Policy,
    exec: &Execution,
    presolved: PresolvedLp,
    control: &mut RunControl<'_>,
) -> Result<Option<LpOutcome>, Error> {
    let red_var_count = presolved.model.var_count();
    let mut child = Session::new(presolved.model, *policy)?;
    let post = &presolved.postsolve;
    let orig_view = WorkingView::from_model(orig_model);
    let target = WarmFallbackTarget {
        orig_model,
        policy,
        exec,
        post,
        red_var_count,
    };

    let red_outcome = match child.solve_unpresolved(exec, control) {
        Ok(outcome) => outcome,
        Err(ref err) if matches!(err, Error::NumericalFailure { .. } | Error::SingularBasis) => {
            let child_snap = child.basis_snapshot();
            return warm_fallback_or_stop(target, &child_snap, true, control);
        }
        Err(ref err) if is_recoverable_fallback(err) => return Ok(None),
        Err(err) => return Err(err),
    };

    match red_outcome {
        LpOutcome::Optimal(cert) => {
            if let Some(orig_cert) = postsolve_and_verify_optimal(orig_view, post, &cert)? {
                return Ok(Some(LpOutcome::Optimal(orig_cert)));
            }
            let child_snap = child.basis_snapshot();
            warm_fallback_or_stop(target, &child_snap, false, control)
        }
        LpOutcome::Infeasible(cert) => {
            Ok(postsolve_and_verify_farkas(orig_view, post, &cert)?.map(LpOutcome::Infeasible))
        }
        LpOutcome::Unbounded(cert) => {
            Ok(postsolve_and_verify_unbounded(orig_view, post, &cert)?.map(LpOutcome::Unbounded))
        }
        LpOutcome::Stopped {
            kind,
            dual_bound: _,
            primal,
        } => {
            let orig_primal = match primal {
                Some(p) => opt_cert(post.postsolve_f64_primal(&p))?,
                None => None,
            };
            Ok(Some(LpOutcome::stopped(kind, None, orig_primal)))
        }
        LpOutcome::DualInfeasible => {
            let child_snap = child.basis_snapshot();
            warm_fallback_or_stop(target, &child_snap, true, control)
        }
    }
}

fn uncrush_warm_fallback(
    orig_model: &Model,
    policy: &Policy,
    exec: &Execution,
    post: &Postsolve,
    red_snap: &BasisSnapshot,
    control: &mut RunControl<'_>,
) -> Result<Option<LpOutcome>, Error> {
    let orig_snap = post.basis_map().uncrush_basis(red_snap, orig_model)?;
    let mut warm_session = Session::new(orig_model.clone(), *policy)?;
    if opt_cert(warm_session.restore_basis(&orig_snap))?.is_none() {
        return Ok(None);
    }
    opt_cert(warm_session.solve_unpresolved(exec, control))
}

fn certify_raw_solution(model: &Model, raw: RawSolution) -> Result<Option<LpOutcome>, Error> {
    Ok(opt_cert(OptimalityCertificate::verify(
        WorkingView::from_model(model),
        raw.primal,
        raw.dual,
    ))?
    .map(LpOutcome::Optimal))
}

fn certify_raw_farkas(model: &Model, raw: RawFarkas) -> Result<Option<LpOutcome>, Error> {
    Ok(opt_cert(FarkasCertificate::verify(
        WorkingView::from_model(model),
        raw.dual_ray,
    ))?
    .map(LpOutcome::Infeasible))
}

fn certify_raw_ray(model: &Model, raw: RawRay) -> Result<Option<LpOutcome>, Error> {
    Ok(opt_cert(UnboundedRayCertificate::verify(
        WorkingView::from_model(model),
        raw.base_point,
        raw.ray,
    ))?
    .map(LpOutcome::Unbounded))
}

fn postsolve_and_verify_optimal(
    orig_view: WorkingView<'_>,
    post: &Postsolve,
    cert: &OptimalityCertificate,
) -> Result<Option<OptimalityCertificate>, Error> {
    let Some((op, od)) = opt_cert(post.postsolve_cert_primal_dual(cert.primal(), cert.dual()))?
    else {
        return Ok(None);
    };
    opt_cert(OptimalityCertificate::verify(orig_view, op, od))
}

fn postsolve_and_verify_farkas(
    orig_view: WorkingView<'_>,
    post: &Postsolve,
    cert: &FarkasCertificate,
) -> Result<Option<FarkasCertificate>, Error> {
    let Some(orig_ray) = opt_cert(post.postsolve_cert_farkas(cert.dual_ray()))? else {
        return Ok(None);
    };
    opt_cert(FarkasCertificate::verify(orig_view, orig_ray))
}

fn postsolve_and_verify_unbounded(
    orig_view: WorkingView<'_>,
    post: &Postsolve,
    cert: &UnboundedRayCertificate,
) -> Result<Option<UnboundedRayCertificate>, Error> {
    let Some((orig_base, orig_ray)) =
        opt_cert(post.postsolve_cert_unbounded_ray(cert.base_point(), cert.ray()))?
    else {
        return Ok(None);
    };
    opt_cert(UnboundedRayCertificate::verify(
        orig_view, orig_base, orig_ray,
    ))
}
