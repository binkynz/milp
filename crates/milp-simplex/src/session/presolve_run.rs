//! Presolve-then-solve orchestration for cold [`super::solve`] calls with strict certification
//! against the original unpresolved [`Model`] and warm/cold fallback on recoverable failures.
//!
//! Structural and invariant errors are always propagated; only certificate rejections, exact
//! overflow, and recoverable numerical failures fall back to solving the original model.

use milp_core::exec::Execution;
use milp_core::index::{IndexVec, Key};
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::value::Value;

use super::{LpOutcome, Session};
use crate::basis::BasisSnapshot;
use crate::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate, narrow_pairs,
    narrow_vec,
};
#[cfg(feature = "bigint")]
use crate::cert::{lift_pairs_big, lift_vec_big};
use crate::lp::{Model, WorkingView};
use crate::presolve::{
    ExactVal, Orientation, Postsolve, PostsolveScalar, PresolveResult, PresolvedLp, RawFarkas,
    RawRay, RawSolution, presolve,
};
use crate::types::{Error, LpCol, LpRow, Policy, RunControl};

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
        PresolveResult::Stopped(kind) => {
            return Ok(Some(LpOutcome::Stopped {
                kind,
                dual_bound: None,
                primal: None,
            }));
        }
        PresolveResult::Solved(raw) => return certify_raw_solution(model, &raw),
        PresolveResult::Infeasible(raw) => return certify_raw_farkas(model, raw),
        PresolveResult::Unbounded(raw) => return certify_raw_ray(model, raw),
        PresolveResult::Reduced(lp) => *lp,
        PresolveResult::ReducedDualized(_) => return Ok(None),
    };

    if presolved.model.row_count() >= model.row_count()
        && presolved.model.var_count() >= model.var_count()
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
        return Ok(Some(LpOutcome::Stopped {
            kind,
            dual_bound: None,
            primal: None,
        }));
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
    if presolved.orientation != Orientation::Primal {
        return Ok(None);
    }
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
            Ok(Some(LpOutcome::Stopped {
                kind,
                dual_bound: None,
                primal: orig_primal,
            }))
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

#[cfg_attr(
    feature = "bigint",
    expect(
        clippy::unnecessary_wraps,
        reason = "without bigint, non-Value scalars return Error::ExactOverflow"
    )
)]
fn exact_val_to_cert(val: &ExactVal) -> Result<CertValue, Error> {
    if let Some(small) = val.to_value() {
        return Ok(CertValue::from_value(small));
    }
    #[cfg(feature = "bigint")]
    {
        Ok(CertValue::from_rational(val.to_rational()))
    }
    #[cfg(not(feature = "bigint"))]
    {
        Err(Error::ExactOverflow)
    }
}

fn map_exact_to_cert<K: Key>(src: &IndexVec<K, ExactVal>) -> Result<IndexVec<K, CertValue>, Error> {
    let mut out = IndexVec::with_capacity(src.len());
    for (_, v) in src.iter() {
        let _ = out.push(exact_val_to_cert(v)?)?;
    }
    Ok(out)
}

fn certify_raw_solution(model: &Model, raw: &RawSolution) -> Result<Option<LpOutcome>, Error> {
    let Some((primal, dual)) = opt_cert(
        map_exact_to_cert(&raw.primal).and_then(|p| Ok((p, map_exact_to_cert(&raw.dual)?))),
    )?
    else {
        return Ok(None);
    };
    Ok(opt_cert(OptimalityCertificate::verify(
        WorkingView::from_model(model),
        primal,
        dual,
    ))?
    .map(LpOutcome::Optimal))
}

fn certify_raw_farkas(model: &Model, raw: RawFarkas) -> Result<Option<LpOutcome>, Error> {
    let Some(ray) = opt_cert(
        raw.dual_ray
            .into_iter()
            .map(|(r, v)| Ok((r, exact_val_to_cert(&v)?)))
            .collect::<Result<Vec<_>, Error>>(),
    )?
    else {
        return Ok(None);
    };
    Ok(opt_cert(FarkasCertificate::verify(
        WorkingView::from_model(model),
        ray,
    ))?
    .map(LpOutcome::Infeasible))
}

fn certify_raw_ray(model: &Model, raw: RawRay) -> Result<Option<LpOutcome>, Error> {
    let Some((base, ray)) = opt_cert(map_exact_to_cert(&raw.base_point).and_then(|b| {
        let r = raw
            .ray
            .into_iter()
            .map(|(c, v)| Ok((c, exact_val_to_cert(&v)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        Ok((b, r))
    }))?
    else {
        return Ok(None);
    };
    Ok(opt_cert(UnboundedRayCertificate::verify(
        WorkingView::from_model(model),
        base,
        ray,
    ))?
    .map(LpOutcome::Unbounded))
}

fn scalar_to_cert<S: PostsolveScalar>(v: S) -> Result<CertValue, Error> {
    exact_val_to_cert(&v.into_exact_val())
}

fn map_scalar_vec<K: Key, S: PostsolveScalar>(
    src: &IndexVec<K, S>,
) -> Result<IndexVec<K, CertValue>, Error> {
    let mut out = IndexVec::with_capacity(src.len());
    for (_, v) in src.iter() {
        let _ = out.push(scalar_to_cert(v.clone())?)?;
    }
    Ok(out)
}

fn try_small_then_big<T>(
    try_small: impl FnOnce() -> Result<Option<T>, Error>,
    #[cfg(feature = "bigint")] try_big: impl FnOnce() -> Result<Option<T>, Error>,
) -> Result<Option<T>, Error> {
    if let Some(verified) = try_small()? {
        return Ok(Some(verified));
    }
    #[cfg(feature = "bigint")]
    return try_big();
    #[cfg(not(feature = "bigint"))]
    Ok(None)
}

fn verify_optimal_with<S: PostsolveScalar>(
    orig_view: WorkingView<'_>,
    post: &Postsolve,
    primal: &IndexVec<LpCol, S>,
    dual: &IndexVec<LpRow, S>,
) -> Result<Option<OptimalityCertificate>, Error> {
    let Some((op, od)) = opt_cert(post.postsolve_primal_dual(primal, dual))? else {
        return Ok(None);
    };
    opt_cert(OptimalityCertificate::verify(
        orig_view,
        map_scalar_vec(&op)?,
        map_scalar_vec(&od)?,
    ))
}

fn verify_farkas_with<S: PostsolveScalar>(
    orig_view: WorkingView<'_>,
    post: &Postsolve,
    ray: &[(LpRow, S)],
) -> Result<Option<FarkasCertificate>, Error> {
    let Some(orig_ray) = opt_cert(post.postsolve_farkas(ray))? else {
        return Ok(None);
    };
    let Some(mapped) = opt_cert(
        orig_ray
            .into_iter()
            .map(|(r, v)| Ok((r, scalar_to_cert(v)?)))
            .collect::<Result<Vec<_>, Error>>(),
    )?
    else {
        return Ok(None);
    };
    opt_cert(FarkasCertificate::verify(orig_view, mapped))
}

fn verify_unbounded_with<S: PostsolveScalar>(
    orig_view: WorkingView<'_>,
    post: &Postsolve,
    base: &IndexVec<LpCol, S>,
    ray: &[(LpCol, S)],
) -> Result<Option<UnboundedRayCertificate>, Error> {
    let Some((orig_base, orig_ray)) = opt_cert(post.postsolve_unbounded_ray(base, ray))? else {
        return Ok(None);
    };
    let Some((orig_base, mapped_ray)) = opt_cert(map_scalar_vec(&orig_base).and_then(|b| {
        let r = orig_ray
            .into_iter()
            .map(|(c, v)| Ok((c, scalar_to_cert(v)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        Ok((b, r))
    }))?
    else {
        return Ok(None);
    };
    opt_cert(UnboundedRayCertificate::verify(
        orig_view, orig_base, mapped_ray,
    ))
}

fn postsolve_and_verify_optimal(
    orig_view: WorkingView<'_>,
    post: &Postsolve,
    cert: &OptimalityCertificate,
) -> Result<Option<OptimalityCertificate>, Error> {
    try_small_then_big(
        || {
            if let (Some(p), Some(d)) = (narrow_vec(cert.primal())?, narrow_vec(cert.dual())?) {
                return verify_optimal_with::<Value>(orig_view, post, &p, &d);
            }
            Ok(None)
        },
        #[cfg(feature = "bigint")]
        || {
            let p = lift_vec_big(cert.primal())?;
            let d = lift_vec_big(cert.dual())?;
            verify_optimal_with::<Rational>(orig_view, post, &p, &d)
        },
    )
}

fn postsolve_and_verify_farkas(
    orig_view: WorkingView<'_>,
    post: &Postsolve,
    cert: &FarkasCertificate,
) -> Result<Option<FarkasCertificate>, Error> {
    try_small_then_big(
        || {
            if let Some(ray) = narrow_pairs(cert.dual_ray()) {
                return verify_farkas_with::<Value>(orig_view, post, &ray);
            }
            Ok(None)
        },
        #[cfg(feature = "bigint")]
        || {
            let big = lift_pairs_big(cert.dual_ray());
            verify_farkas_with::<Rational>(orig_view, post, &big)
        },
    )
}

fn postsolve_and_verify_unbounded(
    orig_view: WorkingView<'_>,
    post: &Postsolve,
    cert: &UnboundedRayCertificate,
) -> Result<Option<UnboundedRayCertificate>, Error> {
    try_small_then_big(
        || {
            if let (Some(base), Some(ray)) =
                (narrow_vec(cert.base_point())?, narrow_pairs(cert.ray()))
            {
                return verify_unbounded_with::<Value>(orig_view, post, &base, &ray);
            }
            Ok(None)
        },
        #[cfg(feature = "bigint")]
        || {
            let base = lift_vec_big(cert.base_point())?;
            let ray = lift_pairs_big(cert.ray());
            verify_unbounded_with::<Rational>(orig_view, post, &base, &ray)
        },
    )
}
