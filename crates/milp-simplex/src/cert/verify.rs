//! Generic exact LP residual, optimality, Farkas, and unbounded-ray verifiers over [`CertScalar`].

use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;

#[cfg(feature = "bigint")]
use super::value::{lift_pairs_big, lift_vec_big};
use super::value::{narrow_pairs, narrow_vec};
use super::{CertScalar, CertValue, ExactResiduals};
use crate::lp::WorkingView;
use crate::types::{Coeff, Error, LpCol, LpRow};

/// Attempts a fast 384-bit [`milp_exact::value::Value`] computation, escalating to
/// [`milp_exact::Rational`] strictly on `None` input or `Error::ExactOverflow`.
fn escalate<T>(
    small_attempt: impl FnOnce() -> Result<Option<Result<T, Error>>, Error>,
    #[cfg(feature = "bigint")] big_attempt: impl FnOnce() -> Result<T, Error>,
) -> Result<T, Error> {
    if let Some(res) = small_attempt()? {
        match res {
            Ok(val) => return Ok(val),
            Err(Error::ExactOverflow) => {}
            Err(err) => return Err(err),
        }
    }
    #[cfg(feature = "bigint")]
    {
        big_attempt()
    }
    #[cfg(not(feature = "bigint"))]
    {
        Err(Error::ExactOverflow)
    }
}

fn exact_primal_activity<S: CertScalar>(
    view: WorkingView<'_>,
    primal: &IndexVec<LpCol, S>,
    row: LpRow,
) -> Result<S, Error> {
    let (cols, coeffs) = view.row_entries(row).ok_or(Error::DimensionMismatch)?;
    let mut acc = S::zero();
    for (&col, &coeff) in cols.iter().zip(coeffs) {
        if coeff.is_zero() {
            continue;
        }
        let term = S::from_i64(coeff.get())
            .checked_mul(primal.get(col).ok_or(Error::DimensionMismatch)?)
            .ok_or(Error::ExactOverflow)?;
        acc = acc.checked_add(&term).ok_or(Error::ExactOverflow)?;
    }
    Ok(acc)
}

fn exact_reduced_cost<S: CertScalar>(
    view: WorkingView<'_>,
    dual: &IndexVec<LpRow, S>,
    col: LpCol,
) -> Result<S, Error> {
    let mut acc = S::from_i64(view.min_var_obj(col).ok_or(Error::DimensionMismatch)?.get());
    let (rows, coeffs) = view.col_entries(col).ok_or(Error::DimensionMismatch)?;
    for (&row, &coeff) in rows.iter().zip(coeffs) {
        if coeff.is_zero() {
            continue;
        }
        let term = S::from_i64(coeff.get())
            .checked_mul(dual.get(row).ok_or(Error::DimensionMismatch)?)
            .ok_or(Error::ExactOverflow)?;
        acc = acc.checked_sub(&term).ok_or(Error::ExactOverflow)?;
    }
    Ok(acc)
}

fn interval_violation<S: CertScalar>(value: &S, interval: &Interval<Coeff>) -> Result<S, Error> {
    if let Endpoint::Finite(lo) = *interval.lower() {
        let lo_s = S::from_i64(lo.get());
        if *value < lo_s {
            return lo_s.checked_sub(value).ok_or(Error::ExactOverflow);
        }
    }
    if let Endpoint::Finite(hi) = *interval.upper() {
        let hi_s = S::from_i64(hi.get());
        if *value > hi_s {
            return value.checked_sub(&hi_s).ok_or(Error::ExactOverflow);
        }
    }
    Ok(S::zero())
}

fn dual_interval_term<S: CertScalar>(
    mult: &S,
    interval: &Interval<Coeff>,
) -> Result<Option<S>, Error> {
    if mult.is_zero() {
        return Ok(Some(S::zero()));
    }
    let bound = if mult.is_positive() {
        interval.lower().as_finite()
    } else {
        interval.upper().as_finite()
    };
    let Some(&finite) = bound else {
        return Ok(None);
    };
    mult.checked_mul(&S::from_i64(finite.get()))
        .map(Some)
        .ok_or(Error::ExactOverflow)
}

fn exact_min_objective_with<S: CertScalar>(
    view: WorkingView<'_>,
    primal: &IndexVec<LpCol, S>,
) -> Result<S, Error> {
    if primal.len() != view.model().var_count() {
        return Err(Error::DimensionMismatch);
    }
    let mut acc = S::from_i64(view.min_obj_offset().get());
    for (col, x) in primal.iter() {
        let coeff = view.min_var_obj(col).ok_or(Error::DimensionMismatch)?;
        if coeff.is_zero() || x.is_zero() {
            continue;
        }
        let term = S::from_i64(coeff.get())
            .checked_mul(x)
            .ok_or(Error::ExactOverflow)?;
        acc = acc.checked_add(&term).ok_or(Error::ExactOverflow)?;
    }
    Ok(acc)
}

fn orient_sense<S: CertScalar>(sense: ObjSense, min_value: &S) -> Result<S, Error> {
    match sense {
        ObjSense::Minimize => Ok(min_value.clone()),
        ObjSense::Maximize => min_value.checked_neg().ok_or(Error::ExactOverflow),
    }
}

fn exact_objective_with<S: CertScalar>(
    view: WorkingView<'_>,
    primal: &IndexVec<LpCol, S>,
) -> Result<CertValue, Error> {
    let min_obj = exact_min_objective_with(view, primal)?;
    Ok(orient_sense(view.sense(), &min_obj)?.to_cert_value())
}

/// Evaluates the exact objective value in the model's original sense.
/// # Errors
/// Returns [`Error::DimensionMismatch`], [`Error::InvalidModel`], or [`Error::ExactOverflow`].
pub fn exact_objective(
    view: WorkingView<'_>,
    primal: &IndexVec<LpCol, CertValue>,
) -> Result<CertValue, Error> {
    escalate(
        || Ok(narrow_vec(primal)?.map(|p| exact_objective_with(view, &p))),
        #[cfg(feature = "bigint")]
        || exact_objective_with(view, &lift_vec_big(primal)?),
    )
}

fn verify_optimality_with<S: CertScalar>(
    view: WorkingView<'_>,
    primal: &IndexVec<LpCol, S>,
    dual: &IndexVec<LpRow, S>,
) -> Result<ExactResiduals, Error> {
    let model = view.model();
    if primal.len() != model.var_count() || dual.len() != model.row_count() {
        return Err(Error::DimensionMismatch);
    }
    let mut max_primal = S::zero();
    for (col, x) in primal.iter() {
        let viol = interval_violation(x, &view.var_bounds(col).ok_or(Error::DimensionMismatch)?)?;
        if viol > max_primal {
            max_primal = viol;
        }
    }
    for row in model.all_row_bounds().keys() {
        let activity = exact_primal_activity(view, primal, row)?;
        let viol = interval_violation(
            &activity,
            &view.row_bounds(row).ok_or(Error::DimensionMismatch)?,
        )?;
        if viol > max_primal {
            max_primal = viol;
        }
    }
    let mut max_dual = S::zero();
    let mut dual_obj_min = S::from_i64(view.min_obj_offset().get());
    for (row, y) in dual.iter() {
        accumulate_dual_term(
            y,
            &view.row_bounds(row).ok_or(Error::DimensionMismatch)?,
            &mut dual_obj_min,
            &mut max_dual,
        )?;
    }
    for col in model.all_var_bounds().keys() {
        let rc = exact_reduced_cost(view, dual, col)?;
        accumulate_dual_term(
            &rc,
            &view.var_bounds(col).ok_or(Error::DimensionMismatch)?,
            &mut dual_obj_min,
            &mut max_dual,
        )?;
    }
    let duality_gap = exact_min_objective_with(view, primal)?
        .checked_sub(&dual_obj_min)
        .ok_or(Error::ExactOverflow)?;
    Ok(ExactResiduals {
        max_primal_violation: max_primal.to_cert_value(),
        max_dual_violation: max_dual.to_cert_value(),
        duality_gap: duality_gap.to_cert_value(),
    })
}

fn accumulate_dual_term<S: CertScalar>(
    mult: &S,
    iv: &Interval<Coeff>,
    dual_obj_min: &mut S,
    max_dual: &mut S,
) -> Result<(), Error> {
    if let Some(term) = dual_interval_term(mult, iv)? {
        *dual_obj_min = dual_obj_min
            .checked_add(&term)
            .ok_or(Error::ExactOverflow)?;
    } else {
        let viol = mult.checked_abs().ok_or(Error::ExactOverflow)?;
        if viol > *max_dual {
            *max_dual = viol;
        }
    }
    Ok(())
}

/// Computes exact residuals against `view`, attempting 384-bit [`milp_exact::value::Value`] first
/// and escalating to [`milp_exact::Rational`] strictly on overflow under `feature = "bigint"`.
/// # Errors
/// Returns [`Error::DimensionMismatch`], [`Error::InvalidModel`], or [`Error::ExactOverflow`].
pub fn exact_residuals(
    view: WorkingView<'_>,
    primal: &IndexVec<LpCol, CertValue>,
    dual: &IndexVec<LpRow, CertValue>,
) -> Result<ExactResiduals, Error> {
    escalate(
        || {
            Ok(match (narrow_vec(primal)?, narrow_vec(dual)?) {
                (Some(p), Some(d)) => Some(verify_optimality_with(view, &p, &d)),
                _ => None,
            })
        },
        #[cfg(feature = "bigint")]
        || verify_optimality_with(view, &lift_vec_big(primal)?, &lift_vec_big(dual)?),
    )
}

fn verify_farkas_with<S: CertScalar>(
    view: WorkingView<'_>,
    dual_ray: &[(LpRow, S)],
) -> Result<CertValue, Error> {
    let model = view.model();
    let mut margin = S::zero();
    let mut seen = BTreeSet::new();
    let mut neg_aty: BTreeMap<LpCol, S> = BTreeMap::new();
    for (row, y) in dual_ray {
        if row.index() >= model.row_count() {
            return Err(Error::DimensionMismatch);
        }
        if !seen.insert(*row) {
            return Err(Error::InvalidCertificate("duplicate row in farkas ray"));
        }
        if y.is_zero() {
            continue;
        }
        let term = dual_interval_term(y, &view.row_bounds(*row).ok_or(Error::DimensionMismatch)?)?
            .ok_or(Error::InvalidCertificate(
                "farkas ray lacks finite row bound",
            ))?;
        margin = margin.checked_add(&term).ok_or(Error::ExactOverflow)?;
        let (cols, coeffs) = view.row_entries(*row).ok_or(Error::DimensionMismatch)?;
        for (&col, &coeff) in cols.iter().zip(coeffs) {
            if coeff.is_zero() {
                continue;
            }
            let delta = S::from_i64(coeff.get())
                .checked_mul(y)
                .ok_or(Error::ExactOverflow)?;
            let entry = neg_aty.entry(col).or_insert_with(S::zero);
            *entry = entry.checked_sub(&delta).ok_or(Error::ExactOverflow)?;
        }
    }
    for (col, r) in &neg_aty {
        if r.is_zero() {
            continue;
        }
        let term = dual_interval_term(r, &view.var_bounds(*col).ok_or(Error::DimensionMismatch)?)?
            .ok_or(Error::InvalidCertificate(
                "farkas reduced ray lacks finite column bound",
            ))?;
        margin = margin.checked_add(&term).ok_or(Error::ExactOverflow)?;
    }
    if !margin.is_positive() {
        return Err(Error::InvalidCertificate(
            "farkas margin is not strictly positive",
        ));
    }
    Ok(margin.to_cert_value())
}

pub(super) fn verify_farkas(
    view: WorkingView<'_>,
    dual_ray: &[(LpRow, CertValue)],
) -> Result<CertValue, Error> {
    escalate(
        || Ok(narrow_pairs(dual_ray).map(|s| verify_farkas_with(view, &s))),
        #[cfg(feature = "bigint")]
        || verify_farkas_with(view, &lift_pairs_big(dual_ray)),
    )
}

fn violates_ray_bound<S: CertScalar>(dir: &S, iv: &Interval<Coeff>) -> bool {
    (dir.is_positive() && iv.upper().is_finite()) || (dir.is_negative() && iv.lower().is_finite())
}

fn verify_unbounded_with<S: CertScalar>(
    view: WorkingView<'_>,
    base_point: &IndexVec<LpCol, S>,
    ray: &[(LpCol, S)],
) -> Result<CertValue, Error> {
    let model = view.model();
    if base_point.len() != model.var_count() {
        return Err(Error::DimensionMismatch);
    }
    for (col, x) in base_point.iter() {
        if !interval_violation(x, &view.var_bounds(col).ok_or(Error::DimensionMismatch)?)?.is_zero()
        {
            return Err(Error::InvalidCertificate(
                "base point violates variable bound",
            ));
        }
    }
    for row in model.all_row_bounds().keys() {
        let activity = exact_primal_activity(view, base_point, row)?;
        if !interval_violation(
            &activity,
            &view.row_bounds(row).ok_or(Error::DimensionMismatch)?,
        )?
        .is_zero()
        {
            return Err(Error::InvalidCertificate("base point violates row bound"));
        }
    }
    let mut seen = BTreeSet::new();
    let mut row_dirs: BTreeMap<LpRow, S> = BTreeMap::new();
    let mut min_rate = S::zero();
    let mut has_nonzero = false;
    for (col, d) in ray {
        if col.index() >= model.var_count() {
            return Err(Error::DimensionMismatch);
        }
        if !seen.insert(*col) {
            return Err(Error::InvalidCertificate(
                "duplicate column in recession ray",
            ));
        }
        if d.is_zero() {
            continue;
        }
        has_nonzero = true;
        if violates_ray_bound(d, &view.var_bounds(*col).ok_or(Error::DimensionMismatch)?) {
            return Err(Error::InvalidCertificate(
                "ray violates finite column bound",
            ));
        }
        let c_min = view.min_var_obj(*col).ok_or(Error::DimensionMismatch)?;
        if !c_min.is_zero() {
            let term = S::from_i64(c_min.get())
                .checked_mul(d)
                .ok_or(Error::ExactOverflow)?;
            min_rate = min_rate.checked_add(&term).ok_or(Error::ExactOverflow)?;
        }
        let (rows, coeffs) = view.col_entries(*col).ok_or(Error::DimensionMismatch)?;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if coeff.is_zero() {
                continue;
            }
            let delta = S::from_i64(coeff.get())
                .checked_mul(d)
                .ok_or(Error::ExactOverflow)?;
            let entry = row_dirs.entry(row).or_insert_with(S::zero);
            *entry = entry.checked_add(&delta).ok_or(Error::ExactOverflow)?;
        }
    }
    if !has_nonzero {
        return Err(Error::InvalidCertificate("recession ray is zero"));
    }
    for (row, dir) in &row_dirs {
        if !dir.is_zero()
            && violates_ray_bound(dir, &view.row_bounds(*row).ok_or(Error::DimensionMismatch)?)
        {
            return Err(Error::InvalidCertificate("ray violates finite row bound"));
        }
    }
    if !min_rate.is_negative() {
        return Err(Error::InvalidCertificate(
            "ray objective rate does not improve",
        ));
    }
    Ok(orient_sense(view.sense(), &min_rate)?.to_cert_value())
}

pub(super) fn verify_unbounded(
    view: WorkingView<'_>,
    base_point: &IndexVec<LpCol, CertValue>,
    ray: &[(LpCol, CertValue)],
) -> Result<CertValue, Error> {
    escalate(
        || {
            Ok(match (narrow_vec(base_point)?, narrow_pairs(ray)) {
                (Some(b), Some(r)) => Some(verify_unbounded_with(view, &b, &r)),
                _ => None,
            })
        },
        #[cfg(feature = "bigint")]
        || verify_unbounded_with(view, &lift_vec_big(base_point)?, &lift_pairs_big(ray)),
    )
}
