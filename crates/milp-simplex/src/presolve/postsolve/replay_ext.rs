//! Exact replay kernels for [`RecoveryOp::Doubleton`], [`RecoveryOp::ParallelRows`],
//! [`RecoveryOp::ParallelCols`], unbounded-ray replay, and floating-point primal hints.

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Interval};
use milp_core::index::IndexVec;
use milp_core::util::{f64_max, f64_min, i64_to_f64};

use super::super::ops::RecoveryOp;
use super::replay::{DualMode, recover_substituted_primal, reduced_cost_of};
use crate::cert::CertScalar;
use crate::error::{Error, Stage};

fn scaled_interval<S: CertScalar>(iv: Interval<Coeff>, alpha: Coeff) -> (Option<S>, Option<S>) {
    let a = S::from_i64(alpha.get());
    let lo = iv
        .lower()
        .as_finite()
        .and_then(|v| S::from_i64(v.get()).checked_mul(&a));
    let hi = iv
        .upper()
        .as_finite()
        .and_then(|v| S::from_i64(v.get()).checked_mul(&a));
    if alpha.get() >= 0 { (lo, hi) } else { (hi, lo) }
}

fn pick_split_t<S: CertScalar>(
    z: &S,
    alpha: Coeff,
    kept_iv: Interval<Coeff>,
    dropped_iv: Interval<Coeff>,
) -> Result<S, Error> {
    let (a2, b2) = scaled_interval::<S>(dropped_iv, alpha);
    let from_upper = match kept_iv.upper().as_finite() {
        Some(u1) => Some(
            z.checked_sub(&S::from_i64(u1.get()))
                .ok_or(Error::ExactOverflow)?,
        ),
        None => None,
    };
    let from_lower = match kept_iv.lower().as_finite() {
        Some(l1) => Some(
            z.checked_sub(&S::from_i64(l1.get()))
                .ok_or(Error::ExactOverflow)?,
        ),
        None => None,
    };
    let lo_t = match (a2, from_upper) {
        (Some(x), Some(y)) => Some(if x > y { x } else { y }),
        (x, y) => x.or(y),
    };
    let hi_t = match (b2, from_lower) {
        (Some(x), Some(y)) => Some(if x < y { x } else { y }),
        (x, y) => x.or(y),
    };
    Ok(lo_t.or(hi_t).unwrap_or_else(S::zero))
}

pub(super) fn split_parallel_col_exact<S: CertScalar>(
    kept_col: LpCol,
    dropped_col: LpCol,
    alpha: Coeff,
    kept_iv: Interval<Coeff>,
    dropped_iv: Interval<Coeff>,
    primal: &mut IndexVec<LpCol, S>,
) -> Result<(), Error> {
    let z = primal
        .get(kept_col)
        .ok_or(Error::DimensionMismatch)?
        .clone();
    let t = pick_split_t(&z, alpha, kept_iv, dropped_iv)?;
    let x_d = t
        .checked_div(&S::from_i64(alpha.get()))
        .ok_or(Error::ExactOverflow)?;
    let x_k = z.checked_sub(&t).ok_or(Error::ExactOverflow)?;
    *primal.get_mut(kept_col).ok_or(Error::DimensionMismatch)? = x_k;
    *primal
        .get_mut(dropped_col)
        .ok_or(Error::DimensionMismatch)? = x_d;
    Ok(())
}

pub(super) fn recover_doubleton_primal<S: CertScalar>(
    col_x: LpCol,
    col_y: LpCol,
    coeff_x: Coeff,
    coeff_y: Coeff,
    rhs: Coeff,
    primal: &mut IndexVec<LpCol, S>,
) -> Result<(), Error> {
    let y_val = primal.get(col_y).ok_or(Error::DimensionMismatch)?;
    let term = S::from_i64(coeff_y.get())
        .checked_mul(y_val)
        .ok_or(Error::ExactOverflow)?;
    let x_val = S::from_i64(rhs.get())
        .checked_sub(&term)
        .and_then(|v| v.checked_div(&S::from_i64(coeff_x.get())))
        .ok_or(Error::ExactOverflow)?;
    *primal.get_mut(col_x).ok_or(Error::DimensionMismatch)? = x_val;
    Ok(())
}

pub(super) fn apply_doubleton_dual<S: CertScalar>(
    op: &RecoveryOp,
    mode: DualMode,
    primal: Option<&IndexVec<LpCol, S>>,
    dual: &mut IndexVec<LpRow, S>,
) -> Result<(), Error> {
    let RecoveryOp::Doubleton {
        row,
        col_y,
        coeff_x,
        coeff_y,
        min_obj_x,
        min_obj_y,
        x_other_entries,
        y_other_entries,
        tightened_lo,
        tightened_hi,
        ..
    } = op
    else {
        return Ok(());
    };
    let (obj_x, obj_y) = match mode {
        DualMode::PrimalDual => (*min_obj_x, *min_obj_y),
        DualMode::Farkas => (Coeff::ZERO, Coeff::ZERO),
    };
    let base_rc_x = reduced_cost_of(obj_x, x_other_entries, dual)?;
    let base_rc_y = reduced_cost_of(obj_y, y_other_entries, dual)?;
    let cx = S::from_i64(coeff_x.get());
    let cy = S::from_i64(coeff_y.get());
    let ratio_term = cy
        .checked_mul(&base_rc_x)
        .and_then(|v| v.checked_div(&cx))
        .ok_or(Error::ExactOverflow)?;
    let rc_y_red = base_rc_y
        .checked_sub(&ratio_term)
        .ok_or(Error::ExactOverflow)?;
    let use_y_pivot = match (mode, primal) {
        (DualMode::PrimalDual, Some(p)) => {
            let y_val = p.get(*col_y).ok_or(Error::DimensionMismatch)?;
            (tightened_lo.is_some_and(|b| *y_val == S::from_i64(b.get())) && rc_y_red.is_positive())
                || (tightened_hi.is_some_and(|b| *y_val == S::from_i64(b.get()))
                    && rc_y_red.is_negative())
        }
        (DualMode::Farkas, _) | (DualMode::PrimalDual, None) => {
            (tightened_lo.is_some() && rc_y_red.is_positive())
                || (tightened_hi.is_some() && rc_y_red.is_negative())
        }
    };
    let y_r = if use_y_pivot {
        base_rc_y.checked_div(&cy).ok_or(Error::ExactOverflow)?
    } else {
        base_rc_x.checked_div(&cx).ok_or(Error::ExactOverflow)?
    };
    *dual.get_mut(*row).ok_or(Error::DimensionMismatch)? = y_r;
    Ok(())
}

pub(super) fn apply_parallel_rows_dual<S: CertScalar>(
    op: &RecoveryOp,
    dual: &mut IndexVec<LpRow, S>,
) -> Result<(), Error> {
    let RecoveryOp::ParallelRows {
        kept_row,
        dropped_row,
        num,
        den,
        took_lo_from_dropped: took_lo,
        took_hi_from_dropped: took_hi,
    } = op
    else {
        return Ok(());
    };
    let y_k = dual.get(*kept_row).ok_or(Error::DimensionMismatch)?.clone();
    if (y_k.is_positive() && *took_lo) || (y_k.is_negative() && *took_hi) {
        let y_d = y_k
            .checked_mul(&S::from_i64(den.get()))
            .and_then(|v| v.checked_div(&S::from_i64(num.get())))
            .ok_or(Error::ExactOverflow)?;
        *dual.get_mut(*dropped_row).ok_or(Error::DimensionMismatch)? = y_d;
        *dual.get_mut(*kept_row).ok_or(Error::DimensionMismatch)? = S::zero();
    }
    Ok(())
}

pub(super) fn apply_unbounded_all<S: CertScalar>(
    ops: &[RecoveryOp],
    base: &mut IndexVec<LpCol, S>,
    ray: &mut IndexVec<LpCol, S>,
) -> Result<(), Error> {
    for op in ops.iter().rev() {
        match op {
            RecoveryOp::FixCol { col, value, .. } => {
                *base.get_mut(*col).ok_or(Error::DimensionMismatch)? = S::from_i64(value.get());
                *ray.get_mut(*col).ok_or(Error::DimensionMismatch)? = S::zero();
            }
            RecoveryOp::ForcingRow { forced_vars, .. } => {
                for fv in forced_vars {
                    *base.get_mut(fv.col).ok_or(Error::DimensionMismatch)? =
                        S::from_i64(fv.value.get());
                    *ray.get_mut(fv.col).ok_or(Error::DimensionMismatch)? = S::zero();
                }
            }
            RecoveryOp::SubstituteFreeCol {
                col,
                coeff,
                rhs,
                row_entries,
                ..
            } => {
                let b_val = recover_substituted_primal(*coeff, *rhs, row_entries, base)?;
                *base.get_mut(*col).ok_or(Error::DimensionMismatch)? = b_val;
                let mut sum = S::zero();
                for &(other, a) in row_entries {
                    let d = ray.get(other).ok_or(Error::DimensionMismatch)?;
                    if !d.is_zero() {
                        let term = S::from_i64(a.get())
                            .checked_mul(d)
                            .ok_or(Error::ExactOverflow)?;
                        sum = sum.checked_add(&term).ok_or(Error::ExactOverflow)?;
                    }
                }
                let d_col = sum
                    .checked_neg()
                    .and_then(|v| v.checked_div(&S::from_i64(coeff.get())))
                    .ok_or(Error::ExactOverflow)?;
                *ray.get_mut(*col).ok_or(Error::DimensionMismatch)? = d_col;
            }
            RecoveryOp::Doubleton {
                col_x,
                col_y,
                coeff_x,
                coeff_y,
                rhs,
                ..
            } => {
                recover_doubleton_primal(*col_x, *col_y, *coeff_x, *coeff_y, *rhs, base)?;
                let dy = ray.get(*col_y).ok_or(Error::DimensionMismatch)?;
                let dx = S::from_i64(coeff_y.get())
                    .checked_mul(dy)
                    .and_then(|v| v.checked_neg())
                    .and_then(|v| v.checked_div(&S::from_i64(coeff_x.get())))
                    .ok_or(Error::ExactOverflow)?;
                *ray.get_mut(*col_x).ok_or(Error::DimensionMismatch)? = dx;
            }
            RecoveryOp::ParallelCols {
                kept_col,
                dropped_col,
                alpha,
                kept_orig_bounds,
                dropped_orig_bounds,
            } => {
                split_parallel_col_exact(
                    *kept_col,
                    *dropped_col,
                    *alpha,
                    *kept_orig_bounds,
                    *dropped_orig_bounds,
                    base,
                )?;
                let rz = ray.get(*kept_col).ok_or(Error::DimensionMismatch)?.clone();
                if rz.is_zero() {
                    *ray.get_mut(*dropped_col).ok_or(Error::DimensionMismatch)? = S::zero();
                } else {
                    let keep_on_kept = (rz.is_positive()
                        && kept_orig_bounds.upper().is_unbounded())
                        || (rz.is_negative() && kept_orig_bounds.lower().is_unbounded());
                    if keep_on_kept {
                        *ray.get_mut(*dropped_col).ok_or(Error::DimensionMismatch)? = S::zero();
                    } else {
                        let rd = rz
                            .checked_div(&S::from_i64(alpha.get()))
                            .ok_or(Error::ExactOverflow)?;
                        *ray.get_mut(*kept_col).ok_or(Error::DimensionMismatch)? = S::zero();
                        *ray.get_mut(*dropped_col).ok_or(Error::DimensionMismatch)? = rd;
                    }
                }
            }
            RecoveryOp::DropRedundantRow { .. }
            | RecoveryOp::TightenBySingletonRow { .. }
            | RecoveryOp::TightenByRow { .. }
            | RecoveryOp::ParallelRows { .. } => {}
        }
    }
    Ok(())
}

pub(super) fn apply_f64_primal_all(
    ops: &[RecoveryOp],
    primal: &mut IndexVec<LpCol, f64>,
) -> Result<(), Error> {
    for op in ops.iter().rev() {
        match op {
            RecoveryOp::FixCol { col, value, .. } => {
                *primal.get_mut(*col).ok_or(Error::DimensionMismatch)? = i64_to_f64(value.get());
            }
            RecoveryOp::ForcingRow { forced_vars, .. } => {
                for fv in forced_vars {
                    *primal.get_mut(fv.col).ok_or(Error::DimensionMismatch)? =
                        i64_to_f64(fv.value.get());
                }
            }
            RecoveryOp::SubstituteFreeCol {
                col,
                coeff,
                rhs,
                row_entries,
                ..
            } => {
                let mut acc = i64_to_f64(rhs.get());
                for &(other, a) in row_entries {
                    acc -=
                        i64_to_f64(a.get()) * *primal.get(other).ok_or(Error::DimensionMismatch)?;
                }
                *primal.get_mut(*col).ok_or(Error::DimensionMismatch)? =
                    acc / i64_to_f64(coeff.get());
            }
            RecoveryOp::Doubleton {
                col_x,
                col_y,
                coeff_x,
                coeff_y,
                rhs,
                ..
            } => {
                let y = *primal.get(*col_y).ok_or(Error::DimensionMismatch)?;
                *primal.get_mut(*col_x).ok_or(Error::DimensionMismatch)? = (i64_to_f64(rhs.get())
                    - i64_to_f64(coeff_y.get()) * y)
                    / i64_to_f64(coeff_x.get());
            }
            RecoveryOp::ParallelCols {
                kept_col,
                dropped_col,
                alpha,
                kept_orig_bounds,
                dropped_orig_bounds,
            } => {
                let z_val = *primal.get(*kept_col).ok_or(Error::DimensionMismatch)?;
                let a_val = i64_to_f64(alpha.get());
                let (d_lo, d_hi) = (*dropped_orig_bounds.lower(), *dropped_orig_bounds.upper());
                let (lo2, hi2) = {
                    let fl = d_lo.as_finite().map(|v| a_val * i64_to_f64(v.get()));
                    let fu = d_hi.as_finite().map(|v| a_val * i64_to_f64(v.get()));
                    if alpha.get() >= 0 { (fl, fu) } else { (fu, fl) }
                };
                let lo1 = match *kept_orig_bounds.upper() {
                    Endpoint::Finite(up) => Some(z_val - i64_to_f64(up.get())),
                    Endpoint::Unbounded => None,
                };
                let hi1 = match *kept_orig_bounds.lower() {
                    Endpoint::Finite(lo) => Some(z_val - i64_to_f64(lo.get())),
                    Endpoint::Unbounded => None,
                };
                let lo_t = match (lo2, lo1) {
                    (Some(lhs), Some(rhs)) => Some(f64_max(lhs, rhs)),
                    (lhs, rhs) => lhs.or(rhs),
                };
                let hi_t = match (hi2, hi1) {
                    (Some(lhs), Some(rhs)) => Some(f64_min(lhs, rhs)),
                    (lhs, rhs) => lhs.or(rhs),
                };
                let split_t = lo_t.or(hi_t).unwrap_or(0.0);
                *primal.get_mut(*kept_col).ok_or(Error::DimensionMismatch)? = z_val - split_t;
                *primal
                    .get_mut(*dropped_col)
                    .ok_or(Error::DimensionMismatch)? = split_t / a_val;
            }
            RecoveryOp::DropRedundantRow { .. }
            | RecoveryOp::TightenBySingletonRow { .. }
            | RecoveryOp::TightenByRow { .. }
            | RecoveryOp::ParallelRows { .. } => {}
        }
    }
    if !primal.as_slice().iter().all(|v| v.is_finite()) {
        return Err(Error::NumericalFailure {
            stage: Stage::Presolve,
        });
    }
    Ok(())
}
