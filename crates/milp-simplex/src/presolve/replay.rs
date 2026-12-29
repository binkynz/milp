//! Exact scalar replay kernels for [`RecoveryOp`] primal/dual and Farkas recovery.

use milp_core::domain::BoundSide;
use milp_core::index::IndexVec;

use super::PostsolveScalar;
use super::ops::{ForcedVar, RecoveryOp};
use crate::types::{Coeff, Error, LpCol, LpRow};

#[derive(Clone, Copy)]
pub(super) enum DualMode {
    PrimalDual,
    Farkas,
}

pub(super) fn reduced_cost_of<S: PostsolveScalar>(
    min_obj: Coeff,
    entries: &[(LpRow, Coeff)],
    dual: &IndexVec<LpRow, S>,
) -> Result<S, Error> {
    let mut rc = S::from_i64(min_obj.get());
    for &(row, a) in entries {
        let y = dual.get(row).ok_or(Error::DimensionMismatch)?;
        if !y.is_zero() {
            let term = S::from_i64(a.get())
                .checked_mul(y)
                .ok_or(Error::ExactOverflow)?;
            rc = rc.checked_sub(&term).ok_or(Error::ExactOverflow)?;
        }
    }
    Ok(rc)
}

pub(super) fn recover_substituted_primal<S: PostsolveScalar>(
    coeff: Coeff,
    rhs: Coeff,
    row_entries: &[(LpCol, Coeff)],
    primal: &IndexVec<LpCol, S>,
) -> Result<S, Error> {
    let mut acc = S::from_i64(rhs.get());
    for &(other, a) in row_entries {
        let x = primal.get(other).ok_or(Error::DimensionMismatch)?;
        if !x.is_zero() {
            let term = S::from_i64(a.get())
                .checked_mul(x)
                .ok_or(Error::ExactOverflow)?;
            acc = acc.checked_sub(&term).ok_or(Error::ExactOverflow)?;
        }
    }
    acc.checked_div(&S::from_i64(coeff.get()))
        .ok_or(Error::ExactOverflow)
}

pub(super) fn compute_forcing_multiplier<S: PostsolveScalar>(
    binding_side: BoundSide,
    row_entries: &[(LpCol, Coeff)],
    forced_vars: &[ForcedVar],
    dual: &IndexVec<LpRow, S>,
    mode: DualMode,
) -> Result<S, Error> {
    let mut best = S::zero();
    for fv in forced_vars {
        if !fv.was_free_to_move {
            continue;
        }
        let Some(&(_, a)) = row_entries.iter().find(|&&(c, _)| c == fv.col) else {
            continue;
        };
        let obj = match mode {
            DualMode::PrimalDual => fv.min_obj,
            DualMode::Farkas => Coeff::ZERO,
        };
        let rc = reduced_cost_of(obj, &fv.other_entries, dual)?;
        let ratio = rc
            .checked_div(&S::from_i64(a.get()))
            .ok_or(Error::ExactOverflow)?;
        let improve = match binding_side {
            BoundSide::Upper => ratio < best,
            BoundSide::Lower => ratio > best,
        };
        if improve {
            best = ratio;
        }
    }
    Ok(best)
}

pub(super) fn apply_primal_dual_op<S: PostsolveScalar>(
    op: &RecoveryOp,
    primal: &mut IndexVec<LpCol, S>,
    dual: &mut IndexVec<LpRow, S>,
) -> Result<(), Error> {
    match op {
        RecoveryOp::FixCol { col, value, .. } => {
            *primal.get_mut(*col).ok_or(Error::DimensionMismatch)? = S::from_i64(value.get());
        }
        RecoveryOp::DropRedundantRow { row } => {
            *dual.get_mut(*row).ok_or(Error::DimensionMismatch)? = S::zero();
        }
        RecoveryOp::ForcingRow { forced_vars, .. } => {
            for fv in forced_vars {
                *primal.get_mut(fv.col).ok_or(Error::DimensionMismatch)? =
                    S::from_i64(fv.value.get());
            }
            apply_dual_op(op, DualMode::PrimalDual, Some(primal), dual)?;
        }
        RecoveryOp::SubstituteFreeCol {
            col,
            coeff,
            rhs,
            row_entries,
            ..
        } => {
            let x_j = recover_substituted_primal(*coeff, *rhs, row_entries, primal)?;
            *primal.get_mut(*col).ok_or(Error::DimensionMismatch)? = x_j;
            apply_dual_op(op, DualMode::PrimalDual, Some(primal), dual)?;
        }
        RecoveryOp::TightenBySingletonRow { .. } | RecoveryOp::TightenByRow { .. } => {
            apply_dual_op(op, DualMode::PrimalDual, Some(primal), dual)?;
        }
    }
    Ok(())
}

pub(super) fn apply_farkas_op<S: PostsolveScalar>(
    op: &RecoveryOp,
    dual: &mut IndexVec<LpRow, S>,
) -> Result<(), Error> {
    apply_dual_op(op, DualMode::Farkas, None, dual)
}

fn apply_dual_op<S: PostsolveScalar>(
    op: &RecoveryOp,
    mode: DualMode,
    primal: Option<&IndexVec<LpCol, S>>,
    dual: &mut IndexVec<LpRow, S>,
) -> Result<(), Error> {
    match op {
        RecoveryOp::TightenBySingletonRow {
            row,
            col,
            coeff,
            min_obj,
            other_entries,
            tightened_lo,
            tightened_hi,
        } => {
            let obj = match mode {
                DualMode::PrimalDual => *min_obj,
                DualMode::Farkas => Coeff::ZERO,
            };
            let rc_j = reduced_cost_of(obj, other_entries, dual)?;
            let (check_lo, check_hi) = match (mode, primal) {
                (DualMode::PrimalDual, Some(p)) => {
                    let x_j = p.get(*col).ok_or(Error::DimensionMismatch)?;
                    (
                        tightened_lo.is_some_and(|b| *x_j == S::from_i64(b.get())),
                        tightened_hi.is_some_and(|b| *x_j == S::from_i64(b.get())),
                    )
                }
                (DualMode::Farkas, _) | (DualMode::PrimalDual, None) => {
                    (tightened_lo.is_some(), tightened_hi.is_some())
                }
            };
            if (check_lo && rc_j.is_positive()) || (check_hi && rc_j.is_negative()) {
                let y_r = rc_j
                    .checked_div(&S::from_i64(coeff.get()))
                    .ok_or(Error::ExactOverflow)?;
                *dual.get_mut(*row).ok_or(Error::DimensionMismatch)? = y_r;
            }
        }
        RecoveryOp::TightenByRow {
            row,
            col,
            coeff,
            side,
            new_bound,
            min_obj,
            other_entries,
        } => {
            let active = match (mode, primal) {
                (DualMode::PrimalDual, Some(p)) => {
                    *p.get(*col).ok_or(Error::DimensionMismatch)? == S::from_i64(new_bound.get())
                }
                (DualMode::Farkas, _) | (DualMode::PrimalDual, None) => true,
            };
            if !active {
                return Ok(());
            }
            let obj = match mode {
                DualMode::PrimalDual => *min_obj,
                DualMode::Farkas => Coeff::ZERO,
            };
            let mut rc_j = reduced_cost_of(obj, other_entries, dual)?;
            let y_r = dual.get(*row).ok_or(Error::DimensionMismatch)?;
            if !y_r.is_zero() {
                let term = S::from_i64(coeff.get())
                    .checked_mul(y_r)
                    .ok_or(Error::ExactOverflow)?;
                rc_j = rc_j.checked_sub(&term).ok_or(Error::ExactOverflow)?;
            }
            let need = match side {
                BoundSide::Lower => rc_j.is_positive(),
                BoundSide::Upper => rc_j.is_negative(),
            };
            if need {
                let delta = rc_j
                    .checked_div(&S::from_i64(coeff.get()))
                    .ok_or(Error::ExactOverflow)?;
                let slot = dual.get_mut(*row).ok_or(Error::DimensionMismatch)?;
                *slot = slot.checked_add(&delta).ok_or(Error::ExactOverflow)?;
            }
        }
        RecoveryOp::ForcingRow {
            row,
            binding_side,
            row_entries,
            forced_vars,
        } => {
            let y_r =
                compute_forcing_multiplier(*binding_side, row_entries, forced_vars, dual, mode)?;
            *dual.get_mut(*row).ok_or(Error::DimensionMismatch)? = y_r;
        }
        RecoveryOp::SubstituteFreeCol {
            row,
            coeff,
            min_obj_col,
            col_other_entries,
            ..
        } => {
            if matches!(mode, DualMode::Farkas) && col_other_entries.is_empty() {
                return Ok(());
            }
            let obj = match mode {
                DualMode::PrimalDual => *min_obj_col,
                DualMode::Farkas => Coeff::ZERO,
            };
            let rc_j = reduced_cost_of(obj, col_other_entries, dual)?;
            let y_r = rc_j
                .checked_div(&S::from_i64(coeff.get()))
                .ok_or(Error::ExactOverflow)?;
            *dual.get_mut(*row).ok_or(Error::DimensionMismatch)? = y_r;
        }
        RecoveryOp::FixCol { .. } | RecoveryOp::DropRedundantRow { .. } => {}
    }
    Ok(())
}
