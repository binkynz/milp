//! Exact scalar replay kernels for [`RecoveryOp`] primal/dual and Farkas recovery.

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{BoundSide, Coeff};
use milp_core::index::{IndexVec, Key};
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::value::Value;

use super::super::ops::{ForcedVar, RecoveryOp};
use super::super::{RawFarkas, RawRay, RawSolution};
use super::Postsolve;
use super::replay_ext::{
    apply_doubleton_dual, apply_parallel_rows_dual, recover_doubleton_primal,
    split_parallel_col_exact,
};
use crate::cert::{self as value, CertScalar, CertValue};
use crate::error::Error;

#[derive(Clone, Copy)]
pub(super) enum DualMode {
    PrimalDual,
    Farkas,
}

pub(super) fn reduced_cost_of<S: CertScalar>(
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

pub(super) fn recover_substituted_primal<S: CertScalar>(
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

pub(super) fn compute_forcing_multiplier<S: CertScalar>(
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

pub(super) fn apply_primal_dual_op<S: CertScalar>(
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
        RecoveryOp::Doubleton {
            col_x,
            col_y,
            coeff_x,
            coeff_y,
            rhs,
            ..
        } => {
            recover_doubleton_primal(*col_x, *col_y, *coeff_x, *coeff_y, *rhs, primal)?;
            apply_dual_op(op, DualMode::PrimalDual, Some(primal), dual)?;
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
                primal,
            )?;
        }
        RecoveryOp::TightenBySingletonRow { .. }
        | RecoveryOp::TightenByRow { .. }
        | RecoveryOp::ParallelRows { .. } => {
            apply_dual_op(op, DualMode::PrimalDual, Some(primal), dual)?;
        }
    }
    Ok(())
}

pub(super) fn apply_farkas_op<S: CertScalar>(
    op: &RecoveryOp,
    dual: &mut IndexVec<LpRow, S>,
) -> Result<(), Error> {
    apply_dual_op(op, DualMode::Farkas, None, dual)
}

fn apply_dual_op<S: CertScalar>(
    op: &RecoveryOp,
    mode: DualMode,
    primal: Option<&IndexVec<LpCol, S>>,
    dual: &mut IndexVec<LpRow, S>,
) -> Result<(), Error> {
    match op {
        RecoveryOp::TightenBySingletonRow { .. } => {
            apply_singleton_row_dual(op, mode, primal, dual)?;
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
        RecoveryOp::Doubleton { .. } => {
            apply_doubleton_dual(op, mode, primal, dual)?;
        }
        RecoveryOp::ParallelRows { .. } => {
            apply_parallel_rows_dual(op, dual)?;
        }
        RecoveryOp::FixCol { .. }
        | RecoveryOp::DropRedundantRow { .. }
        | RecoveryOp::ParallelCols { .. } => {}
    }
    Ok(())
}

fn apply_singleton_row_dual<S: CertScalar>(
    op: &RecoveryOp,
    mode: DualMode,
    primal: Option<&IndexVec<LpCol, S>>,
    dual: &mut IndexVec<LpRow, S>,
) -> Result<(), Error> {
    let RecoveryOp::TightenBySingletonRow {
        row,
        col,
        coeff,
        min_obj,
        other_entries,
        tightened_lo,
        tightened_hi,
    } = op
    else {
        return Ok(());
    };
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
    Ok(())
}

pub(super) fn map_cert_vec<K: Key, S: CertScalar>(
    src: &IndexVec<K, S>,
) -> Result<IndexVec<K, CertValue>, Error> {
    let mut out = IndexVec::with_capacity(src.len());
    for (_, v) in src.iter() {
        let _ = out.push(v.to_cert_value())?;
    }
    Ok(out)
}

impl Postsolve {
    pub(crate) fn postsolve_terminal_solution(&self) -> Result<RawSolution, Error> {
        value::escalate(
            || Ok(Some(self.terminal_solution_with::<Value>())),
            #[cfg(feature = "bigint")]
            || self.terminal_solution_with::<Rational>(),
        )
    }

    fn terminal_solution_with<S: CertScalar>(&self) -> Result<RawSolution, Error> {
        let (p, d) = self.postsolve_primal_dual::<S>(&IndexVec::new(), &IndexVec::new())?;
        Ok(RawSolution {
            primal: map_cert_vec(&p)?,
            dual: map_cert_vec(&d)?,
        })
    }

    pub(crate) fn postsolve_terminal_farkas(
        &self,
        orig_ray: &[(LpRow, i64)],
    ) -> Result<RawFarkas, Error> {
        value::escalate(
            || Ok(Some(self.terminal_farkas_with::<Value>(orig_ray))),
            #[cfg(feature = "bigint")]
            || self.terminal_farkas_with::<Rational>(orig_ray),
        )
    }

    fn terminal_farkas_with<S: CertScalar>(
        &self,
        orig_ray: &[(LpRow, i64)],
    ) -> Result<RawFarkas, Error> {
        let mut dual = IndexVec::try_constant(self.orig_row_count(), S::zero())?;
        for &(r, v) in orig_ray {
            *dual.get_mut(r).ok_or(Error::DimensionMismatch)? = S::from_i64(v);
        }
        self.apply_farkas_ops(&mut dual)?;
        Ok(RawFarkas {
            dual_ray: dual
                .iter()
                .filter(|(_, v)| !v.is_zero())
                .map(|(r, v)| (r, v.to_cert_value()))
                .collect(),
        })
    }

    pub(crate) fn postsolve_terminal_unbounded(
        &self,
        orig_base: &IndexVec<LpCol, i64>,
        col: LpCol,
        dir: i64,
    ) -> Result<RawRay, Error> {
        value::escalate(
            || {
                Ok(Some(
                    self.terminal_unbounded_with::<Value>(orig_base, col, dir),
                ))
            },
            #[cfg(feature = "bigint")]
            || self.terminal_unbounded_with::<Rational>(orig_base, col, dir),
        )
    }

    fn terminal_unbounded_with<S: CertScalar>(
        &self,
        orig_base: &IndexVec<LpCol, i64>,
        col: LpCol,
        dir: i64,
    ) -> Result<RawRay, Error> {
        let mut base = IndexVec::with_capacity(orig_base.len());
        for (_, &v) in orig_base.iter() {
            let _ = base.push(S::from_i64(v))?;
        }
        let mut ray = IndexVec::try_constant(self.orig_var_count(), S::zero())?;
        *ray.get_mut(col).ok_or(Error::DimensionMismatch)? = S::from_i64(dir);
        self.apply_unbounded_ops(&mut base, &mut ray)?;
        Ok(RawRay {
            base_point: map_cert_vec(&base)?,
            ray: ray
                .iter()
                .filter(|(_, v)| !v.is_zero())
                .map(|(c, v)| (c, v.to_cert_value()))
                .collect(),
        })
    }
}
