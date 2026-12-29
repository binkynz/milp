//! Exact scalar replay kernels for [`RecoveryOp`] primal/dual, Farkas, unbounded-ray,
//! dual-Farkas, and floating-point primal recovery.

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval, NonZeroCoeff};
use milp_core::index::IndexVec;
use milp_core::util::{f64_max, f64_min, i64_to_f64};

use super::super::ops::{
    DoubletonOp, ForcingRowOp, ParallelColsOp, ParallelRowsOp, RecoveryOp, SubstituteFreeColOp,
    TightenByRowOp, TightenBySingletonRowOp,
};
use super::PrimalPostsolve;
use crate::cert::CertScalar;
use crate::error::{Error, Stage};

/// Replay mode tying primal vector availability directly to primal-dual recovery.
enum DualReplayMode<'a, S> {
    PrimalDual(&'a IndexVec<LpCol, S>),
    Farkas,
}

impl<S> Clone for DualReplayMode<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for DualReplayMode<'_, S> {}

impl PrimalPostsolve {
    fn reduced_cost_of<S: CertScalar>(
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

    fn recover_substituted_primal<S: CertScalar>(
        op: &SubstituteFreeColOp,
        primal: &IndexVec<LpCol, S>,
    ) -> Result<S, Error> {
        let mut acc = S::from_i64(op.rhs.get());
        for &(other, a) in &op.row_entries {
            let x = primal.get(other).ok_or(Error::DimensionMismatch)?;
            if !x.is_zero() {
                let term = S::from_i64(a.get())
                    .checked_mul(x)
                    .ok_or(Error::ExactOverflow)?;
                acc = acc.checked_sub(&term).ok_or(Error::ExactOverflow)?;
            }
        }
        acc.checked_div(&S::from_i64(op.coeff.get()))
            .ok_or(Error::ExactOverflow)
    }

    fn compute_forcing_multiplier<S: CertScalar>(
        op: &ForcingRowOp,
        dual: &IndexVec<LpRow, S>,
        mode: DualReplayMode<'_, S>,
    ) -> Result<S, Error> {
        let mut best = S::zero();
        for fv in &op.forced_vars {
            if !fv.was_free_to_move {
                continue;
            }
            let obj = match mode {
                DualReplayMode::PrimalDual(_) => fv.min_obj,
                DualReplayMode::Farkas => Coeff::ZERO,
            };
            let rc = Self::reduced_cost_of(obj, &fv.other_entries, dual)?;
            let ratio = rc
                .checked_div(&S::from_i64(fv.row_coeff.get()))
                .ok_or(Error::ExactOverflow)?;
            let improve = match op.binding_side {
                BoundSide::Upper => ratio < best,
                BoundSide::Lower => ratio > best,
            };
            if improve {
                best = ratio;
            }
        }
        Ok(best)
    }

    fn scaled_interval<S: CertScalar>(
        iv: Interval<Coeff>,
        alpha: NonZeroCoeff,
    ) -> (Option<S>, Option<S>) {
        let a = S::from_i64(alpha.get());
        let lo = iv
            .lower()
            .as_finite()
            .and_then(|v| S::from_i64(v.get()).checked_mul(&a));
        let hi = iv
            .upper()
            .as_finite()
            .and_then(|v| S::from_i64(v.get()).checked_mul(&a));
        if alpha.sign().is_pos() {
            (lo, hi)
        } else {
            (hi, lo)
        }
    }

    fn pick_split_t<S: CertScalar>(
        z: &S,
        alpha: NonZeroCoeff,
        kept_iv: Interval<Coeff>,
        dropped_iv: Interval<Coeff>,
    ) -> Result<S, Error> {
        let (a2, b2) = Self::scaled_interval::<S>(dropped_iv, alpha);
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

    fn split_parallel_col_exact<S: CertScalar>(
        op: &ParallelColsOp,
        primal: &mut IndexVec<LpCol, S>,
    ) -> Result<(), Error> {
        let z = primal
            .get(op.kept_col)
            .ok_or(Error::DimensionMismatch)?
            .clone();
        let t = Self::pick_split_t(&z, op.alpha, op.kept_orig_bounds, op.dropped_orig_bounds)?;
        let x_d = t
            .checked_div(&S::from_i64(op.alpha.get()))
            .ok_or(Error::ExactOverflow)?;
        let x_k = z.checked_sub(&t).ok_or(Error::ExactOverflow)?;
        *primal
            .get_mut(op.kept_col)
            .ok_or(Error::DimensionMismatch)? = x_k;
        *primal
            .get_mut(op.dropped_col)
            .ok_or(Error::DimensionMismatch)? = x_d;
        Ok(())
    }

    fn recover_doubleton_primal<S: CertScalar>(
        op: &DoubletonOp,
        primal: &mut IndexVec<LpCol, S>,
    ) -> Result<(), Error> {
        let y_val = primal.get(op.col_y).ok_or(Error::DimensionMismatch)?;
        let term = S::from_i64(op.coeff_y.get())
            .checked_mul(y_val)
            .ok_or(Error::ExactOverflow)?;
        let x_val = S::from_i64(op.rhs.get())
            .checked_sub(&term)
            .and_then(|v| v.checked_div(&S::from_i64(op.coeff_x.get())))
            .ok_or(Error::ExactOverflow)?;
        *primal.get_mut(op.col_x).ok_or(Error::DimensionMismatch)? = x_val;
        Ok(())
    }

    pub(super) fn apply_primal_dual_op<S: CertScalar>(
        op: &RecoveryOp,
        primal: &mut IndexVec<LpCol, S>,
        dual: &mut IndexVec<LpRow, S>,
    ) -> Result<(), Error> {
        match op {
            RecoveryOp::FixCol(fix) => {
                *primal.get_mut(fix.col).ok_or(Error::DimensionMismatch)? =
                    S::from_i64(fix.value.get());
            }
            RecoveryOp::DropRedundantRow(row) => {
                *dual.get_mut(*row).ok_or(Error::DimensionMismatch)? = S::zero();
            }
            RecoveryOp::ForcingRow(fr) => {
                for fv in &fr.forced_vars {
                    *primal.get_mut(fv.col).ok_or(Error::DimensionMismatch)? =
                        S::from_i64(fv.value.get());
                }
                let y_r =
                    Self::compute_forcing_multiplier(fr, dual, DualReplayMode::PrimalDual(primal))?;
                *dual.get_mut(fr.row).ok_or(Error::DimensionMismatch)? = y_r;
            }
            RecoveryOp::SubstituteFreeCol(sub) => {
                let x_j = Self::recover_substituted_primal(sub, primal)?;
                *primal.get_mut(sub.col).ok_or(Error::DimensionMismatch)? = x_j;
                Self::apply_substitute_dual(sub, DualReplayMode::PrimalDual(primal), dual)?;
            }
            RecoveryOp::Doubleton(dbl) => {
                Self::recover_doubleton_primal(dbl, primal)?;
                Self::apply_doubleton_dual(dbl, DualReplayMode::PrimalDual(primal), dual)?;
            }
            RecoveryOp::ParallelCols(pc) => {
                Self::split_parallel_col_exact(pc, primal)?;
            }
            RecoveryOp::TightenBySingletonRow(sr) => {
                Self::apply_singleton_row_dual(sr, DualReplayMode::PrimalDual(primal), dual)?;
            }
            RecoveryOp::TightenByRow(tr) => {
                Self::apply_tighten_row_dual(tr, DualReplayMode::PrimalDual(primal), dual)?;
            }
            RecoveryOp::ParallelRows(pr) => {
                Self::apply_parallel_rows_dual(pr, dual)?;
            }
        }
        Ok(())
    }

    pub(super) fn apply_farkas_ops<S: CertScalar>(
        &self,
        dual: &mut IndexVec<LpRow, S>,
    ) -> Result<(), Error> {
        for op in self.ops().iter().rev() {
            match op {
                RecoveryOp::TightenBySingletonRow(sr) => {
                    Self::apply_singleton_row_dual(sr, DualReplayMode::Farkas, dual)?;
                }
                RecoveryOp::TightenByRow(tr) => {
                    Self::apply_tighten_row_dual(tr, DualReplayMode::Farkas, dual)?;
                }
                RecoveryOp::ForcingRow(fr) => {
                    let y_r = Self::compute_forcing_multiplier(fr, dual, DualReplayMode::Farkas)?;
                    *dual.get_mut(fr.row).ok_or(Error::DimensionMismatch)? = y_r;
                }
                RecoveryOp::SubstituteFreeCol(sub) => {
                    Self::apply_substitute_dual(sub, DualReplayMode::Farkas, dual)?;
                }
                RecoveryOp::Doubleton(dbl) => {
                    Self::apply_doubleton_dual(dbl, DualReplayMode::Farkas, dual)?;
                }
                RecoveryOp::ParallelRows(pr) => {
                    Self::apply_parallel_rows_dual(pr, dual)?;
                }
                RecoveryOp::FixCol(_)
                | RecoveryOp::DropRedundantRow(_)
                | RecoveryOp::ParallelCols(_) => {}
            }
        }
        Ok(())
    }

    fn apply_tighten_row_dual<S: CertScalar>(
        op: &TightenByRowOp,
        mode: DualReplayMode<'_, S>,
        dual: &mut IndexVec<LpRow, S>,
    ) -> Result<(), Error> {
        let obj = match mode {
            DualReplayMode::PrimalDual(p) => {
                if *p.get(op.col).ok_or(Error::DimensionMismatch)?
                    != S::from_i64(op.new_bound.get())
                {
                    return Ok(());
                }
                op.min_obj
            }
            DualReplayMode::Farkas => Coeff::ZERO,
        };
        let mut rc_j = Self::reduced_cost_of(obj, &op.other_entries, dual)?;
        let y_r = dual.get(op.row).ok_or(Error::DimensionMismatch)?;
        if !y_r.is_zero() {
            let term = S::from_i64(op.coeff.get())
                .checked_mul(y_r)
                .ok_or(Error::ExactOverflow)?;
            rc_j = rc_j.checked_sub(&term).ok_or(Error::ExactOverflow)?;
        }
        let need = match op.side {
            BoundSide::Lower => rc_j.is_positive(),
            BoundSide::Upper => rc_j.is_negative(),
        };
        if need {
            let delta = rc_j
                .checked_div(&S::from_i64(op.coeff.get()))
                .ok_or(Error::ExactOverflow)?;
            let slot = dual.get_mut(op.row).ok_or(Error::DimensionMismatch)?;
            *slot = slot.checked_add(&delta).ok_or(Error::ExactOverflow)?;
        }
        Ok(())
    }

    fn apply_singleton_row_dual<S: CertScalar>(
        op: &TightenBySingletonRowOp,
        mode: DualReplayMode<'_, S>,
        dual: &mut IndexVec<LpRow, S>,
    ) -> Result<(), Error> {
        let obj = match mode {
            DualReplayMode::PrimalDual(_) => op.min_obj,
            DualReplayMode::Farkas => Coeff::ZERO,
        };
        let rc_j = Self::reduced_cost_of(obj, &op.other_entries, dual)?;
        let (check_lo, check_hi) = match mode {
            DualReplayMode::PrimalDual(p) => {
                let x_j = p.get(op.col).ok_or(Error::DimensionMismatch)?;
                (
                    op.tightened_lo
                        .is_some_and(|b| *x_j == S::from_i64(b.get())),
                    op.tightened_hi
                        .is_some_and(|b| *x_j == S::from_i64(b.get())),
                )
            }
            DualReplayMode::Farkas => (op.tightened_lo.is_some(), op.tightened_hi.is_some()),
        };
        if (check_lo && rc_j.is_positive()) || (check_hi && rc_j.is_negative()) {
            let y_r = rc_j
                .checked_div(&S::from_i64(op.coeff.get()))
                .ok_or(Error::ExactOverflow)?;
            *dual.get_mut(op.row).ok_or(Error::DimensionMismatch)? = y_r;
        }
        Ok(())
    }

    fn apply_substitute_dual<S: CertScalar>(
        op: &SubstituteFreeColOp,
        mode: DualReplayMode<'_, S>,
        dual: &mut IndexVec<LpRow, S>,
    ) -> Result<(), Error> {
        let obj = match mode {
            DualReplayMode::PrimalDual(_) => op.min_obj_col,
            DualReplayMode::Farkas => {
                if op.col_other_entries.is_empty() {
                    return Ok(());
                }
                Coeff::ZERO
            }
        };
        let rc_j = Self::reduced_cost_of(obj, &op.col_other_entries, dual)?;
        let y_r = rc_j
            .checked_div(&S::from_i64(op.coeff.get()))
            .ok_or(Error::ExactOverflow)?;
        *dual.get_mut(op.row).ok_or(Error::DimensionMismatch)? = y_r;
        Ok(())
    }

    fn apply_doubleton_dual<S: CertScalar>(
        op: &DoubletonOp,
        mode: DualReplayMode<'_, S>,
        dual: &mut IndexVec<LpRow, S>,
    ) -> Result<(), Error> {
        let (obj_x, obj_y) = match mode {
            DualReplayMode::PrimalDual(_) => (op.min_obj_x, op.min_obj_y),
            DualReplayMode::Farkas => (Coeff::ZERO, Coeff::ZERO),
        };
        let base_rc_x = Self::reduced_cost_of(obj_x, &op.x_other_entries, dual)?;
        let base_rc_y = Self::reduced_cost_of(obj_y, &op.y_other_entries, dual)?;
        let cx = S::from_i64(op.coeff_x.get());
        let cy = S::from_i64(op.coeff_y.get());
        let ratio_term = cy
            .checked_mul(&base_rc_x)
            .and_then(|v| v.checked_div(&cx))
            .ok_or(Error::ExactOverflow)?;
        let rc_y_red = base_rc_y
            .checked_sub(&ratio_term)
            .ok_or(Error::ExactOverflow)?;
        let use_y_pivot = match mode {
            DualReplayMode::PrimalDual(p) => {
                let y_val = p.get(op.col_y).ok_or(Error::DimensionMismatch)?;
                (op.tightened_lo
                    .is_some_and(|b| *y_val == S::from_i64(b.get()))
                    && rc_y_red.is_positive())
                    || (op
                        .tightened_hi
                        .is_some_and(|b| *y_val == S::from_i64(b.get()))
                        && rc_y_red.is_negative())
            }
            DualReplayMode::Farkas => {
                (op.tightened_lo.is_some() && rc_y_red.is_positive())
                    || (op.tightened_hi.is_some() && rc_y_red.is_negative())
            }
        };
        let y_r = if use_y_pivot {
            base_rc_y.checked_div(&cy).ok_or(Error::ExactOverflow)?
        } else {
            base_rc_x.checked_div(&cx).ok_or(Error::ExactOverflow)?
        };
        *dual.get_mut(op.row).ok_or(Error::DimensionMismatch)? = y_r;
        Ok(())
    }

    fn apply_parallel_rows_dual<S: CertScalar>(
        op: &ParallelRowsOp,
        dual: &mut IndexVec<LpRow, S>,
    ) -> Result<(), Error> {
        let y_k = dual
            .get(op.kept_row)
            .ok_or(Error::DimensionMismatch)?
            .clone();
        if (y_k.is_positive() && op.took_lo_from_dropped)
            || (y_k.is_negative() && op.took_hi_from_dropped)
        {
            let y_d = y_k
                .checked_mul(&S::from_i64(op.den.get()))
                .and_then(|v| v.checked_div(&S::from_i64(op.num.get())))
                .ok_or(Error::ExactOverflow)?;
            *dual
                .get_mut(op.dropped_row)
                .ok_or(Error::DimensionMismatch)? = y_d;
            *dual.get_mut(op.kept_row).ok_or(Error::DimensionMismatch)? = S::zero();
        }
        Ok(())
    }

    fn apply_ray_op<S: CertScalar>(
        op: &RecoveryOp,
        ray: &mut IndexVec<LpCol, S>,
    ) -> Result<(), Error> {
        match op {
            RecoveryOp::FixCol(fix) => {
                *ray.get_mut(fix.col).ok_or(Error::DimensionMismatch)? = S::zero();
            }
            RecoveryOp::ForcingRow(fr) => {
                for fv in &fr.forced_vars {
                    *ray.get_mut(fv.col).ok_or(Error::DimensionMismatch)? = S::zero();
                }
            }
            RecoveryOp::SubstituteFreeCol(sub) => {
                let mut sum = S::zero();
                for &(other, a) in &sub.row_entries {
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
                    .and_then(|v| v.checked_div(&S::from_i64(sub.coeff.get())))
                    .ok_or(Error::ExactOverflow)?;
                *ray.get_mut(sub.col).ok_or(Error::DimensionMismatch)? = d_col;
            }
            RecoveryOp::Doubleton(dbl) => {
                let dy = ray.get(dbl.col_y).ok_or(Error::DimensionMismatch)?;
                let dx = S::from_i64(dbl.coeff_y.get())
                    .checked_mul(dy)
                    .and_then(|v| v.checked_neg())
                    .and_then(|v| v.checked_div(&S::from_i64(dbl.coeff_x.get())))
                    .ok_or(Error::ExactOverflow)?;
                *ray.get_mut(dbl.col_x).ok_or(Error::DimensionMismatch)? = dx;
            }
            RecoveryOp::ParallelCols(pc) => {
                let rz = ray
                    .get(pc.kept_col)
                    .ok_or(Error::DimensionMismatch)?
                    .clone();
                if rz.is_zero() {
                    *ray.get_mut(pc.dropped_col)
                        .ok_or(Error::DimensionMismatch)? = S::zero();
                } else {
                    let keep_on_kept = (rz.is_positive()
                        && pc.kept_orig_bounds.upper().is_unbounded())
                        || (rz.is_negative() && pc.kept_orig_bounds.lower().is_unbounded());
                    if keep_on_kept {
                        *ray.get_mut(pc.dropped_col)
                            .ok_or(Error::DimensionMismatch)? = S::zero();
                    } else {
                        let rd = rz
                            .checked_div(&S::from_i64(pc.alpha.get()))
                            .ok_or(Error::ExactOverflow)?;
                        *ray.get_mut(pc.kept_col).ok_or(Error::DimensionMismatch)? = S::zero();
                        *ray.get_mut(pc.dropped_col)
                            .ok_or(Error::DimensionMismatch)? = rd;
                    }
                }
            }
            RecoveryOp::DropRedundantRow(_)
            | RecoveryOp::TightenBySingletonRow(_)
            | RecoveryOp::TightenByRow(_)
            | RecoveryOp::ParallelRows(_) => {}
        }
        Ok(())
    }

    pub(super) fn apply_ray_ops<S: CertScalar>(
        &self,
        ray: &mut IndexVec<LpCol, S>,
    ) -> Result<(), Error> {
        for op in self.ops().iter().rev() {
            Self::apply_ray_op(op, ray)?;
        }
        Ok(())
    }

    pub(super) fn apply_unbounded_ops<S: CertScalar>(
        &self,
        base: &mut IndexVec<LpCol, S>,
        ray: &mut IndexVec<LpCol, S>,
    ) -> Result<(), Error> {
        for op in self.ops().iter().rev() {
            match op {
                RecoveryOp::FixCol(fix) => {
                    *base.get_mut(fix.col).ok_or(Error::DimensionMismatch)? =
                        S::from_i64(fix.value.get());
                }
                RecoveryOp::ForcingRow(fr) => {
                    for fv in &fr.forced_vars {
                        *base.get_mut(fv.col).ok_or(Error::DimensionMismatch)? =
                            S::from_i64(fv.value.get());
                    }
                }
                RecoveryOp::SubstituteFreeCol(sub) => {
                    let b_val = Self::recover_substituted_primal(sub, base)?;
                    *base.get_mut(sub.col).ok_or(Error::DimensionMismatch)? = b_val;
                }
                RecoveryOp::Doubleton(dbl) => {
                    Self::recover_doubleton_primal(dbl, base)?;
                }
                RecoveryOp::ParallelCols(pc) => {
                    Self::split_parallel_col_exact(pc, base)?;
                }
                RecoveryOp::DropRedundantRow(_)
                | RecoveryOp::TightenBySingletonRow(_)
                | RecoveryOp::TightenByRow(_)
                | RecoveryOp::ParallelRows(_) => {}
            }
            Self::apply_ray_op(op, ray)?;
        }
        Ok(())
    }

    pub(super) fn apply_f64_primal_all(
        ops: &[RecoveryOp],
        primal: &mut IndexVec<LpCol, f64>,
    ) -> Result<(), Error> {
        for op in ops.iter().rev() {
            match op {
                RecoveryOp::FixCol(fix) => {
                    *primal.get_mut(fix.col).ok_or(Error::DimensionMismatch)? =
                        i64_to_f64(fix.value.get());
                }
                RecoveryOp::ForcingRow(fr) => {
                    for fv in &fr.forced_vars {
                        *primal.get_mut(fv.col).ok_or(Error::DimensionMismatch)? =
                            i64_to_f64(fv.value.get());
                    }
                }
                RecoveryOp::SubstituteFreeCol(sub) => {
                    let mut acc = i64_to_f64(sub.rhs.get());
                    for &(other, a) in &sub.row_entries {
                        acc -= i64_to_f64(a.get())
                            * *primal.get(other).ok_or(Error::DimensionMismatch)?;
                    }
                    *primal.get_mut(sub.col).ok_or(Error::DimensionMismatch)? =
                        acc / i64_to_f64(sub.coeff.get());
                }
                RecoveryOp::Doubleton(dbl) => {
                    let y = *primal.get(dbl.col_y).ok_or(Error::DimensionMismatch)?;
                    *primal.get_mut(dbl.col_x).ok_or(Error::DimensionMismatch)? =
                        (i64_to_f64(dbl.rhs.get()) - i64_to_f64(dbl.coeff_y.get()) * y)
                            / i64_to_f64(dbl.coeff_x.get());
                }
                RecoveryOp::ParallelCols(pc) => {
                    let z_val = *primal.get(pc.kept_col).ok_or(Error::DimensionMismatch)?;
                    let a_val = i64_to_f64(pc.alpha.get());
                    let (d_lo, d_hi) = (
                        *pc.dropped_orig_bounds.lower(),
                        *pc.dropped_orig_bounds.upper(),
                    );
                    let (lo2, hi2) = {
                        let fl = d_lo.as_finite().map(|v| a_val * i64_to_f64(v.get()));
                        let fu = d_hi.as_finite().map(|v| a_val * i64_to_f64(v.get()));
                        if pc.alpha.sign().is_pos() {
                            (fl, fu)
                        } else {
                            (fu, fl)
                        }
                    };
                    let lo1 = match *pc.kept_orig_bounds.upper() {
                        Endpoint::Finite(up) => Some(z_val - i64_to_f64(up.get())),
                        Endpoint::Unbounded => None,
                    };
                    let hi1 = match *pc.kept_orig_bounds.lower() {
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
                    *primal
                        .get_mut(pc.kept_col)
                        .ok_or(Error::DimensionMismatch)? = z_val - split_t;
                    *primal
                        .get_mut(pc.dropped_col)
                        .ok_or(Error::DimensionMismatch)? = split_t / a_val;
                }
                RecoveryOp::DropRedundantRow(_)
                | RecoveryOp::TightenBySingletonRow(_)
                | RecoveryOp::TightenByRow(_)
                | RecoveryOp::ParallelRows(_) => {}
            }
        }
        if !primal.as_slice().iter().all(|v| v.is_finite()) {
            return Err(Error::NumericalFailure {
                stage: Stage::Presolve,
            });
        }
        Ok(())
    }
}
