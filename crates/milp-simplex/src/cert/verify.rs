//! Generic exact LP residual, optimality, Farkas, and unbounded-ray verifiers over [`CertScalar`].

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Interval, ObjSense};
use milp_core::index::{BitSet, IndexVec, TableKind};

use super::{self as value, CertScalar, CertValue, ExactResiduals};
use crate::error::{CertError, Error};
use crate::lp::WorkingView;

/// Exact certificate residual, objective, Farkas, and unbounded-ray verifier over a
/// [`WorkingView`].
#[derive(Clone, Copy)]
pub(super) struct Verifier<'a>(WorkingView<'a>);

impl<'a> Verifier<'a> {
    #[must_use]
    pub(super) const fn new(view: WorkingView<'a>) -> Self {
        Self(view)
    }

    /// Evaluates the exact objective value in the model's original sense.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidModel`], or [`Error::ExactOverflow`].
    pub(super) fn objective(self, primal: &IndexVec<LpCol, CertValue>) -> Result<CertValue, Error> {
        value::escalate(
            || Ok(value::narrow_vec(primal)?.map(|p| self.eval_objective(&p))),
            #[cfg(feature = "bigint")]
            || self.eval_objective(&value::lift_vec(primal)?),
        )
    }

    /// Computes exact residuals against `self.0`, attempting 384-bit
    /// [`milp_exact::value::Value`] first and escalating to [`milp_exact::Rational`] strictly on
    /// overflow under `feature = "bigint"`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidModel`], or [`Error::ExactOverflow`].
    pub(super) fn residuals(
        self,
        primal: &IndexVec<LpCol, CertValue>,
        dual: &IndexVec<LpRow, CertValue>,
    ) -> Result<ExactResiduals, Error> {
        value::escalate(
            || {
                Ok(
                    match (value::narrow_vec(primal)?, value::narrow_vec(dual)?) {
                        (Some(p), Some(d)) => Some(self.optimality(&p, &d)),
                        _ => None,
                    },
                )
            },
            #[cfg(feature = "bigint")]
            || self.optimality(&value::lift_vec(primal)?, &value::lift_vec(dual)?),
        )
    }

    /// Verifies sparse `dual_ray` as an exact Farkas infeasibility proof.
    pub(super) fn verify_farkas(self, dual_ray: &[(LpRow, CertValue)]) -> Result<CertValue, Error> {
        value::escalate(
            || Ok(value::narrow_pairs(dual_ray).map(|s| self.farkas(&s))),
            #[cfg(feature = "bigint")]
            || self.farkas(&value::lift_pairs(dual_ray)),
        )
    }

    /// Verifies `(base_point, ray)` as an exact unboundedness proof.
    pub(super) fn verify_unbounded(
        self,
        base_point: &IndexVec<LpCol, CertValue>,
        ray: &[(LpCol, CertValue)],
    ) -> Result<CertValue, Error> {
        value::escalate(
            || {
                Ok(
                    match (value::narrow_vec(base_point)?, value::narrow_pairs(ray)) {
                        (Some(b), Some(r)) => Some(self.unbounded(&b, &r)),
                        _ => None,
                    },
                )
            },
            #[cfg(feature = "bigint")]
            || self.unbounded(&value::lift_vec(base_point)?, &value::lift_pairs(ray)),
        )
    }
    fn primal_activity<S: CertScalar>(
        self,
        primal: &IndexVec<LpCol, S>,
        row: LpRow,
    ) -> Result<S, Error> {
        let (cols, coeffs) = self.0.row_entries(row).ok_or(Error::DimensionMismatch)?;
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

    fn reduced_cost<S: CertScalar>(
        self,
        dual: &IndexVec<LpRow, S>,
        col: LpCol,
    ) -> Result<S, Error> {
        let mut acc = S::from_i64(
            self.0
                .min_var_obj(col)
                .ok_or(Error::DimensionMismatch)?
                .get(),
        );
        let (rows, coeffs) = self.0.col_entries(col).ok_or(Error::DimensionMismatch)?;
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

    fn min_objective<S: CertScalar>(self, primal: &IndexVec<LpCol, S>) -> Result<S, Error> {
        if primal.len() != self.0.model().var_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut acc = S::from_i64(self.0.min_obj_offset().get());
        for (col, x) in primal.iter() {
            let coeff = self.0.min_var_obj(col).ok_or(Error::DimensionMismatch)?;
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

    fn eval_objective<S: CertScalar>(
        self,
        primal: &IndexVec<LpCol, S>,
    ) -> Result<CertValue, Error> {
        let min_obj = self.min_objective(primal)?;
        Ok(orient_sense(self.0.sense(), &min_obj)?.to_cert_value())
    }

    fn optimality<S: CertScalar>(
        self,
        primal: &IndexVec<LpCol, S>,
        dual: &IndexVec<LpRow, S>,
    ) -> Result<ExactResiduals, Error> {
        let model = self.0.model();
        if primal.len() != model.var_count() || dual.len() != model.row_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut max_primal = S::zero();
        for (col, x) in primal.iter() {
            let viol =
                interval_violation(x, &self.0.var_bounds(col).ok_or(Error::DimensionMismatch)?)?;
            if viol > max_primal {
                max_primal = viol;
            }
        }
        for row in model.all_row_bounds().keys() {
            let activity = self.primal_activity(primal, row)?;
            let viol = interval_violation(
                &activity,
                &self.0.row_bounds(row).ok_or(Error::DimensionMismatch)?,
            )?;
            if viol > max_primal {
                max_primal = viol;
            }
        }
        let mut max_dual = S::zero();
        let mut dual_obj_min = S::from_i64(self.0.min_obj_offset().get());
        for (row, y) in dual.iter() {
            accumulate_dual_term(
                y,
                &self.0.row_bounds(row).ok_or(Error::DimensionMismatch)?,
                &mut dual_obj_min,
                &mut max_dual,
            )?;
        }
        for col in model.all_var_bounds().keys() {
            let rc = self.reduced_cost(dual, col)?;
            accumulate_dual_term(
                &rc,
                &self.0.var_bounds(col).ok_or(Error::DimensionMismatch)?,
                &mut dual_obj_min,
                &mut max_dual,
            )?;
        }
        let duality_gap = self
            .min_objective(primal)?
            .checked_sub(&dual_obj_min)
            .ok_or(Error::ExactOverflow)?;
        Ok(ExactResiduals {
            max_primal_violation: max_primal.to_cert_value(),
            max_dual_violation: max_dual.to_cert_value(),
            duality_gap: duality_gap.to_cert_value(),
        })
    }

    fn farkas<S: CertScalar>(self, dual_ray: &[(LpRow, S)]) -> Result<CertValue, Error> {
        let model = self.0.model();
        let row_u32 = TableKind::Rows.check_u32(model.row_count())?;
        let col_u32 = TableKind::Columns.check_u32(model.var_count())?;
        let mut margin = S::zero();
        let mut seen: BitSet<LpRow> = BitSet::new(row_u32);
        let mut neg_aty = IndexVec::try_constant(model.var_count(), S::zero())?;
        let mut touched_seen: BitSet<LpCol> = BitSet::new(col_u32);
        let mut touched_cols = Vec::new();
        for (row, y) in dual_ray {
            if row.index() >= model.row_count() {
                return Err(Error::DimensionMismatch);
            }
            if !seen.insert(*row) {
                return Err(Error::InvalidCertificate(CertError::DuplicateRow));
            }
            if y.is_zero() {
                continue;
            }
            let term =
                dual_interval_term(y, &self.0.row_bounds(*row).ok_or(Error::DimensionMismatch)?)?
                    .ok_or(Error::InvalidCertificate(CertError::MissingRowBound))?;
            margin = margin.checked_add(&term).ok_or(Error::ExactOverflow)?;
            let (cols, coeffs) = self.0.row_entries(*row).ok_or(Error::DimensionMismatch)?;
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if coeff.is_zero() {
                    continue;
                }
                let delta = S::from_i64(coeff.get())
                    .checked_mul(y)
                    .ok_or(Error::ExactOverflow)?;
                if touched_seen.insert(col) {
                    touched_cols.push(col);
                }
                let entry = neg_aty.get_mut(col).ok_or(Error::DimensionMismatch)?;
                *entry = entry.checked_sub(&delta).ok_or(Error::ExactOverflow)?;
            }
        }
        for col in touched_cols {
            let r = neg_aty.get(col).ok_or(Error::DimensionMismatch)?;
            if r.is_zero() {
                continue;
            }
            let term =
                dual_interval_term(r, &self.0.var_bounds(col).ok_or(Error::DimensionMismatch)?)?
                    .ok_or(Error::InvalidCertificate(CertError::MissingColBound))?;
            margin = margin.checked_add(&term).ok_or(Error::ExactOverflow)?;
        }
        if !margin.is_positive() {
            return Err(Error::InvalidCertificate(
                CertError::NonPositiveFarkasMargin,
            ));
        }
        Ok(margin.to_cert_value())
    }

    fn unbounded<S: CertScalar>(
        self,
        base_point: &IndexVec<LpCol, S>,
        ray: &[(LpCol, S)],
    ) -> Result<CertValue, Error> {
        let model = self.0.model();
        if base_point.len() != model.var_count() {
            return Err(Error::DimensionMismatch);
        }
        for (col, x) in base_point.iter() {
            if !interval_violation(x, &self.0.var_bounds(col).ok_or(Error::DimensionMismatch)?)?
                .is_zero()
            {
                return Err(Error::InvalidCertificate(CertError::BasePointVarBound));
            }
        }
        for row in model.all_row_bounds().keys() {
            let activity = self.primal_activity(base_point, row)?;
            if !interval_violation(
                &activity,
                &self.0.row_bounds(row).ok_or(Error::DimensionMismatch)?,
            )?
            .is_zero()
            {
                return Err(Error::InvalidCertificate(CertError::BasePointRowBound));
            }
        }
        let col_u32 = TableKind::Columns.check_u32(model.var_count())?;
        let row_u32 = TableKind::Rows.check_u32(model.row_count())?;
        let mut seen: BitSet<LpCol> = BitSet::new(col_u32);
        let mut row_dirs = IndexVec::try_constant(model.row_count(), S::zero())?;
        let mut touched_seen: BitSet<LpRow> = BitSet::new(row_u32);
        let mut touched_rows = Vec::new();
        let mut min_rate = S::zero();
        let mut has_nonzero = false;
        for (col, d) in ray {
            if col.index() >= model.var_count() {
                return Err(Error::DimensionMismatch);
            }
            if !seen.insert(*col) {
                return Err(Error::InvalidCertificate(CertError::DuplicateCol));
            }
            if d.is_zero() {
                continue;
            }
            has_nonzero = true;
            if violates_ray_bound(d, &self.0.var_bounds(*col).ok_or(Error::DimensionMismatch)?) {
                return Err(Error::InvalidCertificate(CertError::RayCrossesColBound));
            }
            let c_min = self.0.min_var_obj(*col).ok_or(Error::DimensionMismatch)?;
            if !c_min.is_zero() {
                let term = S::from_i64(c_min.get())
                    .checked_mul(d)
                    .ok_or(Error::ExactOverflow)?;
                min_rate = min_rate.checked_add(&term).ok_or(Error::ExactOverflow)?;
            }
            let (rows, coeffs) = self.0.col_entries(*col).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                if coeff.is_zero() {
                    continue;
                }
                let delta = S::from_i64(coeff.get())
                    .checked_mul(d)
                    .ok_or(Error::ExactOverflow)?;
                if touched_seen.insert(row) {
                    touched_rows.push(row);
                }
                let entry = row_dirs.get_mut(row).ok_or(Error::DimensionMismatch)?;
                *entry = entry.checked_add(&delta).ok_or(Error::ExactOverflow)?;
            }
        }
        if !has_nonzero {
            return Err(Error::InvalidCertificate(CertError::ZeroRay));
        }
        for row in touched_rows {
            let dir = row_dirs.get(row).ok_or(Error::DimensionMismatch)?;
            if !dir.is_zero()
                && violates_ray_bound(
                    dir,
                    &self.0.row_bounds(row).ok_or(Error::DimensionMismatch)?,
                )
            {
                return Err(Error::InvalidCertificate(CertError::RayCrossesRowBound));
            }
        }
        if !min_rate.is_negative() {
            return Err(Error::InvalidCertificate(CertError::NonImprovingRay));
        }
        Ok(orient_sense(self.0.sense(), &min_rate)?.to_cert_value())
    }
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

fn orient_sense<S: CertScalar>(sense: ObjSense, min_value: &S) -> Result<S, Error> {
    match sense {
        ObjSense::Minimize => Ok(min_value.clone()),
        ObjSense::Maximize => min_value.checked_neg().ok_or(Error::ExactOverflow),
    }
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

fn violates_ray_bound<S: CertScalar>(dir: &S, iv: &Interval<Coeff>) -> bool {
    (dir.is_positive() && iv.upper().is_finite()) || (dir.is_negative() && iv.lower().is_finite())
}
