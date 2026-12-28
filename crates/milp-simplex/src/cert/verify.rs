//! Exact 384-bit verification helpers backing [`super::ExactResiduals`],
//! [`super::OptimalityCertificate`], [`super::FarkasCertificate`], and
//! [`super::UnboundedRayCertificate`].

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_exact::value::Value;

#[cfg(feature = "bigint")]
use super::bigint;
use super::value::{CertValue, lift_pairs, narrow_pairs, narrow_vec};
use super::{ExactResiduals, exact_objective, exact_primal_activity, exact_reduced_cost};
use crate::engine::bound::WorkingView;
use crate::error::{CertFailure, Error};
use crate::slot::{LpCol, LpRow};

/// Exact 384-bit verification context bound to an active [`WorkingView`].
#[derive(Clone, Copy)]
pub(super) struct ExactView<'a>(pub(super) WorkingView<'a>);

impl ExactView<'_> {
    pub(super) fn residuals_exact(
        self,
        primal: &IndexVec<LpCol, CertValue>,
        dual: &IndexVec<LpRow, CertValue>,
    ) -> Result<ExactResiduals, Error> {
        if let (Some(p_small), Some(d_small)) = (narrow_vec(primal)?, narrow_vec(dual)?) {
            match self.residuals_value(&p_small, &d_small) {
                Ok(res) => return Ok(res),
                Err(Error::ExactOverflow) => {}
                Err(err) => return Err(err),
            }
        }
        #[cfg(feature = "bigint")]
        {
            bigint::exact_residuals_view(self.0, primal, dual)
        }
        #[cfg(not(feature = "bigint"))]
        {
            Err(Error::ExactOverflow)
        }
    }

    pub(super) fn objective_exact(
        self,
        primal: &IndexVec<LpCol, CertValue>,
    ) -> Result<CertValue, Error> {
        let model = self.0.model();
        if let Some(p_small) = narrow_vec(primal)? {
            match exact_objective(model, &p_small) {
                Ok(obj) => return Ok(CertValue::Small(obj)),
                Err(Error::ExactOverflow) => {}
                Err(err) => return Err(err),
            }
        }
        #[cfg(feature = "bigint")]
        {
            bigint::exact_objective(model, primal).map(CertValue::from_rational)
        }
        #[cfg(not(feature = "bigint"))]
        {
            Err(Error::ExactOverflow)
        }
    }

    pub(super) fn residuals_value(
        self,
        primal: &IndexVec<LpCol, Value>,
        dual: &IndexVec<LpRow, Value>,
    ) -> Result<ExactResiduals, Error> {
        let model = self.0.model();
        if primal.len() != model.var_count() || dual.len() != model.row_count() {
            return Err(Error::DimensionMismatch);
        }

        let mut max_primal_violation = Value::ZERO;
        for (col, x) in primal.iter() {
            let interval = self.0.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let violation = Self::interval_violation(x, &interval)?;
            if violation > max_primal_violation {
                max_primal_violation = violation;
            }
        }
        for row in model.row_bounds().keys() {
            let interval = self.0.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            let activity = exact_primal_activity(model, primal, row)?;
            let violation = Self::interval_violation(&activity, &interval)?;
            if violation > max_primal_violation {
                max_primal_violation = violation;
            }
        }

        let mut max_dual_violation = Value::ZERO;
        let offset_min = model.min_obj_offset().ok_or(Error::InvalidCoefficient)?;
        let mut dual_obj_min = Value::from_i64(offset_min);

        for (row, y) in dual.iter() {
            let interval = self.0.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            if let Some(term) = Self::dual_interval_term(y, &interval)? {
                dual_obj_min = dual_obj_min
                    .checked_add(&term)
                    .ok_or(Error::ExactOverflow)?;
            } else {
                let viol = y.checked_abs().ok_or(Error::ExactOverflow)?;
                if viol > max_dual_violation {
                    max_dual_violation = viol;
                }
            }
        }

        for col in model.bounds().keys() {
            let interval = self.0.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let rc = exact_reduced_cost(model, dual, col)?;
            if let Some(term) = Self::dual_interval_term(&rc, &interval)? {
                dual_obj_min = dual_obj_min
                    .checked_add(&term)
                    .ok_or(Error::ExactOverflow)?;
            } else {
                let viol = rc.checked_abs().ok_or(Error::ExactOverflow)?;
                if viol > max_dual_violation {
                    max_dual_violation = viol;
                }
            }
        }

        let primal_obj = exact_objective(model, primal)?;
        let primal_obj_min = match model.sense() {
            ObjSense::Minimize => primal_obj,
            ObjSense::Maximize => primal_obj.checked_neg().ok_or(Error::ExactOverflow)?,
        };
        let duality_gap = primal_obj_min
            .checked_sub(&dual_obj_min)
            .ok_or(Error::ExactOverflow)?;

        Ok(ExactResiduals {
            max_primal_violation: CertValue::Small(max_primal_violation),
            max_dual_violation: CertValue::Small(max_dual_violation),
            duality_gap: CertValue::Small(duality_gap),
        })
    }

    pub(super) fn check_farkas_exact(
        self,
        multipliers: &[(LpRow, CertValue)],
    ) -> Result<(Vec<(LpRow, CertValue)>, CertValue), Error> {
        if let Some(small) = narrow_pairs(multipliers) {
            match self.check_farkas_value(&small) {
                Ok((canon, margin)) => {
                    return Ok((lift_pairs(&canon), CertValue::Small(margin)));
                }
                Err(Error::ExactOverflow) => {}
                Err(err) => return Err(err),
            }
        }
        #[cfg(feature = "bigint")]
        {
            bigint::check_farkas_view(self.0, multipliers)
        }
        #[cfg(not(feature = "bigint"))]
        {
            Err(Error::ExactOverflow)
        }
    }

    fn check_farkas_value(
        self,
        multipliers: &[(LpRow, Value)],
    ) -> Result<(Vec<(LpRow, Value)>, Value), Error> {
        let model = self.0.model();
        let mut row_map: BTreeMap<LpRow, Value> = BTreeMap::new();
        for &(row, value) in multipliers {
            if row.index() >= model.row_count() {
                return Err(Error::DimensionMismatch);
            }
            if row_map.insert(row, value).is_some() {
                return Err(Error::DuplicateEntry);
            }
        }

        let mut margin = Value::ZERO;
        let mut canonical: Vec<(LpRow, Value)> = Vec::new();
        let mut neg_at_y: BTreeMap<LpCol, Value> = BTreeMap::new();

        for (row, y) in row_map {
            if y.is_zero() {
                continue;
            }
            let interval = self.0.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            let term =
                Self::dual_interval_term(&y, &interval)?.ok_or(Error::InvalidCertificate {
                    reason: CertFailure::FarkasRowSign,
                })?;
            margin = margin.checked_add(&term).ok_or(Error::ExactOverflow)?;
            canonical.push((row, y));

            let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if coeff == 0 {
                    continue;
                }
                let contrib = Value::from_i64(coeff)
                    .checked_mul(&y)
                    .ok_or(Error::ExactOverflow)?
                    .checked_neg()
                    .ok_or(Error::ExactOverflow)?;
                let entry = neg_at_y.entry(col).or_insert(Value::ZERO);
                *entry = entry.checked_add(&contrib).ok_or(Error::ExactOverflow)?;
            }
        }

        for (col, r_j) in neg_at_y {
            if r_j.is_zero() {
                continue;
            }
            let interval = self.0.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let term =
                Self::dual_interval_term(&r_j, &interval)?.ok_or(Error::InvalidCertificate {
                    reason: CertFailure::FarkasVarSign,
                })?;
            margin = margin.checked_add(&term).ok_or(Error::ExactOverflow)?;
        }

        if margin <= Value::ZERO {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::FarkasNonpositiveMargin,
            });
        }
        Ok((canonical, margin))
    }

    pub(super) fn check_unbounded_exact(
        self,
        base_primal: &IndexVec<LpCol, CertValue>,
        direction: &[(LpCol, CertValue)],
    ) -> Result<(Vec<(LpCol, CertValue)>, CertValue), Error> {
        if let (Some(base_small), Some(dir_small)) =
            (narrow_vec(base_primal)?, narrow_pairs(direction))
        {
            match self.check_unbounded_value(&base_small, &dir_small) {
                Ok((canon, rate)) => return Ok((lift_pairs(&canon), CertValue::Small(rate))),
                Err(Error::ExactOverflow) => {}
                Err(err) => return Err(err),
            }
        }
        #[cfg(feature = "bigint")]
        {
            bigint::check_unbounded_view(self.0, base_primal, direction)
        }
        #[cfg(not(feature = "bigint"))]
        {
            Err(Error::ExactOverflow)
        }
    }

    fn check_unbounded_value(
        self,
        base_primal: &IndexVec<LpCol, Value>,
        direction: &[(LpCol, Value)],
    ) -> Result<(Vec<(LpCol, Value)>, Value), Error> {
        let model = self.0.model();
        if base_primal.len() != model.var_count() {
            return Err(Error::DimensionMismatch);
        }
        for (col, x) in base_primal.iter() {
            let interval = self.0.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            if !Self::interval_violation(x, &interval)?.is_zero() {
                return Err(Error::InvalidCertificate {
                    reason: CertFailure::RayBaseVarInfeasible,
                });
            }
        }
        for row in model.row_bounds().keys() {
            let interval = self.0.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            let activity = exact_primal_activity(model, base_primal, row)?;
            if !Self::interval_violation(&activity, &interval)?.is_zero() {
                return Err(Error::InvalidCertificate {
                    reason: CertFailure::RayBaseRowInfeasible,
                });
            }
        }

        let mut dir_map: BTreeMap<LpCol, Value> = BTreeMap::new();
        for &(col, value) in direction {
            if col.index() >= model.var_count() {
                return Err(Error::DimensionMismatch);
            }
            if dir_map.insert(col, value).is_some() {
                return Err(Error::DuplicateEntry);
            }
        }

        let mut canonical: Vec<(LpCol, Value)> = Vec::new();
        let mut row_dirs: BTreeMap<LpRow, Value> = BTreeMap::new();
        let mut obj_rate = Value::ZERO;

        for (col, d) in dir_map {
            if d.is_zero() {
                continue;
            }
            let interval = self.0.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            Self::check_recession_side(&d, &interval)?;
            canonical.push((col, d));

            let raw_c = model.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
            let term = Value::from_i64(raw_c)
                .checked_mul(&d)
                .ok_or(Error::ExactOverflow)?;
            obj_rate = obj_rate.checked_add(&term).ok_or(Error::ExactOverflow)?;

            let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                if coeff == 0 {
                    continue;
                }
                let contrib = Value::from_i64(coeff)
                    .checked_mul(&d)
                    .ok_or(Error::ExactOverflow)?;
                let entry = row_dirs.entry(row).or_insert(Value::ZERO);
                *entry = entry.checked_add(&contrib).ok_or(Error::ExactOverflow)?;
            }
        }

        if canonical.is_empty() {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::RayZeroDirection,
            });
        }

        for (row, ad) in row_dirs {
            if ad.is_zero() {
                continue;
            }
            let interval = self.0.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            Self::check_recession_side(&ad, &interval)?;
        }

        let is_improving = match model.sense() {
            ObjSense::Minimize => obj_rate < Value::ZERO,
            ObjSense::Maximize => obj_rate > Value::ZERO,
        };
        if !is_improving {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::RayNotImproving,
            });
        }

        Ok((canonical, obj_rate))
    }

    fn check_recession_side(dir: &Value, interval: &Interval<i64>) -> Result<(), Error> {
        if dir > &Value::ZERO && interval.upper().is_finite() {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::RayBlockedUpper,
            });
        }
        if dir < &Value::ZERO && interval.lower().is_finite() {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::RayBlockedLower,
            });
        }
        Ok(())
    }

    fn interval_violation(value: &Value, interval: &Interval<i64>) -> Result<Value, Error> {
        if let Endpoint::Finite(lo) = *interval.lower() {
            let lo_val = Value::from_i64(lo);
            if value < &lo_val {
                return lo_val.checked_sub(value).ok_or(Error::ExactOverflow);
            }
        }
        if let Endpoint::Finite(hi) = *interval.upper() {
            let hi_val = Value::from_i64(hi);
            if value > &hi_val {
                return value.checked_sub(&hi_val).ok_or(Error::ExactOverflow);
            }
        }
        Ok(Value::ZERO)
    }

    fn dual_interval_term(coef: &Value, interval: &Interval<i64>) -> Result<Option<Value>, Error> {
        match coef.cmp(&Value::ZERO) {
            Ordering::Equal => Ok(Some(Value::ZERO)),
            Ordering::Greater => match *interval.lower() {
                Endpoint::Finite(lo) => Ok(Some(
                    coef.checked_mul(&Value::from_i64(lo))
                        .ok_or(Error::ExactOverflow)?,
                )),
                Endpoint::Unbounded => Ok(None),
            },
            Ordering::Less => match *interval.upper() {
                Endpoint::Finite(hi) => Ok(Some(
                    coef.checked_mul(&Value::from_i64(hi))
                        .ok_or(Error::ExactOverflow)?,
                )),
                Endpoint::Unbounded => Ok(None),
            },
        }
    }
}
