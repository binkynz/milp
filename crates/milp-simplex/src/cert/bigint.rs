//! Arbitrary-precision exact [`Rational`] certificate verification used seamlessly
//! whenever 384-bit [`milp_exact::value::Value`] arithmetic overflows.

use std::collections::BTreeMap;

use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_exact::Rational;

use super::{CertValue, ExactResiduals};
use crate::engine::bound::WorkingView;
use crate::error::{CertFailure, Error};
use crate::model::Model;
use crate::slot::{LpCol, LpRow};

pub(super) fn exact_objective(
    model: &Model,
    primal: &IndexVec<LpCol, CertValue>,
) -> Result<Rational, Error> {
    if primal.len() != model.var_count() {
        return Err(Error::DimensionMismatch);
    }
    let mut acc = Rational::from(model.obj_offset());
    for (col, x) in primal.iter() {
        let coeff = model.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
        if coeff == 0 || x.is_zero() {
            continue;
        }
        acc += Rational::from(coeff) * x.to_rational();
    }
    Ok(acc)
}

pub(super) fn exact_primal_activity(
    model: &Model,
    primal: &IndexVec<LpCol, CertValue>,
    row: LpRow,
) -> Result<Rational, Error> {
    let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
    let mut acc = Rational::ZERO;
    for (&col, &coeff) in cols.iter().zip(coeffs) {
        if coeff == 0 {
            continue;
        }
        let x = primal.get(col).ok_or(Error::DimensionMismatch)?;
        if x.is_zero() {
            continue;
        }
        acc += Rational::from(coeff) * x.to_rational();
    }
    Ok(acc)
}

pub(super) fn exact_reduced_cost(
    model: &Model,
    dual: &IndexVec<LpRow, CertValue>,
    col: LpCol,
) -> Result<Rational, Error> {
    let min_cost = model.min_obj_coeff(col).ok_or(Error::InvalidCoefficient)?;
    let mut acc = Rational::from(min_cost);
    let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
    for (&row, &coeff) in rows.iter().zip(coeffs) {
        if coeff == 0 {
            continue;
        }
        let y = dual.get(row).ok_or(Error::DimensionMismatch)?;
        if y.is_zero() {
            continue;
        }
        acc -= Rational::from(coeff) * y.to_rational();
    }
    Ok(acc)
}

pub(super) fn exact_residuals_view(
    view: WorkingView<'_>,
    primal: &IndexVec<LpCol, CertValue>,
    dual: &IndexVec<LpRow, CertValue>,
) -> Result<ExactResiduals, Error> {
    let model = view.model();
    if primal.len() != model.var_count() || dual.len() != model.row_count() {
        return Err(Error::DimensionMismatch);
    }

    let bigint_view = BigintView(view);
    let mut max_primal_violation = Rational::ZERO;
    for (col, x) in primal.iter() {
        let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let violation = bigint_view.interval_violation(&x.to_rational(), &interval);
        if violation > max_primal_violation {
            max_primal_violation = violation;
        }
    }
    for row in model.row_bounds().keys() {
        let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        let activity = exact_primal_activity(model, primal, row)?;
        let violation = bigint_view.interval_violation(&activity, &interval);
        if violation > max_primal_violation {
            max_primal_violation = violation;
        }
    }

    let mut max_dual_violation = Rational::ZERO;
    let offset_min = model.min_obj_offset().ok_or(Error::InvalidCoefficient)?;
    let mut dual_obj_min = Rational::from(offset_min);

    for (row, y) in dual.iter() {
        let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        let yr = y.to_rational();
        if let Some(term) = bigint_view.dual_interval_term(&yr, &interval) {
            dual_obj_min += term;
        } else {
            let viol = yr.abs();
            if viol > max_dual_violation {
                max_dual_violation = viol;
            }
        }
    }

    for col in model.bounds().keys() {
        let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let rc = exact_reduced_cost(model, dual, col)?;
        if let Some(term) = bigint_view.dual_interval_term(&rc, &interval) {
            dual_obj_min += term;
        } else {
            let viol = rc.abs();
            if viol > max_dual_violation {
                max_dual_violation = viol;
            }
        }
    }

    let primal_obj = exact_objective(model, primal)?;
    let primal_obj_min = match model.sense() {
        ObjSense::Minimize => primal_obj,
        ObjSense::Maximize => -primal_obj,
    };
    let duality_gap = primal_obj_min - dual_obj_min;

    Ok(ExactResiduals {
        max_primal_violation: CertValue::from_rational(max_primal_violation),
        max_dual_violation: CertValue::from_rational(max_dual_violation),
        duality_gap: CertValue::from_rational(duality_gap),
    })
}

pub(super) fn check_farkas_view(
    view: WorkingView<'_>,
    multipliers: &[(LpRow, CertValue)],
) -> Result<(Vec<(LpRow, CertValue)>, CertValue), Error> {
    let model = view.model();
    let mut row_map: BTreeMap<LpRow, Rational> = BTreeMap::new();
    for (row, value) in multipliers {
        if row.index() >= model.row_count() {
            return Err(Error::DimensionMismatch);
        }
        if row_map.insert(*row, value.to_rational()).is_some() {
            return Err(Error::DuplicateEntry);
        }
    }

    let mut margin = Rational::ZERO;
    let mut canonical: Vec<(LpRow, CertValue)> = Vec::new();
    let mut neg_at_y: BTreeMap<LpCol, Rational> = BTreeMap::new();

    let bigint_view = BigintView(view);
    for (row, y) in row_map {
        if y.is_zero() {
            continue;
        }
        let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        let term =
            bigint_view
                .dual_interval_term(&y, &interval)
                .ok_or(Error::InvalidCertificate {
                    reason: CertFailure::FarkasRowSign,
                })?;
        margin += term;
        canonical.push((row, CertValue::from_rational(y.clone())));

        let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
        for (&col, &coeff) in cols.iter().zip(coeffs) {
            if coeff == 0 {
                continue;
            }
            let contrib = -(Rational::from(coeff) * &y);
            let entry = neg_at_y.entry(col).or_insert(Rational::ZERO);
            *entry += contrib;
        }
    }

    for (col, r_j) in neg_at_y {
        if r_j.is_zero() {
            continue;
        }
        let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let term =
            bigint_view
                .dual_interval_term(&r_j, &interval)
                .ok_or(Error::InvalidCertificate {
                    reason: CertFailure::FarkasVarSign,
                })?;
        margin += term;
    }

    if !margin.is_positive() {
        return Err(Error::InvalidCertificate {
            reason: CertFailure::FarkasNonpositiveMargin,
        });
    }
    Ok((canonical, CertValue::from_rational(margin)))
}

pub(super) fn check_unbounded_view(
    view: WorkingView<'_>,
    base_primal: &IndexVec<LpCol, CertValue>,
    direction: &[(LpCol, CertValue)],
) -> Result<(Vec<(LpCol, CertValue)>, CertValue), Error> {
    let model = view.model();
    if base_primal.len() != model.var_count() {
        return Err(Error::DimensionMismatch);
    }
    let bigint_view = BigintView(view);
    for (col, x) in base_primal.iter() {
        let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        if !bigint_view
            .interval_violation(&x.to_rational(), &interval)
            .is_zero()
        {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::RayBaseVarInfeasible,
            });
        }
    }
    for row in model.row_bounds().keys() {
        let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        let activity = exact_primal_activity(model, base_primal, row)?;
        if !bigint_view
            .interval_violation(&activity, &interval)
            .is_zero()
        {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::RayBaseRowInfeasible,
            });
        }
    }

    let mut dir_map: BTreeMap<LpCol, Rational> = BTreeMap::new();
    for (col, value) in direction {
        if col.index() >= model.var_count() {
            return Err(Error::DimensionMismatch);
        }
        if dir_map.insert(*col, value.to_rational()).is_some() {
            return Err(Error::DuplicateEntry);
        }
    }

    let mut canonical: Vec<(LpCol, CertValue)> = Vec::new();
    let mut row_dirs: BTreeMap<LpRow, Rational> = BTreeMap::new();
    let mut obj_rate = Rational::ZERO;

    for (col, d) in dir_map {
        if d.is_zero() {
            continue;
        }
        let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        bigint_view.check_recession_side(&d, &interval)?;
        canonical.push((col, CertValue::from_rational(d.clone())));

        let raw_c = model.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
        obj_rate += Rational::from(raw_c) * &d;

        let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if coeff == 0 {
                continue;
            }
            let contrib = Rational::from(coeff) * &d;
            let entry = row_dirs.entry(row).or_insert(Rational::ZERO);
            *entry += contrib;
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
        let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        bigint_view.check_recession_side(&ad, &interval)?;
    }

    let is_improving = match model.sense() {
        ObjSense::Minimize => obj_rate.is_negative(),
        ObjSense::Maximize => obj_rate.is_positive(),
    };
    if !is_improving {
        return Err(Error::InvalidCertificate {
            reason: CertFailure::RayNotImproving,
        });
    }

    Ok((canonical, CertValue::from_rational(obj_rate)))
}

#[derive(Clone, Copy)]
struct BigintView<'a>(WorkingView<'a>);

impl BigintView<'_> {
    fn check_recession_side(self, dir: &Rational, interval: &Interval<i64>) -> Result<(), Error> {
        let _ = self.0;
        if dir.is_positive() && interval.upper().is_finite() {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::RayBlockedUpper,
            });
        }
        if dir.is_negative() && interval.lower().is_finite() {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::RayBlockedLower,
            });
        }
        Ok(())
    }

    fn interval_violation(self, value: &Rational, interval: &Interval<i64>) -> Rational {
        let _ = self.0;
        if let Endpoint::Finite(lo) = *interval.lower() {
            let lo_r = Rational::from(lo);
            if value < &lo_r {
                return lo_r - value;
            }
        }
        if let Endpoint::Finite(hi) = *interval.upper() {
            let hi_r = Rational::from(hi);
            if value > &hi_r {
                return value - hi_r;
            }
        }
        Rational::ZERO
    }

    fn dual_interval_term(self, coef: &Rational, interval: &Interval<i64>) -> Option<Rational> {
        let _ = self.0;
        if coef.is_zero() {
            return Some(Rational::ZERO);
        }
        if coef.is_positive() {
            return interval
                .lower()
                .finite()
                .map(|lo| coef * Rational::from(lo));
        }
        interval
            .upper()
            .finite()
            .map(|hi| coef * Rational::from(hi))
    }
}
