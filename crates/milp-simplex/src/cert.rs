//! Exact residual verification and certificates over 384-bit [`Value`] rationals.
//!
//! Every certificate type verifies its proof completely in exact arithmetic during
//! construction, using the model's exact `i64` coefficients and bounds:
//!
//! - [`OptimalityCertificate`]: exact primal feasibility, bound-aware dual feasibility,
//!   and zero duality gap (`c^T x == d(y)`).
//! - [`FarkasCertificate`]: exact dual ray `y` with `r = -A^T y` proving a strictly
//!   positive contradiction margin `0 >= margin > 0`.
//! - [`UnboundedRayCertificate`]: exact feasible base point plus recession direction
//!   `d` satisfying all unboundedness conditions and strictly improving objective rate.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_exact::value::Value;
use milp_exact::wide::Wide;

use crate::error::Error;
use crate::model::Model;
use crate::slot::{Row, Var};
use crate::state::{min_obj_coeff, min_obj_offset};

fn exact_err() -> Error {
    Error::NumericalFailure {
        stage: "exact_arithmetic",
    }
}

/// Converts a finite IEEE-754 `f64` to its exact dyadic rational [`Value`].
///
/// Returns `None` for non-finite inputs or exponents/mantissas exceeding 384-bit [`Wide`].
#[must_use]
pub fn dyadic_from_f64(value: f64) -> Option<Value> {
    if !value.is_finite() {
        return None;
    }
    let bits = value.to_bits();
    let is_negative = (bits >> 63) != 0;
    let exp_bits = (bits >> 52) & 0x7ff;
    let frac = bits & ((1_u64 << 52) - 1);
    if exp_bits == 0 && frac == 0 {
        return Some(Value::ZERO);
    }

    let (mut sig, mut exp) = if exp_bits == 0 {
        (frac, -1022_i32 - 52)
    } else {
        let unbiased = i32::try_from(exp_bits).ok()?.checked_sub(1023)?;
        ((1_u64 << 52) | frac, unbiased.checked_sub(52)?)
    };

    let trailing = sig.trailing_zeros();
    sig >>= trailing;
    let trailing_i32 = i32::try_from(trailing).ok()?;
    exp = exp.checked_add(trailing_i32)?;

    let mut num = Wide::from_i128(i128::from(sig));
    if is_negative {
        num = num.checked_neg()?;
    }

    if exp >= 0 {
        let shift = u32::try_from(exp).ok()?;
        let scaled = num.shl(shift)?;
        Some(Value::from_integer(scaled))
    } else {
        let shift = u32::try_from(exp.checked_neg()?).ok()?;
        let den = Wide::ONE.shl(shift)?;
        Value::new(num, den)
    }
}

/// Exact primal, dual, and duality-gap residual summary for a `(primal, dual)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactResiduals {
    /// Maximum exact bound violation across all variables and rows (`>= 0`).
    pub max_primal_violation: Value,
    /// Maximum exact sign violation across dual multipliers and reduced costs (`>= 0`).
    pub max_dual_violation: Value,
    /// Exact minimization-sense gap `primal_obj_min - dual_obj_min`.
    pub duality_gap: Value,
}

impl ExactResiduals {
    /// Returns `true` when every variable and row bound holds exactly.
    #[must_use]
    pub fn is_primal_feasible(&self) -> bool {
        self.max_primal_violation.is_zero()
    }

    /// Returns `true` when every dual sign condition holds exactly.
    #[must_use]
    pub fn is_dual_feasible(&self) -> bool {
        self.max_dual_violation.is_zero()
    }

    /// Returns `true` when primal/dual feasibility and zero duality gap all hold exactly.
    #[must_use]
    pub fn is_optimal(&self) -> bool {
        self.is_primal_feasible() && self.is_dual_feasible() && self.duality_gap.is_zero()
    }
}

/// Exact primal row activity `sum_j A[row, j] * x[j]`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on invalid `row` or vector length, or
/// [`Error::NumericalFailure`] on 384-bit arithmetic overflow.
pub fn exact_primal_activity(
    model: &Model,
    primal: &IndexVec<Var, Value>,
    row: Row,
) -> Result<Value, Error> {
    if primal.len() != model.var_count() {
        return Err(Error::DimensionMismatch);
    }
    let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
    let mut acc = Value::ZERO;
    for (&var, &coeff) in vars.iter().zip(coeffs) {
        if coeff == 0 {
            continue;
        }
        let x = primal.get(var).ok_or(Error::DimensionMismatch)?;
        let term = Value::from_i64(coeff)
            .checked_mul(x)
            .ok_or_else(exact_err)?;
        acc = acc.checked_add(&term).ok_or_else(exact_err)?;
    }
    Ok(acc)
}

/// Exact minimization-sense reduced cost `c_min[var] - sum_i A[i, var] * y[i]`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on invalid `var` or vector length, or
/// [`Error::NumericalFailure`] on 384-bit arithmetic overflow.
pub fn exact_reduced_cost(
    model: &Model,
    dual: &IndexVec<Row, Value>,
    var: Var,
) -> Result<Value, Error> {
    if dual.len() != model.row_count() {
        return Err(Error::DimensionMismatch);
    }
    let c_min = min_obj_coeff(model, var).ok_or(Error::DimensionMismatch)?;
    let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
    let mut acc = Value::from_i64(c_min);
    for (&row, &coeff) in rows.iter().zip(coeffs) {
        if coeff == 0 {
            continue;
        }
        let y = dual.get(row).ok_or(Error::DimensionMismatch)?;
        let term = Value::from_i64(coeff)
            .checked_mul(y)
            .ok_or_else(exact_err)?;
        acc = acc.checked_sub(&term).ok_or_else(exact_err)?;
    }
    Ok(acc)
}

/// Exact objective value `obj_offset + sum_j c[j] * x[j]` in the model's original sense.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on length mismatch, or
/// [`Error::NumericalFailure`] on 384-bit overflow.
pub fn exact_objective(model: &Model, primal: &IndexVec<Var, Value>) -> Result<Value, Error> {
    if primal.len() != model.var_count() {
        return Err(Error::DimensionMismatch);
    }
    let mut acc = Value::from_i64(model.obj_offset());
    for (var, &coeff) in model.obj().iter() {
        if coeff == 0 {
            continue;
        }
        let x = primal.get(var).ok_or(Error::DimensionMismatch)?;
        let term = Value::from_i64(coeff)
            .checked_mul(x)
            .ok_or_else(exact_err)?;
        acc = acc.checked_add(&term).ok_or_else(exact_err)?;
    }
    Ok(acc)
}

/// Computes exact primal violation, dual violation, and minimization-sense duality gap.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on length mismatch,
/// [`Error::InvalidCertificate`] when a nonzero multiplier multiplies an unbounded side, or
/// [`Error::NumericalFailure`] on 384-bit arithmetic overflow.
pub fn exact_residuals(
    model: &Model,
    primal: &IndexVec<Var, Value>,
    dual: &IndexVec<Row, Value>,
) -> Result<ExactResiduals, Error> {
    if primal.len() != model.var_count() || dual.len() != model.row_count() {
        return Err(Error::DimensionMismatch);
    }

    let mut max_primal_violation = Value::ZERO;
    for (var, x) in primal.iter() {
        let interval = model.var_bounds(var).ok_or(Error::DimensionMismatch)?;
        let violation = interval_violation(x, interval)?;
        if violation > max_primal_violation {
            max_primal_violation = violation;
        }
    }
    for (row, interval) in model.row_bounds().iter() {
        let activity = exact_primal_activity(model, primal, row)?;
        let violation = interval_violation(&activity, interval)?;
        if violation > max_primal_violation {
            max_primal_violation = violation;
        }
    }

    let mut max_dual_violation = Value::ZERO;
    let offset_min = min_obj_offset(model).ok_or(Error::InvalidCoefficient)?;
    let mut dual_obj_min = Value::from_i64(offset_min);

    for (row, y) in dual.iter() {
        let interval = model.row_bound(row).ok_or(Error::DimensionMismatch)?;
        if let Some(term) = dual_interval_term(y, interval)? {
            dual_obj_min = dual_obj_min.checked_add(&term).ok_or_else(exact_err)?;
        } else {
            let viol = y.checked_abs().ok_or_else(exact_err)?;
            if viol > max_dual_violation {
                max_dual_violation = viol;
            }
        }
    }

    for (var, interval) in model.bounds().iter() {
        let rc = exact_reduced_cost(model, dual, var)?;
        if let Some(term) = dual_interval_term(&rc, interval)? {
            dual_obj_min = dual_obj_min.checked_add(&term).ok_or_else(exact_err)?;
        } else {
            let viol = rc.checked_abs().ok_or_else(exact_err)?;
            if viol > max_dual_violation {
                max_dual_violation = viol;
            }
        }
    }

    let primal_obj = exact_objective(model, primal)?;
    let primal_obj_min = match model.sense() {
        ObjSense::Minimize => primal_obj,
        ObjSense::Maximize => primal_obj.checked_neg().ok_or_else(exact_err)?,
    };
    let duality_gap = primal_obj_min
        .checked_sub(&dual_obj_min)
        .ok_or_else(exact_err)?;

    Ok(ExactResiduals {
        max_primal_violation,
        max_dual_violation,
        duality_gap,
    })
}

/// Exact proof of global optimality for an `i64` LP model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimalityCertificate {
    primal: IndexVec<Var, Value>,
    dual: IndexVec<Row, Value>,
    objective: Value,
}

impl OptimalityCertificate {
    /// Verifies exact primal feasibility, dual feasibility, and zero duality gap.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidCertificate`], or
    /// [`Error::NumericalFailure`].
    pub fn verify(
        model: &Model,
        primal: IndexVec<Var, Value>,
        dual: IndexVec<Row, Value>,
    ) -> Result<OptimalityCertificate, Error> {
        let residuals = exact_residuals(model, &primal, &dual)?;
        if !residuals.is_primal_feasible() {
            return Err(Error::InvalidCertificate {
                reason: "primal_infeasible",
            });
        }
        if !residuals.is_dual_feasible() {
            return Err(Error::InvalidCertificate {
                reason: "dual_infeasible",
            });
        }
        if !residuals.duality_gap.is_zero() {
            return Err(Error::InvalidCertificate {
                reason: "nonzero_duality_gap",
            });
        }
        let objective = exact_objective(model, &primal)?;
        Ok(OptimalityCertificate {
            primal,
            dual,
            objective,
        })
    }

    /// Re-verifies this certificate against `model`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] or [`Error::DimensionMismatch`] if invalid.
    pub fn reverify(&self, model: &Model) -> Result<(), Error> {
        let residuals = exact_residuals(model, &self.primal, &self.dual)?;
        if !residuals.is_optimal() {
            return Err(Error::InvalidCertificate {
                reason: "optimality_mismatch",
            });
        }
        if exact_objective(model, &self.primal)? != self.objective {
            return Err(Error::InvalidCertificate {
                reason: "objective_mismatch",
            });
        }
        Ok(())
    }

    /// Returns the certified exact primal solution vector.
    #[must_use]
    pub const fn primal(&self) -> &IndexVec<Var, Value> {
        &self.primal
    }

    /// Returns the certified exact dual multiplier vector.
    #[must_use]
    pub const fn dual(&self) -> &IndexVec<Row, Value> {
        &self.dual
    }

    /// Returns the certified exact objective value in the model's original sense.
    #[must_use]
    pub const fn objective(&self) -> Value {
        self.objective
    }
}

/// Exact Farkas dual-ray proof that an `i64` LP model is infeasible.
///
/// With nonzero multipliers `y` and `r = -A^T y`, every feasible `(x, s = A x)` satisfies
/// `0 = y^T s + r^T x >= margin`. A strictly positive `margin` proves infeasibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasCertificate {
    multipliers: Vec<(Row, Value)>,
    margin: Value,
}

impl FarkasCertificate {
    /// Verifies that sparse dual multipliers `multipliers` yield a strictly positive margin.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] for invalid row keys,
    /// [`Error::DuplicateEntry`] for repeated rows,
    /// [`Error::InvalidCertificate`] if sign conditions or `margin > 0` fail, or
    /// [`Error::NumericalFailure`] on 384-bit overflow.
    pub fn verify(model: &Model, multipliers: &[(Row, Value)]) -> Result<FarkasCertificate, Error> {
        let (canonical, margin) = check_farkas(model, multipliers)?;
        Ok(FarkasCertificate {
            multipliers: canonical,
            margin,
        })
    }

    /// Re-verifies this Farkas certificate against `model`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] if verification fails.
    pub fn reverify(&self, model: &Model) -> Result<(), Error> {
        let (_, margin) = check_farkas(model, &self.multipliers)?;
        if margin != self.margin {
            return Err(Error::InvalidCertificate {
                reason: "farkas_margin_mismatch",
            });
        }
        Ok(())
    }

    /// Returns the nonzero multipliers in ascending row order.
    #[must_use]
    pub fn multipliers(&self) -> &[(Row, Value)] {
        &self.multipliers
    }

    /// Returns the strictly positive exact contradiction margin.
    #[must_use]
    pub const fn margin(&self) -> Value {
        self.margin
    }
}

fn check_farkas(
    model: &Model,
    multipliers: &[(Row, Value)],
) -> Result<(Vec<(Row, Value)>, Value), Error> {
    let mut row_map: BTreeMap<Row, Value> = BTreeMap::new();
    for &(row, value) in multipliers {
        if row.index() >= model.row_count() {
            return Err(Error::DimensionMismatch);
        }
        if row_map.insert(row, value).is_some() {
            return Err(Error::DuplicateEntry);
        }
    }

    let mut margin = Value::ZERO;
    let mut canonical: Vec<(Row, Value)> = Vec::new();
    let mut neg_at_y: BTreeMap<Var, Value> = BTreeMap::new();

    for (row, y) in row_map {
        if y.is_zero() {
            continue;
        }
        let interval = model.row_bound(row).ok_or(Error::DimensionMismatch)?;
        let term = dual_interval_term(&y, interval)?.ok_or(Error::InvalidCertificate {
            reason: "farkas_row_sign",
        })?;
        margin = margin.checked_add(&term).ok_or_else(exact_err)?;
        canonical.push((row, y));

        let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
        for (&var, &coeff) in vars.iter().zip(coeffs) {
            if coeff == 0 {
                continue;
            }
            let contrib = Value::from_i64(coeff)
                .checked_mul(&y)
                .ok_or_else(exact_err)?
                .checked_neg()
                .ok_or_else(exact_err)?;
            let entry = neg_at_y.entry(var).or_insert(Value::ZERO);
            *entry = entry.checked_add(&contrib).ok_or_else(exact_err)?;
        }
    }

    for (var, r_j) in neg_at_y {
        if r_j.is_zero() {
            continue;
        }
        let interval = model.var_bounds(var).ok_or(Error::DimensionMismatch)?;
        let term = dual_interval_term(&r_j, interval)?.ok_or(Error::InvalidCertificate {
            reason: "farkas_var_sign",
        })?;
        margin = margin.checked_add(&term).ok_or_else(exact_err)?;
    }

    if margin <= Value::ZERO {
        return Err(Error::InvalidCertificate {
            reason: "farkas_nonpositive_margin",
        });
    }
    Ok((canonical, margin))
}

/// Exact proof that an `i64` LP model is unbounded in its optimization direction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnboundedRayCertificate {
    direction: Vec<(Var, Value)>,
    obj_rate: Value,
}

impl UnboundedRayCertificate {
    /// Verifies that `base_primal` is feasible and `direction` is an improving recession ray.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::DuplicateEntry`],
    /// [`Error::InvalidCertificate`], or [`Error::NumericalFailure`].
    pub fn verify(
        model: &Model,
        base_primal: &IndexVec<Var, Value>,
        direction: &[(Var, Value)],
    ) -> Result<UnboundedRayCertificate, Error> {
        let (canonical, obj_rate) = check_unbounded_ray(model, base_primal, direction)?;
        Ok(UnboundedRayCertificate {
            direction: canonical,
            obj_rate,
        })
    }

    /// Re-verifies this ray certificate against `model` and `base_primal`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] if verification fails.
    pub fn reverify(&self, model: &Model, base_primal: &IndexVec<Var, Value>) -> Result<(), Error> {
        let (_, obj_rate) = check_unbounded_ray(model, base_primal, &self.direction)?;
        if obj_rate != self.obj_rate {
            return Err(Error::InvalidCertificate {
                reason: "ray_rate_mismatch",
            });
        }
        Ok(())
    }

    /// Returns the nonzero ray components in ascending variable order.
    #[must_use]
    pub fn direction(&self) -> &[(Var, Value)] {
        &self.direction
    }

    /// Returns the objective slope along the ray in the model's original sense.
    #[must_use]
    pub const fn obj_rate(&self) -> Value {
        self.obj_rate
    }
}

fn check_unbounded_ray(
    model: &Model,
    base_primal: &IndexVec<Var, Value>,
    direction: &[(Var, Value)],
) -> Result<(Vec<(Var, Value)>, Value), Error> {
    if base_primal.len() != model.var_count() {
        return Err(Error::DimensionMismatch);
    }
    for (var, x) in base_primal.iter() {
        let interval = model.var_bounds(var).ok_or(Error::DimensionMismatch)?;
        if !interval_violation(x, interval)?.is_zero() {
            return Err(Error::InvalidCertificate {
                reason: "ray_base_var_infeasible",
            });
        }
    }
    for (row, interval) in model.row_bounds().iter() {
        let activity = exact_primal_activity(model, base_primal, row)?;
        if !interval_violation(&activity, interval)?.is_zero() {
            return Err(Error::InvalidCertificate {
                reason: "ray_base_row_infeasible",
            });
        }
    }

    let mut dir_map: BTreeMap<Var, Value> = BTreeMap::new();
    for &(var, value) in direction {
        if var.index() >= model.var_count() {
            return Err(Error::DimensionMismatch);
        }
        if dir_map.insert(var, value).is_some() {
            return Err(Error::DuplicateEntry);
        }
    }

    let mut canonical: Vec<(Var, Value)> = Vec::new();
    let mut row_dirs: BTreeMap<Row, Value> = BTreeMap::new();
    let mut obj_rate = Value::ZERO;

    for (var, d) in dir_map {
        if d.is_zero() {
            continue;
        }
        let interval = model.var_bounds(var).ok_or(Error::DimensionMismatch)?;
        check_recession_side(&d, interval)?;
        canonical.push((var, d));

        let raw_c = model.obj_coeff(var).ok_or(Error::DimensionMismatch)?;
        let term = Value::from_i64(raw_c)
            .checked_mul(&d)
            .ok_or_else(exact_err)?;
        obj_rate = obj_rate.checked_add(&term).ok_or_else(exact_err)?;

        let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if coeff == 0 {
                continue;
            }
            let contrib = Value::from_i64(coeff)
                .checked_mul(&d)
                .ok_or_else(exact_err)?;
            let entry = row_dirs.entry(row).or_insert(Value::ZERO);
            *entry = entry.checked_add(&contrib).ok_or_else(exact_err)?;
        }
    }

    if canonical.is_empty() {
        return Err(Error::InvalidCertificate {
            reason: "ray_zero_direction",
        });
    }

    for (row, ad) in row_dirs {
        if ad.is_zero() {
            continue;
        }
        let interval = model.row_bound(row).ok_or(Error::DimensionMismatch)?;
        check_recession_side(&ad, interval)?;
    }

    let is_improving = match model.sense() {
        ObjSense::Minimize => obj_rate < Value::ZERO,
        ObjSense::Maximize => obj_rate > Value::ZERO,
    };
    if !is_improving {
        return Err(Error::InvalidCertificate {
            reason: "ray_not_improving",
        });
    }

    Ok((canonical, obj_rate))
}

fn check_recession_side(dir: &Value, interval: &Interval<i64>) -> Result<(), Error> {
    if dir > &Value::ZERO && interval.upper().is_finite() {
        return Err(Error::InvalidCertificate {
            reason: "ray_blocked_upper",
        });
    }
    if dir < &Value::ZERO && interval.lower().is_finite() {
        return Err(Error::InvalidCertificate {
            reason: "ray_blocked_lower",
        });
    }
    Ok(())
}

fn interval_violation(value: &Value, interval: &Interval<i64>) -> Result<Value, Error> {
    if let Endpoint::Finite(lo) = *interval.lower() {
        let lo_val = Value::from_i64(lo);
        if value < &lo_val {
            return lo_val.checked_sub(value).ok_or_else(exact_err);
        }
    }
    if let Endpoint::Finite(hi) = *interval.upper() {
        let hi_val = Value::from_i64(hi);
        if value > &hi_val {
            return value.checked_sub(&hi_val).ok_or_else(exact_err);
        }
    }
    Ok(Value::ZERO)
}

/// Computes `min_{x in interval} coef * x`, or `None` when the required side is unbounded.
fn dual_interval_term(coef: &Value, interval: &Interval<i64>) -> Result<Option<Value>, Error> {
    match coef.cmp(&Value::ZERO) {
        Ordering::Equal => Ok(Some(Value::ZERO)),
        Ordering::Greater => match *interval.lower() {
            Endpoint::Finite(lo) => Ok(Some(
                coef.checked_mul(&Value::from_i64(lo))
                    .ok_or_else(exact_err)?,
            )),
            Endpoint::Unbounded => Ok(None),
        },
        Ordering::Less => match *interval.upper() {
            Endpoint::Finite(hi) => Ok(Some(
                coef.checked_mul(&Value::from_i64(hi))
                    .ok_or_else(exact_err)?,
            )),
            Endpoint::Unbounded => Ok(None),
        },
    }
}

#[cfg(test)]
mod tests;
