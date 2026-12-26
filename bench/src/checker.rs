//! Independent exact verification for MPS, MILP, and scaled LP solutions and certificates.

pub mod mps;

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp::lp;
use milp_core::problem::{column as core_column, constraint as core_constraint};
use milp_core::{domain, problem, raw, scale};

/// Whether integrality restrictions on variables are enforced or relaxed when checking an MPS model.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Integrality {
    /// Check variable values and recession rays against integrality markers (`INTORG`/`BV`/`LI`/`UI`).
    Kept,
    /// Ignore integrality markers and check linear constraints and bounds only.
    Relaxed,
}

/// Reason why a candidate solution, bound, or certificate failed exact verification.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum Rejection {
    /// Solution vector length did not match the model's column count.
    #[error("{values} values provided for {columns} columns")]
    Count { columns: usize, values: usize },
    /// A column violated its lower/upper bound or integrality requirement.
    #[error("column {column} at {value}: {reason}")]
    Column {
        column: String,
        value: String,
        reason: String,
    },
    /// A constraint row activity fell outside its lower/upper side.
    #[error("row {row} at {activity}: {reason}")]
    Row {
        row: String,
        activity: String,
        reason: String,
    },
    /// Claimed objective value disagreed with the exact recomputed value.
    #[error("claimed objective {claimed} differs from recomputed {recomputed}")]
    Value { claimed: String, recomputed: String },
    /// Claimed dual bound contradicted an exact feasible primal objective.
    #[error("claimed dual bound {bound} exceeds primal objective {objective} (sense {sense})")]
    Duality {
        bound: String,
        objective: String,
        sense: &'static str,
    },
    /// An unboundedness ray or infeasibility certificate failed exact verification.
    #[error("certificate {certificate}: {reason}")]
    Certificate { certificate: String, reason: String },
}

/// Independent exact checker for lowered [`problem::Problem`] and [`raw::RawModel`] MILP
/// models.
///
/// Uses checked `i128` accumulation with [`num_bigint::BigInt`]/[`num_rational::BigRational`] overflow fallback for row
/// activities and objective evaluation.
pub struct MilpChecker;

impl MilpChecker {
    /// Verifies exact feasibility, integrality, all objective levels, and optional primary
    /// objective value and dual bound on a [`problem::Problem`] for rational solution `values`
    /// (in canonical column order).
    pub fn check_problem(
        prob: &problem::Problem,
        values: &[num_rational::BigRational],
        claimed_objective: Option<&num_rational::BigRational>,
        proven_bound: Option<&num_rational::BigRational>,
    ) -> Result<num_rational::BigRational, Rejection> {
        let level_values = Self::check_problem_levels(prob, values, &[], &[])?;
        let obj = level_values
            .first()
            .cloned()
            .unwrap_or_else(num_rational::BigRational::zero);

        if let Some(claimed) = claimed_objective
            && obj != *claimed
        {
            return Err(Rejection::Value {
                claimed: claimed.to_string(),
                recomputed: obj.to_string(),
            });
        }
        if let Some(bound) = proven_bound
            && *bound > obj
        {
            return Err(Rejection::Duality {
                bound: bound.to_string(),
                objective: obj.to_string(),
                sense: "min",
            });
        }

        Ok(obj)
    }

    /// Verifies exact feasibility, integrality, every lexicographic objective level, and optional
    /// per-level claimed objectives and proven dual bounds on a [`problem::Problem`].
    ///
    /// Returns the exact recomputed value for each level in priority order.
    pub fn check_problem_levels(
        prob: &problem::Problem,
        values: &[num_rational::BigRational],
        claimed_objectives: &[num_rational::BigRational],
        proven_bounds: &[Option<num_rational::BigRational>],
    ) -> Result<Vec<num_rational::BigRational>, Rejection> {
        let n = prob.columns().len();
        if values.len() != n {
            return Err(Rejection::Count {
                columns: n,
                values: values.len(),
            });
        }

        check_problem_columns(prob, values)?;
        check_problem_constraints(prob, values)?;
        evaluate_problem_levels(prob, values, claimed_objectives, proven_bounds)
    }

    /// Verifies exact feasibility, integrality, objective value, and optional dual bound on a
    /// [`raw::RawModel`] for rational solution `values` (primary objective `0`).
    pub fn check_raw_model(
        model: &raw::RawModel,
        values: &[num_rational::BigRational],
        claimed_objective: Option<&num_rational::BigRational>,
        proven_bound: Option<&num_rational::BigRational>,
    ) -> Result<num_rational::BigRational, Rejection> {
        let n = model.columns.len();
        if values.len() != n {
            return Err(Rejection::Count {
                columns: n,
                values: values.len(),
            });
        }

        for (col, value) in model.columns.iter().zip(values) {
            if let Some(lower) = col.bounds.lower() {
                let lo = lower.rational();
                if *value < lo {
                    return Err(Rejection::Column {
                        column: col.name.clone(),
                        value: value.to_string(),
                        reason: format!("below lower bound {lo}"),
                    });
                }
            }
            if let Some(upper) = col.bounds.upper() {
                let hi = upper.rational();
                if *value > hi {
                    return Err(Rejection::Column {
                        column: col.name.clone(),
                        value: value.to_string(),
                        reason: format!("above upper bound {hi}"),
                    });
                }
            }
            if col.kind == raw::RawVarKind::Integer && !value.is_integer() {
                return Err(Rejection::Column {
                    column: col.name.clone(),
                    value: value.to_string(),
                    reason: "not whole on an integer column".to_owned(),
                });
            }
        }

        for row in &model.rows {
            let activity =
                eval_rational_terms(row.terms.iter().map(|(c, d)| (*c, d.rational())), values);
            if let Some(lower) = &row.lower {
                let lower_rat = lower.rational();
                if activity < lower_rat {
                    return Err(Rejection::Row {
                        row: row.name.clone(),
                        activity: activity.to_string(),
                        reason: format!("below lower side {lower_rat}"),
                    });
                }
            }
            if let Some(upper) = &row.upper {
                let upper_rat = upper.rational();
                if activity > upper_rat {
                    return Err(Rejection::Row {
                        row: row.name.clone(),
                        activity: activity.to_string(),
                        reason: format!("above upper side {upper_rat}"),
                    });
                }
            }
        }

        let obj_def = model.objectives.first();
        let obj = match obj_def {
            Some(o) => {
                eval_rational_terms(o.terms.iter().map(|(c, d)| (*c, d.rational())), values)
                    + o.constant.rational()
            }
            None => num_rational::BigRational::zero(),
        };

        if let Some(claimed) = claimed_objective
            && obj != *claimed
        {
            return Err(Rejection::Value {
                claimed: claimed.to_string(),
                recomputed: obj.to_string(),
            });
        }
        if let Some(bound) = proven_bound {
            let sense = obj_def.map_or(raw::RawSense::Minimize, |o| o.sense);
            let violated = match sense {
                raw::RawSense::Minimize => *bound > obj,
                raw::RawSense::Maximize => *bound < obj,
            };
            if violated {
                return Err(Rejection::Duality {
                    bound: bound.to_string(),
                    objective: obj.to_string(),
                    sense: match sense {
                        raw::RawSense::Minimize => "min",
                        raw::RawSense::Maximize => "max",
                    },
                });
            }
        }

        Ok(obj)
    }

    /// Independently verifies an exact LP Farkas proof against the scaled linear rows and bounds
    /// of [`scale::ScaledSpec`].
    pub fn check_farkas_scaled(
        spec: &scale::ScaledSpec,
        farkas: &lp::FarkasProof,
    ) -> Result<(), Rejection> {
        if check_farkas_orientation(spec, farkas, false)
            || check_farkas_orientation(spec, farkas, true)
        {
            return Ok(());
        }

        Err(Rejection::Certificate {
            certificate: "farkas".to_owned(),
            reason: "Farkas multipliers do not prove empty feasible region".to_owned(),
        })
    }
}

fn check_problem_columns(
    prob: &problem::Problem,
    values: &[num_rational::BigRational],
) -> Result<(), Rejection> {
    for ((id, col), value) in prob.columns().iter().zip(values) {
        if let Some(lower) = col.lower().finite() {
            let lo = num_rational::BigRational::from_integer(num_bigint::BigInt::from(lower));
            if *value < lo {
                return Err(Rejection::Column {
                    column: format!("c{}", id.slot()),
                    value: value.to_string(),
                    reason: format!("below lower bound {lo}"),
                });
            }
        }
        if let Some(upper) = col.upper().finite() {
            let hi = num_rational::BigRational::from_integer(num_bigint::BigInt::from(upper));
            if *value > hi {
                return Err(Rejection::Column {
                    column: format!("c{}", id.slot()),
                    value: value.to_string(),
                    reason: format!("above upper bound {hi}"),
                });
            }
        }
        if col.integrality() == core_column::Integrality::Integer && !value.is_integer() {
            return Err(Rejection::Column {
                column: format!("c{}", id.slot()),
                value: value.to_string(),
                reason: "not whole on an integer column".to_owned(),
            });
        }
    }

    Ok(())
}

fn check_problem_constraints(
    prob: &problem::Problem,
    values: &[num_rational::BigRational],
) -> Result<(), Rejection> {
    for (id, constraint) in prob.constraints().iter() {
        match constraint.kind() {
            core_constraint::ConstraintKind::Linear(row) => {
                let activity = eval_linear_terms(
                    row.terms().iter().map(|&(col, coeff)| (col.slot(), coeff)),
                    values,
                );
                check_domain_range(id.slot(), activity, row.range())?;
            }
            core_constraint::ConstraintKind::Cardinality(card) => {
                let activity = eval_linear_terms(
                    card.columns().iter().map(|&col| (col.slot(), 1_i64)),
                    values,
                );
                check_domain_range(id.slot(), activity, card.range())?;
            }
            core_constraint::ConstraintKind::Indicator(ind) => {
                let lit_slot = ind.literal().slot();
                let lit_val = values.get(lit_slot).ok_or_else(|| Rejection::Column {
                    column: format!("c{lit_slot}"),
                    value: "-".to_owned(),
                    reason: format!(
                        "indicator literal slot {lit_slot} out of range for {} columns",
                        values.len()
                    ),
                })?;
                let target = num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                    ind.active_on().value(),
                ));
                let lit_active = *lit_val == target;
                let activity = eval_linear_terms(
                    ind.terms().iter().map(|&(col, coeff)| (col.slot(), coeff)),
                    values,
                );
                let in_range = check_domain_range(id.slot(), activity, ind.range());
                if ind.mode().includes_if() && lit_active {
                    in_range?;
                } else if ind.mode().includes_only_if() && in_range.is_ok() && !lit_active {
                    return Err(Rejection::Row {
                        row: format!("r{}", id.slot()),
                        activity: lit_val.to_string(),
                        reason: "indicator reverse implication violated".to_owned(),
                    });
                }
            }
            &_ => {
                return Err(Rejection::Certificate {
                    certificate: format!("constraint r{}", id.slot()),
                    reason: "unsupported constraint kind".to_owned(),
                });
            }
        }
    }

    Ok(())
}

fn evaluate_problem_levels(
    prob: &problem::Problem,
    values: &[num_rational::BigRational],
    claimed_objectives: &[num_rational::BigRational],
    proven_bounds: &[Option<num_rational::BigRational>],
) -> Result<Vec<num_rational::BigRational>, Rejection> {
    let levels: Vec<_> = prob.objectives().levels().collect();
    if claimed_objectives.len() > levels.len() {
        return Err(Rejection::Certificate {
            certificate: "objectives".to_owned(),
            reason: format!(
                "{} claimed objectives provided for {} levels",
                claimed_objectives.len(),
                levels.len()
            ),
        });
    }
    if proven_bounds.len() > levels.len() {
        return Err(Rejection::Certificate {
            certificate: "objectives".to_owned(),
            reason: format!(
                "{} proven bounds provided for {} levels",
                proven_bounds.len(),
                levels.len()
            ),
        });
    }

    let mut level_values = Vec::with_capacity(levels.len());
    for (lvl_idx, (_, lvl)) in levels.into_iter().enumerate() {
        let Some(obj_def) = prob.objectives().objective(lvl.objective()) else {
            return Err(Rejection::Certificate {
                certificate: format!("objective level {lvl_idx}"),
                reason: format!("unknown objective id {}", lvl.objective().slot()),
            });
        };
        let obj =
            eval_linear_terms(
                obj_def
                    .terms()
                    .iter()
                    .map(|&(col, coeff)| (col.slot(), coeff)),
                values,
            ) + num_rational::BigRational::from_integer(num_bigint::BigInt::from(lvl.offset()));

        if let Some(claimed) = claimed_objectives.get(lvl_idx)
            && obj != *claimed
        {
            return Err(Rejection::Value {
                claimed: claimed.to_string(),
                recomputed: obj.to_string(),
            });
        }
        if let Some(Some(bound)) = proven_bounds.get(lvl_idx)
            && *bound > obj
        {
            return Err(Rejection::Duality {
                bound: bound.to_string(),
                objective: obj.to_string(),
                sense: "min",
            });
        }

        level_values.push(obj);
    }

    Ok(level_values)
}

fn check_domain_range(
    slot: usize,
    activity: num_rational::BigRational,
    range: domain::Range,
) -> Result<(), Rejection> {
    let (lo, hi) = range.bounds();
    if let Some(lower) = lo {
        let lower_rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(lower));
        if activity < lower_rat {
            return Err(Rejection::Row {
                row: format!("r{slot}"),
                activity: activity.to_string(),
                reason: format!("below lower side {lower_rat}"),
            });
        }
    }
    if let Some(upper) = hi {
        let upper_rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(upper));
        if activity > upper_rat {
            return Err(Rejection::Row {
                row: format!("r{slot}"),
                activity: activity.to_string(),
                reason: format!("above upper side {upper_rat}"),
            });
        }
    }

    Ok(())
}

fn check_farkas_orientation(
    spec: &scale::ScaledSpec,
    farkas: &lp::FarkasProof,
    negate: bool,
) -> bool {
    let mut rhs_sup = num_rational::BigRational::zero();
    let mut col_coeff = vec![num_rational::BigRational::zero(); spec.columns.len()];

    for (row, weight) in farkas.multipliers() {
        let Some(row_spec) = spec.rows.get(row.index()) else {
            return false;
        };
        let raw_y = weight.to_big();
        let y = if negate { -raw_y } else { raw_y };
        if y.is_zero() {
            continue;
        }
        let (lo, hi) = row_spec.range.bounds();
        let side = if y.is_positive() { hi } else { lo };
        let Some(bound) = side else {
            return false;
        };
        rhs_sup += &y * num_rational::BigRational::from_integer(num_bigint::BigInt::from(bound));
        for &(col_idx, coeff) in &row_spec.terms {
            let Some(acc) = col_coeff.get_mut(col_idx) else {
                return false;
            };
            *acc +=
                &y * num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff.get()));
        }
    }

    let mut box_sup = num_rational::BigRational::zero();
    for (col_spec, coeff) in spec.columns.iter().zip(&col_coeff) {
        if coeff.is_zero() {
            continue;
        }
        let neg_z = -coeff;
        let bound = if neg_z.is_positive() {
            col_spec.upper_side.finite()
        } else {
            col_spec.lower_side.finite()
        };
        let Some(limit) = bound else {
            return false;
        };
        box_sup += neg_z * num_rational::BigRational::from_integer(num_bigint::BigInt::from(limit));
    }

    (rhs_sup + box_sup).is_negative()
}

fn eval_rational_terms(
    terms: impl Iterator<Item = (usize, num_rational::BigRational)>,
    values: &[num_rational::BigRational],
) -> num_rational::BigRational {
    let mut total = num_rational::BigRational::zero();
    for (slot, coeff) in terms {
        if coeff.is_zero() {
            continue;
        }
        if let Some(val) = values.get(slot)
            && !val.is_zero()
        {
            total += coeff * val;
        }
    }

    total
}

/// Evaluates `sum_k coeff_k * values[col_k]` in a single pass using a fast checked `i128` path
/// for integral coordinates with exact `BigRational` fallback on fractional values or `i128`
/// overflow.
fn eval_linear_terms(
    terms: impl Iterator<Item = (usize, i64)>,
    values: &[num_rational::BigRational],
) -> num_rational::BigRational {
    let mut small = 0_i128;
    let mut overflow: Option<num_rational::BigRational> = None;

    for (slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(val) = values.get(slot) else {
            continue;
        };
        if val.is_zero() {
            continue;
        }
        if overflow.is_none()
            && val.is_integer()
            && let Some(v_i64) = val.numer().to_i64()
            && let Some(prod) = i128::from(coeff).checked_mul(i128::from(v_i64))
            && let Some(next) = small.checked_add(prod)
        {
            small = next;
        } else {
            let total = overflow.get_or_insert_with(|| {
                num_rational::BigRational::from_integer(num_bigint::BigInt::from(small))
            });
            *total +=
                num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff)) * val;
        }
    }

    match overflow {
        Some(total) => total,
        None => num_rational::BigRational::from_integer(num_bigint::BigInt::from(small)),
    }
}
