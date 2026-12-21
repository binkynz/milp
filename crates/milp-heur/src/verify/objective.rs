//! Exact objective evaluation, dense objective extraction, and integer box rounding helpers.

use num_traits::Zero as _;

use milp_core::{domain, space};
use milp_exact::{integer, number};
use milp_model::kernel::{model, structure, trail};
use milp_model::lp_bridge::session;

use crate as heur;

/// Returns `true` when `km` contains at least one continuous column.
#[must_use]
pub const fn has_continuous_columns(km: &model::Model) -> bool {
    km.has_continuous_columns()
}

fn push_int_term(
    int_acc: &mut i128,
    big_int_acc: &mut Option<num_bigint::BigInt>,
    a: i128,
    b: i128,
) {
    if big_int_acc.is_none()
        && let Some(prod) = a.checked_mul(b)
        && let Some(sum) = int_acc.checked_add(prod)
    {
        *int_acc = sum;
        return;
    }
    let acc = big_int_acc.get_or_insert_with(|| {
        let base = *int_acc;
        *int_acc = 0;
        num_bigint::BigInt::from(base)
    });
    *acc += num_bigint::BigInt::from(a) * num_bigint::BigInt::from(b);
}

fn try_merge_ratio_i128(
    common_num: &mut i128,
    common_den: &mut i128,
    num: i128,
    den: i128,
) -> bool {
    if den <= 0 || *common_den <= 0 {
        return false;
    }
    if den == *common_den {
        if let Some(sum) = common_num.checked_add(num) {
            *common_num = sum;
            return true;
        }
        return false;
    }
    let g = integer::gcd_u128((*common_den).unsigned_abs(), den.unsigned_abs());
    let Ok(g_i) = i128::try_from(g) else {
        return false;
    };
    let left_scale = den / g_i;
    let right_scale = *common_den / g_i;
    if let Some(new_den) = common_den.checked_mul(left_scale)
        && let Some(left) = common_num.checked_mul(left_scale)
        && let Some(right) = num.checked_mul(right_scale)
        && let Some(sum) = left.checked_add(right)
    {
        *common_num = sum;
        *common_den = new_den;
        return true;
    }
    false
}

/// Evaluates the exact [`number::Rational`] value of objective level `level_slot`
/// at `values`, accelerating zero, integer, and common-denominator `i128` terms and
/// summing remaining arbitrary-precision rationals via a balanced pairwise tree.
#[must_use]
pub fn evaluate_level_objective_exact(
    km: &model::Model,
    level_slot: usize,
    values: &[number::Rational],
) -> number::Rational {
    let Some(spec) = km.levels().get(level_slot) else {
        return number::Rational::zero();
    };

    let mut int_acc = spec.offset;
    let mut big_int_acc: Option<num_bigint::BigInt> = None;
    let mut common_num: i128 = 0;
    let mut common_den: i128 = 1;
    let mut frac_terms: Vec<num_rational::BigRational> = Vec::new();

    for term in km.level_terms(level_slot) {
        if term.coeff == 0 {
            continue;
        }
        let Some(val) = values.get(term.column.slot()) else {
            continue;
        };
        if val.is_zero() {
            continue;
        }
        if let Some(iv) = val.as_i128() {
            push_int_term(&mut int_acc, &mut big_int_acc, i128::from(term.coeff), iv);
        } else if let Some((num, den)) = val.as_ratio_i128() {
            let g = integer::gcd_u128(u128::from(term.coeff.unsigned_abs()), den.unsigned_abs());
            let g_i = i128::try_from(g).unwrap_or(1).max(1);
            let c_red = i128::from(term.coeff) / g_i;
            let d_red = den / g_i;
            if d_red == 1 {
                push_int_term(&mut int_acc, &mut big_int_acc, c_red, num);
            } else if let Some(scaled_num) = c_red.checked_mul(num)
                && try_merge_ratio_i128(&mut common_num, &mut common_den, scaled_num, d_red)
            {
            } else {
                frac_terms.push(num_rational::BigRational::new(
                    num_bigint::BigInt::from(c_red) * num_bigint::BigInt::from(num),
                    num_bigint::BigInt::from(d_red),
                ));
            }
        } else {
            frac_terms.push(val.to_big_rational() * num_bigint::BigInt::from(term.coeff));
        }
    }

    if big_int_acc.is_none() && common_num == 0 && frac_terms.is_empty() {
        return number::Rational::from(int_acc);
    }
    if big_int_acc.is_none()
        && frac_terms.is_empty()
        && let Some(scaled) = int_acc.checked_mul(common_den)
        && let Some(total_num) = scaled.checked_add(common_num)
        && let Ok(exact) = number::Rational::new(total_num, common_den)
    {
        return exact;
    }

    if common_num != 0 {
        frac_terms.push(num_rational::BigRational::new(
            num_bigint::BigInt::from(common_num),
            num_bigint::BigInt::from(common_den),
        ));
    }
    while frac_terms.len() > 1 {
        let mut next = Vec::with_capacity(frac_terms.len().div_ceil(2));
        let mut iter = frac_terms.into_iter();
        while let Some(left) = iter.next() {
            if let Some(right) = iter.next() {
                next.push(left + right);
            } else {
                next.push(left);
            }
        }
        frac_terms = next;
    }

    let mut total = frac_terms
        .into_iter()
        .next()
        .unwrap_or_else(num_rational::BigRational::zero);
    if int_acc != 0 {
        total += num_rational::BigRational::from_integer(num_bigint::BigInt::from(int_acc));
    }
    if let Some(big) = big_int_acc {
        total += num_rational::BigRational::from_integer(big);
    }

    number::Rational::from_big(total)
}

/// Evaluates exact objective values across all canonical lexicographic levels of `km`.
#[must_use]
pub fn evaluate_all_objectives(
    km: &model::Model,
    values: &[number::Rational],
) -> Vec<number::Rational> {
    (0..km.levels().len())
        .map(|slot| evaluate_level_objective_exact(km, slot, values))
        .collect()
}

/// Extracts dense objective linear coefficients for `level_slot` as `i64`.
#[must_use]
pub fn objective_coeffs_i64_at(km: &model::Model, level_slot: usize) -> Vec<i64> {
    let mut coeffs = vec![0_i64; km.num_cols()];
    if level_slot >= km.levels().len() {
        return coeffs;
    }

    for term in km.level_terms(level_slot) {
        if let Some(slot) = coeffs.get_mut(term.column.slot()) {
            *slot = slot.saturating_add(term.coeff);
        }
    }

    coeffs
}

/// Extracts dense primary-level (`level 0`) linear objective coefficients as `i64`.
#[must_use]
pub fn objective_coeffs_i64(km: &model::Model) -> Vec<i64> {
    objective_coeffs_i64_at(km, 0)
}

/// Extracts dense objective linear coefficients for `level_slot` as `f64`.
#[must_use]
pub fn objective_coeffs_f64_at(km: &model::Model, level_slot: usize) -> Vec<f64> {
    milp_model::kernel::dive::objective_coeffs_f64_at(km, level_slot)
}

/// Extracts dense primary-level (`level 0`) linear objective coefficients as `f64`.
#[must_use]
pub fn objective_coeffs_f64(km: &model::Model) -> Vec<f64> {
    objective_coeffs_f64_at(km, 0)
}

/// Extracts dense relaxed iterate vector in canonical column order, falling
/// back to finite column midpoints/zeros when `relaxation` is `None`.
#[must_use]
pub fn relaxation_values(km: &model::Model, relaxation: Option<&space::Relaxed>) -> Vec<f64> {
    km.columns()
        .iter()
        .map(|spec| {
            if let Some(rel) = relaxation
                && let Some(val) = rel.value(spec.id)
                && val.is_finite()
            {
                return val;
            }

            seed_f64_in_box(spec.lower, spec.upper)
        })
        .collect()
}

fn seed_f64_in_box(lower: domain::Endpoint, upper: domain::Endpoint) -> f64 {
    match (lower.finite(), upper.finite()) {
        (Some(lo), Some(hi)) => {
            if lo <= 0 && hi >= 0 {
                0.0
            } else if lo > 0 {
                lo as f64
            } else {
                hi as f64
            }
        }
        (Some(lo), None) => {
            if lo <= 0 {
                0.0
            } else {
                lo as f64
            }
        }
        (None, Some(hi)) => {
            if hi >= 0 {
                0.0
            } else {
                hi as f64
            }
        }
        (None, None) => 0.0,
    }
}

/// Clamps `val` strictly into finite/unbounded `[lower, upper]` endpoints.
#[must_use]
pub fn clamp_i64_to_box(lower: domain::Endpoint, upper: domain::Endpoint, val: i64) -> i64 {
    milp_model::kernel::dive::clamp_i64_to_box(lower, upper, val)
}

/// Returns `true` when integer `val` lies inside `[lower, upper]`.
#[must_use]
pub fn in_endpoint_box_i64(lower: domain::Endpoint, upper: domain::Endpoint, val: i64) -> bool {
    let ge_lo = match lower.finite() {
        Some(lo) => val >= lo,
        None => true,
    };
    let le_hi = match upper.finite() {
        Some(hi) => val <= hi,
        None => true,
    };

    ge_lo && le_hi
}

/// Converts a [`trail::ColBox`] into conservative integer search bounds `(lo, hi)`.
#[must_use]
pub fn box_bounds_i64(cbox: &trail::ColBox) -> (i64, i64) {
    milp_model::kernel::dive::box_bounds_i64(cbox)
}

/// Converts a [`model::ColumnSpec`] into conservative integer search bounds `(lo, hi)`.
#[must_use]
pub fn col_bounds_i64(spec: &model::ColumnSpec) -> (i64, i64) {
    let lo = spec.lower.finite().unwrap_or(super::FREE_SEED_LOWER);
    let hi = spec.upper.finite().unwrap_or(super::FREE_SEED_UPPER);

    (lo, hi.max(lo))
}

/// Rounds floating-point `val` to the nearest integer inside `[lower, upper]`.
#[must_use]
pub fn round_f64_in_box(lower: domain::Endpoint, upper: domain::Endpoint, val: f64) -> i64 {
    milp_model::kernel::dive::round_f64_in_box(lower, upper, val)
}

/// Picks an initial integral coordinate inside `[cbox.lower, cbox.upper]` preferring
/// zero, then lock-safer direction, then cost-improving finite bound.
#[must_use]
pub fn initial_integer_seed_in_box(
    cbox: &trail::ColBox,
    obj_coeff: i64,
    locks: structure::LockCounts,
) -> i64 {
    match (cbox.lower.finite(), cbox.upper.finite()) {
        (Some(lo), Some(hi)) => {
            if (locks.up < locks.down && obj_coeff <= 0) || obj_coeff < 0 {
                hi
            } else if (locks.down < locks.up && obj_coeff >= 0) || obj_coeff > 0 {
                lo
            } else if lo <= 0 && hi >= 0 {
                0
            } else if lo > 0 {
                lo
            } else {
                hi
            }
        }
        (Some(lo), None) => {
            if lo <= 0 && obj_coeff >= 0 {
                0
            } else {
                lo
            }
        }
        (None, Some(hi)) => {
            if hi >= 0 && obj_coeff <= 0 {
                0
            } else {
                hi
            }
        }
        (None, None) => 0,
    }
}

/// Incrementally applies newly recorded column tightenings from `trail` onto `lp`.
pub fn sync_trail_into_lp(
    trail_state: &trail::Trail,
    synced_len: &mut usize,
    lp: &mut session::LpSession,
) -> Result<(), heur::HeurError> {
    let entries = trail_state.entries();
    let start = (*synced_len).min(entries.len());
    for entry in entries.get(start..).unwrap_or(&[]) {
        let _ = lp.tighten_column(entry.column, entry.side, entry.applied)?;
    }
    *synced_len = entries.len();

    Ok(())
}
