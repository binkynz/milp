//! p-adic lifting loops, adaptive checkpoint scheduling, exact residual verification, and
//! modular reduction helpers for Dixon linear system solving.

mod limbs;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, Ordering};

use num_traits::{One as _, ToPrimitive as _, Zero as _};

use super::{digits, modular, reconstruct};

const MIN_HINT_DIGITS_FOR_SEEDED: usize = 8;
const HINT_CHECKPOINT_MIN_MARGIN: usize = 16;
const SMALL_CHECKPOINT_STRIDE_LIMIT: usize = 256;
const UNSEEDED_FAST_CHECKPOINT_LIMIT: usize = 31;

pub(super) struct LiftSpec<'a> {
    pub(super) unknowns: usize,
    pub(super) rhs: &'a [num_bigint::BigInt],
    pub(super) p_big: &'a num_bigint::BigInt,
    pub(super) hint_den: Option<&'a num_bigint::BigInt>,
    pub(super) max_steps: usize,
    pub(super) abort: Option<&'a AtomicBool>,
}

#[inline]
pub(super) fn is_aborted(abort: Option<&AtomicBool>) -> bool {
    abort.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

pub(super) fn lift_i64_rows<P: modular::PrimeSpec>(
    spec: &LiftSpec<'_>,
    rows: &[Vec<(u32, i64)>],
    solve: impl Fn(&[u64], &mut [u64], &mut [u64]) -> Option<()>,
) -> Option<super::ScaledSolution> {
    let mut residual = match spec
        .rhs
        .iter()
        .map(num_bigint::BigInt::to_i128)
        .collect::<Option<Vec<_>>>()
    {
        Some(small) => limbs::Residual::Small(small),
        None => limbs::Residual::Big(
            spec.rhs
                .iter()
                .map(limbs::SignedLimbs::from_bigint)
                .collect(),
        ),
    };
    let mut digits: Vec<Vec<u64>> = Vec::new();
    let mut p_powers = vec![spec.p_big.clone()];
    let mut r_p = vec![0_u64; spec.unknowns];
    let mut work = vec![0_u64; spec.unknowns];
    let hint_digits_len = spec
        .hint_den
        .map(|hint| digits::base_p_len::<P>(hint, &mut p_powers, spec.p_big));

    for step in 0..spec.max_steps {
        if is_aborted(spec.abort) {
            return None;
        }
        match &residual {
            limbs::Residual::Small(small) => {
                for (slot, &rem) in r_p.iter_mut().zip(small) {
                    *slot = mod_p_i128::<P>(rem);
                }
            }
            limbs::Residual::Big(big) => {
                for (slot, rem) in r_p.iter_mut().zip(big) {
                    *slot = rem.mod_p::<P>();
                }
            }
        }

        let mut d = vec![0_u64; spec.unknowns];
        solve(&r_p, &mut work, &mut d)?;

        let all_zero = limbs::update_residual_i64::<P>(&mut residual, rows, &d)?;
        digits.push(d);

        if all_zero {
            digits::ensure_p_powers(digits.len(), &mut p_powers);
            let x_int: Vec<num_bigint::BigInt> = (0..spec.unknowns)
                .map(|col| digits::eval_coord::<P>(&digits, col, &p_powers))
                .collect();
            if verify_integer_i64(rows, spec.rhs, &x_int) {
                return Some((x_int, num_bigint::BigInt::one()));
            }
        }

        let k = step + 1;
        let mut tried_hint = false;
        if let (Some(hint), Some(h_len)) = (spec.hint_den, hint_digits_len)
            && h_len >= MIN_HINT_DIGITS_FOR_SEEDED
            && let Some(margin) = k.checked_sub(h_len)
            && margin >= HINT_CHECKPOINT_MIN_MARGIN
            && margin.is_power_of_two()
        {
            tried_hint = true;
            if let Some(scaled) = reconstruct::reconstruct_with_hint::<P>(
                spec.unknowns,
                &digits,
                &mut p_powers,
                spec.p_big,
                hint,
                h_len,
            ) && verify_common_den_i64(rows, spec.rhs, &scaled.0, &scaled.1)
            {
                return Some(scaled);
            }
        }

        if is_checkpoint(step, spec.max_steps) {
            if is_aborted(spec.abort) {
                return None;
            }
            if should_try_reconstruct(step, spec.hint_den) {
                if let Some(scaled) = reconstruct::reconstruct_scaled::<P>(
                    spec.unknowns,
                    &digits,
                    &mut p_powers,
                    spec.p_big,
                    spec.hint_den,
                ) && verify_common_den_i64(rows, spec.rhs, &scaled.0, &scaled.1)
                {
                    return Some(scaled);
                }
            } else if !tried_hint
                && let (Some(hint), Some(h_len)) = (spec.hint_den, hint_digits_len)
                && h_len >= MIN_HINT_DIGITS_FOR_SEEDED
                && let Some(scaled) = reconstruct::reconstruct_with_hint::<P>(
                    spec.unknowns,
                    &digits,
                    &mut p_powers,
                    spec.p_big,
                    hint,
                    h_len,
                )
                && verify_common_den_i64(rows, spec.rhs, &scaled.0, &scaled.1)
            {
                return Some(scaled);
            }
        }
    }

    None
}

pub(super) fn lift_big_rows<P: modular::PrimeSpec>(
    spec: &LiftSpec<'_>,
    rows: &[Vec<(u32, num_bigint::BigInt)>],
    solve: impl Fn(&[u64], &mut [u64], &mut [u64]) -> Option<()>,
) -> Option<super::ScaledSolution> {
    let mut residual: Vec<limbs::SignedLimbs> = spec
        .rhs
        .iter()
        .map(limbs::SignedLimbs::from_bigint)
        .collect();
    let coeff_rows: Vec<Vec<(u32, limbs::RowCoeff)>> = rows
        .iter()
        .map(|row| {
            row.iter()
                .map(|(col, coeff)| (*col, limbs::RowCoeff::from_bigint(coeff)))
                .collect()
        })
        .collect();
    let mut digits: Vec<Vec<u64>> = Vec::new();
    let mut p_powers = vec![spec.p_big.clone()];
    let mut r_p = vec![0_u64; spec.unknowns];
    let mut work = vec![0_u64; spec.unknowns];
    let mut scratch = Vec::new();

    for step in 0..spec.max_steps {
        if is_aborted(spec.abort) {
            return None;
        }
        for (slot, rem) in r_p.iter_mut().zip(&residual) {
            *slot = rem.mod_p::<P>();
        }
        let mut d = vec![0_u64; spec.unknowns];
        solve(&r_p, &mut work, &mut d)?;

        let all_zero =
            limbs::update_residual_big::<P>(&mut residual, &coeff_rows, &d, &mut scratch)?;
        digits.push(d);

        if all_zero {
            digits::ensure_p_powers(digits.len(), &mut p_powers);
            let x_int: Vec<num_bigint::BigInt> = (0..spec.unknowns)
                .map(|col| digits::eval_coord::<P>(&digits, col, &p_powers))
                .collect();
            if verify_integer_big(rows, spec.rhs, &x_int) {
                return Some((x_int, num_bigint::BigInt::one()));
            }
        }

        if is_checkpoint(step, spec.max_steps)
            && !is_aborted(spec.abort)
            && let Some(scaled) = reconstruct::reconstruct_scaled::<P>(
                spec.unknowns,
                &digits,
                &mut p_powers,
                spec.p_big,
                None,
            )
            && verify_common_den_big(rows, spec.rhs, &scaled.0, &scaled.1)
        {
            return Some(scaled);
        }
    }

    None
}

fn should_try_reconstruct(step: usize, hint_den: Option<&num_bigint::BigInt>) -> bool {
    if step <= UNSEEDED_FAST_CHECKPOINT_LIMIT {
        return true;
    }
    let Some(hint) = hint_den else {
        return true;
    };
    let bound_bits = ((step as u64 + 1)
        .saturating_mul(u64::from(modular::PRIME_BITS))
        .saturating_sub(1))
        / 2;
    hint.bits() <= bound_bits
}

pub(super) fn is_checkpoint(step: usize, max_steps: usize) -> bool {
    let k = step + 1;
    if k == max_steps || step <= 3 {
        return true;
    }
    let msb_shift = usize::BITS - 1 - (k - 1).leading_zeros();
    let base = 1_usize << msb_shift;
    // Above the limit, eight checkpoints per doubling bound overshoot to `k / 8` extra lifting
    // steps; a failed attempt is cheap next to that many solves.
    let stride = if base <= SMALL_CHECKPOINT_STRIDE_LIMIT {
        base / 2
    } else {
        base / 8
    };
    (k - base).is_multiple_of(stride)
}

fn verify_integer_i64(
    rows: &[Vec<(u32, i64)>],
    rhs: &[num_bigint::BigInt],
    x: &[num_bigint::BigInt],
) -> bool {
    let mut lhs = num_bigint::BigInt::zero();
    let mut term = num_bigint::BigInt::zero();
    for (row, target) in rows.iter().zip(rhs) {
        lhs.set_zero();
        for &(col, coeff) in row {
            let Some(val) = x.get(col as usize) else {
                return false;
            };
            if !val.is_zero() {
                match coeff {
                    0 => {}
                    1 => lhs += val,
                    -1 => lhs -= val,
                    scale => {
                        term.clone_from(val);
                        term *= scale;
                        lhs += &term;
                    }
                }
            }
        }
        if lhs != *target {
            return false;
        }
    }

    true
}

pub(super) fn verify_common_den_i64(
    rows: &[Vec<(u32, i64)>],
    rhs: &[num_bigint::BigInt],
    nums: &[num_bigint::BigInt],
    common_den: &num_bigint::BigInt,
) -> bool {
    let mut lhs = num_bigint::BigInt::zero();
    let mut term = num_bigint::BigInt::zero();
    for (row, target) in rows.iter().zip(rhs) {
        lhs.set_zero();
        for &(col, coeff) in row {
            let Some(num) = nums.get(col as usize) else {
                return false;
            };
            if num.is_zero() {
                continue;
            }
            match coeff {
                0 => {}
                1 => lhs += num,
                -1 => lhs -= num,
                val => {
                    term.clone_from(num);
                    term *= val;
                    lhs += &term;
                }
            }
        }
        let matches = if target.is_zero() {
            lhs.is_zero()
        } else if target.is_one() {
            lhs == *common_den
        } else if let Some(t) = target.to_i64() {
            term.clone_from(common_den);
            term *= t;
            lhs == term
        } else {
            lhs == target * common_den
        };
        if !matches {
            return false;
        }
    }

    true
}

fn verify_integer_big(
    rows: &[Vec<(u32, num_bigint::BigInt)>],
    rhs: &[num_bigint::BigInt],
    x: &[num_bigint::BigInt],
) -> bool {
    let mut lhs = num_bigint::BigInt::zero();
    for (row, target) in rows.iter().zip(rhs) {
        lhs.set_zero();
        for (col, coeff) in row {
            let Some(val) = x.get(*col as usize) else {
                return false;
            };
            if !val.is_zero() {
                lhs += coeff * val;
            }
        }
        if lhs != *target {
            return false;
        }
    }

    true
}

fn verify_common_den_big(
    rows: &[Vec<(u32, num_bigint::BigInt)>],
    rhs: &[num_bigint::BigInt],
    nums: &[num_bigint::BigInt],
    common_den: &num_bigint::BigInt,
) -> bool {
    let mut lhs = num_bigint::BigInt::zero();
    for (row, target) in rows.iter().zip(rhs) {
        lhs.set_zero();
        for (col, coeff) in row {
            let Some(num) = nums.get(*col as usize) else {
                return false;
            };
            if !num.is_zero() {
                lhs += coeff * num;
            }
        }
        if lhs != target * common_den {
            return false;
        }
    }

    true
}

#[inline]
pub(super) fn mod_p_i64<P: modular::PrimeSpec>(value: i64) -> u64 {
    mod_p_i128::<P>(i128::from(value))
}

#[inline]
fn mod_p_i128<P: modular::PrimeSpec>(value: i128) -> u64 {
    if value == 0 {
        return 0;
    }
    let rem = modular::fold_u128::<P>(value.unsigned_abs());
    if value < 0 && rem != 0 {
        P::PRIME - rem
    } else {
        rem
    }
}

pub(super) fn mod_p<P: modular::PrimeSpec>(
    value: &num_bigint::BigInt,
    _p_big: &num_bigint::BigInt,
) -> Option<u64> {
    if let Some(signed) = value.to_i128() {
        return Some(mod_p_i128::<P>(signed));
    }
    let base_mod = 8_u128 * P::COMPLEMENT;
    let mut rem = 0_u64;
    for limb in value.iter_u64_digits().rev() {
        rem = modular::fold_u128::<P>(u128::from(rem) * base_mod + u128::from(limb));
    }
    if value.sign() == num_bigint::Sign::Minus && rem != 0 {
        Some(P::PRIME - rem)
    } else {
        Some(rem)
    }
}
