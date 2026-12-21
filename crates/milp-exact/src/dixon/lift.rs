//! p-adic lifting loops, adaptive checkpoint scheduling, exact residual verification, and
//! modular reduction helpers for Dixon linear system solving.

use std::sync::atomic::{AtomicBool, Ordering};

use num_traits::{One as _, ToPrimitive as _, Zero as _};

use super::{digits, modular, reconstruct};

const MIN_HINT_DIGITS_FOR_SEEDED: usize = 8;
const HINT_CHECKPOINT_MIN_MARGIN: usize = 16;
const SMALL_CHECKPOINT_STRIDE_LIMIT: usize = 256;
const UNSEEDED_FAST_CHECKPOINT_LIMIT: usize = 31;

enum Residual {
    Small(Vec<i128>),
    Big(Vec<num_bigint::BigInt>),
}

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
        Some(small) => Residual::Small(small),
        None => Residual::Big(spec.rhs.to_vec()),
    };
    let mut digits: Vec<Vec<u64>> = Vec::new();
    let mut p_powers = vec![spec.p_big.clone()];
    let mut r_p = vec![0_u64; spec.unknowns];
    let mut work = vec![0_u64; spec.unknowns];
    let hint_digits_len = spec
        .hint_den
        .map(|hint| digits::to_base_p::<P>(hint, spec.p_big).len().max(1));

    for step in 0..spec.max_steps {
        if is_aborted(spec.abort) {
            return None;
        }
        match &residual {
            Residual::Small(small) => {
                for (slot, &rem) in r_p.iter_mut().zip(small) {
                    *slot = mod_p_i128::<P>(rem);
                }
            }
            Residual::Big(big) => {
                for (slot, rem) in r_p.iter_mut().zip(big) {
                    *slot = mod_p::<P>(rem, spec.p_big)?;
                }
            }
        }

        let mut d = vec![0_u64; spec.unknowns];
        solve(&r_p, &mut work, &mut d)?;

        let all_zero = update_residual_i64::<P>(&mut residual, rows, &d, spec.p_big)?;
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

fn update_residual_i64<P: modular::PrimeSpec>(
    residual: &mut Residual,
    rows: &[Vec<(u32, i64)>],
    d: &[u64],
    p_big: &num_bigint::BigInt,
) -> Option<bool> {
    if let Residual::Small(small) = residual {
        let mut overflow_at = None;
        let mut all_zero = true;
        for (idx, (r_i, row)) in small.iter_mut().zip(rows).enumerate() {
            let mut acc = *r_i;
            let mut ok = true;
            for &(col, coeff) in row {
                let d_j = *d.get(col as usize)?;
                if d_j == 0 {
                    continue;
                }
                if let Some(prod) = i128::from(coeff).checked_mul(i128::from(d_j))
                    && let Some(next) = acc.checked_sub(prod)
                {
                    acc = next;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                overflow_at = Some(idx);
                break;
            }
            let (q, rem) = digits::div_rem_p::<P>(acc.unsigned_abs());
            if rem != 0 {
                return None;
            }
            let q_i128 = i128::try_from(q).ok()?;
            let next_r = if acc < 0 { -q_i128 } else { q_i128 };
            *r_i = next_r;
            if next_r != 0 {
                all_zero = false;
            }
        }
        let Some(start) = overflow_at else {
            return Some(all_zero);
        };
        let mut big: Vec<num_bigint::BigInt> =
            small.iter().map(|&v| num_bigint::BigInt::from(v)).collect();
        for (r_i, row) in big.get_mut(start..)?.iter_mut().zip(rows.get(start..)?) {
            subtract_row_i64::<P>(r_i, row, d, p_big)?;
        }
        let big_zero = big.iter().all(num_bigint::BigInt::is_zero);
        *residual = Residual::Big(big);
        return Some(big_zero);
    }

    if let Residual::Big(big) = residual {
        let mut all_zero = true;
        for (r_i, row) in big.iter_mut().zip(rows) {
            subtract_row_i64::<P>(r_i, row, d, p_big)?;
            if !r_i.is_zero() {
                all_zero = false;
            }
        }
        return Some(all_zero);
    }

    None
}

fn subtract_row_i64<P: modular::PrimeSpec>(
    r_i: &mut num_bigint::BigInt,
    row: &[(u32, i64)],
    d: &[u64],
    p_big: &num_bigint::BigInt,
) -> Option<()> {
    let mut small_sum = 0_i128;
    for &(col, coeff) in row {
        let d_j = *d.get(col as usize)?;
        if d_j == 0 {
            continue;
        }
        if let Some(prod) = i128::from(coeff).checked_mul(i128::from(d_j))
            && let Some(sum) = small_sum.checked_add(prod)
        {
            small_sum = sum;
        } else {
            *r_i -= num_bigint::BigInt::from(coeff) * num_bigint::BigInt::from(d_j);
        }
    }
    if small_sum != 0 {
        *r_i -= num_bigint::BigInt::from(small_sum);
    }
    divide_exact_p::<P>(r_i, p_big)
}

pub(super) fn lift_big_rows<P: modular::PrimeSpec>(
    spec: &LiftSpec<'_>,
    rows: &[Vec<(u32, num_bigint::BigInt)>],
    solve: impl Fn(&[u64], &mut [u64], &mut [u64]) -> Option<()>,
) -> Option<super::ScaledSolution> {
    let mut r = spec.rhs.to_vec();
    let mut digits: Vec<Vec<u64>> = Vec::new();
    let mut p_powers = vec![spec.p_big.clone()];
    let mut r_p = vec![0_u64; spec.unknowns];
    let mut work = vec![0_u64; spec.unknowns];

    for step in 0..spec.max_steps {
        if is_aborted(spec.abort) {
            return None;
        }
        for (slot, rem) in r_p.iter_mut().zip(&r) {
            *slot = mod_p::<P>(rem, spec.p_big)?;
        }
        let mut d = vec![0_u64; spec.unknowns];
        solve(&r_p, &mut work, &mut d)?;

        for (r_i, row) in r.iter_mut().zip(rows) {
            let mut small_sum = 0_i128;
            for (col, coeff) in row {
                let d_j = *d.get(*col as usize)?;
                if d_j == 0 {
                    continue;
                }
                if let Some(c_i64) = coeff.to_i64()
                    && let Some(prod) = i128::from(c_i64).checked_mul(i128::from(d_j))
                    && let Some(sum) = small_sum.checked_add(prod)
                {
                    small_sum = sum;
                } else {
                    *r_i -= coeff * num_bigint::BigInt::from(d_j);
                }
            }
            if small_sum != 0 {
                *r_i -= num_bigint::BigInt::from(small_sum);
            }
            divide_exact_p::<P>(r_i, spec.p_big)?;
        }
        digits.push(d);

        if r.iter().all(num_bigint::BigInt::is_zero) {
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

fn divide_exact_p<P: modular::PrimeSpec>(
    r_i: &mut num_bigint::BigInt,
    p_big: &num_bigint::BigInt,
) -> Option<()> {
    if let Some(val) = r_i.to_i128() {
        let (q, rem) = digits::div_rem_p::<P>(val.unsigned_abs());
        if rem != 0 {
            return None;
        }
        let q_i128 = i128::try_from(q).ok()?;
        *r_i = num_bigint::BigInt::from(if val < 0 { -q_i128 } else { q_i128 });
    } else {
        if !(&*r_i % p_big).is_zero() {
            return None;
        }
        *r_i = &*r_i / p_big;
    }

    Some(())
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
    let stride = if base <= SMALL_CHECKPOINT_STRIDE_LIMIT {
        base / 2
    } else {
        base / 4
    };
    (k - base).is_multiple_of(stride)
}

fn verify_integer_i64(
    rows: &[Vec<(u32, i64)>],
    rhs: &[num_bigint::BigInt],
    x: &[num_bigint::BigInt],
) -> bool {
    for (row, target) in rows.iter().zip(rhs) {
        let mut lhs = num_bigint::BigInt::zero();
        for &(col, coeff) in row {
            let Some(val) = x.get(col as usize) else {
                return false;
            };
            if !val.is_zero() {
                lhs += val * coeff;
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
    for (row, target) in rows.iter().zip(rhs) {
        let mut lhs = num_bigint::BigInt::zero();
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
                val => lhs += num * val,
            }
        }
        let matches = if target.is_zero() {
            lhs.is_zero()
        } else if target.is_one() {
            lhs == *common_den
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
    for (row, target) in rows.iter().zip(rhs) {
        let mut lhs = num_bigint::BigInt::zero();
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
    for (row, target) in rows.iter().zip(rhs) {
        let mut lhs = num_bigint::BigInt::zero();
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
    let rem = modular::fold_u128::<P>(value.unsigned_abs());
    if value < 0 && rem != 0 {
        P::PRIME - rem
    } else {
        rem
    }
}

pub(super) fn mod_p<P: modular::PrimeSpec>(
    value: &num_bigint::BigInt,
    p_big: &num_bigint::BigInt,
) -> Option<u64> {
    if let Some(signed) = value.to_i128() {
        return Some(mod_p_i128::<P>(signed));
    }
    let rem = value % p_big;
    let signed = rem.to_i64()?;
    let adjusted = if signed < 0 {
        signed + i64::try_from(P::PRIME).ok()?
    } else {
        signed
    };

    u64::try_from(adjusted).ok()
}
