//! Exact rational linear system solving by p-adic lifting and Wang rational reconstruction.
//!
//! Solves square integer linear systems `A x = b` (and primal/transpose pairs `B x = b`, `B^T y = c`
//! from a single modular LU factorization) modulo the Mersenne prime `P = 2^61 - 1`, verifying
//! nonsingularity (`det(A) != 0 mod P`) and exact fraction-free row agreement before returning.
//!
//! # References
//!
//! - John D. Dixon (1982), "Exact solution of linear equations using p-adic expansions",
//!   Numerische Mathematik 40(1):137-141.
//! - Paul S. Wang (1981), "A p-adic algorithm for univariate partial fractions", Proc. SYMSAC '81,
//!   ACM, pp. 212-217.
//! - Harry M. Markowitz (1957), "The elimination form of the inverse and its application to linear
//!   programming", Management Science 3(3):255-269.
//! - Derrick H. Lehmer (1938), "Euclid's algorithm for large numbers", The American Mathematical
//!   Monthly 45(4):227-233.

mod digits;
mod modular;
mod reconstruct;

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

const MAX_STEPS: usize = 1024;

/// Exact rational solution vector `(numerators, common_denominator)` with `common_denominator > 0`.
pub type ScaledSolution = (Vec<BigInt>, BigInt);

/// Paired primal (`B x = b`) and transpose (`B^T y = c`) solutions sharing one modular LU factor.
pub type ScaledPair = (ScaledSolution, ScaledSolution);

/// Mersenne prime `P = 2^61 - 1` used for modular factorization and p-adic lifting.
pub const PRIME: u64 = modular::PRIME;

enum Residual {
    Small(Vec<i128>),
    Big(Vec<BigInt>),
}

/// Solves `A x = b` over the rationals where every coefficient and RHS is an exact [`BigInt`],
/// returning `(numerators, common_denominator)` with `common_denominator > 0` after exact
/// fraction-free verification.
///
/// Automatically dispatches to the `i64` fast path when every matrix coefficient fits in `i64`.
/// Returns `None` if the dimensions are invalid, any pivot vanishes modulo `2^61 - 1`, or lifting
/// exceeds 1,024 p-adic steps so the caller can fall back to exact rational elimination.
pub fn solve_bigint_scaled(
    unknowns: usize,
    rows: &[Vec<(usize, BigInt)>],
    rhs: &[BigInt],
) -> Option<ScaledSolution> {
    if unknowns == 0 || rows.len() != unknowns || rhs.len() != unknowns {
        return None;
    }

    let p_big = BigInt::from(modular::PRIME);
    let mut int_rows = Vec::with_capacity(unknowns);
    let mut rows_mod = Vec::with_capacity(unknowns);
    let mut all_i64 = true;

    for row in rows {
        let mut int_row = Vec::with_capacity(row.len());
        let mut row_mod = Vec::with_capacity(row.len());
        for (col, val) in row {
            if *col >= unknowns {
                return None;
            }
            let col_u32 = u32::try_from(*col).ok()?;
            if val.to_i64().is_none() {
                all_i64 = false;
            }
            let v_mod = mod_p(val, &p_big)?;
            if v_mod != 0 {
                row_mod.push((col_u32, v_mod));
            }
            int_row.push((col_u32, val.clone()));
        }
        int_rows.push(int_row);
        rows_mod.push(row_mod);
    }

    let factor = modular::Factor::build(unknowns, rows_mod)?;
    if all_i64 {
        let small_rows: Vec<Vec<(u32, i64)>> = int_rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(col, val)| Some((*col, val.to_i64()?)))
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()?;
        return lift_i64_rows(unknowns, &small_rows, rhs, &p_big, None, |r_p, z, d| {
            factor.solve_into(r_p, z, d)
        });
    }

    lift_big_rows(unknowns, &int_rows, rhs, &p_big, |r_p, z, d| {
        factor.solve_into(r_p, z, d)
    })
}

/// Solves `A x = b` over the rationals for sparse `i64` matrix rows and [`BigInt`] RHS,
/// returning `(numerators, common_denominator)` with `common_denominator > 0`.
pub fn solve_i64_scaled(
    unknowns: usize,
    rows: &[Vec<(u32, i64)>],
    rhs: &[BigInt],
) -> Option<ScaledSolution> {
    if unknowns == 0 || rows.len() != unknowns || rhs.len() != unknowns {
        return None;
    }

    let mut rows_mod = Vec::with_capacity(unknowns);
    for row in rows {
        let mut row_mod = Vec::with_capacity(row.len());
        for &(col, val) in row {
            if (col as usize) >= unknowns {
                return None;
            }
            let v_mod = mod_p_i64(val);
            if v_mod != 0 {
                row_mod.push((col, v_mod));
            }
        }
        rows_mod.push(row_mod);
    }

    let p_big = BigInt::from(modular::PRIME);
    let factor = modular::Factor::build(unknowns, rows_mod)?;
    lift_i64_rows(unknowns, rows, rhs, &p_big, None, |r_p, z, d| {
        factor.solve_into(r_p, z, d)
    })
}

/// Solves `A x = b` given rational equations when every coefficient and RHS is integral, returning
/// `None` if any entry is non-integer, singular modulo `2^61 - 1`, or exceeds the step cap.
pub fn solve_rational_equations_scaled(
    unknowns: usize,
    equations: &[(BTreeMap<usize, BigRational>, BigRational)],
) -> Option<ScaledSolution> {
    if unknowns == 0 || equations.len() != unknowns {
        return None;
    }

    let mut int_rows = Vec::with_capacity(unknowns);
    let mut rhs = Vec::with_capacity(unknowns);
    for (coeffs, target) in equations {
        if !target.is_integer() {
            return None;
        }
        let mut row = Vec::with_capacity(coeffs.len());
        for (&col, val) in coeffs {
            if !val.is_integer() {
                return None;
            }
            row.push((col, val.numer().clone()));
        }
        int_rows.push(row);
        rhs.push(target.numer().clone());
    }

    solve_bigint_scaled(unknowns, &int_rows, &rhs)
}

/// Solves both `B x = b` and `B^T y = c` from a single sparse modular LU factorization of `B`,
/// seeding the dual reconstruction with the primal denominator hint.
pub fn solve_pair_i64_scaled(
    unknowns: usize,
    primal_rows: &[Vec<(u32, i64)>],
    primal_rhs: &[BigInt],
    dual_rhs: &[BigInt],
) -> Option<ScaledPair> {
    if unknowns == 0
        || primal_rows.len() != unknowns
        || primal_rhs.len() != unknowns
        || dual_rhs.len() != unknowns
    {
        return None;
    }

    let mut rows_mod = Vec::with_capacity(unknowns);
    for row in primal_rows {
        let mut row_mod = Vec::with_capacity(row.len());
        for &(col, val) in row {
            let v_mod = mod_p_i64(val);
            if v_mod != 0 {
                row_mod.push((col, v_mod));
            }
        }
        rows_mod.push(row_mod);
    }

    let p_big = BigInt::from(modular::PRIME);
    let factor = modular::Factor::build(unknowns, rows_mod)?;
    let primal = lift_i64_rows(
        unknowns,
        primal_rows,
        primal_rhs,
        &p_big,
        None,
        |r_p, z, d| factor.solve_into(r_p, z, d),
    )?;

    let mut dual_rows: Vec<Vec<(u32, i64)>> = vec![Vec::new(); unknowns];
    for (r, row) in primal_rows.iter().enumerate() {
        let r_u32 = u32::try_from(r).ok()?;
        for &(col, val) in row {
            dual_rows.get_mut(col as usize)?.push((r_u32, val));
        }
    }
    let hint_den = (!primal.1.is_one()).then_some(&primal.1);
    let dual = lift_i64_rows(
        unknowns,
        &dual_rows,
        dual_rhs,
        &p_big,
        hint_den,
        |r_p, z, d| factor.solve_transpose_into(r_p, z, d),
    )?;

    Some((primal, dual))
}

fn lift_i64_rows(
    unknowns: usize,
    rows: &[Vec<(u32, i64)>],
    rhs: &[BigInt],
    p_big: &BigInt,
    hint_den: Option<&BigInt>,
    solve: impl Fn(&[u64], &mut [u64], &mut [u64]) -> Option<()>,
) -> Option<(Vec<BigInt>, BigInt)> {
    let mut residual = match rhs.iter().map(BigInt::to_i128).collect::<Option<Vec<_>>>() {
        Some(small) => Residual::Small(small),
        None => Residual::Big(rhs.to_vec()),
    };
    let mut digits: Vec<Vec<u64>> = Vec::new();
    let mut p_powers = vec![p_big.clone()];
    let mut r_p = vec![0_u64; unknowns];
    let mut work = vec![0_u64; unknowns];
    let hint_digits_len = hint_den.map(|hint| (hint.bits() as usize).div_ceil(61));

    for step in 0..MAX_STEPS {
        match &residual {
            Residual::Small(small) => {
                for (slot, &rem) in r_p.iter_mut().zip(small) {
                    *slot = mod_p_i128(rem);
                }
            }
            Residual::Big(big) => {
                for (slot, rem) in r_p.iter_mut().zip(big) {
                    *slot = mod_p(rem, p_big)?;
                }
            }
        }

        let mut d = vec![0_u64; unknowns];
        solve(&r_p, &mut work, &mut d)?;

        let all_zero = update_residual_i64(&mut residual, rows, &d, p_big)?;
        digits.push(d);

        if all_zero {
            digits::ensure_p_powers(digits.len(), &mut p_powers);
            let x_int: Vec<BigInt> = (0..unknowns)
                .map(|col| digits::eval_coord(&digits, col, &p_powers))
                .collect();
            if verify_integer_i64(rows, rhs, &x_int) {
                return Some((x_int, BigInt::one()));
            }
        }

        if let (Some(hint), Some(h_len)) = (hint_den, hint_digits_len) {
            let k = step + 1;
            if h_len >= 8
                && (k == h_len + 16 || k == h_len + 32 || k == h_len + 64 || k == h_len + 128)
                && let Some(scaled) = reconstruct::reconstruct_with_hint(
                    unknowns,
                    &digits,
                    &mut p_powers,
                    p_big,
                    hint,
                    h_len,
                )
                && verify_common_den_i64(rows, rhs, &scaled.0, &scaled.1)
            {
                return Some(scaled);
            }
        }

        if is_checkpoint(step)
            && should_try_reconstruct(step, hint_den)
            && let Some(scaled) =
                reconstruct::reconstruct_scaled(unknowns, &digits, &mut p_powers, p_big, hint_den)
            && verify_common_den_i64(rows, rhs, &scaled.0, &scaled.1)
        {
            return Some(scaled);
        }
    }

    None
}

fn update_residual_i64(
    residual: &mut Residual,
    rows: &[Vec<(u32, i64)>],
    d: &[u64],
    p_big: &BigInt,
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
            let (q, rem) = digits::div_rem_mersenne(acc.unsigned_abs());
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
        let mut big: Vec<BigInt> = small.iter().map(|&v| BigInt::from(v)).collect();
        for (r_i, row) in big.get_mut(start..)?.iter_mut().zip(rows.get(start..)?) {
            subtract_row_i64(r_i, row, d, p_big)?;
        }
        let big_zero = big.iter().all(BigInt::is_zero);
        *residual = Residual::Big(big);
        return Some(big_zero);
    }

    if let Residual::Big(big) = residual {
        let mut all_zero = true;
        for (r_i, row) in big.iter_mut().zip(rows) {
            subtract_row_i64(r_i, row, d, p_big)?;
            if !r_i.is_zero() {
                all_zero = false;
            }
        }
        return Some(all_zero);
    }

    None
}

fn subtract_row_i64(r_i: &mut BigInt, row: &[(u32, i64)], d: &[u64], p_big: &BigInt) -> Option<()> {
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
            *r_i -= BigInt::from(coeff) * BigInt::from(d_j);
        }
    }
    if small_sum != 0 {
        *r_i -= BigInt::from(small_sum);
    }
    divide_exact_p(r_i, p_big)
}

fn lift_big_rows(
    unknowns: usize,
    rows: &[Vec<(u32, BigInt)>],
    rhs: &[BigInt],
    p_big: &BigInt,
    solve: impl Fn(&[u64], &mut [u64], &mut [u64]) -> Option<()>,
) -> Option<(Vec<BigInt>, BigInt)> {
    let mut r = rhs.to_vec();
    let mut digits: Vec<Vec<u64>> = Vec::new();
    let mut p_powers = vec![p_big.clone()];
    let mut r_p = vec![0_u64; unknowns];
    let mut work = vec![0_u64; unknowns];

    for step in 0..MAX_STEPS {
        for (slot, rem) in r_p.iter_mut().zip(&r) {
            *slot = mod_p(rem, p_big)?;
        }
        let mut d = vec![0_u64; unknowns];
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
                    *r_i -= coeff * BigInt::from(d_j);
                }
            }
            if small_sum != 0 {
                *r_i -= BigInt::from(small_sum);
            }
            divide_exact_p(r_i, p_big)?;
        }
        digits.push(d);

        if r.iter().all(BigInt::is_zero) {
            digits::ensure_p_powers(digits.len(), &mut p_powers);
            let x_int: Vec<BigInt> = (0..unknowns)
                .map(|col| digits::eval_coord(&digits, col, &p_powers))
                .collect();
            if verify_integer_big(rows, rhs, &x_int) {
                return Some((x_int, BigInt::one()));
            }
        }

        if is_checkpoint(step)
            && let Some(scaled) =
                reconstruct::reconstruct_scaled(unknowns, &digits, &mut p_powers, p_big, None)
            && verify_common_den_big(rows, rhs, &scaled.0, &scaled.1)
        {
            return Some(scaled);
        }
    }

    None
}

fn divide_exact_p(r_i: &mut BigInt, p_big: &BigInt) -> Option<()> {
    if let Some(val) = r_i.to_i128() {
        let (q, rem) = digits::div_rem_mersenne(val.unsigned_abs());
        if rem != 0 {
            return None;
        }
        let q_i128 = i128::try_from(q).ok()?;
        *r_i = BigInt::from(if val < 0 { -q_i128 } else { q_i128 });
    } else {
        if !(&*r_i % p_big).is_zero() {
            return None;
        }
        *r_i = &*r_i / p_big;
    }

    Some(())
}

fn should_try_reconstruct(step: usize, hint_den: Option<&BigInt>) -> bool {
    if step <= 31 {
        return true;
    }
    let Some(hint) = hint_den else {
        return true;
    };
    let bound_bits = ((step as u64 + 1).saturating_mul(61).saturating_sub(1)) / 2;
    hint.bits() <= bound_bits
}

fn is_checkpoint(step: usize) -> bool {
    const CHECKPOINTS: [usize; 30] = [
        0, 1, 2, 3, 5, 7, 11, 15, 23, 31, 47, 63, 95, 127, 191, 255, 383, 511, 575, 639, 703, 767,
        799, 831, 863, 895, 927, 959, 991, 1023,
    ];
    CHECKPOINTS.binary_search(&step).is_ok()
}

fn verify_integer_i64(rows: &[Vec<(u32, i64)>], rhs: &[BigInt], x: &[BigInt]) -> bool {
    for (row, target) in rows.iter().zip(rhs) {
        let mut lhs = BigInt::zero();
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

fn verify_common_den_i64(
    rows: &[Vec<(u32, i64)>],
    rhs: &[BigInt],
    nums: &[BigInt],
    common_den: &BigInt,
) -> bool {
    for (row, target) in rows.iter().zip(rhs) {
        let mut lhs = BigInt::zero();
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

fn verify_integer_big(rows: &[Vec<(u32, BigInt)>], rhs: &[BigInt], x: &[BigInt]) -> bool {
    for (row, target) in rows.iter().zip(rhs) {
        let mut lhs = BigInt::zero();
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
    rows: &[Vec<(u32, BigInt)>],
    rhs: &[BigInt],
    nums: &[BigInt],
    common_den: &BigInt,
) -> bool {
    for (row, target) in rows.iter().zip(rhs) {
        let mut lhs = BigInt::zero();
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
fn mod_p_i64(value: i64) -> u64 {
    mod_p_i128(i128::from(value))
}

#[inline]
fn mod_p_i128(value: i128) -> u64 {
    let rem = modular::fold_u128(value.unsigned_abs());
    if value < 0 && rem != 0 {
        modular::PRIME - rem
    } else {
        rem
    }
}

fn mod_p(value: &BigInt, p_big: &BigInt) -> Option<u64> {
    if let Some(signed) = value.to_i128() {
        return Some(mod_p_i128(signed));
    }
    let rem = value % p_big;
    let signed = rem.to_i64()?;
    let adjusted = if signed < 0 {
        signed + modular::PRIME as i64
    } else {
        signed
    };

    u64::try_from(adjusted).ok()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};

    use super::{digits, modular, reconstruct};
    use crate::rational;

    fn int(num: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(num))
    }

    fn int_big(num: i128) -> BigRational {
        BigRational::from_integer(BigInt::from(num))
    }

    // Minimal dense Gaussian elimination over BigRational for independent test cross-checking.
    fn solve_dense_rational(
        unknowns: usize,
        equations: &[(BTreeMap<usize, BigRational>, BigRational)],
    ) -> Option<Vec<BigRational>> {
        let mut mat: Vec<Vec<BigRational>> =
            vec![vec![BigRational::zero(); unknowns + 1]; unknowns];
        for (r, (coeffs, rhs)) in equations.iter().enumerate() {
            let row = mat.get_mut(r)?;
            for (&c, v) in coeffs {
                *row.get_mut(c)? = v.clone();
            }
            *row.get_mut(unknowns)? = rhs.clone();
        }
        for col in 0..unknowns {
            let pivot_row = (col..unknowns).find(|&r| {
                !mat.get(r)
                    .and_then(|row| row.get(col))
                    .is_none_or(BigRational::is_zero)
            })?;
            mat.swap(col, pivot_row);
            let pivot = mat.get(col)?.get(col)?.clone();
            for c in col..=unknowns {
                let val = mat.get(col)?.get(c)? / &pivot;
                *mat.get_mut(col)?.get_mut(c)? = val;
            }
            for r in 0..unknowns {
                if r == col {
                    continue;
                }
                let factor = mat.get(r)?.get(col)?.clone();
                if factor.is_zero() {
                    continue;
                }
                for c in col..=unknowns {
                    let sub = &factor * mat.get(col)?.get(c)?;
                    *mat.get_mut(r)?.get_mut(c)? -= sub;
                }
            }
        }
        let mut sol = Vec::with_capacity(unknowns);
        for r in 0..unknowns {
            sol.push(mat.get(r)?.get(unknowns)?.clone());
        }
        Some(sol)
    }

    #[test]
    fn dixon_matches_rational_on_small_negative_and_wide_denominators() {
        let scale = 1_000_000_000_000_i64;
        let rows = [
            ([(0, scale + 1), (1, -3), (2, 7), (3, -5), (4, 11)], -19_i64),
            ([(0, 2), (1, scale + 3), (2, -13), (3, 17), (4, -1)], 23),
            ([(0, -5), (1, 11), (2, scale + 7), (3, -19), (4, 3)], -31),
            ([(0, 7), (1, -13), (2, 23), (3, scale + 11), (4, -29)], 41),
            ([(0, -3), (1, 5), (2, -11), (3, 31), (4, scale + 13)], -47),
        ];
        let mut equations = Vec::new();
        let mut bigint_rows = Vec::new();
        let mut bigint_rhs = Vec::new();
        for (terms, rhs) in rows {
            let coeffs: BTreeMap<usize, BigRational> =
                terms.into_iter().map(|(c, v)| (c, int(v))).collect();
            equations.push((coeffs, int(rhs)));
            bigint_rows.push(
                terms
                    .into_iter()
                    .map(|(c, v)| (c, BigInt::from(v)))
                    .collect(),
            );
            bigint_rhs.push(BigInt::from(rhs));
        }
        let exact_sol = solve_dense_rational(5, &equations).unwrap();

        let (nums, den) = super::solve_rational_equations_scaled(5, &equations).unwrap();
        let dixon_sol = rational::Rational::to_rationals(&nums, &den);
        assert_eq!(dixon_sol, exact_sol);
        assert!(dixon_sol.iter().any(|v| v.denom().bits() > 128));

        let (b_nums, b_den) = super::solve_bigint_scaled(5, &bigint_rows, &bigint_rhs).unwrap();
        assert_eq!(rational::Rational::to_rationals(&b_nums, &b_den), exact_sol);

        let primal_rows: Vec<Vec<(u32, i64)>> = rows
            .iter()
            .map(|(terms, _)| terms.iter().map(|&(c, v)| (c as u32, v)).collect())
            .collect();
        let primal_rhs: Vec<BigInt> = rows.iter().map(|(_, rhs)| BigInt::from(*rhs)).collect();
        let dual_rhs: Vec<BigInt> = [13_i64, -7, 29, -11, 5]
            .into_iter()
            .map(BigInt::from)
            .collect();
        let ((p_nums, p_den), (d_nums, d_den)) =
            super::solve_pair_i64_scaled(5, &primal_rows, &primal_rhs, &dual_rhs).unwrap();
        assert_eq!(rational::Rational::to_rationals(&p_nums, &p_den), exact_sol);

        let mut dual_eqs = Vec::new();
        for (c, rhs_val) in dual_rhs.iter().enumerate() {
            let mut coeffs = BTreeMap::new();
            for (r, (terms, _)) in rows.iter().enumerate() {
                if let Some(&(_, v)) = terms.iter().find(|&&(col, _)| col == c) {
                    coeffs.insert(r, int(v));
                }
            }
            dual_eqs.push((coeffs, BigRational::from_integer(rhs_val.clone())));
        }
        let dual_expected = solve_dense_rational(5, &dual_eqs).unwrap();
        assert_eq!(
            rational::Rational::to_rationals(&d_nums, &d_den),
            dual_expected
        );
    }

    #[test]
    fn dixon_returns_none_on_singular_mod_p_truly_singular_and_fractional() {
        let p = i128::from(modular::PRIME);
        let equations = vec![
            (BTreeMap::from([(0, int_big(p)), (1, int(0))]), int(1)),
            (BTreeMap::from([(0, int(1)), (1, int(1))]), int(2)),
        ];
        assert_eq!(super::solve_rational_equations_scaled(2, &equations), None);

        let singular = vec![
            (BTreeMap::from([(0, int(2)), (1, int(4))]), int(6)),
            (BTreeMap::from([(0, int(1)), (1, int(2))]), int(3)),
        ];
        assert_eq!(super::solve_rational_equations_scaled(2, &singular), None);

        let fractional = vec![(
            BTreeMap::from([(0, BigRational::new(BigInt::from(1), BigInt::from(2)))]),
            int(1),
        )];
        assert_eq!(super::solve_rational_equations_scaled(1, &fractional), None);
    }

    #[test]
    fn mersenne_mul_mod_pk_and_try_small_centered_match_bigint_across_edge_cases() {
        let boundary = [
            0_u64,
            1,
            2,
            (1_u64 << 32) - 1,
            1_u64 << 60,
            modular::PRIME - 2,
            modular::PRIME - 1,
        ];
        for &a in &boundary {
            for &b in &boundary {
                let expected = ((u128::from(a) * u128::from(b)) % modular::P_U128) as u64;
                assert_eq!(modular::mul_mod(a, b), expected, "a={a}, b={b}");
            }
        }

        let p_big = BigInt::from(modular::PRIME);
        let max_d = modular::PRIME - 1;
        let test_denoms = [
            BigInt::one(),
            BigInt::from(2_u64),
            BigInt::from(modular::PRIME - 1),
            BigInt::from(modular::PRIME) + 7_u64,
            (BigInt::from(modular::PRIME) * BigInt::from(modular::PRIME))
                + BigInt::from(1234567_u64),
            p_big.pow(35) + BigInt::from(999_u64),
            p_big.pow(70) + BigInt::from(777_u64),
            p_big.pow(70) - BigInt::one(),
        ];

        for k in [1_usize, 2, 16, 64, 130] {
            let mut p_powers = vec![p_big.clone()];
            let modulus = digits::modulus_pow(k, &mut p_powers);
            let bound = (&modulus >> 1_u32).sqrt();
            let bound_len = digits::to_base_p(&bound, &p_big).len().max(1);

            let digits_vec: Vec<Vec<u64>> = (0..k)
                .map(|step| {
                    vec![
                        max_d,
                        if step % 3 == 0 {
                            max_d
                        } else {
                            (step as u64 * 17 + 5) % modular::PRIME
                        },
                        if step == 0 { 1 } else { 0 },
                    ]
                })
                .collect();

            for den in &test_denoms {
                let den_digits = digits::to_base_p(den, &p_big);
                if den_digits.len() > k {
                    continue;
                }
                let mut col_rev = vec![0_u64; k];
                let mut out = vec![0_u64; k];
                for col in 0..3 {
                    digits::gather_col_digits_rev(&digits_vec, col, &mut col_rev);
                    digits::mul_mod_pk(&col_rev, &den_digits, &mut out);
                    let got = digits::eval_slice(&out, &p_powers);
                    let expected =
                        (digits::eval_coord(&digits_vec, col, &p_powers) * den) % &modulus;
                    assert_eq!(got, expected, "k={k}, col={col}");
                }
                let mut empty_out = vec![1_u64; k];
                digits::mul_mod_pk(&col_rev, &[], &mut empty_out);
                assert!(empty_out.iter().all(|&d| d == 0));
            }

            let samples = [
                BigInt::zero(),
                BigInt::one(),
                BigInt::from(-1_i64),
                bound.clone(),
                -&bound,
                &bound + BigInt::one(),
                -(&bound + BigInt::one()),
                &p_big - BigInt::one(),
                -&p_big,
            ];
            let half = &modulus >> 1_u32;
            let mut scratch = Vec::with_capacity(bound_len);
            for sample in &samples {
                let u_big = ((sample % &modulus) + &modulus) % &modulus;
                let mut u_digits = digits::to_base_p(&u_big, &p_big);
                u_digits.resize(k, 0);
                assert_eq!(
                    super::mod_p(&(BigInt::from(modular::PRIME) * 3 + 7), &p_big),
                    Some(7)
                );
                let got = reconstruct::try_small_centered(
                    &u_digits,
                    &bound,
                    bound_len,
                    &p_powers,
                    &mut scratch,
                );
                let expected_centered = if u_big > half {
                    &u_big - &modulus
                } else {
                    u_big
                };
                let expected = if expected_centered.abs() <= bound {
                    Some(expected_centered)
                } else {
                    None
                };
                assert_eq!(got, expected, "k={k}, sample={sample}");
            }
        }
    }

    #[test]
    fn solve_pair_handles_sparse_permuted_nonsymmetric_system_with_cancellation() {
        let primal_rows: Vec<Vec<(u32, i64)>> = vec![
            vec![(2, 3), (5, -2)],
            vec![(0, 1), (2, 2), (3, 4)],
            vec![(0, 2), (2, 4), (3, 5), (4, -3)],
            vec![(1, 5)],
            vec![(3, -1), (4, 2), (6, 7)],
            vec![(4, 3), (5, 4), (6, -2), (7, 1)],
            vec![(1, -2), (5, 1), (7, 6)],
            vec![(0, 4), (6, 3), (7, -5)],
        ];
        let primal_rhs: Vec<BigInt> = [7_i64, -11, 13, 15, -5, 19, -3, 23]
            .into_iter()
            .map(BigInt::from)
            .collect();
        let dual_rhs: Vec<BigInt> = [-9_i64, 4, 17, -6, 11, -13, 8, 2]
            .into_iter()
            .map(BigInt::from)
            .collect();

        let ((p_nums, p_den), (d_nums, d_den)) =
            super::solve_pair_i64_scaled(8, &primal_rows, &primal_rhs, &dual_rhs).unwrap();
        let primal_got = rational::Rational::to_rationals(&p_nums, &p_den);
        let dual_got = rational::Rational::to_rationals(&d_nums, &d_den);

        let primal_eqs: Vec<_> = primal_rows
            .iter()
            .zip(&primal_rhs)
            .map(|(row, rhs)| {
                let map = row.iter().map(|&(c, v)| (c as usize, int(v))).collect();
                (map, BigRational::from_integer(rhs.clone()))
            })
            .collect();
        assert_eq!(primal_got, solve_dense_rational(8, &primal_eqs).unwrap());

        let mut dual_eqs = Vec::new();
        for (c, rhs_val) in dual_rhs.iter().enumerate() {
            let mut map = BTreeMap::new();
            for (r, row) in primal_rows.iter().enumerate() {
                if let Some(&(_, v)) = row.iter().find(|&&(col, _)| col as usize == c) {
                    map.insert(r, int(v));
                }
            }
            dual_eqs.push((map, BigRational::from_integer(rhs_val.clone())));
        }
        assert_eq!(dual_got, solve_dense_rational(8, &dual_eqs).unwrap());
    }

    #[test]
    fn lehmer_wang_reconstruct_matches_euclidean_on_wide_moduli() {
        let p_big = BigInt::from(modular::PRIME);
        let mut p_powers = vec![p_big.clone()];
        let modulus = digits::modulus_pow(36, &mut p_powers);
        let bound = (&modulus >> 1_u32).sqrt();

        let euclid = |residue: &BigInt| -> Option<(BigInt, BigInt)> {
            let (mut r0, mut r1) = (modulus.clone(), residue.clone());
            let (mut t0, mut t1) = (BigInt::zero(), BigInt::one());
            while r1 > bound {
                let q = &r0 / &r1;
                let r2 = r0 - &q * &r1;
                let t2 = t0 - &q * &t1;
                r0 = r1;
                r1 = r2;
                t0 = t1;
                t1 = t2;
            }
            let (num, den) = if t1.is_negative() {
                (-r1, -t1)
            } else {
                (r1, t1)
            };
            if num.is_zero() || !den.is_positive() || den > bound || num.abs() > bound {
                None
            } else {
                Some((num, den))
            }
        };

        let cases: Vec<(BigInt, BigInt)> = vec![
            (BigInt::from(17_i64), BigInt::from(97_i64)),
            (
                BigInt::from(-123_456_789_i64),
                BigInt::from(987_654_321_i64),
            ),
            (
                (BigInt::one() << 400_u32) + 12345_u64,
                (BigInt::one() << 380_u32) + 67891_u64,
            ),
            (
                -((BigInt::one() << 900_u32) + 99991_u64),
                (BigInt::one() << 890_u32) + 104_729_u64,
            ),
        ];

        for (num, den) in cases {
            let (mut a, mut b) = (modulus.clone(), den.clone());
            let (mut t0, mut t1) = (BigInt::zero(), BigInt::one());
            while !b.is_zero() {
                let q = &a / &b;
                let r = a - &q * &b;
                let t = t0 - &q * &t1;
                a = b;
                b = r;
                t0 = t1;
                t1 = t;
            }
            assert!(a.is_one());
            let inv = ((t0 % &modulus) + &modulus) % &modulus;
            let residue = (((&num * &inv) % &modulus) + &modulus) % &modulus;
            assert_eq!(
                super::reconstruct::reconstruct(&residue, &modulus, &bound),
                euclid(&residue)
            );
        }

        let huge_res = (&modulus / 3_u32) + 1_u32;
        assert_eq!(
            super::reconstruct::reconstruct(&huge_res, &modulus, &bound),
            euclid(&huge_res)
        );
    }

    #[test]
    fn eval_slice_and_blocked_mul_match_bigint_across_leaf_and_chunk_boundaries() {
        let p_big = BigInt::from(modular::PRIME);
        let mut p_powers = vec![p_big.clone()];
        digits::ensure_p_powers(80, &mut p_powers);

        for len in [0_usize, 1, 2, 3, 4, 5, 31, 32, 33, 64, 65, 70] {
            let step_digits: Vec<u64> = (0..len)
                .map(|i| ((i as u64).wrapping_mul(1_000_000_007) + 19) % modular::PRIME)
                .collect();
            let mut expected = BigInt::zero();
            for &d in step_digits.iter().rev() {
                expected = expected * &p_big + BigInt::from(d);
            }
            assert_eq!(digits::eval_slice(&step_digits, &p_powers), expected);

            if len > 0 {
                let col_rev: Vec<u64> = step_digits.iter().copied().rev().collect();
                let den_digits: Vec<u64> = (0..len.min(70))
                    .map(|i| ((i as u64).wrapping_mul(65_537) + 3) % modular::PRIME)
                    .collect();
                let den_big = digits::eval_slice(&den_digits, &p_powers);
                let modulus = digits::modulus_pow(len, &mut p_powers);
                let mut out = vec![0_u64; len];
                digits::mul_mod_pk(&col_rev, &den_digits, &mut out);
                let got = digits::eval_slice(&out, &p_powers);
                assert_eq!(got, (&expected * &den_big) % &modulus, "len={len}");
            }
        }
    }

    #[test]
    fn modular_factor_chunked_dot_products_handle_wide_rows_above_64() {
        let n = 72_usize;
        let mut rows: Vec<Vec<(u32, u64)>> = Vec::with_capacity(n);
        for r in 0..n {
            let mut row = Vec::new();
            if r > 0 {
                row.push((0, (r as u64 * 7 + 1) % modular::PRIME));
            }
            for c in r..n {
                row.push((c as u32, ((r + c + 1) as u64 * 13) % modular::PRIME));
            }
            rows.push(row);
        }
        let factor = modular::Factor::build(n, rows.clone()).unwrap();
        let rhs: Vec<u64> = (0..n)
            .map(|i| ((i as u64).wrapping_mul(99_991) + 5) % modular::PRIME)
            .collect();
        let (mut work, mut x, mut y) = (vec![0_u64; n], vec![0_u64; n], vec![0_u64; n]);
        factor.solve_into(&rhs, &mut work, &mut x).unwrap();
        for (row, &expected) in rows.iter().zip(&rhs) {
            let mut acc = 0_u128;
            for &(c, v) in row {
                acc += u128::from(v) * u128::from(x.get(c as usize).copied().unwrap());
            }
            assert_eq!(modular::fold_u128(acc), expected);
        }
        factor
            .solve_transpose_into(&rhs, &mut work, &mut y)
            .unwrap();
        for (c, &expected) in rhs.iter().enumerate() {
            let mut acc = 0_u128;
            for (row, &y_r) in rows.iter().zip(&y) {
                if let Some(&(_, v)) = row.iter().find(|&&(col, _)| col as usize == c) {
                    acc += u128::from(v) * u128::from(y_r);
                }
            }
            assert_eq!(modular::fold_u128(acc), expected);
        }
    }

    #[test]
    fn asymmetric_wang_and_hint_seeded_reconstruct_recover_rationals_in_fewer_steps() {
        let p_big = BigInt::from(modular::PRIME);
        let mut p_powers = vec![p_big.clone()];

        let hint_den = p_big.pow(9) + BigInt::from(123_457_u64);
        let extra = BigInt::from(13_u64);
        let true_den = &hint_den * &extra;
        let true_nums = vec![
            BigInt::from(17_i64) * &extra,
            -(p_big.pow(8) + BigInt::from(999_u64)),
            BigInt::zero(),
            p_big.pow(7) * BigInt::from(3_u64) + BigInt::from(41_u64),
        ];

        let k = 24_usize;
        let modulus = digits::modulus_pow(k, &mut p_powers);

        let (mut a, mut b) = (modulus.clone(), true_den.clone());
        let (mut t0, mut t1) = (BigInt::zero(), BigInt::one());
        while !b.is_zero() {
            let q = &a / &b;
            let r = a - &q * &b;
            let t = t0 - &q * &t1;
            a = b;
            b = r;
            t0 = t1;
            t1 = t;
        }
        assert!(a.is_one());
        let inv = ((t0 % &modulus) + &modulus) % &modulus;

        let sub_bound = digits::modulus_pow(2, &mut p_powers);
        let num_bound = (&modulus >> 1_u32) / &sub_bound;
        let second_num = true_nums.get(1).unwrap();
        let sample_res = (((second_num * &hint_den * &inv) % &modulus) + &modulus) % &modulus;
        let (r_num, r_den) =
            super::reconstruct::reconstruct_bounded(&sample_res, &modulus, &num_bound, &sub_bound)
                .expect("asymmetric Wang should recover small extra denominator");
        assert_eq!(
            BigRational::new(r_num, r_den),
            BigRational::new(second_num.clone(), extra.clone())
        );

        let mut p_digits = vec![vec![0_u64; true_nums.len()]; k];
        for (col, num) in true_nums.iter().enumerate() {
            let residue = (((num * &inv) % &modulus) + &modulus) % &modulus;
            let col_digits = digits::to_base_p(&residue, &p_big);
            for (step, &d) in col_digits.iter().enumerate() {
                if let Some(row) = p_digits.get_mut(step)
                    && let Some(slot) = row.get_mut(col)
                {
                    *slot = d;
                }
            }
        }

        let hint_len = digits::to_base_p(&hint_den, &p_big).len();
        let (got_nums, got_den) = reconstruct::reconstruct_with_hint(
            true_nums.len(),
            &p_digits,
            &mut p_powers,
            &p_big,
            &hint_den,
            hint_len,
        )
        .expect("hint-seeded reconstruction should succeed");
        for (got_n, exp_n) in got_nums.iter().zip(&true_nums) {
            assert_eq!(
                BigRational::new(got_n.clone(), got_den.clone()),
                BigRational::new(exp_n.clone(), true_den.clone())
            );
        }

        let wrong_hint = p_big.pow(9) + BigInt::from(7_u64);
        assert!(
            reconstruct::reconstruct_with_hint(
                true_nums.len(),
                &p_digits,
                &mut p_powers,
                &p_big,
                &wrong_hint,
                hint_len,
            )
            .is_none()
        );
    }
}
