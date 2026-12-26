//! Exact rational linear system solving by p-adic lifting and Wang rational reconstruction.
//!
//! Solves square integer linear systems `A x = b` (and primal/transpose pairs `B x = b`, `B^T y = c`
//! from a single modular LU factorization) modulo the primary Mersenne prime `P = 2^61 - 1`,
//! falling back deterministically to the secondary 61-bit prime `P_2 = 2^61 - 31` whenever
//! `det(A) == 0 mod P`. Uses a deterministic Hadamard-derived step ceiling and verifies exact
//! fraction-free row agreement before returning.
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

mod bound;
mod digits;
mod lift;
mod modular;
mod reconstruct;

use std::sync::atomic::AtomicBool;

use num_traits::{One as _, ToPrimitive as _};

/// Exact rational solution vector `(numerators, common_denominator)` with `common_denominator > 0`.
pub type ScaledSolution = (Vec<num_bigint::BigInt>, num_bigint::BigInt);

/// Paired primal (`B x = b`) and transpose (`B^T y = c`) solutions sharing one modular LU factor.
pub type ScaledPair = (ScaledSolution, ScaledSolution);

enum PrimeOutcome<T> {
    Solved(T),
    SingularModP,
    Exhausted,
}

/// Solves `A x = b` over the rationals for [`num_bigint::BigInt`] coefficients and RHS with cooperative
/// cancellation through `abort`.
///
/// Returns `None` if `abort` is signaled, dimensions are invalid, the matrix is singular modulo
/// both primes, or lifting exceeds the adaptive Hadamard step cap.
pub fn solve_bigint_scaled_with(
    unknowns: usize,
    rows: &[Vec<(usize, num_bigint::BigInt)>],
    rhs: &[num_bigint::BigInt],
    abort: Option<&AtomicBool>,
) -> Option<ScaledSolution> {
    if lift::is_aborted(abort) || unknowns == 0 || rows.len() != unknowns || rhs.len() != unknowns {
        return None;
    }

    let mut all_i64 = true;
    for row in rows {
        for (col, val) in row {
            if *col >= unknowns {
                return None;
            }
            u32::try_from(*col).ok()?;
            if all_i64 && val.to_i64().is_none() {
                all_i64 = false;
            }
        }
    }

    if all_i64 {
        let mut small_rows: Vec<Vec<(u32, i64)>> = Vec::with_capacity(unknowns);
        for row in rows {
            if lift::is_aborted(abort) {
                return None;
            }
            let mut small_row = Vec::with_capacity(row.len());
            for (col, val) in row {
                small_row.push((u32::try_from(*col).ok()?, val.to_i64()?));
            }
            small_rows.push(small_row);
        }
        let max_steps = bound::compute_max_steps_i64(unknowns, &small_rows, rhs);
        return match solve_i64_with_prime::<modular::PrimaryPrime>(
            unknowns,
            &small_rows,
            rhs,
            max_steps,
            abort,
        ) {
            PrimeOutcome::Solved(sol) => Some(sol),
            PrimeOutcome::SingularModP => {
                match solve_i64_with_prime::<modular::SecondaryPrime>(
                    unknowns,
                    &small_rows,
                    rhs,
                    max_steps,
                    abort,
                ) {
                    PrimeOutcome::Solved(sol) => Some(sol),
                    PrimeOutcome::SingularModP | PrimeOutcome::Exhausted => None,
                }
            }
            PrimeOutcome::Exhausted => None,
        };
    }

    let mut int_rows = Vec::with_capacity(unknowns);
    for row in rows {
        if lift::is_aborted(abort) {
            return None;
        }
        let mut int_row = Vec::with_capacity(row.len());
        for (col, val) in row {
            int_row.push((u32::try_from(*col).ok()?, val.clone()));
        }
        int_rows.push(int_row);
    }

    let max_steps = bound::compute_max_steps_big(unknowns, &int_rows, rhs);
    match solve_big_with_prime::<modular::PrimaryPrime>(unknowns, &int_rows, rhs, max_steps, abort)
    {
        PrimeOutcome::Solved(sol) => Some(sol),
        PrimeOutcome::SingularModP => {
            match solve_big_with_prime::<modular::SecondaryPrime>(
                unknowns, &int_rows, rhs, max_steps, abort,
            ) {
                PrimeOutcome::Solved(sol) => Some(sol),
                PrimeOutcome::SingularModP | PrimeOutcome::Exhausted => None,
            }
        }
        PrimeOutcome::Exhausted => None,
    }
}

/// Solves `A x = b` over the rationals for sparse `i64` matrix rows and [`num_bigint::BigInt`] RHS with
/// cooperative cancellation through `abort`.
pub fn solve_i64_scaled_with(
    unknowns: usize,
    rows: &[Vec<(u32, i64)>],
    rhs: &[num_bigint::BigInt],
    abort: Option<&AtomicBool>,
) -> Option<ScaledSolution> {
    if lift::is_aborted(abort) || unknowns == 0 || rows.len() != unknowns || rhs.len() != unknowns {
        return None;
    }
    for row in rows {
        for &(col, _) in row {
            if (col as usize) >= unknowns {
                return None;
            }
        }
    }

    let max_steps = bound::compute_max_steps_i64(unknowns, rows, rhs);
    match solve_i64_with_prime::<modular::PrimaryPrime>(unknowns, rows, rhs, max_steps, abort) {
        PrimeOutcome::Solved(sol) => Some(sol),
        PrimeOutcome::SingularModP => {
            match solve_i64_with_prime::<modular::SecondaryPrime>(
                unknowns, rows, rhs, max_steps, abort,
            ) {
                PrimeOutcome::Solved(sol) => Some(sol),
                PrimeOutcome::SingularModP | PrimeOutcome::Exhausted => None,
            }
        }
        PrimeOutcome::Exhausted => None,
    }
}

/// Solves both `B x = b` and `B^T y = c` from a single sparse modular LU factorization of `B` with
/// cooperative cancellation through `abort`.
pub fn solve_pair_i64_scaled_with(
    unknowns: usize,
    primal_rows: &[Vec<(u32, i64)>],
    primal_rhs: &[num_bigint::BigInt],
    dual_rhs: &[num_bigint::BigInt],
    abort: Option<&AtomicBool>,
) -> Option<ScaledPair> {
    if lift::is_aborted(abort)
        || unknowns == 0
        || primal_rows.len() != unknowns
        || primal_rhs.len() != unknowns
        || dual_rhs.len() != unknowns
    {
        return None;
    }
    for row in primal_rows {
        for &(col, _) in row {
            if (col as usize) >= unknowns {
                return None;
            }
        }
    }

    let primal_max_steps = bound::compute_max_steps_i64(unknowns, primal_rows, primal_rhs);
    match solve_pair_with_prime::<modular::PrimaryPrime>(
        unknowns,
        primal_rows,
        primal_rhs,
        dual_rhs,
        primal_max_steps,
        abort,
    ) {
        PrimeOutcome::Solved(pair) => Some(pair),
        PrimeOutcome::SingularModP => {
            match solve_pair_with_prime::<modular::SecondaryPrime>(
                unknowns,
                primal_rows,
                primal_rhs,
                dual_rhs,
                primal_max_steps,
                abort,
            ) {
                PrimeOutcome::Solved(pair) => Some(pair),
                PrimeOutcome::SingularModP | PrimeOutcome::Exhausted => None,
            }
        }
        PrimeOutcome::Exhausted => None,
    }
}

fn solve_i64_with_prime<P: modular::PrimeSpec>(
    unknowns: usize,
    rows: &[Vec<(u32, i64)>],
    rhs: &[num_bigint::BigInt],
    max_steps: usize,
    abort: Option<&AtomicBool>,
) -> PrimeOutcome<ScaledSolution> {
    if lift::is_aborted(abort) {
        return PrimeOutcome::Exhausted;
    }
    let rows_mod = build_rows_mod_i64::<P>(unknowns, rows);
    let Some(factor) = modular::Factor::build::<P>(unknowns, rows_mod, abort) else {
        return if lift::is_aborted(abort) {
            PrimeOutcome::Exhausted
        } else {
            PrimeOutcome::SingularModP
        };
    };
    let p_big = num_bigint::BigInt::from(P::PRIME);
    let spec = lift::LiftSpec {
        unknowns,
        rhs,
        p_big: &p_big,
        hint_den: None,
        max_steps,
        abort,
    };
    match lift::lift_i64_rows::<P>(&spec, rows, |r_p, z, d| factor.solve_into::<P>(r_p, z, d)) {
        Some(sol) => PrimeOutcome::Solved(sol),
        None => PrimeOutcome::Exhausted,
    }
}

fn solve_big_with_prime<P: modular::PrimeSpec>(
    unknowns: usize,
    rows: &[Vec<(u32, num_bigint::BigInt)>],
    rhs: &[num_bigint::BigInt],
    max_steps: usize,
    abort: Option<&AtomicBool>,
) -> PrimeOutcome<ScaledSolution> {
    if lift::is_aborted(abort) {
        return PrimeOutcome::Exhausted;
    }
    let p_big = num_bigint::BigInt::from(P::PRIME);
    let Some(rows_mod) = build_rows_mod_big::<P>(unknowns, rows, &p_big) else {
        return PrimeOutcome::Exhausted;
    };
    let Some(factor) = modular::Factor::build::<P>(unknowns, rows_mod, abort) else {
        return if lift::is_aborted(abort) {
            PrimeOutcome::Exhausted
        } else {
            PrimeOutcome::SingularModP
        };
    };
    let spec = lift::LiftSpec {
        unknowns,
        rhs,
        p_big: &p_big,
        hint_den: None,
        max_steps,
        abort,
    };
    match lift::lift_big_rows::<P>(&spec, rows, |r_p, z, d| factor.solve_into::<P>(r_p, z, d)) {
        Some(sol) => PrimeOutcome::Solved(sol),
        None => PrimeOutcome::Exhausted,
    }
}

fn solve_pair_with_prime<P: modular::PrimeSpec>(
    unknowns: usize,
    primal_rows: &[Vec<(u32, i64)>],
    primal_rhs: &[num_bigint::BigInt],
    dual_rhs: &[num_bigint::BigInt],
    primal_max_steps: usize,
    abort: Option<&AtomicBool>,
) -> PrimeOutcome<ScaledPair> {
    if lift::is_aborted(abort) {
        return PrimeOutcome::Exhausted;
    }
    let rows_mod = build_rows_mod_i64::<P>(unknowns, primal_rows);
    let Some(factor) = modular::Factor::build::<P>(unknowns, rows_mod, abort) else {
        return if lift::is_aborted(abort) {
            PrimeOutcome::Exhausted
        } else {
            PrimeOutcome::SingularModP
        };
    };
    let p_big = num_bigint::BigInt::from(P::PRIME);
    let primal_spec = lift::LiftSpec {
        unknowns,
        rhs: primal_rhs,
        p_big: &p_big,
        hint_den: None,
        max_steps: primal_max_steps,
        abort,
    };
    let Some(primal) = lift::lift_i64_rows::<P>(&primal_spec, primal_rows, |r_p, z, d| {
        factor.solve_into::<P>(r_p, z, d)
    }) else {
        return PrimeOutcome::Exhausted;
    };

    let mut dual_rows: Vec<Vec<(u32, i64)>> = vec![Vec::new(); unknowns];
    for (r, row) in primal_rows.iter().enumerate() {
        let Ok(r_u32) = u32::try_from(r) else {
            return PrimeOutcome::Exhausted;
        };
        for &(col, val) in row {
            let Some(dst) = dual_rows.get_mut(col as usize) else {
                return PrimeOutcome::Exhausted;
            };
            dst.push((r_u32, val));
        }
    }
    let dual_max_steps = bound::compute_max_steps_i64(unknowns, &dual_rows, dual_rhs);
    let hint_den = (!primal.1.is_one()).then_some(&primal.1);
    let dual_spec = lift::LiftSpec {
        unknowns,
        rhs: dual_rhs,
        p_big: &p_big,
        hint_den,
        max_steps: dual_max_steps,
        abort,
    };
    let Some(dual) = lift::lift_i64_rows::<P>(&dual_spec, &dual_rows, |r_p, z, d| {
        factor.solve_transpose_into::<P>(r_p, z, d)
    }) else {
        return PrimeOutcome::Exhausted;
    };

    PrimeOutcome::Solved((primal, dual))
}

fn build_rows_mod_i64<P: modular::PrimeSpec>(
    unknowns: usize,
    rows: &[Vec<(u32, i64)>],
) -> Vec<Vec<(u32, u64)>> {
    let mut rows_mod = Vec::with_capacity(unknowns);
    for row in rows {
        let mut row_mod = Vec::with_capacity(row.len());
        let mut prev_col: Option<u32> = None;
        let mut sorted_unique = true;
        for &(col, val) in row {
            if prev_col.is_some_and(|p| p >= col) {
                sorted_unique = false;
            }
            prev_col = Some(col);
            let v_mod = lift::mod_p_i64::<P>(val);
            if v_mod != 0 {
                row_mod.push((col, v_mod));
            }
        }
        if !sorted_unique {
            coalesce_row_mod::<P>(&mut row_mod);
        }
        rows_mod.push(row_mod);
    }

    rows_mod
}

fn build_rows_mod_big<P: modular::PrimeSpec>(
    unknowns: usize,
    rows: &[Vec<(u32, num_bigint::BigInt)>],
    p_big: &num_bigint::BigInt,
) -> Option<Vec<Vec<(u32, u64)>>> {
    let mut rows_mod = Vec::with_capacity(unknowns);
    for row in rows {
        let mut row_mod = Vec::with_capacity(row.len());
        let mut prev_col: Option<u32> = None;
        let mut sorted_unique = true;
        for (col, val) in row {
            if prev_col.is_some_and(|p| p >= *col) {
                sorted_unique = false;
            }
            prev_col = Some(*col);
            let v_mod = lift::mod_p::<P>(val, p_big)?;
            if v_mod != 0 {
                row_mod.push((*col, v_mod));
            }
        }
        if !sorted_unique {
            coalesce_row_mod::<P>(&mut row_mod);
        }
        rows_mod.push(row_mod);
    }

    Some(rows_mod)
}

fn coalesce_row_mod<P: modular::PrimeSpec>(row_mod: &mut Vec<(u32, u64)>) {
    if row_mod.len() <= 1 {
        return;
    }
    row_mod.sort_unstable_by_key(|&(col, _)| col);
    let mut write = 0_usize;
    let mut idx = 0_usize;
    while idx < row_mod.len() {
        let Some(&(col, mut sum)) = row_mod.get(idx) else {
            break;
        };
        idx += 1;
        while let Some(&(next_col, next_val)) = row_mod.get(idx) {
            if next_col != col {
                break;
            }
            sum += next_val;
            if sum >= P::PRIME {
                sum -= P::PRIME;
            }
            idx += 1;
        }
        if sum != 0 {
            if let Some(slot) = row_mod.get_mut(write) {
                *slot = (col, sum);
            }
            write += 1;
        }
    }
    row_mod.truncate(write);
}

#[cfg(test)]
mod tests;
