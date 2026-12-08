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

mod digits;
mod modular;
mod reconstruct;

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

const MIN_STEP_CAP: usize = 16;
const BASE_STEP_CAP: usize = 1024;
const HARD_MAX_STEPS: usize = 8192;
const MAX_DIGIT_WORDS: usize = 33_554_432;
const STEP_CAP_SAFETY_MARGIN: usize = 4;
const PRIME_BIT_FLOOR: u64 = 60;
const MIN_HINT_DIGITS_FOR_SEEDED: usize = 8;
const HINT_CHECKPOINT_MIN_MARGIN: usize = 16;
const SMALL_CHECKPOINT_STRIDE_LIMIT: usize = 256;
const UNSEEDED_FAST_CHECKPOINT_LIMIT: usize = 31;

const ACC_MANT_BITS: u32 = 58;
const ACC_MANT_CAP: u64 = 1_u64 << ACC_MANT_BITS;
const PROD_MANT_BITS: u32 = 61;
const PROD_MANT_CAP: u128 = 1_u128 << PROD_MANT_BITS;

/// Mersenne prime `P = 2^61 - 1` used as the primary modulus for modular factorization and
/// p-adic lifting.
pub const PRIME: u64 = modular::PRIME;

/// Secondary 61-bit prime `P_2 = 2^61 - 31` used for modular factorization and p-adic lifting
/// when `det(A) == 0 mod P`.
pub const SECONDARY_PRIME: u64 = modular::SECONDARY_PRIME;

/// Exact rational solution vector `(numerators, common_denominator)` with `common_denominator > 0`.
pub type ScaledSolution = (Vec<BigInt>, BigInt);

/// Paired primal (`B x = b`) and transpose (`B^T y = c`) solutions sharing one modular LU factor.
pub type ScaledPair = (ScaledSolution, ScaledSolution);

enum Residual {
    Small(Vec<i128>),
    Big(Vec<BigInt>),
}

enum PrimeOutcome<T> {
    Solved(T),
    SingularModP,
    Exhausted,
}

struct LiftSpec<'a> {
    unknowns: usize,
    rhs: &'a [BigInt],
    p_big: &'a BigInt,
    hint_den: Option<&'a BigInt>,
    max_steps: usize,
}

#[derive(Clone, Copy, Default)]
struct ScaledAcc {
    mantissa: u64,
    shift: u64,
}

impl ScaledAcc {
    fn from_abs_i64(val: i64) -> Self {
        let (mantissa, shift) = normalize_u64_ceil(val.unsigned_abs());
        Self { mantissa, shift }
    }

    fn from_abs_bigint(val: &BigInt) -> Self {
        let bits = val.bits();
        if bits == 0 {
            return Self::default();
        }
        let cap_bits = u64::from(ACC_MANT_BITS);
        if bits <= cap_bits {
            return Self {
                mantissa: reconstruct::shift_right_u64(val, 0),
                shift: 0,
            };
        }
        let shift = bits - cap_bits;
        let top = reconstruct::shift_right_u64(val, shift);
        let has_rem = val.trailing_zeros().is_some_and(|tz| tz < shift);
        let (mantissa, extra) = normalize_u64_ceil(top + u64::from(has_rem));
        Self {
            mantissa,
            shift: shift.saturating_add(extra),
        }
    }

    fn square(self) -> Self {
        if self.mantissa == 0 {
            return Self::default();
        }
        let sq = u128::from(self.mantissa) * u128::from(self.mantissa);
        let (mantissa, extra) = normalize_u128_ceil_58(sq);
        Self {
            mantissa,
            shift: self.shift.saturating_mul(2).saturating_add(extra),
        }
    }

    fn add_assign(&mut self, rhs: Self) {
        if rhs.mantissa == 0 {
            return;
        }
        if self.mantissa == 0 {
            *self = rhs;
            return;
        }
        let (hi, lo) = if self.shift >= rhs.shift {
            (*self, rhs)
        } else {
            (rhs, *self)
        };
        let diff = hi.shift - lo.shift;
        let lo_scaled = if diff >= u64::from(ACC_MANT_BITS) {
            1_u64
        } else {
            let d = u32::try_from(diff).unwrap_or(ACC_MANT_BITS);
            let mask = (1_u64 << d) - 1;
            (lo.mantissa >> d) + u64::from((lo.mantissa & mask) != 0)
        };
        let (mantissa, extra) = normalize_u64_ceil(hi.mantissa + lo_scaled);
        *self = Self {
            mantissa,
            shift: hi.shift.saturating_add(extra),
        };
    }

    fn bits(self) -> u64 {
        if self.mantissa == 0 {
            0
        } else {
            self.shift
                .saturating_add(u64::from(u64::BITS - self.mantissa.leading_zeros()))
        }
    }
}

#[derive(Clone, Copy)]
struct NormProductBound {
    mantissa: u128,
    shift: u64,
}

impl NormProductBound {
    fn one() -> Self {
        Self {
            mantissa: 1,
            shift: 0,
        }
    }

    fn mul_acc(&mut self, term: ScaledAcc) {
        if self.mantissa == 0 || term.mantissa == 0 {
            self.mantissa = 0;
            self.shift = 0;
            return;
        }
        let prod = self.mantissa * u128::from(term.mantissa);
        let (mantissa, extra) = normalize_prod_ceil(prod);
        self.mantissa = mantissa;
        self.shift = self.shift.saturating_add(term.shift).saturating_add(extra);
    }

    fn bits(self) -> u64 {
        if self.mantissa == 0 {
            0
        } else {
            self.shift
                .saturating_add(u64::from(u128::BITS - self.mantissa.leading_zeros()))
        }
    }
}

fn normalize_u64_ceil(val: u64) -> (u64, u64) {
    if val <= ACC_MANT_CAP {
        return (val, 0);
    }
    let bits = u64::BITS - val.leading_zeros();
    let drop = bits - ACC_MANT_BITS;
    let mask = (1_u64 << drop) - 1;
    let mantissa = (val >> drop) + u64::from((val & mask) != 0);
    (mantissa, u64::from(drop))
}

fn normalize_u128_ceil_58(val: u128) -> (u64, u64) {
    if val <= u128::from(ACC_MANT_CAP) {
        return (u64::try_from(val).unwrap_or(ACC_MANT_CAP), 0);
    }
    let bits = u128::BITS - val.leading_zeros();
    let drop = bits - ACC_MANT_BITS;
    let mask = (1_u128 << drop) - 1;
    let mantissa = (val >> drop) + u128::from((val & mask) != 0);
    (
        u64::try_from(mantissa).unwrap_or(ACC_MANT_CAP),
        u64::from(drop),
    )
}

fn normalize_prod_ceil(val: u128) -> (u128, u64) {
    if val <= PROD_MANT_CAP {
        return (val, 0);
    }
    let bits = u128::BITS - val.leading_zeros();
    let drop = bits - PROD_MANT_BITS;
    let mask = (1_u128 << drop) - 1;
    let mantissa = (val >> drop) + u128::from((val & mask) != 0);
    (mantissa, u64::from(drop))
}

/// Solves `A x = b` over the rationals where every coefficient and RHS is an exact [`BigInt`],
/// returning `(numerators, common_denominator)` with `common_denominator > 0` after exact
/// fraction-free verification.
///
/// Automatically dispatches to the `i64` fast path when every matrix coefficient fits in `i64`,
/// retries with [`SECONDARY_PRIME`] if `det(A) == 0 mod PRIME`, and enforces a deterministic
/// Hadamard-derived step ceiling so the caller can fall back to exact rational elimination.
pub fn solve_bigint_scaled(
    unknowns: usize,
    rows: &[Vec<(usize, BigInt)>],
    rhs: &[BigInt],
) -> Option<ScaledSolution> {
    if unknowns == 0 || rows.len() != unknowns || rhs.len() != unknowns {
        return None;
    }

    let mut int_rows = Vec::with_capacity(unknowns);
    let mut all_i64 = true;

    for row in rows {
        let mut int_row = Vec::with_capacity(row.len());
        for (col, val) in row {
            if *col >= unknowns {
                return None;
            }
            let col_u32 = u32::try_from(*col).ok()?;
            if val.to_i64().is_none() {
                all_i64 = false;
            }
            int_row.push((col_u32, val.clone()));
        }
        int_rows.push(int_row);
    }

    if all_i64 {
        let small_rows: Vec<Vec<(u32, i64)>> = int_rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(col, val)| Some((*col, val.to_i64()?)))
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()?;
        let max_steps = compute_max_steps_i64(unknowns, &small_rows, rhs);
        return match solve_i64_with_prime::<modular::PrimaryPrime>(
            unknowns,
            &small_rows,
            rhs,
            max_steps,
        ) {
            PrimeOutcome::Solved(sol) => Some(sol),
            PrimeOutcome::SingularModP => {
                match solve_i64_with_prime::<modular::SecondaryPrime>(
                    unknowns,
                    &small_rows,
                    rhs,
                    max_steps,
                ) {
                    PrimeOutcome::Solved(sol) => Some(sol),
                    PrimeOutcome::SingularModP | PrimeOutcome::Exhausted => None,
                }
            }
            PrimeOutcome::Exhausted => None,
        };
    }

    let max_steps = compute_max_steps_big(unknowns, &int_rows, rhs);
    match solve_big_with_prime::<modular::PrimaryPrime>(unknowns, &int_rows, rhs, max_steps) {
        PrimeOutcome::Solved(sol) => Some(sol),
        PrimeOutcome::SingularModP => {
            match solve_big_with_prime::<modular::SecondaryPrime>(
                unknowns, &int_rows, rhs, max_steps,
            ) {
                PrimeOutcome::Solved(sol) => Some(sol),
                PrimeOutcome::SingularModP | PrimeOutcome::Exhausted => None,
            }
        }
        PrimeOutcome::Exhausted => None,
    }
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
    for row in rows {
        for &(col, _) in row {
            if (col as usize) >= unknowns {
                return None;
            }
        }
    }

    let max_steps = compute_max_steps_i64(unknowns, rows, rhs);
    match solve_i64_with_prime::<modular::PrimaryPrime>(unknowns, rows, rhs, max_steps) {
        PrimeOutcome::Solved(sol) => Some(sol),
        PrimeOutcome::SingularModP => {
            match solve_i64_with_prime::<modular::SecondaryPrime>(unknowns, rows, rhs, max_steps) {
                PrimeOutcome::Solved(sol) => Some(sol),
                PrimeOutcome::SingularModP | PrimeOutcome::Exhausted => None,
            }
        }
        PrimeOutcome::Exhausted => None,
    }
}

/// Solves `A x = b` given rational equations when every coefficient and RHS is integral, returning
/// `None` if any entry is non-integer, singular modulo both `2^61 - 1` and `2^61 - 31`, or exceeds
/// the adaptive Hadamard step cap.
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
/// seeding the dual reconstruction with the primal denominator hint and retrying with
/// [`SECONDARY_PRIME`] when `det(B) == 0 mod PRIME`.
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
    for row in primal_rows {
        for &(col, _) in row {
            if (col as usize) >= unknowns {
                return None;
            }
        }
    }

    let primal_max_steps = compute_max_steps_i64(unknowns, primal_rows, primal_rhs);
    match solve_pair_with_prime::<modular::PrimaryPrime>(
        unknowns,
        primal_rows,
        primal_rhs,
        dual_rhs,
        primal_max_steps,
    ) {
        PrimeOutcome::Solved(pair) => Some(pair),
        PrimeOutcome::SingularModP => {
            match solve_pair_with_prime::<modular::SecondaryPrime>(
                unknowns,
                primal_rows,
                primal_rhs,
                dual_rhs,
                primal_max_steps,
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
    rhs: &[BigInt],
    max_steps: usize,
) -> PrimeOutcome<ScaledSolution> {
    let rows_mod = build_rows_mod_i64::<P>(unknowns, rows);
    let Some(factor) = modular::Factor::build::<P>(unknowns, rows_mod) else {
        return PrimeOutcome::SingularModP;
    };
    let p_big = BigInt::from(P::PRIME);
    let spec = LiftSpec {
        unknowns,
        rhs,
        p_big: &p_big,
        hint_den: None,
        max_steps,
    };
    match lift_i64_rows::<P>(&spec, rows, |r_p, z, d| factor.solve_into::<P>(r_p, z, d)) {
        Some(sol) => PrimeOutcome::Solved(sol),
        None => PrimeOutcome::Exhausted,
    }
}

fn solve_big_with_prime<P: modular::PrimeSpec>(
    unknowns: usize,
    rows: &[Vec<(u32, BigInt)>],
    rhs: &[BigInt],
    max_steps: usize,
) -> PrimeOutcome<ScaledSolution> {
    let p_big = BigInt::from(P::PRIME);
    let Some(rows_mod) = build_rows_mod_big::<P>(unknowns, rows, &p_big) else {
        return PrimeOutcome::Exhausted;
    };
    let Some(factor) = modular::Factor::build::<P>(unknowns, rows_mod) else {
        return PrimeOutcome::SingularModP;
    };
    let spec = LiftSpec {
        unknowns,
        rhs,
        p_big: &p_big,
        hint_den: None,
        max_steps,
    };
    match lift_big_rows::<P>(&spec, rows, |r_p, z, d| factor.solve_into::<P>(r_p, z, d)) {
        Some(sol) => PrimeOutcome::Solved(sol),
        None => PrimeOutcome::Exhausted,
    }
}

fn solve_pair_with_prime<P: modular::PrimeSpec>(
    unknowns: usize,
    primal_rows: &[Vec<(u32, i64)>],
    primal_rhs: &[BigInt],
    dual_rhs: &[BigInt],
    primal_max_steps: usize,
) -> PrimeOutcome<ScaledPair> {
    let rows_mod = build_rows_mod_i64::<P>(unknowns, primal_rows);
    let Some(factor) = modular::Factor::build::<P>(unknowns, rows_mod) else {
        return PrimeOutcome::SingularModP;
    };
    let p_big = BigInt::from(P::PRIME);
    let primal_spec = LiftSpec {
        unknowns,
        rhs: primal_rhs,
        p_big: &p_big,
        hint_den: None,
        max_steps: primal_max_steps,
    };
    let Some(primal) = lift_i64_rows::<P>(&primal_spec, primal_rows, |r_p, z, d| {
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
    let dual_max_steps = compute_max_steps_i64(unknowns, &dual_rows, dual_rhs);
    let hint_den = (!primal.1.is_one()).then_some(&primal.1);
    let dual_spec = LiftSpec {
        unknowns,
        rhs: dual_rhs,
        p_big: &p_big,
        hint_den,
        max_steps: dual_max_steps,
    };
    let Some(dual) = lift_i64_rows::<P>(&dual_spec, &dual_rows, |r_p, z, d| {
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
            let v_mod = mod_p_i64::<P>(val);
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
    rows: &[Vec<(u32, BigInt)>],
    p_big: &BigInt,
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
            let v_mod = mod_p::<P>(val, p_big)?;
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

fn compute_max_steps_i64(unknowns: usize, rows: &[Vec<(u32, i64)>], rhs: &[BigInt]) -> usize {
    let mut row_prod = NormProductBound::one();
    let mut col_sq = vec![ScaledAcc::default(); unknowns];
    let mut any_unsorted_dup = false;

    for row in rows {
        let mut row_sq = ScaledAcc::default();
        let mut row_abs = ScaledAcc::default();
        let mut prev_col: Option<u32> = None;
        let mut row_sorted_unique = true;
        for &(col, val) in row {
            if prev_col.is_some_and(|p| p >= col) {
                row_sorted_unique = false;
            }
            prev_col = Some(col);
            let abs = ScaledAcc::from_abs_i64(val);
            let sq = abs.square();
            row_sq.add_assign(sq);
            row_abs.add_assign(abs);
            if let Some(slot) = col_sq.get_mut(col as usize) {
                slot.add_assign(sq);
            }
        }
        if !row_sorted_unique {
            any_unsorted_dup = true;
            row_prod.mul_acc(row_abs.square());
        } else {
            row_prod.mul_acc(row_sq);
        }
    }

    let mut col_prod = if any_unsorted_dup {
        row_prod
    } else {
        let mut prod = NormProductBound::one();
        for &c in &col_sq {
            prod.mul_acc(c);
        }
        prod
    };
    if col_prod.mantissa == 0 {
        col_prod = row_prod;
    }

    hadamard_step_ceiling(unknowns, row_prod, col_prod, rhs)
}

fn compute_max_steps_big(unknowns: usize, rows: &[Vec<(u32, BigInt)>], rhs: &[BigInt]) -> usize {
    let mut row_prod = NormProductBound::one();
    let mut col_sq = vec![ScaledAcc::default(); unknowns];
    let mut any_unsorted_dup = false;

    for row in rows {
        let mut row_sq = ScaledAcc::default();
        let mut row_abs = ScaledAcc::default();
        let mut prev_col: Option<u32> = None;
        let mut row_sorted_unique = true;
        for (col, val) in row {
            if prev_col.is_some_and(|p| p >= *col) {
                row_sorted_unique = false;
            }
            prev_col = Some(*col);
            let abs = ScaledAcc::from_abs_bigint(val);
            let sq = abs.square();
            row_sq.add_assign(sq);
            row_abs.add_assign(abs);
            if let Some(slot) = col_sq.get_mut(*col as usize) {
                slot.add_assign(sq);
            }
        }
        if !row_sorted_unique {
            any_unsorted_dup = true;
            row_prod.mul_acc(row_abs.square());
        } else {
            row_prod.mul_acc(row_sq);
        }
    }

    let mut col_prod = if any_unsorted_dup {
        row_prod
    } else {
        let mut prod = NormProductBound::one();
        for &c in &col_sq {
            prod.mul_acc(c);
        }
        prod
    };
    if col_prod.mantissa == 0 {
        col_prod = row_prod;
    }

    hadamard_step_ceiling(unknowns, row_prod, col_prod, rhs)
}

fn hadamard_step_ceiling(
    unknowns: usize,
    row_prod: NormProductBound,
    col_prod: NormProductBound,
    rhs: &[BigInt],
) -> usize {
    let mut b_l1 = ScaledAcc::default();
    let mut b_l2_sq = ScaledAcc::default();
    for val in rhs {
        let abs = ScaledAcc::from_abs_bigint(val);
        b_l1.add_assign(abs);
        b_l2_sq.add_assign(abs.square());
    }

    let h_row_bits = row_prod.bits();
    let h_col_bits = col_prod.bits();
    let det_sq_bits = h_row_bits.min(h_col_bits);
    let cramer_row_bits = h_row_bits.saturating_add(b_l1.square().bits());
    let cramer_col_bits = h_col_bits.saturating_add(b_l2_sq.bits());
    let bound_sq_bits = cramer_row_bits.min(cramer_col_bits).max(det_sq_bits);
    let needed_bits = bound_sq_bits.saturating_add(2);
    let hadamard_steps = usize::try_from(needed_bits.div_ceil(PRIME_BIT_FLOOR))
        .unwrap_or(usize::MAX)
        .saturating_add(STEP_CAP_SAFETY_MARGIN);
    let budget_cap = (MAX_DIGIT_WORDS / unknowns.max(1)).clamp(BASE_STEP_CAP, HARD_MAX_STEPS);

    hadamard_steps.clamp(MIN_STEP_CAP, budget_cap)
}

fn lift_i64_rows<P: modular::PrimeSpec>(
    spec: &LiftSpec<'_>,
    rows: &[Vec<(u32, i64)>],
    solve: impl Fn(&[u64], &mut [u64], &mut [u64]) -> Option<()>,
) -> Option<ScaledSolution> {
    let mut residual = match spec
        .rhs
        .iter()
        .map(BigInt::to_i128)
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
            let x_int: Vec<BigInt> = (0..spec.unknowns)
                .map(|col| digits::eval_coord::<P>(&digits, col, &p_powers))
                .collect();
            if verify_integer_i64(rows, spec.rhs, &x_int) {
                return Some((x_int, BigInt::one()));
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
        let mut big: Vec<BigInt> = small.iter().map(|&v| BigInt::from(v)).collect();
        for (r_i, row) in big.get_mut(start..)?.iter_mut().zip(rows.get(start..)?) {
            subtract_row_i64::<P>(r_i, row, d, p_big)?;
        }
        let big_zero = big.iter().all(BigInt::is_zero);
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
    r_i: &mut BigInt,
    row: &[(u32, i64)],
    d: &[u64],
    p_big: &BigInt,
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
            *r_i -= BigInt::from(coeff) * BigInt::from(d_j);
        }
    }
    if small_sum != 0 {
        *r_i -= BigInt::from(small_sum);
    }
    divide_exact_p::<P>(r_i, p_big)
}

fn lift_big_rows<P: modular::PrimeSpec>(
    spec: &LiftSpec<'_>,
    rows: &[Vec<(u32, BigInt)>],
    solve: impl Fn(&[u64], &mut [u64], &mut [u64]) -> Option<()>,
) -> Option<ScaledSolution> {
    let mut r = spec.rhs.to_vec();
    let mut digits: Vec<Vec<u64>> = Vec::new();
    let mut p_powers = vec![spec.p_big.clone()];
    let mut r_p = vec![0_u64; spec.unknowns];
    let mut work = vec![0_u64; spec.unknowns];

    for step in 0..spec.max_steps {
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
                    *r_i -= coeff * BigInt::from(d_j);
                }
            }
            if small_sum != 0 {
                *r_i -= BigInt::from(small_sum);
            }
            divide_exact_p::<P>(r_i, spec.p_big)?;
        }
        digits.push(d);

        if r.iter().all(BigInt::is_zero) {
            digits::ensure_p_powers(digits.len(), &mut p_powers);
            let x_int: Vec<BigInt> = (0..spec.unknowns)
                .map(|col| digits::eval_coord::<P>(&digits, col, &p_powers))
                .collect();
            if verify_integer_big(rows, spec.rhs, &x_int) {
                return Some((x_int, BigInt::one()));
            }
        }

        if is_checkpoint(step, spec.max_steps)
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

fn divide_exact_p<P: modular::PrimeSpec>(r_i: &mut BigInt, p_big: &BigInt) -> Option<()> {
    if let Some(val) = r_i.to_i128() {
        let (q, rem) = digits::div_rem_p::<P>(val.unsigned_abs());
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

fn is_checkpoint(step: usize, max_steps: usize) -> bool {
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
fn mod_p_i64<P: modular::PrimeSpec>(value: i64) -> u64 {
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

fn mod_p<P: modular::PrimeSpec>(value: &BigInt, p_big: &BigInt) -> Option<u64> {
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};

    use super::{digits, modular, reconstruct};
    use crate::{dixon, rational};

    fn int(num: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(num))
    }

    fn int_big(num: i128) -> BigRational {
        BigRational::from_integer(BigInt::from(num))
    }

    fn pow_mod_u128(base: u64, mut exp: u64, modulus: u64) -> u64 {
        let mut acc = 1_u128;
        let mut cur = u128::from(base % modulus);
        let m = u128::from(modulus);
        while exp != 0 {
            if (exp & 1) == 1 {
                acc = (acc * cur) % m;
            }
            cur = (cur * cur) % m;
            exp >>= 1;
        }

        u64::try_from(acc).unwrap_or(0)
    }

    fn is_prime_deterministic_u64(n: u64) -> bool {
        if n < 2 {
            return false;
        }
        const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        for p in SMALL_PRIMES {
            if n == p {
                return true;
            }
            if n.is_multiple_of(p) {
                return false;
            }
        }
        let mut d = n - 1;
        let mut s = 0_u32;
        while (d & 1) == 0 {
            d >>= 1;
            s += 1;
        }
        let m = u128::from(n);
        'witness: for a in SMALL_PRIMES {
            if a >= n {
                continue;
            }
            let mut x = pow_mod_u128(a, d, n);
            if x == 1 || x == n - 1 {
                continue;
            }
            for _ in 1..s {
                x = u64::try_from((u128::from(x) * u128::from(x)) % m).unwrap_or(0);
                if x == n - 1 {
                    continue 'witness;
                }
            }
            return false;
        }

        true
    }

    fn verify_lucas_certificate(p: u64, witness: u64) {
        assert!(p > 2);
        let mut rem = p - 1;
        let mut factors = Vec::new();
        let mut div = 2_u64;
        while div <= rem / div {
            if rem.is_multiple_of(div) {
                factors.push(div);
                while rem.is_multiple_of(div) {
                    rem /= div;
                }
            }
            div += if div == 2 { 1 } else { 2 };
        }
        if rem > 1 {
            factors.push(rem);
        }

        assert_eq!(pow_mod_u128(witness, p - 1, p), 1);
        for q in factors {
            assert!(is_prime_deterministic_u64(q), "factor {q} not prime");
            assert_ne!(
                pow_mod_u128(witness, (p - 1) / q, p),
                1,
                "witness {witness} failed for factor {q} of {p} - 1"
            );
        }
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
    fn primary_and_secondary_61_bit_primes_are_deterministically_verified() {
        const {
            assert!(dixon::PRIME == (1_u64 << 61) - 1);
            assert!(dixon::SECONDARY_PRIME == (1_u64 << 61) - 31);
            assert!(dixon::SECONDARY_PRIME > (1_u64 << 60));
            assert!(dixon::SECONDARY_PRIME < dixon::PRIME);
            assert!(dixon::PRIME != dixon::SECONDARY_PRIME);
        }

        assert!(is_prime_deterministic_u64(dixon::PRIME));
        assert!(is_prime_deterministic_u64(dixon::SECONDARY_PRIME));
        verify_lucas_certificate(dixon::PRIME, 37);
        verify_lucas_certificate(dixon::SECONDARY_PRIME, 14);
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
    fn secondary_prime_solves_nonsingular_systems_with_det_multiple_of_p1() {
        let p1 = i64::try_from(dixon::PRIME).unwrap();
        let p2 = i64::try_from(dixon::SECONDARY_PRIME).unwrap();

        // 1. Direct diagonal/triangular multiple of P_1 across all entry points.
        let eqs_p1 = vec![
            (
                BTreeMap::from([(0, int_big(i128::from(p1))), (1, int(0))]),
                int(3),
            ),
            (BTreeMap::from([(0, int(1)), (1, int(1))]), int(2)),
        ];
        let expected_p1 = solve_dense_rational(2, &eqs_p1).unwrap();
        let (eq_nums, eq_den) = super::solve_rational_equations_scaled(2, &eqs_p1).unwrap();
        assert_eq!(
            rational::Rational::to_rationals(&eq_nums, &eq_den),
            expected_p1
        );

        let i64_rows = vec![vec![(0_u32, p1)], vec![(0, 1), (1, 1)]];
        let rhs = vec![BigInt::from(3), BigInt::from(2)];
        let (i_nums, i_den) = super::solve_i64_scaled(2, &i64_rows, &rhs).unwrap();
        assert_eq!(
            rational::Rational::to_rationals(&i_nums, &i_den),
            expected_p1
        );

        let dual_rhs = vec![BigInt::from(5), BigInt::from(7)];
        let ((p_nums, p_den), (d_nums, d_den)) =
            super::solve_pair_i64_scaled(2, &i64_rows, &rhs, &dual_rhs).unwrap();
        assert_eq!(
            rational::Rational::to_rationals(&p_nums, &p_den),
            expected_p1
        );
        assert_eq!(
            rational::Rational::to_rationals(&d_nums, &d_den),
            vec![BigRational::new(BigInt::from(-2), BigInt::from(p1)), int(7)]
        );

        // 2. Crafted 4x4 sparse matrix with tiny entries (<= 2^16) whose exact determinant equals
        //    2^61 - 1 (not obvious entry-wise, singular mod P_1 yet nonsingular over Q and mod P_2).
        let crafted_rows: Vec<Vec<(u32, i64)>> = vec![
            vec![(0, 1_i64 << 16), (1, 1)],
            vec![(1, 1_i64 << 15), (2, 1)],
            vec![(2, 1_i64 << 15), (3, 1)],
            vec![(0, 1), (3, 1_i64 << 15)],
        ];
        let crafted_eqs: Vec<(BTreeMap<usize, BigRational>, BigRational)> = crafted_rows
            .iter()
            .zip([7_i64, -11, 13, 5])
            .map(|(row, r)| {
                (
                    row.iter().map(|&(c, v)| (c as usize, int(v))).collect(),
                    int(r),
                )
            })
            .collect();
        let crafted_expected = solve_dense_rational(4, &crafted_eqs).unwrap();
        assert!(
            crafted_expected
                .iter()
                .all(|x| *x.denom() == BigInt::from(p1)
                    || BigInt::from(p1) % x.denom() == BigInt::zero())
        );
        let crafted_rhs: Vec<BigInt> = [7_i64, -11, 13, 5].into_iter().map(BigInt::from).collect();
        let crafted_dual_rhs: Vec<BigInt> =
            [-3_i64, 9, -5, 17].into_iter().map(BigInt::from).collect();

        // Confirm Factor::build fails modulo P_1 and succeeds modulo P_2.
        let mod_p1 = super::build_rows_mod_i64::<modular::PrimaryPrime>(4, &crafted_rows);
        assert!(modular::Factor::build::<modular::PrimaryPrime>(4, mod_p1).is_none());

        let ((cp_nums, cp_den), (cd_nums, cd_den)) =
            super::solve_pair_i64_scaled(4, &crafted_rows, &crafted_rhs, &crafted_dual_rhs)
                .unwrap();
        assert_eq!(
            rational::Rational::to_rationals(&cp_nums, &cp_den),
            crafted_expected
        );

        let mut crafted_dual_eqs = Vec::new();
        for (c, rhs_val) in crafted_dual_rhs.iter().enumerate() {
            let mut map = BTreeMap::new();
            for (r, row) in crafted_rows.iter().enumerate() {
                if let Some(&(_, v)) = row.iter().find(|&&(col, _)| col as usize == c) {
                    map.insert(r, int(v));
                }
            }
            crafted_dual_eqs.push((map, BigRational::from_integer(rhs_val.clone())));
        }
        assert_eq!(
            rational::Rational::to_rationals(&cd_nums, &cd_den),
            solve_dense_rational(4, &crafted_dual_eqs).unwrap()
        );

        // 3. Nonsingular BigInt matrix with entry = 3 * P_1 (multiple of P_1, nonzero mod P_2).
        let big_rows = vec![
            vec![(0_usize, BigInt::from(p1) * 3_i64), (1, BigInt::from(2))],
            vec![(0, BigInt::from(5)), (1, BigInt::from(7))],
        ];
        let big_rhs = vec![BigInt::from(11), BigInt::from(13)];
        let (b_nums, b_den) = super::solve_bigint_scaled(2, &big_rows, &big_rhs).unwrap();
        let big_eqs = vec![
            (
                BTreeMap::from([(0, int_big(i128::from(p1) * 3)), (1, int(2))]),
                int(11),
            ),
            (BTreeMap::from([(0, int(5)), (1, int(7))]), int(13)),
        ];
        assert_eq!(
            rational::Rational::to_rationals(&b_nums, &b_den),
            solve_dense_rational(2, &big_eqs).unwrap()
        );

        // 4. Unsorted / duplicate columns when det == 0 mod P_1 and != 0 mod P_2.
        let dup_rows = vec![
            vec![(2_u32, 1_i64), (0, p1), (2, -1), (1, 3), (1, -3)],
            vec![(1, 2), (0, 1), (2, 1)],
            vec![(2, 4), (0, 0), (1, -1)],
        ];
        let dup_rhs = vec![BigInt::from(2 * p1), BigInt::from(7), BigInt::from(11)];
        let (dup_nums, dup_den) = super::solve_i64_scaled(3, &dup_rows, &dup_rhs).unwrap();
        assert_eq!(
            rational::Rational::to_rationals(&dup_nums, &dup_den),
            vec![int(2), int(1), int(3)]
        );

        // 5. Matrix singular mod both P_1 and P_2 returns None cleanly.
        let both_rows = vec![vec![(0_u32, p1)], vec![(0, 1), (1, p2)]];
        assert_eq!(super::solve_i64_scaled(2, &both_rows, &rhs), None);
    }

    #[test]
    fn dixon_returns_none_on_singular_mod_both_primes_truly_singular_and_fractional() {
        let p12 = BigInt::from(dixon::PRIME) * BigInt::from(dixon::SECONDARY_PRIME);
        let equations = vec![
            (
                BTreeMap::from([(0, BigRational::from_integer(p12)), (1, int(0))]),
                int(1),
            ),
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
    fn adaptive_hadamard_bound_exceeds_1024_digits_and_caps_pathological_blowup() {
        // BigInt system whose reduced denominator exceeds 2^40_000 (> 655 base-P digits, requiring
        // ~1320 p-adic steps > old hardcoded MAX_STEPS = 1024).
        let diag = (BigInt::one() << 40_000_u32) + BigInt::from(12345_u64);
        let rows = vec![
            vec![(0_usize, diag.clone()), (1, BigInt::from(3))],
            vec![(0, BigInt::from(5)), (1, BigInt::from(7))],
        ];
        let rhs = vec![BigInt::from(11), BigInt::from(13)];
        let (nums, den) = super::solve_bigint_scaled(2, &rows, &rhs).unwrap();
        let expected_den = &diag * 7_i64 - 15_i64;
        assert!(expected_den.bits() > 40_000);
        assert_eq!(
            rational::Rational::to_rationals(&nums, &den),
            vec![
                BigRational::new(BigInt::from(38), expected_den.clone()),
                BigRational::new(&diag * 13_i64 - 55_i64, expected_den),
            ]
        );

        // Ill-conditioned 520x520 sparse i64 bidiagonal system whose determinant exceeds 2^{32,200}
        // (> 528 digits, requiring > 1056 p-adic steps > old hardcoded MAX_STEPS = 1024).
        let n = 520_usize;
        let diag_i64 = (1_i64 << 62) - 3;
        let mut i64_rows = Vec::with_capacity(n);
        for r in 0..n {
            let mut row = Vec::new();
            if r > 0 {
                row.push((u32::try_from(r - 1).unwrap(), -1_i64));
            }
            row.push((u32::try_from(r).unwrap(), diag_i64));
            i64_rows.push(row);
        }
        let mut i64_rhs = vec![BigInt::zero(); n];
        if let Some(first) = i64_rhs.first_mut() {
            *first = BigInt::one();
        }
        let (i_nums, i_den) = super::solve_i64_scaled(n, &i64_rows, &i64_rhs).unwrap();
        assert!(i_den.bits() > 32_000);
        assert!(super::verify_common_den_i64(
            &i64_rows, &i64_rhs, &i_nums, &i_den
        ));

        // Pathological huge-entry system stays safely capped at HARD_MAX_STEPS.
        let huge = BigInt::one() << 1_000_000_u32;
        let path_rows = vec![vec![(0_u32, huge)]];
        let path_rhs = vec![BigInt::one()];
        let capped = super::compute_max_steps_big(1, &path_rows, &path_rhs);
        assert_eq!(capped, super::HARD_MAX_STEPS);

        // Checkpoint schedule reaches above 1024 and always hits the final step.
        for cap in [16_usize, 1024, 1350, super::HARD_MAX_STEPS] {
            assert!(super::is_checkpoint(cap - 1, cap), "cap={cap}");
        }
        assert!(super::is_checkpoint(1279, super::HARD_MAX_STEPS));
        assert!(super::is_checkpoint(2047, super::HARD_MAX_STEPS));
    }

    #[test]
    fn mersenne_and_crandall_mul_mod_pk_and_try_small_centered_match_bigint() {
        fn check_for_prime<P: modular::PrimeSpec>() {
            let boundary = [
                0_u64,
                1,
                2,
                (1_u64 << 32) - 1,
                1_u64 << 60,
                P::PRIME - 2,
                P::PRIME - 1,
            ];
            for &a in &boundary {
                for &b in &boundary {
                    let expected = ((u128::from(a) * u128::from(b)) % P::P_U128) as u64;
                    assert_eq!(modular::mul_mod::<P>(a, b), expected, "a={a}, b={b}");
                }
            }

            let p_big = BigInt::from(P::PRIME);
            let max_d = P::PRIME - 1;
            let test_denoms = [
                BigInt::one(),
                BigInt::from(2_u64),
                BigInt::from(P::PRIME - 1),
                BigInt::from(P::PRIME) + 7_u64,
                (BigInt::from(P::PRIME) * BigInt::from(P::PRIME)) + BigInt::from(1_234_567_u64),
                p_big.pow(35) + BigInt::from(999_u64),
                p_big.pow(70) + BigInt::from(777_u64),
                p_big.pow(70) - BigInt::one(),
            ];

            for k in [1_usize, 2, 16, 64, 130] {
                let mut p_powers = vec![p_big.clone()];
                let modulus = digits::modulus_pow(k, &mut p_powers);
                let bound = (&modulus >> 1_u32).sqrt();
                let bound_len = digits::to_base_p::<P>(&bound, &p_big).len().max(1);

                let digits_vec: Vec<Vec<u64>> = (0..k)
                    .map(|step| {
                        vec![
                            max_d,
                            if step % 3 == 0 {
                                max_d
                            } else {
                                (step as u64 * 17 + 5) % P::PRIME
                            },
                            if step == 0 { 1 } else { 0 },
                        ]
                    })
                    .collect();

                for den in &test_denoms {
                    let den_digits = digits::to_base_p::<P>(den, &p_big);
                    if den_digits.len() > k {
                        continue;
                    }
                    let mut col_rev = vec![0_u64; k];
                    let mut out = vec![0_u64; k];
                    for col in 0..3 {
                        digits::gather_col_digits_rev(&digits_vec, col, &mut col_rev);
                        digits::mul_mod_pk::<P>(&col_rev, &den_digits, &mut out);
                        let got = digits::eval_slice::<P>(&out, &p_powers);
                        let expected =
                            (digits::eval_coord::<P>(&digits_vec, col, &p_powers) * den) % &modulus;
                        assert_eq!(got, expected, "k={k}, col={col}");
                    }
                    let mut empty_out = vec![1_u64; k];
                    digits::mul_mod_pk::<P>(&col_rev, &[], &mut empty_out);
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
                    let mut u_digits = digits::to_base_p::<P>(&u_big, &p_big);
                    u_digits.resize(k, 0);
                    assert_eq!(
                        super::mod_p::<P>(&(BigInt::from(P::PRIME) * 3 + 7), &p_big),
                        Some(7)
                    );
                    let got = reconstruct::try_small_centered::<P>(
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

        check_for_prime::<modular::PrimaryPrime>();
        check_for_prime::<modular::SecondaryPrime>();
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
            assert_eq!(
                digits::eval_slice::<modular::PrimaryPrime>(&step_digits, &p_powers),
                expected
            );

            if len > 0 {
                let col_rev: Vec<u64> = step_digits.iter().copied().rev().collect();
                let den_digits: Vec<u64> = (0..len.min(70))
                    .map(|i| ((i as u64).wrapping_mul(65_537) + 3) % modular::PRIME)
                    .collect();
                let den_big = digits::eval_slice::<modular::PrimaryPrime>(&den_digits, &p_powers);
                let modulus = digits::modulus_pow(len, &mut p_powers);
                let mut out = vec![0_u64; len];
                digits::mul_mod_pk::<modular::PrimaryPrime>(&col_rev, &den_digits, &mut out);
                let got = digits::eval_slice::<modular::PrimaryPrime>(&out, &p_powers);
                assert_eq!(got, (&expected * &den_big) % &modulus, "len={len}");
            }
        }
    }

    #[test]
    fn modular_factor_chunked_dot_products_and_column_markowitz_handle_both_primes() {
        fn check_factor<P: modular::PrimeSpec>() {
            let n = 72_usize;
            let mut rows: Vec<Vec<(u32, u64)>> = Vec::with_capacity(n);
            for r in 0..n {
                let mut row = Vec::new();
                if r > 0 {
                    row.push((0, (r as u64 * 7 + 1) % P::PRIME));
                }
                for c in r..n {
                    row.push((c as u32, ((r + c + 1) as u64 * 13) % P::PRIME));
                }
                rows.push(row);
            }
            let factor = modular::Factor::build::<P>(n, rows.clone()).unwrap();
            let rhs: Vec<u64> = (0..n)
                .map(|i| ((i as u64).wrapping_mul(99_991) + 5) % P::PRIME)
                .collect();
            let (mut work, mut x, mut y) = (vec![0_u64; n], vec![0_u64; n], vec![0_u64; n]);
            factor.solve_into::<P>(&rhs, &mut work, &mut x).unwrap();
            for (row, &expected) in rows.iter().zip(&rhs) {
                let mut acc = 0_u128;
                for &(c, v) in row {
                    acc += u128::from(v) * u128::from(x.get(c as usize).copied().unwrap());
                }
                assert_eq!(modular::fold_u128::<P>(acc), expected);
            }
            factor
                .solve_transpose_into::<P>(&rhs, &mut work, &mut y)
                .unwrap();
            for (c, &expected) in rhs.iter().enumerate() {
                let mut acc = 0_u128;
                for (row, &y_r) in rows.iter().zip(&y) {
                    if let Some(&(_, v)) = row.iter().find(|&&(col, _)| col as usize == c) {
                        acc += u128::from(v) * u128::from(y_r);
                    }
                }
                assert_eq!(modular::fold_u128::<P>(acc), expected);
            }
        }

        check_factor::<modular::PrimaryPrime>();
        check_factor::<modular::SecondaryPrime>();

        // Asymmetric column-sparse LP-style matrix: 10 rows of length 6 touching dense columns
        // (exceeding MARKOWITZ_SEARCH = 8) while the remaining columns have degree 2 in length-10 rows.
        // Bidirectional Markowitz inspects column buckets directly and avoids dense-column fill-in.
        let n = 22_usize;
        let mut rows: Vec<Vec<(u32, u64)>> = Vec::with_capacity(n);
        for r in 0..10_usize {
            let mut row = Vec::new();
            for k in 0..6_usize {
                let col = u32::try_from((r + k) % 12).unwrap();
                row.push((col, u64::try_from(k + r + 1).unwrap()));
            }
            row.sort_unstable_by_key(|&(c, _)| c);
            rows.push(row);
        }
        for r in 10..n {
            let mut row = Vec::new();
            for c in 0..9_u32 {
                row.push((c, u64::from(c) + u64::try_from(r).unwrap()));
            }
            if r == 10 {
                for c in 10..n {
                    row.push((u32::try_from(c).unwrap(), 3));
                }
            } else {
                row.push((u32::try_from(r).unwrap(), 7));
            }
            row.sort_unstable_by_key(|&(c, _)| c);
            rows.push(row);
        }
        let factor = modular::Factor::build::<modular::PrimaryPrime>(n, rows.clone()).unwrap();
        assert!(
            factor.fill_entries() < 260,
            "fill={}",
            factor.fill_entries()
        );
        let rhs: Vec<u64> = (0..n).map(|i| (i as u64) + 1).collect();
        let (mut work, mut x) = (vec![0_u64; n], vec![0_u64; n]);
        factor
            .solve_into::<modular::PrimaryPrime>(&rhs, &mut work, &mut x)
            .unwrap();
        for (row, &expected) in rows.iter().zip(&rhs) {
            let mut acc = 0_u128;
            for &(c, v) in row {
                acc += u128::from(v) * u128::from(x.get(c as usize).copied().unwrap());
            }
            assert_eq!(modular::fold_u128::<modular::PrimaryPrime>(acc), expected);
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
            let col_digits = digits::to_base_p::<modular::PrimaryPrime>(&residue, &p_big);
            for (step, &d) in col_digits.iter().enumerate() {
                if let Some(row) = p_digits.get_mut(step)
                    && let Some(slot) = row.get_mut(col)
                {
                    *slot = d;
                }
            }
        }

        let hint_len = digits::to_base_p::<modular::PrimaryPrime>(&hint_den, &p_big).len();
        let (got_nums, got_den) = reconstruct::reconstruct_with_hint::<modular::PrimaryPrime>(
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
            reconstruct::reconstruct_with_hint::<modular::PrimaryPrime>(
                true_nums.len(),
                &p_digits,
                &mut p_powers,
                &p_big,
                &wrong_hint,
                hint_len,
            )
            .is_none()
        );

        // Large unshared extra denominator (> P^16) that failed under the old sub_digits clamp.
        let big_hint = p_big.pow(24) + BigInt::from(91_u64);
        let big_extra = p_big.pow(20) + BigInt::from(37_u64);
        let big_true_den = &big_hint * &big_extra;
        let big_true_nums = vec![
            BigInt::from(19_i64) * &big_extra,
            -(p_big.pow(43) + BigInt::from(513_u64)),
            p_big.pow(22) + BigInt::from(7_u64),
        ];
        let k_wide = 74_usize;
        let mod_wide = digits::modulus_pow(k_wide, &mut p_powers);
        let (mut aw, mut bw) = (mod_wide.clone(), big_true_den.clone());
        let (mut t0w, mut t1w) = (BigInt::zero(), BigInt::one());
        while !bw.is_zero() {
            let q = &aw / &bw;
            let r = aw - &q * &bw;
            let t = t0w - &q * &t1w;
            aw = bw;
            bw = r;
            t0w = t1w;
            t1w = t;
        }
        assert!(aw.is_one());
        let inv_wide = ((t0w % &mod_wide) + &mod_wide) % &mod_wide;
        let mut wide_digits = vec![vec![0_u64; big_true_nums.len()]; k_wide];
        for (col, num) in big_true_nums.iter().enumerate() {
            let residue = (((num * &inv_wide) % &mod_wide) + &mod_wide) % &mod_wide;
            let col_digits = digits::to_base_p::<modular::PrimaryPrime>(&residue, &p_big);
            for (step, &d) in col_digits.iter().enumerate() {
                if let Some(row) = wide_digits.get_mut(step)
                    && let Some(slot) = row.get_mut(col)
                {
                    *slot = d;
                }
            }
        }
        let big_hint_len = digits::to_base_p::<modular::PrimaryPrime>(&big_hint, &p_big).len();
        let (w_nums, w_den) = reconstruct::reconstruct_with_hint::<modular::PrimaryPrime>(
            big_true_nums.len(),
            &wide_digits,
            &mut p_powers,
            &p_big,
            &big_hint,
            big_hint_len,
        )
        .expect("relaxed sub_digits clamp must recover > P^16 unshared denominator");
        for (got_n, exp_n) in w_nums.iter().zip(&big_true_nums) {
            assert_eq!(
                BigRational::new(got_n.clone(), w_den.clone()),
                BigRational::new(exp_n.clone(), big_true_den.clone())
            );
        }

        // End-to-end primal+transpose pair where primal denominator leaves > P^16 extra denominator
        // for dual (block-diagonal primal/dual with distinct large blocks).
        let n_pair = 42_usize;
        let block_diag = 1_000_000_007_i64;
        let mut pair_rows: Vec<Vec<(u32, i64)>> = Vec::with_capacity(n_pair);
        for r in 0..n_pair {
            let r_u32 = u32::try_from(r).unwrap();
            let mut row = vec![(r_u32, block_diag + i64::try_from(r).unwrap())];
            if r < 20 {
                row.push((r_u32 + 1, 3));
            } else if r >= 21 && r + 1 < n_pair {
                row.push((r_u32 + 1, 5));
            }
            pair_rows.push(row);
        }
        // Primal RHS non-zero only on block 0 (rows 0..21), dual RHS non-zero on block 1 (rows 21..42).
        let mut p_rhs = vec![BigInt::zero(); n_pair];
        let mut d_rhs = vec![BigInt::zero(); n_pair];
        if let Some(slot) = p_rhs.get_mut(19) {
            *slot = BigInt::from(7);
        }
        if let Some(slot) = d_rhs.get_mut(21) {
            *slot = BigInt::from(11);
        }
        let ((pn, pd), (dn, dd)) =
            super::solve_pair_i64_scaled(n_pair, &pair_rows, &p_rhs, &d_rhs).unwrap();
        assert!(super::verify_common_den_i64(&pair_rows, &p_rhs, &pn, &pd));
        let mut transpose_rows: Vec<Vec<(u32, i64)>> = vec![Vec::new(); n_pair];
        for (r, row) in pair_rows.iter().enumerate() {
            let r_u32 = u32::try_from(r).unwrap();
            for &(c, v) in row {
                transpose_rows.get_mut(c as usize).unwrap().push((r_u32, v));
            }
        }
        assert!(super::verify_common_den_i64(
            &transpose_rows,
            &d_rhs,
            &dn,
            &dd
        ));
    }
}
