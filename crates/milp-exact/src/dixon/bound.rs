//! Adaptive Hadamard-derived step ceilings for bounded p-adic Dixon lifting.

use super::reconstruct;

const MIN_STEP_CAP: usize = 16;
const BASE_STEP_CAP: usize = 1024;
pub(super) const HARD_MAX_STEPS: usize = 8192;
const MAX_DIGIT_WORDS: usize = 33_554_432;
const STEP_CAP_SAFETY_MARGIN: usize = 4;
const PRIME_BIT_FLOOR: u64 = 60;

const ACC_MANT_BITS: u32 = 58;
const ACC_MANT_CAP: u64 = 1_u64 << ACC_MANT_BITS;
const PROD_MANT_BITS: u32 = 61;
const PROD_MANT_CAP: u128 = 1_u128 << PROD_MANT_BITS;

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

    fn from_abs_bigint(val: &num_bigint::BigInt) -> Self {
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

pub(super) fn compute_max_steps_i64(
    unknowns: usize,
    rows: &[Vec<(u32, i64)>],
    rhs: &[num_bigint::BigInt],
) -> usize {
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

pub(super) fn compute_max_steps_big(
    unknowns: usize,
    rows: &[Vec<(u32, num_bigint::BigInt)>],
    rhs: &[num_bigint::BigInt],
) -> usize {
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
    rhs: &[num_bigint::BigInt],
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
