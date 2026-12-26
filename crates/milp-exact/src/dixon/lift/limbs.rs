//! Variable-width signed limb residuals and exact base-`P` division helpers for Dixon lifting.

use std::cmp::Ordering;

use num_traits::ToPrimitive as _;

use super::super::{digits, modular};

pub(super) struct SignedLimbs {
    neg: bool,
    limbs: Vec<u64>,
}

pub(super) enum RowCoeff {
    Small(i64),
    Big { neg: bool, limbs: Vec<u64> },
}

pub(super) enum Residual {
    Small(Vec<i128>),
    Big(Vec<SignedLimbs>),
}

impl RowCoeff {
    pub(super) fn from_bigint(val: &num_bigint::BigInt) -> Self {
        match val.to_i64() {
            Some(small) => Self::Small(small),
            None => Self::Big {
                neg: val.sign() == num_bigint::Sign::Minus,
                limbs: val.iter_u64_digits().collect(),
            },
        }
    }
}

impl Residual {
    pub(super) fn from_rhs(rhs: &[num_bigint::BigInt]) -> Residual {
        let small: Option<Vec<i128>> = rhs.iter().map(num_bigint::BigInt::to_i128).collect();
        match small {
            Some(small) => Residual::Small(small),
            None => Residual::Big(rhs.iter().map(SignedLimbs::from_bigint).collect()),
        }
    }

    /// Writes every entry modulo `P` into `out`.
    pub(super) fn reduce_mod_p<P: modular::PrimeSpec>(&self, out: &mut [u64]) {
        match self {
            Residual::Small(small) => {
                for (slot, &rem) in out.iter_mut().zip(small) {
                    *slot = super::mod_p_i128::<P>(rem);
                }
            }
            Residual::Big(big) => {
                for (slot, rem) in out.iter_mut().zip(big) {
                    *slot = rem.mod_p::<P>();
                }
            }
        }
    }
}

impl SignedLimbs {
    fn from_i128(val: i128) -> Self {
        let mut s = Self {
            neg: val < 0,
            limbs: Vec::with_capacity(2),
        };
        let mag = val.unsigned_abs();
        if mag != 0 {
            s.limbs.push(mag as u64);
            let hi = (mag >> 64) as u64;
            if hi != 0 {
                s.limbs.push(hi);
            }
        }
        s
    }

    pub(super) fn from_bigint(val: &num_bigint::BigInt) -> Self {
        Self {
            neg: val.sign() == num_bigint::Sign::Minus,
            limbs: val.iter_u64_digits().collect(),
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    fn trim(&mut self) {
        let new_len = self
            .limbs
            .iter()
            .rposition(|&limb| limb != 0)
            .map_or(0, |idx| idx + 1);
        self.limbs.truncate(new_len);
        if new_len == 0 {
            self.neg = false;
        }
    }

    #[inline]
    pub(super) fn mod_p<P: modular::PrimeSpec>(&self) -> u64 {
        let rem = match self.limbs.as_slice() {
            [] => return 0,
            [only] => modular::fold_u128::<P>(u128::from(*only)),
            limbs => {
                let base_mod = 8_u128 * P::COMPLEMENT;
                let mut acc = 0_u64;
                for &limb in limbs.iter().rev() {
                    acc = modular::fold_u128::<P>(u128::from(acc) * base_mod + u128::from(limb));
                }
                acc
            }
        };
        if self.neg && rem != 0 {
            P::PRIME - rem
        } else {
            rem
        }
    }

    fn add_signed_u128(&mut self, add_neg: bool, mag: u128) {
        if mag == 0 {
            return;
        }
        if self.limbs.is_empty() {
            self.neg = add_neg;
            self.limbs.push(mag as u64);
            let hi = (mag >> 64) as u64;
            if hi != 0 {
                self.limbs.push(hi);
            }
            return;
        }
        if self.neg == add_neg {
            let mut carry = mag;
            for slot in &mut self.limbs {
                let sum = u128::from(*slot) + (carry & u128::from(u64::MAX));
                *slot = sum as u64;
                carry = (carry >> 64) + (sum >> 64);
                if carry == 0 {
                    break;
                }
            }
            while carry != 0 {
                self.limbs.push(carry as u64);
                carry >>= 64;
            }
            return;
        }
        let ge = if self.limbs.len() > 2 {
            true
        } else {
            let lo = self.limbs.first().copied().unwrap_or(0);
            let hi = self.limbs.get(1).copied().unwrap_or(0);
            (u128::from(lo) | (u128::from(hi) << 64)) >= mag
        };
        if ge {
            let mut sub = mag;
            let mut borrow = 0_u64;
            for slot in &mut self.limbs {
                let s_lo = sub as u64;
                sub >>= 64;
                let (d1, b1) = slot.overflowing_sub(s_lo);
                let (d2, b2) = d1.overflowing_sub(borrow);
                *slot = d2;
                borrow = u64::from(b1) | u64::from(b2);
                if sub == 0 && borrow == 0 {
                    break;
                }
            }
            self.trim();
        } else {
            let lo = self.limbs.first().copied().unwrap_or(0);
            let hi = self.limbs.get(1).copied().unwrap_or(0);
            let diff = mag - (u128::from(lo) | (u128::from(hi) << 64));
            self.neg = add_neg;
            self.limbs.clear();
            self.limbs.push(diff as u64);
            let d_hi = (diff >> 64) as u64;
            if d_hi != 0 {
                self.limbs.push(d_hi);
            }
        }
    }

    fn add_scaled_u64(
        &mut self,
        add_neg: bool,
        factor: &[u64],
        scale: u64,
        scratch: &mut Vec<u64>,
    ) {
        let factor = trim_slice(factor);
        if scale == 0 || factor.is_empty() {
            return;
        }
        let scale_u = u128::from(scale);
        if self.limbs.is_empty() {
            self.neg = add_neg;
            write_scaled_into(&mut self.limbs, factor, scale_u);
            self.trim();
            return;
        }
        if self.neg == add_neg {
            let mut carry = 0_u128;
            let mut iter = factor.iter();
            for slot in &mut self.limbs {
                let term = iter.next().copied().unwrap_or(0);
                let sum = u128::from(*slot) + u128::from(term) * scale_u + carry;
                *slot = sum as u64;
                carry = sum >> 64;
                if term == 0 && carry == 0 && iter.len() == 0 {
                    break;
                }
            }
            for &term in iter {
                let sum = u128::from(term) * scale_u + carry;
                self.limbs.push(sum as u64);
                carry = sum >> 64;
            }
            if carry != 0 {
                self.limbs.push(carry as u64);
            }
            return;
        }

        write_scaled_into(scratch, factor, scale_u);
        match cmp_slices(&self.limbs, scratch) {
            Ordering::Equal => {
                self.limbs.clear();
                self.neg = false;
            }
            Ordering::Greater => {
                sub_assign_smaller(&mut self.limbs, scratch);
                self.trim();
            }
            Ordering::Less => {
                sub_assign_smaller(scratch, &self.limbs);
                std::mem::swap(&mut self.limbs, scratch);
                self.neg = add_neg;
                self.trim();
            }
        }
    }

    fn div_exact_p<P: modular::PrimeSpec>(&mut self) -> Option<()> {
        if self.limbs.is_empty() {
            return Some(());
        }
        if let [only] = self.limbs.as_mut_slice() {
            let (q, r) = digits::div_rem_p::<P>(u128::from(*only));
            if r != 0 {
                return None;
            }
            if q == 0 {
                self.limbs.clear();
                self.neg = false;
            } else {
                *only = q as u64;
            }
            return Some(());
        }
        let mut rem = 0_u128;
        for limb in self.limbs.iter_mut().rev() {
            let cur = (rem << 64) | u128::from(*limb);
            let (q, r) = digits::div_rem_p::<P>(cur);
            *limb = q as u64;
            rem = u128::from(r);
        }
        if rem != 0 {
            return None;
        }
        self.trim();
        Some(())
    }
}

fn write_scaled_into(dst: &mut Vec<u64>, factor: &[u64], scale: u128) {
    dst.clear();
    dst.reserve(factor.len().saturating_add(1));
    let mut carry = 0_u128;
    for &term in factor {
        let prod = u128::from(term) * scale + carry;
        dst.push(prod as u64);
        carry = prod >> 64;
    }
    if carry != 0 {
        dst.push(carry as u64);
    }
}

fn trim_slice(slice: &[u64]) -> &[u64] {
    let len = slice
        .iter()
        .rposition(|&limb| limb != 0)
        .map_or(0, |idx| idx + 1);
    slice.get(..len).unwrap_or(&[])
}

fn cmp_slices(a: &[u64], b: &[u64]) -> Ordering {
    let a = trim_slice(a);
    let b = trim_slice(b);
    a.len().cmp(&b.len()).then_with(|| {
        a.iter()
            .rev()
            .zip(b.iter().rev())
            .map(|(x, y)| x.cmp(y))
            .find(|ord| ord.is_ne())
            .unwrap_or(Ordering::Equal)
    })
}

fn sub_assign_smaller(large: &mut [u64], small: &[u64]) {
    let mut borrow = 0_u64;
    let mut iter = small.iter();
    for slot in large.iter_mut() {
        let s = iter.next().copied().unwrap_or(0);
        let (d1, b1) = slot.overflowing_sub(s);
        let (d2, b2) = d1.overflowing_sub(borrow);
        *slot = d2;
        borrow = u64::from(b1) | u64::from(b2);
        if borrow == 0 && iter.len() == 0 {
            break;
        }
    }
}

pub(super) fn update_residual_i64<P: modular::PrimeSpec>(
    residual: &mut Residual,
    rows: &[Vec<(u32, i64)>],
    d: &[u64],
) -> Option<bool> {
    if let Residual::Small(small) = residual {
        let mut overflow_at = None;
        let mut all_zero = true;
        for (idx, (r_i, row)) in small.iter_mut().zip(rows).enumerate() {
            let mut acc = *r_i;
            let mut ok = true;
            for &(col, coeff) in row {
                let d_j = *d.get(col as usize)?;
                // `i64 * u64` fits unconditionally in `i128`:
                // `i64::MIN * u64::MAX = -2^127 + 2^63`, `i64::MAX * u64::MAX < 2^127`.
                // One multiply per term beats branching on `+/-1` coefficients.
                let next = acc.checked_sub(i128::from(coeff) * i128::from(d_j));
                if let Some(val) = next {
                    acc = val;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                overflow_at = Some(idx);
                break;
            }
            if acc == 0 {
                *r_i = 0;
                continue;
            }
            let (q, rem) = digits::div_rem_p::<P>(acc.unsigned_abs());
            if rem != 0 {
                return None;
            }
            let q_i128 = i128::try_from(q).ok()?;
            *r_i = if acc < 0 { -q_i128 } else { q_i128 };
            all_zero = false;
        }
        let Some(start) = overflow_at else {
            return Some(all_zero);
        };
        let mut big: Vec<SignedLimbs> = small.iter().map(|&v| SignedLimbs::from_i128(v)).collect();
        for (r_i, row) in big.get_mut(start..)?.iter_mut().zip(rows.get(start..)?) {
            subtract_row_i64_limbs::<P>(r_i, row, d)?;
        }
        let big_zero = big.iter().all(SignedLimbs::is_zero);
        *residual = Residual::Big(big);
        return Some(big_zero);
    }

    if let Residual::Big(big) = residual {
        let mut all_zero = true;
        for (r_i, row) in big.iter_mut().zip(rows) {
            subtract_row_i64_limbs::<P>(r_i, row, d)?;
            if !r_i.is_zero() {
                all_zero = false;
            }
        }
        return Some(all_zero);
    }

    None
}

fn subtract_row_i64_limbs<P: modular::PrimeSpec>(
    r_i: &mut SignedLimbs,
    row: &[(u32, i64)],
    d: &[u64],
) -> Option<()> {
    let mut small_sum = 0_i128;
    for &(col, coeff) in row {
        let d_j = *d.get(col as usize)?;
        if d_j == 0 || coeff == 0 {
            continue;
        }
        let signed_prod = match coeff {
            1 => i128::from(d_j),
            -1 => -i128::from(d_j),
            _ => i128::from(coeff) * i128::from(d_j),
        };
        if let Some(sum) = small_sum.checked_add(signed_prod) {
            small_sum = sum;
        } else {
            r_i.add_signed_u128(small_sum >= 0, small_sum.unsigned_abs());
            small_sum = signed_prod;
        }
    }
    if small_sum != 0 {
        r_i.add_signed_u128(small_sum >= 0, small_sum.unsigned_abs());
    }
    r_i.div_exact_p::<P>()
}

pub(super) fn update_residual_big<P: modular::PrimeSpec>(
    residual: &mut [SignedLimbs],
    rows: &[Vec<(u32, RowCoeff)>],
    d: &[u64],
    scratch: &mut Vec<u64>,
) -> Option<bool> {
    let mut all_zero = true;
    for (r_i, row) in residual.iter_mut().zip(rows) {
        let mut small_sum = 0_i128;
        for (col, coeff) in row {
            let d_j = *d.get(*col as usize)?;
            if d_j == 0 {
                continue;
            }
            match coeff {
                RowCoeff::Small(c_i64) => {
                    let signed_prod = i128::from(*c_i64) * i128::from(d_j);
                    if let Some(sum) = small_sum.checked_add(signed_prod) {
                        small_sum = sum;
                    } else {
                        r_i.add_signed_u128(small_sum >= 0, small_sum.unsigned_abs());
                        small_sum = signed_prod;
                    }
                }
                RowCoeff::Big { neg, limbs } => {
                    // Subtract `coeff * d_j`, so flip sign of `coeff`.
                    r_i.add_scaled_u64(!*neg, limbs, d_j, scratch);
                }
            }
        }
        if small_sum != 0 {
            r_i.add_signed_u128(small_sum >= 0, small_sum.unsigned_abs());
        }
        r_i.div_exact_p::<P>()?;
        if !r_i.is_zero() {
            all_zero = false;
        }
    }
    Some(all_zero)
}

#[cfg(test)]
mod tests {
    use super::modular;
    use crate::integer::MERSENNE_61;

    fn signed_limbs_to_bigint(s: &super::SignedLimbs) -> num_bigint::BigInt {
        let mut words = Vec::with_capacity(s.limbs.len().saturating_mul(2));
        for &limb in &s.limbs {
            words.push(limb as u32);
            words.push((limb >> 32) as u32);
        }
        let sign = if s.limbs.is_empty() {
            num_bigint::Sign::NoSign
        } else if s.neg {
            num_bigint::Sign::Minus
        } else {
            num_bigint::Sign::Plus
        };
        num_bigint::BigInt::from_slice(sign, &words)
    }

    #[test]
    fn signed_limbs_handles_u128_carries_borrows_and_exact_division() {
        let mut s = super::SignedLimbs::from_i128(0);
        let mut expected = num_bigint::BigInt::from(0_i64);
        let ops = [
            (false, u128::from(u64::MAX)),
            (false, u128::MAX),
            (false, u128::MAX),
            (true, u128::MAX),
            (true, u128::MAX),
            (true, u128::MAX),
            (true, u128::from(u64::MAX) + 1),
            (false, u128::from(i64::MIN.unsigned_abs())),
        ];
        let p1_big = num_bigint::BigInt::from(MERSENNE_61);
        let p2_big = num_bigint::BigInt::from(modular::SECONDARY_PRIME);
        for (neg, mag) in ops {
            s.add_signed_u128(neg, mag);
            let delta = num_bigint::BigInt::from(mag);
            expected += if neg { -delta } else { delta };
            assert_eq!(signed_limbs_to_bigint(&s), expected);
            assert_eq!(
                Some(s.mod_p::<modular::PrimaryPrime>()),
                super::super::mod_p::<modular::PrimaryPrime>(&expected, &p1_big)
            );
            assert_eq!(
                Some(s.mod_p::<modular::SecondaryPrime>()),
                super::super::mod_p::<modular::SecondaryPrime>(&expected, &p2_big)
            );
        }
        for factor in [
            num_bigint::BigInt::from(0_i64),
            num_bigint::BigInt::from(1_i64),
            -(&p1_big * 123_456_789_u64 + 7_u64),
        ] {
            let val = &factor * &p1_big;
            let mut sl = super::SignedLimbs::from_bigint(&val);
            assert!(sl.div_exact_p::<modular::PrimaryPrime>().is_some());
            assert_eq!(signed_limbs_to_bigint(&sl), factor);
        }
        let mut bad = super::SignedLimbs::from_bigint(&-(p2_big * 5_u64 + 1_u64));
        assert!(bad.div_exact_p::<modular::SecondaryPrime>().is_none());
    }

    #[test]
    fn signed_limbs_add_scaled_u64_matches_bigint() {
        let mut s = super::SignedLimbs::from_i128(0);
        let mut expected = num_bigint::BigInt::from(0_i64);
        let mut scratch = Vec::new();
        let base: num_bigint::BigInt =
            (num_bigint::BigInt::from(1_u64) << 130) + num_bigint::BigInt::from(9_876_543_u64);
        let cases = [
            (false, base.clone(), u64::MAX),
            (true, &base * 3_u64, 1_000_000_007_u64),
            (true, &base * 2_u64, u64::MAX),
            (false, &base * 5_u64, u64::MAX / 2),
        ];
        for (neg, factor, scale) in cases {
            let limbs: Vec<u64> = factor.iter_u64_digits().collect();
            s.add_scaled_u64(neg, &limbs, scale, &mut scratch);
            let term = factor * num_bigint::BigInt::from(scale);
            expected += if neg { -term } else { term };
            assert_eq!(signed_limbs_to_bigint(&s), expected);
        }
        let zero_factor: Vec<u64> = expected.iter_u64_digits().collect();
        let flip_neg = expected.sign() == num_bigint::Sign::Plus;
        s.add_scaled_u64(flip_neg, &zero_factor, 1, &mut scratch);
        assert!(s.is_zero());
    }

    #[test]
    fn extreme_i64_u64_product_fits_i128() {
        assert_eq!(
            i128::from(i64::MIN) * i128::from(u64::MAX),
            -170_141_183_460_469_231_722_463_931_679_029_329_920_i128
        );
        assert_eq!(
            i128::from(i64::MAX) * i128::from(u64::MAX),
            170_141_183_460_469_231_704_017_187_605_319_778_305_i128
        );
    }
}
