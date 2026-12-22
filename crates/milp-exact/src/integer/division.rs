//! Jebelean exact and floor division implementations for [`super::Division`] and
//! [`super::Divisor`].

use std::cmp::Ordering;

impl super::Division {
    /// Returns `numerator / divisor` when `divisor` divides `numerator` exactly, or `None` when
    /// `divisor == 0`, does not divide, or overflows.
    pub fn exact<I: super::Integer>(numerator: &I, divisor: &I) -> Option<I> {
        if *divisor == I::ZERO {
            return None;
        }
        if *numerator == I::ZERO {
            return Some(I::ZERO);
        }
        let twos = divisor.trailing_zeros();
        let shifted_num;
        let shifted_div;
        let (numerator, odd) = if twos == 0 {
            (numerator, divisor)
        } else {
            if numerator.trailing_zeros() < twos {
                return None;
            }
            shifted_num = numerator.floor_shr(twos);
            shifted_div = divisor.floor_shr(twos);
            (&shifted_num, &shifted_div)
        };
        if *odd == I::ONE {
            return Some(*numerator);
        }
        if *odd == I::from_i128(-1) {
            return numerator.checked_neg();
        }
        if let Some(odd_i) = odd.to_i128() {
            let mag = odd_i.unsigned_abs();
            if let Ok(d) = u64::try_from(mag) {
                let q = numerator.exact_div_odd_u64(d, super::inv_mod_2_64(d))?;
                return if odd_i < 0 { q.checked_neg() } else { Some(q) };
            }
        }

        let quotient = if I::CORRECTION_ONLY {
            let odd_bits = odd.bit_length();
            let num_bits = numerator.bit_length();
            if num_bits < odd_bits {
                return None;
            }
            let bits = num_bits
                .saturating_sub(odd_bits)
                .saturating_add(2)
                .min(I::BITS);
            numerator
                .wrapping_mul_low(&super::Division::inverse(odd, bits), bits)
                .sign_extended(bits)
        } else {
            numerator.wrapping_mul(&super::Division::inverse(odd, I::BITS))
        };
        (quotient.checked_mul(odd)? == *numerator).then_some(quotient)
    }

    /// Returns `floor(numerator / divisor)` for a strictly positive `divisor`, or `None` if
    /// `divisor <= 0` or intermediate arithmetic overflows.
    pub fn floor<I: super::Integer>(numerator: &I, divisor: &I) -> Option<I> {
        if divisor.signum() != Ordering::Greater {
            return None;
        }
        if !numerator.is_negative() {
            return numerator.divide(divisor);
        }

        let magnitude = numerator.checked_neg()?;
        let quotient = magnitude.divide(divisor)?;
        let negated = quotient.checked_neg()?;
        if quotient.checked_mul(divisor)? == magnitude {
            Some(negated)
        } else {
            negated.checked_sub(&I::ONE)
        }
    }

    // An odd number's inverse modulo 2^64 takes 5 u64 Newton steps; each subsequent step doubles
    // the exact low bits up to `bits`.
    fn inverse<I: super::Integer>(odd: &I, bits: u32) -> I {
        let low = super::inv_mod_2_64(odd.low_u64());
        let mut inverse = I::from_i128(i128::from(low));
        if bits <= 64 {
            return inverse.low(bits);
        }
        let two = I::from_i128(2);
        let mut right = 64_u32;
        while right < bits {
            right = right.saturating_mul(2).min(bits);
            if I::CORRECTION_ONLY {
                let product = odd.wrapping_mul_low(&inverse, right);
                inverse = inverse.wrapping_mul_low(&two.wrapping_sub(&product), right);
            } else {
                inverse = inverse.wrapping_mul(&two.wrapping_sub(&odd.wrapping_mul(&inverse)));
            }
        }
        inverse
    }
}

impl<I: super::Integer> super::Divisor<I> {
    /// Prepares a reusable exact divisor, returning `None` if `divisor == 0`.
    pub fn new(divisor: &I) -> Option<super::Divisor<I>> {
        super::Divisor::new_up_to(divisor, I::BITS)
    }

    // Prepares an exact divisor whose inverse is only needed up to `max_bits` bits.
    pub(super) fn new_up_to(divisor: &I, max_bits: u32) -> Option<super::Divisor<I>> {
        if *divisor == I::ZERO {
            return None;
        }
        let twos = divisor.trailing_zeros();
        let odd = if twos == 0 {
            *divisor
        } else {
            divisor.floor_shr(twos)
        };
        if odd == I::ONE || odd == I::from_i128(-1) {
            return Some(super::Divisor {
                twos,
                odd,
                odd_bits: 1,
                odd_res: 0,
                odd_u64: None,
                inverse: I::ONE,
            });
        }
        let odd_u64 = odd.to_i128().and_then(|v| {
            u64::try_from(v.unsigned_abs())
                .ok()
                .map(|m| (m, super::inv_mod_2_64(m), v < 0))
        });
        if odd_u64.is_some() {
            return Some(super::Divisor {
                twos,
                odd,
                odd_bits: 0,
                odd_res: 0,
                odd_u64,
                inverse: I::ONE,
            });
        }
        let bits = if I::CORRECTION_ONLY {
            max_bits.min(I::BITS)
        } else {
            I::BITS
        };
        Some(super::Divisor {
            twos,
            odd,
            odd_bits: odd.bit_length(),
            odd_res: odd.residue(super::MERSENNE_61),
            odd_u64: None,
            inverse: super::Division::inverse(&odd, bits),
        })
    }

    /// Returns `numerator / divisor` when exact, verified by full multiplication.
    #[inline]
    pub fn exact(&self, numerator: &I) -> Option<I> {
        if let Some(fast) = self.fast_exact(numerator) {
            return fast;
        }
        let (shifted, quotient) = self.quotient_candidate(numerator)?;
        let Some(quotient) = quotient else {
            return Some(shifted);
        };
        (quotient.checked_mul(&self.odd)? == shifted).then_some(quotient)
    }

    /// Exact division specialized for Bareiss steps where Sylvester's identity guarantees
    /// divisibility: verifies in `O(L)` modulo `2^61 - 1` and falls back to full multiplication on
    /// mismatch.
    #[inline]
    pub fn exact_bareiss(&self, numerator: &I) -> Option<I> {
        if let Some(fast) = self.fast_exact(numerator) {
            return fast;
        }
        let (shifted, quotient) = self.quotient_candidate(numerator)?;
        let Some(quotient) = quotient else {
            return Some(shifted);
        };
        if super::mul_mod_mersenne(quotient.residue(super::MERSENNE_61), self.odd_res)
            == shifted.residue(super::MERSENNE_61)
        {
            return Some(quotient);
        }
        (quotient.checked_mul(&self.odd)? == shifted).then_some(quotient)
    }

    #[inline]
    fn fast_exact(&self, numerator: &I) -> Option<Option<I>> {
        if *numerator == I::ZERO {
            return Some(Some(I::ZERO));
        }
        if let Some((d, inv, neg)) = self.odd_u64 {
            let q = if self.twos == 0 {
                match numerator.exact_div_odd_u64(d, inv) {
                    Some(q) => q,
                    None => return Some(None),
                }
            } else {
                if numerator.trailing_zeros() < self.twos {
                    return Some(None);
                }
                match numerator.floor_shr(self.twos).exact_div_odd_u64(d, inv) {
                    Some(q) => q,
                    None => return Some(None),
                }
            };
            return Some(if neg { q.checked_neg() } else { Some(q) });
        }
        if self.twos == 0 {
            if self.odd == I::ONE {
                return Some(Some(*numerator));
            }
            if self.odd == I::from_i128(-1) {
                return Some(numerator.checked_neg());
            }
        }
        None
    }

    #[inline]
    fn quotient_candidate(&self, numerator: &I) -> Option<(I, Option<I>)> {
        let shifted = if self.twos == 0 {
            *numerator
        } else {
            if numerator.trailing_zeros() < self.twos {
                return None;
            }
            numerator.floor_shr(self.twos)
        };
        if self.odd == I::ONE {
            return Some((shifted, None));
        }
        if self.odd == I::from_i128(-1) {
            return Some((shifted.checked_neg()?, None));
        }
        let quotient = if I::CORRECTION_ONLY {
            let num_bits = shifted.bit_length();
            if num_bits < self.odd_bits {
                return None;
            }
            let bits = num_bits
                .saturating_sub(self.odd_bits)
                .saturating_add(2)
                .min(I::BITS);
            shifted
                .wrapping_mul_low(&self.inverse, bits)
                .sign_extended(bits)
        } else {
            shifted.wrapping_mul(&self.inverse)
        };
        Some((shifted, Some(quotient)))
    }
}
