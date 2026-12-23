//! Cached-factor quotient reduction for repeated fixed-denominator fraction reductions.
//!
//! Given a cached positive divisor `p | d` with `q_p = d / p` and a positive numerator `n`,
//! writes `n = k * p + r` (`0 <= r < p`). Whenever `r == 0`, `gcd(n, d) = p * gcd(k, q_p)`.
//! Whenever `r > 0` and `r / p == u / e` in lowest terms with `0 < u < e < 2^62`, elementary
//! divisibility implies `e | p`, `c = p / e` divides both `n` and `d`, `n / c = k * e + u`,
//! `d / c = q_p * e`, and `gcd(k * e + u, e) == gcd(u, e) == 1`. Therefore
//! `gcd(n, d) = c * gcd(k * e + u, q_p)`, shrinking both operands of the GCD and exact divisions
//! to the much smaller unshared cofactors.

#[cfg(test)]
mod tests;

use num_traits::{Euclid as _, One as _, Zero as _};

/// Minimum bit length of a cached divisor before attempting quotient reduction.
pub(super) const MIN_CACHED_FACTOR_BITS: u64 = 256;

/// Cached factor `factor | denom` and its exact cofactor `cofactor = denom / factor`.
#[derive(Clone, Debug)]
pub(super) struct CachedFactor {
    factor: num_bigint::BigUint,
    cofactor: num_bigint::BigUint,
    factor_bits: u64,
    factor_low0: u64,
}

impl CachedFactor {
    #[inline]
    pub(super) fn from_factor_and_cofactor(
        factor: num_bigint::BigUint,
        cofactor: num_bigint::BigUint,
    ) -> Option<Self> {
        let factor_bits = factor.bits();
        if factor_bits < MIN_CACHED_FACTOR_BITS || factor.is_zero() || cofactor.is_zero() {
            return None;
        }
        let factor_low0 = factor.iter_u64_digits().next().unwrap_or(0);
        Some(Self {
            factor,
            cofactor,
            factor_bits,
            factor_low0,
        })
    }

    #[inline]
    fn div_rem_factor(
        &self,
        n: &num_bigint::BigUint,
    ) -> (num_bigint::BigUint, num_bigint::BigUint) {
        if n.bits() < self.factor_bits || n < &self.factor {
            (num_bigint::BigUint::zero(), n.clone())
        } else {
            n.div_rem_euclid(&self.factor)
        }
    }

    /// Attempts to reduce `n / denom` (where `denom = self.factor * self.cofactor`) in lowest
    /// terms using `self.factor`.
    ///
    /// On success returns `Some((rn, rd, next_cache))` with `gcd(rn, rd) == 1` and
    /// `rn / rd == n / denom` identically. Returns `None` when `n` does not share a small-index
    /// divisor of `self.factor`.
    pub(super) fn try_reduce_pair(
        &self,
        n: &num_bigint::BigUint,
        gcd_scratch: &mut super::GcdScratch,
        div_scratch: &mut super::exact_div::ExactDivScratch,
    ) -> Option<(num_bigint::BigUint, num_bigint::BigUint, Option<Self>)> {
        if n.is_zero() {
            return None;
        }
        let (k, r) = self.div_rem_factor(n);
        if r.is_zero() {
            let g_rem = super::gcd_biguint_ref_with_scratch(&k, &self.cofactor, gcd_scratch);
            if g_rem.is_one() {
                return Some((k, self.cofactor.clone(), Some(self.clone())));
            }
            let rn = super::exact_div::exact_div_biguint(&k, &g_rem, div_scratch);
            let rd = super::exact_div::exact_div_biguint(&self.cofactor, &g_rem, div_scratch);
            let next_factor = &self.factor * &g_rem;
            let next = Self::from_factor_and_cofactor(next_factor, rd.clone());
            return Some((rn, rd, next));
        }

        let (u, e) = super::small_ratio::try_small_ratio(
            &r,
            &self.factor,
            self.factor_bits,
            self.factor_low0,
        )?;
        debug_assert!(u > 0 && u < e);
        let m = if k.is_zero() {
            num_bigint::BigUint::from(u)
        } else {
            k * e + u
        };
        let g_rem = super::gcd_biguint_ref_with_scratch(&m, &self.cofactor, gcd_scratch);
        let (rn, rd) = if g_rem.is_one() {
            (m, &self.cofactor * e)
        } else {
            (
                super::exact_div::exact_div_biguint(&m, &g_rem, div_scratch),
                super::exact_div::exact_div_biguint(&self.cofactor, &g_rem, div_scratch) * e,
            )
        };
        let c = &self.factor / e;
        let next_factor = if g_rem.is_one() { c } else { c * &g_rem };
        let next_cache = Self::from_factor_and_cofactor(next_factor, rd.clone());
        Some((rn, rd, next_cache))
    }

    /// Attempts to compute `gcd(n, denom)` (where `denom = self.factor * self.cofactor`) using
    /// `self.factor`.
    ///
    /// On success returns `Some((g, next_cache))` with `g == gcd(n, denom)` identically.
    pub(super) fn try_gcd(
        &self,
        n: &num_bigint::BigUint,
        gcd_scratch: &mut super::GcdScratch,
    ) -> Option<(num_bigint::BigUint, Option<Self>)> {
        if n.is_zero() {
            return None;
        }
        let (k, r) = self.div_rem_factor(n);
        if r.is_zero() {
            let g_rem = super::gcd_biguint_ref_with_scratch(&k, &self.cofactor, gcd_scratch);
            if g_rem.is_one() {
                return Some((self.factor.clone(), Some(self.clone())));
            }
            let g = &self.factor * &g_rem;
            let next_cofactor = &self.cofactor / &g_rem;
            let next = Self::from_factor_and_cofactor(g.clone(), next_cofactor);
            return Some((g, next));
        }

        let (u, e) = super::small_ratio::try_small_ratio(
            &r,
            &self.factor,
            self.factor_bits,
            self.factor_low0,
        )?;
        debug_assert!(u > 0 && u < e);
        let m = if k.is_zero() {
            num_bigint::BigUint::from(u)
        } else {
            k * e + u
        };
        let g_rem = super::gcd_biguint_ref_with_scratch(&m, &self.cofactor, gcd_scratch);
        let c = &self.factor / e;
        if g_rem.is_one() {
            let next_cofactor = &self.cofactor * e;
            let next_cache = Self::from_factor_and_cofactor(c.clone(), next_cofactor);
            return Some((c, next_cache));
        }
        let g = c * &g_rem;
        let next_cofactor = (&self.cofactor / &g_rem) * e;
        let next_cache = Self::from_factor_and_cofactor(g.clone(), next_cofactor);
        Some((g, next_cache))
    }
}
