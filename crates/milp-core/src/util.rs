//! Shared lossless numeric conversions, bit iteration, and deterministic sorting.
//!
//! Also hosts float-valued inherent methods for [`IndexVec`] and [`DeterministicRng`]
//! so `index` and `rng` remain strictly float-free under `NO_FLOAT_IN_EXACT_ZONE`.

use std::iter::FusedIterator;

use crate::index::{DimensionError, IndexVec, Key};
use crate::rng::DeterministicRng;

#[cfg(not(any(target_pointer_width = "32", target_pointer_width = "64")))]
compile_error!("milp-core requires a 32-bit or 64-bit pointer width");

/// Losslessly widens a `u32` to `usize` on 32-bit and 64-bit targets.
#[must_use]
pub const fn u32_to_usize(value: u32) -> usize {
    crate::index::u32_to_usize(value)
}

/// Losslessly widens a `usize` to `u64` on 32-bit and 64-bit targets.
#[must_use]
#[cfg(target_pointer_width = "64")]
pub const fn usize_to_u64(value: usize) -> u64 {
    u64::from_le_bytes(value.to_le_bytes())
}

/// Losslessly widens a `usize` to `u64` on 32-bit and 64-bit targets.
#[must_use]
#[cfg(target_pointer_width = "32")]
pub const fn usize_to_u64(value: usize) -> u64 {
    let [b0, b1, b2, b3] = value.to_le_bytes();
    u64::from_le_bytes([b0, b1, b2, b3, 0, 0, 0, 0])
}

/// Splits a `u64` into `(high, low)` 32-bit halves without truncating casts.
#[must_use]
pub const fn split_u64(value: u64) -> (u32, u32) {
    let [l0, l1, l2, l3, h0, h1, h2, h3] = value.to_le_bytes();
    (
        u32::from_le_bytes([h0, h1, h2, h3]),
        u32::from_le_bytes([l0, l1, l2, l3]),
    )
}

/// Saturatingly narrows a `u128` to `u64`.
#[must_use]
pub const fn saturating_u64(value: u128) -> u64 {
    if (value >> 64) != 0 {
        return u64::MAX;
    }
    let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = value.to_le_bytes();
    u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
}

/// Converts a `u64` to `f64` (exact for values below `2^53`) without precision-loss casts.
#[must_use]
pub fn u64_to_f64(value: u64) -> f64 {
    let (hi, lo) = split_u64(value);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

/// Converts any signed `i64` to `f64` (exact for magnitudes below `2^53`) without precision-loss casts.
#[must_use]
pub fn i64_to_f64(value: i64) -> f64 {
    let mag = u64_to_f64(value.unsigned_abs());
    if value < 0 { -mag } else { mag }
}

/// Saturating truncation of `f64` to `u64` (`<= 0`, `-0.0`, or `NaN` -> `0`; `>= 2^64` or
/// `+inf` -> `u64::MAX`), implemented via [`milp_exact::Dyadic::from_f64`].
#[must_use]
pub fn f64_to_u64_saturating(value: f64) -> u64 {
    let Some(dyadic) = milp_exact::Dyadic::from_f64(value) else {
        return if value.is_sign_positive() && value.is_infinite() {
            u64::MAX
        } else {
            0
        };
    };
    if dyadic.mantissa() <= 0 {
        return 0;
    }
    let mag = dyadic.mantissa().unsigned_abs();
    let exp = dyadic.exponent();
    if exp >= 0 {
        let shift = exp.unsigned_abs();
        if shift >= u64::BITS || mag.leading_zeros() < shift {
            u64::MAX
        } else {
            mag << shift
        }
    } else {
        let shift = exp.unsigned_abs();
        if shift >= u64::BITS { 0 } else { mag >> shift }
    }
}

/// Iterator over the indices of set bits in a `u64` mask in ascending order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitIter(u64);

/// Returns an iterator yielding each set bit index (`0..64`) in `mask` in ascending order.
#[must_use]
pub const fn set_bits(mask: u64) -> BitIter {
    BitIter(mask)
}

impl Iterator for BitIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let bit = u32_to_usize(self.0.trailing_zeros());
        self.0 &= self.0 - 1;
        Some(bit)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let count = u32_to_usize(self.0.count_ones());
        (count, Some(count))
    }
}

impl ExactSizeIterator for BitIter {}

impl FusedIterator for BitIter {}

/// Sorts `items` by descending `score` under [`f64::total_cmp`], breaking ties by
/// ascending `key`.
pub fn sort_by_score_desc<T, K: Ord>(
    items: &mut [T],
    score: impl Fn(&T) -> f64,
    key: impl Fn(&T) -> K,
) {
    items.sort_by(|a, b| {
        score(b)
            .total_cmp(&score(a))
            .then_with(|| key(a).cmp(&key(b)))
    });
}

/// Widens `u16` to `usize` losslessly.
#[inline]
#[must_use]
pub fn u16_to_usize(value: u16) -> usize {
    usize::from(value)
}

/// Widens `u32` to `u64` losslessly in `const` contexts.
#[inline]
#[must_use]
pub const fn u32_to_u64(value: u32) -> u64 {
    let [b0, b1, b2, b3] = value.to_le_bytes();
    u64::from_le_bytes([b0, b1, b2, b3, 0, 0, 0, 0])
}

/// Returns the larger of `a` and `b` under [`f64::total_cmp`], propagating `NaN` if either input is `NaN`.
#[inline]
#[must_use]
pub fn f64_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a.total_cmp(&b).is_ge() {
        a
    } else {
        b
    }
}

/// Returns the smaller of `a` and `b` under [`f64::total_cmp`], propagating `NaN` if either input is `NaN`.
#[inline]
#[must_use]
pub fn f64_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a.total_cmp(&b).is_le() {
        a
    } else {
        b
    }
}

/// Narrows an exact `i128` model coefficient or bound to `i64`, rejecting `i64::MIN`
/// so exact negation and magnitude extraction never overflow.
#[inline]
#[must_use]
pub fn narrow_model_i64(value: i128) -> Option<i64> {
    match i64::try_from(value) {
        Ok(narrowed) if narrowed != i64::MIN => Some(narrowed),
        Ok(_) | Err(_) => None,
    }
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Deterministic 64-bit FNV-1a hasher for reproducible cross-platform fingerprinting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FnvHasher(u64);

impl FnvHasher {
    /// Creates a new hasher initialized with the 64-bit FNV-1a offset basis.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(FNV_OFFSET_BASIS)
    }

    /// Mixes a single byte into the hash state.
    #[inline]
    pub const fn write_u8(&mut self, value: u8) {
        self.0 ^= u64::from_le_bytes([value, 0, 0, 0, 0, 0, 0, 0]);
        self.0 = self.0.wrapping_mul(FNV_PRIME);
    }

    /// Mixes a `u32` into the hash state in little-endian byte order.
    #[inline]
    pub const fn write_u32(&mut self, value: u32) {
        let [b0, b1, b2, b3] = value.to_le_bytes();
        self.write_u8(b0);
        self.write_u8(b1);
        self.write_u8(b2);
        self.write_u8(b3);
    }

    /// Mixes a `u64` into the hash state in little-endian byte order.
    #[inline]
    pub const fn write_u64(&mut self, value: u64) {
        let [b0, b1, b2, b3, b4, b5, b6, b7] = value.to_le_bytes();
        self.write_u8(b0);
        self.write_u8(b1);
        self.write_u8(b2);
        self.write_u8(b3);
        self.write_u8(b4);
        self.write_u8(b5);
        self.write_u8(b6);
        self.write_u8(b7);
    }

    /// Mixes an `i64` into the hash state in little-endian byte order.
    #[inline]
    pub const fn write_i64(&mut self, value: i64) {
        let [b0, b1, b2, b3, b4, b5, b6, b7] = value.to_le_bytes();
        self.write_u8(b0);
        self.write_u8(b1);
        self.write_u8(b2);
        self.write_u8(b3);
        self.write_u8(b4);
        self.write_u8(b5);
        self.write_u8(b6);
        self.write_u8(b7);
    }

    /// Mixes a slice of bytes into the hash state.
    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u8(byte);
        }
    }

    /// Returns the current 64-bit hash digest.
    #[inline]
    #[must_use]
    pub const fn finish(&self) -> u64 {
        self.0
    }
}

impl Default for FnvHasher {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Returns the largest finite absolute value in `values` (`0.0` when empty or when all
/// entries are zero or non-finite).
#[must_use]
pub fn max_finite_abs(values: &[f64]) -> f64 {
    let mut peak = crate::units::Peak::ZERO;
    for &value in values {
        if value.is_finite() {
            peak.raise(value.abs());
        }
    }
    peak.get()
}

/// Compares two `f64` slices for exact equality under [`f64::total_cmp`].
#[must_use]
pub fn total_eq_slice(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.total_cmp(y).is_eq())
}

/// Normalizes `-0.0` to `+0.0`, leaving all other floating-point values unchanged.
#[must_use]
pub fn canonical_zero(v: f64) -> f64 {
    if v.total_cmp(&-0.0).is_eq() { 0.0 } else { v }
}

impl<K: Key> IndexVec<K, f64> {
    /// Returns the inner product with `other`, or `None` if lengths disagree.
    #[must_use]
    pub fn dot(&self, other: &IndexVec<K, f64>) -> Option<f64> {
        let lhs = self.as_slice();
        let rhs = other.as_slice();
        if lhs.len() != rhs.len() {
            return None;
        }
        Some(lhs.iter().zip(rhs).map(|(a, b)| a * b).sum())
    }

    /// Adds `alpha * other` to `self`.
    ///
    /// # Errors
    ///
    /// Returns [`DimensionError`] if lengths disagree.
    pub fn axpy(&mut self, alpha: f64, other: &IndexVec<K, f64>) -> Result<(), DimensionError> {
        let rhs = other.as_slice();
        let lhs = self.as_mut_slice();
        if lhs.len() != rhs.len() {
            return Err(DimensionError {
                expected: lhs.len(),
                actual: rhs.len(),
            });
        }
        for (slot, delta) in lhs.iter_mut().zip(rhs) {
            *slot += alpha * delta;
        }
        Ok(())
    }

    /// Returns the largest absolute entry (`0.0` when empty, `NaN` if any entry is `NaN`).
    #[must_use]
    pub fn norm_inf(&self) -> f64 {
        let mut peak = crate::units::Peak::ZERO;
        for &value in self.as_slice() {
            peak.raise_abs(value);
        }
        peak.get()
    }
}

impl DeterministicRng {
    /// Returns a uniformly distributed finite float in `[0.0, 1.0)`.
    #[expect(
        clippy::disallowed_methods,
        reason = "canonical uniform [0.0, 1.0) IEEE-754 mantissa construction"
    )]
    pub fn next_f64(&mut self) -> f64 {
        let top_53 = self.next_u64() >> 11;
        f64::from_bits(0x3FF0_0000_0000_0000 | top_53) - 1.0
    }
}
