//! Shared lossless numeric conversions, bit iteration, hashing, and deterministic sorting.

use std::iter::FusedIterator;
#[cfg(feature = "threads")]
use std::sync::{Mutex, MutexGuard, PoisonError};

#[cfg(not(any(target_pointer_width = "32", target_pointer_width = "64")))]
compile_error!("milp-core requires a 32-bit or 64-bit pointer width");

/// Standard 64-bit FNV-1a offset basis.
pub const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Standard 64-bit FNV-1a prime multiplier.
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Losslessly widens a `u32` to `usize` on 32-bit and 64-bit targets.
#[must_use]
#[cfg(target_pointer_width = "64")]
pub const fn u32_to_usize(value: u32) -> usize {
    let [b0, b1, b2, b3] = value.to_le_bytes();
    usize::from_le_bytes([b0, b1, b2, b3, 0, 0, 0, 0])
}

/// Losslessly widens a `u32` to `usize` on 32-bit and 64-bit targets.
#[must_use]
#[cfg(target_pointer_width = "32")]
pub const fn u32_to_usize(value: u32) -> usize {
    usize::from_le_bytes(value.to_le_bytes())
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

/// Computes the deterministic 64-bit FNV-1a hash of `bytes`.
#[must_use]
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_64_OFFSET_BASIS, bytes)
}

/// Folds `bytes` into an existing 64-bit FNV-1a hash `state`.
#[must_use]
pub const fn fnv1a_64_update(mut state: u64, mut bytes: &[u8]) -> u64 {
    while let Some((&byte, rest)) = bytes.split_first() {
        state ^= byte as u64;
        state = state.wrapping_mul(FNV1A_64_PRIME);
        bytes = rest;
    }
    state
}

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

#[cfg(feature = "threads")]
pub(crate) fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Widens `u16` to `usize` losslessly in `const` contexts.
#[inline]
#[must_use]
pub const fn u16_to_usize(value: u16) -> usize {
    value as usize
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

/// Clamps `value` to `[lo, hi]` using [`f64_max`] and [`f64_min`], propagating `NaN`.
#[inline]
#[must_use]
pub fn f64_clamp(value: f64, lo: f64, hi: f64) -> f64 {
    f64_min(f64_max(value, lo), hi)
}

/// Validates that `count` fits in `u32`, returning `None` on overflow.
#[inline]
#[must_use]
pub fn checked_u32(count: usize) -> Option<u32> {
    u32::try_from(count).ok()
}

/// Narrows an exact `i128` model coefficient or bound to `i64`, rejecting `i64::MIN`
/// so exact negation and magnitude extraction never overflow.
#[inline]
#[must_use]
pub fn narrow_model_i64(value: i128) -> Option<i64> {
    match i64::try_from(value) {
        Ok(narrowed) if narrowed != i64::MIN => Some(narrowed),
        _ => None,
    }
}

/// Shifts a finite `i64` endpoint by `delta` in `i128` and narrows back via
/// [`narrow_model_i64`], leaving [`crate::domain::Endpoint::Unbounded`] unchanged.
#[inline]
#[must_use]
pub fn shift_endpoint_i128(
    endpoint: crate::domain::Endpoint<i64>,
    delta: i128,
) -> Option<crate::domain::Endpoint<i64>> {
    match endpoint {
        crate::domain::Endpoint::Unbounded => Some(crate::domain::Endpoint::Unbounded),
        crate::domain::Endpoint::Finite(bound) => i128::from(bound)
            .checked_add(delta)
            .and_then(narrow_model_i64)
            .map(crate::domain::Endpoint::Finite),
    }
}
