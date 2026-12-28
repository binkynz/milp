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
