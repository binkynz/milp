//! Shared low-level hashing and deterministic sorting primitives.

#[cfg(feature = "threads")]
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Standard 64-bit FNV-1a offset basis.
pub const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Standard 64-bit FNV-1a prime multiplier.
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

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
