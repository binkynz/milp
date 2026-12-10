//! Shared Kernel v3 structure-aware fuzz harnesses and exact differential oracles.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

pub mod harness;
pub mod oracle;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use num_rational::BigRational;

use milp::exact;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

/// Deterministic SplitMix64 PRNG.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Seeds a deterministic `SplitMix64` stream.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Generates the next 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a deterministic signed integer in `lo..=hi`.
    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        if lo >= hi {
            return lo;
        }
        let span = u128::try_from(i128::from(hi) - i128::from(lo) + 1).unwrap_or(1);
        let rem = u128::from(self.next_u64()) % span;
        let delta = i128::try_from(rem).unwrap_or(0);

        i64::try_from(i128::from(lo) + delta).unwrap_or(lo)
    }

    /// Returns a deterministic `usize` in `lo..=hi`.
    pub fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        if lo >= hi {
            return lo;
        }
        let span = u64::try_from(hi - lo + 1).unwrap_or(1);
        let rem = self.next_u64() % span;

        lo + usize::try_from(rem).unwrap_or(0)
    }

    /// Returns `true` with probability `num / den`.
    pub fn coin(&mut self, num: u64, den: u64) -> bool {
        if den == 0 {
            return false;
        }
        (self.next_u64() % den) < num
    }
}

/// Converts a [`BigRational`] into [`exact::Rational`].
#[must_use]
pub fn to_facade_rational(value: &BigRational) -> exact::Rational {
    exact::Rational::from_big(value.clone())
}

/// Returns a unique temporary file path in `std::env::temp_dir()`.
#[must_use]
pub fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}_{}_{seq}.{ext}", std::process::id()))
}
