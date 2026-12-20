//! Deterministic SplitMix64 PRNG for reproducible tests and generators.

/// Deterministic SplitMix64 PRNG with zero external crate dependencies.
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

    /// Returns a deterministic signed integer uniformly distributed in `lo..=hi`.
    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        if lo >= hi {
            return lo;
        }
        let span = u128::try_from(i128::from(hi) - i128::from(lo) + 1).unwrap_or(1);
        let rem = u128::from(self.next_u64()) % span;
        let delta = i128::try_from(rem).unwrap_or(0);

        i64::try_from(i128::from(lo) + delta).unwrap_or(lo)
    }

    /// Returns a deterministic `usize` uniformly distributed in `lo..=hi`.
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

    /// Fills `buf` deterministically with pseudo-random bytes.
    pub fn fill_bytes(&mut self, buf: &mut [u8]) {
        let mut idx = 0_usize;
        while idx < buf.len() {
            let bytes = self.next_u64().to_le_bytes();
            let take = bytes.len().min(buf.len() - idx);
            if let (Some(dst), Some(src)) = (buf.get_mut(idx..idx + take), bytes.get(..take)) {
                dst.copy_from_slice(src);
            }
            idx += take;
        }
    }
}
