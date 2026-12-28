//! Canonical deterministic pseudo-random number generator (`SplitMix64`).
//!
//! Provides a single seedable, thread-schedule-independent stream shared across the
//! entire workspace. Identical seeds and coordinates always emit bit-identical sequences.
//!
//! # References
//!
//! - G. L. Steele Jr., D. Lea, and C. H. Flood (2014), "Fast Splittable Pseudorandom
//!   Number Generators", *Proceedings of OOPSLA 2014*, ACM, pp. 453-472.

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_1: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX_2: u64 = 0x94D0_49BB_1331_11EB;

/// Deterministic `SplitMix64` generator.
///
/// Intentionally not `Copy` so callers cannot duplicate stream state implicitly.
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical type name required at crate::rng"
)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    /// Creates a generator initialized from a raw 64-bit `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> DeterministicRng {
        DeterministicRng {
            state: Self::mix(seed ^ GAMMA),
        }
    }

    /// Builds a deterministic stream keyed by `(seed, level, restart, worker)`.
    pub(crate) fn from_worker_coords(
        seed: u64,
        level: u32,
        restart: u32,
        worker: u16,
    ) -> DeterministicRng {
        let coords = (u64::from(restart) << 32) | u64::from(level);
        let mut s = Self::mix((seed ^ GAMMA).wrapping_add(coords));
        s = Self::mix(s ^ (u64::from(worker).wrapping_mul(MIX_1)));
        s = Self::mix(s.wrapping_add(GAMMA));
        DeterministicRng { state: s }
    }

    /// Returns the internal 64-bit state word for reproducibility diagnostics.
    #[must_use]
    pub const fn state(&self) -> u64 {
        self.state
    }

    /// Advances the stream and returns the next 64-bit output.
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GAMMA);
        Self::mix(self.state)
    }

    /// Advances the stream and returns the upper 32 bits.
    pub const fn next_u32(&mut self) -> u32 {
        let [_, _, _, _, h0, h1, h2, h3] = self.next_u64().to_le_bytes();
        u32::from_le_bytes([h0, h1, h2, h3])
    }

    /// Returns a uniformly distributed index in `0..upper` (`0` when `upper <= 1`).
    pub fn next_index(&mut self, upper: usize) -> usize {
        let upper_u64 = {
            #[cfg(target_pointer_width = "64")]
            {
                u64::from_le_bytes(upper.to_le_bytes())
            }
            #[cfg(target_pointer_width = "32")]
            {
                let [b0, b1, b2, b3] = upper.to_le_bytes();
                u64::from_le_bytes([b0, b1, b2, b3, 0, 0, 0, 0])
            }
        };
        let value = self.next_bounded(upper_u64);
        #[cfg(target_pointer_width = "64")]
        {
            usize::from_le_bytes(value.to_le_bytes())
        }
        #[cfg(target_pointer_width = "32")]
        {
            let [b0, b1, b2, b3, ..] = value.to_le_bytes();
            usize::from_le_bytes([b0, b1, b2, b3])
        }
    }

    /// Returns a uniformly distributed integer in `0..upper` (`0` when `upper <= 1`).
    pub fn next_bounded(&mut self, upper: u64) -> u64 {
        if upper <= 1 {
            return 0;
        }
        let threshold = upper.wrapping_neg() % upper;
        loop {
            let candidate = self.next_u64();
            if candidate >= threshold {
                return candidate % upper;
            }
        }
    }

    /// Returns a uniformly distributed finite float in `[0.0, 1.0)`.
    #[expect(
        clippy::disallowed_methods,
        reason = "canonical uniform [0.0, 1.0) IEEE-754 mantissa construction"
    )]
    pub fn next_f64(&mut self) -> f64 {
        let top_53 = self.next_u64() >> 11;
        f64::from_bits(0x3FF0_0000_0000_0000 | top_53) - 1.0
    }

    /// Deterministically derives an independent child generator from this stream.
    #[must_use]
    pub const fn split(&mut self) -> DeterministicRng {
        DeterministicRng {
            state: DeterministicRng::mix(self.next_u64() ^ GAMMA),
        }
    }

    /// Performs an in-place deterministic Fisher-Yates shuffle on `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let mut i = slice.len();
        while i > 1 {
            i -= 1;
            let j = self.next_index(i + 1);
            slice.swap(i, j);
        }
    }

    const fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(MIX_1);
        z = (z ^ (z >> 27)).wrapping_mul(MIX_2);
        z ^ (z >> 31)
    }
}
