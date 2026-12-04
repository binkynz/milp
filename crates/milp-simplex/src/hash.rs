//! SplitMix64 mixing function.
//!
//! The only source of randomness: every 'random' choice is a fixed function of seed and index.
//!
//! # References
//!
//! - Guy L. Steele Jr., Doug Lea, Christine H. Flood (2014). Fast splittable pseudorandom number generators. Proc. OOPSLA '14, pp. 453-472.

// SplitMix64's finaliser: a fixed, well-mixed map of 64 bits, the one hash the engine uses for
// its seeded spreads, its basis fingerprints, its sample positions and its path digest.
pub(crate) struct SplitMix;

impl SplitMix {
    pub(crate) fn mix(value: u64) -> u64 {
        let mut z = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}
