//! Shared IEEE-754 boundary-value alphabets for numerical predicate torture tests.
//!
//! Feeds signed zeros, subnormals, tolerance-straddling magnitudes, overflow thresholds,
//! infinities, and `NaN` through numerical comparisons, norms, ratio tests, and
//! rational reconstruction routines so edge-case regressions fail deterministically.

/// Comprehensive IEEE-754 `f64` edge alphabet covering zeros, subnormals,
/// tolerance boundaries, extreme finite scales, infinities, and `NaN`.
pub const IEEE_EDGE_F64: &[f64] = &[
    0.0,
    -0.0,
    f64::MIN_POSITIVE,
    1e-12,
    1e-8,
    1.1e-8,
    -1.1e-8,
    1.0,
    -1.0,
    1e8,
    -1e8,
    1e154,
    1e308,
    -1e308,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
];

/// Strictly finite subset of [`IEEE_EDGE_F64`].
pub const IEEE_FINITE_EDGE_F64: &[f64] = &[
    0.0,
    -0.0,
    f64::MIN_POSITIVE,
    1e-12,
    1e-8,
    1.1e-8,
    -1.1e-8,
    1.0,
    -1.0,
    1e8,
    -1e8,
    1e154,
    1e308,
    -1e308,
];

/// Combinator namespace over IEEE-754 boundary-value slices.
pub struct IeeeEdgeAlphabet;

impl IeeeEdgeAlphabet {
    /// Returns all ordered pairs `(a, b)` drawn from [`IEEE_EDGE_F64`].
    #[must_use]
    pub fn pairs() -> Vec<(f64, f64)> {
        let mut pairs = Vec::with_capacity(IEEE_EDGE_F64.len() * IEEE_EDGE_F64.len());
        for &a in IEEE_EDGE_F64 {
            for &b in IEEE_EDGE_F64 {
                pairs.push((a, b));
            }
        }
        pairs
    }

    /// Invokes `f` on every ordered triple `(a, b, c)` drawn from `alphabet`.
    pub fn for_each_triple(alphabet: &[f64], mut f: impl FnMut(f64, f64, f64)) {
        for &a in alphabet {
            for &b in alphabet {
                for &c in alphabet {
                    f(a, b, c);
                }
            }
        }
    }
}
