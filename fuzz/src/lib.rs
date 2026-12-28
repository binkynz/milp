//! Shared fuzzing support built on top of `milp-testkit`.
//!
//! Houses deterministic byte-to-problem decoders, invariant assertions, and replay
//! helpers consumed by fuzz targets as solver layers come online.

#![deny(missing_docs)]
