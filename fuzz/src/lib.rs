//! Shared fuzzing support for the `milp` workspace.
//!
//! Houses deterministic byte-to-problem decoders, invariant assertions, and replay
//! helpers consumed by fuzz targets as solver layers come online.

#![deny(missing_docs)]
