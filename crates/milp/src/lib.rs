//! Deterministic, exact-certified mixed-integer linear programming solver.
//!
//! `milp` combines an exact-arithmetic revised simplex engine, proof-emitting
//! presolve, domain propagation, cutting planes, symmetry breaking, primal
//! heuristics, and deterministic branch-and-cut behind a single public [`api`]
//! module.
//!
//! # Feature Flags
//!
//! - `threads` *(default)*: parallel deterministic tree exploration via `milp-core`
//!   and `milp-simplex`. Disable for single-threaded and WebAssembly targets.
//! - `mps`: exact MPS instance parsing and writing through `milp-format`.
//! - `vipr`: VIPR 1.0 proof emission and independent verification through
//!   `milp-format`.
//! - `fs`: enables filesystem path helpers on enabled `milp-format` codecs.
//! - `serde`: derives serialization/deserialization on public configuration and
//!   outcome types.
//! - `tracing`: enables structured diagnostic instrumentation via `milp-core`.

#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod api;
mod engine;

/// Returns the version string of the `milp` crate.
#[must_use]
pub const fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
