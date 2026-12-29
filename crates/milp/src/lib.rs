//! Deterministic, exact-certified mixed-integer linear programming solver.
//!
//! `milp` combines an exact-arithmetic revised simplex engine, proof-emitting
//! presolve, domain propagation, cutting planes, symmetry breaking, primal
//! heuristics, and deterministic branch-and-cut over a strictly downward layered
//! module DAG directly under `src/`.
//!
//! # Feature Flags
//!
//! - `threads` *(default)*: parallel deterministic tree exploration via `milp-core`.
//!   Disable for single-threaded and WebAssembly targets.
//! - `simd`: enables opt-in safe-SIMD leaf micro-kernels via `milp-core`.
//! - `tracing`: enables structured diagnostic instrumentation via `milp-core`.

#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod cert;
mod cuts;
mod domain;
mod heur;
mod lp;
mod policy;
mod presolve;
mod search;
mod sym;

/// Returns the version string of the `milp` crate.
#[must_use]
pub const fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
