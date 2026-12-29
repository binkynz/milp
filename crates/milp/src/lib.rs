//! Deterministic, exact-certified mixed-integer linear programming solver.
//!
//! `milp` combines an exact-arithmetic revised simplex engine, proof-emitting
//! presolve, domain propagation, cutting planes, symmetry breaking, primal
//! heuristics, and deterministic branch-and-cut over a strictly downward layered
//! module DAG directly under `src/`.
//!
//! # Feature Flags
//!
//! - `threads` *(default)*: reserves parallel deterministic tree exploration.
//!   Disable for single-threaded and WebAssembly targets.
//! - `simd`: reserves opt-in safe-SIMD leaf micro-kernels.
//! - `tracing`: reserves structured diagnostic instrumentation.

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
