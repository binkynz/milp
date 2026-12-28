//! Standalone exact-certified `i64` linear programming simplex engine.
//!
//! `milp-simplex` solves bounded linear programs over exact `i64` problem data and
//! certifies every terminal status (optimal, infeasible Farkas ray, or unbounded
//! primal ray) using exact arithmetic from `milp-exact`.
//!
//! Public facade modules:
//!
//! - [`cert`]: exact 384-bit [`milp_exact::value::Value`] residual checks and
//!   optimality, Farkas, and self-contained unbounded-ray certificates.
//! - [`counter`]: deterministic [`counter::RunControl`] and [`counter::Tallies`]
//!   built directly on [`milp_core::clock`].
//! - [`error`]: structured crate-level [`Error`] enum with closed discriminant types.
//! - [`model`]: strictly immutable exact `i64` LP [`model::Model`] and [`model::Builder`].
//! - [`outcome`]: certified terminal [`LpOutcome`].
//! - [`policy`]: parse-don't-validate [`policy::SimplexPolicy`], [`policy::SimplexPolicyBuilder`],
//!   [`policy::RefactorLimits`], [`policy::SolveStrategy`], and [`policy::Numerics`].
//! - [`session`]: incremental warm-start [`Session`] with sparse reversible bound overlays.
//! - [`slot`]: typed `u32` slot indices ([`slot::LpCol`], [`slot::LpRow`],
//!   [`slot::Position`], [`slot::Col`]).
//! - [`mod@solve`]: top-level exact-certified [`solve()`] entrypoint.
//!
//! # References
//!
//! - D. L. Applegate, W. Cook, S. Dash, and D. G. Espinoza (2007), "Exact Solutions
//!   to Linear Programming Problems", *Operations Research Letters*.
//! - J. J. H. Forrest and J. A. Tomlin (1972), "Updated triangular factors of the
//!   basis to maintain sparsity in the product form simplex method",
//!   *Mathematical Programming*.
//! - J. J. H. Forrest and D. Goldfarb (1992), "Steepest-edge simplex algorithms for
//!   linear programming", *Mathematical Programming*.

#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod cert;
pub mod counter;
pub mod error;
pub mod model;
pub mod outcome;
pub mod policy;
pub mod session;
pub mod slot;
pub mod solve;

#[expect(
    clippy::redundant_pub_crate,
    reason = "internal engine module cannot use pub items under unreachable_pub"
)]
mod engine;

pub use self::engine::bound::{BoundChange, Target};
pub use self::error::Error;
pub use self::outcome::LpOutcome;
pub use self::session::Session;
pub use self::solve::solve;
