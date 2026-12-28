//! Standalone exact-certified `i64` linear programming simplex engine.
//!
//! `milp-simplex` solves bounded linear programs over exact `i64` problem data and
//! certifies every terminal status (optimal, infeasible Farkas ray, or unbounded
//! primal ray) using exact arithmetic from `milp-exact`.
//!
//! Foundation modules:
//!
//! - [`error`]: single structured crate-level [`Error`] enum (zero free-form strings).
//! - [`slot`]: typed `u32` slot indices ([`slot::Var`], [`slot::Row`],
//!   [`slot::Position`], [`slot::Col`]) over [`milp_core::index::Key`].
//! - [`counter`]: deterministic [`counter::RunControl`] and [`counter::Tallies`]
//!   built directly on [`milp_core::clock`].
//! - [`policy`]: lean validated [`policy::SimplexPolicy`] with
//!   [`milp_core::units::FiniteF64`] tolerances.
//! - [`model`]: immutable exact `i64` LP [`model::Model`] and validated
//!   [`model::Builder`] backed by [`milp_core::sparse`].
//! - [`scale`]: deterministic dyadic row/column equilibration ([`scale::Scaling`]).
//! - [`state`]: single-owner working [`state::State`] and [`state::Partition`].
//! - [`factor`]: sparse Markowitz LU [`factor::Factorization`], Forrest-Tomlin
//!   [`factor::RowEta`] updates, and hyper-sparse FTRAN/BTRAN solves.
//! - [`basis`]: basis inverse lifecycle ([`basis::SimplexCore`]),
//!   [`basis::RefactorTrigger`], and algebraic [`basis::PricingWeights`].
//! - [`bound`]: exact bound tightening, reversible [`bound::Change`] records, and
//!   384-bit implied row activity bounds.
//! - [`cert`]: exact 384-bit [`milp_exact::value::Value`] residual checks and
//!   optimality, Farkas, and unbounded-ray certificates.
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

pub mod basis;
pub mod bound;
pub mod cert;
pub mod counter;
pub mod error;
pub mod factor;
pub mod model;
pub mod outcome;
pub mod policy;
pub mod presolve;
pub mod scale;
pub mod session;
pub mod slot;
pub mod solve;
pub mod state;

#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod barrier;
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod crossover;
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod dual;
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod primal;
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod sifting;
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod vector;

pub use self::error::Error;
pub use self::outcome::LpOutcome;
pub use self::session::Session;
pub use self::solve::solve;
