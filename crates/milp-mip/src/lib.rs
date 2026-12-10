//! Unified exact, deterministic mixed-integer linear programming kernel.
//!
//! Coordinates policy configuration, exact constraint-programming kernel state
//! ([`kernel`]), dual simplex relaxation bridging ([`lp_bridge`]), presolve
//! reduction, symmetry breaking, cutting-plane separation, and proof
//! certification over [`milp_core`] and [`milp_simplex`].
//!
//! Floating-point values steer scoring and search order only; every dual bound,
//! basis verification, cut, conflict clause, continuous completion, and primal
//! acceptance check rests on exact integer or rational arithmetic.
//!
//! # References
//!
//! - Tobias Achterberg (2007). *Constraint Integer Programming*. PhD thesis,
//!   Technische Universität Berlin.
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012).
//!   *Deterministic parallelization through atomic task computation*. US Patent
//!   8,601,486 B2.
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying
//!   integer programming results. In *IPCO 2017*, LNCS 10328, Springer, pp.
//!   148–160.
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint
//!   propagation and dual proof analysis in a numerically exact MIP solver.
//!   arXiv:2403.13567.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}

pub mod cert;
pub mod cuts;
pub mod kernel;
pub mod lp_bridge;
pub mod policy;
pub mod presolve;
pub mod symmetry;
