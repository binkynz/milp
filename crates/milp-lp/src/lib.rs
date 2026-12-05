//! Exact-verified linear programming solver, warm-started search-node LP relaxation manager,
//! exact continuous completion, activity propagation, and level-scoped structural analysis.
//!
//! All underlying dual simplex types remain encapsulated behind safe, deterministic interfaces
//! backed by exact rational arithmetic ([`milp_exact`]) and canonical problem/scaling primitives
//! ([`milp_core`]). Floating-point arithmetic steers pivot selection and factorization only; every
//! reported primal point, dual bound, Farkas proof, recession ray, and continuous completion rests
//! on exact integer or rational verification.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions
//!   to linear programming problems. Operations Research Letters 35(6):693-699.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable
//!   implementation. Dissertation, Universität Paderborn.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod basis;
pub mod completion;
#[cfg(feature = "mps")]
#[cfg_attr(docsrs, doc(cfg(feature = "mps")))]
pub mod mps;
pub mod node;
pub mod propagation;
pub mod solver;
pub mod structure;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
