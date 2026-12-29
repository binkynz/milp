//! Internal test harness and verification utilities for the `milp` workspace.
//!
//! `milp-testkit` is an unpublished support crate consolidating shared testing
//! infrastructure across unit tests, integration tests, and fuzz targets:
//!
//! - **IEEE-754 edge alphabets** ([`numeric`]): boundary-value constants and combinators
//!   for torturing numerical comparisons, norms, ratio tests, and reconstruction logic.
//! - **Multi-scale LP generator** ([`lp_gen`]): deterministic generators covering
//!   multi-scale coefficients, extreme cost ratios, near-singular blocks, and mixed bounds.

#![deny(missing_docs)]

pub mod lp_gen;
pub mod numeric;
