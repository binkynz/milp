//! Core policy configuration, exact constraint-programming kernel state, and
//! dual simplex LP relaxation bridge for mixed-integer linear programming.
//!
//! Coordinates validated solver policies ([`policy`]), immutable exact problem
//! lowering and sparse propagation state ([`kernel`]), and exact-verified LP
//! relaxation bridging ([`lp_bridge`]) over [`milp_core`], [`milp_exact`],
//! [`milp_simplex`], and [`milp_lp`].
//!
//! Floating-point values steer scoring and search order only; every dual bound,
//! basis verification, conflict clause, continuous completion, and primal
//! acceptance check rests on exact integer or rational arithmetic.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod ablation;
pub mod kernel;
pub mod lp_bridge;
pub mod policy;
