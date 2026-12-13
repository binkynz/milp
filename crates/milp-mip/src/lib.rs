//! Unified exact, deterministic mixed-integer linear programming kernel.
//!
//! Coordinates policy configuration ([`policy`]), exact constraint-programming
//! kernel state ([`kernel`]), dual simplex relaxation bridging ([`lp_bridge`]),
//! presolve reduction ([`presolve`]), symmetry breaking ([`symmetry`]),
//! cutting-plane separation ([`cuts`]), variable branching and node selection
//! ([`branch`]), primal heuristics and unified ROI scheduler ([`heur`]), global
//! branch-and-bound orchestration ([`search`]), and proof certification
//! ([`cert`]) over [`milp_core`] and [`milp_simplex`].
//!
//! Floating-point values steer scoring and search order only; every dual bound,
//! basis verification, cut, conflict clause, continuous completion, and primal
//! acceptance check rests on exact integer or rational arithmetic.
//!
//! ```rust
//! use milp_mip::{branch, heur, policy, search};
//!
//! let mip_policy = policy::MipPolicy::default();
//! assert!(mip_policy.validate().is_ok());
//!
//! let branch_ctx = branch::BranchContext::new(mip_policy.branch);
//! let heur_sched = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
//! let search_ctx = search::SearchContext::new(mip_policy.search);
//! assert_eq!(branch_ctx.policy, mip_policy.branch);
//! assert_eq!(heur_sched.global_consecutive_misses(), 0);
//! assert_eq!(search_ctx.policy, mip_policy.search);
//! ```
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

pub mod branch;
pub mod cert;
pub mod cuts;
pub mod heur;
pub mod kernel;
pub mod lp_bridge;
pub mod policy;
pub mod presolve;
pub mod search;
pub mod symmetry;
