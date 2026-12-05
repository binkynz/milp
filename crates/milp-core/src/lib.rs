//! Core problem representation, coordinate spaces, deterministic work control, exact proofs,
//! node LP management, exact presolve, cutting-plane separation, and exact continuous completion
//! for `milp`.
//!
//! # Modules
//!
//! - [`index`]: dense typed-key tables (`index::Key`, `index::Vec`) shared with `milp-simplex`.
//! - [`invariant`]: internal invariant violation errors and engine error origins.
//! - [`model`]: canonical builder, immutable [`model::problem::MipProblem`], columns, rows,
//!   objectives, lexicographic levels, indicators, branching priorities, tie orders, annotations,
//!   keys, and exact rational values.
//! - [`space`]: coordinate mappings, integral/relaxed points, solutions, bound changes and fixings,
//!   search node lineages, validity regions, held-level limits, warm starts, caller feasibility
//!   oracles, lazy constraint families, shared level state, portfolio method seam, and event
//!   recording.
//! - [`control`]: named control points, stop causes, wall-clock safety nets, tree memory
//!   accounting, deterministic tick clocks, work weights and meters, size-tiered budgets,
//!   calibration measures, raw tallies, job pacing, and multi-level schedules.
//! - [`certificate`]: exact dual bounds, Farkas/ray/accepted proofs, LP proof readings, derivation
//!   trees, and proof writer sinks.
//! - [`lp`]: warm-started [`lp::NodeLp`], reversible bound trail, exact activity propagation,
//!   held-level lowering, and structural analysis.
//! - [`presolve`]: exact primal presolve, column reductions, postsolve, and infeasibility replay.
//! - [`cut`]: validated integer cuts, cut families and counters, exact separators, persistent cut
//!   pool, local node-cut store, and conflict-row learning.
//! - [`domain`]: pure exact integer bounds, ranges, and coefficients decoupled from LP backends.
//! - [`row_origin`]: lightweight row origin identifiers and cutting-plane family enums.
//! - [`clock`]: worker-local monotonic deterministic work clocks, nested [`clock::ClockFrame`]
//!   stacks, read-only [`clock::ClockView`]s, and epoch-barrier [`clock::GlobalClock`] aggregation.
//! - [`exec`]: bounded caller-owned [`exec::ThreadPool`] and solve-partitioned epoch execution.
//! - [`raw`]: canonical unscaled exact-decimal MILP model intermediate representation.
//! - [`scale`]: exact rational scaling, free-side steering, constant splitting, and lossless
//!   [`scale::Rescale`] mappings over [`raw::RawModel`].
//! - [`check`]: independent exact rational feasibility and multi-level objective verifier.
//! - [`completion`]: exact continuous-column completion and rational optimality certificates
//!   backed by [`milp_exact::dixon`].

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub use milp_simplex::index;

pub mod certificate;
pub mod check;
pub mod clock;
pub mod completion;
pub mod control;
pub mod cut;
pub mod domain;
pub mod exec;
pub mod invariant;
pub mod lp;
pub mod model;
pub mod presolve;
pub mod raw;
pub mod row_origin;
pub mod scale;
pub mod space;

#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub mod testing;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
