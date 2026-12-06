//! Exact-certified, deterministic bounded-variable dual simplex LP engine over integer data.
//!
//! `milp-simplex` is built to sit beneath a branch-and-bound search. It solves finite-box linear
//! programs over `i64` coefficients, costs, and bounds; modifies bounds and ranges in place with
//! an undo trail (`mark`, `tighten`, `restrict`, `relax`, `undo`); switches objectives in place
//! for lexicographic solves (`activate`); appends global cuts (`append_row`, `append_rows`); and
//! re-solves warm from any prior basis.
//!
//! # Exactness & Determinism Contract
//!
//! - **Floating point steers, exact arithmetic proves.** Primal values, duals, reduced costs, and
//!   tableau rows are `f64` for steering only. Every safe dual lower bound ([`bound::Safe`]),
//!   exact reduced cost ([`bound::Reduced`]), cutoff termination
//!   ([`outcome::Outcome::Cutoff`]), and Farkas infeasibility certificate
//!   ([`certificate::Farkas`]) is verified in exact multi-precision integer arithmetic
//!   ([`exact::Value`]).
//! - **State-bound proofs.** Every proof carries a [`certificate::Binding`] pairing the
//!   trail [`trail::Mark`] and row-set [`row::Version`] it holds for. Confirming a
//!   stale binding via [`engine::Engine::confirm`] returns an error rather than accepting a stale
//!   bound or certificate.
//! - **Deterministic pivot budgets.** Solves are budgeted strictly in dual simplex pivots
//!   ([`solve::Pivots`]), never wall-clock time. Identical models, settings, and call
//!   sequences produce identical pivot trajectories, counters, and outcomes.
//! - **Numerical trouble is an outcome, not an error.** Numerical issues surface as
//!   [`outcome::Outcome::Unsolved`]; `Err(solve::Error::Invariant(_))` signals an internal
//!   invariant violation, after which [`engine::Engine::renew`] restores a sound engine state.
//!
//! # Module Tour
//!
//! | Module | Purpose |
//! |---|---|
//! | [`model`] | Typestate [`model::builder::Builder`] and immutable `Arc`-shared [`model::Model`] |
//! | [`column`](mod@column), [`row`], [`coefficient`], [`term`], [`objective`] | Validated model primitives (`Bounds`, `Steering`, `Range`, `Coefficient`, `Terms`, ids) |
//! | [`engine`] | Stateful [`engine::Engine`], [`engine::settings::Settings`], and [`engine::rebuilt::Rebuilt`] |
//! | [`solve`] | [`solve::Request`], deterministic [`solve::Budget`] / [`solve::Pivots`], and [`solve::Bound`] |
//! | [`outcome`] | [`outcome::Outcome`] (`Optimal`, `Infeasible`, `Cutoff`, `Unsolved`) and [`outcome::Cause`] / [`outcome::Trouble`] |
//! | [`presolve`] | Exact `i128` LP presolve reductions and primal postsolve reconstruction |
//! | [`solution`], [`iterate`], [`tableau`], [`ray`] | Optimal [`solution::View`], stopped [`iterate::Iterate`], cut-separation [`tableau::Tableau`], and exact [`ray::Ray`] edges |
//! | [`bound`] | Exact [`bound::Safe`] bounds, [`bound::Reduced`] costs, [`bound::correction::Correction`], [`bound::listing::Listing`], [`bound::deferred::Deferred`], and mutation enums |
//! | [`certificate`] | Exact [`certificate::Farkas`] infeasibility proofs, [`certificate::Binding`], and confirmation errors |
//! | [`exact`] | 384-bit rational [`exact::Value`] with exact rounding (`ceil`, `floor`, `exceeds`, `steps_within`) |
//! | [`basis`], [`hot`], [`trail`], [`cut`] | 2-bit [`basis::Snapshot`], single-slot [`hot::Hold`], undo [`trail::Mark`], and cut batch accounting |
//! | [`tolerance`], [`counter`], [`crossover`], [`invariant`] | Scaled-space [`tolerance::Tolerances`], deterministic [`counter::Counters`] & [`counter::Diagnostics`], opaque [`crossover::EngineSnapshot`], and [`invariant::Error`] |
//!
//! # Quick Start
//!
//! ```
//! use std::sync::Arc;
//!
//! use milp_simplex::engine::{self, settings};
//! use milp_simplex::model::builder;
//! use milp_simplex::{bound, column, outcome, row, solve, term};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     // min 3x + 2y subject to x + y >= 4, with x, y in [0, 10]
//!     let mut builder = builder::Builder::new();
//!     let x = builder.column(column::Bounds::new(0, 10)?)?;
//!     let y = builder.column(column::Bounds::new(0, 10)?)?;
//!     builder.row(
//!         term::Terms::from_values([(x, 1), (y, 1)])?,
//!         row::Range::AtLeast(4),
//!     )?;
//!     let (builder, _cost) = builder.objective(term::Terms::from_values([(x, 3), (y, 2)])?)?;
//!
//!     let mut engine = engine::Engine::new(Arc::new(builder.build()), settings::Settings::default());
//!     let request = solve::Request {
//!         budget: solve::Budget {
//!             pivots: solve::Pivots::new(1_000),
//!         },
//!         cutoff: None,
//!         bound: solve::Bound::Each,
//!     };
//!
//!     match engine.solve(request)? {
//!         outcome::Outcome::Optimal(view) => {
//!             let proven = view.safe()?.and_then(|safe| safe.value().ceil());
//!             assert_eq!(proven, Some(8));
//!         }
//!         other => panic!("expected optimal root, got {other:?}"),
//!     }
//!
//!     // Branch y <= 1, re-solve warm from the root basis, then undo.
//!     let mark = engine.mark();
//!     assert_eq!(
//!         engine.tighten(y, bound::Side::Upper, 1)?,
//!         bound::Tightened::Applied
//!     );
//!     match engine.solve(request)? {
//!         outcome::Outcome::Optimal(view) => {
//!             let proven = view.safe()?.and_then(|safe| safe.value().ceil());
//!             assert_eq!(proven, Some(11));
//!         }
//!         other => panic!("expected optimal child, got {other:?}"),
//!     }
//!     engine.undo(mark)?;
//!     Ok(())
//! }
//! ```

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod basis;
pub mod bound;
pub mod certificate;
pub mod coefficient;
pub mod column;
pub mod counter;
pub mod crossover;
pub mod cut;
pub mod engine;
pub mod exact;
pub mod hot;
pub(crate) use milp_core::index;
pub mod invariant;
pub mod iterate;
pub mod model;
pub mod objective;
pub mod outcome;
pub mod presolve;
pub mod ray;
pub mod row;
pub mod solution;
pub mod solve;
pub mod tableau;
pub mod term;
pub mod tolerance;
pub mod trail;

pub(crate) mod dual;
pub(crate) mod factor;
pub(crate) mod hash;
pub(crate) mod identity;
pub(crate) mod scale;
pub(crate) mod slot;
pub(crate) mod sparse;
pub(crate) mod state;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct CrateReadme;
