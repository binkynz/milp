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
//!   exact reduced cost ([`cert::Reduced`]), cutoff termination
//!   ([`solve::Outcome::Cutoff`]), and Farkas infeasibility certificate
//!   ([`cert::Farkas`]) is verified in exact multi-precision integer arithmetic
//!   ([`milp_exact::value::Value`]).
//! - **State-bound proofs.** Every proof carries a [`cert::Binding`] pairing the
//!   trail [`session::trail::Mark`] and row-set [`model::row::Version`] it holds for. Confirming a
//!   stale binding via [`session::Session::confirm`] returns an error rather than accepting a stale
//!   bound or certificate.
//! - **Deterministic pivot budgets.** Solves are budgeted strictly in dual simplex pivots
//!   ([`solve::Pivots`]), never wall-clock time. Identical models, settings, and call
//!   sequences produce identical pivot trajectories, counters, and outcomes.
//! - **Numerical trouble is an outcome, not an error.** Numerical issues surface as
//!   [`solve::Outcome::Unsolved`]; `Err(solve::Error::Invariant(_))` signals an internal
//!   invariant violation, after which [`session::Session::renew`] restores a sound engine state.
//!
//! # Module Tour
//!
//! | Module | Purpose |
//! |---|---|
//! | [`model`] | [`model::Model`], typestate [`model::builder::Builder`], and primitives ([`model::column`], [`model::row`], [`model::term`], [`model::objective`]) |
//! | [`policy`] | [`policy::SimplexPolicy`], [`policy::BoundEvaluationPolicy`], scaling, pricing, refactor, numerical, and acceptance policies |
//! | [`session`] | [`session::Session`], [`session::snapshot`], [`session::hold`], [`session::crossover`], [`session::rebuilt`], [`session::rowset`], [`session::trail`], and [`session::InvariantError`] |
//! | [`cert`] | [`cert::Farkas`], [`cert::Ray`], [`cert::Reduced`], [`cert::PrimalDual`], and [`cert::Binding`] |
//! | [`solve`] | [`solve::Request`], [`solve::Budget`], [`solve::Outcome`], [`solve::solution`], and [`solve::tableau`] |
//! | [`bound`] | [`bound::Safe`], [`bound::correction`], [`bound::correction::listing`], [`bound::deferred`], and mutation enums |
//! | [`presolve`] | Exact `i128` LP presolve reductions and primal postsolve reconstruction |
//! | [`counter`] | Deterministic [`counter::Counters`] and non-steering [`counter::diagnostics::Diagnostics`] |
//!
//! # Quick Start
//!
//! ```
//! use std::sync::Arc;
//!
//! use milp_simplex::{bound, policy, session, solve};
//! use milp_simplex::model::{builder, column, row, term};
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
//!     let mut session = session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
//!     let request = solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)));
//!
//!     match session.solve(request)? {
//!         solve::Outcome::Optimal(view) => {
//!             let proven = view.safe()?.and_then(|safe| safe.value().ceil());
//!             assert_eq!(proven, Some(8));
//!         }
//!         other => panic!("expected optimal root, got {other:?}"),
//!     }
//!
//!     // Branch y <= 1, re-solve warm from the root basis, then undo.
//!     let mark = session.mark();
//!     assert_eq!(
//!         session.tighten(y, bound::Side::Upper, 1)?,
//!         bound::Tightened::Applied
//!     );
//!     match session.solve(request)? {
//!         solve::Outcome::Optimal(view) => {
//!             let proven = view.safe()?.and_then(|safe| safe.value().ceil());
//!             assert_eq!(proven, Some(11));
//!         }
//!         other => panic!("expected optimal child, got {other:?}"),
//!     }
//!     session.undo(mark)?;
//!     Ok(())
//! }
//! ```

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod bound;
pub mod cert;
pub mod counter;
pub mod model;
pub mod policy;
pub mod presolve;
pub mod session;
pub mod solve;

pub(crate) use milp_core::index;

pub(crate) mod basis;
pub(crate) mod crossover;
pub(crate) mod dual;
pub(crate) mod factor;
pub(crate) mod primal;
pub(crate) mod scale;
pub(crate) mod sifting;
/// Internal dense slot and opaque identity keys (`Var`, `Row`, `Position`, `Eta`, `Identity`).
pub(crate) mod slot {
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::index;
    use crate::model::{column, row};

    static NEXT_IDENTITY: AtomicU64 = AtomicU64::new(1);

    /// Opaque identity token tagging engine marks, holds, and snapshots so tokens from one engine
    /// instance are never accepted by another.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(crate) struct Identity(u64);

    impl Identity {
        pub(crate) fn fresh() -> Identity {
            Identity(NEXT_IDENTITY.fetch_add(1, Ordering::Relaxed))
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(crate) struct Var(u32);

    impl index::Key for Var {
        fn slot(self) -> usize {
            self.0 as usize
        }

        fn from_slot(slot: u32) -> Var {
            Var(slot)
        }
    }

    impl From<column::Id> for Var {
        fn from(column: column::Id) -> Var {
            Var(column.get())
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(crate) struct Row(u32);

    impl index::Key for Row {
        fn slot(self) -> usize {
            self.0 as usize
        }

        fn from_slot(slot: u32) -> Row {
            Row(slot)
        }
    }

    impl From<row::Id> for Row {
        fn from(row: row::Id) -> Row {
            Row(row.get())
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(crate) struct Position(u32);

    impl index::Key for Position {
        fn slot(self) -> usize {
            self.0 as usize
        }

        fn from_slot(slot: u32) -> Position {
            Position(slot)
        }
    }

    // An eta's place in its file: the order etas were created in, which is the order solves apply
    // them in.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(crate) struct Eta(u32);

    impl index::Key for Eta {
        fn slot(self) -> usize {
            self.0 as usize
        }

        fn from_slot(slot: u32) -> Eta {
            Eta(slot)
        }
    }
}
pub(crate) mod sparse;
pub(crate) mod state;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct CrateReadme;
