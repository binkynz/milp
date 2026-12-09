//! Exact, deterministic mixed-integer linear programming presolve, uncrushing postsolve,
//! infeasibility replay verification, and LP structural knowledge extraction.
//!
//! All reductions rest strictly on exact integer (`i128`) and rational arithmetic without floating-
//! point tolerances or wall-clock inspection. Scheduling uses deterministic [`milp_core::clock::WorkClock`]
//! ticks and optional cooperative [`std::sync::atomic::AtomicBool`] cancellation tokens.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming
//!   problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In
//!   IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}

pub mod component;
pub mod outcome;
pub mod postsolve;
pub mod primal;
pub mod record;
pub mod replay;
pub mod scheduler;
pub mod settings;
pub mod stage;

pub(crate) mod clique;
pub(crate) mod emit;
pub(crate) mod implied;
pub(crate) mod pass;
pub(crate) mod protected;
pub(crate) mod structure;
pub(crate) mod working;

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<settings::Settings>();
    assert_send_sync::<settings::ColumnSettings>();
    assert_send_sync::<settings::Caps>();
    assert_send_sync::<settings::SettingsError>();
    assert_send_sync::<component::ComponentSlice>();
    assert_send_sync::<component::Decomposition>();
    assert_send_sync::<component::TrivialVerdict>();
    assert_send_sync::<outcome::Outcome>();
    assert_send_sync::<outcome::Reduced>();
    assert_send_sync::<outcome::Infeasible>();
    assert_send_sync::<outcome::Stopped>();
    assert_send_sync::<outcome::Contradiction>();
    assert_send_sync::<outcome::Counts>();
    assert_send_sync::<outcome::PresolveError>();
    assert_send_sync::<postsolve::Postsolve>();
    assert_send_sync::<postsolve::Fate>();
    assert_send_sync::<postsolve::RowFate>();
    assert_send_sync::<postsolve::lazy::ReducedFamily>();
    assert_send_sync::<record::Record>();
    assert_send_sync::<record::Fixing>();
    assert_send_sync::<record::Relation>();
    assert_send_sync::<scheduler::StopCause>();
    assert_send_sync::<scheduler::ScheduleStatus>();
    assert_send_sync::<scheduler::PresolveScheduler<'static>>();
    assert_send_sync::<scheduler::YieldController>();
    assert_send_sync::<primal::Presolve>();
    assert_send_sync::<primal::NoHold>();
    assert_send_sync::<stage::ColumnStage>();
};
