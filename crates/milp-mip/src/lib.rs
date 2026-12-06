//! Exact, deterministic mixed-integer linear programming search kernel, configuration, work
//! telemetry, candidate verification, and unified primal heuristics.
//!
//! Built exclusively over [`milp_core`], [`milp_lp`], [`milp_presolve`], and [`milp_cuts`] without
//! direct simplex-engine dependencies. Floating-point arithmetic steers search order, scoring,
//! and heuristic priorities; every dual bound, cut, conflict clause, continuous completion, and
//! incumbent acceptance rests on exact integer or rational arithmetic.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems.
//!   Econometrica 28(3):497-520.
//! - Matteo Fischetti, Domenico Salvagnin (2009). Feasibility pump 2.0. Mathematical Programming
//!   Computation 1(2-3):201-222.
//! - Timo Berthold (2014). RENS: The optimal rounding. Mathematical Programming Computation
//!   6(1):33-54.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}

pub mod candidate;
pub mod config;
pub mod heur;
pub mod search;
pub mod telemetry;

const _: fn() = || {
    fn assert_send<T: Send>() {}
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<config::EngineConfig>();
    assert_send_sync::<config::PresolveConfig>();
    assert_send_sync::<config::CutConfig>();
    assert_send_sync::<config::LpConfig>();
    assert_send_sync::<config::BranchConfig>();
    assert_send_sync::<config::DiveConfig>();
    assert_send_sync::<config::HeurConfig>();
    assert_send_sync::<config::ConflictConfig>();
    assert_send_sync::<config::RestartConfig>();
    assert_send_sync::<config::MemoryConfig>();
    assert_send_sync::<config::WorkConfig>();
    assert_send_sync::<telemetry::SearchTelemetry>();
    assert_send_sync::<telemetry::TelemetryDelta>();
    assert_send_sync::<candidate::CandidateEvaluator>();
    assert_send_sync::<candidate::AcceptedCandidate>();
    assert_send_sync::<candidate::EvaluationOutcome>();
    assert_send_sync::<search::SearchKernel>();
    assert_send_sync::<search::state::LevelContext>();
    assert_send_sync::<search::state::SharedState>();
    assert_send::<search::state::WorkerState>();
    assert_send_sync::<search::node_store::NodeStore>();
    assert_send_sync::<search::node_store::NodeRecord>();
    assert_send_sync::<search::node_store::PausedTask>();
    assert_send_sync::<search::conflict::ConflictClauseStore>();
    assert_send_sync::<search::conflict::DomainTrail>();
    assert_send_sync::<search::conflict::ConflictAnalyzer>();
    assert_send_sync::<search::branch::BranchScheduler>();
    assert_send_sync::<search::branch::PseudocostTable>();
    assert_send_sync::<heur::manager::HeuristicManager>();
    assert_send_sync::<heur::manager::HeuristicDelta>();
    assert_send_sync::<heur::lp_free::Rounding>();
    assert_send_sync::<heur::lp_free::ShiftPropagate>();
    assert_send_sync::<heur::lp_free::FeasibilityJump>();
    assert_send_sync::<heur::lp_free::CutoffJump>();
    assert_send_sync::<heur::lp_free::Breakout>();
    assert_send_sync::<heur::diving::DiveBanditLedger>();
    assert_send_sync::<heur::diving::DivingDriver>();
    assert_send_sync::<heur::diving::RootSprint>();
    assert_send_sync::<heur::diving::FeasibilityPump>();
    assert_send_sync::<heur::submip::SubMipRunner>();
    assert_send::<heur::submip::SubMipSession>();
};
