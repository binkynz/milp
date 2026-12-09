//! Exact, deterministic mixed-integer linear programming engine, single-level epoch
//! coordinator, lean lexicographic orchestrator, unified node execution, primal heuristics,
//! pure-policy scheduler, configuration, metrics, and optional VIPR 1.0 certification.
//!
//! Built exclusively over [`milp_core`], [`milp_lp`], [`milp_presolve`], and [`milp_cuts`] without
//! direct simplex-engine dependencies. Floating-point arithmetic steers search order, scoring,
//! and heuristic priorities; every dual bound, cut, conflict clause, continuous completion,
//! lexicographic hold, VIPR derivation step, and incumbent acceptance rests on exact integer or
//! rational arithmetic.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems.
//!   Econometrica 28(3):497-520.
//! - Matthias Ehrgott (2005). Multicriteria Optimization, 2nd edition. Springer, Berlin.
//! - Matteo Fischetti, Domenico Salvagnin (2009). Feasibility pump 2.0. Mathematical Programming
//!   Computation 1(2-3):201-222.
//! - Timo Berthold (2014). RENS: The optimal rounding. Mathematical Programming Computation
//!   6(1):33-54.
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In Integer Programming and Combinatorial Optimization (IPCO 2017), LNCS 10328,
//!   Springer, pp. 148-160.
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}

pub mod config;
pub mod metrics;
pub mod node;
pub mod primal;
pub mod schedule;
pub mod solve;

#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod vipr;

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

    assert_send_sync::<metrics::SearchMetrics>();
    assert_send_sync::<metrics::MetricsDelta>();

    assert_send_sync::<node::candidate::CandidateEvaluator>();
    assert_send_sync::<node::candidate::AcceptedCandidate>();
    assert_send_sync::<node::candidate::EvaluationOutcome>();
    assert_send_sync::<node::state::LevelContext>();
    assert_send_sync::<node::state::IncumbentState>();
    assert_send_sync::<node::state::WorkerEpochOutput>();
    assert_send_sync::<node::state::SharedState>();
    assert_send::<node::worker::WorkerState>();
    assert_send_sync::<node::store::NodeStore>();
    assert_send_sync::<node::store::NodeRecord>();
    assert_send_sync::<node::store::PausedTask>();
    assert_send_sync::<node::conflict::ConflictClauseStore>();
    assert_send_sync::<node::trail::DomainTrail>();
    assert_send_sync::<node::learn::ConflictAnalyzer>();
    assert_send_sync::<node::branch::BranchScheduler>();
    assert_send_sync::<node::pseudocost::PseudocostTable>();

    assert_send_sync::<primal::rounding::Rounding>();
    assert_send_sync::<primal::set_cover::SetCover>();
    assert_send_sync::<primal::shift::ShiftPropagate>();
    assert_send_sync::<primal::jump::FeasibilityJump>();
    assert_send_sync::<primal::jump::CutoffJump>();
    assert_send_sync::<primal::jump::Breakout>();
    assert_send_sync::<primal::dive::DivingDriver>();
    assert_send_sync::<primal::sprint::RootSprint>();
    assert_send_sync::<primal::pump::FeasibilityPump>();
    assert_send_sync::<primal::submip::SubMipRunner>();
    assert_send::<primal::submip::SubMipSession>();

    assert_send_sync::<schedule::PolicyState>();
    assert_send_sync::<schedule::epoch::EpochPlan>();
    assert_send_sync::<schedule::RootHeurPlan>();
    assert_send_sync::<schedule::heuristics::HeuristicManager>();
    assert_send_sync::<schedule::heuristics::HeuristicDelta>();
    assert_send_sync::<schedule::heuristics::DiveBanditLedger>();

    assert_send_sync::<solve::LevelResult>();
    assert_send_sync::<solve::SolveRequest<'static>>();
    assert_send_sync::<solve::SolveError>();
    assert_send_sync::<solve::EpochCoordinator>();
    assert_send_sync::<solve::LevelSpec>();
    assert_send_sync::<solve::barrier::EpochInput>();
    assert_send_sync::<solve::barrier::WorkerEpochResult>();
    assert_send_sync::<solve::barrier::WorkerSlot>();
    assert_send_sync::<solve::barrier::BarrierRunner>();
    assert_send_sync::<solve::LexOrchestrator>();
    assert_send_sync::<solve::SolveOptions>();
    assert_send_sync::<solve::SolveOutcome>();
    assert_send_sync::<solve::LexError>();
    assert_send_sync::<solve::holds::HoldTable>();
    assert_send_sync::<solve::holds::WarmStartHandoff>();
    assert_send_sync::<solve::holds::ComponentInput>();
    assert_send_sync::<solve::holds::LevelOptions>();
};

#[cfg(feature = "vipr")]
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<vipr::ViprRecorder>();
    assert_send_sync::<vipr::ViprError>();
    assert_send_sync::<vipr::CutoffUsage>();
    assert_send_sync::<vipr::stitch::WorkerProofFragment>();
    assert_send_sync::<vipr::stitch::ViprEpochSnapshot>();
};
