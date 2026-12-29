//! Standalone exact-certified `i64` linear programming core with deterministic work budgets.
//!
//! - [`types`]: errors, typed slot indices, flat validated [`Policy`], and lean [`RunControl`].
//! - [`lp`]: immutable exact [`Model`], dyadic [`Scaling`], materialized [`ScaledLp`],
//!   reversible [`BoundOverlay`], incremental [`CutRows`], and unified [`WorkingView`].
//! - [`basis`]: [`Partition`] bijection, deterministic crash basis, sparse Markowitz LU with
//!   dense trailing fallback, Forrest-Tomlin row-eta updates, and hyper-sparse `FTRAN`/`BTRAN`.
//! - [`mod@presolve`]: exact-recoverable LP presolve pipeline, postsolve stack, and basis map.
//! - [`simplex`]: primal, dual, and sifting simplex engines over shared pricing, ratio, weight,
//!   overlay, transactional pivot, crossover, and loop-schedule primitives.
//! - [`barrier`]: homogeneous self-dual (HSD) Mehrotra predictor-corrector interior-point solver
//!   over sparse `LDL^T` normal equations with dense-column SMW updates.
//! - [`cert`]: generic exact verification over [`milp_exact::ExactScalar`], continued-fraction
//!   rational reconstruction, exact basis linear solves, and self-checking certificates.
//! - [`session`]: persistent warm-start [`Session`], [`LpOutcome`], [`ProbeCheckpoint`],
//!   [`TableauView`], deterministic dispatch, recovery ladder, and concurrent races.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod barrier;
pub mod basis;
pub mod cert;
pub mod lp;
pub mod presolve;
pub mod session;
pub mod simplex;
pub mod types;

pub use self::barrier::solve_barrier;
pub use self::basis::{Basis, BasisSnapshot, Partition, Status};
pub use self::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate,
};
pub use self::lp::{
    BoundOverlay, CutRows, LpContext, LpDeltas, Model, ModelBuilder, ScaledLp, Scaling,
    SharedLpCore, TrailMark, WorkingView,
};
pub use self::presolve::{
    BasisMap, DualizedModel, ExactVal, Orientation, PASSES, Postsolve, PostsolveScalar,
    PresolvePass, PresolveResult, PresolveStats, PresolvedDualLp, PresolvedLp, RecoveryOp,
    presolve,
};
pub use self::session::{LpOutcome, ProbeCheckpoint, Session, TableauView, solve};
pub use self::simplex::{
    ColumnView, CrossoverCleanup, CrossoverOutcome, EdgeWeightEngine, EngineState, Iterate,
    PhaseOutcome, RatioScratch, SimplexWorkspace, SolveContext, WeightState, crossover,
    crossover_from_barrier, solve_dual, solve_primal, solve_sifting,
};
pub use self::types::{
    BarrierOutcome, BarrierPoint, Coeff, Col, ColumnKind, CutId, Error, LpCol, LpRow, Policy,
    Position, RunControl, RunLimits, Stage, StopKind, Tallies,
};
