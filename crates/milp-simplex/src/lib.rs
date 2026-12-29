//! Standalone exact-certified `i64` linear programming core with deterministic work budgets.
//!
//! Public vocabulary is grouped into [`error`], [`policy`], [`cert`], and [`session`], with the
//! most commonly used types and [`solve`] re-exported at the crate root. Internal algorithmic
//! layers (`lp`, `basis`, `barrier`, `presolve`, `simplex`, `crossover`) remain private under a
//! strictly downward DAG:
//! `error(0) <- policy(1) <- lp(2) <- {basis, cert, barrier}(3) <- {presolve, simplex}(4) <- crossover(5) <- session(6)`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod barrier;
mod basis;
pub mod cert;
mod crossover;
pub mod error;
mod lp;
pub mod policy;
mod presolve;
pub mod session;
mod simplex;

pub use milp_core::clock::{RunControl, RunLimits, StopKind, Tallies};
pub use milp_core::coord::{CutId, LpCol, LpRow};
pub use milp_core::domain::Coeff;

pub use self::basis::{BasisSnapshot, NonbasicStatus, SolveScratch, Status};
pub use self::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate,
};
pub use self::error::{BoundError, CertError, Error, ModelError, PolicyError, Stage};
pub use self::lp::{Col, Model, ModelBuilder, Position, TrailMark, WorkingView};
pub use self::policy::{EngineKind, Policy, PresolveMode, PricingMode, ScalingMode, SolveStrategy};
pub use self::session::{
    LpOutcome, LpRowSource, LpStats, ProbeBound, ProbeCheckpoint, ProbeScratch, RowSpec, Session,
    TableauView, solve,
};
pub use self::simplex::SimplexWorkspace;
