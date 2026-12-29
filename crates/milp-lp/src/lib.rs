//! Standalone exact-certified `i64` linear programming core with deterministic work budgets.
//!
//! All internal algorithmic modules remain private under a strictly downward DAG:
//! `error(0) <- policy(1) <- lp(2) <- {basis, cert, barrier}(3) <- {presolve, simplex}(4) <- crossover(5) <- session(6)`.
//! The slim canonical public API is re-exported flat at the crate root.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod barrier;
mod basis;
mod cert;
mod crossover;
mod error;
mod lp;
mod policy;
mod presolve;
mod session;
mod simplex;

pub use milp_core::clock::{RunControl, RunLimits, StopKind, Tallies};
pub use milp_core::coord::{CutId, LpCol, LpRow};
pub use milp_core::domain::Coeff;

pub use self::basis::{BasisSnapshot, NonbasicStatus, Status};
pub use self::cert::{
    CertValue, DualFarkasCertificate, FarkasCertificate, OptimalityCertificate,
    UnboundedRayCertificate,
};
pub use self::error::{BoundError, CertError, Error, ModelError, PolicyError, Stage};
pub use self::lp::{Col, ColumnKind, CutRow, Model, ModelBuilder, Position, TrailMark};
pub use self::policy::{Method, Policy, PresolveMode, PricingMode, ScaleExp, ScalingMode};
pub use self::session::{
    ExecutedEngine, LpOutcome, LpRowSource, LpStats, ProbeBound, ProbeScratch, Session,
    TableauView, solve,
};
pub use self::simplex::SimplexWorkspace;
