//! Standalone exact-certified `i64` linear programming core with deterministic work budgets.
//!
//! All public types, modeling builders, session handles, certificates, and entrypoints live in
//! [`api`] (and are re-exported at the crate root for convenience). The internal solver stack is
//! encapsulated behind a private, strictly downward layered DAG inside `engine`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod api;
mod engine;

pub use self::api::{
    BasisSnapshot, BoundError, CertError, CertValue, Coeff, Col, CutId, EngineKind, Error,
    FarkasCertificate, LpCol, LpOutcome, LpRow, LpRowSource, LpStats, Model, ModelBuilder,
    ModelError, NonbasicStatus, OptimalityCertificate, Policy, PolicyError, Position, PresolveMode,
    PricingMode, ProbeBound, ProbeCheckpoint, ProbeScratch, RowSpec, RunControl, RunLimits,
    ScalingMode, Session, SimplexWorkspace, SolveScratch, SolveStrategy, Stage, Status, StopKind,
    TableauView, Tallies, TrailMark, UnboundedRayCertificate, WorkingView, solve,
};
