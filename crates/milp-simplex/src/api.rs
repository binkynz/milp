//! Public facade for exact-certified linear programming modeling, warm sessions, and solving.
//!
//! External callers construct immutable exact models via [`Model`] / [`ModelBuilder`], configure
//! validated solver behavior via [`Policy`] and [`RunLimits`], execute deterministic solves via
//! [`solve`] or persistent [`Session`] handles, and inspect self-checking certificates returned in
//! [`LpOutcome`].

pub use crate::engine::{
    BasisSnapshot, BoundError, CertError, CertValue, Coeff, Col, CutId, EngineKind, Error,
    FarkasCertificate, LpCol, LpOutcome, LpRow, LpRowSource, LpStats, Model, ModelBuilder,
    ModelError, NonbasicStatus, OptimalityCertificate, Policy, PolicyError, Position, PresolveMode,
    PricingMode, ProbeBound, ProbeCheckpoint, ProbeScratch, RowSpec, RunControl, RunLimits,
    ScalingMode, Session, SimplexWorkspace, SolveScratch, SolveStrategy, Stage, Status, StopKind,
    TableauView, Tallies, TrailMark, UnboundedRayCertificate, WorkingView, solve,
};
