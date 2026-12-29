//! Internal solver engine organized as a strictly downward 6-tier layered DAG.
//!
//! Every module under `engine` depends only on foundation crates (`milp-exact`, `milp-core`) and
//! on strictly lower-ranked engine layers:
//! `types(0) <- lp(1) <- {basis, cert, barrier}(2) <- {presolve, simplex}(3) <- crossover(4) <- session(5) <- api(6)`.

mod barrier;
mod basis;
mod cert;
mod crossover;
mod lp;
mod presolve;
mod session;
mod simplex;
mod types;

pub use self::basis::{BasisSnapshot, NonbasicStatus, SolveScratch, Status};
pub use self::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate,
};
pub use self::lp::{Model, ModelBuilder, TrailMark, WorkingView};
pub use self::session::{
    LpOutcome, LpRowSource, LpStats, ProbeBound, ProbeCheckpoint, ProbeScratch, RowSpec, Session,
    TableauView, solve,
};
pub use self::simplex::SimplexWorkspace;
pub use self::types::{
    BoundError, CertError, Coeff, Col, CutId, EngineKind, Error, LpCol, LpRow, ModelError, Policy,
    PolicyError, Position, PresolveMode, PricingMode, RunControl, RunLimits, ScalingMode,
    SolveStrategy, Stage, StopKind, Tallies,
};
