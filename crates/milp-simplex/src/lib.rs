//! Standalone exact-certified `i64` linear programming core with deterministic work budgets.
//!
//! - [`types`]: errors, typed slot indices, flat validated [`Policy`], and lean [`RunControl`].
//! - [`lp`]: immutable exact [`Model`], dyadic scaling, materialized scaled LP arrays,
//!   reversible bound overlays, incremental cut rows, and unified working views.
//! - [`basis`]: partition bijection, deterministic crash basis, sparse Markowitz LU with
//!   dense trailing fallback, Forrest-Tomlin row-eta updates, and hyper-sparse `FTRAN`/`BTRAN`.
//! - [`cert`]: generic exact verification over [`milp_exact::ExactScalar`], continued-fraction
//!   rational reconstruction, exact basis linear solves, and self-checking certificates.
//! - [`barrier`]: homogeneous self-dual (HSD) Mehrotra predictor-corrector interior-point solver
//!   over sparse `LDL^T` normal equations with dense-column SMW updates.
//! - [`mod@presolve`]: exact-recoverable LP presolve pipeline, postsolve stack, and basis map.
//! - [`simplex`]: primal and dual simplex engines over shared pricing, ratio, weight, overlay,
//!   transactional pivot, and loop-schedule primitives.
//! - [`crossover`]: barrier-to-simplex crossover converting interior-point solutions into clean
//!   vertex bases via batched primal and dual push phases.
//! - [`session`]: persistent warm-start [`Session`], [`LpOutcome`], [`ProbeCheckpoint`],
//!   [`TableauView`], deterministic dispatch, recovery ladder, and concurrent races.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod barrier;
pub mod basis;
pub mod cert;
pub mod crossover;
pub mod lp;
pub mod presolve;
pub mod session;
pub mod simplex;
pub mod types;

pub use self::basis::{BasisSnapshot, Status};
pub use self::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate,
};
pub use self::lp::{Model, ModelBuilder, TrailMark};
pub use self::session::{LpOutcome, ProbeCheckpoint, Session, TableauView, solve};
pub use self::types::{
    Coeff, Col, CutId, Error, LpCol, LpRow, Policy, Position, RunControl, RunLimits, Stage,
    StopKind, Tallies,
};
