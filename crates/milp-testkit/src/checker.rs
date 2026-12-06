//! Unified exact LP, MILP, and MPS verification.
//!
//! Provides independent exact checking for:
//! - LP optimality (within scaled engine tolerances and exact rational vertex optimality via
//!   [`milp_exact::dixon`]), exact safe dual bounds, exact Farkas infeasibility certificates, and
//!   exact primal recession rays ([`lp`]).
//! - Raw MPS primal solutions, objective values, and recession rays using fast `i128`
//!   accumulation with arbitrary-precision `BigInt`/`BigRational` overflow fallback ([`mps`]).
//! - Lowered [`milp_core::model::problem::MipProblem`] and [`milp_core::raw::RawModel`] MILP
//!   solution feasibility, integrality, objective value, and weak duality bounds ([`mps`]).
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, and Daniel G. Espinoza (2007), "Exact
//!   solutions to linear programming problems", Operations Research Letters 35(6):693-699.
//! - Thorsten Koch (2004), "The final NETLIB-LP results", Operations Research Letters
//!   32(2):138-142.
//! - John D. Dixon (1982), "Exact solution of linear equations using p-adic expansions",
//!   Numerische Mathematik 40(1):137-141.

use num_rational::BigRational;
use thiserror::Error;

pub mod lp;
pub mod mps;

mod lp_system;
mod lp_tolerances;
mod lp_vertex;

/// Floating-point primal, dual, and reduced-cost iterate inside [`Claim`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Iterate {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub d: Vec<f64>,
}

/// Basis partition statuses inside [`Claim`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Basis {
    pub columns: Vec<Status>,
    pub rows: Vec<Status>,
}

/// Dual multiplier and exact-bound certificate inside [`Claim`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Certificate {
    pub multipliers: Vec<Multiplier>,
    /// Corrected row multipliers (possibly non-dyadic) added to `multipliers`.
    pub correction: Vec<(u32, BigRational)>,
    pub bound: Option<BigRational>,
    pub bound_kind: BoundKind,
}

/// Claimed LP basis, primal/dual iterate, and safe dual bound witness produced by an LP solve.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Claim {
    pub iterate: Iterate,
    pub basis: Basis,
    pub certificate: Certificate,
}

/// Whether [`Certificate::bound`] must match exact multiplier evaluation or may be floored from a
/// wide correction pass.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundKind {
    #[default]
    Exact,
    Floored,
}

/// Basis status of a structural column or logical row variable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Basic,
    Lower,
    Upper,
}

/// Exact dyadic row multiplier `numerator / 2^exponent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Multiplier {
    pub row: u32,
    pub numerator: i64,
    pub exponent: i16,
}

/// Structural column or constraint row referenced by a checker diagnostic.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Column(usize),
    Row(usize),
}

/// Verification failure reported by [`lp::LpChecker`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Error)]
pub enum Failure {
    #[error("claim dimensions do not match instance shape")]
    Shape,
    #[error("claim contains a non-finite floating-point value")]
    NotFinite,
    #[error("{target:?} is outside its bounds by {by}")]
    Primal { target: Target, by: f64 },
    #[error("{target:?} is nonbasic but {by} away from its bound")]
    Position { target: Target, by: f64 },
    #[error("{target:?} is dual infeasible by {by}")]
    Dual { target: Target, by: f64 },
    #[error("column {column} claims reduced cost {claimed}, exact c - A^T y gives {exact}")]
    ReducedCost {
        column: usize,
        claimed: f64,
        exact: f64,
    },
    #[error("duality gap {gap} exceeds a-posteriori bound {delta}")]
    Gap { gap: f64, delta: f64 },
    #[error("claimed safe bound {claimed} differs from exact evaluation {exact}")]
    SafeMismatch { claimed: f64, exact: f64 },
    #[error("safe bound {bound} lies above exact optimum {optimum}")]
    SafeAboveOptimum { bound: f64, optimum: f64 },
    #[error("claim statuses do not select exactly one basic variable per row")]
    Basis,
    #[error("claimed basis matrix is singular")]
    Singular,
    #[error("certificate picks a steering side of {target:?}, which bounds nothing")]
    OnSteering { target: Target },
    #[error("multipliers do not prove infeasibility (margin {margin})")]
    NotInfeasible { margin: f64 },
    #[error("ray does not prove unboundedness: {reason}")]
    InvalidRay { reason: String },
}

/// Exact summary returned when [`lp::LpChecker::optimal`] succeeds.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub objective: BigRational,
    pub bound: BigRational,
    pub delta: BigRational,
}
