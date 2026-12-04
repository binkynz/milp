//! Unified exact LP, MILP, and MPS verification.
//!
//! Provides independent exact checking for:
//! - LP optimality (within scaled engine tolerances and exact rational vertex optimality via
//!   [`milp_exact::dixon`]), exact safe dual bounds, exact Farkas infeasibility certificates, and
//!   exact primal recession rays ([`lp`]).
//! - Raw MPS primal solutions, objective values, recession rays, and entry-unreachable proofs
//!   using fast `i128` accumulation with arbitrary-precision `BigInt`/`BigRational` overflow
//!   fallback ([`mps`]).
//! - Lowered [`milp_core::model::problem::MipProblem`] and [`milp_format::instance::Instance`]
//!   MILP solution feasibility, integrality, objective value, and weak duality bounds ([`mps`]).
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, and Daniel G. Espinoza (2007), "Exact
//!   solutions to linear programming problems", Operations Research Letters 35(6):693-699.
//! - Thorsten Koch (2004), "The final NETLIB-LP results", Operations Research Letters
//!   32(2):138-142.
//! - John D. Dixon (1982), "Exact solution of linear equations using p-adic expansions",
//!   Numerische Mathematik 40(1):137-141.

pub mod lp;
pub mod mps;

pub use lp::{
    BoundKind, Claim, Failure, LpChecker, Multiplier, Report, Status, Target, claim_from_view,
    engine_rational, multipliers_from_slice,
};
pub use mps::{MilpChecker, MpsChecker, Rejection, RowSides};
