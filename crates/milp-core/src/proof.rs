//! Exact certificates and their verification against the integer problem.
//!
//! - [`Farkas`]: row multipliers that prove a problem infeasible;
//! - [`DualBound`]: row multipliers that bound an objective;
//! - [`Ray`]: a direction along which an objective improves forever;
//! - [`vipr`]: complete branch-and-cut proofs in the VIPR 1.0 vocabulary.
//!
//! Row multipliers prove statements about the linear relaxation, which carry over to the integer
//! problem. Column bounds need no multipliers of their own: once the rows are combined, each column
//! contributes the bound that suits the sign of its remaining coefficient.
//!
//! Certificates are plain data shared by the solver, the file formats, and the
//! [`check`](crate::check) module. Constructors enforce the canonical form, a `verify` method proves
//! the claim over [`Rational`], and nothing is ever rounded. [`Error`] is the one error type of the
//! module.
//!
//! # References
//!
//! - V. Chvátal (1983), *Linear Programming*, W. H. Freeman (duality and Farkas' lemma).
//! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017), "Verifying integer programming results",
//!   *IPCO 2017*, LNCS 10328:148-160 (VIPR).

mod farkas;
mod ray;
#[cfg(test)]
mod tests;
pub mod vipr;

use milp_exact::Rational;

pub use self::farkas::{DualBound, Farkas};
pub use self::ray::Ray;
use self::vipr::FactId;
use crate::coord::{OrigCol, OrigRow};
use crate::domain::BoundSide;
use crate::{invariant, problem};

/// Reasons a certificate is malformed or does not prove its claim.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// Row multipliers are out of ascending order or repeated.
    #[error("the multiplier of {row} is out of order")]
    UnorderedRow {
        /// First row out of order.
        row: OrigRow,
    },
    /// Ray entries are out of ascending order or repeated.
    #[error("the ray entry of {col} is out of order")]
    UnorderedCol {
        /// First column out of order.
        col: OrigCol,
    },
    /// A row multiplier is zero.
    #[error("the multiplier of {row} is zero")]
    ZeroMultiplier {
        /// Row of the multiplier.
        row: OrigRow,
    },
    /// A ray entry is zero.
    #[error("the ray entry of {col} is zero")]
    ZeroStep {
        /// Column of the entry.
        col: OrigCol,
    },
    /// The certificate refers to a row that does not exist.
    #[error("unknown row {row}")]
    UnknownRow {
        /// Row referred to.
        row: OrigRow,
    },
    /// The certificate refers to a column that does not exist.
    #[error("unknown column {col}")]
    UnknownCol {
        /// Column referred to.
        col: OrigCol,
    },
    /// The certificate refers to an objective that does not exist.
    #[error("no objective at position {index}")]
    UnknownObjective {
        /// Position referred to.
        index: usize,
    },
    /// The sign of a multiplier needs a side that the row does not have.
    #[error("{row} has no {side} side for its multiplier")]
    MissingSide {
        /// Row of the multiplier.
        row: OrigRow,
        /// Side needed.
        side: BoundSide,
    },
    /// The combined rows leave a coefficient on a column without the bound that it needs.
    #[error("{col} has no {side} bound for its remaining coefficient")]
    MissingBound {
        /// Column with a nonzero remaining coefficient.
        col: OrigCol,
        /// Bound needed.
        side: BoundSide,
    },
    /// The multipliers do not contradict the bounds.
    #[error("the combined rows only prove 0 >= {bound}")]
    NoContradiction {
        /// Greatest lower bound on zero that they prove; a contradiction needs a positive one.
        bound: Rational,
    },
    /// The multipliers prove less than the certificate claims.
    #[error("the multipliers prove the bound {implied}, not {claimed}")]
    WeakBound {
        /// Bound that they prove.
        implied: Rational,
        /// Bound that the certificate claims.
        claimed: Rational,
    },
    /// The ray moves a column towards a finite bound.
    #[error("the ray crosses the {side} bound of {col}")]
    RayCrossesBound {
        /// Column that moves.
        col: OrigCol,
        /// Bound in the way.
        side: BoundSide,
    },
    /// The ray moves the activity of a row towards a finite side.
    #[error("the ray crosses the {side} side of {row}")]
    RayCrossesRow {
        /// Row whose activity moves.
        row: OrigRow,
        /// Side in the way.
        side: BoundSide,
    },
    /// The objective does not improve along the ray.
    #[error("the objective changes by {slope} along the ray, which is no improvement")]
    RayNotImproving {
        /// Change of the objective per unit step.
        slope: Rational,
    },
    /// A step refers to itself, to a later step, or to nothing.
    #[error("step {step} refers to {fact}, which does not precede it")]
    UnknownFact {
        /// Step under verification.
        step: FactId,
        /// Fact referred to.
        fact: FactId,
    },
    /// A linear combination mixes `<=` and `>=` after applying the signs of its multipliers.
    #[error("step {step} combines {fact} against the direction of the others")]
    MixedSenses {
        /// Step under verification.
        step: FactId,
        /// First fact with the wrong direction.
        fact: FactId,
    },
    /// Rounding needs integer coefficients on integral variables and a roundable side.
    #[error("the combination of step {step} cannot be rounded")]
    UnroundableStep {
        /// Step under verification.
        step: FactId,
    },
    /// The reason of a step proves less than the step states.
    #[error("step {step} does not follow from its reason")]
    NotImplied {
        /// Step under verification.
        step: FactId,
    },
    /// The two cases of a split do not cover every integer point, or are not assumptions.
    #[error("step {step} does not split on two complementary assumptions")]
    InvalidSplit {
        /// Step under verification.
        step: FactId,
    },
    /// A step uses the objective value of a solution, but the certificate has none.
    #[error("step {step} needs a solution, but there is none")]
    MissingSolution {
        /// Step under verification.
        step: FactId,
    },
    /// A solution violates an axiom.
    #[error("solution {index} violates {fact}")]
    InfeasibleSolution {
        /// Position of the solution.
        index: usize,
        /// Violated axiom.
        fact: FactId,
    },
    /// A solution gives an integral variable a fractional value.
    #[error("solution {index} has a fractional value for {col}")]
    FractionalSolution {
        /// Position of the solution.
        index: usize,
        /// Integral column.
        col: OrigCol,
    },
    /// The goal only follows from a fact with an open assumption.
    #[error("{fact} rests on the open assumption {assumption}")]
    OpenAssumption {
        /// Last fact that would prove the goal.
        fact: FactId,
        /// Assumption that no split discharged.
        assumption: FactId,
    },
    /// No fact proves the infeasibility or the dual bound of the goal.
    #[error("no fact proves the goal")]
    UnprovedGoal,
    /// No solution attains the primal bound of the goal.
    #[error("no solution attains the primal bound of the goal")]
    UnattainedGoal,
    /// The variables of a proof differ from the columns of the problem.
    #[error("the variables do not match the columns of the problem")]
    ForeignVariables,
    /// The objective of a proof differs from that of the problem.
    #[error("the objective does not match the problem")]
    ForeignObjective,
    /// An axiom is neither a row nor a column bound of the problem.
    #[error("{fact} is not part of the problem")]
    ForeignAxiom {
        /// Position of the axiom.
        fact: FactId,
    },
    /// A solution of a proof is infeasible for the problem.
    #[error("solution {index} is infeasible for the problem")]
    ForeignSolution {
        /// Position of the solution.
        index: usize,
    },
    /// The certificate has more facts than `u32` can index.
    #[error("the certificate has more facts than a 32-bit index can address")]
    CapacityExceeded,
    /// A row or point of the problem could not be evaluated.
    #[error(transparent)]
    Problem(#[from] problem::Error),
    /// Internal invariant failure.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// Returns the side of a quantity that bounds its product with `weight` on `side`.
pub(crate) fn supporting_side(side: BoundSide, weight: &Rational) -> BoundSide {
    if weight.is_negative() {
        side.other()
    } else {
        side
    }
}
