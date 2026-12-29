//! Crate-level error enum, structured validation sub-enums, and numerical stage classification.

use std::fmt;

use milp_core::index::CapacityError;
use milp_core::units::NotFiniteError;
use milp_core::{invariant, sparse};

use super::{CutId, EngineOutcome, StopKind};

/// Algorithmic stage in which a numerical failure occurred.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Dyadic equilibration and scaling.
    Scaling,
    /// Basis LU factorization or update.
    Factorization,
    /// Primal or dual simplex solve loop.
    Solve,
    /// Interior-point barrier method.
    Barrier,
    /// Presolve reduction or postsolve recovery.
    Presolve,
    /// Exact rational certificate reconstruction or verification.
    Certification,
}

impl Stage {
    /// Returns the stable lowercase label for this stage.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scaling => "scaling",
            Self::Factorization => "factorization",
            Self::Solve => "solve",
            Self::Barrier => "barrier",
            Self::Presolve => "presolve",
            Self::Certification => "certification",
        }
    }
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Reasons a tuning parameter supplied to [`super::Policy`] or [`super::RunLimits`] was rejected.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum PolicyError {
    /// `primal_tol` is not finite and in `(0, 1)`.
    #[error("primal_tol must be finite and in (0, 1)")]
    InvalidPrimalTol,
    /// `dual_tol` is not finite and in `(0, 1)`.
    #[error("dual_tol must be finite and in (0, 1)")]
    InvalidDualTol,
    /// `pivot_tol` is not finite and in `(0, 1)`.
    #[error("pivot_tol must be finite and in (0, 1)")]
    InvalidPivotTol,
    /// `zero_tol` is not finite and in `(0, 1)`.
    #[error("zero_tol must be finite and in (0, 1)")]
    InvalidZeroTol,
    /// `markowitz_tol` is not finite and in `(0, 1)`.
    #[error("markowitz_tol must be finite and in (0, 1)")]
    InvalidMarkowitzTol,
    /// `growth_limit` is not finite and `>= 1.0`.
    #[error("growth_limit must be finite and >= 1.0")]
    InvalidGrowthLimit,
    /// `min_edge_weight` is not finite and `> 0.0`.
    #[error("min_edge_weight must be finite and > 0.0")]
    InvalidMinEdgeWeight,
    /// `scale_max_exp` lies outside `0..=60`.
    #[error("scale_max_exp must be in 0..=60")]
    ScaleExpOutOfRange,
    /// `refactor_max_updates` is zero.
    #[error("refactor_max_updates must be positive")]
    ZeroRefactorUpdates,
    /// `refactor_growth_trigger` is not finite and `>= 1.0`.
    #[error("refactor_growth_trigger must be finite and >= 1.0")]
    InvalidRefactorGrowthTrigger,
    /// Objective cutoff is non-finite.
    #[error("cutoff must be a finite f64")]
    NonFiniteCutoff,
}

/// Reasons an exact LP model, basis partition operation, or perturbation state was rejected.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum ModelError {
    /// An `i64` coefficient or offset equaled `i64::MIN`.
    #[error("i64 value cannot be i64::MIN")]
    MinIntCoeff,
    /// Objective offset Rational was not an integer.
    #[error("objective offset must be an integer")]
    NonIntegerObjOffset,
    /// Objective offset integer exceeded `i64` model range.
    #[error("objective offset out of model i64 range")]
    ObjOffsetOutOfRange,
    /// Duplicate structural column entry in the objective.
    #[error("duplicate objective entry")]
    DuplicateObjEntry,
    /// Duplicate structural column entry in a row or cut.
    #[error("duplicate column in row")]
    DuplicateRowEntry,
    /// Duplicate `(row, col)` entry in the sparse matrix.
    #[error("duplicate (row, col) matrix entry")]
    DuplicateMatrixEntry,
    /// Duplicate row entry inside a basis column supplied to factorization.
    #[error("duplicate entry in basis column")]
    DuplicateBasisEntry,
    /// An operation expected a nonbasic column, but the column is currently basic.
    #[error("column is already basic")]
    ColumnAlreadyBasic,
    /// Cost and bound perturbation shifts cannot be active simultaneously.
    #[error("cannot mix cost and bound perturbation shifts")]
    MixedPerturbationKinds,
    /// Dualization stopped unexpectedly without a cooperative controller limit.
    #[error("dualization stopped without control")]
    DualizationStopped,
}

/// Reasons a variable, row, or scaled bound interval was rejected.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum BoundError {
    /// Lower bound strictly exceeded upper bound.
    #[error("inverted bounds")]
    Inverted,
    /// A finite bound endpoint equaled `i64::MIN`.
    #[error("finite bound endpoint cannot be i64::MIN")]
    MinIntEndpoint,
    /// Tightening or intersecting two intervals produced an empty set.
    #[error("bound tightening produced empty interval")]
    EmptyIntersection,
    /// A scaled floating-point bound range contained `NaN` or was inverted.
    #[error("scaled bound range is NaN or inverted")]
    InvalidScaledRange,
    /// A dualized half-bounded interval could not be constructed.
    #[error("invalid half-bounded dual domain")]
    InvalidHalfBounded,
}

/// Reasons an exact LP certificate failed validation or exact verification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum CertError {
    /// Exact primal feasibility failed.
    #[error("primal feasibility violated")]
    PrimalInfeasible,
    /// Exact dual feasibility failed.
    #[error("dual feasibility violated")]
    DualInfeasible,
    /// Exact duality gap was nonzero.
    #[error("duality gap is nonzero")]
    NonzeroGap,
    /// Stored certificate objective value disagreed with recomputed objective.
    #[error("objective value mismatch")]
    ObjectiveMismatch,
    /// Stored Farkas contradiction margin disagreed with recomputed margin.
    #[error("farkas margin mismatch")]
    FarkasMarginMismatch,
    /// Stored unbounded ray objective rate disagreed with recomputed rate.
    #[error("unbounded objective rate mismatch")]
    UnboundedRateMismatch,
    /// A Farkas dual ray contained a duplicate row index.
    #[error("duplicate row in farkas ray")]
    DuplicateRow,
    /// A nonzero Farkas multiplier lacked the required finite row bound.
    #[error("farkas ray lacks finite row bound")]
    MissingRowBound,
    /// A nonzero reduced Farkas entry lacked the required finite column bound.
    #[error("farkas reduced ray lacks finite column bound")]
    MissingColBound,
    /// Recomputed Farkas contradiction margin was not strictly positive.
    #[error("farkas margin is not strictly positive")]
    NonPositiveFarkasMargin,
    /// Unboundedness proof base point violated a variable bound.
    #[error("base point violates variable bound")]
    BasePointVarBound,
    /// Unboundedness proof base point violated a row bound.
    #[error("base point violates row bound")]
    BasePointRowBound,
    /// A recession ray contained a duplicate column index.
    #[error("duplicate column in recession ray")]
    DuplicateCol,
    /// Recession ray direction violated a finite column bound.
    #[error("ray violates finite column bound")]
    RayCrossesColBound,
    /// Recession ray contained no nonzero entries.
    #[error("recession ray is zero")]
    ZeroRay,
    /// Recession ray image violated a finite row bound.
    #[error("ray violates finite row bound")]
    RayCrossesRowBound,
    /// Recession ray objective rate did not strictly improve.
    #[error("ray objective rate does not improve")]
    NonImprovingRay,
}

/// Errors produced by `milp-simplex`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// Internal invariant violation propagated from `milp-core`.
    #[error(transparent)]
    Invariant(Box<invariant::Error>),
    /// Compressed sparse matrix construction or bounds error.
    #[error(transparent)]
    Sparse(#[from] sparse::Error),
    /// Dense table capacity exceeded `u32::MAX`.
    #[error(transparent)]
    Capacity(#[from] CapacityError),
    /// Mismatched vector lengths or out-of-range typed slot index.
    #[error("dimension mismatch or out-of-range slot index")]
    DimensionMismatch,
    /// Referenced cut identifier does not exist in the active delta table.
    #[error("unknown cut identifier {0}")]
    UnknownCut(CutId),
    /// Requested postsolve operation does not match the model's dualized orientation.
    #[error("operation unsupported in current dualized/primal postsolve mode")]
    UnsupportedInDualizedMode,
    /// Invalid tuning parameter supplied to [`super::Policy`] or [`super::RunLimits`].
    #[error("invalid policy: {0}")]
    InvalidPolicy(#[from] PolicyError),
    /// Invalid exact LP model coefficient, offset, duplicate entry, or structure.
    #[error("invalid model: {0}")]
    InvalidModel(#[from] ModelError),
    /// Invalid, non-finite, or infeasible variable/row bound interval.
    #[error("invalid bound: {0}")]
    InvalidBound(#[from] BoundError),
    /// Basis matrix is structurally or numerically singular.
    #[error("basis matrix is singular")]
    SingularBasis,
    /// Non-finite or unrecoverable numerical failure in `stage`.
    #[error("numerical failure during {stage}")]
    NumericalFailure {
        /// Stage that reported the failure.
        stage: Stage,
    },
    /// Fixed-width exact arithmetic overflowed without an enabled arbitrary-precision fallback.
    #[error("exact rational arithmetic overflowed")]
    ExactOverflow,
    /// Cooperative work, iteration, cutoff, race ceiling, or cancellation limit was reached.
    #[error("deterministic limit reached: {0:?}")]
    LimitReached(StopKind),
    /// Exact certificate failed validation or exact verification.
    #[error("invalid certificate: {0}")]
    InvalidCertificate(#[from] CertError),
}

impl Error {
    /// Maps cooperative limits and recoverable numerical failures into [`EngineOutcome`],
    /// propagating structural, capacity, invariant, and exact-overflow errors unchanged.
    ///
    /// # Errors
    ///
    /// Returns `Err(self)` when `self` is a non-recoverable error.
    pub(crate) fn into_breakdown_or_stop<S>(self, stage: Stage) -> Result<EngineOutcome<S>, Self> {
        match self {
            Self::LimitReached(kind) => Ok(EngineOutcome::Stopped(kind)),
            Self::SingularBasis | Self::NumericalFailure { .. } => {
                Ok(EngineOutcome::Breakdown(stage))
            }
            Self::Invariant(_)
            | Self::Sparse(_)
            | Self::Capacity(_)
            | Self::DimensionMismatch
            | Self::UnknownCut(_)
            | Self::UnsupportedInDualizedMode
            | Self::InvalidPolicy(_)
            | Self::InvalidModel(_)
            | Self::InvalidBound(_)
            | Self::ExactOverflow
            | Self::InvalidCertificate(_) => Err(self),
        }
    }
}

impl From<invariant::Error> for Error {
    fn from(err: invariant::Error) -> Self {
        Self::Invariant(Box::new(err))
    }
}

impl From<StopKind> for Error {
    fn from(kind: StopKind) -> Self {
        Self::LimitReached(kind)
    }
}

impl From<NotFiniteError> for Error {
    fn from(_: NotFiniteError) -> Self {
        Self::InvalidPolicy(PolicyError::NonFiniteCutoff)
    }
}
