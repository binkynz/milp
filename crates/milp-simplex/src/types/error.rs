//! Crate-level error enum and numerical stage classification.

use std::fmt;

use milp_core::index::CapacityError;
use milp_core::{invariant, sparse};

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
    /// Invalid tuning parameter supplied to [`super::Policy`].
    #[error("invalid policy: {0}")]
    InvalidPolicy(&'static str),
    /// Invalid exact LP model coefficient, offset, duplicate entry, or structure.
    #[error("invalid model: {0}")]
    InvalidModel(&'static str),
    /// Invalid, non-finite, or infeasible variable/row bound interval.
    #[error("invalid bound: {0}")]
    InvalidBound(&'static str),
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
    #[error("deterministic limit or cancellation reached")]
    LimitReached,
    /// Exact certificate failed validation or exact verification.
    #[error("invalid certificate: {0}")]
    InvalidCertificate(&'static str),
}

impl From<invariant::Error> for Error {
    fn from(err: invariant::Error) -> Self {
        Self::Invariant(Box::new(err))
    }
}
