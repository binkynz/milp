//! Structured crate-level error enum for `milp-simplex`.
//!
//! All fallible operations across the simplex engine report [`Error`] directly,
//! keeping variants compact, `Copy`, and free of heap-allocated strings.
//! [`Error::Invariant`] is reserved strictly for impossible internal bugs and
//! never used for capacity limits, invalid inputs, or singular bases.

/// Errors produced by `milp-simplex` model construction, policy validation,
/// basis operations, and exact certification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum Error {
    /// Model contains no decision variables or no problem content.
    #[error("linear program model is empty")]
    EmptyModel,
    /// Array, index, or coordinate dimensions do not match the expected space.
    #[error("dimension or index space mismatch")]
    DimensionMismatch,
    /// Duplicate coordinate entry supplied where uniqueness is required.
    #[error("duplicate sparse entry")]
    DuplicateEntry,
    /// Bound endpoint is unsupported or violates `lower <= upper`.
    #[error("invalid bound interval")]
    InvalidBound,
    /// Coefficient value is unsupported (for example, `i64::MIN`).
    #[error("invalid coefficient value")]
    InvalidCoefficient,
    /// Dense table or sparse offset length exceeded `u32` addressing limits.
    #[error("capacity exceeded for {kind}: {count} > {max}")]
    CapacityExceeded {
        /// Name of the table or storage container that overflowed.
        kind: &'static str,
        /// Requested element or index count.
        count: usize,
        /// Maximum representable `u32` bound.
        max: u32,
    },
    /// Basis matrix factorization failed to achieve full row rank.
    #[error("singular basis: rank {rank} of dimension {dim}")]
    SingularBasis {
        /// Number of linearly independent pivots found.
        rank: usize,
        /// Full row dimension of the basis matrix.
        dim: usize,
    },
    /// Numerical breakdown occurred during a floating-point simplex stage.
    #[error("numerical failure in stage {stage}")]
    NumericalFailure {
        /// Static label identifying the failing stage.
        stage: &'static str,
    },
    /// Exact primal, dual, Farkas, or unbounded-ray certificate failed checks.
    #[error("invalid certificate: {reason}")]
    InvalidCertificate {
        /// Static reason describing why verification failed.
        reason: &'static str,
    },
    /// Policy parameter fell outside its valid domain or violated cross-field rules.
    #[error("invalid simplex policy field: {field}")]
    InvalidPolicy {
        /// Static name of the invalid policy field.
        field: &'static str,
    },
    /// Impossible internal invariant violation reported by `milp-core` or this crate.
    #[error(transparent)]
    Invariant(#[from] milp_core::InvariantError),
}

impl From<milp_core::index::CapacityError> for Error {
    fn from(err: milp_core::index::CapacityError) -> Error {
        Error::CapacityExceeded {
            kind: err.kind.as_str(),
            count: err.count,
            max: err.max,
        }
    }
}

impl From<milp_core::sparse::Error> for Error {
    fn from(err: milp_core::sparse::Error) -> Error {
        match err {
            milp_core::sparse::Error::Capacity(cap) => Error::from(cap),
            // Maps `IndexOutOfRange` (and any future sparse error variant).
            milp_core::sparse::Error::IndexOutOfRange { .. } | _ => Error::DimensionMismatch,
        }
    }
}

#[cfg(test)]
mod tests;
