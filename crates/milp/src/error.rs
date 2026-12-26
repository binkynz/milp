//! Unified error type for callers using `Result<T, milp::Error>`.

use thiserror::Error;

#[cfg(feature = "mps")]
use crate::mps;
use crate::{certificate, check, exact, exec, lp, model, options, outcome};

/// Unified error covering all fallible operations exposed by `milp`.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum Error {
    /// Model construction or validation failed.
    #[error(transparent)]
    Build(#[from] model::BuildError),
    /// Solve execution failed.
    #[error(transparent)]
    Solve(#[from] outcome::SolveError),
    /// Solver option or limit validation failed.
    #[error(transparent)]
    Options(#[from] options::OptionsError),
    /// Incremental LP construction or solve operation failed.
    #[error(transparent)]
    Lp(#[from] lp::LpError),
    /// Exact MPS loading or lowering failed.
    #[cfg(feature = "mps")]
    #[cfg_attr(docsrs, doc(cfg(feature = "mps")))]
    #[error(transparent)]
    Mps(#[from] mps::MpsError),
    /// Exact numeric parsing or construction failed.
    #[error(transparent)]
    Numeric(#[from] exact::NumericError),
    /// Exact rational row scaling failed.
    #[error(transparent)]
    Scaling(#[from] exact::ScalingError),
    /// Parallel worker pool or execution backend failed.
    #[error(transparent)]
    Exec(#[from] exec::ExecError),
    /// Proof certificate export or VIPR verification failed.
    #[error(transparent)]
    Certificate(#[from] certificate::CertificateError),
    /// Independent exact verification rejected a solution, outcome, or ray.
    #[error(transparent)]
    Check(#[from] check::Violation),
    /// Unrecoverable internal solver invariant fault.
    #[error(transparent)]
    Invariant(#[from] outcome::InvariantError),
}
