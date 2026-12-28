//! Engine faults carried by the bridge errors, kept apart from refusals a caller recovers from.

use milp_simplex::model::objective;
use milp_simplex::session::{self as simplex_session, hold, rowset, snapshot, trail};
use milp_simplex::{bound, cert, solve};

use crate::lp_bridge::{basis, direct, session, verify};

impl verify::VerifyError {
    /// Returns the broken simplex invariant behind this error, or `None` when a check rejected
    /// its input.
    #[must_use]
    pub const fn engine_fault(&self) -> Option<simplex_session::InvariantError> {
        match self {
            Self::SimplexInvariant { error }
            | Self::ConfirmationFailed {
                error: cert::ConfirmationError::Invariant(error),
            } => Some(*error),
            _ => None,
        }
    }
}

impl basis::BridgeBasisError {
    /// Returns the broken simplex invariant behind this error, or `None` when the basis was
    /// refused.
    #[must_use]
    pub const fn engine_fault(&self) -> Option<simplex_session::InvariantError> {
        match self {
            Self::RestoreFailed {
                error: snapshot::Error::Invariant(fault),
            } => Some(*fault),
            Self::RestoreFailed { .. } => None,
        }
    }
}

impl direct::DirectError {
    /// Returns the broken simplex invariant behind this error, or `None` when lowering or the
    /// request was refused.
    #[must_use]
    pub const fn engine_fault(&self) -> Option<simplex_session::InvariantError> {
        match self {
            Self::Simplex {
                error: solve::Error::Invariant(fault),
            }
            | Self::Snapshot {
                error: snapshot::Error::Invariant(fault),
            } => Some(*fault),
            Self::Verify { error } => error.engine_fault(),
            _ => None,
        }
    }
}

impl session::SessionError {
    /// Returns the broken simplex invariant behind this error, or `None` when the session refused
    /// the operation.
    ///
    /// The engine's iterate is unspecified after a fault, so callers must not treat one as a
    /// rejected cut or a missed warm start. The fault converts into
    /// [`milp_core::invariant::Error`] with its site and engine origin.
    #[must_use]
    pub const fn engine_fault(&self) -> Option<simplex_session::InvariantError> {
        match self {
            Self::Bound {
                error: bound::Error::Invariant(fault),
            }
            | Self::Trail {
                error: trail::Error::Invariant(fault),
            }
            | Self::Hold {
                error: hold::Error::Invariant(fault),
            } => Some(*fault),
            Self::Direct { error } => error.engine_fault(),
            Self::Basis { error } => error.engine_fault(),
            _ => None,
        }
    }
}

impl From<simplex_session::InvariantError> for session::SessionError {
    fn from(fault: simplex_session::InvariantError) -> Self {
        Self::Direct {
            error: fault.into(),
        }
    }
}

impl From<verify::VerifyError> for session::SessionError {
    fn from(error: verify::VerifyError) -> Self {
        Self::Direct {
            error: error.into(),
        }
    }
}

/// Returns whether a basis load or polish step took, failing only on an engine fault.
pub(super) fn took(
    applied: Result<(), snapshot::Error>,
) -> Result<bool, simplex_session::InvariantError> {
    match applied {
        Ok(()) => Ok(true),
        Err(snapshot::Error::Invariant(fault)) => Err(fault),
        Err(_) => Ok(false),
    }
}

/// Returns whether a session took a basis load, failing only on an engine fault as [`took`] does.
pub(super) fn loaded(
    applied: Result<(), session::SessionError>,
) -> Result<bool, session::SessionError> {
    match applied {
        Ok(()) => Ok(true),
        Err(error) if error.engine_fault().is_some() => Err(error),
        Err(_) => Ok(false),
    }
}

/// Keeps an engine fault met while activating an objective, and reads anything else as `refused`.
pub(super) fn activation<E: From<simplex_session::InvariantError>>(
    error: objective::Error,
    refused: E,
) -> E {
    match error {
        objective::Error::Invariant(fault) => fault.into(),
        _ => refused,
    }
}

/// Reads a refused cut row as [`session::SessionError::CutRejected`], keeping an engine fault.
pub(super) fn cut_append(error: rowset::Error) -> session::SessionError {
    match error {
        rowset::Error::Invariant(fault) => fault.into(),
        _ => session::SessionError::CutRejected,
    }
}

/// Reads a refused cut batch as [`session::SessionError::CutRejected`], keeping an engine fault.
pub(super) fn cut_batch(error: rowset::BatchError) -> session::SessionError {
    match error {
        rowset::BatchError::Invariant(fault) => fault.into(),
        rowset::BatchError::Refused { error, .. } => cut_append(error),
        _ => session::SessionError::CutRejected,
    }
}

/// Maps a refused or faulted [`simplex_session::Session::rebuild`] into [`session::SessionError`],
/// keeping engine faults loud and naming an unknown row.
pub(super) fn rebuild(error: simplex_session::RebuildError) -> session::SessionError {
    match error {
        simplex_session::RebuildError::Invariant(fault) => fault.into(),
        simplex_session::RebuildError::UnknownRow(row) => session::SessionError::UnknownRow {
            slot: usize::try_from(row.get()).unwrap_or(usize::MAX),
        },
        _ => session::SessionError::CutRejected,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::invariant;
    use milp_simplex::model::{builder, objective};
    use milp_simplex::session::{self as simplex_session, hold, rowset, snapshot, trail};
    use milp_simplex::{bound, cert, solve};

    use crate::lp_bridge::{basis, direct, fault, session, verify};

    // The one engine fault an outside crate can raise on demand.
    fn engine_fault() -> simplex_session::InvariantError {
        match rowset::Error::from(builder::Error::NoObjective) {
            rowset::Error::Invariant(fault) => fault,
            other => panic!("expected an engine fault, got {other:?}"),
        }
    }

    #[test]
    fn every_bridge_error_gives_back_the_fault_it_wraps() {
        let fault = engine_fault();
        let verify_errors = [
            verify::VerifyError::from(fault),
            verify::VerifyError::from(cert::ConfirmationError::Invariant(fault)),
        ];
        for error in &verify_errors {
            let raised = session::SessionError::from(error.clone());
            assert_eq!(raised.engine_fault(), Some(fault));
        }
        let mut direct_errors = vec![
            direct::DirectError::from(fault),
            direct::DirectError::from(solve::Error::Invariant(fault)),
            direct::DirectError::from(snapshot::Error::Invariant(fault)),
        ];
        for error in verify_errors {
            assert_eq!(error.engine_fault(), Some(fault));
            direct_errors.push(error.into());
        }
        let restore = basis::BridgeBasisError::from(snapshot::Error::Invariant(fault));
        assert_eq!(restore.engine_fault(), Some(fault));

        let mut session_errors = vec![
            session::SessionError::from(fault),
            session::SessionError::from(restore),
            session::SessionError::from(bound::Error::Invariant(fault)),
            session::SessionError::from(trail::Error::Invariant(fault)),
            session::SessionError::from(hold::Error::Invariant(fault)),
        ];
        for error in direct_errors {
            assert_eq!(error.engine_fault(), Some(fault));
            session_errors.push(error.into());
        }
        for error in session_errors {
            let kept = error.engine_fault().expect("typed payload");
            assert_eq!(kept, fault);
            let core = invariant::Error::from(kept);
            assert_eq!(core.at(), fault.at());
            assert_eq!(core.origin(), invariant::Origin::Engine);
        }
    }

    #[test]
    fn refusals_carry_no_fault() {
        assert_eq!(session::SessionError::CutRejected.engine_fault(), None);
        assert_eq!(
            session::SessionError::from(hold::Error::Stale).engine_fault(),
            None
        );
        assert_eq!(
            basis::BridgeBasisError::from(snapshot::Error::Foreign).engine_fault(),
            None
        );
        assert_eq!(
            direct::DirectError::from(verify::VerifyError::FarkasRejected).engine_fault(),
            None
        );
        for rejected in [
            verify::VerifyError::BoundRejected,
            verify::VerifyError::CutoffRejected,
        ] {
            assert_eq!(session::SessionError::from(rejected).engine_fault(), None);
        }
    }

    #[test]
    fn recovery_sites_let_only_refusals_through() {
        let broken = engine_fault();
        assert_eq!(fault::took(Ok(())), Ok(true));
        assert_eq!(fault::took(Err(snapshot::Error::Foreign)), Ok(false));
        assert_eq!(
            fault::took(Err(snapshot::Error::Invariant(broken))),
            Err(broken)
        );

        assert_eq!(fault::loaded(Ok(())), Ok(true));
        let load = |error: snapshot::Error| {
            session::SessionError::from(basis::BridgeBasisError::from(error))
        };
        assert_eq!(
            fault::loaded(Err(load(snapshot::Error::Foreign))),
            Ok(false)
        );
        let raised = load(snapshot::Error::Invariant(broken));
        assert_eq!(fault::loaded(Err(raised.clone())), Err(raised));

        let refused = session::SessionError::CutRejected;
        let kept = fault::activation(objective::Error::Invariant(broken), refused.clone());
        assert_eq!(kept.engine_fault(), Some(broken));

        let too_many = rowset::Error::TooMany {
            quantity: builder::Quantity::Rows,
        };
        assert_eq!(fault::cut_append(too_many), refused);
        let batch = rowset::BatchError::Refused {
            at: 0,
            error: too_many,
        };
        assert_eq!(fault::cut_batch(batch), refused);
        for kept in [
            fault::cut_append(rowset::Error::Invariant(broken)),
            fault::cut_batch(rowset::BatchError::Invariant(broken)),
        ] {
            assert_eq!(kept.engine_fault(), Some(broken));
        }
    }

    #[test]
    fn rebuild_propagates_fault_and_unknown_row() -> Result<(), Box<dyn std::error::Error>> {
        let broken = engine_fault();
        let kept = fault::rebuild(simplex_session::RebuildError::Invariant(broken));
        assert_eq!(kept.engine_fault(), Some(broken));

        let mut sb = builder::Builder::new();
        let col = sb.column(milp_simplex::model::column::Bounds::new(0, 5)?)?;
        let row = sb.row(
            milp_simplex::model::term::Terms::from_values([(col, 1)])?,
            milp_core::domain::Range::AtLeast(1),
        )?;
        let expected_slot = usize::try_from(row.get()).unwrap_or(usize::MAX);
        let unknown = fault::rebuild(simplex_session::RebuildError::UnknownRow(row));
        assert_eq!(unknown.engine_fault(), None);
        assert_eq!(
            unknown,
            session::SessionError::UnknownRow {
                slot: expected_slot,
            }
        );
        Ok(())
    }
}
