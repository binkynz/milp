//! Single-slot hot-start holds and resume errors.

use crate::basis as shared_basis;
use crate::session::{self, engine, trail};
use crate::{dual, policy, primal, state};

/// Receipt for the single hot-start slot saved by [`crate::session::Session::hold`].
///
/// Passed to [`crate::session::Session::resume`] to restore the saved basis, factorization, and
/// pricing weights. Resuming requires the engine's trail to stand at the hold's exact mark;
/// [`crate::session::Session::resume`] fails with [`Error::Stale`] if the slot was
/// overwritten or cleared (by a newer hold, [`crate::session::Session::renew`], or a row-set
/// change) or if the trail is not currently at the hold's mark.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hold {
    mark: trail::Mark,
    sequence: Sequence,
}

impl Hold {
    pub(crate) fn new(mark: trail::Mark, sequence: Sequence) -> Hold {
        Hold { mark, sequence }
    }

    pub(crate) fn mark(self) -> trail::Mark {
        self.mark
    }

    pub(crate) fn sequence(self) -> Sequence {
        self.sequence
    }
}

/// Errors returned by [`crate::session::Session::resume`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The slot was overwritten or cleared (by a newer hold, renewal, or row-set change), or the
    /// trail is not currently at the hold's mark.
    #[error("the hold was overwritten, or the trail has moved since it was taken")]
    Stale,
    /// The hold receipt was created by a different [`crate::session::Session`].
    #[error("the hold was taken by another engine")]
    Foreign,
    /// An internal engine invariant failed while restoring the held state.
    #[error(transparent)]
    Invariant(#[from] session::InvariantError),
}

// The iterate and the factored basis with its weights, as they stood at a hold.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Saved {
    state: state::HeldState,
    basis: shared_basis::HeldBasis,
    dual: dual::HeldDual,
    primal: Option<primal::HeldPrimal>,
    settings: policy::SimplexPolicy,
    last_engine: session::ActiveEngine,
    optimum: shared_basis::Optimum,
}

impl Saved {
    fn capture(
        settings: policy::SimplexPolicy,
        state: &state::State,
        basis: &shared_basis::Basis,
        engines: &engine::EngineBank,
        (last_engine, optimum): (session::ActiveEngine, shared_basis::Optimum),
    ) -> Saved {
        Saved {
            state: state.capture_hold(),
            basis: basis.capture_hold(),
            dual: engines.dual().capture_hold(),
            primal: engines.capture_primal_hold(),
            settings,
            last_engine,
            optimum,
        }
    }

    fn overwrite_from(
        &mut self,
        settings: policy::SimplexPolicy,
        state: &state::State,
        basis: &shared_basis::Basis,
        engines: &engine::EngineBank,
        (last_engine, optimum): (session::ActiveEngine, shared_basis::Optimum),
    ) {
        state.overwrite_hold(&mut self.state);
        basis.overwrite_hold(&mut self.basis);
        engines.dual().overwrite_hold(&mut self.dual);
        engines.overwrite_primal_hold(&mut self.primal);
        self.settings = settings;
        self.last_engine = last_engine;
        self.optimum = optimum;
    }

    pub(crate) fn state(&self) -> &state::HeldState {
        &self.state
    }

    pub(crate) fn basis(&self) -> &shared_basis::HeldBasis {
        &self.basis
    }

    pub(crate) fn dual(&self) -> &dual::HeldDual {
        &self.dual
    }

    pub(crate) fn primal(&self) -> Option<&primal::HeldPrimal> {
        self.primal.as_ref()
    }

    pub(crate) fn settings(&self) -> policy::SimplexPolicy {
        self.settings
    }

    pub(crate) fn last_engine(&self) -> session::ActiveEngine {
        self.last_engine
    }

    pub(crate) fn optimum(&self) -> shared_basis::Optimum {
        self.optimum
    }
}

// Counts the fillings of a hot-start slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sequence(u64);

impl Sequence {
    pub(crate) const NONE: Sequence = Sequence(0);

    pub(crate) fn following(self) -> Sequence {
        Sequence(self.0.saturating_add(1))
    }
}

// One hot start per engine. Resuming needs the trail exactly where it stood at the hold, which
// also fixes the boxes and the objective, so the saved basis is the one that fits them.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Slot {
    sequence: Sequence,
    saved: Option<Box<Saved>>,
}

impl Slot {
    pub(crate) fn new() -> Slot {
        Slot {
            sequence: Sequence::NONE,
            saved: None,
        }
    }

    pub(crate) fn hold(
        &mut self,
        mark: trail::Mark,
        settings: policy::SimplexPolicy,
        state: &state::State,
        basis: &shared_basis::Basis,
        engines: &engine::EngineBank,
        (last_engine, optimum): (session::ActiveEngine, shared_basis::Optimum),
    ) -> Hold {
        self.sequence = self.sequence.following();
        match &mut self.saved {
            Some(saved) => {
                saved.overwrite_from(settings, state, basis, engines, (last_engine, optimum))
            }
            slot @ None => {
                *slot = Some(Box::new(Saved::capture(
                    settings,
                    state,
                    basis,
                    engines,
                    (last_engine, optimum),
                )));
            }
        }

        Hold::new(mark, self.sequence)
    }

    // Once the model grows, no saved basis fits it.
    pub(crate) fn forget(&mut self) {
        self.sequence = self.sequence.following();
        self.saved = None;
    }

    pub(crate) fn resume(&self, hold: Hold, trail: &trail::Trail) -> Result<&Saved, Error> {
        if !trail.owns(hold.mark()) {
            return Err(Error::Foreign);
        }

        self.saved
            .as_deref()
            .filter(|_| hold.sequence() == self.sequence && trail.at(hold.mark()))
            .ok_or(Error::Stale)
    }
}
