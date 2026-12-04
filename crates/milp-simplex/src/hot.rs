//! Single-slot hot-start holds and resume errors.

use crate::{dual, hot, invariant, state, trail};

/// Receipt for the single hot-start slot saved by [`crate::engine::Engine::hold`].
///
/// Passed to [`crate::engine::Engine::resume`] to restore the saved basis, factorization, and
/// pricing weights. Resuming requires the engine's trail to stand at the hold's exact mark;
/// [`crate::engine::Engine::resume`] fails with [`Error::Stale`] if the slot was
/// overwritten or cleared (by a newer hold, [`crate::engine::Engine::renew`], or a row-set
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

/// Errors returned by [`crate::engine::Engine::resume`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The slot was overwritten or cleared (by a newer hold, renewal, or row-set change), or the
    /// trail is not currently at the hold's mark.
    #[error("the hold was overwritten, or the trail has moved since it was taken")]
    Stale,
    /// The hold receipt was created by a different [`crate::engine::Engine`].
    #[error("the hold was taken by another engine")]
    Foreign,
    /// An internal engine invariant failed while restoring the held state.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

// The iterate and the factored basis with its weights, as they stood at a hold.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Saved {
    state: state::State,
    dual: dual::Dual,
}

impl Saved {
    pub(crate) fn new(state: state::State, dual: dual::Dual) -> Saved {
        Saved { state, dual }
    }

    pub(crate) fn state(&self) -> &state::State {
        &self.state
    }

    pub(crate) fn dual(&self) -> &dual::Dual {
        &self.dual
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
    saved: Option<Saved>,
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
        state: &state::State,
        dual: &dual::Dual,
    ) -> hot::Hold {
        self.sequence = self.sequence.following();
        self.saved = Some(Saved::new(state.clone(), dual.clone()));

        hot::Hold::new(mark, self.sequence)
    }

    // Once the model grows, no saved basis fits it.
    pub(crate) fn forget(&mut self) {
        self.sequence = self.sequence.following();
        self.saved = None;
    }

    pub(crate) fn resume(
        &self,
        hold: hot::Hold,
        trail: &trail::Trail,
    ) -> Result<&Saved, hot::Error> {
        if !trail.owns(hold.mark()) {
            return Err(hot::Error::Foreign);
        }

        self.saved
            .as_ref()
            .filter(|_| hold.sequence() == self.sequence && trail.at(hold.mark()))
            .ok_or(hot::Error::Stale)
    }
}
