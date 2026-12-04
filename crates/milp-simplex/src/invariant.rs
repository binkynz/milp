//! Internal engine invariant failure reporting.

/// Indicates that an internal engine invariant was violated.
///
/// Numerical trouble is never reported as an invariant error (it surfaces as
/// [`crate::outcome::Outcome::Unsolved`]). After an operation fails with an invariant error,
/// the engine's iterate is unspecified; call [`crate::engine::Engine::renew`] to restore a
/// sound state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("internal invariant broken at {at}")]
pub struct Error {
    pub(crate) at: &'static str,
}

impl Error {
    /// Returns the static location label where the violated invariant was detected.
    pub fn at(&self) -> &'static str {
        self.at
    }
}
