//! Internal engine invariant failure reporting.

/// Indicates that an internal engine invariant was violated.
///
/// Numerical trouble is never reported as an invariant error (it surfaces as
/// [`crate::outcome::Outcome::Unsolved`]). After an operation fails with an invariant error,
/// the engine's iterate is unspecified; call [`crate::engine::Engine::renew`] to restore a
/// sound state.
#[non_exhaustive]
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

#[cfg(test)]
mod tests {
    use crate::invariant;

    #[test]
    fn invariant_error_reports_static_site_and_size() {
        let err = invariant::Error {
            at: "simplex::test::site",
        };

        assert_eq!(err.at(), "simplex::test::site");
        assert_eq!(
            err.to_string(),
            "internal invariant broken at simplex::test::site"
        );
        assert_eq!(size_of::<invariant::Error>(), 2 * size_of::<usize>());
    }
}
