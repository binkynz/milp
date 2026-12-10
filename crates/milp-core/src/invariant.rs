//! Internal invariant errors and subsystem fault attribution.

/// Compact two-word internal invariant fault carrying its static detection site and [`Origin`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("internal invariant broken at {at}")]
pub struct Error {
    at: &'static &'static str,
    origin: Origin,
}

impl Error {
    /// Logs and constructs a search-originated invariant error at static site `at`.
    pub fn new(at: &'static &'static str) -> Error {
        tracing::error!(at = *at, "internal invariant broken");
        Error {
            at,
            origin: Origin::Search,
        }
    }

    /// Logs and constructs an LP-engine-originated invariant error at static site `at`.
    pub fn engine(at: &'static &'static str) -> Error {
        tracing::error!(at = *at, "engine internal invariant broken");
        Error {
            at,
            origin: Origin::Engine,
        }
    }

    /// Returns the static site label where the invariant failure was detected.
    pub fn at(&self) -> &'static str {
        self.at
    }

    /// Returns which subsystem originated this fault.
    pub fn origin(&self) -> Origin {
        self.origin
    }
}

/// Which subsystem originated an [`Error`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Origin {
    /// Fault in solver bookkeeping or misuse of an engine API.
    Search,
    /// Internal invariant fault inside the exact LP engine.
    Engine,
}

#[cfg(test)]
mod tests {
    use crate::invariant;

    #[test]
    fn an_error_is_two_words_and_its_results_no_wider() {
        #[expect(dead_code, reason = "only its size is read")]
        enum Beside {
            Overflow,
            Invariant(invariant::Error),
        }
        let words = 2 * size_of::<usize>();

        assert_eq!(size_of::<invariant::Error>(), words);
        assert_eq!(size_of::<Result<(), invariant::Error>>(), words);
        assert_eq!(size_of::<Beside>(), words);
        assert_eq!(size_of::<Result<(), Beside>>(), words);
    }

    #[test]
    fn an_error_reads_back_where_it_broke() {
        let error = invariant::Error::new(&"test::site");
        assert_eq!(error.at(), "test::site");
        assert_eq!(error.origin(), invariant::Origin::Search);
        assert_eq!(error.to_string(), "internal invariant broken at test::site");

        let engine_err = invariant::Error::engine(&"engine::site");
        assert_eq!(engine_err.origin(), invariant::Origin::Engine);
    }
}
