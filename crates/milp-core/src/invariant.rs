//! Internal invariant errors and engine-versus-search fault attribution.

use milp_simplex::{basis, bound, certificate, cut, engine, hot, objective, row, solve, trail};

/// Compact two-word internal invariant fault carrying its static detection site and [`Origin`].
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

    /// Logs and constructs an invariant error mapped from an LP engine [`Cause`] at site `at`.
    pub fn engine(at: &'static &'static str, cause: &dyn Cause) -> Error {
        tracing::error!(at = *at, engine = %cause, "internal invariant broken");
        Error {
            at,
            origin: cause.origin(),
        }
    }

    /// Returns the static site label where the invariant failure was detected.
    pub fn at(&self) -> &'static str {
        self.at
    }

    /// Returns whether the fault originated in the search layer or in the LP engine.
    pub fn origin(&self) -> Origin {
        self.origin
    }
}

/// Which subsystem originated an [`Error`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Origin {
    /// Fault in solver bookkeeping or misuse of an engine API.
    Search,
    /// Internal invariant fault inside the exact LP engine.
    Engine,
}

/// Trait classifying an LP engine error by its [`Origin`] for [`Error::engine`].
pub trait Cause: std::fmt::Display {
    /// Returns [`Origin::Engine`] for engine-internal faults and [`Origin::Search`] for caller
    /// misuse errors.
    fn origin(&self) -> Origin;
}

impl Cause for milp_simplex::invariant::Error {
    fn origin(&self) -> Origin {
        Origin::Engine
    }
}

impl Cause for solve::Error {
    fn origin(&self) -> Origin {
        match self {
            solve::Error::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

impl Cause for trail::Error {
    fn origin(&self) -> Origin {
        match self {
            trail::Error::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

impl Cause for hot::Error {
    fn origin(&self) -> Origin {
        match self {
            hot::Error::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

impl Cause for basis::Error {
    fn origin(&self) -> Origin {
        match self {
            basis::Error::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

impl Cause for engine::RenewError {
    fn origin(&self) -> Origin {
        match self {
            engine::RenewError::Trail(error) => error.origin(),
            engine::RenewError::Basis(error) => error.origin(),
            engine::RenewError::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

impl Cause for bound::Error {
    fn origin(&self) -> Origin {
        match self {
            bound::Error::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

impl Cause for objective::Error {
    fn origin(&self) -> Origin {
        match self {
            objective::Error::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

impl Cause for row::DeactivationError {
    fn origin(&self) -> Origin {
        match self {
            row::DeactivationError::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

impl Cause for engine::RebuildError {
    fn origin(&self) -> Origin {
        match self {
            engine::RebuildError::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

impl Cause for cut::Error {
    fn origin(&self) -> Origin {
        match self {
            cut::Error::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

impl Cause for cut::BatchError {
    fn origin(&self) -> Origin {
        match self {
            cut::BatchError::Invariant(_) => Origin::Engine,
            cut::BatchError::Refused { error, .. } => error.origin(),
            _ => Origin::Search,
        }
    }
}

impl Cause for certificate::ConfirmationError {
    fn origin(&self) -> Origin {
        match self {
            certificate::ConfirmationError::Invariant(_) => Origin::Engine,
            _ => Origin::Search,
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_simplex::{certificate, hot};

    use crate::invariant::{self, Cause as _};

    #[test]
    fn a_refused_call_is_the_search_own_fault() {
        for error in [hot::Error::Stale, hot::Error::Foreign] {
            assert_eq!(error.origin(), invariant::Origin::Search);
            assert_eq!(
                invariant::Error::engine(&"test::hold", &error).origin(),
                invariant::Origin::Search
            );
        }
        assert_eq!(
            certificate::ConfirmationError::Stale.origin(),
            invariant::Origin::Search
        );
    }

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
    }
}
