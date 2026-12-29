//! Internal invariant errors and subsystem fault attribution.
//!
//! [`Error`] is the single canonical internal-invariant error across the workspace.
//! It is `Copy`, compact, carries an [`Origin`] subsystem tag and a static diagnostic
//! message, and emits a structured `tracing::error!` event only when the opt-in
//! `tracing` feature is enabled.

use std::fmt;

/// Subsystem that detected an internal invariant violation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Origin {
    /// Exact arithmetic kernel or rational conversion.
    Exact,
    /// Shared core IR, index tables, or deterministic clock.
    Core,
    /// LP simplex basis, pivot, or pricing engine.
    Simplex,
    /// Problem or certificate format parsing and emission.
    Format,
    /// Compiled model validation or coordinate mapping.
    Model,
    /// Branch-and-bound search, presolve, cuts, or heuristics.
    Search,
    /// Proof certificate generation or independent verification.
    Cert,
}

impl Origin {
    /// Returns the stable lowercase label for this subsystem.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Origin::Exact => "exact",
            Origin::Core => "core",
            Origin::Simplex => "simplex",
            Origin::Format => "format",
            Origin::Model => "model",
            Origin::Search => "search",
            Origin::Cert => "cert",
        }
    }
}

impl fmt::Display for Origin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Compact, `Copy` internal invariant error carrying its [`Origin`] and static message.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("internal invariant broken ({origin}): {message}")]
pub struct Error {
    origin: Origin,
    message: &'static str,
}

impl Error {
    /// Constructs an internal invariant error attributed to `origin`.
    ///
    /// When the `tracing` feature is enabled, this emits a `tracing::error!` event
    /// recording both `origin` and `message`.
    #[must_use]
    pub fn new(origin: Origin, message: &'static str) -> Error {
        #[cfg(feature = "tracing")]
        tracing::error!(
            origin = origin.as_str(),
            message,
            "internal invariant broken"
        );
        Error { origin, message }
    }

    /// Returns the subsystem that originated this fault.
    #[must_use]
    pub const fn origin(self) -> Origin {
        self.origin
    }

    /// Returns the static diagnostic message describing the broken invariant.
    #[must_use]
    pub const fn message(self) -> &'static str {
        self.message
    }
}
