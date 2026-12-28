//! Structured crate-level error enum for `milp-format`.
//!
//! All parsing, serialization, I/O, and certificate checking routines return [`Error`].
//! Large upstream error payloads are boxed so `Result<T, Error>` stays compact.

#[cfg(any(feature = "mps", feature = "vipr"))]
use milp_core::{proof, scale};

/// Errors produced by `milp-format` codecs and certificate verification.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Syntax or structural error while parsing a document.
    #[error("{format} parse error on line {line}: {reason}")]
    Parse {
        /// Format label (`"mps"`, `"sol"`, or `"vipr"`).
        format: &'static str,
        /// One-based line number where the error occurred.
        line: usize,
        /// Static description of the violated rule.
        reason: &'static str,
    },
    /// Input ended before the required section or terminator.
    #[error("{format} unexpected end of input; expected {expected}")]
    UnexpectedEof {
        /// Format label (`"mps"`, `"sol"`, or `"vipr"`).
        format: &'static str,
        /// Static label of the missing section or token.
        expected: &'static str,
    },
    /// Two items in the same namespace declared the same symbol name.
    #[error("duplicate {kind} name `{name}` on line {line}")]
    DuplicateName {
        /// Namespace label (`"row"`, `"column"`, `"objective"`, `"bound"`, `"rhs"`, or `"range"`).
        kind: &'static str,
        /// Repeated symbolic name.
        name: String,
        /// One-based line number of the duplicate declaration.
        line: usize,
    },
    /// A reference named a symbol that was never declared.
    #[error("unknown {kind} name `{name}` on line {line}")]
    UnknownName {
        /// Namespace label (`"row"`, `"column"`, or `"objective"`).
        kind: &'static str,
        /// Missing symbolic name.
        name: String,
        /// One-based line number of the reference.
        line: usize,
    },
    /// A numeric token could not be parsed as an exact value.
    #[error("invalid {format} number on line {line}: {reason}")]
    InvalidNumber {
        /// Format label (`"mps"`, `"sol"`, or `"vipr"`).
        format: &'static str,
        /// One-based line number of the token.
        line: usize,
        /// Static reason parsing failed.
        reason: &'static str,
    },
    /// Raw or decompressed input exceeded the configured byte limit.
    #[error("{format} input exceeded maximum allowed size of {limit} bytes")]
    InputTooLarge {
        /// Format label (`"mps"`, `"sol"`, or `"vipr"`).
        format: &'static str,
        /// Configured byte cap.
        limit: usize,
    },
    /// Table length or index exceeded `u32` addressing limits.
    #[error("capacity exceeded for {kind}: {count} > {max}")]
    CapacityExceeded {
        /// Table or section role.
        kind: &'static str,
        /// Observed count.
        count: usize,
        /// Maximum supported `u32` limit.
        max: u32,
    },
    /// Input or model uses a feature not supported by this codec.
    #[error("unsupported {format} feature `{feature}`")]
    Unsupported {
        /// Format label (`"mps"`, `"sol"`, or `"vipr"`).
        format: &'static str,
        /// Static name of the unsupported feature.
        feature: &'static str,
        /// Optional one-based line number on read paths; `None` on write paths.
        line: Option<usize>,
    },
    /// Underlying reader, writer, or filesystem error.
    #[error("I/O error during {context}: {source}")]
    Io {
        /// Static label describing the failing operation.
        context: &'static str,
        /// Underlying OS or stream error.
        #[source]
        source: std::io::Error,
    },
    /// Model validation or exact scaling failure.
    #[cfg(any(feature = "mps", feature = "vipr"))]
    #[cfg_attr(docsrs, doc(cfg(any(feature = "mps", feature = "vipr"))))]
    #[error(transparent)]
    Scale(Box<scale::Error>),
    /// Proof structure or verification failure.
    #[cfg(any(feature = "mps", feature = "vipr"))]
    #[cfg_attr(docsrs, doc(cfg(any(feature = "mps", feature = "vipr"))))]
    #[error(transparent)]
    Proof(Box<proof::Error>),
    /// Impossible internal invariant violation.
    #[error(transparent)]
    Invariant(#[from] milp_core::InvariantError),
}

#[cfg(any(feature = "mps", feature = "vipr"))]
impl From<scale::Error> for Error {
    fn from(err: scale::Error) -> Error {
        Error::Scale(Box::new(err))
    }
}

#[cfg(any(feature = "mps", feature = "vipr"))]
impl From<proof::Error> for Error {
    fn from(err: proof::Error) -> Error {
        Error::Proof(Box::new(err))
    }
}
