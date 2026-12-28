//! Structured crate-level error enum for `milp-format`.
//!
//! All parsing, serialization, I/O, and certificate checking routines return [`Error`].
//! Large upstream error payloads are boxed so `Result<T, Error>` stays compact.

use std::fmt;

#[cfg(any(feature = "mps", feature = "vipr"))]
use milp_core::{proof, scale};

/// Serialization format handled by `milp-format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Format {
    /// MPS problem format.
    Mps,
    /// Exact solution (`.sol`) format.
    Sol,
    /// VIPR 1.0 proof certificate format.
    Vipr,
}

impl Format {
    /// Returns the stable lowercase label for this format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Format::Mps => "mps",
            Format::Sol => "sol",
            Format::Vipr => "vipr",
        }
    }
}

impl fmt::Display for Format {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Namespace or table kind for named symbols and capacity limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SymbolKind {
    /// Constraint row.
    Row,
    /// Decision column.
    Column,
    /// Objective row or entry.
    Objective,
    /// Variable bound declaration.
    Bound,
    /// Right-hand side entry.
    Rhs,
    /// Row range entry.
    Range,
    /// Proof variable declaration.
    Variable,
    /// Proof axiom entry.
    Axiom,
    /// Proof fact entry (axiom or derived).
    Fact,
}

impl SymbolKind {
    /// Returns the stable lowercase label for this symbol kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            SymbolKind::Row => "row",
            SymbolKind::Column => "column",
            SymbolKind::Objective => "objective",
            SymbolKind::Bound => "bound",
            SymbolKind::Rhs => "rhs",
            SymbolKind::Range => "range",
            SymbolKind::Variable => "variable",
            SymbolKind::Axiom => "axiom",
            SymbolKind::Fact => "fact",
        }
    }
}

impl fmt::Display for SymbolKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Closed set of syntactic, semantic, and numeric parsing failure reasons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ParseReason {
    /// Input contained an invalid UTF-8 byte sequence.
    InvalidUtf8,
    /// Lower bound exceeded upper bound.
    InvertedBounds,
    /// Token was not a valid decimal literal.
    InvalidDecimal,
    /// Decimal exponent exceeded the supported range.
    ScaleOutOfRange,
    /// Rational literal had a zero denominator.
    ZeroDenominator,
    /// Token was not a valid rational literal.
    InvalidRational,
    /// Token was not a valid integer, fraction, or decimal literal.
    InvalidNumberLiteral,
    /// Token was not a non-negative integer.
    ExpectedNonNegativeInt,
    /// Integer literal overflowed the target range.
    IntegerOutOfRange,
    /// Derivation lifetime was not a valid integer.
    InvalidLifetime,
    /// Derivation lifetime was less than `-1`.
    LifetimeOutOfRange,
    /// Goal endpoint used infinity with the wrong sign.
    InvalidGoalEndpoint,
    /// Unrecognized MPS bound record type.
    UnknownBoundType,
    /// MPS bound type requires a numeric value that was omitted.
    MissingBoundValue,
    /// MPS `ROWS` record lacked a valid type and name.
    InvalidRowRecord,
    /// MPS `COLUMNS` record lacked a name and one or two row/value pairs.
    InvalidColumnRecord,
    /// MPS `RHS` or `RANGES` record lacked one or two row/value pairs.
    InvalidVectorRecord,
    /// MPS `BOUNDS` record had an invalid field count.
    InvalidBoundRecord,
    /// MPS record had more fields than allowed.
    TooManyFields,
    /// Fixed-column MPS record contained non-ASCII bytes or tabs.
    NonAsciiOrTabInFixed,
    /// Fixed-column MPS record had text outside defined column spans.
    TextOutsideFixedFields,
    /// Unrecognized MPS section header keyword.
    UnknownSection,
    /// MPS section appeared more than once.
    RepeatedSection,
    /// MPS section appeared before the `ROWS` or `COLUMNS` section it requires.
    OutOfOrderSection,
    /// MPS section header carried unexpected trailing text.
    UnexpectedSectionText,
    /// MPS data record appeared outside any active section.
    DataOutsideSection,
    /// Unrecognized MPS objective sense value.
    UnknownObjSense,
    /// MPS objective sense was declared more than once.
    RepeatedObjSense,
    /// MPS objective name was declared more than once.
    RepeatedObjName,
    /// Unrecognized MPS row type character.
    UnknownRowType,
    /// MPS `INTORG` marker appeared inside an open integer block.
    NestedIntOrg,
    /// MPS `INTEND` marker appeared outside an integer block.
    UnmatchedIntEnd,
    /// MPS `INTORG` marker was never closed by `INTEND`.
    UnclosedIntOrg,
    /// Unrecognized MPS marker keyword.
    UnknownMarker,
    /// Unrecognized `.sol` status header.
    UnknownStatus,
    /// An `INFEASIBLE` or `UNBOUNDED` solution included values.
    ValuesOnTerminalStatus,
    /// `.sol` record did not contain exactly a name and a value.
    InvalidSolutionRecord,
    /// `.sol` `OBJECTIVE` entry appeared after variable assignments.
    ObjectiveAfterVariable,
    /// Unexpected trailing tokens after the VIPR `DER` section.
    TrailingContent,
    /// VIPR section keyword did not match the expected section.
    UnexpectedSectionKeyword,
    /// VIPR stream did not start with `VER`.
    ExpectedVerHeader,
    /// VIPR `INT` count exceeded `VAR` count.
    IntCountExceedsVars,
    /// VIPR `INT` section listed a variable index more than once.
    DuplicateIntIndex,
    /// VIPR `OBJ` sense was neither `min` nor `max`.
    InvalidObjSense,
    /// VIPR bound count exceeded constraint count.
    BoundCountExceedsConstraints,
    /// VIPR `RTP` goal mode was neither `infeas` nor `range`.
    InvalidGoalMode,
    /// VIPR stream expected either `SOL` or `DER`.
    ExpectedSolOrDer,
    /// VIPR `SOL` entry listed a variable index more than once.
    DuplicateSolIndex,
    /// VIPR constraint sense was not `L`, `E`, or `G`.
    InvalidConstraintSense,
    /// VIPR derivation reason lacked an opening `{`.
    ExpectedOpenBrace,
    /// VIPR derivation reason lacked a closing `}`.
    ExpectedCloseBrace,
    /// Unrecognized VIPR derivation reason keyword.
    UnknownDerivationReason,
    /// VIPR variable index was out of range.
    VarIndexOutOfRange,
}

impl ParseReason {
    /// Returns the human-readable diagnostic message for this reason.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            ParseReason::InvalidUtf8 => "invalid UTF-8 byte sequence",
            ParseReason::InvertedBounds => "the lower bound exceeds the upper bound",
            ParseReason::InvalidDecimal => "not a decimal number",
            ParseReason::ScaleOutOfRange => "the decimal exponent is out of range",
            ParseReason::ZeroDenominator => "the denominator is zero",
            ParseReason::InvalidRational => "invalid rational literal",
            ParseReason::InvalidNumberLiteral => {
                "expected an integer, a fraction, or a decimal number"
            }
            ParseReason::ExpectedNonNegativeInt => "expected non-negative integer",
            ParseReason::IntegerOutOfRange => "integer out of range",
            ParseReason::InvalidLifetime => "expected integer lifetime",
            ParseReason::LifetimeOutOfRange => "lifetime must be at least -1",
            ParseReason::InvalidGoalEndpoint => "goal endpoint infinity has the wrong sign",
            ParseReason::UnknownBoundType => "unknown bound type",
            ParseReason::MissingBoundValue => "the bound type needs a value",
            ParseReason::InvalidRowRecord => "a row record needs a type and a name",
            ParseReason::InvalidColumnRecord => {
                "a column record needs a name and one or two row and value pairs"
            }
            ParseReason::InvalidVectorRecord => "a record needs one or two row and value pairs",
            ParseReason::InvalidBoundRecord => "wrong number of fields in a bound record",
            ParseReason::TooManyFields => "too many fields in a record",
            ParseReason::NonAsciiOrTabInFixed => "a fixed-column record must be ASCII without tabs",
            ParseReason::TextOutsideFixedFields => {
                "text outside the fields of a fixed-column record"
            }
            ParseReason::UnknownSection => "unknown section",
            ParseReason::RepeatedSection => "repeated section",
            ParseReason::OutOfOrderSection => "section before the ROWS or COLUMNS it depends on",
            ParseReason::UnexpectedSectionText => "unexpected text after a section keyword",
            ParseReason::DataOutsideSection => "data record outside a section",
            ParseReason::UnknownObjSense => "unknown objective sense",
            ParseReason::RepeatedObjSense => "repeated objective sense",
            ParseReason::RepeatedObjName => "repeated objective name",
            ParseReason::UnknownRowType => "unknown row type",
            ParseReason::NestedIntOrg => "INTORG inside an integer block",
            ParseReason::UnmatchedIntEnd => "INTEND outside an integer block",
            ParseReason::UnclosedIntOrg => "INTORG without INTEND",
            ParseReason::UnknownMarker => "unknown marker",
            ParseReason::UnknownStatus => "unknown status",
            ParseReason::ValuesOnTerminalStatus => {
                "an infeasible or unbounded solution carries no values"
            }
            ParseReason::InvalidSolutionRecord => "expected a name and a value",
            ParseReason::ObjectiveAfterVariable => "the objective must precede the variables",
            ParseReason::TrailingContent => "unexpected trailing content after DER section",
            ParseReason::UnexpectedSectionKeyword => "unexpected section keyword",
            ParseReason::ExpectedVerHeader => "expected VER header",
            ParseReason::IntCountExceedsVars => "integral variable count exceeds variable count",
            ParseReason::DuplicateIntIndex => "duplicate variable index in INT",
            ParseReason::InvalidObjSense => "expected 'min' or 'max' for OBJ sense",
            ParseReason::BoundCountExceedsConstraints => "bound count exceeds constraint count",
            ParseReason::InvalidGoalMode => "expected 'infeas' or 'range' after RTP",
            ParseReason::ExpectedSolOrDer => "expected SOL or DER section",
            ParseReason::DuplicateSolIndex => "duplicate variable index in SOL",
            ParseReason::InvalidConstraintSense => "expected 'L', 'E', or 'G' constraint sense",
            ParseReason::ExpectedOpenBrace => "expected '{' to start derivation reason",
            ParseReason::ExpectedCloseBrace => "expected '}' to end derivation reason",
            ParseReason::UnknownDerivationReason => "unknown derivation reason",
            ParseReason::VarIndexOutOfRange => "variable index out of range",
        }
    }
}

impl fmt::Display for ParseReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Errors produced by `milp-format` codecs and certificate verification.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Syntax or structural error while parsing a document.
    #[error("{format} parse error on line {line}: {reason}")]
    Parse {
        /// Format being parsed.
        format: Format,
        /// One-based line number where the error occurred.
        line: usize,
        /// Structured reason describing the violated rule.
        reason: ParseReason,
    },
    /// Input ended before the required section or terminator.
    #[error("{format} unexpected end of input; expected {expected}")]
    UnexpectedEof {
        /// Format being parsed.
        format: Format,
        /// Static label of the missing section or token.
        expected: &'static str,
    },
    /// Two items in the same namespace declared the same symbol name.
    #[error("duplicate {kind} name `{name}` on line {line}")]
    DuplicateName {
        /// Symbol namespace.
        kind: SymbolKind,
        /// Repeated symbolic name.
        name: String,
        /// One-based line number of the duplicate declaration.
        line: usize,
    },
    /// A reference named a symbol that was never declared.
    #[error("unknown {kind} name `{name}` on line {line}")]
    UnknownName {
        /// Symbol namespace.
        kind: SymbolKind,
        /// Missing symbolic name.
        name: String,
        /// One-based line number of the reference.
        line: usize,
    },
    /// A numeric token could not be parsed as an exact value.
    #[error("invalid {format} number on line {line}: {reason}")]
    InvalidNumber {
        /// Format being parsed.
        format: Format,
        /// One-based line number of the token.
        line: usize,
        /// Structured reason parsing failed.
        reason: ParseReason,
    },
    /// Raw or decompressed input exceeded the configured byte limit.
    #[error("{format} input exceeded maximum allowed size of {limit} bytes")]
    InputTooLarge {
        /// Format being parsed.
        format: Format,
        /// Configured byte cap.
        limit: usize,
    },
    /// Table length or index exceeded `u32` addressing limits.
    #[error("capacity exceeded for {kind}: {count} > {max}")]
    CapacityExceeded {
        /// Table or section role.
        kind: SymbolKind,
        /// Observed count.
        count: usize,
        /// Maximum supported `u32` limit.
        max: u32,
    },
    /// Input or model uses a feature not supported by this codec.
    #[error("unsupported {format} feature `{feature}`")]
    Unsupported {
        /// Format being read or written.
        format: Format,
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
