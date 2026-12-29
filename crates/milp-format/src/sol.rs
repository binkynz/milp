//! Exact solution (`.sol`) reader and writer.
//!
//! [`Solution`] encodes status-dependent payloads as an algebraic enum so
//! [`Solution::Infeasible`] and [`Solution::Unbounded`] cannot carry spurious
//! objectives or variable assignments. Assignments are stored in a
//! [`BTreeMap`] for duplicate-free deterministic ordering.
//!
//! # Format
//!
//! ```text
//! OPTIMAL
//! OBJECTIVE 7/2
//! x 3
//! y 1/2
//! ```
//!
//! The first line is `OPTIMAL`, `FEASIBLE`, `INFEASIBLE`, `UNBOUNDED`, or `UNKNOWN`. An
//! `OBJECTIVE` line follows, which only `OPTIMAL` requires, and then one line per variable; an
//! `OBJECTIVE` line after a variable is an error.
//! `INFEASIBLE` and `UNBOUNDED` stand alone. Values are read as integers, fractions, or decimal
//! literals and written as integers or reduced fractions. Blank lines are skipped. `OBJECTIVE` is
//! reserved and cannot name a variable.

use std::collections::BTreeMap;
use std::io::{BufRead, Cursor, Write};
#[cfg(feature = "fs")]
use std::{fs::File, io::BufReader, path::Path};

use milp_core::InvariantError;
use milp_core::invariant::Origin;
use milp_exact::decimal::{self, Decimal};
use milp_exact::rational::{self, Rational};

use crate::error::{Error, Format, ParseReason, SymbolKind};
use crate::limit::ByteBudget;
pub use crate::limit::ReadOptions;

/// Exact solution record parsed from or emitted to `.sol` text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Solution {
    /// Proven optimal solution with exact objective and variable assignments.
    Optimal {
        /// Exact objective value.
        objective: Rational,
        /// Exact primal values keyed by symbolic column name.
        values: BTreeMap<String, Rational>,
    },
    /// Primal feasible solution without an optimality proof.
    Feasible {
        /// Exact objective value when recorded.
        objective: Option<Rational>,
        /// Exact primal values keyed by symbolic column name.
        values: BTreeMap<String, Rational>,
    },
    /// Model was reported infeasible.
    Infeasible,
    /// Model was reported unbounded.
    Unbounded,
    /// Solve terminated without a proven optimal, infeasible, or unbounded status.
    Unknown {
        /// Exact objective value when recorded.
        objective: Option<Rational>,
        /// Exact primal values keyed by symbolic column name.
        values: BTreeMap<String, Rational>,
    },
}

/// Keyword of the objective line.
const OBJECTIVE: &str = "OBJECTIVE";

/// First line of a document.
#[derive(Clone, Copy)]
enum Status {
    Optimal,
    Feasible,
    Infeasible,
    Unbounded,
    Unknown,
}

impl Status {
    fn parse(text: &str, line: usize) -> Result<Status, Error> {
        match text {
            "OPTIMAL" => Ok(Status::Optimal),
            "FEASIBLE" => Ok(Status::Feasible),
            "INFEASIBLE" => Ok(Status::Infeasible),
            "UNBOUNDED" => Ok(Status::Unbounded),
            "UNKNOWN" => Ok(Status::Unknown),
            _ => Err(Error::Parse {
                format: Format::Sol,
                line,
                reason: ParseReason::UnknownStatus,
            }),
        }
    }
}

impl Solution {
    /// Parses an integer, fraction, or decimal literal without rounding.
    fn parse_value(text: &str, line: usize) -> Result<Rational, Error> {
        let reason = match text.parse::<Rational>() {
            Ok(value) => return Ok(value),
            Err(rational::Error::ZeroDenominator) => ParseReason::ZeroDenominator,
            Err(
                rational::Error::DivisionByZero
                | rational::Error::NotFinite
                | rational::Error::InvalidLiteral
                | rational::Error::NonPositive
                | _,
            ) => match text.parse::<Decimal>() {
                Ok(value) => return Ok(value.to_rational()),
                Err(decimal::Error::ScaleOutOfRange) => ParseReason::ScaleOutOfRange,
                Err(decimal::Error::InvalidLiteral | _) => ParseReason::InvalidNumberLiteral,
            },
        };
        Err(Error::InvalidNumber {
            format: Format::Sol,
            line,
            reason,
        })
    }
}

/// Reads an exact [`Solution`] from a buffered `.sol` stream.
///
/// Enforces [`ReadOptions::max_bytes`] incrementally while scanning lines so
/// oversized inputs (including newline-free streams) fail without unbounded allocation.
///
/// # Errors
///
/// Returns [`Error`] on syntax errors, duplicate names, invalid numbers,
/// input size violations, or I/O failures.
pub fn read<R: BufRead>(mut reader: R, options: ReadOptions) -> Result<Solution, Error> {
    let mut budget = ByteBudget::new(options.max_bytes);
    let mut line_buf = Vec::new();
    let mut line = 0_usize;
    let mut status = None;
    let mut objective = None;
    let mut values = BTreeMap::new();
    loop {
        line_buf.clear();
        let bytes = budget.read_line(&mut reader, &mut line_buf, Format::Sol, "solution read")?;
        if bytes == 0 {
            break;
        }
        line = line.saturating_add(1);
        let raw = std::str::from_utf8(&line_buf).map_err(|_| Error::Parse {
            format: Format::Sol,
            line,
            reason: ParseReason::InvalidUtf8,
        })?;
        let text = raw.trim_end_matches(['\r', '\n']);
        if text.trim().is_empty() {
            continue;
        }
        let Some(status) = status else {
            status = Some(Status::parse(text.trim(), line)?);
            continue;
        };
        if matches!(status, Status::Infeasible | Status::Unbounded) {
            return Err(Error::Parse {
                format: Format::Sol,
                line,
                reason: ParseReason::ValuesOnTerminalStatus,
            });
        }
        let mut tokens = text.split_whitespace();
        let (Some(name), Some(value), None) = (tokens.next(), tokens.next(), tokens.next()) else {
            return Err(Error::Parse {
                format: Format::Sol,
                line,
                reason: ParseReason::InvalidSolutionRecord,
            });
        };
        if name == OBJECTIVE && !values.is_empty() {
            return Err(Error::Parse {
                format: Format::Sol,
                line,
                reason: ParseReason::ObjectiveAfterVariable,
            });
        }
        let value = Solution::parse_value(value, line)?;
        let (kind, previous) = if name == OBJECTIVE {
            (SymbolKind::Objective, objective.replace(value))
        } else {
            (SymbolKind::Column, values.insert(name.to_owned(), value))
        };
        if previous.is_some() {
            return Err(Error::DuplicateName {
                kind,
                name: name.to_owned(),
                line,
            });
        }
    }
    let missing = |expected| Error::UnexpectedEof {
        format: Format::Sol,
        expected,
    };
    Ok(match status.ok_or_else(|| missing("status line"))? {
        Status::Optimal => Solution::Optimal {
            objective: objective.ok_or_else(|| missing("OBJECTIVE line"))?,
            values,
        },
        Status::Feasible => Solution::Feasible { objective, values },
        Status::Infeasible => Solution::Infeasible,
        Status::Unbounded => Solution::Unbounded,
        Status::Unknown => Solution::Unknown { objective, values },
    })
}

/// Reads an exact [`Solution`] from an in-memory `.sol` string.
///
/// # Errors
///
/// Returns [`Error`] for the same conditions as [`read`].
pub fn read_str(text: &str, options: ReadOptions) -> Result<Solution, Error> {
    read(Cursor::new(text.as_bytes()), options)
}

/// Writes an exact [`Solution`] in deterministic `.sol` text format.
///
/// # Errors
///
/// Returns [`Error::Io`] on write failure or [`Error::Unsupported`] when a variable name is
/// empty, reserved, or contains whitespace or control characters.
pub fn write<W: Write>(solution: &Solution, mut writer: W) -> Result<(), Error> {
    let (status, objective, values) = match solution {
        Solution::Optimal { objective, values } => ("OPTIMAL", Some(objective), Some(values)),
        Solution::Feasible { objective, values } => ("FEASIBLE", objective.as_ref(), Some(values)),
        Solution::Infeasible => ("INFEASIBLE", None, None),
        Solution::Unbounded => ("UNBOUNDED", None, None),
        Solution::Unknown { objective, values } => ("UNKNOWN", objective.as_ref(), Some(values)),
    };
    let values = || values.into_iter().flatten();
    if values().any(|(name, _)| {
        name.is_empty()
            || name == OBJECTIVE
            || name.contains(|c: char| c.is_whitespace() || c.is_control())
    }) {
        return Err(Error::Unsupported {
            format: Format::Sol,
            feature: "empty or reserved names or names with whitespace or controls",
            line: None,
        });
    }
    let objective = objective.map(|value| (OBJECTIVE, value));
    let assignments = values().map(|(name, value)| (name.as_str(), value));
    writeln!(writer, "{status}")
        .and_then(|()| {
            objective
                .into_iter()
                .chain(assignments)
                .try_for_each(|(name, value)| writeln!(writer, "{name} {value}"))
        })
        .and_then(|()| writer.flush())
        .map_err(|source| Error::Io {
            context: "solution write",
            source,
        })
}

/// Serializes an exact [`Solution`] into a `.sol` [`String`].
///
/// # Errors
///
/// Returns [`Error`] for the same conditions as [`write()`].
pub fn write_string(solution: &Solution) -> Result<String, Error> {
    let mut bytes = Vec::new();
    write(solution, &mut bytes)?;
    String::from_utf8(bytes).map_err(|_| {
        InvariantError::new(Origin::Format, "solution writer emitted non-UTF-8 output").into()
    })
}

/// Reads an exact [`Solution`] from a filesystem path.
///
/// # Errors
///
/// Returns [`Error`] on filesystem, size-limit, or parse failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn read_path(path: &Path, options: ReadOptions) -> Result<Solution, Error> {
    let file = File::open(path).map_err(|source| Error::Io {
        context: "solution file read",
        source,
    })?;
    read(BufReader::new(file), options)
}

/// Writes an exact [`Solution`] to a filesystem path.
///
/// # Errors
///
/// Returns [`Error`] on filesystem write failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn write_path(solution: &Solution, path: &Path) -> Result<(), Error> {
    let text = write_string(solution)?;
    std::fs::write(path, text).map_err(|source| Error::Io {
        context: "solution file write",
        source,
    })
}
