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

use milp_exact::decimal::{self, Decimal};
use milp_exact::rational::{self, Rational};

use crate::error::Error;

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
                format: "sol",
                line,
                reason: "unknown status",
            }),
        }
    }
}

/// Parses an integer, fraction, or decimal literal without rounding.
fn parse_value(text: &str, line: usize) -> Result<Rational, Error> {
    let reason = match text.parse::<Rational>() {
        Ok(value) => return Ok(value),
        Err(rational::Error::ZeroDenominator) => "the denominator is zero",
        Err(_) => match text.parse::<Decimal>() {
            Ok(value) => return Ok(value.to_rational()),
            Err(decimal::Error::ScaleOutOfRange) => "the decimal exponent is out of range",
            Err(_) => "expected an integer, a fraction, or a decimal number",
        },
    };
    Err(Error::InvalidNumber {
        format: "sol",
        line,
        reason,
    })
}

/// Reads an exact [`Solution`] from a buffered `.sol` stream.
///
/// # Errors
///
/// Returns [`Error`] on syntax errors, duplicate names, invalid numbers, or I/O failures.
pub fn read<R: BufRead>(reader: R) -> Result<Solution, Error> {
    let mut status = None;
    let mut objective = None;
    let mut values = BTreeMap::new();
    for (index, text) in reader.lines().enumerate() {
        let line = index + 1;
        let text = text.map_err(|source| Error::Io {
            context: "solution read",
            source,
        })?;
        if text.trim().is_empty() {
            continue;
        }
        let Some(status) = status else {
            status = Some(Status::parse(text.trim(), line)?);
            continue;
        };
        if matches!(status, Status::Infeasible | Status::Unbounded) {
            return Err(Error::Parse {
                format: "sol",
                line,
                reason: "an infeasible or unbounded solution carries no values",
            });
        }
        let mut tokens = text.split_whitespace();
        let (Some(name), Some(value), None) = (tokens.next(), tokens.next(), tokens.next()) else {
            return Err(Error::Parse {
                format: "sol",
                line,
                reason: "expected a name and a value",
            });
        };
        if name == OBJECTIVE && !values.is_empty() {
            return Err(Error::Parse {
                format: "sol",
                line,
                reason: "the objective must precede the variables",
            });
        }
        let value = parse_value(value, line)?;
        let (kind, previous) = if name == OBJECTIVE {
            ("objective", objective.replace(value))
        } else {
            ("column", values.insert(name.to_owned(), value))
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
        format: "sol",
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
pub fn read_str(text: &str) -> Result<Solution, Error> {
    read(Cursor::new(text.as_bytes()))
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
            format: "sol",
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
    String::from_utf8(bytes).map_err(|_| Error::Parse {
        format: "sol",
        line: 0,
        reason: "emitted non-UTF-8 output",
    })
}

/// Reads an exact [`Solution`] from a filesystem path.
///
/// # Errors
///
/// Returns [`Error`] on filesystem or parse failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn read_path(path: &Path) -> Result<Solution, Error> {
    let file = File::open(path).map_err(|source| Error::Io {
        context: "solution file read",
        source,
    })?;
    read(BufReader::new(file))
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
