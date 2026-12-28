//! Exact solution (`.sol`) reader and writer.
//!
//! [`Solution`] encodes status-dependent payloads as an algebraic enum so
//! [`Solution::Infeasible`] and [`Solution::Unbounded`] cannot carry spurious
//! objectives or variable assignments. Assignments are stored in a
//! [`BTreeMap`] for duplicate-free deterministic ordering.

use std::collections::BTreeMap;
use std::io::{BufRead, Cursor, Write};
#[cfg(feature = "fs")]
use std::path::Path;

use milp_exact::Rational;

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

/// Reads an exact [`Solution`] from a buffered `.sol` stream.
///
/// # Errors
///
/// Returns [`Error`] on syntax errors, duplicate names, invalid numbers, or I/O failures.
pub fn read<R: BufRead>(_reader: R) -> Result<Solution, Error> {
    Err(Error::Unsupported {
        format: "sol",
        feature: "read",
        line: None,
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
/// Returns [`Error::Io`] on write failure or [`Error::Unsupported`] if unimplemented.
pub fn write<W: Write>(_solution: &Solution, _writer: W) -> Result<(), Error> {
    Err(Error::Unsupported {
        format: "sol",
        feature: "write",
        line: None,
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
pub fn read_path(_path: &Path) -> Result<Solution, Error> {
    Err(Error::Unsupported {
        format: "sol",
        feature: "read_path",
        line: None,
    })
}

/// Writes an exact [`Solution`] to a filesystem path.
///
/// # Errors
///
/// Returns [`Error`] on filesystem write failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn write_path(_solution: &Solution, _path: &Path) -> Result<(), Error> {
    Err(Error::Unsupported {
        format: "sol",
        feature: "write_path",
        line: None,
    })
}
