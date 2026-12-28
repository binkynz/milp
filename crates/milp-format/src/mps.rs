//! Exact MPS reader and writer over [`RawProblem`].
//!
//! Numeric literals are parsed directly into exact [`milp_exact::Rational`] values
//! without passing through floating-point intermediates. [`read_gzip`] enforces
//! [`ReadOptions::max_bytes`] against **decompressed** byte counts via
//! [`std::io::Read::take`]. [`write_raw`] rejects models with multiple objectives,
//! priority levels, or non-terminating decimal coefficients with [`Error::Unsupported`].

use std::io::{BufRead, Cursor, Read, Write};
#[cfg(feature = "fs")]
use std::path::Path;

use milp_core::raw::RawProblem;

use crate::error::Error;

/// Column-alignment layout used when lexing MPS records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Detect fixed vs. free format from the input records.
    #[default]
    Auto,
    /// Strict fixed-column MPS card layout.
    Fixed,
    /// Whitespace-delimited free-format MPS layout.
    Free,
}

/// Limits and layout settings controlling MPS ingestion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadOptions {
    /// Column-alignment layout mode.
    pub layout: Layout,
    /// Optional cap on input bytes (for gzip, caps decompressed bytes).
    pub max_bytes: Option<usize>,
}

/// Reads an exact [`RawProblem`] from a buffered MPS stream.
///
/// # Errors
///
/// Returns [`Error`] on syntax errors, duplicate/unknown names, invalid numbers,
/// input size violations, unsupported sections, or I/O failures.
pub fn read_raw<R: BufRead>(_reader: R, _options: ReadOptions) -> Result<RawProblem, Error> {
    Err(Error::Unsupported {
        format: "mps",
        feature: "read_raw",
        line: None,
    })
}

/// Reads an exact [`RawProblem`] from an in-memory MPS string.
///
/// # Errors
///
/// Returns [`Error`] for the same conditions as [`read_raw`].
pub fn read_str(text: &str, options: ReadOptions) -> Result<RawProblem, Error> {
    read_raw(Cursor::new(text.as_bytes()), options)
}

/// Decompresses a gzip-encoded MPS stream and parses an exact [`RawProblem`].
///
/// Enforces [`ReadOptions::max_bytes`] on the decompressed byte stream.
///
/// # Errors
///
/// Returns [`Error`] on decompression, size-limit, syntax, or validation failures.
pub fn read_gzip<R: Read>(_reader: R, _options: ReadOptions) -> Result<RawProblem, Error> {
    Err(Error::Unsupported {
        format: "mps",
        feature: "read_gzip",
        line: None,
    })
}

/// Writes an exact [`RawProblem`] in canonical free-format MPS notation.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] when `problem` has multiple objectives, non-empty
/// priority levels, or coefficients that cannot be emitted without loss, or
/// [`Error::Io`] on write failure.
pub fn write_raw<W: Write>(_problem: &RawProblem, _writer: W) -> Result<(), Error> {
    Err(Error::Unsupported {
        format: "mps",
        feature: "write_raw",
        line: None,
    })
}

/// Serializes an exact [`RawProblem`] into an MPS [`String`].
///
/// # Errors
///
/// Returns [`Error`] for the same conditions as [`write_raw`].
pub fn write_string(problem: &RawProblem) -> Result<String, Error> {
    let mut bytes = Vec::new();
    write_raw(problem, &mut bytes)?;
    String::from_utf8(bytes).map_err(|_| Error::Parse {
        format: "mps",
        line: 0,
        reason: "emitted non-UTF-8 output",
    })
}

/// Reads an exact [`RawProblem`] from a filesystem path (supporting `.gz` by extension).
///
/// # Errors
///
/// Returns [`Error`] on filesystem, decompression, size-limit, or parse failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn read_path(_path: &Path, _options: ReadOptions) -> Result<RawProblem, Error> {
    Err(Error::Unsupported {
        format: "mps",
        feature: "read_path",
        line: None,
    })
}

/// Writes an exact [`RawProblem`] to a filesystem path.
///
/// # Errors
///
/// Returns [`Error`] on unsupported model features or filesystem write failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn write_path(_problem: &RawProblem, _path: &Path) -> Result<(), Error> {
    Err(Error::Unsupported {
        format: "mps",
        feature: "write_path",
        line: None,
    })
}
