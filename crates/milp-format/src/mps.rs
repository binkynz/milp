//! Exact MPS reader and writer over [`RawProblem`].
//!
//! Numeric literals are parsed directly into exact [`milp_exact::Rational`] values
//! without passing through floating-point intermediates. [`read_gzip`] enforces
//! [`ReadOptions::max_bytes`] against **decompressed** byte counts via
//! [`std::io::Read::take`]. [`write_raw`] rejects models with multiple objectives,
//! priority levels, or non-terminating decimal coefficients with [`Error::Unsupported`].
//!
//! # Reading conventions
//!
//! - Section keywords start in the first column, data records are indented, and `*` in the first
//!   column starts a comment.
//! - The first `N` row, or the one `OBJNAME` selects, is the objective. Its right-hand side is the
//!   negated objective constant. Other `N` rows become free rows, whose right-hand sides have no
//!   effect. Ranges on `N` rows are ignored.
//! - An absent or empty `OBJSENSE` section means minimization.
//! - A range `R` turns `L` into `[rhs - |R|, rhs]`, `G` into `[rhs, rhs + |R|]`, and `E` into
//!   `[rhs, rhs + R]` or, for negative `R`, `[rhs + R, rhs]`.
//! - Columns default to `[0, +inf)`, integer ones included. A negative upper bound without a lower
//!   bound makes the lower side unbounded. `MI` without an upper bound gives `(-inf, +inf)`. `BV`
//!   may be followed by tighter bounds. `FR`, `MI`, `PL`, and `BV` ignore a number after the column.
//! - Only the first vector of `RHS`, `RANGES`, and `BOUNDS` applies. A blank name is a vector name
//!   of its own, so unnamed and named records never merge.
//! - Every number is taken literally; no magnitude stands for infinity.

mod card;
mod reader;
mod writer;

use std::io::{BufRead, Cursor, Read, Write};
#[cfg(feature = "fs")]
use std::{fs::File, io::BufReader, path::Path};

use flate2::read::MultiGzDecoder;
#[cfg(feature = "fs")]
use flate2::{Compression, write::GzEncoder};
use milp_core::raw::RawProblem;
use milp_core::util::usize_to_u64;

use self::card::Splitter;
use self::reader::Reader;
use self::writer::Writer;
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
pub fn read_raw<R: BufRead>(reader: R, options: ReadOptions) -> Result<RawProblem, Error> {
    parse(&read_limited(reader, options, "MPS read")?, options.layout)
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
pub fn read_gzip<R: Read>(reader: R, options: ReadOptions) -> Result<RawProblem, Error> {
    let bytes = read_limited(MultiGzDecoder::new(reader), options, "gzip decompression")?;
    parse(&bytes, options.layout)
}

/// Writes an exact [`RawProblem`] in canonical free-format MPS notation.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] when `problem` has multiple objectives, non-empty
/// priority levels, or coefficients that cannot be emitted without loss, or
/// [`Error::Io`] on write failure.
pub fn write_raw<W: Write>(problem: &RawProblem, mut writer: W) -> Result<(), Error> {
    let bytes = Writer::render(problem)?;
    writer
        .write_all(&bytes)
        .and_then(|()| writer.flush())
        .map_err(|source| Error::Io {
            context: "MPS write",
            source,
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

/// Reads an exact [`RawProblem`] from a filesystem path.
///
/// Input is decompressed when the extension is `.gz` or the content starts with the gzip magic
/// bytes.
///
/// # Errors
///
/// Returns [`Error`] on filesystem, decompression, size-limit, or parse failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn read_path(path: &Path, options: ReadOptions) -> Result<RawProblem, Error> {
    let error = |source| Error::Io {
        context: "MPS file read",
        source,
    };
    let mut reader = BufReader::new(File::open(path).map_err(error)?);
    let magic = reader.fill_buf().map_err(error)?.starts_with(&[0x1f, 0x8b]);
    let extension = path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"));
    if magic || extension {
        read_gzip(reader, options)
    } else {
        read_raw(reader, options)
    }
}

/// Writes an exact [`RawProblem`] to a filesystem path, compressed when the extension is `.gz`.
///
/// # Errors
///
/// Returns [`Error`] on unsupported model features or filesystem write failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn write_path(problem: &RawProblem, path: &Path) -> Result<(), Error> {
    let mut bytes = Writer::render(problem)?;
    let error = |source| Error::Io {
        context: "MPS file write",
        source,
    };
    if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"))
    {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&bytes).map_err(error)?;
        bytes = encoder.finish().map_err(error)?;
    }
    std::fs::write(path, bytes).map_err(error)
}

/// Reads everything, failing once the input is longer than the configured cap.
fn read_limited<R: Read>(
    mut reader: R,
    options: ReadOptions,
    context: &'static str,
) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    let error = |source| Error::Io { context, source };
    let Some(limit) = options.max_bytes else {
        reader.read_to_end(&mut bytes).map_err(error)?;
        return Ok(bytes);
    };
    // One byte past the cap tells an input that ends there from a longer one.
    let cap = usize_to_u64(limit).saturating_add(1);
    reader.take(cap).read_to_end(&mut bytes).map_err(error)?;
    if bytes.len() > limit {
        return Err(Error::InputTooLarge {
            format: "mps",
            limit,
        });
    }
    Ok(bytes)
}

fn parse(bytes: &[u8], layout: Layout) -> Result<RawProblem, Error> {
    let text = std::str::from_utf8(bytes).map_err(|error| {
        let valid = bytes.iter().take(error.valid_up_to());
        Error::Parse {
            format: "mps",
            line: valid.filter(|&&byte| byte == b'\n').count() + 1,
            reason: "text is not UTF-8",
        }
    })?;
    let attempt = |splitter| Reader::parse(text, splitter);
    let result = match layout {
        Layout::Free => attempt(Splitter::Free),
        Layout::Fixed => attempt(Splitter::Fixed),
        // Fixed format goes first, because free format may split a fixed name that contains blanks
        // into different fields without failing. A file that fails in both is judged by the layout
        // that got further.
        Layout::Auto => attempt(Splitter::Fixed).or_else(|fixed| {
            attempt(Splitter::Free).map_err(|free| {
                if fixed.reached > free.reached {
                    fixed
                } else {
                    free
                }
            })
        }),
    };
    result.map_err(|failure| failure.error)
}
