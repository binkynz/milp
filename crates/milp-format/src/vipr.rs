//! VIPR 1.0 proof codec and independent exact certificate checker.
//!
//! Operates directly on [`milp_core::proof::vipr::Certificate`] with zero duplicate
//! proof AST. Every [`Digest`] is the SHA-256 hash of the exact wire bytes read or
//! written.

mod emit;
mod parse;

use std::fmt;
#[cfg(feature = "fs")]
use std::fs::File;
use std::io::{BufRead, Cursor, Write};
#[cfg(feature = "fs")]
use std::io::{BufReader, BufWriter};
#[cfg(feature = "fs")]
use std::path::Path;

use milp_core::InvariantError;
use milp_core::invariant::Origin;
use milp_core::problem::Problem;
use milp_core::proof::vipr::Certificate;

use crate::error::Error;
pub use crate::limit::ReadOptions;

/// SHA-256 integrity digest computed over exact VIPR 1.0 wire bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest([u8; 32]);

impl Digest {
    /// Wraps a raw 32-byte SHA-256 digest.
    #[must_use]
    pub const fn new(bytes: [u8; 32]) -> Digest {
        Digest(bytes)
    }

    /// Borrows the raw 32-byte SHA-256 digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Summary returned after independently verifying a VIPR 1.0 proof stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VerifyReport {
    /// SHA-256 digest of the exact wire bytes verified.
    pub digest: Digest,
    /// Number of problem axioms checked.
    pub axioms: usize,
    /// Number of derivation steps verified.
    pub steps: usize,
    /// Number of recorded feasible solutions verified.
    pub solutions: usize,
}

/// Parses a VIPR 1.0 [`Certificate`] while computing the SHA-256 [`Digest`] of its wire bytes.
///
/// Enforces [`ReadOptions::max_bytes`] incrementally while scanning lines so
/// oversized inputs (including newline-free streams) fail without unbounded allocation.
///
/// # Errors
///
/// Returns [`Error`] on syntax errors, invalid numbers, unsupported versions,
/// capacity violations, input size violations, or I/O failures.
pub fn read_certificate<R: BufRead>(
    reader: R,
    options: ReadOptions,
) -> Result<(Certificate, Digest), Error> {
    parse::Scanner::new(reader, options.max_bytes).parse_certificate()
}

/// Parses a VIPR 1.0 [`Certificate`] from an in-memory string.
///
/// # Errors
///
/// Returns [`Error`] for the same conditions as [`read_certificate`].
pub fn read_certificate_str(
    text: &str,
    options: ReadOptions,
) -> Result<(Certificate, Digest), Error> {
    read_certificate(Cursor::new(text.as_bytes()), options)
}

/// Writes a [`Certificate`] in VIPR 1.0 text format and returns the SHA-256 [`Digest`]
/// of the emitted wire bytes.
///
/// # Errors
///
/// Returns [`Error::Io`] on write failure or [`Error::Unsupported`] if a label contains
/// whitespace or a `%` comment marker.
pub fn write_certificate<State, W: Write>(
    cert: &Certificate<State>,
    writer: W,
) -> Result<Digest, Error> {
    emit::Emitter::new(writer).write_certificate(cert)
}

/// Serializes a [`Certificate`] into a VIPR 1.0 [`String`] together with its [`Digest`].
///
/// # Errors
///
/// Returns [`Error`] for the same conditions as [`write_certificate`].
pub fn write_certificate_string<State>(
    cert: &Certificate<State>,
) -> Result<(String, Digest), Error> {
    let mut bytes = Vec::new();
    let digest = write_certificate(cert, &mut bytes)?;
    let text = String::from_utf8(bytes)
        .map_err(|_| InvariantError::new(Origin::Format, "VIPR writer emitted non-UTF-8 output"))?;
    Ok((text, digest))
}

/// Parses and independently verifies a VIPR 1.0 proof stream against objective
/// `objective_index` of `problem`.
///
/// # Errors
///
/// Returns [`Error`] on parse failure, size-limit violation, proof mismatch, or I/O error.
pub fn check_certificate<R: BufRead>(
    reader: R,
    problem: &Problem,
    objective_index: usize,
    options: ReadOptions,
) -> Result<VerifyReport, Error> {
    let (cert, digest) = read_certificate(reader, options)?;
    let verified = cert.verify_against(problem, objective_index)?;
    Ok(VerifyReport {
        digest,
        axioms: verified.axioms().len(),
        steps: verified.steps().len(),
        solutions: verified.solutions().len(),
    })
}

/// Reads a VIPR 1.0 [`Certificate`] from a filesystem path.
///
/// # Errors
///
/// Returns [`Error`] on filesystem, size-limit, or parse failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn read_certificate_path(
    path: &Path,
    options: ReadOptions,
) -> Result<(Certificate, Digest), Error> {
    let file = File::open(path).map_err(|source| Error::Io {
        context: "opening vipr file",
        source,
    })?;
    read_certificate(BufReader::new(file), options)
}

/// Writes a VIPR 1.0 [`Certificate`] to a filesystem path.
///
/// # Errors
///
/// Returns [`Error`] on filesystem write failures or unsupported labels.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn write_certificate_path<State>(
    cert: &Certificate<State>,
    path: &Path,
) -> Result<Digest, Error> {
    let file = File::create(path).map_err(|source| Error::Io {
        context: "creating vipr file",
        source,
    })?;
    let writer = BufWriter::new(file);
    write_certificate(cert, writer)
}

/// Parses and independently verifies a VIPR 1.0 proof file against objective
/// `objective_index` of `problem`.
///
/// # Errors
///
/// Returns [`Error`] on filesystem, size-limit, parse, or proof verification failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn check_certificate_path(
    path: &Path,
    problem: &Problem,
    objective_index: usize,
    options: ReadOptions,
) -> Result<VerifyReport, Error> {
    let file = File::open(path).map_err(|source| Error::Io {
        context: "opening vipr file",
        source,
    })?;
    check_certificate(BufReader::new(file), problem, objective_index, options)
}
