//! VIPR 1.0 proof codec and independent exact certificate checker.
//!
//! Operates directly on [`milp_core::proof::vipr::Certificate`] with zero duplicate
//! proof AST. Every [`Digest`] is the SHA-256 hash of the exact wire bytes read or
//! written.

use std::fmt;
use std::io::{BufRead, Cursor, Write};
#[cfg(feature = "fs")]
use std::path::Path;

use milp_core::problem::Problem;
use milp_core::proof::vipr::Certificate;

use crate::error::Error;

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
/// # Errors
///
/// Returns [`Error`] on syntax errors, invalid numbers, proof errors, or I/O failures.
pub fn read_certificate<R: BufRead>(_reader: R) -> Result<(Certificate, Digest), Error> {
    Err(Error::Unsupported {
        format: "vipr",
        feature: "read_certificate",
        line: None,
    })
}

/// Parses a VIPR 1.0 [`Certificate`] from an in-memory string.
///
/// # Errors
///
/// Returns [`Error`] for the same conditions as [`read_certificate`].
pub fn read_certificate_str(text: &str) -> Result<(Certificate, Digest), Error> {
    read_certificate(Cursor::new(text.as_bytes()))
}

/// Writes a [`Certificate`] in VIPR 1.0 text format and returns the SHA-256 [`Digest`]
/// of the emitted wire bytes.
///
/// # Errors
///
/// Returns [`Error::Io`] on write failure or [`Error::Unsupported`] if unimplemented.
pub fn write_certificate<W: Write>(_cert: &Certificate, _writer: W) -> Result<Digest, Error> {
    Err(Error::Unsupported {
        format: "vipr",
        feature: "write_certificate",
        line: None,
    })
}

/// Serializes a [`Certificate`] into a VIPR 1.0 [`String`] together with its [`Digest`].
///
/// # Errors
///
/// Returns [`Error`] for the same conditions as [`write_certificate`].
pub fn write_certificate_string(cert: &Certificate) -> Result<(String, Digest), Error> {
    let mut bytes = Vec::new();
    let digest = write_certificate(cert, &mut bytes)?;
    let text = String::from_utf8(bytes).map_err(|_| Error::Parse {
        format: "vipr",
        line: 0,
        reason: "emitted non-UTF-8 output",
    })?;
    Ok((text, digest))
}

/// Parses and independently verifies a VIPR 1.0 proof stream against objective
/// `objective_index` of `problem`.
///
/// # Errors
///
/// Returns [`Error`] on parse failure, proof mismatch, or I/O error.
pub fn check_certificate<R: BufRead>(
    _reader: R,
    _problem: &Problem,
    _objective_index: usize,
) -> Result<VerifyReport, Error> {
    Err(Error::Unsupported {
        format: "vipr",
        feature: "check_certificate",
        line: None,
    })
}

/// Reads a VIPR 1.0 [`Certificate`] from a filesystem path.
///
/// # Errors
///
/// Returns [`Error`] on filesystem or parse failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn read_certificate_path(_path: &Path) -> Result<(Certificate, Digest), Error> {
    Err(Error::Unsupported {
        format: "vipr",
        feature: "read_certificate_path",
        line: None,
    })
}

/// Writes a VIPR 1.0 [`Certificate`] to a filesystem path.
///
/// # Errors
///
/// Returns [`Error`] on filesystem write failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn write_certificate_path(_cert: &Certificate, _path: &Path) -> Result<Digest, Error> {
    Err(Error::Unsupported {
        format: "vipr",
        feature: "write_certificate_path",
        line: None,
    })
}

/// Parses and independently verifies a VIPR 1.0 proof file against objective
/// `objective_index` of `problem`.
///
/// # Errors
///
/// Returns [`Error`] on filesystem, parse, or proof verification failures.
#[cfg(feature = "fs")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs")))]
pub fn check_certificate_path(
    _path: &Path,
    _problem: &Problem,
    _objective_index: usize,
) -> Result<VerifyReport, Error> {
    Err(Error::Unsupported {
        format: "vipr",
        feature: "check_certificate_path",
        line: None,
    })
}
