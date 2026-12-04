//! Independently checkable proof certificates (VIPR 1.0 format).
//!
//! Solves executed via [`crate::model::Model::solve_certified`] record the exact derivations
//! underlying every bound and infeasibility claim and attach a [`Certificate`] to
//! [`crate::solve::Outcome::certificate`].
//!
#![cfg_attr(
    feature = "vipr",
    doc = "Use [`Certificate::write_vipr`] for single-level models, [`Certificate::write_dir`] for multi-level lexicographic models, and [`verify_vipr`] to independently check a written `.vipr` certificate in exact rational arithmetic."
)]
#![cfg_attr(
    not(feature = "vipr"),
    doc = "Enable Cargo feature `vipr` to write `.vipr` proof files, export multi-level proof directories, and run the built-in exact VIPR verifier."
)]

use std::fmt;
#[cfg(feature = "vipr")]
use std::path::Path;

use thiserror::Error;

#[cfg(feature = "vipr")]
use milp_format::vipr::checker as vipr_checker;

use crate::engine::cert;
use crate::model;

/// Why a level (or entire solve) could not be certified.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UncertifiedReason {
    /// Proof recording was not requested for this solve.
    NotRequested,
    /// The level did not complete with a certifiable bound or infeasibility proof.
    NotProven,
    /// Proof size exceeded the configured [`crate::options::ProofMemoryLimit`].
    BudgetCapped,
    /// Lazy constraint families cannot be stated in a standalone VIPR problem.
    LazyFamilies,
    /// A reduction or hold effect was not representable in the certificate format.
    UnsupportedReduction,
    /// An internal proof-reconstruction check refused the derivation.
    Internal,
}

impl fmt::Display for UncertifiedReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let reason = match self {
            Self::NotRequested => "proof recording was not requested",
            Self::NotProven => {
                "level did not complete with a certifiable bound or infeasibility proof"
            }
            Self::BudgetCapped => "proof size exceeded the configured proof memory limit",
            Self::LazyFamilies => {
                "lazy constraint families cannot be stated in a standalone VIPR problem"
            }
            Self::UnsupportedReduction => {
                "reduction or hold effect is not representable in the certificate format"
            }
            Self::Internal => "internal proof-reconstruction check refused the derivation",
        };

        f.write_str(reason)
    }
}

/// Certification status of a single lexicographic level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelCertification {
    /// This level has a complete, self-contained exact proof ready to write.
    Certified,
    /// This level could not be certified for the stated reason.
    Uncertified(UncertifiedReason),
}

/// Errors returned when exporting or verifying a [`Certificate`].
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum CertificateError {
    /// The certificate (or one of its levels) is not certified.
    #[error("certificate is not available: {0}")]
    Uncertified(UncertifiedReason),
    /// `write_vipr` was called on a multi-level model; use `write_dir` instead.
    #[error(
        "single-file VIPR export requires a single-level model; use write_dir for multi-level models"
    )]
    MultiLevelRequiresDirectory,
    /// Independent exact VIPR verification rejected the proof text.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[error("VIPR proof verification failed: {reason}")]
    VerificationFailed {
        /// Diagnostic message from the independent VIPR checker.
        reason: String,
    },
    /// Underlying filesystem I/O error while writing or reading proof files.
    #[error("I/O error writing certificate: {0}")]
    Io(#[from] std::io::Error),
}

/// Proof certificate produced by [`crate::model::Model::solve_certified`].
///
/// Inspect certification status with [`Certificate::is_certified`] and
/// [`Certificate::level_status`].
#[derive(Clone)]
pub struct Certificate {
    inner: cert::BuiltCertificate,
}

impl fmt::Debug for Certificate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Certificate")
            .field("certified", &self.is_certified())
            .finish()
    }
}

impl Certificate {
    pub(crate) fn new(inner: cert::BuiltCertificate) -> Self {
        Self { inner }
    }

    /// Returns `true` if every level in the model is certified.
    pub fn is_certified(&self) -> bool {
        self.inner.is_certified()
    }

    /// Returns the certification status of a specific lexicographic level.
    pub fn level_status(&self, level: model::LevelId) -> LevelCertification {
        self.inner.level_status(level)
    }

    /// Returns the first [`UncertifiedReason`] across levels, or `None` if all levels are certified.
    pub fn uncertified_reason(&self) -> Option<UncertifiedReason> {
        self.inner.uncertified_reason()
    }

    /// Writes a standalone VIPR 1.0 certificate file for a single-level model.
    ///
    /// Fails with [`CertificateError::MultiLevelRequiresDirectory`] if the model has more than one
    /// objective level, [`CertificateError::Uncertified`] if level 0 is not certified, or
    /// [`CertificateError::Io`] on filesystem failure.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub fn write_vipr(&self, path: impl AsRef<Path>) -> Result<(), CertificateError> {
        self.inner.write_vipr(path.as_ref())
    }

    /// Writes a multi-level VIPR proof directory (`problem.txt`, `manifest.txt`, and
    /// `level-<i>.vipr` for each certified level).
    ///
    /// Fails with [`CertificateError::Uncertified`] if any level is uncertified or
    /// [`CertificateError::Io`] on filesystem failure.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub fn write_dir(&self, dir: impl AsRef<Path>) -> Result<(), CertificateError> {
        self.inner.write_dir(dir.as_ref())
    }
}

/// Independently verifies a VIPR 1.0 certificate text line-by-line in exact rational arithmetic.
///
/// Implements the VIPR 1.0 checking rules from Kevin K. H. Cheung, Ambros Gleixner, and
/// Daniel E. Steffy (2017), "Verifying Integer Programming Results", IPCO 2017, LNCS 10328,
/// pp. 148-160.
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub fn verify_vipr(text: &str) -> Result<(), CertificateError> {
    match vipr_checker::Checker::new(text).check() {
        vipr_checker::Verdict::Accepted => Ok(()),
        vipr_checker::Verdict::Rejected(reason) => {
            Err(CertificateError::VerificationFailed { reason })
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::certificate;

    #[test]
    fn certificate_error_uncertified_displays_human_readable_reason() {
        let reasons = [
            certificate::UncertifiedReason::NotRequested,
            certificate::UncertifiedReason::NotProven,
            certificate::UncertifiedReason::BudgetCapped,
            certificate::UncertifiedReason::LazyFamilies,
            certificate::UncertifiedReason::UnsupportedReduction,
            certificate::UncertifiedReason::Internal,
        ];

        for reason in reasons {
            let formatted = certificate::CertificateError::Uncertified(reason).to_string();
            assert!(formatted.starts_with("certificate is not available: "));
            assert!(!formatted.contains(&format!("{reason:?}")));
        }
    }
}
