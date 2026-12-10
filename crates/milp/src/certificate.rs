//! Proof certification status, independent VIPR 1.0 verification, and artifact export.
#![cfg_attr(
    feature = "vipr",
    doc = "\n\nCertified solves requested through [`crate::model::BuiltModel::solve_certified`] record proof \
derivation status for every level. Proofs can be exported as VIPR 1.0 files via \
[`Certificate::write_vipr`] / [`Certificate::write_dir`] and verified in exact rational \
arithmetic via [`verify_vipr`] or [`verify_vipr_str`]."
)]
#![cfg_attr(
    not(feature = "vipr"),
    doc = "\n\nCertified solves requested through [`crate::model::BuiltModel::solve_certified`] record proof \
derivation status for every level. When feature `vipr` is enabled, proofs can be exported as \
VIPR 1.0 files via `Certificate::write_vipr` / `Certificate::write_dir` and verified in \
exact rational arithmetic via `verify_vipr` or `verify_vipr_str`."
)]

use std::fmt;
#[cfg(feature = "vipr")]
use std::fs;
#[cfg(feature = "vipr")]
use std::io::Write;
#[cfg(feature = "vipr")]
use std::path::Path;

#[cfg(feature = "vipr")]
use sha2::Digest as _;
use thiserror::Error;

#[cfg(feature = "vipr")]
use milp_format::vipr as format_vipr;

use crate::model;

/// Reason a solve level (or complete certificate) is not certified.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UncertifiedReason {
    /// Certification was not requested (standard [`crate::model::BuiltModel::solve`] call).
    NotRequested,
    /// Level stopped before establishing an optimality or infeasibility proof.
    NotProven,
    /// Emitted proof bytes exceeded the configured [`crate::options::ProofMemoryLimit`].
    BudgetCapped,
    /// Model registers lazy callbacks which are not expressible in standalone static VIPR.
    LazyFamilies,
    /// Independent exact proof emission is disabled unless Cargo feature `vipr` is enabled.
    FeatureDisabled,
    /// An internal proof-checking check prevented certificate emission.
    Internal,
}

impl fmt::Display for UncertifiedReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::NotRequested => "certification was not requested",
            Self::NotProven => {
                "level did not conclude with a complete optimality or infeasibility proof"
            }
            Self::BudgetCapped => "proof size exceeded configured ProofMemoryLimit",
            Self::LazyFamilies => {
                "models with lazy callbacks cannot emit standalone static VIPR proofs"
            }
            Self::FeatureDisabled => {
                "Cargo feature `vipr` must be enabled to emit VIPR certificates"
            }
            Self::Internal => "internal certificate construction check failed",
        };

        f.write_str(msg)
    }
}

/// Certification status of a single objective level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelCertification {
    /// Level carries a verified self-contained exact proof.
    Certified,
    /// Level could not be certified for the stated reason.
    Uncertified(UncertifiedReason),
}

/// Errors returned while exporting or verifying a [`Certificate`].
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum CertificateError {
    /// Level or overall certificate was not certified.
    #[error("certificate unavailable: {0}")]
    Uncertified(UncertifiedReason),
    /// Single-file VIPR export requires a single-level model (`write_dir` handles multiple levels).
    #[error(
        "single-file VIPR export requires a single objective level; use write_dir for multi-level models"
    )]
    MultiLevelRequiresDirectory,
    /// Independent exact VIPR verifier rejected the proof document.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[error("VIPR verification rejected certificate: {reason}")]
    VerificationFailed {
        /// Diagnostic message reported by the exact verifier.
        reason: String,
    },
    /// Underlying filesystem or stream I/O error.
    #[error("certificate I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct CertifiedLevelData {
    pub(crate) status: Result<(), UncertifiedReason>,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_bytes: Option<Vec<u8>>,
}

/// Proof certificate metadata and optional serialized VIPR 1.0 proof returned by certified solves.
#[derive(Clone, PartialEq, Eq)]
pub struct Certificate {
    levels: Vec<CertifiedLevelData>,
    #[cfg(feature = "vipr")]
    cap_bytes: u64,
}

impl fmt::Debug for Certificate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Certificate")
            .field("certified", &self.is_certified())
            .field("levels", &self.levels.len())
            .finish()
    }
}

impl Certificate {
    pub(crate) fn new(
        levels: Vec<CertifiedLevelData>,
        #[cfg(feature = "vipr")] cap_bytes: u64,
    ) -> Self {
        Self {
            levels,
            #[cfg(feature = "vipr")]
            cap_bytes,
        }
    }

    /// Returns `true` iff every objective level in the certificate is certified.
    #[must_use]
    pub fn is_certified(&self) -> bool {
        !self.levels.is_empty() && self.levels.iter().all(|l| l.status.is_ok())
    }

    /// Returns the [`LevelCertification`] status for `level`.
    #[must_use]
    pub fn level_status(&self, level: model::LevelId) -> LevelCertification {
        match self.levels.get(level.index()) {
            Some(data) => match data.status {
                Ok(()) => LevelCertification::Certified,
                Err(reason) => LevelCertification::Uncertified(reason),
            },
            None => LevelCertification::Uncertified(UncertifiedReason::NotProven),
        }
    }

    /// Returns the first [`UncertifiedReason`] across levels, or `None` if fully certified.
    #[must_use]
    pub fn uncertified_reason(&self) -> Option<UncertifiedReason> {
        self.levels.iter().find_map(|l| l.status.err())
    }

    /// Returns raw UTF-8 VIPR 1.0 bytes for a certified single-level solve.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub fn vipr_bytes(&self) -> Result<&[u8], CertificateError> {
        if self.levels.len() != 1 {
            return Err(CertificateError::MultiLevelRequiresDirectory);
        }
        let Some(level) = self.levels.first() else {
            return Err(CertificateError::Uncertified(UncertifiedReason::NotProven));
        };
        if let Err(reason) = level.status {
            return Err(CertificateError::Uncertified(reason));
        }
        let Some(bytes) = level.vipr_bytes.as_deref() else {
            return Err(CertificateError::Uncertified(UncertifiedReason::NotProven));
        };
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > self.cap_bytes {
            return Err(CertificateError::Uncertified(
                UncertifiedReason::BudgetCapped,
            ));
        }

        Ok(bytes)
    }

    /// Computes the lowercase hex SHA-256 digest of a single-level VIPR proof.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub fn sha256_hex(&self) -> Result<String, CertificateError> {
        let bytes = self.vipr_bytes()?;

        Ok(format_vipr::hex_digest(&format_vipr::sha256(bytes)))
    }

    /// Writes a standalone VIPR 1.0 proof file for a certified single-level model.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub fn write_vipr(&self, path: impl AsRef<Path>) -> Result<(), CertificateError> {
        let bytes = self.vipr_bytes()?;
        fs::write(path.as_ref(), bytes)?;

        Ok(())
    }

    /// Streams a standalone VIPR 1.0 proof into `writer`.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub fn write_to(&self, mut writer: impl Write) -> Result<(), CertificateError> {
        let bytes = self.vipr_bytes()?;
        writer.write_all(bytes)?;

        Ok(())
    }

    /// Independently checks this single-level certificate using the embedded exact VIPR verifier.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub fn verify(&self) -> Result<(), CertificateError> {
        let bytes = self.vipr_bytes()?;
        let text =
            std::str::from_utf8(bytes).map_err(|_| CertificateError::VerificationFailed {
                reason: String::from("VIPR bytes are not valid UTF-8"),
            })?;

        verify_vipr_str(text)
    }

    /// Exports certified per-level VIPR documents and SHA-256 manifest into `dir`.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub fn write_dir(&self, dir: impl AsRef<Path>) -> Result<(), CertificateError> {
        if let Some(reason) = self.uncertified_reason() {
            return Err(CertificateError::Uncertified(reason));
        }
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;

        let mut manifest = String::from("VIPR-DIR 1.0\n");
        for (idx, level) in self.levels.iter().enumerate() {
            let Some(bytes) = level.vipr_bytes.as_deref() else {
                return Err(CertificateError::Uncertified(UncertifiedReason::NotProven));
            };
            if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > self.cap_bytes {
                return Err(CertificateError::Uncertified(
                    UncertifiedReason::BudgetCapped,
                ));
            }
            let file_name = format!("level-{idx}.vipr");
            fs::write(dir.join(&file_name), bytes)?;
            let digest = format!("{:x}", sha2::Sha256::digest(bytes));
            manifest.push_str(&format!("LEVEL {idx} FILE {file_name} SHA256 {digest}\n"));
        }
        fs::write(dir.join("manifest.txt"), manifest)?;

        Ok(())
    }
}

/// Independently verifies a VIPR 1.0 proof file at `path` in exact rational arithmetic.
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub fn verify_vipr(path: impl AsRef<Path>) -> Result<(), CertificateError> {
    let text = fs::read_to_string(path.as_ref())?;

    verify_vipr_str(&text)
}

/// Independently verifies an in-memory VIPR 1.0 proof string in exact rational arithmetic.
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub fn verify_vipr_str(text: &str) -> Result<(), CertificateError> {
    match format_vipr::checker::Checker::new(text).check() {
        format_vipr::checker::Verdict::Accepted => Ok(()),
        format_vipr::checker::Verdict::Rejected(reason) => {
            Err(CertificateError::VerificationFailed { reason })
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{certificate, model};

    #[test]
    fn uncertified_metadata_reports_reason() {
        let cert = certificate::Certificate::new(
            vec![certificate::CertifiedLevelData {
                status: Err(certificate::UncertifiedReason::NotRequested),
                #[cfg(feature = "vipr")]
                vipr_bytes: None,
            }],
            #[cfg(feature = "vipr")]
            1_048_576,
        );
        assert!(!cert.is_certified());
        assert_eq!(
            cert.level_status(model::LevelId::from_slot(0)),
            certificate::LevelCertification::Uncertified(
                certificate::UncertifiedReason::NotRequested
            )
        );
    }
}
