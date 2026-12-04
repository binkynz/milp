//! Benchmark manifest loaders, SHA-256 verification, Netlib compressed LP expansion, and
//! published-bound verdict checking for Netlib+Kennington (109) and MIPLIB 2017 (185).
//!
//! # References
//!
//! - David M. Gay (1985), "Electronic mail distribution of linear programming test problems",
//!   Mathematical Programming Society COAL Bulletin 13:10-12.
//! - Thorsten Koch (2003), "The final Netlib-LP results", ZIB-Report 03-05.
//! - Ambros Gleixner et al. (2021), "MIPLIB 2017: Data-Driven Compilation of the 6th
//!   Mixed-Integer Programming Library", Mathematical Programming Computation 13:443-490.

pub mod emps;
pub mod published;

use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use flate2::read::GzDecoder;
use sha2::{Digest as _, Sha256};
use thiserror::Error;

pub use published::{
    KochReference, KochVerdict, MiplibVerdict, PublishedBound, PublishedMps, PublishedShape,
    format_significant_decimal,
};

/// One entry in `bench/manifests/netlib.tsv`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetlibEntry {
    pub name: String,
    pub group: String,
    pub url: String,
    pub sha256_fetched: String,
    pub sha256_mps: String,
    pub published_value: Option<String>,
}

/// One entry in `bench/manifests/miplib.tsv`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MiplibEntry {
    pub name: String,
    pub sha256: String,
    pub status: String,
    pub value: Option<String>,
    pub class: String,
    pub panel: Option<String>,
}

/// Errors returned while reading benchmark manifests or verifying benchmark files.
#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("manifest {path} line {line}: malformed record")]
    Malformed { path: String, line: usize },
    #[error("missing benchmark file for {name} in {directory}")]
    MissingFile { name: String, directory: String },
    #[error("{name}: SHA-256 mismatch (found {found}, expected {expected})")]
    DigestMismatch {
        name: String,
        found: String,
        expected: String,
    },
    #[error("{name}: expanding Netlib compressed format: {source}")]
    Expand {
        name: String,
        #[source]
        source: emps::Error,
    },
}

/// Computes the lowercase 64-character hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Loads all entries from a Netlib+Kennington manifest TSV (`bench/manifests/netlib.tsv`).
pub fn load_netlib(path: &Path) -> Result<Vec<NetlibEntry>, ManifestError> {
    let text = fs::read_to_string(path).map_err(|source| ManifestError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut entries = Vec::new();
    let mut saw_header = false;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header && trimmed.starts_with("name\t") {
            saw_header = true;
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        let [name, group, url, sha_f, sha_m, val] = fields.as_slice() else {
            return Err(ManifestError::Malformed {
                path: path.display().to_string(),
                line: idx + 1,
            });
        };
        entries.push(NetlibEntry {
            name: (*name).to_owned(),
            group: (*group).to_owned(),
            url: (*url).to_owned(),
            sha256_fetched: (*sha_f).to_owned(),
            sha256_mps: (*sha_m).to_owned(),
            published_value: (*val != "-").then(|| (*val).to_owned()),
        });
    }

    Ok(entries)
}

/// Loads all entries from a MIPLIB 2017 manifest TSV (`bench/manifests/miplib.tsv`).
pub fn load_miplib(path: &Path) -> Result<Vec<MiplibEntry>, ManifestError> {
    let text = fs::read_to_string(path).map_err(|source| ManifestError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut entries = Vec::new();
    let mut saw_header = false;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header && trimmed.starts_with("name\t") {
            saw_header = true;
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        let [name, sha, status, value, class, panel] = fields.as_slice() else {
            return Err(ManifestError::Malformed {
                path: path.display().to_string(),
                line: idx + 1,
            });
        };
        entries.push(MiplibEntry {
            name: (*name).to_owned(),
            sha256: (*sha).to_owned(),
            status: (*status).to_owned(),
            value: (!value.is_empty() && *value != "-").then(|| (*value).to_owned()),
            class: (*class).to_owned(),
            panel: (!panel.is_empty() && *panel != "-").then(|| (*panel).to_owned()),
        });
    }

    Ok(entries)
}

impl NetlibEntry {
    /// Loads and SHA-256-verifies the expanded MPS text for this Netlib/Kennington instance from
    /// `directory`.
    ///
    /// Supports pre-expanded `<name>.mps` / `<name>.mps.gz` files as well as raw upstream Netlib
    /// compressed files (`<name>`, `lp-data/<name>`, `kennington/<name>.gz`, `<name>.gz`).
    pub fn load_mps_text(&self, directory: &Path) -> Result<String, ManifestError> {
        let plain = directory.join(format!("{}.mps", self.name));
        let gz = directory.join(format!("{}.mps.gz", self.name));
        if plain.exists() {
            let text = fs::read_to_string(&plain).map_err(|source| ManifestError::Io {
                path: plain.display().to_string(),
                source,
            })?;
            return self.verify_mps_text(text);
        }
        if gz.exists() {
            let bytes = fs::read(&gz).map_err(|source| ManifestError::Io {
                path: gz.display().to_string(),
                source,
            })?;
            let mut text = String::new();
            GzDecoder::new(bytes.as_slice())
                .read_to_string(&mut text)
                .map_err(|source| ManifestError::Io {
                    path: gz.display().to_string(),
                    source,
                })?;
            return self.verify_mps_text(text);
        }

        // Fall back to raw upstream Netlib / Kennington compressed files.
        let raw_candidates = [
            directory.join(&self.name),
            directory.join("lp-data").join(&self.name),
            directory.join(format!("{}.gz", self.name)),
            directory
                .join("kennington")
                .join(format!("{}.gz", self.name)),
        ];
        if let Some(raw_path) = raw_candidates.into_iter().find(|p| p.exists()) {
            let bytes = fs::read(&raw_path).map_err(|source| ManifestError::Io {
                path: raw_path.display().to_string(),
                source,
            })?;
            let found = sha256_hex(&bytes);
            if found != self.sha256_fetched {
                return Err(ManifestError::DigestMismatch {
                    name: self.name.clone(),
                    found,
                    expected: self.sha256_fetched.clone(),
                });
            }
            let compressed = if raw_path.extension().and_then(|e| e.to_str()) == Some("gz") {
                let mut text = String::new();
                GzDecoder::new(bytes.as_slice())
                    .read_to_string(&mut text)
                    .map_err(|source| ManifestError::Io {
                        path: raw_path.display().to_string(),
                        source,
                    })?;
                text
            } else {
                String::from_utf8(bytes).map_err(|err| ManifestError::Io {
                    path: raw_path.display().to_string(),
                    source: std::io::Error::new(std::io::ErrorKind::InvalidData, err),
                })?
            };
            let expanded = emps::expand(&compressed).map_err(|source| ManifestError::Expand {
                name: self.name.clone(),
                source,
            })?;
            return self.verify_mps_text(expanded);
        }

        Err(ManifestError::MissingFile {
            name: self.name.clone(),
            directory: directory.display().to_string(),
        })
    }

    fn verify_mps_text(&self, text: String) -> Result<String, ManifestError> {
        let found = sha256_hex(text.as_bytes());
        if found != self.sha256_mps {
            return Err(ManifestError::DigestMismatch {
                name: self.name.clone(),
                found,
                expected: self.sha256_mps.clone(),
            });
        }
        Ok(text)
    }

    /// Returns Koch's published reference comparator if available.
    pub fn koch_reference(&self) -> Option<KochReference> {
        self.published_value.as_ref().map(|printed| KochReference {
            printed: printed.clone(),
        })
    }
}

impl MiplibEntry {
    /// Upstream download URL for this MIPLIB 2017 benchmark instance.
    pub fn upstream_url(&self) -> String {
        format!(
            "https://miplib.zib.de/WebData/instances/{}.mps.gz",
            self.name
        )
    }

    /// Locates `<directory>/<name>.mps.gz` and verifies its SHA-256 against the manifest.
    pub fn verified_path(&self, directory: &Path) -> Result<PathBuf, ManifestError> {
        let path = directory.join(format!("{}.mps.gz", self.name));
        if !path.exists() {
            return Err(ManifestError::MissingFile {
                name: self.name.clone(),
                directory: directory.display().to_string(),
            });
        }
        let bytes = fs::read(&path).map_err(|source| ManifestError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let found = sha256_hex(&bytes);
        if found != self.sha256 {
            return Err(ManifestError::DigestMismatch {
                name: self.name.clone(),
                found,
                expected: self.sha256.clone(),
            });
        }
        Ok(path)
    }

    /// Parses the published status and optional value into a [`PublishedBound`].
    pub fn published_bound(&self) -> Option<PublishedBound> {
        PublishedBound::parse(&self.status, self.value.as_deref().unwrap_or(""))
    }
}
