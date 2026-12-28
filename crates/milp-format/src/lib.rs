//! Problem, solution, and proof format codecs with an independent VIPR 1.0 checker.
//!
//! `milp-format` isolates parsing, serialization, and independent certificate
//! verification behind opt-in features so core solver crates stay minimal:
//!
//! - **MPS codec (`mps`)**: strict exact parsing and writing of MPS instances
//!   (including compressed streams via `flate2`), preserving exact integer and
//!   rational coefficients without lossy floating-point conversion.
//! - **Solution codec (`.sol`)**: exact serialization and parsing of primal
//!   assignments, objective values, and status metadata.
//! - **VIPR 1.0 codec and checker (`vipr`)**: single shared proof IR supporting
//!   streaming emission, SHA-256 content integrity hashing, and independent exact
//!   verification of optimality and infeasibility certificates.
//! - **Filesystem gating (`fs`)**: all path-based filesystem helpers are gated behind
//!   `fs`, keeping in-memory codecs portable to constrained and WebAssembly targets.
//!
//! # References
//!
//! - K. K. H. Cheung, A. Gleixner, and D. E. Steffy (2017), "Verifying Integer
//!   Programming Results", *IPCO 2017*.

#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod error;
#[cfg(any(feature = "mps", feature = "vipr"))]
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod limit;
#[cfg(feature = "mps")]
#[cfg_attr(docsrs, doc(cfg(feature = "mps")))]
pub mod mps;
#[cfg(any(feature = "mps", feature = "vipr"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "mps", feature = "vipr"))))]
pub mod sol;
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod vipr;

pub use self::error::{Error, Format, ParseReason, SymbolKind};
#[cfg(any(feature = "mps", feature = "vipr"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "mps", feature = "vipr"))))]
pub use self::limit::ReadOptions;
