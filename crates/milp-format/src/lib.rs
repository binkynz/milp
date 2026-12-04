//! MPS parsing/writing, exact rational boxing/scaling/snapping, and VIPR 1.0 certificate tools.
//!
//! All numeric literals are parsed into exact [`milp_exact::decimal::Decimal`] values so that
//! formatting, rounding, scaling, and proof verification never lose precision through intermediate
//! floating-point conversion.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod entry;
pub mod expected;
pub mod instance;
pub mod mps;
pub mod reference;

#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod vipr;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
