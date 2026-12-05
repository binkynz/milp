//! MPS parsing/writing, exact rational boxing/scaling/snapping, exact solution files, and VIPR 1.0
//! certificate tools.
//!
//! All numeric literals are parsed into exact [`milp_exact::decimal::Decimal`] or
//! [`milp_exact::number::Rational`] values so that formatting, rounding, scaling, solution
//! serialization, and proof verification never lose precision through intermediate floating-point
//! conversion.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod entry;
pub mod instance;
pub mod mps;
pub mod sol;

#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod vipr;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
