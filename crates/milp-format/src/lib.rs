//! MPS parsing/writing, direct [`milp_core::problem::Problem`] IR and
//! [`milp_core::raw::RawModel`] lowering, exact solution codecs, and VIPR 1.0 certificate tools.
//!
//! Parsed MPS models lower directly to canonical [`milp_core::problem::Problem`] IR via
//! [`mps::to_problem`], preserving `INDICATORS` as native indicator constraints and binary
//! `SOS` `S1` sets (and optionally unit-weight binary rows) as native cardinality constraints.
//!
//! All numeric literals are parsed into exact [`milp_exact::decimal::Decimal`] or
//! [`milp_exact::number::Rational`] values so that formatting, lowering, solution
//! serialization, and proof verification never lose precision through intermediate floating-point
//! conversion.
#![cfg_attr(
    feature = "vipr",
    doc = "\nVIPR 1.0 proof export and checking live in [`vipr`]."
)]
#![cfg_attr(
    not(feature = "vipr"),
    doc = "\nEnable the `vipr` feature to access `vipr` proof export and verification."
)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod mps;
pub mod sol;

#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod vipr;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
