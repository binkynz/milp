//! Exact fixed-width integer, rational, decimal, and p-adic linear system arithmetic.
//!
//! By default `milp-exact` has **zero external dependencies** and provides checked 384-bit
//! ([`wide::Wide`]) and 3,584-bit ([`vast::Vast`]) two's-complement/sign-magnitude integers,
//! Jebelean Hensel exact division ([`integer::Division`], [`integer::Divisor`]), lowest-terms
//! checked fractions ([`integer::Fraction`]), and exact 384-bit rational values
//! ([`value::Value`]).
//!
#![cfg_attr(
    feature = "bigint",
    doc = "Enabling the `bigint` feature adds canonical inline-or-boxed rationals ([`number::Rational`]), arbitrary-precision decimal arithmetic ([`decimal::Decimal`]), exact dyadic/rational scaling helpers ([`rational`]), a p-adic Dixon linear system solver ([`dixon`]), and a unified Dixon-plus-Markowitz exact sparse linear solver ([`linear`])."
)]
#![cfg_attr(
    not(feature = "bigint"),
    doc = "Enabling the `bigint` feature adds canonical inline-or-boxed rationals (`number::Rational`), arbitrary-precision decimal arithmetic (`decimal::Decimal`), exact dyadic/rational scaling helpers (`rational`), a p-adic Dixon linear system solver (`dixon`), and a unified Dixon-plus-Markowitz exact sparse linear solver (`linear`)."
)]
//!
//! # Example
//!
//! ```
//! use milp_exact::{value, wide};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let val = value::Value::fraction(wide::Wide::from_i128(14), 0, wide::Wide::from_i128(3))
//!         .ok_or("invalid fraction")?;
//!     assert_eq!(val.floor(), Some(4));
//!     assert_eq!(val.ceil(), Some(5));
//!     Ok(())
//! }
//! ```
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod integer;
pub mod value;
pub mod vast;
pub mod wide;

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod decimal;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod dixon;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod linear;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod number;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod rational;
