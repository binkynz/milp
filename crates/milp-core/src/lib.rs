//! Core MIP domain primitives, deterministic work clocks, execution pool, problem representation,
//! coordinate spaces, rational scaling, and independent verification for `milp`.
//!
//! # Default Modules
//!
//! - [`index`]: dense typed-key tables (`index::Key`, `index::Vec`).
//! - [`invariant`]: internal invariant violation errors and subsystem attribution.
//! - [`domain`]: pure exact integer bounds, ranges, and coefficients decoupled from LP backends.
//! - [`row_origin`]: lightweight row origin identifiers and cutting-plane family enums.
//! - [`clock`]: worker-local monotonic deterministic work clocks, nested [`clock::ClockFrame`]
//!   stacks, read-only [`clock::ClockView`]s, and epoch-barrier [`clock::GlobalClock`] aggregation.
//! - [`exec`]: bounded caller-owned [`exec::ThreadPool`] and solve-partitioned epoch execution.
//!
//! # Feature-Gated Modules (`bigint`)
//!
#![cfg_attr(
    feature = "bigint",
    doc = "- [`raw`]: canonical unscaled exact-decimal MILP model intermediate representation.\n\
           - [`scale`]: exact rational scaling, free-side steering, constant splitting, and lossless\n  \
             [`scale::Rescale`] mappings over [`raw::RawModel`].\n\
           - [`model`]: canonical builder, immutable [`model::problem::MipProblem`], columns, rows,\n  \
             objectives, lexicographic levels, indicators, branching priorities, tie orders,\n  \
             annotations, keys, and exact rational values.\n\
           - [`space`]: coordinate mappings, integral/relaxed points, solution ranks, held-level\n  \
             limits, search node lineages, validity regions, and lazy constraint families.\n\
           - [`certificate`]: exact dual bounds, accepted proofs, and verified recession rays.\n\
           - [`check`]: independent exact rational feasibility and multi-level objective verifier."
)]
#![cfg_attr(
    not(feature = "bigint"),
    doc = "- `raw` *(requires `bigint` feature)*: canonical unscaled exact-decimal MILP IR.\n\
           - `scale` *(requires `bigint` feature)*: exact rational scaling and lossless rescaling.\n\
           - `model` *(requires `bigint` feature)*: canonical builder and immutable `MipProblem`.\n\
           - `space` *(requires `bigint` feature)*: points, solution ranks, holds, lineages, validity, and lazy families.\n\
           - `certificate` *(requires `bigint` feature)*: exact dual bounds, accepted proofs, and recession rays.\n\
           - `check` *(requires `bigint` feature)*: independent exact rational feasibility and objective verifier."
)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod clock;
pub mod domain;
pub mod exec;
pub mod index;
pub mod invariant;
pub mod row_origin;

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod certificate;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod check;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod model;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod raw;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod scale;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod space;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
