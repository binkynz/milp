//! Core intermediate representation, deterministic budgets, and execution primitives.
//!
//! `milp-core` defines the shared vocabulary and state machines consumed by every
//! higher layer of the solver without depending on simplex, search, or file I/O:
//!
//! - **Work accounting**: typed [`clock::Work`], [`clock::WorkMark`], [`clock::Ops`],
//!   [`clock::BudgetCap`], and [`clock::StopCap`] primitives metering effort
//!   deterministically and independently of wall-clock time.
//! - **Sans-IO [`clock::ClockStack`]**: hierarchical nested-budget state machine
//!   designed for exhaustive model checking with Stateright to guarantee monotonic
//!   consumption, prefix invariance, and isolated dummy lanes.
//! - **Execution and cancellation**: `threads`-gated [`exec::Execution`] pool
//!   coordination and cooperative [`clock::CancelToken`] signaling, cleanly degradable
//!   to single-threaded and WebAssembly targets when `threads` is disabled.
//! - **Domain & coordinates**: unambiguous [`domain`] types, sealed [`index`] tables and
//!   [`index::BitSet`] masks, space-tagged [`coord`] identifiers, and compressed [`sparse`]
//!   storage preventing space mix-ups at compile time.
//! - **Deterministic randomness**: seedable [`rng::DeterministicRng`] (`SplitMix64`)
//!   ensuring bit-identical replay across runs and worker schedules.
//! - **Structured errors**: [`InvariantError`] for explicit internal-invariant
//!   reporting without panics on untrusted or boundary inputs.
//! - **Row provenance**: [`row_origin`] names where every constraint row came from.
//! - **Exact problem IR** (`bigint` feature): `raw` holds the rational input model,
//!   `scale` maps it losslessly onto an integer grid, and `problem` is the validated
//!   integer form that the solver consumes.
//! - **Scopes** (`bigint` feature): `space` tracks which level holds and search nodes a derived
//!   claim rests on, ranks solutions, and defines lazy constraint families.
//! - **Proofs and checks** (`bigint` feature): `proof` holds Farkas, dual bound, ray, and VIPR
//!   certificates, and `check` verifies points and certificates again by separate arithmetic.

#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod check;
pub mod clock;
pub mod coord;
pub mod domain;
pub mod exec;
pub mod index;
pub mod invariant;
pub mod kernel;
pub mod pacing;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod problem;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod proof;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod raw;
pub mod rng;
pub mod row_origin;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod scale;
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub mod space;
pub mod sparse;
pub mod units;
pub mod util;

pub use self::invariant::Error as InvariantError;
