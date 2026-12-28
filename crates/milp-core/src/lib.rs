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

#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod clock;
pub mod coord;
pub mod domain;
pub mod exec;
pub mod index;
pub mod invariant;
pub mod pacing;
pub mod rng;
pub mod sparse;
pub mod units;
pub mod util;

pub use self::invariant::Error as InvariantError;
