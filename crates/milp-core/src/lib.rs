//! Core intermediate representation, deterministic budgets, and execution primitives.
//!
//! `milp-core` defines the shared vocabulary and state machines consumed by every
//! higher layer of the solver without depending on simplex, search, or file I/O:
//!
//! - **Work accounting**: typed `Work`, `WorkMark`, `Ops`, `BudgetCap`, and `StopCap`
//!   primitives that meter solver effort deterministically and independently of wall
//!   clock speed.
//! - **Sans-IO `ClockStack`**: hierarchical nested-budget state machine designed for
//!   exhaustive model checking with Stateright to guarantee monotonic consumption,
//!   prefix preservation, and non-overflowing reservation release.
//! - **Execution and cancellation**: `threads`-gated `Execution` pool coordination
//!   and cooperative `CancelToken` signaling, cleanly degradable to single-threaded
//!   and WebAssembly targets when `threads` is disabled.
//! - **`Problem` IR**: validated sparse exact problem representation storing exact
//!   integer/rational objectives, constraints, variable domains, and metadata.
//! - **Deterministic randomness**: seedable `DeterministicRng` ensuring bit-identical
//!   replay across runs and worker schedules.
//! - **Structured errors**: `InvariantError` for explicit internal-invariant
//!   reporting without panics on untrusted or boundary inputs.

#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
