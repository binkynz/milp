//! Public modeling, incremental solving, and outcome API.
//!
//! This module provides the sole public surface for constructing, modifying,
//! solving, and inspecting exact-certified LP and MILP models without procedural
//! macros or hidden global state.
//!
//! # Planned Surface
//!
//! - **`Model`**: zero-macro builder for exact linear objectives, linear
//!   constraints, variable types (continuous, integer, binary), and exact bounds.
//!   All inputs are validated eagerly into an exact `Problem` IR with typed errors
//!   rather than panicking.
//! - **`Session`**: incremental solving handle supporting bound updates, new
//!   constraints, warm-started re-optimization, and cooperative multi-call reuse
//!   while preserving deterministic replay guarantees.
//! - **Typed `Outcome`s**: exhaustive result enums distinguishing exact optimal
//!   solutions, exact infeasibility (with optional Farkas or VIPR 1.0 proof),
//!   unboundedness (with exact ray), and budget/cancellation stops (with best
//!   incumbent and valid dual bound).
//! - **`Options`**: immutable, validated solver configuration covering work limits,
//!   random seed, thread count, cut/presolve/symmetry/heuristic toggles, and proof
//!   emission mode.
//! - **`CancelToken`**: cooperative cancellation handle shared safely across
//!   threads (or no-op single-threaded equivalent when `threads` is disabled) so
//!   callers can request clean early termination with an intact anytime bound.
