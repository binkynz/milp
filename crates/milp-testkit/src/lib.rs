//! Internal test harness and verification utilities for the `milp` workspace.
//!
//! `milp-testkit` is an unpublished support crate consolidating shared testing
//! infrastructure across unit tests, integration tests, and fuzz targets:
//!
//! - **Unified exact oracle**: small-instance exhaustive reference evaluator for
//!   cross-checking primal feasibility, dual bounds, cuts, and presolve reductions.
//! - **Structured problem generator**: deterministic generator covering knapsack,
//!   assignment, flow, degenerate, tight-bound, and infeasible MILP families.
//! - **Property-testing strategies**: composable shrinking generators for exact
//!   constraints, domains, and budget schedules.
//! - **Stateright helpers**: reusable invariant checks and transition harnesses for
//!   sans-IO state machines such as `ClockStack` and parallel epoch coordination.

#![deny(missing_docs)]
