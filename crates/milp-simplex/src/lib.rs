//! Standalone exact-certified `i64` linear programming simplex engine.
//!
//! `milp-simplex` solves bounded linear programs over exact `i64` problem data and
//! certifies every terminal status (optimal, infeasible Farkas ray, or unbounded
//! primal ray) using exact arithmetic from `milp-exact`:
//!
//! - **`SimplexCore`**: reusable revised simplex kernel supporting warm-started
//!   primal and dual solves, sparse LU basis updates, and deterministic pricing and
//!   tie-breaking rules.
//! - **`RunControl`**: explicit run-state coordination between the core pivot loop,
//!   cooperative cancellation, and caller-provided work accounting.
//! - **Role-typed `BudgetCap` / `StopCap`**: compile-time separation between hard
//!   global stopping caps and scoped phase/probe budgets so inner sub-solves cannot
//!   overrun outer deterministic limits.
//!
//! # References
//!
//! - D. L. Applegate, W. Cook, S. Dash, and D. G. Espinoza (2007), "Exact Solutions
//!   to Linear Programming Problems", *Operations Research Letters*.

#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
