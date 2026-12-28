//! Engine Layer 1: Exact-certified LP relaxation adapter.
//!
//! # Layer & Allowed Imports
//!
//! - **Layer**: 1.
//! - **Allowed imports**: `milp-exact`, `milp-core`, `milp-simplex`, `policy`.
//!
//! # Role
//!
//! Adapts the standalone `milp-simplex` engine to branch-and-cut node semantics:
//! row/column addition and deletion for cuts and branching bounds, warm-start basis
//! preservation across tree dives, exact basis certification, and work-capped
//! probe solves for strong branching and diving heuristics.
//!
//! # Core Types
//!
//! - `LpRelaxation`: engine-owned LP workspace managing current bounds, active
//!   cutting planes, basis status, and scaling transforms.
//! - `LpBasis`: compact serializable warm-start basis snapshot attached to open
//!   search nodes.
//! - `LpResult`: certified terminal status (`Optimal`, `Infeasible`, `Unbounded`,
//!   or `Stopped`) carrying exact primal vector, exact dual vector, reduced costs,
//!   or Farkas / unbounded ray.
//! - `ProbeResult`: scoped work-capped LP outcome for strong-branching candidates
//!   and heuristic diving steps.
//!
//! # Invariants
//!
//! 1. Every `Optimal`, `Infeasible`, or `Unbounded` result returned to `search` or
//!    `cert` is backed by exact verification against the unscaled relaxation rows
//!    and current node bounds.
//! 2. Basis warm starts are strictly advisory: an invalid or stale basis triggers a
//!    deterministic repair or crash basis without compromising soundness.
//! 3. Any problem data exceeding `i64` safe bounds escalates explicitly through
//!    exact fallback/error paths rather than truncating coefficients.
//! 4. Strong-branching and heuristic probes restore prior bounds and basis state
//!    exactly and respect their inner `BudgetCap` without mutating global cuts.
//!
//! # References
//!
//! - H. M. Markowitz (1957), "The Elimination Form of the Inverse and Its Application
//!   to Linear Programming", *Management Science*.
//! - J. D. Dixon (1982), "Exact Solution of Linear Equations Using *p*-adic
//!   Expansions", *Numerische Mathematik*.
//! - D. L. Applegate, W. Cook, S. Dash, and D. G. Espinoza (2007), "Exact Solutions
//!   to Linear Programming Problems", *Operations Research Letters*.
