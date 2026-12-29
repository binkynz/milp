//! Engine Layer 4: Deterministic branch-and-cut search coordinator.
//!
//! # Layer & Allowed Imports
//!
//! - **Layer**: 4 (highest internal engine layer; below `api` at layer 5).
//! - **Allowed imports**: `milp-exact`, `milp-core`, `policy`, `lp`, `domain`,
//!   `presolve`, `cuts`, `sym`, `heur`, `cert`.
//!
//! # Role
//!
//! Orchestrates the complete solve lifecycle: presolve, root relaxation and cut
//! rounds, symmetry setup, primal heuristics, reliability/pseudocost branching,
//! conflict analysis, open-node management, deterministic restarts, optional
//! work-epoch parallel tree exploration (`threads`-gated), cooperative cancellation,
//! exact postsolve, and final certificate emission.
//!
//! # Core Types
//!
//! - `SearchState`: global best incumbent, exact global dual bound, priority queue
//!   of open nodes, branching statistics, conflict clause database, and active
//!   `ClockStack` budget state.
//! - `TreeNode`: compact open-node descriptor storing local bound deltas, parent
//!   dual bound, warm-start `LpBasis`, depth, and canonical deterministic node ID.
//! - `BranchSelector`: hybrid pseudocost + reliability branching with work-capped
//!   strong-branching initialization and canonical variable-index tie-breaking.
//! - `ConflictAnalyzer`: extracts valid conflict clauses from exact propagation
//!   or LP infeasibility reasons to strengthen domain pruning across subtrees.
//! - `EpochCoordinator`: `threads`-gated deterministic parallel scheduler that
//!   dispatches fixed-work node batches and commits worker results in canonical
//!   epoch order for bit-identical outcomes regardless of thread scheduling.
//!
//! # Invariants
//!
//! 1. **Global dual bound soundness**: the reported dual bound is always the exact
//!    minimum (for minimization) over all open nodes' certified lower bounds and
//!    pruned subtree certificates; no node is pruned unless its certified bound
//!    dominates the verified incumbent or proves infeasibility.
//! 2. **Parallel determinism**: when `threads` is enabled, worker completion order
//!    never affects incumbent tie-breaking, branching decisions, cut admissions,
//!    or emitted certificate content; reductions commit strictly by canonical epoch
//!    and node ID.
//! 3. **Anytime cancellation**: hitting a `BudgetCap`, `StopCap`, or `CancelToken`
//!    halts cleanly at the next deterministic checkpoint and returns the valid
//!    dual bound and best exact incumbent discovered so far.
//! 4. **Zero panics on engine boundaries**: internal invariant violations surface
//!    as explicit `InvariantError` values rather than panicking.
//!
//! # References
//!
//! - T. Achterberg, T. Koch, and A. Martin (2005), "Branching Rules Revisited",
//!   *Operations Research Letters*.
//! - T. Achterberg (2007), "Conflict Analysis in Mixed Integer Programming",
//!   *Discrete Optimization*.
