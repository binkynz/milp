//! Engine Layer 3: Cutting-plane separation, exact verification, and cut pool.
//!
//! # Layer & Allowed Imports
//!
//! - **Layer**: 3 (independent sibling; no lateral imports of `presolve`, `sym`, `heur`, or `cert`).
//! - **Allowed imports**: `milp-exact`, `milp-core`, `policy`, `lp`, `domain`.
//!
//! # Role
//!
//! Separates valid linear inequalities from fractional LP optima, converts every
//! candidate cut to exact bounded-denominator rational/integer form, verifies
//! soundness against the generating base rows and bounds, scores and filters cuts
//! for orthogonality and efficacy, and manages aging in the shared cut pool.
//!
//! # Cut Families
//!
//! - **Gomory mixed-integer (GMI) cuts** from simplex tableau rows.
//! - **Mixed-integer rounding (MIR) / c-MIR cuts** from row aggregations.
//! - **Lifted knapsack cover inequalities** on binary packing/cover rows.
//! - **Lifted flow-cover inequalities** on mixed binary single-node flow sets.
//! - **Zero-half (`{0, 1/2}`) Chvátal-Gomory cuts** over parity systems.
//! - **Clique and implication cuts** sourced from the Layer 2 `ConflictGraph`.
//! - **Implied-bound cuts** coupling continuous and binary variables.
//!
//! # Core Types
//!
//! - `Cut`: exact normalized linear inequality paired with its `CutDerivation`.
//! - `CutDerivation`: structured proof recipe (base row multipliers, bound
//!   substitutions, rounding/MIR/lifting parameters) consumed by sibling `cert` via `search`.
//! - `CutPool`: deterministic storage enforcing canonical deduplication, aging,
//!   activity tracking, and bounded memory footprint.
//! - `CutScore`: efficacy `violation / ||a||_2`, normalized parallelism, objective
//!   parallelism, and integer-support metrics for deterministic selection.
//!
//! # Invariants
//!
//! 1. **Exact soundness before admission**: a cut is admitted to the LP or cut pool
//!    only after its `CutDerivation` verifies exactly over the source rows and
//!    valid bounds (local or global).
//! 2. **Scope discipline**: locally valid cuts carry the exact node depth / domain
//!    guard and are never promoted to the global pool.
//! 3. **Determinism**: separator invocation order, row ordering, and cut-selection
//!    tie-breaks use canonical indices and deterministic scoring.
//! 4. **Safe scaling**: rational-to-integer conversion bounds denominator growth
//!    and rejects numerically extreme cuts instead of risking overflow or stalling
//!    exact simplex factorization.
//!
//! # References
//!
//! - R. E. Gomory (1960), "An Algorithm for the Mixed Integer Problem", RAND
//!   Report RM-2597.
//! - A. Caprara and M. Fischetti (1996), "{0, 1/2}-Chvátal-Gomory Cuts",
//!   *Mathematical Programming*.
//! - Z. Gu, G. L. Nemhauser, and M. W. P. Savelsbergh (1998), "Lifted Cover
//!   Inequalities for 0-1 Integer Programs: Computation", *INFORMS Journal on
//!   Computing*.
//! - Z. Gu, G. L. Nemhauser, and M. W. P. Savelsbergh (1999), "Lifted Flow Cover
//!   Inequalities for Mixed 0-1 Integer Programs", *Mathematical Programming*.
//! - H. Marchand and L. A. Wolsey (2001), "Aggregation and Mixed Integer Rounding
//!   to Solve MIPs", *Operations Research*.
