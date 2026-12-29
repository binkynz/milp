//! Engine Layer 3: Exact proof-emitting presolve and invertible postsolve.
//!
//! # Layer & Allowed Imports
//!
//! - **Layer**: 3 (independent sibling; no lateral imports of `cuts`, `sym`, `heur`, or `cert`).
//! - **Allowed imports**: `milp-exact`, `milp-core`, `policy`, `lp`, `domain`.
//!
//! # Role
//!
//! Simplifies the exact problem instance prior to root relaxation and search while
//! recording an invertible postsolve journal. Supports exact reconstruction of
//! original-space primal solutions and exact remapping/derivation of reduced-space
//! certificates back into original-space VIPR 1.0 proofs.
//!
//! # Core Types
//!
//! - `PresolveResult`: reduced `Problem`, variable/constraint index bijection,
//!   exact objective offset, and postsolve journal (or direct exact outcome when
//!   presolve proves optimality, infeasibility, or unboundedness).
//! - `PostsolveJournal`: ordered stack of exact reversible reduction records.
//! - `ReductionRecord`: typed algebraic record (singleton row, forcing row,
//!   dominated row/column, doubleton substitution, fixed variable, coefficient
//!   strengthening, parallel row/column merge, scaling/GCD normalization, probing
//!   implication, or implied-bound tightening).
//! - `PresolveStats`: deterministic counts of applied reductions per pass.
//!
//! # Invariants
//!
//! 1. Every reduction preserves exact feasibility and objective equivalence over
//!    the rationals and integers: for any reduced-space primal point `x'`,
//!    `postsolve(x')` satisfies all original constraints with identical objective
//!    value (accounting for exact offset).
//! 2. Coefficient scaling and GCD tightening for integer rows compute exact
//!    `floor(rhs / gcd)` only when all active variables in the row are integral
//!    and never drop nonzero terms.
//! 3. Doubleton substitutions verify exact integrality preservation or retain
//!    necessary integrality constraints; substitutions that could introduce
//!    fractional rounding drift are rejected.
//! 4. Each `ReductionRecord` carries enough exact metadata for `cert` to emit a
//!    sound proof derivation connecting reduced and original constraints.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994), "Preprocessing and Probing Techniques for Mixed
//!   Integer Programming Problems", *ORSA Journal on Computing*.
//! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, and D. Weninger (2020),
//!   "Presolve Reductions in Mixed Integer Programming", *INFORMS Journal on
//!   Computing*.
