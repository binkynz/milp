//! Engine Layer 3: Exact symmetry detection, orbits, and symmetry breaking.
//!
//! # Layer & Allowed Imports
//!
//! - **Layer**: 3 (independent sibling; no lateral imports of `presolve`, `cuts`, `heur`, or `cert`).
//! - **Allowed imports**: `milp-exact`, `milp-core`, `policy`, `lp`, `domain`.
//!
//! # Role
//!
//! Detects exact formulation symmetries via colored bipartite graph automorphisms,
//! computes variable orbits and generating permutations, and applies sound
//! symmetry-breaking techniques (orbital fixing and lexicographic/orbitope
//! inequalities) while preserving certificate soundness.
//!
//! # Core Types
//!
//! - `SymmetryGroup`: generating set of exact variable permutations leaving the
//!   problem objective, variable types, bounds, and constraint multiset invariant.
//! - `OrbitPartition`: canonical union-find partition of variables into symmetry
//!   orbits with deterministic minimum-index orbit representatives.
//! - `SymmetryBreaker`: emits exact orbital fixings or valid symmetry-handling
//!   constraints (orbisacks, symresacks, or lexicographic leader constraints) with
//!   explicit justification metadata.
//!
//! # Invariants
//!
//! 1. **Exact color equivalence**: graph vertex colors encode exact rational
//!    coefficients, bounds, objective terms, constraint senses, and variable
//!    integrality—never rounded floating-point hashes.
//! 2. **Generator verification**: every discovered generator is explicitly checked
//!    to permute constraints, coefficients, RHS values, bounds, and objective
//!    identically before entering `SymmetryGroup`.
//! 3. **Sound coexistence with cuts and proofs**: symmetry reductions are gated on
//!    exact compatibility with proof emission so `cert` can justify every pruned
//!    symmetric branch or orbital fixing without leaving unverified gaps.
//! 4. **Deterministic work bounds**: partition refinement and backtracking search
//!    enforce strict `Work` caps and canonical cell-selection order.
//!
//! # References
//!
//! - F. Margot (2010), "Symmetry in Integer Linear Programming", in *50 Years of
//!   Integer Programming 1958–2008*.
//! - J. Ostrowski, J. Linderoth, F. Rossi, and S. Smriglio (2011), "Orbital
//!   Branching", *Mathematical Programming*.
//! - C. Hojny and M. E. Pfetsch (2019), "Polytopes Associated with Symmetry
//!   Handling", *Mathematical Programming*.
