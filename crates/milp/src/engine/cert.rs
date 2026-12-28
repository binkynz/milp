//! Engine Layer 3: Unified exact certificate DAG and VIPR 1.0 proof emitter.
//!
//! # Layer & Allowed Imports
//!
//! - **Layer**: 3 (independent sibling; no lateral imports of `presolve`, `cuts`, `sym`, or `heur`).
//! - **Allowed imports**: `milp-exact`, `milp-core`, `milp-format` (when `vipr` is
//!   enabled), `policy`, `lp`, `domain`. Cross-subsystem derivation records are
//!   supplied through shared types or `search` coordination.
//!
//! # Role
//!
//! Consolidates proof construction directly inside the solver engine as a single
//! exact derivation DAG covering leaves (exact LP dual bounds and Farkas rays),
//! cutting planes, bound tightenings, conflict clauses, symmetry arguments,
//! branching splits, presolve remapping, and parallel subtree stitching. Emits
//! self-contained VIPR 1.0 certificates verifiable independently by `milp-format`.
//!
//! # Core Types
//!
//! - `CertDag`: append-only directed acyclic graph of exact derived inequalities
//!   with canonical indexing and assumption tracking.
//! - `DerivRule`: exact justification node (`Input`, `LinearCombination`,
//!   `ChvatalGomory` / rounding, `Assumption`, `Unsplit`, or `PresolveRemap`).
//! - `LeafCert`: certified LP dual/Farkas leaf proof closing an open branch node.
//! - `SubtreeCert`: detached proof fragment produced by a parallel worker epoch
//!   and stitched deterministically by the coordinator.
//! - `ViprEmitter`: feature-gated streaming serializer lowering `CertDag` into the
//!   shared `milp-format` VIPR 1.0 proof IR.
//!
//! # Invariants
//!
//! 1. **Assumption hygiene**: every inequality derived under temporary branching
//!    bounds tracks its exact assumption set; the final root infeasibility or
//!    optimality conclusion has an empty assumption set.
//! 2. **Exact linear/rounding checks**: linear combinations and integrality
//!    rounding steps are constructed and verified in exact `Rational` arithmetic
//!    from `milp-exact`—no floating-point multipliers enter the DAG.
//! 3. **Deterministic stitching**: merging `SubtreeCert` fragments from parallel
//!    workers orders nodes by canonical tree-path identifiers so emitted proofs
//!    are bit-identical across thread counts.
//! 4. **Zero-cost opt-out**: when proof emission is disabled, proof-recording hooks
//!    short-circuit without allocating DAG nodes.
//!
//! # References
//!
//! - K. K. H. Cheung, A. Gleixner, and D. E. Steffy (2017), "Verifying Integer
//!   Programming Results", *IPCO 2017*.
