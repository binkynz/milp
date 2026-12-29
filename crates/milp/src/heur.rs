//! Engine Layer 3: Deterministic primal heuristics and LNS neighborhoods.
//!
//! # Layer & Allowed Imports
//!
//! - **Layer**: 3 (independent sibling; no lateral imports of `presolve`, `cuts`, `sym`, or `cert`).
//! - **Allowed imports**: `milp-exact`, `milp-core`, `policy`, `lp`, `domain`.
//!   Cross-subsystem inputs (such as reduced models or active cuts) are supplied
//!   through `milp-core`, `domain`, or `search` coordination.
//!
//! # Role
//!
//! Finds high-quality feasible integer solutions early to tighten the primal cutoff
//! bound, improve reduced-cost fixing, and accelerate proof pruning across the
//! branch-and-cut tree. Every candidate solution is checked exactly before it is
//! accepted as an incumbent.
//!
//! # Heuristic Families
//!
//! - **Rounding & shift-and-propagate**: lock-count rounding and exact propagation
//!   repair at the root and selected nodes.
//! - **Guided diving**: coefficient, fractional, and vector-length dives using
//!   warm-started, work-capped `lp` probes with reversible `domain` trails.
//! - **Feasibility pump**: alternating LP projection and rounding iterations with
//!   deterministic perturbation to escape cycles.
//! - **Large-neighborhood search (LNS)**: RINS, local branching, and crossover
//!   sub-problems solved with strict recursive depth and `ClockStack` work caps.
//!
//! # Core Types
//!
//! - `HeuristicSchedule`: deterministic cadence derived from `policy` work ratios.
//! - `CandidateSolution`: exact primal assignment paired with its exact objective
//!   value prior to incumbent admission.
//! - `HeuristicReport`: deterministic outcome (`Found`, `NoSolution`, or
//!   `BudgetExhausted`) and exact work consumed.
//!
//! # Invariants
//!
//! 1. **Exact incumbent admission**: no heuristic solution updates the incumbent
//!    unless every original/reduced constraint, variable bound, and integrality
//!    requirement is verified in exact arithmetic.
//! 2. **Bounded recursive overhead**: LNS sub-problems receive a strictly smaller
//!    `ClockStack` budget, disable nested LNS recursion, and never exceed their
//!    allocated work cap.
//! 3. **Zero state leakage**: heuristic probes never leave mutated bounds, basis
//!    entries, or local cuts in the caller's active search node.
//! 4. **Deterministic tie-breaking**: variable selection, rounding ties, and pump
//!    perturbations draw exclusively from `DeterministicRng` and canonical indices.
//!
//! # References
//!
//! - M. Fischetti and A. Lodi (2003), "Local Branching", *Mathematical
//!   Programming*.
//! - E. Danna, E. Rothberg, and C. Le Pape (2005), "Exploring Relaxation Induced
//!   Neighborhoods to Improve MIP Solutions", *Mathematical Programming*.
//! - M. Fischetti, F. Glover, and A. Lodi (2005), "The Feasibility Pump",
//!   *Mathematical Programming*.
