//! Engine Layer 0: Determinism, pacing, budget schedules, and telemetry policy.
//!
//! # Layer & Allowed Imports
//!
//! - **Layer**: 0 (lowest internal layer).
//! - **Allowed imports**: `milp-exact`, `milp-core`.
//!
//! # Role
//!
//! Centralizes every tuning knob, work-unit budget slice, tie-breaking rule, and
//! deterministic pacing schedule consumed by higher engine layers. Isolating policy
//! constants and formulas here prevents hidden wall-clock dependencies from leaking
//! into algorithmic kernels.
//!
//! # Core Types
//!
//! - `SearchPolicy`: immutable validated configuration derived from public options.
//! - `PhaseBudget`: role-typed work-unit allocations for root processing, presolve,
//!   cut rounds, symmetry detection, primal heuristics, and strong branching.
//! - `PacingState`: deterministic counters governing cut-round stalling, heuristic
//!   frequency, restart thresholds, and progress callbacks.
//! - `TelemetryEvent`: structured `tracing`-gated diagnostic snapshots emitted at
//!   deterministic work boundaries.
//!
//! # Invariants
//!
//! 1. No wall-clock reads, OS entropy, or hash-map iteration order influence any
//!    policy decision or tie-break.
//! 2. Every inner sub-solve budget is derived monotonically from the enclosing
//!    `ClockStack` frame so child allocations never exceed the parent cap.
//! 3. All floating-point scoring constants (if any) are used solely for ordering
//!    and never affect exact feasibility, optimality, or proof soundness.
//!
//! # Scheduling Design
//!
//! - **Work-unit pacing**: component effort is metered against exact `Work` deltas
//!   rather than elapsed milliseconds. Heuristic effort scales as a bounded fraction
//!   of cumulative LP work `W_lp` (for example, `W_heur <= alpha * (W_lp + W_base)`),
//!   guaranteeing progress even on hard dual-bound instances.
//! - **Stall detection**: root cut rounds terminate when normalized dual-bound
//!   improvement `(d_new - d_old) / max(1, |d_old|)` remains below a deterministic
//!   threshold for a fixed consecutive round window.
