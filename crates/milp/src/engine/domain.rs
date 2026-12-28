//! Engine Layer 2: Exact bound propagation, reversible trail, and conflict graph.
//!
//! # Layer & Allowed Imports
//!
//! - **Layer**: 2.
//! - **Allowed imports**: `milp-exact`, `milp-core`, `policy`, `lp`.
//!
//! # Role
//!
//! Maintains exact variable lower/upper bounds along the active search path,
//! performs iterative feasibility-based bound tightening (FBBT) using exact
//! overflow-safe row activities, tracks binary implication and clique graphs, and
//! records exact reason descriptors for every derived tightening or empty domain.
//!
//! # Core Types
//!
//! - `DomainStore`: active variable bounds, integrality flags, and exact min/max
//!   constraint activity bounds with incremental updates.
//! - `Trail` / `TrailMark`: reversible undo stack allowing `O(1)` checkpointing
//!   and exact backtracking across dives, probing, and branch-and-bound nodes.
//! - `BoundReason`: exact justification pointing to the originating constraint,
//!   binary implication, branching decision, or conflict clause.
//! - `ConflictGraph`: binary implication graph (`x_i = v => x_j = w`) and packed
//!   clique storage supporting transitive closure and fast clique separation.
//! - `PropOutcome`: `Consistent { tightenings }` or `Infeasible { reason }`.
//!
//! # Invariants
//!
//! 1. Tightened bounds are always sound over exact arithmetic:
//!    - For integer variable `x_j` with `a_{ij} > 0` in `sum_k a_{ik} x_k <= b_i`:
//!      `x_j <= floor((b_i - min_activity_{k != j}) / a_{ij})`.
//!    - Activity bounds widen to exact vast/bigint arithmetic whenever fixed-width
//!      accumulation could overflow; they never wrap or truncate.
//! 2. Backtracking to any `TrailMark` restores both variable bounds and cached
//!    row activities identically to their checkpoint state.
//! 3. Every fixing pushed onto the trail carries an explicit `BoundReason` so
//!    `search` (conflict analysis) and `cert` (VIPR emission) can reconstruct exact
//!    derivations without re-running propagation.
//! 4. Propagation queues process rows in deterministic canonical order bounded by
//!    configured work limits.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994), "Preprocessing and Probing Techniques for Mixed
//!   Integer Programming Problems", *ORSA Journal on Computing*.
//! - T. Achterberg (2007), "Conflict Analysis in Mixed Integer Programming",
//!   *Discrete Optimization*.
