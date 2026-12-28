# Architecture

`milp` is a pure safe Rust, deterministic, exact LP and MILP solver designed for verifiable optimization and `wasm32` portability. Every module's `//!` rustdoc serves as its living subsystem specification; this document captures the cross-crate invariants and layering rules.

## Workspace Layout

Six published crates form a strict acyclic dependency graph:

```text
milp-exact          (arbitrary/exact arithmetic primitives; zero default deps)
    │
    ▼
milp-core           (canonical model IR, typed indices, Work/BudgetCap, policy)
    │
    ├──────────────────┐
    ▼                  ▼
milp-format        milp-simplex   (exact/hybrid LP engine, basis, Farkas rays)
(MPS/LP/VIPR I/O)      │
    │                  ▼
    │                milp         (MILP engine, presolve, cuts, search, certs)
    │                  │
    └────────┬─────────┘
             ▼
          milp-cli                (command-line interface, auto multi-core)
```

Supporting unpublished crates and standalone sub-projects:

- `crates/milp-testkit` — shared test generators, property helpers, and certificate oracles (dev-only).
- `crates/milp-bench` — reproducible benchmark harness and regression diffing.
- `fuzz/` — independent `cargo-fuzz` workspace covering parsing, LP, MILP, cuts, presolve, determinism, and VIPR proofs.
- `tools/dylint/` — workspace-specific Dylint lint library enforcing architectural and vocabulary rules.
- `examples/wasm/` — browser/WebAssembly demo targeting `wasm32-unknown-unknown`.

Boundary rules enforced by `just check-boundaries`:

- `milp-exact` has zero default dependencies.
- `milp-core` and `milp-simplex` do not depend on `num-bigint`, `flate2`, `serde`, or `clap`.
- `milp` default features exclude `milp-format`, `serde`, `clap`, `tracing`, `num-bigint`, and `flate2`.
- Published crates never list `milp-testkit` or `milp-bench` as normal dependencies.

## `milp::engine` Downward DAG

Inside `milp`, dependencies strictly flow downward:

```text
policy -> lp -> domain -> { presolve, cuts, sym, heur, cert } -> search -> api -> lib.rs
```

- `policy` — immutable `SolverPolicy` configuration, tolerances, and feature toggles.
- `lp` — adapter from model/domain views to `milp-simplex`, managing warm starts and exact verification.
- `domain` — single-owner bound storage, activity tracking, propagation queue, and trail rollback.
- `{ presolve, cuts, sym, heur, cert }` — independent sibling subsystems that read/propose through explicit domain and context interfaces without depending on each other laterally.
- `search` — branch-and-bound coordinator, node selection, branching rules, and deterministic worker execution.
- `api` — safe, macro-free public builder and result surface re-exported from `lib.rs`.

## Three-Tier Context Hierarchy

State is scoped into three strict ownership tiers:

1. `Arc<SolverPolicy>` — read-only, shared across an entire solve and all workers.
2. `MipContext` — solve-scoped shared immutable model representation (`CompiledModel`), global incumbent/cutoff coordination, and budget accounting.
3. `LevelSession` — mutable per-level / per-worker execution state owning local LP sessions, scratch arenas, and domain trails.

### Single-Owner Core Structures

- `CompiledModel` owns the canonical, immutable constraint matrix, objective tiers, variable metadata, and column index maps produced after validation/presolve.
- `DomainEngine` is the single owner of variable bound intervals (`Interval` over `Endpoint`), constraint activity bounds, and reversible trail entries during search. No sibling module mutates bounds directly; proposals flow through `DomainEngine`.

## Deterministic Work Accounting

Wall-clock time never controls algorithmic decisions, cut limits, or branching. Instead:

- `Work` — monotonically increasing deterministic cost unit.
- `WorkMark` — snapshot used to compute delta work across a phase or subproblem.
- `Ops` — fine-grained operation counter rolled up into `Work`.
- `BudgetCap` — deterministic per-phase or per-solve work allowance.
- `StopCap` — cooperative stop condition combining budget exhaustion, iteration limits, and external cancellation.

## Unified `W = 1..N` Execution

A single coordinator design serves both sequential and parallel solves:

- **Library default (`W = 1`):** runs inline on the caller's thread with zero thread spawning and zero runtime overhead.
- **CLI default (`W = auto`):** selects deterministic worker count based on available hardware parallelism.
- **No external async/parallel runtimes:** `rayon` and `tokio` are banned in `deny.toml`; determinism is guaranteed for every fixed `W`.

## `wasm32` Portability Boundary

All five library crates (`milp-exact`, `milp-core`, `milp-format`, `milp-simplex`, `milp`) compile cleanly for `wasm32-unknown-unknown --no-default-features`:

- Optional capabilities (`threads`, `fs`, `tracing`, `serde`) are strictly feature-gated.
- Long-running loops poll a cooperative `CancelToken` hook rather than relying on OS signals or background watchdogs.
- Wall-clock methods (`Instant::now`, `SystemTime::now`) are denied workspace-wide via `clippy.toml`.

## Observability (`tracing` & OpenTelemetry)

Library crates emit structured, dot-namespaced `tracing` spans strictly behind the opt-in `feature = "tracing"` flag (off by default and WASM-safe):

- **Span names:** `milp.solve`, `milp.presolve`, `milp.root_lp`, `milp.cut_round`, `milp.heur`, `milp.epoch`, `milp.submip`, and `milp.cert`.
- **Granularity:** emitted at coarse lifecycle boundaries only, never inside inner simplex pivot loops.
- **Deterministic attributes:** spans carry strictly deterministic fields (`work`, `nodes`, `cuts_added`, `dual_bound`, `primal_bound`, `status`) with zero wall-clock reads.
- **Dependency hygiene:** library crates carry zero `opentelemetry` or `tokio` dependencies. Downstream applications attach `tracing-opentelemetry` directly; `milp-cli` may optionally expose an `otel` exporter feature.

## Verification Strategy

- **Unit & property tests:** deterministic `nextest` runs under `profile.ci` with debug assertions and overflow checks enabled.
- **Fuzzing:** standalone `fuzz/` crate validating LP/MILP exactness, cut validity, presolve replay, parallel determinism, and proof verification.
- **Model checking:** concurrency and epoch/lifecycle state machines are verified with Stateright models.
- **Bounded verification:** critical exact-arithmetic and indexing invariants are checked with Kani harnesses.
- **Proof certificates:** MILP/LP outcomes can emit independently verifiable VIPR-style derivation certificates over exact rationals.

## Specification Convention

Every module's top-level `//!` rustdoc states its invariants, ownership rules, complexity expectations, and failure modes. `just doc` builds with `RUSTDOCFLAGS="-D warnings"` and `--document-private-items`, making internal documentation part of CI.

## Academic References

Algorithms are implemented from clean-room mathematical derivations grounded in published literature:

- Dantzig, G. B. *Linear Programming and Extensions* (simplex method, revised form).
- Forrest, J. J. H., & Tomlin, J. A. *Updated triangular factors of the basis* (LU updates).
- Gomory, R. E. *Outline of an algorithm for integer solutions to linear programs* (cutting planes).
- Chvátal, V. *Edmonds polytopes and a hierarchy of combinatorial problems* (Chvátal-Gomory cuts).
- Achterberg, T. *Constraint Integer Programming* (branch-and-bound, presolve, strong/pseudocost branching, conflict analysis).
- Cheung, K. K. H., Gleixner, A., & Steffy, D. E. *Verifying Integer Programming Results* (VIPR certificate format and exact verification).
- Ostrowski, J., Linderoth, J., Rossi, F., & Smriglio, S. *Orbital branching* (symmetry breaking).
- Margot, F. *Symmetry in Integer Linear Programming* (isomorphism pruning and orbit handling).
