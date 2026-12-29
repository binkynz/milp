# Architecture

`milp` is a pure safe Rust, deterministic, exact LP and MILP solver designed for verifiable optimization and `wasm32` portability. Every module's `//!` rustdoc serves as its living subsystem specification; this document captures the cross-crate invariants and layering rules, marking implemented vs. planned subsystems explicitly.

## Workspace Layout

Six published crates form a strict acyclic dependency graph:

```text
milp-exact          (exact arithmetic primitives; zero default deps)          [implemented]
    │
    ▼
milp-core           (canonical model IR, indices, Work/BudgetCap, scaling)    [implemented]
    │
    ├──────────────────┐
    ▼                  ▼
milp-format        milp-simplex   (exact-certified LP engine & certs)         [implemented]
(MPS/.sol/VIPR)        │
    │                  ▼
    │                milp         (MILP engine: presolve/cuts/search/api)     [planned skeleton]
    │                  │
    └────────┬─────────┘
             ▼
          milp-cli                (CLI, auto multi-core)                      [planned skeleton]
```

Supporting unpublished crates and standalone sub-projects:

- `crates/milp-testkit` — shared IEEE-754 edge alphabets and deterministic multi-scale LP generators (dev-only) [implemented].
- `crates/milp-bench` — benchmark harness CLI [planned skeleton].
- `fuzz/` — independent `cargo-fuzz` workspace targeting MPS parsing/scaling and VIPR checking.
- `tools/dylint/` — 11 general, `dylint.toml`-driven Dylint lints enforcing architectural and invariant rules.
- `examples/wasm/` — browser/WebAssembly demo targeting `wasm32-unknown-unknown` [skeleton].

Boundary rules enforced by `just check-boundaries`:

- `milp-exact` has zero default dependencies.
- `milp-core` and default `milp-simplex` do not depend on `num-bigint`, `flate2`, `serde`, or `clap`.
- `milp` default features exclude `milp-format`, `clap`, `tracing`, `num-bigint`, and `flate2`.
- Published crates never list `milp-testkit` or `milp-bench` as normal dependencies.

## `milp::engine` Downward DAG *(planned — currently module stubs)*

Inside `milp`, dependencies strictly flow downward (enforced across library crates by Dylint `MODULE_LAYERS`):

```text
policy -> lp -> domain -> { presolve, cuts, sym, heur, cert } -> search -> api -> lib.rs
```

- `policy` — immutable configuration, tolerances, and feature toggles.
- `lp` — adapter from model/domain views to `milp-simplex`, managing warm starts and exact verification.
- `domain` — single-owner bound storage, activity tracking, propagation queue, and trail rollback.
- `{ presolve, cuts, sym, heur, cert }` — independent sibling subsystems without lateral imports.
- `search` — branch-and-bound coordinator, node selection, branching rules, and deterministic worker execution.
- `api` — safe, macro-free public builder and result surface re-exported from `lib.rs`.

## Cross-Crate `MODULE_LAYERS` Tables

Dylint `MODULE_LAYERS` reads per-crate layer tables from `dylint.toml`, enforces downward module ordering, and rejects unclassified non-test top-level modules across all configured library crates:

- `milp_exact` (same-rank allowed): `{integer, wide, vast, dyadic, value, rational, decimal}(0) <- algebra(1) <- {elim, linear}(2)`.
- `milp_core` (same-rank allowed): `{invariant, units, rng, index}(0) <- util(1) <- {coord, domain, sparse, row_origin}(2) <- {clock, exec, pacing}(3) <- {raw, problem, scale, space}(4) <- {proof, check}(5)`.
- `milp_format` (strictly downward, zero lateral codec coupling): `error(0) <- limit(1) <- {mps, sol, vipr}(2)`.
- `milp` (strictly downward): `policy(0) <- lp(1) <- domain(2) <- {presolve, cuts, sym, heur, cert}(3) <- search(4) <- api(5)`.
- `milp_simplex` (coarse 5-tier DAG, same-rank allowed; `engine` prefix for `scale`, `bound`, `factor`, `state`, `kernel`, `phase`, `presolve`, `primal`, `dual`, `barrier`, `crossover`, `sifting`, root modules for the rest): `{error, counter, slot, policy}(0) <- {model, scale, bound}(1) <- {cert, factor, state, kernel, phase}(2) <- {presolve, primal, dual, barrier, crossover, sifting}(3) <- {outcome, solve, session}(4)`.

## Deterministic Work Accounting

Wall-clock time never controls algorithmic decisions, cut limits, or branching. Instead:

- `Work` — monotonically increasing deterministic cost unit.
- `WorkMark` — snapshot used to compute delta work across a phase or subproblem.
- `Ops` — fine-grained operation counter rolled up into `Work`.
- `BudgetCap` — deterministic per-phase or per-solve work allowance.
- `StopCap` — cooperative stop condition combining budget exhaustion, iteration limits, and external cancellation.

## Unified `W = 1..N` Execution

- **Library default (`W = 1`):** runs inline on the caller's thread with zero thread spawning.
- **No external async/parallel runtimes:** `rayon` and `tokio` are banned in `deny.toml`; determinism is guaranteed for every fixed `W`.

## `wasm32` Portability Boundary

All five library crates (`milp-exact`, `milp-core`, `milp-format`, `milp-simplex`, `milp`) compile cleanly for `wasm32-unknown-unknown --no-default-features`:

- Optional capabilities (`threads`, `fs`, `tracing`, `bigint`) are strictly feature-gated.
- Long-running loops poll a cooperative `CancelToken` rather than OS signals or background watchdogs.
- Wall-clock methods (`Instant::now`, `SystemTime::now`) are denied workspace-wide via `clippy.toml`.

## Observability (`tracing`)

Library crates gate structured `tracing` support behind the opt-in `feature = "tracing"` flag (off by default, WASM-safe). Currently `milp-core` emits diagnostic `tracing::error!` events on invariant/pool failures; coarse lifecycle spans (`milp.*`) will be added alongside the `milp::engine` implementation.

## Verification Strategy

- **Unit & property tests:** deterministic `nextest` runs under `profile.ci` with debug assertions and overflow checks enabled (`PROPTEST_CASES` 32 fast / 128 ci / 1024 stress).
- **Differential oracles:** `milp-exact` / `milp-core` exact-model checks plus `milp-simplex` multi-scale differential tests across all LP methods and presolve modes.
- **State-machine model checking:** sequential lifecycle models verified with Stateright (`clock_model`, `hold_validity_model`).
- **Fuzzing:** standalone `fuzz/` workspace targeting MPS parsing/scaling and VIPR proof checking.
- **Proof certificates:** exact optimality, Farkas, and unbounded ray certificates in `milp-simplex`; unified VIPR 1.0 proof IR and checker in `milp-core` / `milp-format`.

## Specification Convention

Every module's top-level `//!` rustdoc states its invariants, ownership rules, complexity expectations, and failure modes. `just doc` builds with `RUSTDOCFLAGS="-D warnings"` and `--document-private-items`, making internal documentation part of CI.
