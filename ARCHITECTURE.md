# Architecture

This document maps the 7-crate `milp` workspace and standalone `bench/` harness: crate dependency
boundaries, uniform two-level layout, deterministic `DetClock` accounting, native `Problem` IR,
exact-vs-steering invariants, consolidated LP/MIP subsystems, and verification tiers. Detailed
algorithms and academic citations live in each module's `//!` rustdoc (no `docs/` tree exists).

## Crate Dependency Graph

```text
Published crates (6):
  milp-exact (default: zero deps; optional `bigint`)
     └──▶ milp-core (default: zero `bigint`/`milp-simplex`/`milp-format`; optional `bigint`)
             ├──▶ milp-simplex (depends on `milp-exact`, `milp-core` default, `thiserror`)
             ├──▶ milp-format (depends on `milp-exact/bigint`, `milp-core/bigint`, `flate2`; optional `vipr`)
             └──▶ milp-mip (depends on `milp-exact/bigint`, `milp-core/bigint`, `milp-simplex`; optional `serde`, `vipr` -> `milp-format/vipr`)
                    └──▶ milp (facade over `milp-exact`, `milp-core`, `milp-simplex`, `milp-mip`; optional `mps`, `vipr`, `num-rational-interop`)

Unpublished workspace packages (`publish = false`):
  milp-cli (`crates/milp-cli`)    ──▶ milp (`mps`, `vipr`, `num-rational-interop`), milp-exact/bigint, milp-format/vipr, clap, serde_json
  milp-bench (`bench/`)           ──▶ milp (`mps`, `num-rational-interop`), milp-core/bigint, milp-exact/bigint, milp-format/vipr, clap, flate2, serde*
  milp-microbench (`microbench/`) ──▶ Criterion microbenchmarks over exact math, simplex kernels, and cut separation
  fuzz/ (excluded workspace)      ──▶ 8 structure-aware `libFuzzer` targets (`mps_parse`, `lp_exact`, `milp_exact`, `cut_validity`, `vipr_verify`, `presolve_replay`, `parallel_determinism`, `anytime_contract`)
```

Published crates share one workspace version with exact `=` internal pins and release in dependency
order: `milp-exact`, `milp-core`, `milp-simplex`, `milp-format`, `milp-mip`, `milp`.

## Crate Responsibilities

- **`milp-exact`**: Checked 384-bit (`wide`) and 3,584-bit (`vast`) integers, Jebelean exact
  division (`integer`), and 384-bit rationals (`value`) with zero default external dependencies;
  `bigint` adds `number::Rational`, `decimal::Decimal`, dyadic `rational`, multi-prime Dixon
  reconstruction (`dixon`), and sparse rational Markowitz solving (`linear`).
- **`milp-core`**: Pure `domain` bounds, dense typed-key `index` tables, `invariant` errors,
  `row_origin`, `DetClock` (`clock`), and bounded `ThreadPool` (`exec`) under zero-`bigint`
  defaults; `bigint` adds `raw::RawModel`, exact `scale::Rescale`, immutable `Problem` IR
  (`problem`), coordinate `space` / `Validity`, exact `proof`, and `check`.
- **`milp-simplex`**: Consolidated dual simplex LP session engine (`model`, `policy`, `session`,
  `solve`, `bound`, `cert`, `presolve`, `counter`) over `milp-core` defaults and `milp-exact`,
  with zero `num-bigint` or `milp-format` dependencies.
- **`milp-format`**: Exact decimal-preserving `.mps`/`.mps.gz` parsing, writing, deterministic
  permutation, `RawModel` conversion, and direct `Problem` IR lowering (`mps`), exact `.sol`/`.json`
  codecs (`sol`), and optional VIPR 1.0 formatting, hashing, and checking (`vipr`).
- **`milp-mip`**: Unified MILP engine organizing `policy`, `kernel`, `lp_bridge`, `presolve`,
  `symmetry`, `cuts`, `branch`, `heur`, `search`, and `cert` without `milp-format` in default
  features.
- **`milp`**: Thin caller-facing facade exposing `model`, `options`, `outcome`, `lp`, `exact`,
  `exec`, `lazy`, `check`, `certificate`, and optional `mps`/`vipr`/`num-rational-interop`. Pure LPs
  dispatch straight to `milp-simplex` with zero branch-and-bound overhead. Default features exclude
  `milp-format`, `flate2`, `serde`, `clap`, `rayon`, and `tokio`.
- **`milp-cli`** *(unpublished)*: `milp` binary providing `solve`, `check`, and `verify`.
- **`bench/`** *(unpublished)*: Standalone `milp-bench` runner, SHA-256 manifests (`netlib`,
  `miplib`), deterministic `multilevel` OR generator, curated `canary` suite, `--phases-out`
  telemetry, and paired regression gates.

## Kernel Architecture

- **Uniform 2-level module layout:** Every crate uses `src/<subsystem>.rs` plus
  `src/<subsystem>/<module>.rs` with zero `mod.rs` files and zero 3rd-level nesting. Imports follow
  4-group module-level discipline (`std`, external, `milp_*` modules, `crate`/`super`) enforced by
  `scripts/check_imports.py`. Stateful components decompose cleanly into lifecycle structs.
- **`DetClock` & work accounting (`milp_core::clock`):** Worker clocks accumulate lock-free
  fixed-point sub-ticks (`2^20 = 1_048_576` sub-ticks per coarse tick; `1 WorkUnit = 2^10 = 1,024`
  sub-ticks) across 12 `CounterFamily` buckets. Algorithmic code only reads `ClockView` (never
  limits or wall-clock time). Nested `ClockFrame`s clamp `min(parent_deadline, now + own_cap)`
  using decimal-bucketed `QuantizedCap` ceilings to avoid cross-CPU float drift. Read-only and
  speculative probes enter `DummyClockGuard`, restoring the solver clock bit-for-bit on exit;
  barrier epochs flush `ClockDelta`s into `GlobalClock` in canonical `WorkerId` order.
- **Native `Problem` IR (`milp_core::problem`):** Preserves `Linear`, native `Indicator`
  (`ActiveOn::{Zero, One}`, `IndicatorMode::{If, OnlyIf, Iff}`), and native `Cardinality` rows
  end-to-end from `milp-format` and `milp::model` through `kernel`, `presolve`, `symmetry`,
  propagation, and exact checking, eliminating downstream pattern-matching heuristics.
- **Thin facade (`derive_policies`):** Minimal user-intent `options::Options` and
  `CertifiedOptions` map purely through exhaustive `#![deny(dead_code)]` `derive_policies` onto
  validated `MipPolicy` (`#![deny(dead_code)]`) and `SimplexPolicy` (`#![deny(dead_code)]`).
- **Consolidated `milp-simplex` & `lp_bridge`:** Sparse and L1-tiled dense LU factorization,
  steepest-edge/Devex pricing, windowed bound-flipping ratio tests, `i128` LP presolve, and
  `BoundEvalMode::{Each, Direct, Asked, SteeringOnly}` (`safe_direct()`, exact rational
  completion, non-dropping aux settlement) ensure every dual bound, Farkas proof, reduced cost, and
  ray is exact-certified.
- **Unified `milp-mip` subsystems:**
  - *`presolve`*: Six-phase native indicator resolution, generalized `O(k log k)` cardinality
    covering refutation, probing, parallel/dominance merging, substitutions, component decomposition,
    trivial block enumeration, lossless `Postsolve`, and `Replay` checking.
  - *`symmetry`*: Tolerance-free colored bipartite automorphism search splitting moved columns into
    orbitopal, static `Omega`-lex, and work-capped dynamic orbital fixing, guarding 1-UIP learning
    against symmetry taint.
  - *`cuts`*: Nine exact cut families (`Knapsack`, `Mir`, `Clique`, `ZeroHalf`, `Flow`, `StrongCg`,
    `Gomory`, `Implied`, `Cglp`), smooth `CutLoopController` ROI scheduling, adaptive
    `TreeCutPolicy` bound-distance and regime gating, orthogonal `CutPool`, copy-on-write worker
    deltas, and derivation metadata.
  - *`heur`, `branch`, `search`, & `cert`*: 25 primal heuristic rule families (including
    8-arm ROI diving, live-node diving, Feasibility Pump 2.0, WalkSAT jump, set cover, and LNS
    sub-MIPs) steered by `HeurScheduler` (`SchedulerDelta` merges, cost-proportional cooldowns) and
    barrier `SearchRegime` weights, 1-UIP conflict
    clauses over reversible `Trail`s, per-node `NodeProbeCache` strong-branching reuse with S/L
    ramp and forgetting pseudocosts, gap-scaled `FrontierQueue` / `RestartMonitor` clairvoyant
    restarts, and barrier-synchronized `LexLevelCoordinator`. Multi-level solves decompose
    independent blocks, chain `Exact`/`Relative`/`Absolute`/`DropHold` rules, collapse optimal
    faces, and resolve trailing tie-breaks in exact arithmetic.
  - *Execution pools & parallel VIPR (`milp_core::exec`, `milp_mip::cert`)*: `ThreadPool` partitions
    work across persistent OS threads by `SolveId` with inline `WorkerId::MAIN` work-helping,
    `catch_unwind` isolation, and full task drain. Under `vipr`, workers record self-contained
    fragments using cached basis/dual/Farkas leaf hints before warm-started LP fallbacks, stitched
    at epoch barriers into an acyclic `ProofDag` independent of arrival order or cut eviction.

## Core Invariants

1. **Exact-vs-steering boundary:** Floating point (`f64`) steers LU pivots, pricing, cut scores,
   pseudocosts, and primal rounding only. Every feasible point, dual bound, cut, Farkas proof,
   recession ray, pruning decision, and VIPR line rests on exact integer or rational arithmetic.
2. **Strict prefix determinism:** Zero `HashMap` or `HashSet` anywhere (`BTreeMap`, `BTreeSet`,
   sorted `Vec`, dense `index::Vec`). Ties break by `f64::total_cmp` then canonical index.
   Algorithmic code never inspects `Instant` or `SystemTime`; wall-clock limits are external aborts.
3. **Memory safety & panic freedom:** `#![forbid(unsafe_code)]` workspace-wide; clippy denies
   `unwrap_used`, `expect_used`, `panic`, `indexing_slicing`, `cast_lossless`, and
   `checked_conversions` outside tests. Public options/outcomes are `#[non_exhaustive]` with
   domain-named enums and checked newtypes.
4. **Enforced crate boundaries:** Verified by `cargo tree` in CI — `milp-exact` default has zero
   deps; `milp-core` default has zero `num-bigint`/`milp-simplex`/`milp-format`; `milp-simplex` has
   zero `num-bigint`/`milp-format`; `milp-format` has zero `milp-simplex`/`milp-mip`; `milp-mip`
   default has zero `milp-format`; `milp` default has zero `milp-format`/`flate2`/`serde`/`clap`/
   `rayon`/`tokio`; and `milp-cli` has zero `proptest` or direct `milp-simplex`.

## Formal Verification & Verification Tiers

Five TLA+ specifications under `specs/` are model-checked with TLC via `./scripts/tla.sh`:
`ClockStackPrefix`, `PoolExecutionLifecycle`, `EpochCoordinator`, `LexHoldAndValidity`, and
`ViprTreeStitching`.

Local and CI checks run in tiers via `scripts/ci.sh`:
- `--fast`: repository hygiene (`diff -u README.md crates/milp/README.md`, `check_imports.py`),
  `fmt --check`, `clippy --all-targets --all-features`, and single workspace `profile.ci` test pass.
- `--docs-only`: hygiene, workspace rustdoc (`--all-features` and `--document-private-items`),
  workspace doctests, and optional-feature rustdoc/doctest matrix.
- Default (`./scripts/ci.sh`): adds per-crate default-feature test isolation, `cargo tree` boundary
  assertions, tarball hygiene, building & running all curated examples, and `cargo deny check`.
- `--with-tla` / `--with-nix`: adds TLC verification (`./scripts/tla.sh`) or `nix flake check`.
- Macro benchmarks (`milp-bench` in `bench/`): Netlib+Kennington (`109`), MIPLIB 2017 (`185`),
  `multilevel` OR (`22`), and Tier-1 `canary` (`~25`) with exact rational checking, 12-phase
  `--phases-out` telemetry, and paired regression gates.
- Continuous fuzzing & microbenchmarks: eight `libFuzzer` targets (`fuzz/`) and Criterion kernels
  (`microbench/exact_math.rs`, `microbench/simplex_kernels.rs`, `microbench/cut_separation.rs`).
- Lockstep publishing: all six published crates share the workspace version and publish in
  dependency order (`milp-exact` → `milp-core` → `milp-simplex` → `milp-format` → `milp-mip` →
  `milp`).
