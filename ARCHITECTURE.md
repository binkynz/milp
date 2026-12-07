# Architecture

This document gives a bird's-eye map of `milp`: how the 12 workspace crates fit together, where
the exact-vs-floating-point boundary lives, how deterministic parallel search and VIPR proof
stitching are structured, and which invariants hold everywhere. Detailed module designs and
academic citations live directly in each module's `//!` documentation rather than a separate
`docs/` tree.

## Crate Dependency Graph

```text
Published crates (9):
  milp-exact (default: zero deps; optional `bigint`)
     ├──▶ milp-core (default: zero `bigint`/`milp-simplex`/`milp-format`; optional `bigint`)
     │       ├──▶ milp-simplex (depends on `milp-exact`, `milp-core` default, `thiserror`)
     │       ├──▶ milp-format (depends on `milp-exact/bigint`, `milp-core/bigint`, `flate2`; optional `vipr`)
     │       └──▶ milp-lp (depends on `milp-exact/bigint`, `milp-core/bigint`, `milp-simplex`)
     │              ├──▶ milp-presolve (zero direct `milp-simplex`)
     │              ├──▶ milp-cuts (depends on `milp-lp`, `milp-simplex`; zero `milp-simplex` in public API)
     │              └──▶ milp-mip (depends on `milp-lp`, `milp-presolve`, `milp-cuts`; optional `vipr`, `serde`; zero direct `milp-simplex`)
     │                     └──▶ milp (public facade over `milp-exact`, `milp-core`, `milp-lp`, `milp-mip`; optional `mps`, `vipr`, `num-rational-interop`)

Unpublished workspace crates (3, `publish = false`):
  milp-testkit  ──▶ milp (all features), milp-lp, milp-cuts, milp-format/vipr, proptest, arbitrary
  milp-bench    ──▶ milp-lp, milp-mip (`serde`), milp-core (`bigint`), milp-exact (`bigint`), milp-format, milp-testkit, clap, flate2, num-*, serde, serde_json, thiserror
  milp-cli      ──▶ milp (`mps`, `vipr`, `num-rational-interop`), milp-format/vipr, milp-exact (`bigint`), clap, serde_json, thiserror (zero `milp-testkit`/`proptest`/`milp-core`/`milp-simplex`)
```

Published crates release together at a single workspace version (exact `=` internal pins) in
dependency order (`milp-lp` and `milp-mip` dev-depend on `milp-format`):
`milp-exact`, `milp-core`, `milp-simplex`, `milp-format`, `milp-lp`, `milp-presolve`, `milp-cuts`,
`milp-mip`, `milp`.

## Crate Codemap

- **`milp-exact`**: Fixed-width wide integer arithmetic (`wide`), unbounded big integers (`vast`),
  exact `Rational` and `Decimal` values, and Dixon $p$-adic exact linear system solving (`dixon`,
  `linear`). Default features have zero external dependencies; `bigint` bridges to
  `num-bigint`/`num-rational`.
- **`milp-core`**: Pure integer domain and index vocabulary (`index`, `domain`, `invariant`,
  `row_origin`), deterministic work clocks (`clock`), bounded thread-pool execution (`exec`) under
  zero-`bigint` default features, plus feature-gated (`bigint`) exact unscaled models (`raw`),
  rational row/column scaling (`scale`), canonical MILP lowering (`model`), independent solution
  checking (`check`), search-node domain state (`space`), and derivation certificates
  (`certificate`). Never depends on `milp-simplex` or `milp-format`.
- **`milp-simplex`**: Bounded-variable dual simplex LP engine over [`milp_core::domain`] and
  [`milp_core::index`] types, organized into six cohesive public subsystems (`model`, `engine`,
  `solve`, `bound`, `presolve`, `counter`). Maintains sparse LU basis factorization (`factor`),
  dual steepest-edge pricing (`dual`), trailed bound tightening (`engine::trail`), single-slot hot
  holds (`engine::hold`), equilibration scaling (`scale`), cooperative cancellation, opaque
  crossover snapshots (`engine::crossover`), exact primal/dual/Farkas/ray verification (`bound`,
  `bound::certificate`, `solve::ray`, `solve::solution`), and LP presolve (`presolve`). Never
  depends on `num-bigint` or `milp-format`.
- **`milp-format`**: Fixed-field and free-format `.mps` / `.mps.gz` parsing, writing, deterministic
  permutation, and [`milp_core::raw::RawModel`] conversion (`mps`), exact `.sol`/`.sol.gz`/`.json`
  codecs (`sol`), and optional VIPR 1.0 certificate formatting and independent verification
  (`vipr`). Independent of `milp-simplex`, `milp-lp`, `milp-presolve`, `milp-cuts`, and `milp-mip`.
- **`milp-lp`**: Incremental node LP solver (`solver`), basis inspection (`basis`), continuous
  completion (`completion`), domain propagation (`propagation`), structural analysis (`structure`),
  and node relaxation wrapper (`node`) bridging [`milp_core::model`] to `milp-simplex`.
- **`milp-presolve`**: Reversible exact MIP presolve reductions, solution/ray postsolve uncrushing,
  independent infeasibility replay (`replay`), and work-clocked scheduling (`scheduler`) bridging
  `milp-core` and `milp-lp` with zero direct `milp-simplex` dependency.
- **`milp-cuts`**: Nine exact mixed-integer cutting-plane generators (`Knapsack`, `Mir`, `Clique`,
  `ZeroHalf`, `Flow`, `StrongCg`, `Gomory`, `Implied`, `Cglp`), eviction-safe derivation proofs
  (`cut`), `Validity`-scoped persistent `CutPool` (`pool`), and adaptive cross-node `CutScheduler`
  (`scheduler`) with zero `milp-simplex` types in its public API.
- **`milp-mip`**: Deterministic epoch-synchronized single-level branch-and-cut coordinator, outer
  lexicographic orchestrator, and pure-LP direct dispatch (`solve` +
  `solve/{barrier, commit, coordinator, epoch_exec, holds, holds_apply, levels, level_state, node_tasks, pure_lp, root, root_cuts, root_heuristics, root_tasks, tree_heur, walk_tasks}`),
  pure-policy epoch scheduler (`schedule` + `schedule/{epoch, heuristics, restart}`), unified node
  execution and search state (`node` +
  `node/{branch, branch_select, candidate, candidate_lazy, conflict, eval, explain, learn, probe, pseudocost, reduced_costs, spawn, state, store, store_keys, store_ops, trail, worker}`),
  primal heuristics (`primal` +
  `primal/{dive, interval_sweep, jump, jump_walk, lock_fixing, neighborhood, pump, pump_lp, rounding, row_eval, shift, sprint, submip, submip_build}`),
  per-phase search metrics (`metrics`), validated solver configuration (`config` +
  `config/{defaults, presets, types}`), and optional single-worker and parallel iterative VIPR 1.0
  proof assembly (`vipr` + `vipr/{basis, dag, derive, emit, leaf, remap, stitch}`). Zero direct
  `milp-simplex` dependency.
- **`milp`**: Caller-facing facade exposing `model` (`model/{bounds, construct, lower}`), `lp`
  (`lp/{build, runner}`), `exact`, `options` (`options/{builders, limits}`), `solve`
  (`solve/{driver, lazy, translate}`), `lazy`, `certificate`, `check`, `exec`, and optional `mps`.
  Pure linear programs dispatch directly to `milp-lp` with no branch-and-bound overhead. Default
  features exclude `milp-format`, `flate2`, `serde`, `clap`, `rayon`, and `tokio`.
- **`milp-testkit`** *(unpublished)*: Independent exact LP/MILP/MPS checkers (`checker`), small-N
  brute-force oracle (`oracle`), seeded random generators (`generator`), structure-aware fuzz
  harnesses (`fuzz`), and Netlib/MIPLIB manifest loaders, `emps` expander, and published-bound
  comparators (`manifest`).
- **`milp-bench`** *(unpublished)*: Automated Netlib+Kennington LP (109 instances) and MIPLIB 2017
  MILP (185 instances) benchmark fetcher, exact runner, and paired regression diff gate (`milp-bench`).
- **`milp-cli`** *(unpublished)*: `clap`-based `milp` binary providing `solve`, `check`, and
  `verify` commands without test dependencies (`milp-testkit`, `proptest`, or direct `milp-simplex`).

## Solve Coordinator, Metrics, Execution Pool, and Parallel VIPR Stitching

- **Bounded Execution Pool (`milp_core::exec`)**: `Execution` selects `Inline`, `Dedicated`, or a
  caller-owned `ThreadPool`. `ThreadPool::execute_epoch` partitions queued work across persistent
  OS threads by `SolveId` in fair round-robin order while running `WorkerId::MAIN` inline with
  same-solve work-helping. Every task runs inside `std::panic::catch_unwind`, isolating panics to
  that solve's barrier while keeping pool threads healthy and draining all in-flight tasks before
  returning.
- **Work Clocks (`milp_core::clock`)**: Each worker owns a lock-free `WorkClock` counting
  operations across 12 calibrated `CounterFamily` buckets. Algorithmic code inspects only
  `ClockView::spent_raw()` (never root limits, remaining budgets, or wall-clock time). Nested
  `ClockFrame` stacks clamp deadlines to `min(parent_deadline, now + own_cap)` and commit
  `ClockDelta` reports into `GlobalClock` in canonical `WorkerId` order at epoch barriers.
- **Epoch Coordination & Search Metrics (`milp_mip::solve`, `milp_mip::schedule`, `milp_mip::metrics`)**:
  `EpochCoordinator` drives each lexicographic level from presolve, root LP, root cuts, and
  parallel root heuristics through deterministic `BarrierRunner` epoch barriers until optimality,
  infeasibility, unboundedness, or a clean `StopReason`, guided by a pure-policy scheduler
  (`schedule::plan_epoch` producing a data-only `EpochPlan`). Intra-epoch tasks (`NodeLp`,
  `StrongBranching`, `Cglp`, `SubMip`) execute through `node::run_node_step`, conserve the global
  dual lower bound across `NodeStore` frontier and paused tasks, synchronize `CutPool`/`CutScheduler`
  deltas, perform fixed-coordinate restart re-presolve, and enforce distributed `TreeMemoryLimit`
  halting. `SearchMetrics` groups `work`, `tree`, `cuts`, and `bounds` records (splitting
  `node_lp_ticks` from `heur_lp_ticks` across 11 `Phase` buckets) and merges `MetricsDelta`
  payloads in canonical `WorkerId` order. `LexOrchestrator` chains `Exact`, `Relative`, and `Drop`
  holds over `Sum` and `Max` components with `Validity`-filtered cuts/structures and
  `BasisSnapshot`/`CrossoverSnapshot` handoff.
- **Parallel VIPR 1.0 Subtree Stitching (`milp_mip::vipr`)**: Under `--features vipr`, both
  single-worker and multi-worker (`workers = N`) solves record worker-local
  `WorkerProofFragment`s referencing only problem axioms, prior-epoch `ViprEpochSnapshot` steps,
  ancestor/cutoff assumptions, and earlier same-fragment steps. At each epoch barrier,
  `ViprRecorder::stitch_fragments` validates acyclicity and `StepOwner` ancestor ownership and
  remaps fragments in canonical `WorkerId` order into the immutable `ProofDag` independent of thread
  arrival order or `CutPool` eviction, before iterative two-pass DFS line emission discharges
  gridded `CutoffRef` assumptions.

## Core Invariants

### 1. Exact-vs-Steering Boundary

Floating-point arithmetic (`f64`) is strictly advisory: it steers pricing weights, LU pivot choice,
cut scoring, branching pseudocosts, and primal heuristic candidates. It never certifies a claim.
Every primal solution, dual bound, cut validity check, Farkas infeasibility proof, unbounded
recession ray, fathoming step, and VIPR derivation step rests on exact integer or rational
arithmetic. If floating-point steering stalls or loses accuracy, the solver falls back to exact
verification or exact Dixon/rational reconstruction rather than returning an uncertified answer.

### 2. Strict Prefix Determinism

Given identical inputs and options without a wall-clock `TimeLimit`, every run executes the exact
same sequence of pivots, cuts, heuristics, and search nodes on every machine:

- Zero `HashMap` or `HashSet` anywhere in the workspace; use `BTreeMap`, `BTreeSet`, sorted `Vec`,
  or dense typed index tables.
- Ties break by canonical index; floating-point sorts order by `f64::total_cmp` followed by the
  canonical index.
- Algorithmic decisions never inspect `Instant`, `SystemTime`, or remaining wall-clock budget. All
  effort limits, restarts, cut rounds, and heuristic cadences are driven solely by deterministic
  work counters (`milp_core::clock`). Wall-clock `TimeLimit` is strictly an external abort.

### 3. Memory Safety, Panic Freedom, and Typed Invariants

- `#![forbid(unsafe_code)]` across the entire workspace.
- Workspace clippy denies `unwrap_used`, `expect_used`, `panic`, `indexing_slicing`,
  `cast_lossless`, and `checked_conversions`. Library code uses `.get(...)`, iterators, and checked
  or saturating arithmetic so untrusted inputs cannot panic or silently wrap.
- Public enums, options, and outcomes are `#[non_exhaustive]`. Domain-named enums replace boolean
  flags, and checked newtypes keep invalid parameters unrepresentable.

### 4. Crate Boundaries and Feature Isolation

Each layer enforces strict dependency hygiene checked in CI via `cargo tree`:

- `milp-exact` (default) has zero external dependencies.
- `milp-core` (default) has zero `num-bigint`, `num-rational`, `milp-simplex`, `milp-format`, or
  `milp-testkit` dependencies.
- `milp-simplex` depends only on `milp-exact`, `milp-core` (default), and `thiserror` (zero
  `num-bigint`, `num-rational`, or `milp-format`).
- `milp-format` never depends on `milp-simplex`, `milp-lp`, `milp-presolve`, `milp-cuts`, `milp-mip`,
  or `milp-testkit`.
- `milp-presolve` and `milp-mip` have zero direct `milp-simplex` normal dependencies.
- `milp` default features never pull `milp-format`, `flate2`, `serde`, `clap`, `milp-testkit`,
  `rayon`, or `tokio`.
- `milp-cli` never depends on `milp-testkit`, `proptest`, or direct `milp-simplex`.

### 5. Documentation and Module Layout

- **Zero `docs/` directory**: Every module starts with natural, informative `//!` documentation
  covering what the module does, its invariants and design trade-offs, and full academic citations
  inline (`Author (Year). Title. Venue.`). All 9 published crates enable `#![warn(missing_docs)]`
  and `#![cfg_attr(docsrs, feature(doc_cfg))]`.
- **Pragmatic max-2-level modules**: Zero `mod.rs` files; submodules use Rust 2018+
  `src/<subsystem>/<module>.rs` (`foo.rs` + `foo/bar.rs`) as the strong default with a maximum
  nesting depth of two. Cohesive concepts stay together in meaty files, merging tiny sibling shards
  rather than artificially micro-splitting or introducing 3rd-level nesting.
- **Preserved regression seeds**: `proptest-regressions/` directories are committed and kept intact
  so discovered counterexamples remain permanent regression checks.

## Formal Verification (`specs/`)

Five TLA+ specifications under `specs/` are model-checked with TLC via `./scripts/tla.sh`:

- `specs/ClockStackPrefix.tla`: monotonic worker work clocks, nested `ClockFrame` stacks, and
  strict prefix invariance across `L` vs `2*L` root work budgets.
- `specs/PoolExecutionLifecycle.tla`: `SolveId`-partitioned `ThreadPool` dispatch, inline
  `WorkerId::MAIN` work-helping, `CancelToken`, panic isolation, and full in-flight drain.
- `specs/EpochCoordinator.tla`: global lower-bound conservation across frontier/paused tasks,
  monotone incumbents, no lost open nodes, deterministic barrier commits, and `TreeMemoryLimit`.
- `specs/LexHoldAndValidity.tla`: `Validity` lattice joins, `Exact`/`Relative`/`Drop` holds over
  `Sum`/`Max` components, no stale cut leakage, and `BasisSnapshot`/`CrossoverSnapshot` handoff.
- `specs/ViprTreeStitching.tla`: parallel worker-local proof fragment stitching, `CutPool`
  eviction independence, gridded `CutoffRef` discharge, and iterative DFS topological line emission.

## Testing, Fuzzing, and Benchmarking

- **Profile `ci`**: Integration and property tests run under `[profile.ci]` (release optimization
  with `debug-assertions = true` and `overflow-checks = true`) so exact-arithmetic invariants and
  integer-overflow guards are checked at full solver throughput.
- **Structure-aware fuzzing**: `fuzz/` (excluded from the root workspace) defines 5 `libFuzzer`
  targets (`mps_parse`, `lp_exact`, `milp_exact`, `cut_validity`, `vipr_verify`) backed by
  `milp_testkit::fuzz`. Committed binary regression seeds live in `fuzz/corpus/<target>/*.bin`
  and are replayed deterministically in CI by `crates/milp-testkit/tests/fuzz_corpus.rs`.
- **Microbenchmarks & published suites**: `benches/` provides deterministic Criterion benchmarks
  for exact math, simplex kernels, and cut separation. Macro benchmarks run through `milp-bench`
  against SHA-256-pinned manifests in `bench/manifests/{netlib,miplib}.tsv` without tracking any
  `.mps` or `.mps.gz` fixtures in the repository.
- **Packaging**: Each of the 9 published crate directories carries its own `README.md` (doctested
  via `#[cfg(doctest)]`), `LICENSE-MIT`, and `LICENSE-APACHE`, and specifies an explicit `include`
  list in `Cargo.toml` so published `.crate` tarballs ship zero test fixtures.
