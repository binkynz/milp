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
  Jebelean exact division (`integer`), exact 384-bit rationals (`value`), and under `bigint`:
  canonical rationals (`number`), arbitrary-precision `Decimal` values (`decimal`), dyadic scaling
  (`rational`), multi-prime Dixon $p$-adic exact linear system solving (`dixon` over primary
  `PRIME = 2^61 - 1` and secondary `SECONDARY_PRIME = 2^61 - 31`, with bidirectional Markowitz
  modular LU pivoting in `dixon::modular`, relaxed hint-seeded `sub_digits` reconstruction, and
  Hadamard-derived adaptive step ceilings up to `HARD_MAX_STEPS = 8192`), and sparse rational
  Markowitz fallback (`linear`). Default features have zero external dependencies.
- **`milp-core`**: Pure integer domain and index vocabulary (`index`, `domain`, `invariant`,
  `row_origin`), deterministic work clocks (`clock`), bounded thread-pool execution (`exec`) under
  zero-`bigint` default features, plus feature-gated (`bigint`) exact unscaled models (`raw`),
  rational row/column scaling (`scale`), canonical MILP lowering (`model`), independent solution
  checking (`check`), search-node domain state (`space`, including `is_equivariant()` hooks on
  `HoldLowering` and `LazyFamily`), and derivation certificates (`certificate`). Never depends on
  `milp-simplex` or `milp-format`.
- **`milp-simplex`**: Bounded-variable dual simplex LP engine over `milp_core::domain` and
  `milp_core::index` types, organized into six cohesive public subsystems (`model`, `engine`,
  `solve`, `bound`, `presolve`, `counter`). Maintains sparse LU basis factorization (`factor`,
  including 4-row-blocked `DenseBump` trailing-block elimination), dual steepest-edge pricing (`dual`)
  with amortised refactorization (`Trigger::Amortised`) and strictness-escalation basis refresh,
  trailed bound tightening (`engine::trail`), single-slot hot holds (`engine::hold`), bounded
  power-of-two Ruiz equilibration (`scale`), cooperative cancellation, opaque crossover snapshots
  (`engine::crossover`), exact primal/dual/Farkas/ray verification (`bound`, `bound::certificate`,
  `solve::ray`, `solve::solution`), and exact `i128` LP presolve (`presolve`). Never depends on
  `num-bigint` or `milp-format`.
- **`milp-format`**: Fixed-field and free-format `.mps` / `.mps.gz` parsing, writing, deterministic
  permutation (`PermuteSeed`), and `milp_core::raw::RawModel` conversion (`mps`), exact
  `.sol`/`.sol.gz`/`.json` codecs (`sol`), and optional VIPR 1.0 certificate formatting and
  independent verification (`vipr`). Independent of `milp-simplex`, `milp-lp`, `milp-presolve`,
  `milp-cuts`, and `milp-mip`.
- **`milp-lp`**: Incremental node LP solver (`solver`), basis inspection (`basis`), continuous
  completion (`completion`), domain propagation (`propagation`), structural analysis (`structure`),
  exact colored bipartite symmetry detection and propagation (`symmetry` +
  `symmetry/{factors, graph, propagate, refine, search, verify}`), and node relaxation wrapper
  (`node`, including on-demand `NodeLp::exact_dual_polish`) bridging `milp_core::model` to
  `milp-simplex`.
- **`milp-presolve`**: Reversible exact `i128`/rational MIP presolve reductions (including bounded
  non-unit continuous equality substitutions up to `MAX_PIVOT_DENOM = 64` via
  `Record::ScaledSubstituted`), solution/ray postsolve uncrushing (`postsolve` with exact
  GCD-reduced rational/scaled-row lifting), independent infeasibility replay (`replay`),
  incremental dirty-queue/span tracking, and per-pass work-clocked scheduling (`scheduler`,
  `YieldController`) bridging `milp-core` and `milp-lp` with zero direct `milp-simplex`
  dependency.
- **`milp-cuts`**: Nine exact mixed-integer cutting-plane generators (`Knapsack` with VUB/VLB
  substitution and DP-first lifting, `Mir`, `Clique`, `ZeroHalf`, `Flow` with non-zero lower-bound
  and VLB residual handling, `StrongCg`, `Gomory`, `Implied`, `Cglp`), eviction-safe derivation
  proofs (`cut`), `Validity`-scoped persistent `CutPool` (`pool`, with copy-on-write worker
  overlays, `PoolDelta` / `merge_overlay_deltas`, and `age_and_deactivate`), round settling (`round`,
  `CutRound::settle_post_resolve`), and persistent cross-node `CutScheduler` (`scheduler`,
  `sync_from_coordinator`) with zero `milp-simplex` types in its public API.
- **`milp-mip`**: Deterministic epoch-synchronized single-level branch-and-cut coordinator, outer
  lexicographic orchestrator, trailing tie-breaking resolution, and pure-LP direct dispatch (`solve` +
  `solve/{barrier, commit, coordinator, epoch_exec, holds, holds_apply, levels, level_state, node_tasks, pure_lp, root, root_cuts, root_heuristics, root_tasks, tie_passes, tree_heur, walk_tasks}`),
  pure-policy epoch scheduler (`schedule` + `schedule/{epoch, heuristics, restart}`), unified node
  execution and search state (`node` +
  `node/{branch, branch_select, candidate, candidate_lazy, conflict, eval, explain, learn, probe, pseudocost, reduced_costs, spawn, state, store, store_keys, store_ops, trail, worker}`),
  primal heuristics (`primal` +
  `primal/{dive, interval_sweep, jump, jump_walk, lock_fixing, neighborhood, pump, pump_lp, rounding, row_eval, shift, sprint, submip, submip_build}`),
  per-phase search metrics (`metrics`), validated solver configuration (`config` +
  `config/{defaults, presets, types}`), and optional single-worker and parallel iterative VIPR 1.0
  proof assembly (`vipr` + `vipr/{basis, dag, derive, emit, leaf, remap, stitch}`). Zero direct
  `milp-simplex` dependency.
- **`milp`**: Caller-facing facade exposing `model` (`model/{bounds, construct, lower}`, including
  `add_tie_coordinate` / `add_tie_break` and exact `Scalar` inputs), `lp` (`lp/{build, runner}`),
  `exact`, `options` (`options/{builders, limits}`), `solve` (`solve/{driver, lazy, translate}`),
  `lazy`, `certificate`, `check`, `exec`, and optional `mps`. Pure linear programs dispatch directly
  to `milp-lp` with no branch-and-bound overhead. Default features exclude `milp-format`, `flate2`,
  `serde`, `clap`, `milp-testkit`, `rayon`, and `tokio`.
- **`milp-testkit`** *(unpublished)*: Independent exact LP/MILP/MPS checkers (`checker`), small-N
  brute-force oracle (`oracle`), seeded random generators (`generator`), structure-aware fuzz
  harnesses (`fuzz`), and Netlib/MIPLIB manifest loaders, `emps` expander, and published-bound
  comparators (`manifest`).
- **`milp-bench`** *(unpublished)*: Automated Netlib+Kennington LP (109 instances) and MIPLIB 2017
  MILP (185 instances) benchmark fetcher, exact runner (`--data`, `--workers`, `--threads`,
  `--budget`, `--only near-opt`, `--permutations`), and paired regression diff gate (`--gate-netlib`,
  `--gate-miplib`, `--gate-panel`, `Dual/Primal W/L`, and shifted `GapComparison` /
  `PermutationInstanceAggregate` reporting).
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

## Subsystem Architecture and Exact Recovery

- **Exact Symmetry Detection & Component-Separated Propagation (`milp_lp::symmetry`, `milp-mip`)**:
  Builds an exact colored bipartite graph `(V_col U V_row U V_tie, E)` without floating-point
  tolerances, refines equitable partitions via smaller-half 1-WL splitting (`refine`), runs
  deterministic leftmost-trace DFS generator search with pointwise-stabilizer-safe union-find orbit
  pruning (`search`), and verifies candidate automorphisms against boxes, integrality, lexicographic
  objectives, indicators, equivariant `HoldLowering` / `LazyFamily` hooks (`is_equivariant()`),
  and `TieOrder` (`verify`). Moved columns partition into disjoint connected components (`factors`),
  each assigned at most one method:
  - *Orbitopal fixing*: detects binary `m x k` matrices via bounded `S_k` subgroup involution
    closure (`SubgroupSeeds`, `closure_involutions_for_len`) verified against adjacent block
    transpositions and precomputed `OrbitopalSpec::adjacent_rules`.
  - *Static `Omega`-lex*: directed `LexRule` inequalities ordered along the canonical `Omega` walk
    over non-fixed coordinates.
  - *Dynamic orbital fixing*: canonical-direction (`OrbitalDirection::{Upper, Lower}`) single-branch
    orbit tightening over active stabilizer orbits using CSR column-to-generator stabilizer
    indexing (`col_gen_offsets`, `col_gen_edges`) on `tie-fixing` components where static lex is
    inactive.
  In `milp-mip`, symmetry detection runs lazily at `SymmetryDetectionPoint` (`FirstBranch` or
  `Root`, skipped in `certified` mode), root restarts preserve symmetry-support columns via
  `Presolve::run_scheduled_with_kept`, `ConflictAnalyzer` guards 1-UIP/Farkas conflict learning
  against `premise_tainted_by_symmetry`, and per-node work-capped propagation
  (`propagate_symmetry_with_work` with `dirty_components`, `DEFAULT_PROPAGATION_WORK_CAP`, and
  worker-reused `SymmetryScratch`) triggers activity re-sweeps on narrowed domains.
- **Optimal-Face Collapse & Exact Tie-Breaking (`milp_mip::solve::tie_passes`)**: After all
  declared objective levels prove optimal, `LexOrchestrator` strips `tie::Order` from declared
  level solves and invokes `resolve_component_ties` on the settled optimal face: applies exact held
  objective rows and captured optimal-face reduced-cost fixings
  (`LevelWarmResult::optimal_face_fixings`), runs exact integer bound propagation and domain-bound
  fast-collapse (`lock_optimal_box_or_hold_row`), and decomposes wide or steep tie coordinates into
  GCD-reduced range-safe superincreasing chunks (`decompose_superincreasing`) solved sequentially
  with original-space `LazyCut` crushing.
- **Cut Pool Overlay Sync, Aging & Knapsack VUB/VLB Lifting (`milp_cuts`, `milp_mip`)**: Workers
  fork copy-on-write overlays (`CutPool::fork_overlay`) during epoch tasks, emit sorted
  `PoolDelta` records (`BaseSlotOverride` lifecycle/age/eviction transitions) reconciled at epoch
  barriers via `CutPool::merge_overlay_deltas`, and sync `CutScheduler::sync_from_coordinator`
  without double-counting. Post-resolve rounds call `CutRound::settle_post_resolve` and
  `CutPool::age_and_deactivate` to park slack/dominated cuts while updating rolling LP work and
  dual progress; default tree-cut scheduling enables shallow node slice bypass
  (`node_shallow_depth = 4`, `node_parallel_shallow_depth = 4`) bounded by
  `node_work_share_denom` and `node_work_floor`. `milp_cuts::separate::knapsack` extracts variable
  upper/lower bound substitutions (`BoundSubstitution`, `KnapsackConfig`) and applies DP-first
  up/down-lifting.
- **Multi-Prime Dixon Reconstruction & Exact Basis Polish (`milp_exact::dixon`, `milp_lp::node`)**:
  `milp_exact::dixon` solves square linear systems over primary Mersenne prime `PRIME = 2^61 - 1`
  and falls back deterministically to `SECONDARY_PRIME = 2^61 - 31` when `det(A) == 0 mod P`,
  using bidirectional Markowitz pivoting in `dixon::modular::Factor`, relaxed hint-seeded
  `sub_digits` clamping, Hadamard-derived adaptive lifting step ceilings (`HARD_MAX_STEPS = 8192`),
  and deterministic work-bounded sparse `BigRational` Markowitz fallback (`milp_exact::linear`).
  Near zero gap (`0 < inc - node_lb <= 1e-7 * max(1, |inc|)` in uncertified runs),
  `NodeLp::exact_dual_polish` solves `B^T y_N = c_B` via Dixon/Markowitz and verifies exact dual
  signs and complementarity (`verify_duals_and_bound`) to sharpen lagging dual bounds on demand.
- **Bounded Continuous Presolve Substitutions (`milp_presolve`)**: In addition to unit-pivot
  (`Substituted`) and singleton-bound (`BoundSubstituted`) eliminations,
  `pass::substitute` eliminates implied-free scaled continuous equality pivots up to
  `MAX_PIVOT_DENOM = 64` (`Record::ScaledSubstituted`), paired with exact GCD-reduced `Postsolve`
  rational/scaled-row uncrushing and independent `Replay` verification, incremental bitset-backed
  `DirtyQueue` tracking, `O(1)` span updates, and per-pass `YieldController` gating.
- **Strong-Branching Backoff & Heuristic ROI Pacing (`milp_mip::node::pseudocost`, `milp_mip::schedule::heuristics`)**:
  `BranchScheduler::classify_sb_round` and `PseudocostTable::merge_deltas_with_backoff` apply an
  exponential cross-node cooldown (`StrongBranchBackoffConfig`) when consecutive strong-branching
  rounds yield zero dual gain, alongside configurable probe soft/hard budgets, depth-gated share
  aborts, and score-improvement thresholds. `HeuristicManager` isolates `ExecutionStage::Root`
  exploration from `ExecutionStage::Tree` ROI throttling (`HeurRoiConfig`, `tree_calls`,
  `tree_consecutive_misses`, `tree_failed_work_raw`) and gates `ProgressSignal::DualBoundImproved`
  miss resets, while `FeasibilityPump` uses adaptive projection/completion LP pivot caps, stall
  limits, and objective-blend decay schedules.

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
- **Differential-oracle stress suites**: Deterministic `SplitMix64` bare-vs-maximal suites in
  `crates/milp-mip/tests/differential_oracle.rs` (64 compact mixed-integer/continuous, `Side::Free`,
  shifted outflow VUB/VLB, parallel zero-cancelling substitution, multi-level holds + `TieOrder`,
  and symmetric instances comparing bare reference vs. maximal all-features at `workers = 1` and
  `workers = 4`) and `crates/milp/tests/differential_oracle.rs` (32 `milp::Model` instances
  covering multi-level holds and tie-breaking, `IntegralOnly` and `Fractional` `LazyFamily`
  callbacks under presolve and cuts, and `solve_certified` VIPR 1.0 agreement).
- **Structure-aware fuzzing**: `fuzz/` (excluded from the root workspace) defines 5 `libFuzzer`
  targets (`mps_parse`, `lp_exact`, `milp_exact`, `cut_validity`, `vipr_verify`) backed by
  `milp_testkit::fuzz`. Committed binary regression seeds live in `fuzz/corpus/<target>/*.bin`
  and are replayed deterministically in CI by `crates/milp-testkit/tests/fuzz_corpus.rs`.
- **Microbenchmarks & published suites**: `benches/` provides deterministic Criterion benchmarks
  for exact math, simplex kernels, and cut separation. Macro benchmarks run through `milp-bench`
  against SHA-256-pinned manifests in `bench/manifests/{netlib,miplib}.tsv` (`109/109` exact
  Netlib+Kennington coverage and 185-instance MIPLIB 2017 sweeps with `--only near-opt`,
  `--budget`, `--threads`, `--permutations`, `Dual/Primal W/L`, shifted `geomean_gap_ratio`, and
  `--gate-panel`) without tracking any `.mps` or `.mps.gz` fixtures in the repository.
- **Packaging**: Each of the 9 published crate directories carries its own `README.md` (doctested
  via `#[cfg(doctest)]`), `LICENSE-MIT`, and `LICENSE-APACHE`, and specifies an explicit `include`
  list in `Cargo.toml` so published `.crate` tarballs ship zero test fixtures.
