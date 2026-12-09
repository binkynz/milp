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
  Hadamard-derived adaptive step ceilings up to `HARD_MAX_STEPS = 8192`), and the unified
  Dixon-plus-Markowitz sparse exact linear solver (`linear`, supporting
  `DixonPolicy::{UnlimitedOnly, AlwaysFirst}` bounded multi-prime Dixon reconstruction before sparse
  rational Markowitz fallback). Default features have zero external dependencies.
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
  with amortised refactorization (`Trigger::Amortised`), strictness-escalation basis refresh,
  division-free cross-multiplied CHUZR selection (`CrossBest`) on un-shortlisted candidate lists
  (`< 256` rows, covering `<= 200`-row LPs), adaptive CHUZR scan/heap crossover (`pricing_regime`),
  sparse-vs-dense (`column.count() * 2 > rows`) weight updates, `wide_aspect_ratio`-locked DSE
  pricing (`Account::for_shape`), drift-vs-FTRAN DSE reweighing, an incremental two-pass windowed
  bound-flipping ratio test (`Breakpoints::collect_windowed`, `ScanMode::Window`) preserving prefix
  flips across fallback, and a bounded Phase-II primal simplex cleanup fallback (`dual::cleanup`,
  `rows.clamp(64, 4_096)` pivots with Bland cycle breaking) when dual cleanup rounds exhaust.
  Also provides trailed bound tightening (`engine::trail`), single-slot hot holds (`engine::hold`),
  bounded power-of-two Ruiz equilibration (`scale`), cooperative cancellation, opaque crossover
  snapshots (`engine::crossover`), exact primal/dual/Farkas/ray verification (`bound`,
  `bound::certificate`, `solve::ray`, `solve::solution`, including `solve::Bound::{Each, Direct,
  Asked}`, `View::safe_direct`, and `View::row_ray_candidates` / `View::row_ray`), and exact
  `i128` LP presolve (`presolve`). Never depends on `num-bigint` or `milp-format`.
- **`milp-format`**: Fixed-field and free-format `.mps` / `.mps.gz` parsing, writing, deterministic
  permutation (`PermuteSeed`), and `milp_core::raw::RawModel` conversion (`mps`), exact
  `.sol`/`.sol.gz`/`.json` codecs (`sol`), and optional VIPR 1.0 certificate formatting and
  independent verification (`vipr`). Independent of `milp-simplex`, `milp-lp`, `milp-presolve`,
  `milp-cuts`, and `milp-mip`.
- **`milp-lp`**: Incremental node LP solver (`solver`, including `load_basis_or_adapt`), basis
  inspection (`basis`), continuous completion (`completion`, using `Crash::Auto` and
  `DixonPolicy::AlwaysFirst`), domain propagation (`propagation`, with watch-list-indexed
  `ActivityPropagator` deductions across `Structure::{gub_links, cliques, implications}` emitting
  `PropagationOrigin::{Row, GubLink, Clique, Implication}`), structural analysis (`structure`,
  including `gub_links`), exact colored bipartite symmetry detection and propagation (`symmetry` +
  `symmetry/{factors, graph, propagate, refine, search, verify}`), and node relaxation wrapper
  (`node`, including `BoundEvaluationPolicy::{Each, Direct, OnDemand, SteeringOnly}`,
  `NodeLp::solve_steered_primals`, `NodeLp::load_basis_or_adapt`, and on-demand
  `NodeLp::exact_dual_polish`) bridging `milp_core::model` to `milp-simplex`.
- **`milp-presolve`**: Reversible exact `i128`/rational MIP presolve reductions (including
  native indicator resolution/big-M tightening/complementary binary pairing in `pass::indicator`
  with incremental live-indicator column counts and conservative trigger/payload locks,
  indicator-triggered probing (`IndicatorIndex`), `O(nnz)` stamped disjunctive covering refutation
  (`pass::probe::check_disjunctive_covering` with `DisjunctiveScratch` and
  `extract_probe_at_most_one`), bounded permutation-invariant big-M `AtMostOne` switch probing
  (`detect_row_big_m_switch`, `probe_big_m_disjunctive_switches`, `MAX_BIG_M_SWITCH_COUNT = 16`),
  priority-ordered lexicographic objective dominance (`pass::dominated` with stamp-filtered
  partner deduplication) and marginal dual-fixing via `working::objective::LexCostProfile` and
  unpinned `derive_grid` GCD recovery in `emit`, `MergeLog` bulk-sorted parallel reductions, slack
  folding via `Record::SlackFolded`, `Structure::gub_links` extraction, `O(k)` prefix/suffix-GCD
  wide-row pivot selection (`pass::substitute::select_pivot`), and bounded non-unit continuous
  equality substitutions up to `MAX_PIVOT_DENOM = 64` via `Record::ScaledSubstituted`), canonical
  `O(N + M + nnz)` incidence-BFS component decomposition and exact `i128` trivial-block solving
  (`component::{decompose, solve_trivial}`), solution/ray/lazy postsolve uncrushing (`postsolve`
  with exact GCD-reduced rational/scaled-row lifting), independent
  infeasibility/indicator/dominance/probing replay (`replay`), free-slot clique reclamation,
  incremental dirty-queue/span tracking, and per-pass work-clocked scheduling (`scheduler`,
  `YieldController`) bridging `milp-core` and `milp-lp` with zero direct `milp-simplex`
  dependency.
- **`milp-cuts`**: Nine exact mixed-integer cutting-plane generators (`Knapsack` with VUB/VLB
  substitution, GUB-partitioned DP cover lifting over `Structure::gub_links`, and DP-first lifting,
  `Mir` with steered divisor scaling, complementation, fractionality `f0` rescue, partner
  aggregation, and 3-row binary-continuous complementarity triplet aggregation, `Clique`, `ZeroHalf`
  via `u64`-packed GF(2) parity elimination over pure-integer and rank-1 active cut bases, `Flow`
  with non-zero lower-bound/VLB residual handling and `CutRound` facility VUB projection, `StrongCg`
  with continuous VUB/bound elimination, 25-quantile divisor sampling, and rank-dependent dynamism
  caps, `Gomory` with continuous VUB substitution and dynamism-bounded relaxation, `Implied` with
  VUB/implication/probing and `Structure::gub_links` cuts, `Cglp`), fallback exact VUB/VLB
  remainder elimination (`exact::{FallbackContext, RemainderSub}`), eviction-safe derivation proofs
  (`cut`, carrying 64-bit modulo `sig_mask` signatures), node-to-global `Region::Global` lifting,
  `Validity`-scoped persistent `CutPool` (`pool`, with bitmask-filtered orthogonality and
  reused-scratch objective-parallelism selection, normalized-direction deduplication, in-place RHS
  tightening, copy-on-write worker overlays, `PoolDelta` / `merge_overlay_deltas`, and
  `age_and_deactivate`), round settling (`round`, `CutRound::{collect_cut_bases,
  settle_post_resolve}`), and persistent cross-node `CutScheduler` (`scheduler`,
  `sync_from_coordinator`) with zero `milp-simplex` types in its public API.
- **`milp-mip`**: Deterministic epoch-synchronized single-level branch-and-cut coordinator,
  component-decomposed outer lexicographic orchestrator (with fail-closed incumbent reassembly on
  cancellation), held-row elision and GCD-reduced fractional hold scaling, `Postsolve`-aware
  optimal-face fixings, concurrent root LP racing and pre-frontier heuristic fanout, root-cut lazy
  separation, trailing tie-breaking resolution, and pure-LP direct dispatch (`solve` +
  `solve/{barrier, commit, coordinator, epoch_exec, holds, holds_apply, levels, level_state, node_tasks, pure_lp, root, root_cuts, root_heuristics, root_tasks, tie_passes, tree_heur, walk_tasks}`),
  pure-policy epoch scheduler (`schedule` + `schedule/{epoch, heuristics, restart}`), unified node
  execution, `O(1)` column-indexed bound trail with per-side symmetry taint tracking, flat CSR
  literal-arena conflict clause store with lower/upper watch lists, `Structure` propagation,
  `ConflictSwitches::objective_prop` exact cutoff propagation, and GUB/relaxed explanations (`node` +
  `node/{branch, branch_select, candidate, candidate_lazy, conflict, eval, explain, learn, probe, pseudocost, reduced_costs, spawn, state, store, store_keys, store_ops, trail, worker}`),
  primal heuristics (`primal` +
  `primal/{dep_graph, dive, interval_sweep, jump, jump_walk, lock_fixing, neighborhood, pump, pump_lp, rapid_clique, rounding, row_eval, set_cover, shift, sprint, submip, submip_build}`),
  11-phase search metrics (`metrics`), validated solver configuration (`config` +
  `config/{defaults, presets, types}`), and optional single-worker and parallel iterative VIPR 1.0
  proof assembly with cached-basis/dual/Farkas leaf derivation (`vipr` +
  `vipr/{basis, dag, derive, emit, leaf, remap, stitch}`). Zero direct `milp-simplex` dependency.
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
- **`milp-bench`** *(unpublished)*: Automated Netlib+Kennington LP (109 instances), MIPLIB 2017
  MILP (185 instances), and deterministically generated `multilevel` OR (22 instances across 6
  families: `block_assign_part`, `fac_cap_minmax`, `sparse_bundle_setpack`, `multi_knap_fixed`,
  `cond_card_cover`, `wide_sparse_assign`; 417–9,020 variables, 2–8 lexicographic levels) benchmark
  fetcher, exact runner (`--data`,
  `--workers`, `--threads`, `--budget`, `--raw-work-limit`, `--only near-opt`, `--permutations`,
  `--phases-out`),
  21-column anytime TSV reporter (`BenchRow`/`BenchAnytime`: `levels_done`, `has_incumbent`,
  `root_heur_pct`, `root_lp_pct`, `rel_gap`), and paired regression diff gate (`--gate-netlib`,
  `--gate-miplib`, `--gate-panel`, `--gate-low-budget`, `Dual/Primal W/L`, and shifted
  `GapComparison` / `AnytimeComparison` / `PermutationInstanceAggregate` reporting).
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
  concurrent root LP/heuristic epochs (`solve::root` runs sequential Phase A up to `65_536` raw
  ticks before launching barrier-synchronized Phase B with primary Worker 0, auxiliary strategy LP
  clone Worker 1 past `16_777_216` raw LP ticks, and `ConcurrentRootTask` heuristics committed
  via `commit_pre_frontier_outputs`) through deterministic `BarrierRunner` epoch barriers until
  optimality, infeasibility, unboundedness, or a clean `StopReason`, guided by a pure-policy
  scheduler (`schedule::plan_epoch` producing a data-only `EpochPlan`). Intra-epoch tasks (`NodeLp`,
  `StrongBranching`, `Cglp`, `SubMip`) execute through `node::run_node_step`, synchronize via
  epoch-indexed `EpochDeltaSync` snapshots (`CutRevDelta`, `ClauseRevDelta`, compacted
  `global_fixings`), support bounded pre-incumbent parallel local subtree batching
  (`MAX_LOCAL_NODES_PRE_INC = 5` when `frontier_width >= effective_workers`) alongside zigzag
  strong-branching probe lane balancing (`solve::commit`) and single-heuristic-slot epoch gating
  (`solve::coordinator`), conserve the global dual lower bound across `NodeStore` frontier and
  paused tasks, perform fixed-coordinate restart re-presolve, and enforce distributed
  `TreeMemoryLimit` halting. `SearchMetrics` groups `work`, `tree`, `cuts`, and `bounds` records
  (splitting `node_lp_ticks` from `heur_lp_ticks` across 11 `Phase` buckets exposed via
  `all_phase_raw` and `all_phase_shares_pct`) and merges `MetricsDelta` payloads in canonical
  `WorkerId` order. `LexOrchestrator` chains `Exact`, `Relative`, and `Drop` holds over `Sum` and
  `Max` components with `Validity`-filtered cuts/structures, `BasisSnapshot`/`CrossoverSnapshot`
  handoff, and fail-closed component incumbent reassembly
  (`solve::levels::reassemble_parent_incumbent`) preserving solved component incumbents across
  cancellation.
- **Parallel VIPR 1.0 Subtree Stitching (`milp_mip::vipr`)**: Under `--features vipr`, both
  single-worker and multi-worker (`workers = N`) solves record worker-local
  `WorkerProofFragment`s referencing only problem axioms, prior-epoch `ViprEpochSnapshot` steps,
  ancestor/cutoff assumptions, and earlier same-fragment steps. `ProofDag` and
  `WorkerProofFragment` cache `CachedLpBasis` (`BasisPartition`, `BasisSnapshot`, and exact
  primals), allowing subsequent leaves satisfied by cached primals to derive exact dual bounds via
  `LeafHint::Basis` (`derive::try_derive_dual_bound_from_basis_with` solving `B^T y_N = c_B` via
  `milp_exact::dixon`), alongside `LeafHint::{Duals, Farkas}` helpers, falling back to
  warm-started `LpBuilder` solves on mismatch. At each epoch barrier,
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
  In `milp-mip`, `SymmetryConfig::default()` enables symmetry (`enabled: On`, `detection_point:
  FirstBranch`, `orbitopal: On`, `lex: Off`, `orbital: On`) with node/depth gating
  (`SymmetryGateMode::AnyOf { min_nodes: 16, min_depth: 4 }`) and round-based cooldown backoff
  (`SymmetryBackoffConfig { enabled: On, trigger_rounds: 8, base_cooldown_calls: 2,
  max_backoff_shift: 4 }`), skipped in `certified` mode. Root restarts preserve symmetry-support
  columns via `Presolve::run_scheduled_with_kept`, `ConflictAnalyzer` guards 1-UIP/Farkas conflict
  learning against per-side trail symmetry taint (`is_side_tainted`), and per-node work-capped
  propagation (`propagate_symmetry_with_work` with `dirty_components`,
  `DEFAULT_PROPAGATION_WORK_CAP`, and worker-reused `SymmetryScratch`) triggers activity re-sweeps
  on narrowed domains.
- **Component Decomposition, Multilevel Holds, Optimal-Face Collapse & Exact Tie-Breaking (`milp_presolve::component`, `milp_mip::solve::{holds_apply, level_state, tie_passes}`)**:
  `LexOrchestrator` decomposes disconnected model blocks via canonical `O(N + M + nnz)`
  incidence-BFS (`milp_presolve::component::decompose`), solves bounded trivial integer blocks
  (`<= 12` unfixed integers, box `<= 4096`) directly in exact `i128` via `solve_trivial`, chains
  levels with held-row elision and GCD-reduced fractional hold scaling (`holds_apply`), and extracts
  `Postsolve`-aware optimal-face fixings (`SafeReducedCostTable::exact_optimal_face_fixings`,
  inverting extreme-bound `Merged` runs while preserving ties under `Position::Earlier`). After all
  declared objective levels prove optimal, `LexOrchestrator` strips `tie::Order` from declared
  level solves and invokes `resolve_component_ties` on the settled optimal face: applies exact held
  objective rows and captured optimal-face reduced-cost fixings
  (`LevelWarmResult::optimal_face_fixings`), runs exact integer bound propagation and domain-bound
  fast-collapse (`lock_optimal_box_or_hold_row`), and decomposes wide or steep tie coordinates into
  GCD-reduced range-safe superincreasing chunks (`decompose_superincreasing`) solved sequentially
  with original-space `LazyCut` crushing.
- **Cut Pool Signatures, Lifting, Root-Adaptive & Lazy Separation (`milp_cuts`, `milp_lp::structure`, `milp_mip`)**:
  Candidate cuts carry 64-bit modulo signatures (`Cut::sig_mask()`), enabling bitmask-accelerated
  normalized-direction deduplication, in-place RHS tightening (`replace_tightened`), and
  reused-scratch objective-parallelism and orthogonality filtering in `pool::selection`. Separators
  lift cuts to `Validity` `Region::Global` when every contributing row, implication, and variable
  bound holds globally; `milp_cuts::separate::knapsack` performs variable upper/lower bound
  substitution (`BoundSubstitution`), GUB-partitioned DP cover lifting over `Structure::gub_links`
  clique partitions (`MAX_GUB_LINKS = 8_192`, mirrored by watch-list-indexed `ActivityPropagator`
  deductions across `Structure::{gub_links, cliques, implications}` and 1-UIP GUB explanations),
  and DP-first lifting (`KnapsackConfig`); `CutRound` projects facility VUB bases into binary cover
  bases for flow cuts and feeds rank-1 active cuts (`collect_cut_bases`) to `ZeroHalf`'s
  `u64`-packed GF(2) parity elimination; `Mir` adds steered divisor scaling, complementation,
  fractionality `f0` rescue, two-row partner aggregation, and 3-row binary-continuous
  complementarity triplet aggregation; `StrongCg` adds continuous VUB/bound elimination,
  25-quantile divisor sampling (`{1, 2, 4, 8}` multipliers), and rank-dependent dynamism caps;
  `Implied` emits `Structure::gub_links` clique cuts (`emit_gub_link_cuts`); `Gomory` adds
  continuous VUB substitution with dynamism-bounded relaxation; and `exact::Derivation` supports
  fallback VUB/VLB elimination (`FallbackContext`, `RemainderSub`) for unbounded remainder columns.
  In `milp-mip`, `CutFamilyBoost::Adaptive` enables root `Flow`/`Implied`/`StrongCg` cuts by
  dimension regime (including `Implied` whenever `gub_links` is non-empty and `StrongCg` for
  `rows <= 1_850 && cols <= 4_000`), fractional `LazyFamily` and root-cut lazy rounds
  (`MAX_ROOT_CUT_LAZY_ROUNDS = 64`) run at root and tree nodes via `postsolve` uncrush/crush
  translation, and workers fork copy-on-write overlays (`CutPool::fork_overlay`) reconciled at
  epoch barriers (`CutPool::merge_overlay_deltas`, `CutScheduler::sync_from_coordinator`,
  `CutRound::settle_post_resolve`, `CutPool::age_and_deactivate`, shallow bypass depth `4`).
- **Multi-Prime Dixon Reconstruction, Direct Stopped Bounds & Basis Polishing (`milp_exact::dixon`, `milp_lp::{completion, node}`)**:
  `milp_exact::dixon` solves square linear systems over primary Mersenne prime `PRIME = 2^61 - 1`
  and falls back deterministically to `SECONDARY_PRIME = 2^61 - 31` when `det(A) == 0 mod P`,
  using bidirectional Markowitz pivoting in `dixon::modular::Factor`, relaxed hint-seeded
  `sub_digits` clamping, Hadamard-derived adaptive lifting step ceilings (`HARD_MAX_STEPS = 8192`),
  and deterministic work-bounded sparse `BigRational` Markowitz fallback (`milp_exact::linear`);
  continuous `Completion` initializes with `Crash::Auto` and selects `DixonPolicy::AlwaysFirst`
  even under bounded step limits before falling back to Markowitz. Node LP solves use
  `NodeLp::load_basis_or_adapt` across divergent cut sets, `BoundEvaluationPolicy::{Each, Direct,
  OnDemand, SteeringOnly}` (with `Direct` throttled via `ChunkBoundTracker` and
  `CorrectorThrottle` on intermediate resolves and `SteeringOnly` / `solve_steered_primals` for
  steering-only primals), and on-demand `NodeLp::exact_dual_polish` near zero gap
  (`0 < inc - node_lb <= 1e-7 * max(1, |inc|)` in uncertified runs).
- **Indicator-Aware & Multi-Objective Presolve (`milp_presolve`)**: In addition to unit-pivot
  (`Substituted`), singleton-bound (`BoundSubstituted`), slack-folded (`SlackFolded`), and
  bounded scaled continuous substitutions up to `MAX_PIVOT_DENOM = 64`
  (`Record::ScaledSubstituted`, screened in `O(k)` over sorted rows via prefix/suffix GCDs in
  `pass::substitute::select_pivot`), `pass::indicator` reduces native indicators with incremental
  live-indicator column counts without pinning model indicator rows aside, attaches conservative
  trigger/payload locks, promotes triggered rows (`promote_triggered_indicator_row`,
  `promote_triggered_for_literal`), tightens oversized indicator big-M coefficients, and pairs
  complementary binary branches (`ComplementaryTightened`, `ComplementaryBranchEliminated`),
  while `pass::probe` runs indicator-triggered probing (`IndicatorIndex`), `O(nnz)` stamped
  disjunctive covering refutation (`check_disjunctive_covering`, `DisjunctiveScratch`), and
  bounded permutation-invariant big-M `AtMostOne` switch probing (`detect_row_big_m_switch`,
  `probe_big_m_disjunctive_switches`, `MAX_BIG_M_SWITCH_COUNT = 16`). All reductions verify under
  `replay` and `postsolve` alongside `DirtyQueue` bitset tracking, `O(1)` span updates, free-slot
  clique reclamation, stamp-filtered dominance/parallel deduplication, and per-pass
  `YieldController` gating. Priority-ordered `LexCostProfile` metadata unlocks multi-objective
  dominance and marginal dual-fixing (`pass::dual_fix`), while unpinned `ObjectiveGuard::Mutable`
  objectives keep continuous substitutions eligible and re-derive exact GCD grids in
  `emit::derive_grid`.
- **Strong-Branching Backoff, Proportional Heuristic Pacing, Primal Tiers & `O(1)` Trail/Conflict Storage (`milp_mip`)**:
  `BranchScheduler::classify_sb_round` and `PseudocostTable::merge_deltas_with_backoff` apply an
  exponential cross-node cooldown (`StrongBranchBackoffConfig`) on zero-gain strong-branching rounds
  alongside probe soft/hard budgets, depth-gated share aborts, and score-improvement thresholds.
  `HeuristicManager` isolates `ExecutionStage::{Root, Tree}` effort with `HeurRoiConfig`
  throttling (`tree_calls`, `tree_consecutive_misses`, `tree_failed_work_raw`), proportional
  work anchors (`reference_work_anchor`) and failure-amortized earned allowances (`2x` average-cost
  gating over lowered floors down to `32_768`), gated `DualBoundImproved` resets,
  `is_large_mip`-gated / `is_sparse_wide_mip`-capped pre-LP constructive search with wide-gap
  pre-LP incumbent exemption (`PRE_LP_WIDE_GAP_PPM = 200_000`, skipping redundant `LpFreeWalk` when
  an incumbent exists), LP-free `DepGraphSearch` and `RapidCliqueDfs` constructive search, `SetCover`
  Balas–Carrera Lagrangian cover search + `O(nnz log n)` 1-drop pruning (post-`Breakout` root-walk
  fallback in `walk_tasks`), 4-pass `ShiftPropagate` breakpoint repair, coupled-equality 2-opt jump
  repair (`jump_walk`), 8-strategy diving (`DiveBanditLedger` unlocking `BasisRoom`, `Conflict`, and
  `Pseudocost` after 8 unsuccessful core dive calls), and constraint-propagated Feasibility Pump 2.0
  (`ActivityPropagator` + `Structure` rounding, EMA distance weighting, cycle-triggered mid-pump
  `FeasibilityJump` repair, restarts, and adaptive projection/completion LP pivot caps);
  neighborhood LNS (`LocalBranching`, `Proximity`, and top-4 solution-pool `Crossover`/`Dins`)
  supports general integers alongside binaries; and root `Cutoff` outcomes preserve warm basis,
  crossover snapshots, and primals for downstream levels. `DomainTrail` indexes active bounds via
  `O(1)` `ColumnTrailMeta` / `SideTrailMeta` and per-side symmetry taint masks, while
  `ConflictClauseStore` stores learned clauses in a flat CSR literal arena with separate per-column
  lower/upper watch lists, relaxed continuous/integer `RelaxContributor` conflict explanations, and
  `ConflictSwitches::objective_prop` exact `i128` objective-cutoff propagation wired into branching.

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
  `crates/milp-mip/tests/differential_oracle.rs` (80 instances: 64 compact mixed-integer/continuous,
  `Side::Free`, shifted outflow VUB/VLB, parallel zero-cancelling substitution, multi-level holds +
  `TieOrder`, and symmetric instances plus 16 compact multi-level OR instances across
  `block_assign_part`, `fac_cap_minmax`, `sparse_bundle_setpack`, and `multi_knap_fixed`, comparing
  bare reference vs. maximal all-features at `workers = 1` and `workers = 4`) and
  `crates/milp/tests/differential_oracle.rs` (32 `milp::Model` instances covering multi-level
  holds and tie-breaking, `IntegralOnly` and `Fractional` `LazyFamily` callbacks under presolve and
  cuts, and `solve_certified` VIPR 1.0 agreement).
- **Structure-aware fuzzing**: `fuzz/` (excluded from the root workspace) defines 5 `libFuzzer`
  targets (`mps_parse`, `lp_exact`, `milp_exact`, `cut_validity`, `vipr_verify`) backed by
  `milp_testkit::fuzz`. Committed binary regression seeds live in `fuzz/corpus/<target>/*.bin`
  and are replayed deterministically in CI by `crates/milp-testkit/tests/fuzz_corpus.rs`.
- **Microbenchmarks & published suites**: `benches/` provides deterministic Criterion benchmarks
  for exact math, simplex kernels, and cut separation. Macro benchmarks run through `milp-bench`
  against SHA-256-pinned manifests in `bench/manifests/{netlib,miplib}.tsv` (`109/109` exact
  Netlib+Kennington coverage and 185-instance MIPLIB 2017 sweeps) plus the deterministically
  generated 22-instance `multilevel` OR suite (`--only`, `--budget` or `--raw-work-limit`,
  `--workers`, `--threads`, `--permutations`, `Dual/Primal W/L`, shifted `geomean_gap_ratio`,
  `BenchAnytime` columns, `--gate-netlib`, `--gate-miplib`, `--gate-panel`, and
  `--gate-low-budget`) without tracking any `.mps` or `.mps.gz` fixtures in the repository.
- **Packaging**: Each of the 9 published crate directories carries its own `README.md` (doctested
  via `#[cfg(doctest)]`), `LICENSE-MIT`, and `LICENSE-APACHE`, and specifies an explicit `include`
  list in `Cargo.toml` so published `.crate` tarballs ship zero test fixtures.
