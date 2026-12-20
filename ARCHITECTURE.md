# Architecture (`arch/v2`)

This document specifies the target `arch/v2` architecture for `milp`: an exact-certified,
prefix-deterministic mixed-integer linear programming workspace written in safe Rust.

> **Transition status:** The repository is transitioning from its legacy 7-crate layout
> (`milp-exact`, `milp-core`, `milp-simplex`, `milp-format`, `milp-mip`, `milp`, `milp-cli`) to
> the Option A-Full 13-crate DAG below across Stages 1–5. Track live progress, commit SHAs, and
> remaining debt in [docs/arch-v2-plan.md](docs/arch-v2-plan.md).

Algorithmic details and derivations live in each module's `//!` rustdoc. `docs/` is reserved for
architecture decision records (ADRs) and active multi-session plans.

## Target Crate DAG (Option A-Full)

```text
Published crates (13, lockstep version, exact `=` internal pins):
  milp-exact         Zero default deps; optional `bigint`; cancel-aware Dixon lifting
     └──▶ milp-core  Zero default `bigint`; `Problem`, `DetClock`, `exec`, `check`,
                     `index::Vec`, `diagnose`, canonical integer/bit primitives
             ├──▶ milp-format    Feature-gated `mps` (+ `flate2`) vs `vipr`
             ├──▶ milp-simplex   Pure `i64` LP engine; zero `bigint` / `format`
             │       └──▶ milp-lp    Unified pure-linear exact-rational LP stack
             └──▶ milp-model     Shared MIP data layer & unforgeable tokens
                     ├──▶ milp-presolve  `PresolveRule` + ROI `PresolvePacer`
                     ├──▶ milp-cuts      `CutSeparator` + `CutSink` + `CutPool`
                     ├──▶ milp-sym       `SymmetryDetector` + `Orbitope` + orbital fixing
                     ├──▶ milp-heur      `PrimalHeuristic` + `HeurContext` + `HeurManager`
                     ├──▶ milp-cert      `ProofSink` + `ProofDag` + VIPR 1.0 stitching
                     └────────┬──────────┘
                              ▼
                        milp-search      Re-entrant B&C, `SubSolveRunner`, `BranchRule`,
                                         `Frontier`, `SearchHook`, `lex/`
                              │
                              ▼
                            milp         Thin public facade (`Options`, LP & MIP dispatch)

Unpublished workspace packages (`publish = false`):
  milp-testkit  Dev-only exact oracle, generator, `test_model!`, `contract_suite!`
  milp-cli      Thin `milp` binary (`solve`, `check`, `verify`)
  bench         `milp-bench` runner, manifests, panels, JSON ablation, diff gates
  microbench    Criterion microbenchmarks across exact math, LP, presolve, cuts, heur
  fuzz          Excluded workspace; 8 `libFuzzer` targets sharing `milp-testkit`
```

Four resolved dependency rules keep this DAG strictly acyclic and publishable without deadlocks:

1. **Pure-linear `milp-lp` boundary:** `milp-lp` handles exact-rational pure LP solves, warm
   starts, cuts, basis reconstruction, polish, and recession cones. Checking native `Indicator`
   and `Cardinality` MIP candidates stays in `milp-model` (`CompiledModel::check_candidate`), so
   `milp-lp` never depends on `milp-model`.
2. **Zero edges between the five leaf crates:** `Cut`, `CutProof`, `RowPremise`, `ColumnPremise`,
   `PseudocostView`, `SearchRegime`, `EngineProfile`, and optional `serde` `AblationOverrides` live
   in `milp-model`. `milp-search` injects `&mut dyn SubSolveRunner` into `HeurContext`, severing
   `heur -> presolve`, `heur -> branch`, `heur -> search`, `cert -> cuts`, and `kernel -> search`.
3. **Publish-order test isolation:** Proof-checking unit tests for cuts and symmetry live in
   `milp-cert` or integration tests rather than inside leaf crates, and no leaf crate
   `dev-depend`s on a sibling or higher crate. All 13 crates publish in order:
   `milp-exact` → `milp-core` → `milp-format` → `milp-simplex` → `milp-lp` → `milp-model` →
   `milp-presolve` → `milp-cuts` → `milp-sym` → `milp-heur` → `milp-cert` → `milp-search` → `milp`.
4. **Clean `milp-format` feature split:** `mps` + `flate2` are gated behind `feature = "mps"`
   (default-on), so `milp-cert` depends on `milp-format` with `default-features = false,
   features = ["vipr"]` and never pulls `flate2`.

### Crate Responsibilities

- **`milp-exact`**: Checked fixed-width integers/rationals (`wide`, `vast`, `integer`, `value`)
  with zero default dependencies; `bigint` enables arbitrary-precision rationals, dyadic scaling,
  cancellation-aware multi-prime Dixon lifting, and sparse rational Markowitz linear solves.
- **`milp-core`**: Pure `domain` bounds, typed-key `index::Vec`, `invariant::InvariantError`,
  `DetClock` (`clock`), bounded `ThreadPool` (`exec`), canonical GCD/LCM/division/hash/PRNG/bitset
  primitives, single timeout watchdog, immutable `Problem` IR (`Linear`, native `Indicator`,
  native `Cardinality`), `diagnose` model-quality warnings, `proof`, and `check`.
- **`milp-format`**: Exact decimal-preserving `.mps`/`.mps.gz` codecs with bounded decompression
  and `load_parsed(&Mps)` helpers (`mps`), `.sol`/`.json` codecs (`sol`), and VIPR 1.0 formatting,
  hashing, and strict bounded checking (`vipr`).
- **`milp-simplex`**: Dual, primal, and in-place sifting simplex engine in `i64` arithmetic with
  zero `num-bigint`/`milp-format` dependencies, sparse and L1-tiled dense LU factorization,
  steepest-edge/Devex pricing, bound-flipping ratio tests, and unforgeable `cert` tokens.
- **`milp-lp`**: Unifies the facade pure-LP wrapper, search pure-LP/recession engine, and the
  pure-LP core of `lp_bridge` behind `ExactLpRelaxation`, encapsulated runtime-enum `LpSession`,
  one threaded `DetClock`, and estimated basis conditioning (`kappa`).
- **`milp-model`**: Shared compiled IR, `StructuralIndex`, boundary-branded space keys, lexical
  `TrailScope`, unified `RowActivityStore`, `Propagation`, `ConflictStore`, `SolutionPool`,
  barrier-folded `MemoryLedger`, `CertificationPolicy`, `EngineProfile`, and `AblationOverrides`.
- **`milp-presolve`**: Exact presolve and probing reductions (Savelsbergh 1994; Achterberg et al.
  2020) including native indicator resolution, cardinality covering, equality aggregation,
  parallel/dominance merging, lossless `Postsolve`, and `Replay` verification.
- **`milp-cuts`**: Exact cutting planes across structural, aggregation, tableau, and disjunctive
  phases — knapsack covers, lifted flow covers (Gu, Nemhauser, & Savelsbergh 1999), c-MIR
  (Marchand & Wolsey 2001), cliques, zero-half, strong-CG, safe Gomory mixed-integer cuts
  (Eifler & Gleixner 2024), implied bounds, and lift-and-project CGLP (Balas, Ceria, & Cornuéjols
  1996) — with `CutPool` re-separation and VIPR premise metadata.
- **`milp-sym`**: Tolerance-free colored bipartite automorphism detection, orbitopal fixing,
  static lexicographic ordering pairs, and depth-stabilized dynamic orbital propagation.
- **`milp-heur`**: Primal heuristics spanning pre-LP repair, ROI-paced diving, Feasibility Pump,
  WalkSAT jump, set-cover, and LNS sub-MIPs via injected `&mut dyn SubSolveRunner`.
- **`milp-cert`**: Proof accumulation (`ProofSink`, `ProofDag`), exact integer disjunction
  validation, cached leaf hints, and order-independent VIPR 1.0 tree stitching.
- **`milp-search`**: Branch-and-cut coordination (Achterberg 2007), re-entrant sequential
  `SubSolveRunner`, reliability branching, gap-scaled `Frontier`, typed `SearchHook` contexts,
  restarts, and isolated multi-objective `lex/` handling.
- **`milp`**: Thin caller-facing facade exposing Layer-1 `Options`, pure-LP dispatch to `milp-lp`,
  and MIP dispatch to `milp-search`. Default features exclude `milp-format`, `flate2`, `serde`,
  `clap`, `rayon`, and `tokio`.

## Four Canonical Data Layers

Consolidating from ten ad-hoc model copies down to four layers eliminates repeated lowering and
staleness bugs:

1. **`Problem` (`milp-core`)**: Immutable user/MPS IR preserving `Linear`, `Indicator`, and
   `Cardinality` constraints end-to-end. `LabelledProblem::into_parts()` and lazy `RawModel` avoid
   redundant allocations.
2. **`WorkingModel` (`milp-presolve`)**: Mutable representation living strictly during presolve;
   emits `(Arc<CompiledModel>, PostsolveLog)` directly when presolve finishes.
3. **`CompiledModel` + `StructuralIndex` (`milp-model`)**: Built once per level or restart as
   `Arc`, shared read-only across symmetry, propagation, cuts, heuristics, branching,
   certification, and LP lowering (no per-leaf `Structure` or `LoweredModel` rebuilds).
4. **`RowActivityStore` (`milp-model`)**: Single exact `i128` incremental row-activity store with
   a lightweight runtime column-filter enum (`AllColumns`, `WidenedContinuous`, `PureIntegerRows`),
   shared by `Propagation` and local-search heuristics.

## Five Core Trait Boundaries

All five boundaries execute on the live production path (enforced by `scripts/check_arch.py` — no
nominal or bypassed traits):

1. **`ExactLpRelaxation` (`milp-lp`)**: `solve_relaxation`, `solve_warm`, `add_cuts` /
   `purge_basic_cuts`, `apply_bound_deltas`, fallible `checkpoint` / `restore`,
   `exact_primal_vertex`, `exact_dual_bound`, `farkas_certificate`, `tableau_row`,
   `probe_branch_arm`, and `estimated_kappa`.
2. **`PresolveRule` (`milp-presolve`)**: `id(&self) -> PresolveRuleId`,
   `cost_class(&self) -> CostClass`, and `run(&self, model, log, budget, clock) ->
   Result<ReductionYield, PresolveError>`. `ReductionYield` credits fixings, bound tightenings,
   coefficient edits, removed rows, and implications inside a single continuous ROI `PresolvePacer`.
3. **`CutSeparator` + `CutSink` (`milp-cuts`)**: `family(&self) -> CutFamily`,
   `phase(&self) -> CutPhase`, and `separate(&self, view, budget, sink, clock) ->
   Result<SeparatorOutcome, CutError>`. `SeparationView` borrows `CompiledModel`,
   `StructuralIndex`, and `LpSnapshot` directly. `CutPassBudget` monotonically decrements shared
   `(remaining_cuts, remaining_nnz, work_cap)`. `CutSink` validates exactness, mints
   `Certified<Cut>`, attaches derivation premises, and scores projected-to-free-subspace efficacy
   and cosine orthogonality; `CutPool` re-separation runs inside the pass.
4. **`PrimalHeuristic` + `HeurContext<'_>` + `HeurManager` (`milp-heur`)**:
   `id(&self) -> HeurId`, `trigger(&self) -> HeurTrigger` (`PreLp | PostRootLp | TreeNode |
   OnIncumbent | Polish`), and `run(&self, ctx, clock) -> Result<HeurOutcome, HeurError>`.
   `HeurContext` bundles `CompiledModel`, `StructuralIndex`, `SolutionPool`, `PseudocostView`,
   `&mut dyn ExactLpRelaxation`, and `&mut dyn SubSolveRunner`. `HeurManager` unifies all root and
   tree heuristic budgets in one continuous ROI accountant over `EnumTable<HeurId, HeurStats, N>`.
5. **`BranchRule` / `Frontier` / `SearchHook` (`milp-search`)**: `BranchRule` receives
   `BranchView<'_>` (LP relaxation, `PseudocostTable`, `ConflictStats`, `NodeProbeCache`).
   `Frontier` owns `StoredNode` directly for memory watermarks, plunging, and gap-scaled
   best-bound dips. `SearchHook` exposes typed contexts (`RelaxationCtx`, `CandidateCtx`,
   `BranchingCtx`, `ProgressCtx`) unifying lazy callbacks, symmetry hooks, and observers.

## Shared Infrastructure & 3-Layer Config

- **`SolutionPool` (`milp-model`)**: Top-K diverse `Certified<Incumbent>` solutions strictly
  separated from typed `PrimalHint` seeds.
- **`MemoryLedger` (`milp-model`)**: Deterministic logical byte estimator over `Frontier`,
  `CutPool`, `ConflictStore`, and `ProofDag`, enforcing `TreeMemoryLimit` and `ProofMemoryLimit`
  live from `.len()` and fixed constants (never `Vec::capacity()` or allocator stats).
- **`CertificationPolicy` (`milp-model`)**: Central capability struct replacing scattered
  VIPR-mode checks across cuts, symmetry, conflict learning, and search.
- **Error taxonomy**: Separates user/input errors (`InvalidModel`, `InvalidOptions`), expected
  stops (`WorkLimit`, `TimeLimit`, `MemoryLimit`, `Cancelled` — always `Outcome`, never `Err`),
  and typed internal faults (`InvariantError` — never flattened to strings or swallowed).
- **Model quality diagnostics (`milp_core::diagnose`)**: Flags extreme coefficient dynamism,
  loose Big-M formulations suited to native `Indicator`, and scaling hazards.

### Three-Layer Configuration

1. **Layer 1 — Public `milp::Options`**: Minimal caller intent: `emphasis` (`Balanced |
   Feasibility | Optimality | BestBound | SearchOnly`), composable `limits` (`work`, `nodes`,
   `solutions`, `time`, `tree_memory`), unified `execution`, `certification: Option<Certification>`
   (`proof_memory`), `seed`, `unsettled`, `level_overrides: BTreeMap<LevelId, LevelOptions>`
   (with `Option<UnsettledPolicy>`), and `cancel: Option<CancelToken>`.
2. **Layer 2 — Internal `EngineProfile`**: ~25–30 continuous controls derived deterministically
   from Layer 1, embedding `milp_simplex::Policy` directly and using data-carrying ADTs
   (`enum Polishing { Disabled, Active(PolishTriggers) }`, `Option<SymmetryProfile>`) instead of
   `Switch` flags with orphan fields.
3. **Layer 3 — Dev/Bench `AblationOverrides`**: Opt-in `serde` JSON payload (`disabled:
   BTreeSet<ComponentId>`, `effort_scales: BTreeMap<ComponentId, f64>`) consumed solely via
   `milp-bench --settings` so any registered rule, cut family, heuristic, or symmetry kind can be
   ablated without recompiling.

## Rust Micro-Architecture Patterns

1. **Scoped RAII rollback (`TrailScope`)**: Automatic `pop_to(mark)` on drop unless `.commit()` is
   called, strictly for infallible single-trail lexical probes (probing, diving, WalkSAT). Keep
   explicit `TrailMark` / `Checkpoint` for non-lexical partial LCA unwinds and fallible LP undos.
2. **Boundary-only phantom space branding**: Reuse `milp_core::index::Key` and `index::Vec<I, T>`
   with `Col<Orig>`, `Col<Working>`, and `Col<SubMip>` (plus `SpaceMap<A, B>`) at translation
   boundaries (`Postsolve`, `ActiveBlock`, `LazyEvaluator`, `SubMip`) without monomorphizing hot
   search engines over space markers.
3. **Typestate for one-shot builders only**: Use typestate on by-value builders
   (`Builder<Pending> -> Builder<Objectives>`). Keep cyclic or resumable runtime objects
   (`LpSession`, `RootStage`) as encapsulated runtime enums with checked transition methods.
4. **Unforgeable `Certified<T>` tokens**: Private-constructor `Certified<Cut>`,
   `Certified<Incumbent>`, `Certified<DualBound>`, and `Certified<PruneReason>` compose directly
   with `milp-simplex::cert`'s `Safe`/`Farkas`/`Ray`/`Reduced` tokens without double-wrapping.
5. **Split-borrow capability views & typed hooks**: Group stateful structs by borrow cadence
   (`Shared`, `Domain`, `Relaxation`, `Stats`), expose `split_mut()`, and pass narrow hook views.
6. **Epoch-stamped dense workspaces**: `StampVec` + `ScratchPool` give `O(1)` reset via
   `epoch += 1`, `O(1)` membership lookup, deterministic `touched` iteration, and clear-on-drop.
7. **Exhaustive `EnumTable<K, V, N>` + compile-time checks**: Inline `[V; N]` arrays keyed by
   finite enums guarantee canonical order and complete registration; `const _: () = assert!(...)`
   rejects conflicting default constants at compile time.
8. **Tiny declarative `macro_rules!`**: `define_bounded_newtype!`, `contract_suite!`, and
   `test_model!` eliminate repetitive boilerplate with zero proc-macro compile overhead.
9. **Zero `#[cfg(test)]` prod hooks & loud invariants**: Avoid ZST monomorphization over hot
   modules (use runtime filter enums and `&mut dyn` observers); centralize clamped float-to-int
   helpers; replace silent `let _ =` / `.ok()` / `unwrap_or_default()` on invariants with
   `Err(InvariantError)` + `debug_assert!`.

## Formal TLA+ & Determinism Invariants

All five specs under `specs/` are model-checked with TLC via `./scripts/tla.sh`:

| Spec | Enforced Invariant |
|---|---|
| `ClockStackPrefix` | Strict prefix determinism: algorithmic code and ROI accountants read only committed `ClockView` work, model structure, and policy — never remaining budget, `Budget::Work(L)`, or wall-clock time. Outer limits enforce via `push_stop_frame_sub_ticks`. |
| `EpochCoordinator` | Barrier determinism: `MemoryLedger` counts deterministic logical bytes from `.len()` and constants; workers check only prior-barrier `committed_mem + own_local_delta` (never mid-epoch atomics) and fold deltas in canonical `WorkerId` order `1..W`. |
| `PoolExecutionLifecycle` | Re-entrant safety: `ThreadPool::execute_epoch` is non-re-entrant from workers. `SubSolveRunner` runs strictly sequentially inline (`workers = 1`), enforces `submip_depth == 0`, isolates `ProofDag`, and supports override objectives, extra columns, `FeasibilityFirst`, `StopOnFirst`, warm basis hints, and `SubMipReach`/`presolve_infeasible`. |
| `ViprTreeStitching` | Fragment merging validates node state, exact `checked_add(1)` integer disjunctions, explicit `ProofNodeKind::Axiom { line_index }` references, and scope containment regardless of arrival order or cut eviction. |
| `LexHoldAndValidity` | Level carry-over filters clauses, cuts, and fixings identically against `hold_table.first_dropped_slot` without zeroing pool capacities. |

## Four-Tier Testing Pyramid & Verification

- **Tier 0 (`< 5s`, inner loop):** `python3 scripts/check_arch.py` (DAG, `<= 700` prod LOC/file,
  `<= 12` fields/struct, zero new `#[cfg(test)]` prod hooks, live trait dispatch, `AblationOverrides`
  and `contract_suite!` coverage, `AGENTS.md` skill sync) plus per-crate `contract_suite!` and
  unit tests via `./scripts/dev.sh fast`.
- **Tier 1 (`< 30s`, integration):** Consolidated `milp` integration test binary (using
  `milp-testkit` and `test_model!`), `trybuild` compile-fail binary, and single-crate
  `./scripts/dev.sh test <crate>`.
- **Tier 2 (fetch-free canary):** `./scripts/dev.sh canary` runs deterministic `multilevel` and
  synthetic models with exact rational verification and `--phases-out` telemetry diffing.
- **Tier 3 (full gate & deep fuzzing):** `./scripts/ci.sh` (format, clippy, rustdoc without
  `--document-private-items`, single `--all-features` doctest pass, feature-matrix `cargo check`,
  `profile.ci` nextest, packaging, `cargo deny`), `./scripts/tla.sh`, nightly `PROPTEST_CASES=10000`
  sweeps, 8 `libFuzzer` targets (`mps_parse`, `lp_exact`, `milp_exact`, `cut_validity`,
  `vipr_verify`, `presolve_replay`, `parallel_determinism`, `anytime_contract`), Criterion
  `microbench/`, and `milp-bench` paired gates (`netlib` 109, `miplib` 185, `multilevel` 22).

## References

- Achterberg, T. (2007). *Constraint Integer Programming*. PhD thesis, TU Berlin.
- Achterberg, T., Bixby, R. E., Gu, Z., Rothberg, E., & Weninger, D. (2020). Presolve reductions in
  mixed integer programming. *INFORMS Journal on Computing*, 32(2), 473–506.
- Balas, E., Ceria, S., & Cornuéjols, G. (1996). Mixed 0-1 programming by lift-and-project in a
  branch-and-cut framework. *Management Science*, 42(9), 1229–1246.
- Eifler, L., & Gleixner, A. (2024). Safe and verified Gomory mixed-integer cuts in a rational MIP
  framework. *Mathematical Programming*, 204, 1–30.
- Gu, Z., Nemhauser, G. L., & Savelsbergh, M. W. P. (1999). Lifted flow cover inequalities for
  mixed 0-1 integer programs. *Mathematical Programming*, 85, 439–467.
- Marchand, H., & Wolsey, L. A. (2001). Aggregation and mixed integer rounding to solve MIPs.
  *Operations Research*, 49(3), 363–371.
- Savelsbergh, M. W. P. (1994). Preprocessing and probing techniques for mixed integer programming
  problems. *ORSA Journal on Computing*, 6(4), 445–454.
