# Architecture

This document specifies the architecture for `milp`: an exact-certified,
prefix-deterministic mixed-integer linear programming workspace written in safe Rust.

Algorithmic details and derivations live in each module's `//!` rustdoc. `docs/` is reserved for
architecture decision records (ADRs).

## Crate DAG

All internal crate roots are de-stuttered (`milp_presolve::*`, `milp_cuts::*`, `milp_sym::*`,
`milp_heur::*`, `milp_cert::*`, `milp_search::*`).

```text
Published crates (13, lockstep version, exact `=` internal pins):
  milp-exact         Zero default deps; optional `bigint`; cancel-aware Dixon lifting
     └──▶ milp-core  Zero default `bigint`; `Problem`, `DetClock`, `exec`, `check`,
                     `index::Vec`, `invariant`, `domain`, `row_origin`, `util`
             ├──▶ milp-format    Feature-gated `mps` (+ `flate2`) vs `vipr`
             ├──▶ milp-simplex   Pure `i64` LP engine; zero `bigint` / `format`
             │       └──▶ milp-lp    Unified pure-linear exact-rational LP stack
             └──▶ milp-model     Shared MIP data layer & unforgeable state tokens
                     ├──▶ milp-presolve  `PresolveRule` + ROI `PresolvePacer`
                     ├──▶ milp-cuts      `CutSeparator` + `CutSink` + `CutPool`
                     ├──▶ milp-sym       `detect_symmetries` + `orbitope` + orbital fixing
                     ├──▶ milp-heur      `PrimalHeuristic` + `HeurContext` + `HeurManager`
                     ├──▶ milp-cert      `ProofSink` + `ProofDag` + VIPR 1.0 stitching
                     └────────┬──────────┘
                              ▼
                        milp-search      Re-entrant B&C, `SearchSubSolveRunner`,
                                         `BranchSelector`, `NodeQueue`, `SearchObserver`,
                                         `holds` / `levels` / `tie_passes`
                              │
                              ▼
                            milp         Thin public facade (`options`, `lp`, `model`, `outcome`)

Unpublished workspace packages (`publish = false`):
  milp-testkit  Dev-only exact oracle, generator, `test_model!`, `contract_suite!`
  milp-cli      Thin `milp` binary (`solve`, `check`, `verify`)
  bench         `milp-bench` runner, manifests, panels, JSON ablation, diff gates
  fuzz          Excluded workspace; 8 `libFuzzer` targets sharing `milp-testkit`
```

Four resolved dependency rules keep this DAG strictly acyclic and publishable without deadlocks:

1. **Pure-linear `milp-lp` boundary:** `milp-lp` handles exact-rational pure LP solves, warm
   starts, cuts, basis reconstruction, polish, and recession cones. Checking native `Indicator`
   and `Cardinality` MIP candidates stays in `milp-model` (`kernel::model::Model`) and
   `milp-core::check`, so `milp-lp` never depends on `milp-model`.
2. **Zero edges between the five leaf crates:** `Cut`, `CutProof`, `PseudocostView`,
   `kernel::regime`, `policy::MipPolicy`, and optional `serde` `ablation::AblationOverrides` live
   in `milp-model`. `milp-search` injects `&mut dyn SubSolveRunner` into heuristic execution,
   severing `heur -> presolve`, `heur -> branch`, `heur -> search`, `cert -> cuts`, and
   `kernel -> search`.
3. **Publish-order test isolation:** Proof-checking unit tests for cuts and symmetry live in
   `milp-cert` or `milp-search` integration tests rather than inside leaf crates, and no leaf crate
   `dev-depend`s on a sibling or higher crate. All 13 crates publish in order:
   `milp-exact` → `milp-core` → `milp-format` → `milp-simplex` → `milp-lp` → `milp-model` →
   `milp-presolve` → `milp-cuts` → `milp-sym` → `milp-heur` → `milp-cert` → `milp-search` → `milp`.
4. **Clean `milp-format` feature split:** `mps` + `flate2` are gated behind `feature = "mps"`
   (default-on), so `milp-cert` depends on `milp-format` with `default-features = false,
   features = ["vipr"]` and never pulls `flate2`.

### Crate Responsibilities & Module Layout

- **`milp-exact`**: Checked fixed-width integers/rationals (`wide`, `vast`, `integer`, `value`,
  `number`, `decimal`) with zero default dependencies; `bigint` enables arbitrary-precision
  rationals, dyadic scaling (`rational`), cancellation-aware multi-prime Dixon lifting (`dixon`),
  and sparse rational Markowitz linear solves (`linear`).
- **`milp-core`**: Pure `domain` bounds, typed-key `index::Vec`, `invariant::Error`,
  `DetClock` (`clock`), bounded `ThreadPool` (`exec`), `row_origin`, shared `util` primitives
  (checked division, clamped float conversions, FNV-1a hashing, timeout forwarding), and
  `bigint`-gated `raw`, `scale`, immutable `problem::Problem` IR (`Linear`, native `Indicator`,
  native `Cardinality`), `space`, `proof`, and `check`.
- **`milp-format`**: Exact decimal-preserving `.mps`/`.mps.gz` codecs with bounded decompression
  (`mps`), `.sol`/`.json` codecs (`sol`), and VIPR 1.0 formatting, hashing, and strict bounded
  checking (`vipr`).
- **`milp-simplex`**: Dual, primal, and in-place sifting simplex engine in `i64` arithmetic with
  zero `num-bigint`/`milp-format` dependencies, sparse and L1-tiled dense LU factorization
  (`factor`), steepest-edge/Devex pricing, bound-flipping ratio tests, `bound::Safe`, and
  unforgeable proof tokens in `cert.rs` (`Farkas`, `Ray`, `Reduced`, `PrimalDual`, `Binding`).
- **`milp-lp`**: Unifies pure-LP solving, recession-cone analysis, exact verification, scaling,
  dyadic decoding, basis reconstruction, polish, and incremental warm-started `ExactLpSession`
  behind `ExactLpRelaxation` (`dyadic`, `polish`, `presolve`, `recession`, `reconstruct`, `scale`,
  `session`, `verify`).
- **`milp-model`**: Shared `kernel` (`model::Model`, `structure::Structure`, `propagation` with
  internal `state::ActivityStore`, `conflict::ConflictStore`, `cut`, `cut_proof`, `dive`,
  `enum_table`, `estimate`, `forecast`, `lp_cost`, `memory::MemoryLedger`, `metrics`,
  `pseudocost`, `regime`, `space`, `trail`, `trail_scope`, `cert_policy::CertificationPolicy`),
  `lp_bridge`, `policy::MipPolicy`, and `ablation::AblationOverrides`.
- **`milp-presolve`**: Exact presolve and probing reductions (Savelsbergh 1994; Achterberg et al.
  2020) including native indicator resolution, cardinality covering, equality aggregation,
  parallel/dominance merging, lossless `postsolve::Postsolve`, and `replay` verification
  (`aggregate`, `clean`, `clique`, `component`, `cover`, `emit`, `indicator`, `pacer`, `postsolve`,
  `probing`, `record`, `reduce`, `replay`, `rule`, `trivial`, `working`).
- **`milp-cuts`**: Exact cutting planes across structural, aggregation, tableau, and disjunctive
  phases — knapsack covers, lifted flow covers (Gu, Nemhauser, & Savelsbergh 1999), c-MIR
  (Marchand & Wolsey 2001), cliques, zero-half, strong-CG, safe Gomory mixed-integer cuts
  (Eifler & Gleixner 2024), implied bounds, and lift-and-project CGLP (Balas, Ceria, & Cornuéjols
  1996) — organized into:
  - `vub.rs` (`vub/derive.rs`): unified VUB/VLB ranking, premise lookup, and derivation index.
  - `pool.rs` (`pool/{index,obj,select,sync}.rs`): generation-stamped `CutPool` delta sync,
    selection, and re-separation.
  - `control.rs` (`control/{budget,record,round,tree_policy,types}.rs`, `control/round/prep.rs`,
    `control/tree_policy/merge.rs`): `CutLoopController`, `CutRound`, `TreeCutPolicy`, and
    `TreeFamilyTracker`.
  - `families.rs` (`families/{cglp,clique,flow,gomory,implied,knapsack,mir,strong_cg,zerohalf}.rs`
    plus focused submodules such as `mir/aggr.rs`, `flow/{extract,vub}.rs`,
    `cglp/{solve,strengthen}.rs`, `gomory/tableau.rs`, `implied/clique_vub.rs`,
    `knapsack/gub.rs`, `knapsack/gub/dp.rs`).
  - `env.rs` (`env/bases.rs`), `exact.rs` (`exact/{coarsen,shifted}.rs`), `separator.rs`, and
    `settings.rs`.
- **`milp-sym`**: Tolerance-free colored bipartite automorphism detection, orbitopal fixing,
  static lexicographic ordering pairs, and depth-stabilized dynamic orbital propagation
  (`factors`, `graph`, `orbitope`, `orbitope_fix`, `propagate`, `refine`, `search`, `util`,
  `verify`).
- **`milp-heur`**: Primal heuristics spanning pre-LP repair, ROI-paced diving, Feasibility Pump,
  WalkSAT jump, set-cover, and LNS sub-MIPs (`account`, `adapter`, `dep_graph`, `dive`,
  `interval_sweep`, `lock_fixing`, `manager::HeurManager`, `neighborhood`, `polish`,
  `pool::CandidatePool`, `pump`, `rapid_clique`, `rounding`, `row_eval`, `scheduler::HeurScheduler`,
  `set_cover`, `shift`, `sub_presolve`, `submip` with `submip/runner.rs`, `suite`, `verify`,
  `walk_sat`). Auxiliary sub-MIPs delegate strictly through injected `&mut dyn SubSolveRunner`
  (no duplicate standalone B&B loop).
- **`milp-cert`**: Proof accumulation (`basis::ProofSink`, `dag::ProofDag`, `ViprRecorder`), exact
  integer disjunction validation, cached leaf hints, and order-independent VIPR 1.0 tree stitching
  (`basis`, `dag`, `derive`, `derive_cut`, `emit`, `leaf`, `remap`, `stitch`).
- **`milp-search`**: Branch-and-cut coordination (Achterberg 2007), re-entrant sequential
  `SearchSubSolveRunner` (`sub_solve`), reliability branching (`branch/`), node selection queues,
  `SearchObserver` telemetry, restarts (`restart`), parallel root (`par_root`, `root`, `root_cuts`,
  `root_tasks`), epoch barriers (`barrier`, `commit`, `coordinator`, `epoch`, `node_tasks`), and
  lexicographic hold/tie management (`holds`, `holds_apply`, `levels`, `level_events`,
  `tie_passes`).
- **`milp`**: Thin caller-facing facade exposing Layer-1 `options::Options`, pure-LP dispatch to
  `milp-lp`, and MIP dispatch to `milp-search`. Default features exclude `milp-format`, `flate2`,
  `serde`, `clap`, `rayon`, and `tokio`.

## Four Canonical Data Layers

1. **`problem::Problem` (`milp-core`)**: Immutable user/MPS IR preserving `Linear`, `Indicator`,
   and `Cardinality` constraints end-to-end. `metadata::Labelled::into_parts()` and lazy `RawModel`
   avoid redundant allocations.
2. **`working::Working` (`milp-presolve`)**: Mutable representation living strictly during
   presolve; emits reduced `Problem`, `postsolve::Postsolve`, and extracted `Structure`.
3. **`kernel::model::Model` + `kernel::structure::Structure` (`milp-model`)**: Compiled exact
   `i128`/CSR working model and bipartite structural index shared read-only across symmetry,
   propagation, cuts, heuristics, branching, certification, and LP lowering.
4. **`kernel::propagation` / `ActivityStore` (`milp-model`)**: Exact `i128` incremental
   row-activity store shared across constraint propagation and local-search heuristics.

## Five Core Trait Boundaries

All five core abstraction families execute on the live production path (checked by
`scripts/check_arch.py` — no nominal or bypassed traits):

1. **`ExactLpRelaxation` (`milp-lp`)**: `solve`, `tighten_bound`, `add_cut_row`, `mark`, `restore`,
   and `estimated_kappa`, implemented by `ExactLpSession`.
2. **`PresolveRule` (`milp-presolve::rule`)**: `id(&self) -> PresolveRuleId`,
   `cost_class(&self) -> CostClass`, and `run(&self, working, ctx, clock) -> Result<ReductionYield,
   PresolveError>`. `ReductionYield` credits fixings, bound tightenings, coefficient edits, removed
   rows, and implications inside the continuous ROI `PresolvePacer`.
3. **`CutSeparator` + `CutSink` (`milp-cuts::separator`)**: `family(&self) -> CutFamily`,
   `phase(&self) -> CutPhase`, and `separate(&self, view, budget, sink, clock) ->
   Result<SeparatorOutcome, CutError>`. `SeparatorView` borrows model, structure, and LP snapshot
   state directly. `CutPassBudget` monotonically decrements shared `(remaining_cuts, remaining_nnz,
   work_cap)`. `CutSink` validates exactness, attaches derivation premises, and feeds `CutPool`
   re-separation.
4. **`PrimalHeuristic` + `HeurContext<'_>` + `HeurManager` (`milp-heur`)**:
   `rule(&self) -> Option<RuleFamily>`, `source(&self) -> CandidateSource`, `run(input, clock)`,
   and `execute(ctx, clock)`. `HeurContext` bundles `HeurRunInput`, `pool::CandidatePool`,
   `kernel::structure::Structure`, and optional shared LP/control artifacts. `HeurManager` and
   `HeurScheduler` manage heuristic budgets using `EnumTable<K, V, N>`.
5. **`BranchSelector` / `NodeQueue` / `SearchObserver` / `SolveDriver` / `LevelCoordinator`
   (`milp-search`)**: Deterministic branching, dual-bound-tracking open-node queues, coarse
   progress observation, top-level solve orchestration (`KernelSearchDriver`), and lexicographic
   hold transitions (`LexLevelCoordinator`).

## Shared Infrastructure & 3-Layer Config

- **`pool::CandidatePool` (`milp-heur`)**: Top-K diverse verified incumbents separated from
  unverified seeds and hints.
- **`MemoryLedger` (`milp-model::kernel::memory`)**: Unwired standalone deterministic logical byte
  estimator over `Model`, `Trail`, `Conflict`, `CutPool`, `Tree`, `Heuristics`, and
  `Certification` counting from `.len()` and fixed constants (never `Vec::capacity()` or allocator
  stats). Currently unit-tested only and not yet called by production code or `EpochCoordinator`.
- **`CertificationPolicy` (`milp-model::kernel::cert_policy`)**: Central capability struct
  replacing scattered VIPR-mode checks across cuts, symmetry, conflict learning, and search.
- **Error taxonomy**: Separates user/input errors (`InvalidModel`, `InvalidOptions`), expected
  stops (`WorkLimit`, `TimeLimit`, `MemoryLimit`, `Cancelled` — always `Outcome`, never `Err`),
  and typed internal faults (`milp_core::invariant::Error`, `milp_simplex::session::InvariantError`,
  `milp::outcome::InvariantError` — never flattened to strings or swallowed).

### Three-Layer Configuration

1. **Layer 1 — Public `milp::options::Options`**: Minimal caller intent: `emphasis`, composable
   `limits` (`WorkUnits`, `TimeLimit`, `TreeMemoryLimit`, `ProofMemoryLimit`), `seed`, `unsettled`,
   `level_overrides`, `certification`, and `cancel`.
2. **Layer 2 — Internal `milp_model::policy::MipPolicy`**: Continuous subsystem policies derived
   deterministically from Layer 1 (`presolve`, `symmetry`, `cuts`, `lp_bridge`, `cert`, `kernel`,
   `branch`, `heur`, `search`, `execution`), embedding `milp_simplex::policy::SimplexPolicy`
   directly and using data-carrying ADTs (`PolishPolicy`, `IndicatorPresolve`) instead of `Switch`
   flags with orphan fields.
3. **Layer 3 — Dev/Bench `milp_model::ablation::AblationOverrides`**: Opt-in `serde` JSON payload
   (`disabled: BTreeSet<ComponentId>`, `effort_per_mille: BTreeMap<ComponentId, u32>`, `1_000` =
   default, `0` = off) consumed via `milp-bench --settings` so any registered `PresolveRuleId`,
   `CutFamily`, `HeurRuleId`, or `SymmetryKind` can be ablated deterministically without
   recompiling.

## Rust Module, Import & Micro-Architecture Conventions

1. **Rust 2024 module layout & visibility**: Use `foo.rs` + `foo/bar.rs` (**zero `mod.rs`**
   across the workspace), `pub(super)` over verbose `pub(in crate::parent)` for direct child
   modules, zero backward-compat `pub use super::...` re-export shims, and `#![warn(missing_docs)]`
   clean.
2. **Rule-4 imports (`scripts/check_imports.py`)**: Group imports strictly as
   `(1) std/core/alloc`, `(2) external`, `(3) workspace crates`, `(4) crate/super/self`, with blank
   lines between groups and **no blank line splitting group-4 imports**. Zero `HashMap`/`HashSet`.
3. **Scoped RAII rollback (`TrailScope`)**: Unwired standalone primitive providing automatic
   `rollback_to(mark)` on drop unless `.commit()` is called, intended for infallible single-trail
   lexical probes (probing, diving, WalkSAT). Production callers currently use explicit `TrailMark`
   / `rollback_to` and checkpoint tokens.
4. **Boundary-only phantom space branding**: Unwired standalone primitive (`SpaceMap` / `Col<S>` /
   `Row<S>` in `milp-model::kernel::space`) built on `milp_core::index::Key` and `index::Vec<I, T>`
   to distinguish `Orig`, `Working`, and `SubMip` coordinates at translation boundaries without
   monomorphizing hot search engines over space markers; currently unit-tested only.
5. **Typestate for one-shot builders only**: Use typestate on by-value builders; keep cyclic or
   resumable runtime objects (`LpSession`, root stages) as encapsulated runtime enums with checked
   transitions.
6. **Unforgeable simplex proof tokens**: `milp_simplex::bound::Safe` and
   `milp_simplex::cert::{Farkas, Ray, Reduced, PrimalDual, Binding}` use private checked
   constructors to bind every proof to its trail mark and row-set version.
7. **Exhaustive `EnumTable<K, V, N>` + tiny declarative macros**: Inline `[V; N]` arrays keyed by
   finite `EnumIndex` enums guarantee canonical order and complete registration; `contract_suite!`
   and `test_model!` in `milp-testkit` eliminate repetitive test boilerplate.
8. **Ratchets (`scripts/arch-ratchet.toml`)**: Strictly monotonic downward ceilings enforced by
   `python3 scripts/check_arch.py`. Currently `cfg_test_prod_hooks = 0`, `untested_subsystems = 0`,
   with remaining legacy `max_prod_lines` (111 files > 700 prod LOC) and `max_struct_fields` (16
   structs > 12 fields) strictly prohibited from growing. Every new prod `.rs` file must be
   `<= 700` LOC and every new prod struct `<= 12` fields.

## Formal TLA+ & Determinism Invariants

All five specs under `specs/` are model-checked with TLC via `./scripts/tla.sh`:

| Spec | Enforced Invariant |
|---|---|
| `ClockStackPrefix` | Strict prefix determinism: algorithmic code and ROI accountants read only committed `ClockView` work, model structure, and policy — never remaining budget, `Budget::Work(L)`, or wall-clock time. Outer limits enforce via `push_stop_frame_sub_ticks`. |
| `EpochCoordinator` | Barrier determinism: workers check only prior-barrier committed memory plus own local delta (never mid-epoch atomics) and fold deltas in canonical `WorkerId` order `1..W`. `MemoryLedger` provides an unwired standalone deterministic logical byte helper counting from `.len()` and constants. |
| `PoolExecutionLifecycle` | Re-entrant safety: `ThreadPool::execute_epoch` is non-re-entrant from workers. `SearchSubSolveRunner` runs strictly sequentially inline (`workers = 1`), enforces `submip_depth == 0`, isolates `ProofDag`, and supports override objectives, extra columns, `FeasibilityFirst`, `StopOnFirst`, warm basis hints, and `SubMipReach`/`presolve_infeasible`. |
| `ViprTreeStitching` | Fragment merging validates node state, exact `checked_add(1)` integer disjunctions, explicit `ProofNodeKind::Axiom { line_index }` references, and scope containment regardless of arrival order or cut eviction. |
| `LexHoldAndValidity` | Level carry-over filters clauses, cuts, and fixings identically against `hold_table.first_dropped_slot` without zeroing pool capacities. |

## Four-Tier Testing Pyramid & Verification

- **Tier 0 (`< 5s`, inner loop):** `python3 scripts/check_arch.py` (DAG, `<= 700` prod LOC/file,
  `<= 12` fields/struct, `cfg_test_prod_hooks = 0`, `untested_subsystems = 0`, live trait dispatch,
  boundary sync, `AGENTS.md` skill sync), `python3 scripts/check_imports.py`,
  `python3 scripts/check_clean_room.py`, and `./scripts/dev.sh fast`.
- **Tier 1 (`< 30s`, integration):** Consolidated `milp` integration tests (using `milp-testkit`
  and `test_model!`), `crates/milp-simplex/tests/compile_fail.rs`, and single-crate
  `./scripts/dev.sh test <crate>`.
- **Tier 2 (fetch-free canary):** `./scripts/dev.sh canary` runs deterministic `multilevel` and
  synthetic models with exact rational verification and `--phases-out` telemetry diffing.
- **Tier 3 (full gate & deep fuzzing):** `./scripts/ci.sh` (format, clippy, rustdoc without
  `--document-private-items`, single `--all-features` doctest pass, feature-matrix `cargo check`,
  `profile.ci` nextest, packaging, `cargo deny`), `./scripts/tla.sh`, nightly `PROPTEST_CASES=10000`
  sweeps, 8 `libFuzzer` targets (`mps_parse`, `lp_exact`, `milp_exact`, `cut_validity`,
  `vipr_verify`, `presolve_replay`, `parallel_determinism`, `anytime_contract`), and
  `milp-bench` paired gates (`netlib` 109, `miplib` 185, `multilevel` 22).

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
