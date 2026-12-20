# `milp` `arch/v2` Master Blueprint & Resumption Plan

> **Temporary plan file:** Tracks the active branch refactor and will be removed before merge to `main`.
> **Status:** Stage 0 complete; ready to execute Stages 1–5.
> **Clean-room status:** Strictly clean-room prose.

---

## 1. Header & How Future Sessions Resume

### Target Branch & Execution Model
- **Branch:** `arch/v2`, cut from `main` after the active long-running session finishes (pause unrelated tuning on `main` while `arch/v2` is in flight).
- **Commit 0 on `arch/v2`:** Move this file into `docs/refactor-plan.md`, update checkboxes and commit SHAs after each stage/commit, and archive or delete it in Stage 5 before rebasing/fast-forwarding `arch/v2` onto `main`.
- **Resumption protocol for any new session:**
  1. Read `docs/refactor-plan.md` (this file) to find the next unchecked item in Section 7.
  2. Read root `AGENTS.md` and `ARCHITECTURE.md` (once rewritten in Stage 0) and any relevant nested crate `AGENTS.md`.
  3. Run `python3 scripts/check_arch.py` and the narrowest tier test for the crate you are touching before and after changes.
  4. Update the Stage checklist in `docs/refactor-plan.md` with the commit SHA and gate results before ending the session.

### Locked-In Strategic Decisions
1. **Option A-Full Crate Topology (13 published crates + dev-only `milp-testkit`):**
   Split the `milp-mip` monolith (~214k LOC in one compilation unit) into an acyclic, compiler-enforced DAG with all 4 prerequisite dependency fixes resolved (see Section 2).
   - *Historical note:* Prior consolidation commits (`9a552fb`, `e48d5a5`) merged `milp-lp`, `milp-presolve`, `milp-cuts`, `milp-testkit`, and `milp-search` back into `milp-mip` and banned them in `scripts/ci.sh:42-49`, `.github/workflows/ci.yml:36-38`, `flake.nix:140`, and `deny.toml:15`. Option A-Full deliberately reverses that ban *only after* fixing the underlying dependency edges and test-dependency cycles that caused friction.
2. **Breaking `0.1.0-dev` Cleanup of `milp::options`:**
   Redesign the public options surface into a clean 3-layer config (Section 3.2), removing duplicate enums, mutually-exclusive budget limitations, and redundant `CertifiedOptions`.
3. **Zero-Shim, Bisectable Two-Half Branch Strategy:**
   - **Half 1 (Stages 0–2) — Pure Structural Isomorphism:** Zero intentional algorithmic, heuristic, cut-formula, or schedule changes. Every commit keeps the tree green; verification oracle is exact optima parity plus canary/Netlib/determinism parity.
   - **Half 2 (Stages 3–5) — One Upgrade Per Commit:** One unified manager, trait registry, or P0 bugfix cluster per commit with paired multi-seed benchmark telemetry (`--permutations >= 3` on `--gate-dev`).
4. **Dropped & Rewritten Repository Rules (Cutting Ceremony, Adding Semantic Gates):**
   - **Drop rigid 2-level module ban** (old Rule #6, zero 3rd-level nesting) — directly caused 40+ 1,500–6,553-LOC monoliths. Allow natural Rust module depth (prefer `foo.rs` + `foo/bar.rs` over `mod.rs`) and enforce `<= 700` prod LOC per file mechanically via `scripts/check_arch.py`.
   - **Drop `--document-private-items`** from `ci.sh` — keep `#![warn(missing_docs)]` on public APIs of public-facing crates and `//!` crate-root docs on internal crates.
   - **Drop custom module-only workspace import restriction** in `scripts/check_imports.py` — under 13 crates, banning leaf imports of workspace crate traits/types (`use milp_cuts::CutSeparator;`) adds friction without safety; let `rustfmt` handle import grouping.
   - **Drop dogmatic `docs/` directory ban** — keep API and algorithm documentation with citations in `//!` rustdoc, while allowing `docs/` strictly for architecture ADRs and active multi-session plans.
   - **Replace `README.md` duplication check** with Cargo's `readme = "../../README.md"` where applicable.
   - **Replace committed `proptest-regressions/` files** (old Rule #7) — promote shrunk counterexamples into named, self-contained regression tests and default `failure_persistence: None` locally (enable persistence via env var only in `.github/workflows/stress.yml` so nightly 10k-case artifact uploads keep working).
   - **Reset `CHANGELOG.md`** — keep the `## [Unreleased]` header required by `.github/workflows/release.yml:36`, reset body to concise user-facing capabilities (~25–40 lines), and enforce strictly user-visible public API/CLI entries only (never internal refactors, perf tweaks, or threshold tuning).
   - **Replace `Switch::{Off, On}` soup** — use data-carrying ADTs (`Option<Config>`, `enum Polishing { Disabled, Active(Triggers) }`) so illegal combinations are unrepresentable.
   - **Replace silent error swallowing** — pair `#[deny(unwrap_used, expect_used, panic, indexing_slicing)]` with `clippy::let_underscore_must_use`, `index::Vec::get_checked(...) -> Result<&T, InvariantError>`, and loud `Err(InvariantError)` + `debug_assert!` propagation.
   - **Simplify CI optional-feature doc loop** — run doctests once (`--all-features`), verify optional feature matrices with fast `cargo check --no-default-features --features ...`, and unpin `compile_fail.rs` so it never silently skips on newer toolchains.

---

## 2. Locked-In Option A-Full Crate DAG & Ownership Map

```text
Published crates (13, lockstep workspace version, exact `=` pins):
  milp-exact      (zero default deps; optional `bigint`; cancel-aware Dixon lifting)
     └──▶ milp-core  (zero default `bigint`; `Problem`, `DetClock`, `exec`, `check`,
                      `index::Vec`, `diagnose`, canonical primitives: GCD/LCM,
                      floor_div/ceil_div, FNV-1a, SplitMix64, HierBitmap/BitQueue,
                      single timeout watchdog)
             ├──▶ milp-format   (feature-gated `mps`+`flate2` vs `vipr`; VIPR consumers
             │                   do NOT pull `flate2`; add `load_parsed(&Mps)`, bounded
             │                   `GzDecoder`, safe VIPR `Vec` allocation caps)
             ├──▶ milp-simplex  (pure i64 LP; zero `bigint`/`format`; decomposed `Primal`
             │                   and `Sifting` sub-structs)
             │       └──▶ milp-lp  (pure-linear exact-rational LP: unifies ALL THREE
             │                      existing stacks — `milp/src/lp/*`,
             │                      `search/pure_lp.rs` + `search/recession.rs`, and
             │                      the pure-LP core of `lp_bridge` — behind
             │                      `ExactLpRelaxation`, runtime-enum `LpSession`, and
             │                      estimated basis conditioning `kappa`)
             └──▶ milp-model    (shared MIP data layer: `CompiledModel`, `StructuralIndex`,
                                 boundary-branded `Col<Orig>`/`Col<Working>`/`Col<SubMip>`
                                 over `milp_core::index::Vec`, lexical infallible
                                 `TrailScope`, `RowActivityStore`, `Propagation`,
                                 `ConflictStore`, `Cut`+`CutProof`/`RowPremise`/`ColumnPremise`
                                 IR, `PseudocostView`, `SearchRegime`, `SolutionPool`
                                 (`Certified<Incumbent>` + `PrimalHint`), barrier-folded
                                 deterministic `MemoryLedger`, `CertificationPolicy`,
                                 `EngineProfile` + opt-in `serde` `AblationOverrides`)
                     ├──▶ milp-presolve  (`PresolveRule` + continuous ROI `PresolvePacer`)
                     ├──▶ milp-cuts      (`CutSeparator` + `CutSink` + `CutPool` + shared
                     │                    `(cuts, nnz)` `CutLoop`)
                     ├──▶ milp-sym       (`SymmetryDetector` + `Orbitope` + fixed
                     │                    `OrbitalPropagation`)
                     ├──▶ milp-heur      (`PrimalHeuristic` + `HeurContext` + unified ROI
                     │                    `HeurManager`; receives `&mut dyn SubSolveRunner`
                     │                    injected from `milp-search`)
                     ├──▶ milp-cert      (`ProofSink` + `ProofDag` + parallel VIPR 1.0
                     │                    stitching; depends on `milp-format/vipr`,
                     │                    `milp-lp`, `milp-model`)
                     └────────┬──────────┘
                              ▼
                        milp-search      (re-entrant `BranchAndCutEngine` + sequential
                                          `workers = 1` `SubSolveRunner` with `ProofDag`
                                          isolation + `BranchRule` + `Frontier` + typed
                                          `SearchHook` contexts + dedicated `lex/`
                                          multi-objective module)
                              │
                              ▼
                            milp         (thin public facade: clean 3-layer `Options`,
                                          pure-LP dispatch to `milp-lp`, MIP dispatch to
                                          `milp-search`, `readme = "../../README.md"`)

Unpublished workspace packages (`publish = false`):
  milp-testkit  (dev-only shared exact oracle, generator, `test_model!`, `contract_suite!`,
                 shared by `fuzz/` and all crate tests — replaces 2,750-LOC duplication)
  milp-cli      (`milp` binary: `solve`, `check`, `verify`)
  bench         (`milp-bench` runner, manifests, panels, JSON `AblationOverrides`, diff gates)
  fuzz          (excluded workspace; 8 `libFuzzer` targets sharing `milp-testkit`)
```

### The 4 Resolved Option A-Full Prerequisites
1. **Pure-linear `milp-lp` boundary:** `milp-lp` handles pure linear exact-rational LP solves, warm starts, cuts, basis reconstruction, polish, and recession cones. Exact MIP candidate checking for native `Indicator` / `Cardinality` constraints stays in `milp-model` (`CompiledModel::check_candidate`), so `milp-lp` never depends on `milp-model`.
2. **Zero edges between the 5 leaf crates:**
   - Lower `Cut` + `CutProof` + `RowPremise` + `ColumnPremise` into `milp-model` (severs `cert -> cuts`).
   - Lower `PseudocostView` (read-only trait/table) into `milp-model` (severs `heur -> branch`).
   - Lower `SearchRegime` into `milp-model` (severs `kernel -> search`).
   - Inject `&mut dyn SubSolveRunner` (owning sub-model presolve/postsolve + sequential B&C) from `milp-search` into `HeurContext` (severs `heur -> presolve` and `heur -> search`).
   - Keep `EngineProfile` + `AblationOverrides` (behind opt-in `serde` feature so `milp` default stays `serde`-free) in `milp-model`, or parse JSON solely in `bench/` and construct typed overrides.
   - Keep `milp-cuts` and `milp-heur` relying on `ExactLpRelaxation` + narrow LP view types rather than a 35-method god-trait.
3. **Zero crates.io lockstep publish deadlocks:**
   - Evict VIPR proof-checking unit tests out of `milp-cuts` (`mir.rs`, `gomory_tableau.rs`, `gomory.rs`, `mir_aggr.rs`, `clique.rs`) and `milp-sym` (`symmetry.rs`) into `milp-cert` / `milp` integration tests.
   - Evict `lp_bridge` unit tests out of `milp-presolve` (`reduce_subst.rs`, `working_rows.rs`).
   - No leaf crate may `dev-depend` on a sibling or higher crate in the publish order.
   - Configure OIDC trusted publishing and sequential index polling in `.github/workflows/release.yml` for all 13 published crates:
     `milp-exact` → `milp-core` → `milp-format` → `milp-simplex` → `milp-lp` → `milp-model` → `milp-presolve` → `milp-cuts` → `milp-sym` → `milp-heur` → `milp-cert` → `milp-search` → `milp`.
4. **Clean `milp-format` feature split:**
   - Gate `mps` + `flate2` behind `feature = "mps"` (default-enabled on `milp-format`, disabled when depended on by `milp-cert` with `default-features = false, features = ["vipr"]`).

### Canonical 4-Layer Data Representation (Down from 10)
1. **`Problem` (`milp-core`):** Immutable user/MPS IR. Add `LabelledProblem::into_parts()` and lazy `RawModel`.
2. **`WorkingModel` (`milp-presolve`):** Exists strictly during presolve; emits `(Arc<CompiledModel>, PostsolveLog)` directly.
3. **`CompiledModel` + `StructuralIndex` (`milp-model`):** Built once per level/restart as `Arc`, shared read-only across symmetry, propagation, cuts, heuristics, branching, certification, and LP lowering. Eliminates redundant `Structure::extract_from_model` and `lower_kernel_model` rebuilds (including on every leaf LP fallback in `cert/leaf.rs`).
4. **`RowActivityStore` (`milp-model`):** One exact `i128` incremental activity engine with runtime column-filter view (`AllColumns`, `WidenedContinuous`, `PureIntegerRows`), shared by `Propagation` and local-search heuristics (`walk_sat`, `interval_sweep`) — replacing `heur::row_eval::IncrementalRows` + `WalkRows`.

---

## 3. Core Traits, 3-Layer Config, Unified ROI Managers & TLA+ Invariants

### 3.1 Five Real, Production-Used Trait Boundaries
Every major subsystem is dispatched through its trait on the live hot path (enforced by `check_arch.py` — zero nominal/bypassed traits):

1. **`ExactLpRelaxation` (`milp-lp`)** — Unifies all 3 LP stacks (`milp/src/lp/*`, `search/pure_lp.rs` + `search/recession.rs`, pure-LP core of `lp_bridge`):
   - `solve_relaxation`, `solve_warm`, `add_cuts` / `purge_basic_cuts`, `apply_bound_deltas`, `checkpoint` / `restore` (fallible explicit marks), `exact_primal_vertex`, `exact_dual_bound`, `farkas_certificate`, `tableau_row`, `probe_branch_arm`, `estimated_kappa`.
   - Replaces `LpSolver`'s full-model clone on fractional `tighten()` and replaces 5 ad-hoc `DetClock`s with one threaded clock + `ClockFrame`.
2. **`PresolveRule` (`milp-presolve`)**:
   - `id(&self) -> PresolveRuleId`
   - `cost_class(&self) -> CostClass` (`Cheap | Medium | Expensive`)
   - `run(&self, model: &mut WorkingModel, log: &mut PostsolveLog, budget: &ClockFrame<'_>, clock: &mut DetClock) -> Result<ReductionYield, PresolveError>`
   - `ReductionYield { fixed, bounds, coeffs, rows_removed, implications }` feeds one continuous ROI pacer (crediting implications alongside fixings/bounds).
3. **`CutSeparator` + `CutSink` (`milp-cuts`)**:
   - `family(&self) -> CutFamily`
   - `phase(&self) -> CutPhase` (`Structural | Aggregation | Tableau | Disjunctive`)
   - `separate(&self, view: &SeparationView<'_>, budget: &mut CutPassBudget, sink: &mut dyn CutSink, clock: &mut DetClock) -> Result<SeparatorOutcome, CutError>`
   - `SeparationView` borrows `CompiledModel` + `StructuralIndex` + `LpSnapshot` directly (no `BaseInequality`/VUB rebuilds from raw `Problem`).
   - `CutPassBudget` monotonically decrements shared `(remaining_cuts, remaining_nnz, work_cap)`.
   - `CutSink` validates exactness, mints `Certified<Cut>`, attaches VIPR derivation metadata, and scores projected-to-free-subspace efficacy + cosine orthogonality. `CutPool` re-separation runs inside the pass as a first-class step.
4. **`PrimalHeuristic` + `HeurContext<'_>` + `HeurManager` (`milp-heur`)**:
   - `id(&self) -> HeurId`, `trigger(&self) -> HeurTrigger` (`PreLp | PostRootLp | TreeNode | OnIncumbent | Polish`)
   - `run(&self, ctx: &mut HeurContext<'_>, clock: &mut DetClock) -> Result<HeurOutcome, HeurError>`
   - `HeurContext` bundles `CompiledModel`, `StructuralIndex`, `SolutionPool` (verified `Certified<Incumbent>`s + typed `PrimalHint`s), `PseudocostView`, `&mut dyn ExactLpRelaxation`, and `&mut dyn SubSolveRunner`.
   - `HeurManager` replaces the 4 fragmented Node-0 budget regimes (`BeforeLpGate`'s hardcoded `EARLY_CAP_PERCENT = 66` + `10/7/7/1` clip weights, `par_root`'s 13 private `STEERING_*` tick caps, Stage-4's `4 * w_ref - root_heur_spent / 2`, and ad-hoc cooldowns) with one continuous ROI budget accountant over `EnumTable<HeurId, HeurStats, N>`.
5. **`BranchRule` / `Frontier` / `SearchHook` (`milp-search`)**:
   - `BranchRule` takes `BranchView<'_>` (including `&mut dyn ExactLpRelaxation`, `PseudocostTable`, `ConflictStats`, `NodeProbeCache`) so reliability branching runs through the trait in production.
   - `Frontier` owns `StoredNode` directly (not thin `NodeRecord`), encapsulating memory watermarks, plunging, and gap-scaled best-bound selection.
   - `SearchHook` provides typed context-scoped views (`RelaxationCtx<'_>`, `CandidateCtx<'_>`, `BranchingCtx<'_>`, `ProgressCtx<'_>`) unifying lazy callbacks, symmetry, and observers.

### 3.2 3-Layer Config Design (Replacing `Switch` Soup & Shadow Constants)
Audit baseline: `milp-mip/src/policy.rs` has 54 structs/enums and 196 public fields (52 `Switch`es, 119 numeric thresholds, 18 enums), plus ~125+ hidden module constants (`cuts/settings.rs` ~49, `cuts/scheduler.rs` 21, `branch/select.rs` 23, `heur/account.rs` + `scheduler.rs` 18, `search/par_root.rs` 13, `search/before_lp.rs`).

- **Layer 1 — Public `milp::Options` (~8 fields, ~450 LOC down from ~1,400):**
  - `emphasis: Emphasis` (`Balanced | Feasibility | Optimality | BestBound | SearchOnly`)
  - `limits: Limits` (composable struct: `work: Option<WorkUnits>`, `nodes: Option<NonZeroU64>`, `solutions: Option<NonZeroU32>`, `time: Option<Duration>`, `tree_memory: ByteLimit` — any combination allowed)
  - `execution: Execution` (unified — deletes duplicate `options::Parallelism`)
  - `certification: Option<Certification>` (`Certification { proof_memory: ByteLimit }` — deletes duplicate `CertifiedOptions`, enforces `proof_memory` live)
  - `seed: Seed`
  - `unsettled: UnsettledPolicy`
  - `level_overrides: BTreeMap<LevelId, LevelOptions>` (`LevelOptions.unsettled: Option<UnsettledPolicy>` so levels can override `DropHold` back to `Stop`)
  - `cancel: Option<CancelToken>`
- **Layer 2 — Internal `EngineProfile` (~25–30 continuous controls):**
  - Derived deterministically from Layer 1 (`Emphasis` + `Limits` + `Certification`).
  - Embeds `milp_simplex::Policy` directly (deletes the 6 mirrored simplex enums in `milp-mip`).
  - Uses data-carrying ADTs (`Polishing::Disabled | Polishing::Active(PolishTriggers)`, `Option<SymmetryProfile>`) — zero `enabled: Switch` with orphan fields.
  - Deletes fake `Off / Auto / On` triplets where one strategy dominates (e.g., keep `Amortised` refactor, `ScaleAwareRelative` tail-off, `SixPhase` indicator presolve; delete invariant-toggle `Switch`es like `canonical_ordinal_merge`, `fail_closed_cancel_reassembly`, `cascade_drop_invalidates_after`, `partial_crush_no_rollback`, `aux_settle_adopt_settled`, `binary_bound_clamp`, `zero_root_flags_on_branch_entry`, `lns_dual_reset_exempt`).
- **Layer 3 — Dev/Bench `AblationOverrides` (JSON in `milp-bench --settings`, NOT public `milp::Options`):**
  - `disabled: BTreeSet<ComponentId>` + `effort_scales: BTreeMap<ComponentId, f64>` over every registered `PresolveRuleId`, `CutFamily`, `HeurId`, and `SymmetryKind`.
  - Allows zero-recompile surgical ablation of any single rule/family before editing Rust.

### 3.3 Additional Core Components
- **`SolutionPool` (`milp-model`):** Unifies `heur::CandidatePool`, `search::IncumbentStore`, and ad-hoc `pre_lp_seed` plumbing. Holds top-K diverse `Certified<Incumbent>` solutions plus strictly separated typed `PrimalHint`s.
- **`MemoryLedger` (`milp-model`):** Deterministic logical byte estimator shared by `Frontier`, `CutPool`, `ConflictStore`, and `ProofDag` so `TreeMemoryLimit` and `ProofMemoryLimit` are enforced live.
- **`CertificationPolicy` (`milp-model`):** Consolidates the 45+ scattered `CertifiedMode::Vipr` / `is_vipr` gating checks across search, cuts, symmetry, and conflict learning into one explicit capability struct.
- **Structured Error Taxonomy:** Separate (a) user/input errors (`InvalidModel`, `InvalidOptions`), (b) expected stops (`WorkLimit`, `TimeLimit`, `MemoryLimit`, `Cancelled` — always `Outcome`, never `Err`), and (c) typed internal faults (`InvariantError` — never flattened to `detail: String`).
- **Model Quality Diagnostics (`milp_core::diagnose`):** Flags extreme coefficient ranges, loose Big-M vs native `Indicator`, and scaling warnings.

### 3.4 Non-Negotiable TLA+ & Determinism Invariants
All 5 specs under `specs/` remain checked by `./scripts/tla.sh`:
1. **`ClockStackPrefix.tla` (Strict Prefix Determinism):** Unified ROI accountants (`HeurManager`, `CutLoop`, `PresolvePacer`, branch probe allocator) MUST read **only** committed `ClockView` work, model structure, and policy — **never** remaining global budget (`limit - spent`), configured `Budget::Work(L)`, or wall-clock time. Outer global limits are enforced solely via `DetClock::push_stop_frame_sub_ticks` (invisible to algorithmic code).
2. **`EpochCoordinator.tla` (Barrier Determinism & `MemoryLedger`):** `MemoryLedger` MUST compute deterministic logical byte counts from `.len()` and fixed constants — **never** `Vec::capacity()`, allocator stats, or `size_of::<usize>()`. Workers check only `committed_mem (prior barrier) + own_local_delta`; **never** read a shared mid-epoch `AtomicU64`. Deltas fold strictly at epoch barriers in canonical `WorkerId` order `1..W`. Preserve or co-update `BeforeLpGateInvariant` and `RootTailOffZerosFlags`.
3. **`PoolExecutionLifecycle.tla` (Re-Entrant `SubSolveRunner` Safety):** `ThreadPool::execute_epoch` (`exec/pool.rs:79-85`) is NOT re-entrant from inside worker threads (nested parallel epochs deadlock). `SubSolveRunner` MUST enforce strictly sequential inline execution (`workers = 1`, zero `ThreadPool` dispatch), recursion guard `submip_depth == 0`, and `ProofDag` isolation. It must support all 6 existing sub-MIP requirements from `heur/submip.rs:42-127`:
   - `override_objective` (e.g., Hamming proximity) while keeping `cutoff_objective_upper` on the *original* objective
   - `extra_cols` (proximity slacks)
   - `SubMipSearchMode::FeasibilityFirst` node ordering
   - `SubMipStopMode::StopOnFirst`
   - `WarmBasisHint` basis inheritance
   - Returning `SubMipReach` + `presolve_infeasible` telemetry (needed by `HeurScheduler` and `heur/neighborhood.rs` halving).
4. **`ViprTreeStitching.tla`:** Fragment merging validates node state, exact `checked_add(1)` integer disjunctions, explicit `ProofNodeKind::Axiom { line_index }` references, and scope containment.
5. **`LexHoldAndValidity.tla`:** Carry-over filters clauses, cuts, and fixings identically against `hold_table.first_dropped_slot` without zeroing pool capacities.

---

## 4. Sharpened Rust Micro-Architecture Patterns (Post-Review)

Apply these idioms inside modules — adjusted for the adversarial review findings:

1. **Scoped RAII Rollback (`TrailScope`):** Use `TrailScope<'a>` (dropping to `trail.pop_to(mark)` unless `.commit()` is called) **strictly for infallible, single-trail, lexical speculative probes** (`presolve/probing`, `heur/dive`, `heur/walk_sat`). Keep explicit `TrailMark` / `Checkpoint` for `ActivePathCache` (non-lexical cross-call partial LCA unwind at `branch/worker.rs:144-258`) and fallible `lp.undo()` (Rust `Drop` cannot return `Result`).
2. **Boundary-Only Phantom Space Branding (`Col<S>`, `Row<S>`):** Reuse existing `milp_core::index::Key` and `milp_core::index::Vec<I, T>` (do NOT add a duplicate `IndexVec`). Brand `Col<Orig>`, `Col<Working>`, and `Col<SubMip>` (with `SpaceMap<A, B>`) **at translation boundaries** (`Postsolve`, `ActiveBlock.orig_col_map`, `LazyEvaluator`, `SubMip`). Do **not** make `Propagation`, `CutPool`, or `BranchAndCutEngine` generic over `<S>` (avoids compile-time monomorphization bloat and glue friction with unbranded `column::Id`).
3. **Typestate Strictly for One-Shot By-Value Builders:** Keep typestate for builders like `Builder<Pending> -> Builder<Objectives>`. Do **not** force typestate onto cyclic/resumable runtime objects (`LpSession` inside `Vec<WorkerState>`, `RootStage` suspended across `ActiveBlock.resumable` quantum slices) — under `#![forbid(unsafe_code)]`, those use encapsulated runtime enums with narrow, checked transition methods.
4. **Unforgeable `Certified<T>` Tokens:** Extend private-constructor certification tokens (`Certified<Cut>`, `Certified<Incumbent>`, `Certified<DualBound>`, `Certified<PruneReason>`) in `milp-model` / `milp-cert`, composing directly with `milp-simplex::cert`'s existing unforgeable `Safe`/`Farkas`/`Ray`/`Reduced` types (no double-wrapping).
5. **Split-Borrow Capability Views & Typed `SearchHook` Contexts:** Group stateful fields by borrow cadence (`Shared`, `Domain`, `Relaxation`, `Stats`), expose `split_mut()`, and pass narrow context views (`RelaxationCtx`, `CandidateCtx`, `BranchingCtx`, `ProgressCtx`) so illegal operations don't exist on the type.
6. **Epoch-Stamped Dense Workspaces (`StampVec` + `ScratchPool`):** `O(1)` reset via `epoch += 1`, `O(1)` membership lookup, deterministic `touched` iteration, RAII clear-on-drop.
7. **Exhaustive `EnumTable<K, V, N>` + `const _: () = assert!(...)`:** Inline `[V; N]` arrays keyed by finite enums (`HeurId`, `CutFamily`, `PresolveRuleId`) guaranteeing canonical order and compile-time registration completeness; `const assert!` catches conflicting defaults at compile time.
8. **Tiny Declarative `macro_rules!` (Zero Proc-Macro Overhead):**
   - `define_bounded_newtype!` (collapses ~400+ LOC of `TreeMemoryLimit`/`ProofMemoryLimit`/`PerMille`/`PositiveCount` boilerplate)
   - `contract_suite!` (auto-generates property-based contract tests for any `PresolveRule`, `CutSeparator`, or `PrimalHeuristic`)
   - `test_model!` (crisp 4-line readable models replacing 937 verbose `Builder::new()` blocks)
9. **Avoid Over-Monomorphization & Eliminate `#[cfg(test)]` Prod Hooks:**
   - Parameterize `RowActivityStore` over a lightweight runtime filter enum (not 3 ZST monomorphizations of 6,500-LOC `walk_sat.rs`).
   - Use `&mut dyn SearchObserver` / thin optional trace hooks instead of monomorphizing `BranchAndCutEngine<T>` over `NoopTrace`.
   - Remove all 223 `#[cfg(test)]` hooks/fields from production structs via trait seams (`ExactLpRelaxation`, `CutSink`, `SearchHook`, `DetClock`).
   - Centralize clamped float-to-int conversions (`f64_to_u64_clamped`, `f64_to_i64_clamped`) to eliminate the 12 scattered `#[expect(clippy::cast_possible_truncation)]` sites.
   - Replace silent `let _ =` / `.ok()` / `unwrap_or_default()` on invariants with `Err(InvariantError)` + `debug_assert!`.

---

## 5. Agent-Support & Harness Engineering Blueprint

Informed by empirical `AGENTS.md` and harness-engineering practices (progressive disclosure, strict machine-enforced layering, remediating linters, separate evaluator/architecture roles, avoiding prose bloat):

### 5.1 Root `AGENTS.md` (Ground-Up Rewrite, ~60–80 Lines)
Treat root `AGENTS.md` as a **concise index map, not an encyclopedia**:
- **Quick Commands first:** Exact one-line commands for Tier 0 contract tests, Tier 1 `milp` suite, canary + ablation JSON, `check_arch.py`, `ci.sh --fast`, full `ci.sh`, `tla.sh`.
- **3-tier Operational Boundaries:**
  - *Always:* run `check_arch.py` + narrowest crate tests; promote shrunk property failures to named tests; keep `CHANGELOG.md` strictly user-visible.
  - *Ask First:* adding external deps, changing Option A crate DAG, adding Layer-1 `milp::Options` fields, editing TLA+ specs.
  - *Never:* violate clean-room rules, commit opaque `proptest-regressions/` or `.mps`/`.mps.gz`, add `#[cfg(test)]` fields in prod structs, use silent error swallowing (`let _ =` / `.ok()` / `unwrap_or_default()`) on invariants, read wall-clock/remaining budget in algorithms.
- **3–4 Short GOOD/BAD Rust Snippets:** (a) loud `Err(InvariantError)` vs silent `.ok()`/`unwrap_or_default()`, (b) `TrailScope` lexical probe vs manual `pop_to`, (c) `EnumTable` + `AblationOverrides` registration vs ad-hoc `Switch`, (d) `test_model!` + `contract_suite!` vs 30-line `Builder::new()`.
- **Pointers:** `ARCHITECTURE.md` (single authoritative blueprint), `docs/refactor-plan.md` (temporary; removed before merge), and the 6 skills table.

### 5.2 Optional Nested Crate `AGENTS.md` Files (15–25 Lines Each)
Place nested `AGENTS.md` **only** where non-obvious local invariants apply:
- `crates/milp-simplex/AGENTS.md`: zero-`bigint`/zero-`format` rule, unforgeable `cert` constructors, deterministic floating-point evaluation order.
- `crates/milp-cert/AGENTS.md`: `ProofSink` scope/disjunction exactness, `milp-format/vipr` without `flate2`, `ProofDag` memory bounds.
- `bench/AGENTS.md`: never commit `.mps`/`.mps.gz`, ablate-first JSON workflow, `--permutations >= 3` rule, separate `CARGO_TARGET_DIR`.

### 5.3 Consolidated 6 Skills in `.agents/skills/` (Down from 9)
| Skill | Replaces | Responsibility |
|---|---|---|
| `architecture` | `principled-design` | Algorithmic generality veto + Rust structural discipline + `check_arch.py` ratchet rules |
| `extend-solver` | stale `extend-solver` | V2 plug-in recipes for `PresolveRule`, `CutSeparator`, `PrimalHeuristic`, `BranchRule`, `SearchHook` (register in `EnumTable` + `AblationOverrides` + `contract_suite!`, no ad-hoc knobs) |
| `verify` | `verify` + `fuzz` | 4-tier verification loop (Tier 0 `<5s` contracts → Tier 1 `<30s` `milp` suite → Tier 2 fetch-free canary → Tier 3 full `ci.sh`, `PROPTEST_CASES`, `libFuzzer`, TLA+) |
| `bench` | `bench-miplib` + `bench-netlib` | Unified runner/gating playbook (Netlib, MIPLIB + `dev-core`/`cut-dev`/`feas-dev`, Multilevel, Canary, `--node-limit`, `--gate-dev`, `--permutations`, JSON ablation) |
| `triage` | `triage-bench` + `profile` | Root-cause diagnosis: **ablate first via JSON**, multi-seed variance check, `--phases-out` + `perf`, determinism check |
| `release` | `release` | Option A 13-crate lockstep publish order + user-facing `CHANGELOG.md` check |

*(Also update global `solver-research` skill separately if desired so it stops referencing `docs/references.md` and `// Technique:` prefixes when working in `milp`.)*

### 5.4 Mechanical Gates (`scripts/check_arch.py` + `scripts/arch-ratchet.toml` + Clippy)
Run `scripts/check_arch.py` inside `ci.sh --fast` (< 1s) with **self-remediating error messages** (each failure prints the exact fix pattern). Existing debt enters `scripts/arch-ratchet.toml` and can only decrease monotonically:
- Acyclic Option A crate DAG verified directly from `cargo metadata` (kills `flake.nix` vs `ci.sh` drift).
- New prod file `<= 700` LOC (ratchet existing 40+ monoliths down).
- New prod struct `<= 12` fields (ratchet existing god bags down).
- Zero new `#[cfg(test)]` items outside test modules (ratchet 223 → 0).
- Zero bypassed core traits (`ExactLpRelaxation`, `PresolveRule`, `CutSeparator`, `PrimalHeuristic`, `BranchRule`, `Frontier` must each have live generic/`dyn` production dispatch).
- Zero new shadow tuning `const`s outside `EngineProfile` / ROI accountants.
- Every registered `PresolveRuleId` / `CutFamily` / `HeurId` wired into `AblationOverrides` and covered by `contract_suite!`.
- Every `proptest!` honors `PROPTEST_CASES` (ban hardcoded `with_cases(N)` and `RngSeed::Fixed`).
- Every `trybuild` glob matches `>= 1` file (would have caught `tests/minting/*.rs`).
- Every subsystem `> 500` prod LOC has tests (would have caught `cert/`'s 4,458 LOC / 0 tests).
- `AGENTS.md` skills table matches `.agents/skills/` exactly.
- `flake.nix` dependency assertions match `scripts/ci.sh` (auto-check or shared manifest).
- Upgrade `[workspace.lints.clippy]` + `clippy.toml`: enable `too_many_lines` (`<= 150`), `cognitive_complexity`, `large_enum_variant`, `let_underscore_must_use`.

### 5.5 Anti-Goodhart Workflow Separation
- **Architecture/bugfix sessions** never tune heuristic weights.
- **Benchmark-push sessions** must: (a) ablate via JSON first, (b) test one hypothesis per commit, (c) pass `--permutations >= 3` on `--gate-dev`, (d) pass `check_arch.py` and `contract_suite!` before running MIPLIB, and (e) get an independent adversarial diff review before merging non-trivial changes.

---

## 6. Complete Tech-Debt & P0 Bugfix Ledger

### 6.1 P0 — Soundness, Dead-Feature, Safety & Correctness Bugs (14 Finds)
| # | Bug | Exact Location(s) | Planned Fix Stage |
|---|---|---|---|
| P0-1 | Dynamic orbital fixing 100% dead in production while burning per-node `DetClock` work (`sibling_explored: false` hardcoded in sole prod constructor) | `crates/milp-mip/src/branch/explain.rs:1281`, `crates/milp-mip/src/symmetry/propagate.rs:743` | Stage 3 |
| P0-2 | False `Infeasible` when `symmetry.lex = On` on covering orbitopes (`tau_sign = -1` conflicts with descending `orbitope_fix.rs`) | `crates/milp-mip/src/symmetry/factors.rs:106,240`, `symmetry/propagate.rs:331-355`, `symmetry/orbitope_fix.rs:188-256` | Stage 3 |
| P0-3 | Corrupted per-depth stabilizer orbits (merges leaf automorphisms into all depths without stabilization check; never resets on backtrack); dead `backtrack_lca` / `leftmost_branch_verts` | `crates/milp-mip/src/symmetry/search.rs:163,254-260,278,307-311,365-367` | Stage 3 |
| P0-4 | Silent `i64` overflow drops terms as `0` in symmetry verification (`i64::try_from(v).ok()` inside `filter_map`), accepting invalid permutations | `crates/milp-mip/src/symmetry/verify.rs:235-248,536-570`, `symmetry/graph.rs:433-436` | Stage 3 |
| P0-5 | Nogood validity leaks: `ObjectiveCutoff` skipped, `Implication` drops `edge.validity` (`let _ = st;`), `GlobalCut` lacks `Validity`, `Origin::Level` rows not narrowed | `crates/milp-mip/src/branch/learn.rs:339-374,607,703-719`, `branch/explain.rs:146-180` | Stage 3 |
| P0-6 | `LexWorkingClone::filter_for_next_level` bypasses `first_dropped_slot` for `carried_clauses` AND resets pool capacities to `(1, 1)` / `0` when carry is `Off` | `crates/milp-mip/src/search/holds.rs:285-294`, `search/restart.rs:1691`, `kernel/conflict.rs:278-292` | Stage 4 |
| P0-7 | Broken tie-pass math: lexicographic chunking instead of tie sum, fractional vars truncated to `0`, `i64::try_from` drops bounds, `saturating_neg` mutates `i64::MIN`, drops `rescale()`, maps `Infeasible\|Unbounded` to `Cancelled`, double-counts `found_work_sub_ticks`, discards `tie_clk` | `crates/milp-mip/src/search/tie_passes.rs:64-75,146,167-197,227-279,355-366` | Stage 4 |
| P0-8 | Restart state corruption: `close_under_cutoff` skips `rebuild_slots`, `Unbounded` ray discarded, `ReadyForTree` wipes non-root depth/parent/lineage | `crates/milp-mip/src/search/restart.rs:1011-1095` | Stage 4 |
| P0-9 | `cert/` VIPR bugs (0 unit tests in 4,458 LOC): `saturating_add(1)` non-complementary split disjunctions; missing validation in `FragmentBuilder` & `merge_fragment_tree`; silent bound substitution in split cuts; unchecked `ProofStepId == CON line_index`; `ViprStatus::BudgetCapped` unreachable; multi-level VIPR proofs overwritten; `rational_to_core_value` silent `i128::MAX`/`0` fallback; `ProofDag::record_cut` unwired; unbounded `O(nodes * cols)` `tree_nodes`; unbudgeted `linear::solve_rational(..., Unlimited)` | `cert/derive_cut.rs:64-66,210,387-390,437-470`, `cert/stitch.rs:396-476`, `cert/remap.rs:162-190`, `cert/derive.rs:193`, `cert.rs:180-186,236,307-357`, `cert/emit.rs:64-78`, `search/restart.rs:1380,1425`, `search/levels.rs:513-516`, `search/holds.rs:423-441` | Stage 3–4 |
| P0-10 | Unchecked untrusted `Vec::with_capacity` OOM/DoS + lax rational grammar (`--5`, `+-1.5`) + leading-only `%` comment stripping in VIPR checker; unbounded `GzDecoder` decompression in MPS & SOL readers | `crates/milp-format/src/vipr/checker.rs:115,136,368,614,690-694`, `mps/reader.rs:31-35`, `sol.rs:235-239` | Stage 1 |
| P0-11 | Un-cancellable exact Dixon lifting & modular LU (`abort` dropped before `dixon::solve_*`, up to `HARD_MAX_STEPS = 8192`); `solve_pair_i64_scaled` lacks `_with(DixonPolicy)` | `crates/milp-exact/src/linear.rs:95,146,195,255,295,647`, `dixon.rs:730,942`, `dixon/modular.rs:202` | Stage 1 |
| P0-12 | `Rational::lcm(-3, 5) == -15` sign bug; `Rational::scaled` panics on `den == 0`; `Dyadic::scaled_to` silently wrong in release if `net < 0`; `check.rs` fallback panics on `total_den == 0` | `crates/milp-exact/src/rational.rs:84-93,207,223-237`, `crates/milp-core/src/check.rs:489-493` | Stage 1 |
| P0-13 | Dead `--scale` CLI flag (`let _ = scale_mode;`); `MpsChecker` ignores `OBJNAME` and `infinity()`; `MilpChecker` substitutes `0` for OOB indicator and ignores multi-level objectives | `bench/src/netlib.rs:61`, `bench/src/checker/mps.rs:29,173,206-210`, `bench/src/checker.rs:147,173` | Stage 0–1 |
| P0-14 | Silent error swallowing: ~162 risky `let _ =` (`pump_lp`, `submip`, `dive`, `worker`, `lp/session`, `cuts/pool`, `vipr/writer`), ~85 error-masking `.ok()` (`options.rs:1132-1162` turning overflow into unlimited `None`, watchdog spawn `.ok()` disabling `--time-limit`, `mps.rs:243`, `pure_lp.rs:733`, `recession.rs`), ~65 `unwrap_or_default()` (`walk_sat.rs:493` div-overflow→`0`, `restart.rs:897` dropping pseudocosts, `factor/` invalid handles→empty) | Workspace-wide (see specific paths above) | Stage 0–5 |

### 6.2 Facade, Test & Tooling Bugs
- `CertifiedOptions::proof_memory` unenforced live (post-hoc clone check in `crates/milp/src/outcome/translate.rs:480-525`).
- `LevelOptions::unsettled` cannot override global `DropHold` back to `Stop` (`crates/milp/src/options.rs:647,996`).
- `outcome/pure_lp.rs:14-43,64` ignores `Options::effort` and hardcodes `LpPresolve::Auto`.
- `LoadedMps::trivial_infeasible` (`crates/milp/src/mps.rs:148-211`) builds 3 discarded models + solves a 4th dummy model just to return `Outcome::Infeasible`.
- `WatchdogGuard` (`crates/milp/src/outcome/driver.rs:185-199,277-344`) spawns a 5 ms polling OS thread even when `time_limit.is_none()` and `<= 1` `CancelToken` is supplied.
- `num-rational-interop` leaks `BigRational` methods unconditionally in `crates/milp/src/exact.rs:111,204,210`.
- `crates/milp-simplex/tests/compile_fail.rs:20-26` globs nonexistent `tests/minting/*.rs` (0 files tested) and early-returns unless toolchain is literally `1.97.1`.
- `flake.nix:136` asserts `! milp-mip -> milp-simplex` (drifted from `Cargo.toml` and `scripts/ci.sh:170`).
- `ProptestConfig::with_cases(32/64)` (`crates/milp-mip/tests/presolve.rs:2214`, `milp-simplex/src/presolve/tests.rs:177`) and `RngSeed::Fixed` (`milp-simplex/tests/properties.rs:88-94`, writing to `regressions/`) defeat nightly `PROPTEST_CASES=10000`.
- Policy bugs: `oversize_pool_trigger = 10_000 > pool_capacity = 4_096` (unreachable), `adaptive_root_pass_base = 24 == root_rounds = 24` with `regime_nonfrac_mult = 1` (inert), `tail_off_rel_ppm = 1_000` silently clamped to `1e-4` (`cuts/scheduler.rs:1363-1365`), `TIE_WEIGHT_*` diverges from `BranchScoringPolicy` (`branch/select.rs:34-36`), dead `ScalePerMille` + 4 dead `*Context` wrappers, dead `cert.rs` / `branch/` / `symmetry/` symbols.

### 6.3 P1 — Performance, Duplication & Monolith Ledger
- **3 duplicated LP stacks (~20.7k LOC total):** `crates/milp/src/lp/` (6,458 LOC) + `crates/milp-mip/src/lp_bridge/` (11,718 LOC) + `crates/milp-mip/src/search/{pure_lp,recession}.rs` (2,500 LOC).
- **Triple-parsed / double-scaled MPS via text round-trip inside wall-clock timers:** `bench/src/miplib.rs:213-309`, `crates/milp-cli/src/solve_cmd.rs:195-210,395-435`, `check_cmd.rs:84-99,148-158`.
- **Hot-path structure bloat & clones (524 `.clone()` calls inside loops):**
  - `FrontierQueue` (`branch/store.rs:423-444`) maintains 7 separate B-trees (stale `by_projection`, clones `ExactBoundOrd` 4×/push).
  - `PseudocostTable`, `SteeringTable`, `GlobalFixingTable` use `BTreeMap` instead of dense `index::Vec`.
  - `search/epoch.rs:233-246` constructs a fresh empty `TreeFamilyTracker::new()` per node (defeating tree-cut cooldowns).
  - `presolve/working.rs:628` clones whole `row_inc` `Vec` per dirty column.
  - `search/node_tasks.rs:1006,1016,1028` & `barrier.rs:388-404` clone entire `PseudocostTable`, `local_clauses`, pools, and snapshots on epoch sync.
  - `cert/leaf.rs:219-227` rebuilds `Model` + `LoweredModel` on every leaf LP fallback.
  - `symmetry/verify.rs:165-305,367-470` unpriced setup + full-problem scan per candidate permutation; `symmetry/orbitope.rs:395-422` unpriced `O(|gens|^2 * |support|)`.
  - `milp-core/src/scale/equilibrate.rs:182-209,244,287,323,376,386` quadratic `.iter().find()` scans; `scale/exact.rs:275,375` un-cancellable loops; `milp-core/src/check.rs:354-374` global LCM explosion.
  - `milp-format/src/mps/lexer.rs:11-94` unseeded FNV-1a open-addressing map; `sol.rs:440,489` rejects unquoted JSON numbers; `mps/reader.rs` duplicated free→fixed fallback.
- **Primitive duplication across crates:** 13+ GCDs, 6 LCMs, 13 `floor_div`/`ceil_div`, 8 FNV-1a hashers, 5+ `SplitMix64`s, 7 bitsets/bitqueues, 3 timeout watchdogs, 3 exact solution checkers, 2 VIPR verifiers, 4 rational-to-`i64` row scalers, 2,750-LOC `fuzz/src/{harness,oracle}.rs` vs `crates/milp/tests/support/{generator,oracle}.rs`.
- **Top monoliths & god structs to decompose:** `session/tests.rs` (8,160), `heur/walk_sat.rs` (6,553), `tests/presolve.rs` (5,626), `presolve/clique.rs` (5,426), `heur/submip.rs` (5,117), `search/root.rs` (4,809; 1,929-LOC `run_root_stage`), `branch/select.rs` (4,799), `branch/worker.rs` (4,055), `kernel/propagation.rs` (4,050), `search/node_tasks.rs` (3,598), `heur/lock_fixing.rs` (3,392), `search/restart.rs` (3,354), `presolve/cover.rs` (3,314), `search/par_root.rs` (3,274), `search/levels.rs` (3,133; 900-LOC `solve_all_levels_with_overrides`), `heur/suite.rs` (2,983), `heur/neighborhood.rs` (2,895), `cuts/scheduler.rs` (2,836), `search/coordinator.rs` (2,810), `milp-exact/src/dixon.rs` (2,188), `milp-simplex/src/primal.rs` (1,026, 27 flat fields), `sifting.rs` (1,017, 14 flat fields).
- **Estimated net reduction across Stages 0–5:** ~25,000–35,000 LOC removed.

---

## 7. Sequenced Stage 0 → Stage 5 Execution Checklist (`arch/v2`)

### Stage 0 — Foundation, Agent Harness, `milp-testkit` & Quick Fixes *(Zero Solver Risk)*
- [x] Cut branch `arch/v2` from `main` (after active session finishes); move this file to `docs/refactor-plan.md` as Commit 0.
- [x] Write clean-room `ARCHITECTURE.md` (Option A-Full DAG, 4 data layers, 5 traits, 3-layer config, Rust idioms, TLA+ invariants, 4-tier testing pyramid, academic citations).
- [x] Rewrite root `AGENTS.md` (~60–80 lines, progressive disclosure) + nested `AGENTS.md` for `milp-simplex`, `bench` (`milp-cert/AGENTS.md` deferred to Stage 2 when `milp-cert` is extracted).
- [x] Consolidate `.agents/skills/` from 9 → 6 (`architecture`, `extend-solver`, `verify`, `bench`, `triage`, `release`).
- [x] Reset `CHANGELOG.md` keeping `## [Unreleased]` header (user-facing capabilities only).
- [x] Update `scripts/check_imports.py` (drop module-only workspace import ban; auto-discover crates from `Cargo.toml`); update `scripts/ci.sh` (drop `--document-private-items`, simplify 13-pass doc loop, allow `docs/`); fix `flake.nix:136`.
- [x] Add `scripts/check_arch.py` + `scripts/arch-ratchet.toml` (baseline counts from current tree) wired into `ci.sh --fast`; enable Clippy upgrades (`let_underscore_must_use`, `large_enum_variant`, `cognitive_complexity`, `too_many_lines` ratcheted).
- [x] Create dev-only `milp-testkit` merging `fuzz/src/{harness,oracle}.rs` and `crates/milp/tests/support/{generator,oracle}.rs` (-2,750 LOC), one `SplitMix64`, `test_model!`, `contract_suite!`, and shared `proptest` config helper (`failure_persistence: None` locally, env-opt-in in `stress.yml`).
- [x] Promote all 5 existing `proptest-regressions/` counterexamples to explicit named tests; delete `proptest-regressions/` files; remove hardcoded `with_cases(32/64)` & `RngSeed::Fixed` overrides; fix `crates/milp-simplex/tests/compile_fail.rs` (`tests/minting` → `tests/ui`, unpin `1.97.1`).
- [x] Consolidate `crates/milp/tests/` from 18 binaries (compiling `support.rs` 14×) into 1 integration binary + 1 `trybuild` compile-fail binary.
- [x] Commit fetch-free `canary` baseline TSV (`multilevel` + synthetic models) with `--phases-out` diffing.
- [x] **Gate 0:** `./scripts/ci.sh`, `python3 scripts/check_arch.py`, `./scripts/tla.sh` (Stage 0 verified and approved in 3 commits on `arch/v2`).

### Stage 1 — `milp-lp`, Lower-Crate P0 Fixes & 3-Layer `milp::options` *(Parity Gate: Netlib 109)*
- [x] **Cleanup (Stage 1A):** Drop `microbench/` and `criterion`, scrub internal planning jargon from permanent files, add jargon guard to `scripts/check_clean_room.py`, rename this file to `docs/refactor-plan.md`.
- [x] **P0-11 & P0-12 (`milp-exact`, `milp-core`):** Thread `cancel: Option<&AtomicBool>` into `dixon::solve_*` + `modular::Factor::build`; add `solve_pair_i64_scaled_with`; fix `Rational::lcm` sign bug, `Rational::scaled` panic, `Dyadic::scaled_to`, `check.rs:489-493` panic fallback, global LCM blowup in `check.rs:354-374`, and `scale/equilibrate.rs` quadratic scans / un-cancellable `scale/exact.rs` loops. *(Note: `solve_rational_equations_scaled` has no current callers and has no `_with` abort variant yet.)*
- [x] Consolidate shared primitives into `milp-core` (`index::Vec::get_checked`, `util::{floor_div_i128, ceil_div_i128, f64_to_u64_clamped, f64_to_i64_clamped, fnv1a_64, TimeoutWatchdog}`, GCD/LCM reuse in `milp-core` & `milp-simplex`). *(Remaining duplicate call sites across `milp-mip` migrate in Stages 2–3.)*
- [x] **P0-10 (`milp-format`):** Split `mps`+`flate2` vs `vipr` features; add bounded `Vec::with_capacity` + strict rational grammar + mid-file `%` comments in `vipr/checker.rs`; cap `GzDecoder` in MPS & SOL readers; add `LabelledProblem::into_parts()` and verify `relax_integrality`/`negate_objective`; fix `mps/reader.rs` fallback dedup & `sol.rs` unquoted JSON numbers. *(Killing triple-parse in `bench`/`milp-cli` finishes in Stage 1B alongside `milp-lp`.)*
- [x] **`milp-simplex` cleanup:** Decompose `Primal` (27 flat fields) and `Sifting` (14 fields) into borrow-cadence sub-structs; fix `factor/route.rs` `#[cfg(test)]` scaffolding; extract inline tests into nested `*/tests.rs` (`scale/tests.rs`, `state/crash/tests.rs`, `sparse/scattered/tests.rs`, `bound/vertex/tests.rs`); simplify `pub(in crate::...)` to `pub(super)` in new submodules; tighten invariant-masking `unwrap_or_default()`.
- [x] **`bench` P0-13 & phase header fix:** Remove dead `let _ = scale_mode;` (`bench/src/netlib.rs:61`), honor `OBJNAME`/`infinity()` in `bench/src/checker/mps.rs`, check all objective levels and reject OOB indicators in `bench/src/checker.rs`, rename duplicate `node_lp_raw` header column to `relax_lp_raw`, and regenerate `bench/baselines/canary{,-phases}.tsv`. *(Full `--scale none` LP wiring completes in Stage 1B with `milp-lp`.)*
- [x] **Create `milp-lp` (Stage 1B):** `milp-lp` crate added with `ExactLpRelaxation`, `ExactLpSession`, `scale`, `dyadic`, `verify`, `reconstruct`, `polish`, `presolve`, `recession`, `estimated_kappa`, and `milp-simplex` `set_scaling`/`set_perturbation_seed`; `milp::lp`, `milp::exact::scale`, `bench` Netlib `--scale`, `milp-mip::lp_bridge::{row_scale,verify,session_exact,completion_working}`, and `milp-mip::search::{pure_lp,recession}` delegated to `milp-lp`; `lp_bridge` tests nested; CI boundaries, release order, `flake.nix`, and `check_arch.py` wired with live `ExactLpRelaxation` dispatch check. *(Remaining unification of `lp_bridge::session` and `milp-lp::session::trail` rescaling snapshot path carries forward into Stage 2/3.)*
- [x] **Facade fixes (Stage 1B):** Redesigned `milp::options` to Layer-1 ADT (`emphasis`, composable `limits`, unified `execution`, `certification: Option<Certification>`, `level_overrides` with `Option<UnsettledPolicy>`); split `options/{derive,limits,tests}.rs` and dropped `options.rs` from `arch-ratchet.toml`; honored `Presolve::Off` on pure LP; deleted `LoadedMps::trivial_infeasible` 4-model hack; skipped `WatchdogGuard` thread when `time_limit.is_none()` and `<= 1` cancel token; lazy `RawModel`; gated `BigRational` consistently under `num-rational-interop`; added `--proof-memory-mib` and removed MPS text round-trips in `bench`/`milp-cli`. *(Duplicate exact checkers & VIPR verifiers consolidation carries forward into Stage 2/3.)*
- [x] **Gate 1:** Stage 1B-2 verified and approved across `milp`, `milp-cli`, `bench`, `fuzz`, and `arch-ratchet.toml`.

### Stage 2 — `milp-model` & Option A-Full Crate Split *(Zero Algorithmic Changes)*
- [x] Resolve the 4 Option A-Full prerequisites inside `milp-mip` before moving files: lowered `Cut`+`CutProof`/`RowPremise`/`ColumnPremise`, `PseudocostView`, `SearchRegime`, `CertificationPolicy`, `MemoryLedger`, `Space` branding, and `TrailScope` into `kernel`; severed `kernel <-> search`, `cert <-> cuts`, `heur <-> branch`, `heur <-> presolve`, and `heur <-> search` cycles; evicted VIPR cut/sym unit tests, submip presolve tests, and `lp_bridge` presolve unit tests to integration locations; tightened `scripts/arch-ratchet.toml`. *(`EngineProfile` consolidation remains paired with `milp-model` / Stage 3f.)*
- [x] Create `milp-model`: extracted shared MIP data layer (`CompiledModel`, `StructuralIndex`, boundary-branded space keys, `TrailScope`, `Propagation`, `ConflictStore`, `SolutionPool`, `MemoryLedger`, `lp_bridge`). *(`RowActivityStore` consolidation replacing `heur::row_eval::IncrementalRows` + `WalkRows` and `EngineProfile` consolidation carry forward into Stage 3.)*
- [x] Extract the 5 parallel leaf crates (`milp-presolve`, `milp-cuts`, `milp-sym`, `milp-heur`, `milp-cert`) and `milp-search`; remove `milp-mip` from workspace; update `scripts/ci.sh`, `scripts/check_arch.py`, `scripts/arch-ratchet.toml`, `.github/workflows/ci.yml`, `.github/workflows/release.yml` (13-crate sequential publish order), `flake.nix`, `ARCHITECTURE.md`, and `.agents/skills/release/SKILL.md` (`deny.toml` already clear of `milp-search`).
- [x] **Gate 2:** Full `./scripts/ci.sh` + `python3 scripts/check_arch.py` (acyclic 13-crate DAG green) + `./scripts/tla.sh` + `canary` & Netlib exact/work parity.

### Stage 3 — Real Trait Registries, Unified ROI Managers, `contract_suite!` & P0 Leaf Fixes *(One Commit Per Manager)*
- [x] **Stage 3A — Leaf-Crate Foundation (6 commits on `arch/v2`):**
  - `milp-model`: `EnumTable`/`EnumIndex`, `AblationOverrides` (deterministic per-mille effort scaling), and cross-subsystem pool threshold invariant (`oversize_pool_trigger < pool_capacity`).
  - `milp-sym`: fixed lex vs orbitope conflict (`P0-2`), per-depth stabilizer orbit corruption (`P0-3`), silent `i64` overflow drops (`P0-4`), and support-indexed verification with unit tests. *(`sibling_explored` wiring at `branch/explain.rs:1281` (`P0-1`) carries forward into Stage 3B.)*
  - `milp-presolve`: real `PresolveRule` trait + `EnumTable`-backed registry (`builtins.rs`) honoring `AblationOverrides`, avoided cloning `row_inc` `Vec`s per dirty col, and added `tests/rule_contracts.rs`. *(Continuous ROI `PresolvePacer` crediting implications carries forward into Stage 3B.)*
  - `milp-cuts`: real `CutSeparator` + `CutSink` + `CutPassBudget` trait registry (`separator.rs`), decomposed `round/prep.rs`, fixed `tail_off_rel_ppm` clamp, and added `tests/separator_contracts.rs`. *(Search-side `ProofDag::record_cut` wiring, `search/epoch.rs` `TreeFamilyTracker`, and `CutLoop` pool-in-pass integration carry forward into Stage 3B.)*
  - `milp-heur`: live `PrimalHeuristic` dispatch (`suite_dispatch.rs`), fixed `walk_sat` div-overflow fallback, evicted `#[cfg(test)]` hooks (`cfg_test_prod_hooks` `214 -> 191`), and added `tests/heuristic_contracts.rs`. *(Unified ROI `HeurManager` replacing `BeforeLpGate` clip weights, `par_root` steering consts, and Stage-4 `4 * w_ref` formula carries forward into Stage 3B.)*
  - `milp-cert`: fixed VIPR disjunction/merge/premise soundness (`P0-9`), bounded deterministic `live_bytes` memory accounting, removed dead `CertContext`/`CutoffUsage`, added `src/cert/tests.rs` (clearing `cert` from `[untested_subsystems]` in `scripts/arch-ratchet.toml`). *(Search-side multi-level VIPR retention, `branch/learn` validity leaks (`P0-5`), and live `proof_memory` enforcement carry forward into Stage 3B/3e.)*
- [x] **Stage 3B — Search Soundness, VIPR Retention, JSON Ablation & Live Trait Checks (3 commits on `arch/v2`):**
  - `milp-search` (+ `milp-cuts` `TreeFamilyTracker::merge_from`, `milp-model` `AblationOverrides::new` & `CertificationPolicy::allow_uncertified_fast_path`): fixed orbital `sibling_explored` tracking (`P0-1`), nogood validity guards (`P0-5`, `branch/validity_guard.rs`), multi-level VIPR retention & `BudgetCapped` status combination (`search/vipr_bridge.rs`), checked `holds::rational_to_core_value`, persistent `TreeFamilyTracker` merging across workers (`search/epoch.rs`), and `tests/ablation_soundness.rs`.
  - `bench` + `milp`: wired JSON `AblationOverrides` into `milp-bench --settings` and `#[doc(hidden)] BuiltModel::solve_with_ablation` without widening public `milp::Options`, plus multi-level VIPR proof translation in `crates/milp/src/outcome/translate.rs`.
  - `scripts/check_arch.py` + `scripts/arch-ratchet.toml`: enforced live trait dispatch across all core traits (`ExactLpRelaxation`, `PresolveRule`, `CutSeparator`, `CutSink`, `PrimalHeuristic`) and tightened file LOC ratchets.
- [ ] **Commit 3a (remainder) — `milp-presolve`:** Continuous ROI `PresolvePacer` (crediting implications).
- [ ] **Commit 3b (remainder) — `milp-cuts`:** Shared `(cuts, nnz)` `CutLoop` + pool-in-pass separation + wire `ProofDag::record_cut`.
- [x] **Commit 3c (remainder) — `milp-sym` (`P0-1`):** Fix `sibling_explored` wiring (`branch/explain.rs`, `branch/trail.rs`, `search/epoch.rs`, `search/node_tasks.rs`).
- [ ] **Commit 3d (remainder) — `milp-heur`:** Unified prefix-safe continuous ROI `HeurManager` replacing `BeforeLpGate` clip weights, `par_root` 13 steering consts, and Stage-4 `4 * w_ref` formula.
- [ ] **Commit 3e (remainder) — `milp-cert` (`P0-9`):** Live `proof_memory` enforcement via `MemoryLedger`, bounded `linear::solve_rational` + cached `CompiledModel`/`LoweredModel` in `cert/leaf.rs`. *(Multi-level VIPR retention, `BudgetCapped` propagation, and `branch/learn` nogood validity guards (`P0-5`) completed in Stage 3B.)*
- [ ] **Commit 3f — Layer 2/3 Policy & `#[cfg(test)]` Eviction:** Collapse `EngineProfile` (~25–30 continuous controls); evict remaining 191 `#[cfg(test)]` hooks/fields from prod structs; replace silent `let _ =`/`.ok()`/`unwrap_or_default()` (P0-14) with loud `Err(InvariantError)`. *(JSON `AblationOverrides` wiring into `milp-bench --settings` completed in Stage 3B.)*
- [ ] **Gate 3 (after each Stage 3B/3f commit):** `contract_suite!` + `check_arch.py` + paired `milp-bench diff --gate-dev` (`--permutations >= 3`) and MIPLIB panel sweep (`dev-core`/`cut-dev`/`feas-dev`/`near-opt`).

### Stage 4 — Re-Entrant Search Engine, Typed `SearchHook`s & `lex/` Fixes
- [ ] Encapsulate `CoordinatorState`/`WorkerState`/`RootResumePoint` via borrow-cadence sub-structs + split-borrow capability views + typed `SearchHook` contexts (`RelaxationCtx`, `CandidateCtx`, `BranchingCtx`, `ProgressCtx`); wire `BranchRule` and `Frontier` (simplify 7 B-trees; replace `BTreeMap` in `PseudocostTable`/`SteeringTable`/`GlobalFixingTable` with dense `index::Vec`; stop full table cloning per epoch). *(Dense `Vec` backing for `PseudocostTable`, `SteeringTable`, and `GlobalFixingTable` completed; borrow-cadence sub-structs and `Frontier` B-tree simplification remain.)*
- [ ] Implement strictly sequential inline (`workers = 1`, `submip_depth == 0`, `ProofDag`-isolated) `SubSolveRunner` supporting all 6 sub-MIP requirements (`override_objective`, `extra_cols`, `FeasibilityFirst`, `StopOnFirst`, `WarmBasisHint`, `SubMipReach` + `presolve_infeasible`); **delete `heur/submip.rs`'s duplicate B&B solver (~3,500 LOC)**. *(Sequential `SubSolveRunner` trait and `SearchSubSolveRunner` wired with `submip_depth == 0` guard, inline execution, and proof isolation, and `heur/submip.rs`'s duplicate B&B fallback loop deleted; projected warm-basis adapter remains.)*
- [ ] **P0-6, P0-7, P0-8 (`milp-search::lex`, `restart`):** Fix `LexWorkingClone` dropped-hold clause filter & pool-capacity zeroing; delete dead `LexLevelCoordinator`; fix `tie_passes.rs` math, fractional vars, `rescale()`, status, and work accounting; fix `holds.rs:423-441` `rational_to_core_value`; fix `restart.rs:1011-1095` `rebuild_slots`, `Unbounded` ray, and non-root lineage; stop cloning `LexWorkingClone` per slice. *(P0-6 dropped-hold clause retention and pool-capacity preservation, P0-7 exact tie-pass optimization/rescale/status/work accounting, `rational_to_core_value` overflow check, and P0-8 `rebuild_slots`/`Unbounded` ray/lineage remapping completed; dead `LexLevelCoordinator` removal and slice-clone elimination remain.)*
- [ ] Consolidate `CertificationPolicy` (replacing 45+ scattered `is_vipr` checks).
- [ ] **Gate 4:** `./scripts/ci.sh` + `./scripts/tla.sh` + determinism/prefix tests + VIPR certification suite + paired MIPLIB & `multilevel` sweep.

### Stage 5 — Monolith Decomposition, Final Ratchets & Merge
- [ ] Decompose remaining `> 700` prod LOC files (`cover.rs`, `propagation.rs`, `root.rs` remainder, `select.rs`, `worker.rs`, `node_tasks.rs`, `restart.rs`, `levels.rs`, `dixon.rs`, `session/tests.rs`) into cohesive 200–500 LOC modules. *(Completed: `policy.rs`, `pump_lp.rs`, `walk_sat.rs`, and `clique.rs` decomposed below 700 prod LOC; `root.rs` reduced from `3306` to `2124` prod LOC; `milp-simplex/src/sifting/tests.rs` added; redundant `milp-simplex` `#[cfg(test)]` hooks removed; `dive.rs`/`pump.rs`/`submip.rs` undo/resume error handling tightened.)*
- [ ] Tighten `scripts/arch-ratchet.toml` to final strict ceilings (`0` `#[cfg(test)]` prod fields, `0` cycles, `0` bypassed traits, `0` dead knobs, `<= 700` prod LOC/file, `<= 12` fields/struct). *(Tightened so far: `cfg_test_prod_hooks = 180` (from `191`), `max_prod_lines = 123` (from `127`, dropping `policy.rs`, `pump_lp.rs`, `walk_sat.rs`, `clique.rs`, and lowering `dive.rs`, `root.rs`, `factor.rs`, `state.rs`), `max_struct_fields = 40`, `untested_subsystems = 0` (cleared `crates/milp-simplex/src/sifting`).)*
- [x] Add multi-seed permutation-variance & ablation-soundness tests to nightly `stress.yml`. *(Added `crates/milp/tests/integration/stability.rs`, wired into `crates/milp/tests/integration.rs`, scaling with `PROPTEST_CASES` under `.github/workflows/stress.yml`.)*
- [ ] **Final Gate 5:** Full `./scripts/ci.sh --with-tla`, full Netlib 109 + full MIPLIB 185 + `multilevel` 22 paired regression gates (`wrong = 0`, `error = 0`), remove temporary `docs/refactor-plan.md` (or move key ADRs to `docs/adr/`), rebase/fast-forward `arch/v2` onto `main`. *(Stage 5 changes verified and committed on `arch/v2`; `docs/refactor-plan.md` retained for review before merge.)*
