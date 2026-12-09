# milp-mip

Exact, deterministic mixed-integer linear programming engine: single-level epoch coordinator,
lean lexicographic multi-level orchestrator, unified node execution, pure-policy scheduler,
primal heuristic suite, search metrics, configuration, and optional single-worker and parallel
iterative VIPR 1.0 proof assembly built over `milp-core`, `milp-lp`, `milp-presolve`, and
`milp-cuts`.

## Architecture

- `solve` (`solve/{holds, holds_apply, levels, level_state, root, root_cuts, root_heuristics, root_tasks, walk_tasks, barrier, commit, coordinator, epoch_exec, node_tasks, pure_lp, tie_passes, tree_heur}`):
  Outer lexicographic orchestrator (`LexOrchestrator`) with component-decomposed multi-level
  execution (`milp_presolve::component::decompose` + exact trivial block solver), fail-closed
  parent incumbent reassembly preserving solved component incumbents on cancellation (`levels`),
  and single-level coordinator (`EpochCoordinator`); `Exact`/`Relative`/`Drop` holds over `Sum` and
  `Max` components with held-row elision and GCD-reduced fractional hold scaling (`holds`,
  `holds_apply`); `Postsolve`-aware optimal-face fixings (`optimal_face_fixings`); concurrent root LP
  racing & pre-frontier heuristic fanout (`root`, `root_tasks`: sequential Phase A up to `65_536`
  raw ticks, then concurrent barrier epochs pairing primary Worker 0, an auxiliary strategy LP
  clone on Worker 1 past `16_777_216` raw LP ticks, and bounded `ConcurrentRootTask` heuristics
  with canonical `WorkerId` pre-frontier commits via `commit_pre_frontier_outputs`), root cuts,
  root `Cutoff` basis/primal retention, root-cut fractional lazy separation (`root_cuts`), pre-LP
  constructive heuristics (`root_heuristics`, `is_large_mip`-gated with `PRE_LP_WIDE_GAP_PPM =
  200_000` post-LP exemption and `is_sparse_wide_mip` fast capping), post-`Breakout` `SetCover`
  root-walk fallback (`walk_tasks`), and near-zero-gap exact dual basis polishing (`root`,
  `NodeLp::exact_dual_polish`); epoch-indexed delta synchronization (`CutRevDelta`,
  `ClauseRevDelta`, `EpochDeltaSync` with compacted `global_fixings` and worker-local
  `WorkerCutSync` / `WorkerClauseSync`), bounded pre-incumbent parallel local subtree batching
  (`MAX_LOCAL_NODES_PRE_INC = 5` when `frontier_width >= effective_workers`, vs `12`
  post-incumbent), zigzag strong-branching probe lane balancing (`commit`), and single-heuristic-slot
  epoch gating (`coordinator`); direct pure-LP dispatch (`pure_lp`); and optimal-face collapse with
  exact superincreasing trailing tie-breaking passes (`tie_passes`).
- `schedule` (`schedule/{epoch, heuristics, restart}`): First-class pure-policy MIP scheduler reading
  `&SharedState` and `&SearchMetrics` to produce a data-only `EpochPlan`, plus `ClockFrame`-metered
  and proportional work-anchored (`reference_work_anchor`) heuristic selection (`heuristics` with
  `earned_allowance` / `2x` failure amortization, `ExecutionStage::{Root, Tree}` isolation,
  gated `DualBoundImproved` resets, and `DiveBanditLedger` unlocking extended `BasisRoom`/`Conflict`/
  `Pseudocost` dives after 8 unsuccessful core dive calls), widened adaptive cut-family selection
  (`CutFamilyBoost::Adaptive` at root, including `Implied` whenever `gub_links` is non-empty and
  medium-regime `StrongCg`), and fixed-coordinate restart policy (`restart`) preserving
  symmetry-support columns.
- `node` (`node/{store, state, branch, branch_select, conflict, trail, explain, learn, probe, pseudocost, candidate, candidate_lazy, eval, reduced_costs, spawn, worker}`):
  Unified node execution (`run_node_step`) with `BoundEvaluationPolicy::Direct` on intermediate
  cut/settle re-solves, memory-aware frontier with global lower-bound conservation (`store`),
  three-tier parallel search state with `CutPool` overlay delta merging and
  `CutScheduler::sync_from_coordinator` (`state`), reliability/strong branching with cross-node
  zero-gain backoff (`branch`, `StrongBranchBackoffConfig`), `O(1)` column-indexed `ColumnTrailMeta`
  / `SideTrailMeta` bound trail with per-side symmetry taint tracking (`trail`), flat CSR
  literal-arena `ConflictClauseStore` with separate per-column lower/upper watch lists,
  `Structure::{gub_links, cliques, implications}` propagation via `ActivityPropagator`,
  GUB/relaxed-contributor explanations, and `ConflictSwitches::objective_prop` exact `i128`
  objective-cutoff propagation (`conflict`, `explain`, `learn`, `spawn`, `worker`), work-capped
  symmetry propagation with `SymmetryScratch` and throttled chunk bound checks (`eval`), fractional
  lazy-constraint separation (`candidate_lazy`), and exact completion-verified candidate evaluation
  with `SafeReducedCostTable::exact_optimal_face_fixings` and near-zero-gap dual polishing
  (`candidate`, `reduced_costs`).
- `primal` (`primal/{dep_graph, rapid_clique, rounding, set_cover, shift, interval_sweep, lock_fixing, jump, jump_walk, dive, sprint, pump, pump_lp, submip, submip_build, neighborhood}`):
  LP-free binary implication DAG constructive search (`dep_graph`: `DepGraphSearch`), bounded MRV
  clique/set-partitioning DFS (`rapid_clique`: `RapidCliqueDfs`), lock-aware rounding (`rounding`),
  Balas–Carrera Lagrangian set-covering with `O(nnz log n)` 1-drop pruning (`set_cover`), 4-pass
  shift-and-propagate `-slack/coeff` breakpoint repair (`shift`), feasibility/cutoff jump and
  breakout with coupled-equality 2-opt swap repair (`jump`, `jump_walk`), 8-strategy LP-guided
  diving and root sprint (`dive` including `BasisRoom`, `Conflict`, and `Pseudocost`; `sprint`),
  constraint-propagated two-stage Feasibility Pump 2.0 (`pump`, `pump_lp`, with `ActivityPropagator`
  + `Structure` rounding, EMA distance boost, cycle-triggered mid-pump `FeasibilityJump` repair,
  and deterministic restarts), and chunked inline neighborhood sub-MIPs (`submip`, `submip_build`,
  `neighborhood`, maintaining a top-4 `SubMipIncumbent` solution pool for `Crossover` and `Dins`
  alongside `Rins`, `Rens`, `LocalBranching`, `Proximity`, and `Fixing` over mixed binary and
  general integer variables).
- `metrics`: Deterministic per-phase and per-worker work accounting (`WorkClock`, `SearchMetrics`,
  and `MetricsDelta` split into `work`, `tree`, `cuts`, and `bounds` records, exposing 11-phase raw
  and percentage telemetry via `all_phase_raw`, `all_phase_shares_pct`, and `phase_share_pct`).
- `config` (`config/{types, defaults, presets}`): Validated solver configuration (`EngineConfig`)
  with checked domain newtypes and explicit policies (`SymmetryConfig` defaulting to
  `enabled: On`, `detection_point: FirstBranch`, `orbitopal: On`, `orbital: On`,
  `SymmetryGateMode::AnyOf { min_nodes: 16, min_depth: 4 }`, and `SymmetryBackoffConfig`;
  `StrongBranchBackoffConfig`; `HeurPaceConfig` & `HeurRoiConfig`; `CutScheduleConfig` with shallow
  depth slice bypass; `CutFamilyBoost::Adaptive`; `ParallelThreshold`; `DiveBatchPolicy`).
- `vipr` (`vipr/{basis, dag, derive, emit, leaf, remap, stitch}`, feature `"vipr"`): Single-worker
  and parallel (`workers = N`) iterative VIPR 1.0 proof recorder (`ViprRecorder`), worker-local
  `WorkerProofFragment`s with canonical `WorkerId`-ordered epoch-barrier stitching (`stitch`),
  `ProofDag`/`WorkerProofFragment` `CachedLpBasis` caching (`BasisPartition`, `BasisSnapshot`,
  exact primals) and `LeafHint::{Basis, Duals, Farkas}` reuse solving `B^T y_N = c_B` via
  `milp_exact::dixon` (`derive::try_derive_dual_bound_from_basis_with`,
  `try_derive_dual_bound_from_duals_with`) with warm-started `LpBuilder` fallback (`leaf`), and
  stack-safe iterative byte emission (`emit`) with gridded `CutoffRef` discharge.

## Examples

### Single-Level Solve

```rust
use std::sync::Arc;

use milp_core::domain;
use milp_core::model::{builder, column, level, row};
use milp_exact::number;
use milp_mip::{config, solve};

let mut mb = builder::Builder::new();
let x = mb.column_domain(domain::Bounds::new(0, 5)?, column::Integrality::Integer)?;
let y = mb.column_domain(domain::Bounds::new(0, 5)?, column::Integrality::Integer)?;
mb.row_domain(
    vec![(x, 1), (y, 1)],
    domain::Range::AtLeast(3),
    row::Origin::Model(row::Tag::new(0)),
)?;
let obj = mb.objective(vec![(x, 2), (y, 5)])?;
mb.level(level::Level::new(
    obj,
    0,
    Some(1),
    level::Rule::Exact,
    None,
    level::Position::Last,
))?;

let problem = Arc::new(mb.build());
let cfg = config::EngineConfig::default();
let outcome = solve::solve(problem, &cfg)?;

assert_eq!(outcome.verdict(), solve::LevelVerdict::Optimal);
assert_eq!(
    outcome.levels.level_values,
    vec![number::Rational::from(6_i64)]
);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Multi-Level Lexicographic Solve

```rust
use std::sync::Arc;

use milp_core::domain;
use milp_core::model::{builder, column, level, row};
use milp_exact::number;
use milp_mip::{config, solve};

let mut mb = builder::Builder::new();
let x = mb.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Integer)?;
let y = mb.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Integer)?;
mb.row_domain(
    vec![(x, 1), (y, 1)],
    domain::Range::AtLeast(3),
    row::Origin::Model(row::Tag::new(0)),
)?;
let o0 = mb.objective(vec![(x, 1), (y, 1)])?;
let o1 = mb.objective(vec![(x, 1)])?;
mb.level(level::Level::new(
    o0,
    0,
    Some(1),
    level::Rule::Exact,
    None,
    level::Position::Earlier,
))?;
mb.level(level::Level::new(
    o1,
    0,
    Some(1),
    level::Rule::Exact,
    None,
    level::Position::Last,
))?;

let problem = Arc::new(mb.build());
let cfg = config::EngineConfig::default();
let outcome = solve::LexOrchestrator::new().solve(problem, &cfg, &solve::SolveOptions::new())?;

assert_eq!(outcome.verdict(), solve::LevelVerdict::Optimal);
assert_eq!(
    outcome.levels.level_values,
    vec![number::Rational::from(3_i64), number::Rational::from(0_i64)]
);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Runnable Example

```sh
cargo run -p milp-mip --all-features --example solve_levels
```
