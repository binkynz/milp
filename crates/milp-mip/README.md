# milp-mip

Exact, deterministic mixed-integer linear programming engine: single-level epoch coordinator,
lean lexicographic multi-level orchestrator, unified node execution, pure-policy scheduler,
primal heuristic suite, search metrics, configuration, and optional single-worker and parallel
iterative VIPR 1.0 proof assembly built over `milp-core`, `milp-lp`, `milp-presolve`, and
`milp-cuts`.

## Architecture

- `solve` (`solve/{holds, root, barrier, pure_lp, tie_passes}`): Outer lexicographic orchestrator
  (`LexOrchestrator`), single-level coordinator (`EpochCoordinator`), `Exact`/`Relative`/`Drop`
  holds over `Sum` and `Max` components (`holds`), root LP, cuts, and near-zero-gap exact dual
  basis polishing (`root`, `NodeLp::exact_dual_polish`), epoch barrier execution and worker slot
  management (`barrier`), direct pure-LP dispatch (`pure_lp`), and optimal-face collapse with exact
  superincreasing trailing tie-breaking passes (`tie_passes`).
- `schedule` (`schedule/{heuristics, restart}`): First-class pure-policy MIP scheduler reading
  `&SharedState` and `&SearchMetrics` to produce a data-only `EpochPlan`, plus `ClockFrame`-metered
  and ROI-paced heuristic selection (`heuristics` with `ExecutionStage::{Root, Tree}` isolation and
  gated `DualBoundImproved` resets) and fixed-coordinate restart policy (`restart` preserving
  symmetry-support columns).
- `node` (`node/{store, state, branch, conflict, candidate}`): Unified node execution
  (`run_node_step`), memory-aware frontier with global lower-bound conservation (`store`),
  three-tier parallel search state with `CutPool` overlay delta merging and
  `CutScheduler::sync_from_coordinator` (`state`), reliability/strong branching with cross-node
  zero-gain backoff (`branch`, `StrongBranchBackoffConfig`), taint-guarded 1-UIP/Farkas conflict
  analysis (`conflict`), work-capped symmetry propagation with `SymmetryScratch`, and exact
  completion-verified candidate evaluation with near-zero-gap dual polishing (`candidate`, `eval`).
- `primal` (`primal/{rounding, jump, dive, pump, submip}`): LP-free rounding and shift-propagate
  repair (`rounding`), feasibility/cutoff jump and breakout (`jump`), 5-strategy LP-guided diving
  and root sprint (`dive`), adaptive projection/completion feasibility pump (`pump`), and chunked
  inline neighborhood sub-MIPs (`submip`).
- `metrics`: Deterministic per-phase and per-worker work accounting (`WorkClock`, `SearchMetrics`,
  and `MetricsDelta` split into `work`, `tree`, `cuts`, and `bounds` records).
- `config` (`config/types`): Validated solver configuration (`EngineConfig`) with checked domain
  newtypes and explicit policies (`SymmetryConfig`, `StrongBranchBackoffConfig`, `HeurRoiConfig`,
  `CutScheduleConfig` with shallow depth slice bypass, `CutFamilyBoost`, `ParallelThreshold`,
  `DiveBatchPolicy`).
- `vipr` (`vipr/{dag, stitch, emit}`, feature `"vipr"`): Single-worker and parallel (`workers = N`)
  iterative VIPR 1.0 proof recorder (`ViprRecorder`), worker-local `WorkerProofFragment`s with
  canonical `WorkerId`-ordered epoch-barrier stitching (`stitch`), and stack-safe iterative byte
  emission (`emit`) with gridded `CutoffRef` discharge.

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
