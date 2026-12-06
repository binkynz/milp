# milp-mip

Exact, deterministic mixed-integer linear programming executive, lexicographic multi-level
orchestrator, branch-and-cut search kernel, configuration, work telemetry, continuous-completion
candidate verification, unified primal heuristics, and optional single-worker and parallel iterative
VIPR 1.0 proof emission built over `milp-core`, `milp-lp`, `milp-presolve`, and `milp-cuts`.

## Architecture

- `executive`: Epoch-synchronized single-level branch-and-cut coordinator (`EpochCoordinator`),
  pure-LP direct dispatch, inline fast-path, caller-owned `milp_core::exec::ThreadPool` and
  `Dedicated` parallel execution, post-root parallel heuristics, intra-epoch chunking with global
  lower-bound conservation, shallow parallel strong branching, cutting-plane barrier merging,
  distributed `TreeMemoryLimit` halting, and fixed-coordinate restart re-presolve.
- `lex`: Outer lexicographic multi-level orchestrator (`LexOrchestrator`) managing `Exact`,
  `Relative`, and `Drop` holds across `Sum` and `Max` components, opaque basis/crossover
  warm-start handoff, `Validity` filtering, and exact twin infeasibility/unboundedness
  verification.
- `vipr` (feature `"vipr"`): Single-worker and parallel (`workers = N`) iterative VIPR 1.0 proof
  recorder (`ViprRecorder`), worker-local `WorkerProofFragment`s with canonical `WorkerId`-ordered
  epoch-barrier stitching, and stack-safe explicit-workstack byte emission with strict
  prerequisite validation and gridded `CutoffRef` discharge.
- `config`: Validated solver configuration (`EngineConfig`) covering presolve, cutting planes,
  reliability and strong branching, LP-guided diving, adaptive heuristics, restarts, deterministic
  tree memory limits, work pricing weights, execution policy, and exact certification mode.
- `telemetry`: Deterministic per-phase and per-worker work accounting (`WorkClock` split between
  node LP and heuristic LP ticks), exact dual/primal bounds, PPM optimality gaps, and canonical
  `WorkerId`-ordered barrier delta merging.
- `candidate`: Unified exact candidate evaluator (`CandidateEvaluator`) supporting single-level and
  multi-level lexicographic holds via presolve postsolve uncrushing, `milp-lp` continuous
  completion, `LazyFamily` capability-aware checking/completion, and `check_problem` verification.
- `search`: Three-tier parallel-ready search state (`LevelContext`, `SharedState`, `WorkerState`),
  memory-aware node store with global lower-bound conservation across frontier and paused tasks,
  1-UIP conflict analysis with watched-literal propagation, and hybrid reliability/strong branching.
- `heur`: Single unified `HeuristicManager` metered via `ClockFrame`, LP-free repair and walk
  heuristics (`Rounding`, `ShiftPropagate`, `FeasibilityJump`, `CutoffJump`, `Breakout`),
  5-strategy LP-guided diving with multi-armed bandit selection, `RootSprint`, `FeasibilityPump`,
  and chunked inline `SubMipRunner` neighborhoods (`Rins`, `Rens`, `LocalBranching`, `Proximity`).

## Examples

### Single-Level Solve

```rust
use std::sync::Arc;

use milp_core::model::{builder, column, level, row};
use milp_core::domain;
use milp_exact::number;
use milp_mip::{config, executive};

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
let outcome = executive::solve(problem, &cfg)?;

assert_eq!(outcome.verdict, executive::LevelVerdict::Optimal);
assert_eq!(outcome.level_values, vec![number::Rational::from(6_i64)]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Multi-Level Lexicographic Solve

```rust
use std::sync::Arc;

use milp_core::model::{builder, column, level, row};
use milp_core::domain;
use milp_exact::number;
use milp_mip::{config, executive, lex};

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
let outcome = lex::LexOrchestrator::new().solve(problem, &cfg, &lex::SolveOptions::new())?;

assert_eq!(outcome.verdict, executive::LevelVerdict::Optimal);
assert_eq!(
    outcome.level_values,
    vec![number::Rational::from(3_i64), number::Rational::from(0_i64)]
);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Runnable Example

```sh
cargo run -p milp-mip --all-features --example executive
```
