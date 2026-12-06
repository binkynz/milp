# milp-mip

Exact, deterministic mixed-integer linear programming search kernel, configuration, work
telemetry, continuous-completion candidate verification, and unified primal heuristics built over
`milp-core`, `milp-lp`, `milp-presolve`, and `milp-cuts`.

## Architecture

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

## Example

```rust
use milp_mip::config;

let cfg = config::EngineConfig::default();
assert_eq!(cfg.seed(), 0);
```
