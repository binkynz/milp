# milp-heur

Internal workspace crate of `milp`; depend on `milp` directly.

Deterministic primal heuristics, unified ROI scheduling, feasibility pump, diving, local-search
jump heuristics, and large-neighborhood search (LNS) sub-MIP interfaces governed by
`milp_model::policy::HeurPolicy` and metered via `milp_core::clock::DetClock`. Auxiliary sub-MIPs
delegate strictly through an injected `&mut dyn submip::SubSolveRunner`.

## Key Modules & Types

- **Crate root:** `PrimalHeuristic`, `RuleFamily` (25 rules including 8 diving arms and 7 LNS
  families), `CandidateSource`, `ExecutionStage`, `LnsClass`, `PrimalCandidate`, `HeurOutcome`,
  `HeurRunInput`, `HeurContext`, `HeurExecResult`, `HeurError`, `ROUNDING_MODES`.
- **`manager`:** `HeurManager`, `SkipReason` (prefix-safe `ClockView` ROI gating).
- **`scheduler`:** `HeurScheduler`, `SchedulerConfig`, `BudgetShareConfig`,
  `LiveDiveBudgetConfig`, `AdaptationConfig`, `SchedulerDelta`, `RuleAccount`,
  `PlannedTreeRule`.
- **`pool`:** `CandidatePool`, `PoolEntry` (ranked diverse verified incumbents).
- **`submip`:** `SubSolveRunner`, `SubSolveRequest`, `SubMipOutcome`, `SubMipReach`,
  `SubMipSearchMode`, `SubMipExtraRow`, `SubMipExtraInput`, `WarmBasisHint`.
- **`adapter`, `dive`, `polish`, `sub_presolve`, `suite`, `verify`:** heuristic
  engines, LP adaptation, sub-model presolve, suite dispatch, and exact verification gates.

## Features

- `default = []`
- `serde`: enables `milp-model/serde` for serializable ablation and settings support.

## Usage

Consumed internally by `milp-search` (and exposed indirectly through `milp`). Run the crate's
tests with:

```sh
cargo test -p milp-heur
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
