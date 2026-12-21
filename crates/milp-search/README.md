# milp-search

Internal workspace crate of `milp`; depend on `milp` directly.

Unified Node 0 through parallel branch-and-bound and lexicographic hold orchestration.
Coordinates pure-LP dispatch, pre-LP primal racing, parallel root tasks and cutting-plane loops,
barrier-synchronous worker epochs, deterministic restarts, optimal-face tie resolution,
persistent lexicographic working formulations, and parent-space level progress events across
`milp-presolve`, `milp-cuts`, `milp-sym`, `milp-heur`, `milp-lp`, `milp-model`, and optional
`milp-cert`.

## Key Public Types & Traits

- **Drivers & requests:** `SolveDriver`, `KernelSearchDriver`, `SearchRequest`.
- **Lexicographic levels:** `LevelCoordinator`, `LexLevelCoordinator`, `HoldState`,
  `LevelOutcome`.
- **Outcomes & observation:** `SearchObserver`, `NullObserver`, `SearchEvent`, `SolveOutcome`,
  `SolveStatus`, `SolveWitnesses`, `ViprStatus`, `DriverStage`, `RootTaskRole`,
  `EpochTaskKind`, `SearchError`, `BranchError`.
- **Sub-MIP dispatch:** `SearchSubSolveRunner` (sequential inline runner injected into
  `milp-heur`).
- **Incumbent telemetry:** `Discovery`, `IncumbentAttribution`, `IncumbentTrail`,
  `IncumbentRecord`.

## Features

- `default = []`
- `serde`: forwards `serde` to `milp-model`, `milp-presolve`, `milp-cuts`, `milp-sym`, and
  `milp-heur`.
- `vipr`: enables `dep:milp-cert` and `dep:milp-format` (with `vipr`) for certified proof
  emission.

## Example

```sh
cargo run -p milp-search --example solve_levels
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
