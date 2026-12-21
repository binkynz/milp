# milp-cuts

Internal workspace crate of `milp`; depend on `milp` directly.

Exact cutting-plane separation, generation-stamped cut pool synchronization, and deterministic
cut scheduling for mixed-integer linear programming. Covers nine canonical families: `knapsack`,
`mir`, `clique`, `zerohalf`, `flow`, `strong_cg`, `gomory`, `implied`, and `cglp`. Every emitted
cut uses exact `i128` arithmetic and carries VIPR-ready derivation metadata, metered via
`milp_core::clock::DetClock`.

## Key Modules & Types

- **`separator`:** `CutSeparator`, `CutSink`, `CutPhase`, `CutPassBudget`, `SeparatorView`,
  `SeparatorOutcome`, `CutError`.
- **`pool`:** `CutPool`, `PoolEntry`, `PoolEntryState`, `StampedRowRef`, `WorkerCutRecord`,
  `WorkerSyncDelta`.
- **`control`:** `CutLoopController`, `CutSchedulerState`.
- **`control::round`:** `CutRound`, `CutRoundInput`, `CutRoundOutcome`, `TableauInput` (also
  re-exported at the crate root).
- **`control::tree_policy`:** `TreeCutPolicy`, `TreeFamilyTracker` (also re-exported at the crate
  root).
- **`env`, `exact`, `settings`, `vub`:** separation environments and base inequalities, exact
  rounding helpers, `CutSettings`, and variable upper/lower bound (VUB/VLB) indexing.
- **Re-exported tableau types:** `TableauRowMapping`, `TableauRowOrigin`, `TableauVar`.

## Features

- `default = []`
- `serde`: enables `milp-model/serde` for serializable ablation and settings support.

## Usage

Consumed internally by `milp-search` (and exposed indirectly through `milp`). Run the crate's
tests with:

```sh
cargo test -p milp-cuts
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
