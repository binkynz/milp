# milp-presolve

Internal workspace crate of `milp`; depend on `milp` directly.

Exact, deterministic primal presolve coordinator and lossless postsolve replay over
`milp_core::problem::Problem`, with zero dependency on `milp-simplex`. Covers fixpoint cleaning,
six-phase native indicator handling, coefficient tightening, parallel row/column merging,
equality substitution, dual lock fixing, clique/GUB extraction, ranked probing and cardinality
covering refutation, implication SCC equivalence harvesting, connected-component decomposition,
and LP-free trivial block solving.

## Key Modules & Types

- **Crate root:** `Presolve` (`run`, `run_with_ablation`), `PresolveRule`,
  `PresolveRuleRegistry`, `CostClass`, `ReductionYield`, `RuleContext`, `RuleStatus`,
  `CliqueAnalysis`.
- **`postsolve`:** `Postsolve`, `PostsolveMap`, `ForwardMap`, `PostsolveError`, `Fate`, `RowFate`,
  `RunSplit`.
- **`replay`:** `ReplayReport`, `ReplayError`, and exact presolve replay verification.
- **`record`:** reduction counts, contradictions, outcomes, and reduced-problem metadata.
- **`component`:** connected-component decomposition over active columns and rows.

Working state (`working`), emission (`emit`), and internal reduction passes (`aggregate`,
`clean`, `indicator`, `probing`, `reduce`) are crate-internal and executed through `Presolve`.

## Features

- `default = []`
- `serde`: enables `milp-model/serde` for serializable ablation and settings support.

## Usage

Consumed internally by `milp-search` (and exposed indirectly through `milp`). Run the crate's
tests with:

```sh
cargo test -p milp-presolve
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
