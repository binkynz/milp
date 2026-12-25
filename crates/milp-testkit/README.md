# milp-testkit

Internal dev-only testkit (`publish = false`, `version = "0.0.0"`) for the `milp` workspace.
Never depended on as a normal dependency by any published crate; depend on `milp` directly for
production use.

Provides a shared exact brute-force oracle, exact `BigRational` LP verifier, deterministic
`SplitMix64` PRNG, six-archetype diverse MILP fixture builders, environment-driven `proptest`
configuration, and declarative model/contract test macros.

## Key Modules, Helpers & Macros

- **`oracle`:** `BruteForce`, `SmallMilp`, `ColumnSpec`, `RowSpec`, `ObjectiveSpec`, `HoldSpec`,
  `IndicatorSpec`, `CardinalitySpec`, `TieSpec`, `TieDirection`, `LpBoundCheck`, `OracleOutcome`,
  `ContinuousResult`, `OptimalLpWitness`, `verify_lp_optimal_exact`,
  `verify_lp_infeasible_exact`, `verify_lp_ray_exact`.
- **`diverse`:** `DiverseArchetype` (6 structural archetypes) and exact `i128` feasibility
  witness verification helpers.
- **`prng`:** `SplitMix64` (also re-exported at the crate root).
- **`proptest_config(default_cases)`:** honors `PROPTEST_CASES` and `MILP_PROPTEST_PERSIST`
  (failure persistence is disabled by default).
- **`sweep_budget_contract(budgets, run, verify_sound, prefix_events)`:** checks soundness and
  prefix determinism across tight/wide/reference work caps.
- **Macros:** `test_model!` (concise `milp_core::problem::Problem` builder) and
  `contract_suite!` (uniform `#[cfg(test)]` contract-check module generator).

## Features

No optional Cargo features.

## Usage

Add as a workspace dev-dependency (`milp-testkit.workspace = true`). Run its own tests with:

```sh
cargo test -p milp-testkit
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
