# milp-model

Internal workspace crate of `milp`; depend on `milp` directly.

Shared MIP data layer, validated solver policies, deterministic ablation overrides, exact
constraint-programming kernel state, and dual simplex LP relaxation bridge over `milp-core`,
`milp-exact`, `milp-simplex`, and `milp-lp`. Floating-point values steer scoring and search
order only; every bound, basis check, conflict clause, continuous completion, and primal
acceptance check rests on exact integer or rational arithmetic.

## Key Modules

- **`policy`:** `MipPolicy`, `PresolvePolicy`, `SymmetryPolicy`, `CutsPolicy`, `LpBridgePolicy`,
  `BranchPolicy`, `HeurPolicy`, `SearchPolicy`, `EpochCoordinatorPolicy`, `LexHoldPolicy`,
  `PolicyError`, and bounded numeric/switch newtypes.
- **`ablation`:** `AblationOverrides`, `ComponentId`, `PresolveRuleId`, `CutFamily`,
  `HeurRuleId`, `SymmetryKind`, `ParseComponentError`.
- **`kernel`:** `model`, `structure`, `trail`, `trail_scope`, `propagation`, `conflict`, `cut`,
  `cut_proof`, `dive`, `enum_table`, `estimate`, `lp_cost`, `memory`, `metrics`, `pseudocost`,
  `regime`, `space`, `cert_policy`.
- **`lp_bridge`:** `session`, `direct`, `basis`, `completion`, `completion_working`, `verify`.

## Features

- `default = []`
- `serde`: enables optional `serde` and `serde_json` derives for policies and ablation overrides.

## Usage

Consumed by `milp-presolve`, `milp-cuts`, `milp-sym`, `milp-heur`, `milp-cert`, `milp-search`,
`milp`, and `milp-bench`. Run the crate's tests with:

```sh
cargo test -p milp-model
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
