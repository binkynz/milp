# milp-sym

Internal workspace crate of `milp`; depend on `milp` directly.

Tolerance-free exact symmetry detection and symmetry-breaking propagation over
`milp_core::problem::Problem` (supporting linear constraints, native indicators, native
cardinalities, objective tiers, and tie coordinates). Verifies every candidate generator
without approximation tolerances and compiles orbitopal fixing, static `Omega`-lex ordering
pairs, and dynamic orbital domain propagators driven by `milp_model::policy::SymmetryPolicy`.

## Key Modules & Types

- **Crate root:** `detect_symmetries`, `apply_ablation_policy`, `SymmetryDetection`,
  `SymmetryError`.
- **`graph`:** `SymGraph`, `DetectionContext`, `GraphError`.
- **`search`:** `SearchLimits`, `SearchStopReason`.
- **`verify`:** `Permutation`, `AutomorphismVerifier`.
- **`orbitope`:** `OrbitopeKind`, `OrbitopalSpec`.
- **`propagate`:** `SymmetryPropagator`, `SymmetryFixing`, `FixingOrigin`, `BoxSearchContext`,
  `BranchDecision`, `OrbitalStatus`, `PropagationOutcome`, `SymmetryBackoff`.
- **`factors`:** structural symmetry factor utilities.

## Features

- `default = []`
- `serde`: enables `milp-model/serde` for serializable ablation and settings support.

## Usage

Consumed internally by `milp-search` (and exposed indirectly through `milp`). Run the crate's
tests with:

```sh
cargo test -p milp-sym
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
