# milp-cert

Internal workspace crate of `milp`; depend on `milp` directly.

Proof checking, exact leaf verification, and VIPR 1.0 proof DAG stitching. Coordinates
worker-local proof fragment recording, canonical epoch-barrier stitching, cut-pool-independent
`ProofStepId` commitment, gridded cutoff discharge, and explicit-stack iterative two-pass
VIPR 1.0 emission.

Depends on `milp-format` with `default-features = false, features = ["vipr"]` so `flate2` is
never pulled into the dependency graph.

## Key Modules & Types

- **Crate root:** `ViprRecorder`, `EmittedProof`, `ViprError`, `DEFAULT_PROOF_CAP_BYTES`,
  `root_node_id`, `verify_prerequisites`.
- **`basis`:** `ProofStepId`, `ProofSink`, `BoundTable`, `NodeActiveBounds`, `ProblemBasis`,
  `ProvedClaim`, `ProofNode`, `ProofNodeKind`, `ViprSense`, `ViprConstraintSpec`,
  `CutoffPremise`, `BasisPartition`, `LeafHint`.
- **`dag`:** `ProofDag`, `DagScopedSink`, `StepScope`.
- **`stitch`:** `ViprEpochSnapshot`, `WorkerProofFragment`, `FragmentBuilder`, `LocalStepId`,
  `FragStepRef`, `FragStep`, `FragStepKind`, `FragProvedClaim`, `FragmentActiveBounds`,
  `FragBranchRecord`.
- **`leaf`:** `CachedLeafModel`, `LeafDerivRequest`.

Exact leaf/cut derivation combinators (`derive`, `derive_cut`), fragment remapping (`remap`), and
iterative VIPR 1.0 serialization (`emit`) are crate-internal and reached through `ViprRecorder`
and `ProofDag`.

## Features

No optional Cargo features (`milp-format/vipr` is enabled unconditionally).

## Usage

This crate is consumed internally by `milp-search` (behind feature `vipr`) and `milp` (behind
feature `vipr`). See the root `milp` crate's `vipr_proof` example:

```sh
cargo run -p milp --features vipr --example vipr_proof
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
