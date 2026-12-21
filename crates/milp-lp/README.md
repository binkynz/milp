# milp-lp

Internal workspace crate of `milp`; depend on `milp` directly.

Pure-linear exact-rational LP relaxation, scaling, dyadic multiplier decoding, exact primal/dual
verification (`i128` fast path with `BigInt` fallback), p-adic lifting and sparse Markowitz basis
reconstruction, recession-cone ray certification, and incremental warm-started session engine
built directly over `milp-core`, `milp-exact`, and `milp-simplex`.

Keeps a strict pure-linear boundary with zero dependencies on `milp-model`, `milp-format`, or
any MIP search/leaf crate.

## Key Modules & Types

- **Crate root:** `ExactLpRelaxation`, `ExactLpSession`, `LpOptions`, `LpSolution`, `LpSense`,
  `LpMethod`, `LpPresolve`, `LpScaling`, `FarkasProof`, `LpRay`, `Var`, `Row`, `Side`,
  `Tightened`, `BasisStatus`, `Status`, `StopReason`, `Mark`, `LpError`, `ScalingError`,
  `MirrorRow`, `MirrorObjective`, `MirrorView`.
- **`scale`:** exact rational-to-`i64` row/column clearing.
- **`dyadic`:** dyadic multiplier decoding.
- **`verify`:** exact primal/dual and certificate verification.
- **`reconstruct`:** p-adic lifting and sparse Markowitz basis reconstruction.
- **`recession`:** pure-linear recession-cone ray certification.
- **`session`:** incremental warm-started `ExactLpSession` implementing `ExactLpRelaxation`.

## Features

No optional Cargo features.

## Usage

Consumed by `milp-model`, `milp-cert`, `milp-search`, and `milp::lp`. Run the crate's tests
with:

```sh
cargo test -p milp-lp
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
