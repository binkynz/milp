# milp-simplex

Internal workspace crate of `milp`; depend on `milp` directly.

Consolidated, exact-certified bounded-variable dual simplex LP session engine over integer data,
built on `milp-exact` and `milp-core` defaults with zero `num-bigint` or `milp-format`
dependencies. Organizes `model`, `policy`, `session`, `solve`, `bound`, `cert`, `presolve`, and
`counter` cleanly around `DetClock`, `QuantizedCap`, and `DummyClockGuard`.

## Capabilities

- **Dual simplex engine:** Bounded power-of-two Ruiz equilibration, sparse/L1-tiled dense LU
  factorization, steepest-edge/Devex pricing, windowed bound-flipping ratio tests, and unified
  `SimplexPolicy` (`#![deny(dead_code)]`).
- **Exact certification:** Dual lower bounds (`bound::Safe`), reduced costs (`cert::Reduced`),
  dual bound and cutoff proofs (`cert::DualBound`, `cert::Cutoff`), column/row recession rays
  (`cert::Ray`), Farkas proofs (`cert::Farkas`), and paired primal-dual proofs
  (`cert::PrimalDual`) verified via `milp-exact`.
- **Incremental sessions:** `i128` LP presolve/postsolve, trailed bounds (`mark`/`tighten`/`undo`),
  objective switching (`activate`), global cut appending, cooperative cancellation, and crossover
  snapshots.

## Examples

```sh
cargo run -p milp-simplex --example simplex_quickstart
cargo run -p milp-simplex --example incremental
cargo run -p milp-simplex --example certificates
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
