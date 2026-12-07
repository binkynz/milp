# milp-simplex

Internal workspace crate of `milp`; depend on `milp` directly.

Exact-certified, deterministic bounded-variable dual simplex LP engine over integer data, built
over `milp-exact` and `milp-core` default `index` and `domain` types with zero `num-bigint` or
`milp-format` dependencies. Floating point steers pricing, pivoting, and sparse LU factorization
while every dual lower bound (`bound::Safe`), reduced cost (`bound::Reduced`), cutoff check,
recession ray (`solve::ray::Ray`), and Farkas infeasibility certificate (`bound::certificate::Farkas`) is proved
in exact 384-bit / 3,584-bit arithmetic via `milp-exact`. Supports trailed bound tightening
(`mark`/`tighten`/`undo`), in-place lexicographic objective switching (`activate`), cooperative
cancellation (`solve_with_cancel`, `presolve_with_cancel`), and opaque crossover snapshots
(`engine::crossover::EngineSnapshot`).

## Examples

```sh
cargo run -p milp-simplex --example quickstart
cargo run -p milp-simplex --example branching
cargo run -p milp-simplex --example certificate
cargo run -p milp-simplex --example levels
```
