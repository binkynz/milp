# milp-simplex

Internal workspace crate of `milp`; depend on `milp` directly.

Exact-certified, deterministic bounded-variable dual simplex LP session engine over integer data,
built on `milp-exact` and `milp-core` with zero `num-bigint` or `milp-format` dependencies.
Floating point steers pricing, pivoting, bounded power-of-two Ruiz equilibration (`scale`), and
sparse/L1-tiled dense trailing-block LU factorization with amortised refactorization
(`policy::RefactorTrigger::Amortised`) and strictness-escalation stale-basis refresh.

Every dual lower bound (`bound::Safe`), exact reduced cost (`cert::Reduced`), cutoff check,
column or steered-row recession ray (`cert::Ray`, `View::row_ray`), Farkas infeasibility proof
(`cert::Farkas`), and paired primal-dual certificate (`cert::PrimalDual`) is proved in exact
384-bit / 3,584-bit arithmetic via `milp-exact`. `policy::SimplexPolicy` unifies all scaling,
pricing, refactorization, numerical, acceptance, perturbation, and
`policy::BoundEvaluationPolicy::{Each, Direct, Asked, SteeringOnly}` controls. Search work charges
atomically onto `milp_core::clock::DetClock` with `QuantizedCap` chunked prefix determinism and
`DummyClockGuard` on non-search certificate checks.

Includes exact `i128` LP presolve/postsolve (`presolve`), trailed bound tightening
(`mark`/`tighten`/`undo`), in-place lexicographic objective switching (`activate`), global cut
appending and basis compaction (`append_row`, `append_rows`, `rebuild`), cooperative cancellation
(`solve_with_cancel`), clock-metered solving (`solve_with_clock`), and opaque crossover
snapshots (`session::basis::crossover::CrossoverSnapshot`).

## Examples

```sh
cargo run -p milp-simplex --example quickstart
cargo run -p milp-simplex --example incremental
cargo run -p milp-simplex --example certificates
```
