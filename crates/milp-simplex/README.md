# milp-simplex

Internal workspace crate of `milp`; depend on `milp` directly.

Exact-certified, deterministic bounded-variable dual simplex LP engine over integer data, built
over `milp-exact` and `milp-core` default `index` and `domain` types with zero `num-bigint` or
`milp-format` dependencies. Floating point steers pricing, pivoting, bounded power-of-two Ruiz
equilibration (`scale`, preserving wide-box margins on doubly-steered columns while relaxing
zero-finite half-steered floors), and sparse/4-row-blocked dense trailing-block LU factorization with
amortised refactorization (`Trigger::Amortised`) and strictness-escalation stale-basis refresh. Dual
pricing selects leaving rows via division-free cross-multiplied CHUZR scanning (`CrossBest`) on
un-shortlisted candidate lists (`< 256` rows, covering `<= 200`-row LPs), adaptive CHUZR
linear-scan/heap crossover (`pricing_regime`), sparse-vs-dense (`column.count() * 2 > rows`)
steepest-edge and Devex weight updates, `wide_aspect_ratio`-locked exact DSE pricing
(`Account::for_shape`), drift-vs-FTRAN DSE reweighing at refactorisation boundaries, an incremental
two-pass windowed bound-flipping ratio test (`Breakpoints::collect_windowed`, `ScanMode::Window`)
preserving already-collected prefix flips across fallback, and a bounded Phase-II primal simplex
cleanup fallback (`dual::cleanup`, `rows.clamp(64, 4_096)` pivots with Bland cycle breaking) when
unperturbed dual-cleanup rounds exhaust. Every dual lower bound (`bound::Safe`), reduced cost
(`bound::Reduced`), cutoff check, column or steered-row recession ray (`solve::ray::Ray`,
`View::row_ray_candidates`, `View::row_ray`), and Farkas infeasibility certificate
(`bound::certificate::Farkas`) is proved in exact 384-bit / 3,584-bit arithmetic via `milp-exact`,
with `solve::Bound::{Each, Direct, Asked}` and `View::safe_direct` allowing direct dyadic
stopped-bound evaluation (`Bound::Direct`) without free-column correction or wide widening passes.
Includes exact `i128` LP presolve/postsolve (`presolve`), trailed bound tightening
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
