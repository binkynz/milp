# milp (**Kernel v3**)

[![ci](https://github.com/binkynz/milp/actions/workflows/ci.yml/badge.svg)](https://github.com/binkynz/milp/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

`milp` is an exact, deterministic linear programming (LP) and mixed-integer linear programming
(MILP) solver written in pure safe Rust (`#![forbid(unsafe_code)]`). Every feasibility check, dual
bound, cutting plane, pruning decision, recession ray, and optional VIPR 1.0 proof certificate is
verified in exact integer or rational arithmetic, guaranteeing bit-for-bit reproducible trajectories
across runs and machines.

## Quick Start

```rust
use milp::{check, exact, model, options, outcome};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut m = model::Model::new();
    let x = m.int_var(0..=10)?;
    let y = m.real_var(0.0..=10.0)?;
    let z = m.bin_var()?;

    m.constrain(milp::constraint!(2 * x + y <= 14))?;
    m.constrain((x + 2 * y - 4 * z).ge(3))?;
    m.constrain(z.is_zero().implies(x.le(0)))?;
    m.maximize(5 * x + 3 * y - 4 * z)?;

    let built = m.build()?;
    let out = built.solve(&options::Options::default())?;
    check::check_outcome(&built, &out)?;

    match out {
        outcome::Outcome::Optimal(opt) => {
            assert_eq!(opt.objective(), &exact::Rational::from(36));
            assert_eq!(opt[z], exact::Rational::ONE);
        }
        other => panic!("expected Optimal, got {other:?}"),
    }
    Ok(())
}
```

Pure linear programs automatically dispatch straight to the exact bounded-variable dual simplex
engine (`milp-simplex`) with zero branch-and-bound overhead. Both `milp::model::Model` and
`milp::lp::LpModel` accept any `exact::Scalar` (`i64`, `exact::Rational`, or `exact::Decimal`)
across variable intervals, operator expressions, indicator constraints (`If`, `OnlyIf`, `Iff`),
native cardinality rows, lexicographic `HoldRule` levels, and `LazyCallback` separators — backed by
minimal user-intent `options::Options` mapped purely onto exhaustive engine policies, strongly typed
`outcome::Outcome` results (`Optimal`, `Feasible`, `Infeasible`, `Unbounded`, `Unknown`), independent
exact rational checking (`milp::check`), and caller-owned bounded `ThreadPool` parallel execution
(`milp::exec`).

## Public Modules (Kernel v3)

| Module | Purpose |
|---|---|
| `milp::model` | Mutable `Model` DSL (`int_var`, `bin_var`, `real_var`, operator expressions, `constrain`, `indicator`, `cardinality`, `minimize` / `maximize` / `add_level` + `HoldRule`), `milp::constraint!`, and immutable `BuiltModel` |
| `milp::outcome` | Strongly typed `Outcome` (`Optimal`, `Feasible`, `Infeasible`, `Unbounded`, `Unknown`), `Solution`, `Ray`, `WarmStart`, `Observer`, and `Stats` |
| `milp::options` | Minimal user-intent `Options`, `Budget`, `Effort`, `Parallelism`, `Seed`, `LevelOptions`, `UnsettledPolicy`, `CertifiedOptions`, and compile-time literal macros (`work_units!`, `time_limit!`, `tree_memory!`, `proof_memory!`, `tolerance_ratio!`) |
| `milp::lp` | Incremental warm-started exact `LpSolver` and `LpModel` over `milp-simplex` with automatic scaling and `mark()` / `tighten()` / `undo()` |
| `milp::exact` | Exact `Rational`, `Decimal`, sealed `Scalar`, and rational row scaling |
| `milp::exec` | Caller-owned bounded `ThreadPool`, `Execution`, and cooperative `CancelToken` |
| `milp::lazy` | Deterministic `LazyCallback`, `LazyCut`, `LazyVerdict`, `Point`, and `RelaxedPoint` |
| `milp::check` | Independent exact rational verifier (`check_model`, `check_point`, `check_ray`, `check_outcome`, and `check_mps`) |
| `milp::certificate` | Certification metadata (`Certificate`, `LevelCertification`) and optional VIPR 1.0 export/verification (`vipr` feature) |
| `milp::mps` | Exact `.mps` / `.mps.gz` loading, scaling, solving, and checking (`mps` feature) |

## Capabilities

- **Exact symmetry detection & breaking:** colored bipartite automorphism search without
  floating-point tolerances, orbitopal fixing, static canonical `Omega`-lex propagation, and
  dynamic orbital fixing with CSR stabilizer indexing.
- **Lexicographic decomposition, optimal-face collapse & exact tie-breaking:** canonical
  `O(N + M + nnz)` incidence-BFS component decomposition, exact `i128` enumeration for trivial
  integer blocks, held-row elision and GCD-reduced fractional hold scaling, optimal-face reduced-cost
  fixings, exact integer bound propagation, and GCD-reduced superincreasing trailing passes.
- **Exact cutting-plane families:** lifted 0-1 knapsack covers, steered and multi-row `c-MIR`,
  conflict cliques and odd cycles, `u64`-packed GF(2) parity `{0, 1/2}` zero-half cuts, lifted
  flow covers, strong Chvátal–Gomory, Gomory mixed-integer, implied-bound cuts, and lift-and-project
  disjunctive CGLP cuts with orthogonal cut-pool management and node-to-global cut lifting.
- **Exact `i128` presolve, indicator reduction, GUB structure, postsolve & replay:** lossless domain,
  clique, generalized-upper-bound, indicator-triggered probing, parallel-row/column merging,
  lexicographic dominance, exact rational/scaled uncrushing, and independent replay verification.
- **Multi-prime Dixon & dual simplex (`milp-exact`, `milp-simplex`):** p-adic lifting and Wang
  rational reconstruction, bidirectional Markowitz modular LU pivoting, multi-prime Dixon-first
  exact basis completion with sparse rational fallback, DSE pricing, windowed BFRT, and exact
  recession rays.
- **Primal heuristics, conflict analysis & parallel search (`milp-mip`):** activity propagation,
  constructive search, Lagrangian set-cover, diving strategies, Feasibility Pump 2.0, LNS /
  Local Branching / RENS / DINS, exact conflict clause learning, and prefix-deterministic
  multi-worker tree synchronization.
- **Formal & differential-oracle verification:** TLC-checked TLA+ specifications under `specs/`,
  structure-aware fuzz targets, and differential oracle suites across single-worker, multi-worker,
  multi-level OR, lazy-constraint, tie-breaking, and VIPR 1.0 certified solves.

## Features

| Feature | Default | Purpose |
|---|---|---|
| `default` | Yes | Core modeling (`model`), incremental LP (`lp`), exact MILP search (`outcome`, `lazy`, `options`), independent checking (`check`), bounded `ThreadPool` (`exec`), with zero `milp-format`/`flate2`/`serde`/`clap`/`rayon`/`tokio` dependencies |
| `vipr` | No | Independently checkable single-worker and parallel (`workers = N`) VIPR 1.0 proof export (`write_vipr`, `write_dir`) and built-in exact verification (`verify_vipr`) |
| `mps` | No | Exact decimal-preserving `.mps` and `.mps.gz` loading, solving, and rescaling back to original file units |
| `num-rational-interop` | No | Lossless `From` conversions between `milp::exact::Rational` and `num_rational::BigRational` |

## Documentation and Examples

- [ARCHITECTURE.md](https://github.com/binkynz/milp/blob/main/ARCHITECTURE.md) — workspace crate
  dependency graph, exact-vs-steering boundary, determinism guarantees, and module conventions.
- [examples/](https://github.com/binkynz/milp/tree/main/crates/milp/examples) — runnable v3 examples:
  - `quickstart` — operator DSL, indicators, cardinality, solving, and exact checking
  - `indicators` — `Trigger` (`is_zero`/`is_one`), `constraint!(z == 0 => ...)`, `IndicatorMode::{If, OnlyIf, Iff}`, and cardinality rows
  - `multi_objective` — lexicographic levels, `HoldRule::{Exact, Relative, Absolute}`, and tie-breaking
  - `incremental_lp` — `LpModel`, `add_le`, `mark`, `tighten_lower`, `FarkasProof`, and `undo`
  - `parallel` — caller-owned bounded `ThreadPool` and bit-exact determinism across runs
  - `lazy_constraints` — deterministic `LazyCallback` subtour elimination
  - `vipr_proof` (`--features vipr`) — certified solves, VIPR export, and independent verification
  - `mps_solve` (`--features mps`) — `.mps` loading, rescaled solving, and checking
- API reference — run `cargo doc --workspace --no-deps --all-features --open`.

## License

Dual-licensed under [MIT](https://github.com/binkynz/milp/blob/main/LICENSE-MIT) or
[Apache-2.0](https://github.com/binkynz/milp/blob/main/LICENSE-APACHE), at your option.
