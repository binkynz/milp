# milp

[![ci](https://github.com/binkynz/milp/actions/workflows/ci.yml/badge.svg)](https://github.com/binkynz/milp/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

`milp` is an exact, deterministic linear programming (LP) and mixed-integer linear programming
(MILP) solver written in pure safe Rust (`#![forbid(unsafe_code)]`). Every feasibility check, dual
bound, cutting plane, pruning decision, recession ray, and optional VIPR 1.0 proof certificate is
verified in exact integer or rational arithmetic, guaranteeing bit-for-bit reproducible trajectories
across runs and machines.

## Quick Start

```rust
use milp::{exact, model, options, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = model::Builder::new();
    let x = b.add_integer(0, 10)?;
    let y = b.add_continuous(0, 10)?;
    let z = b.add_binary()?;

    b.add_le([(x, 2), (y, 1)], 14)?;
    b.add_ge([(x, 1), (y, 2), (z, -4)], 3)?;
    b.add_indicator(z, model::ActiveOn::Zero, [(x, 1)], model::LinearRange::le(0))?;
    b.set_objective(model::Sense::Maximize, [(x, 5), (y, 3), (z, -4)])?;

    let outcome = b.build()?.solve(&options::Options::default())?;
    assert_eq!(outcome.status(), solve::Status::Optimal);
    assert_eq!(outcome.objective(), Some(&exact::Rational::from(36)));
    Ok(())
}
```

Pure linear programs automatically dispatch straight to the exact bounded-variable dual simplex
engine (`milp-simplex`) with zero branch-and-bound overhead. Both `milp::model::Builder` and
`milp::lp` accept any `exact::Scalar` (`i64`, `exact::Rational`, or `exact::Decimal`) across
variable `Bounds`, linear rows, `LinearRange` indicators, objectives, lexicographic `HoldRule`
tolerances, and `LazyCut` callbacks, with fluent `Options` and `LevelOptions`
(`UnsettledExactPolicy`), deterministic lazy constraints, independent exact rational checking, and
caller-owned bounded `ThreadPool` parallel execution available through `milp::lp`, `milp::model`,
`milp::lazy`, `milp::check`, and `milp::exec`.

## Capabilities

- **Exact symmetry detection & breaking (`milp-lp::symmetry`):** colored bipartite automorphism
  search without floating-point tolerances, decomposing moved columns into disjoint components
  handled exclusively via walk-consistent block `S_k` orbitopal fixing (via bounded subgroup
  involution closure), static canonical `Omega`-lex propagation, or canonical-side
  (`Upper`/`Lower`) dynamic orbital fixing with CSR stabilizer indexing and work-capped
  propagation (`propagate_symmetry_with_work`).
- **Optimal-face collapse & exact tie-breaking (`add_tie_coordinate`, `add_tie_break`):**
  post-optimality face collapse with reduced-cost fixings, exact integer bound propagation, and
  GCD-reduced superincreasing trailing passes (`milp-mip::solve::tie_passes`).
- **9 exact cutting-plane families (`milp-cuts`):** lifted 0-1 knapsack covers (with variable
  upper/lower bound substitution and DP-first lifting), `c-MIR`, conflict cliques and odd cycles,
  `{0, 1/2}` zero-half, lifted flow covers, strong Chvátal–Gomory, Gomory mixed-integer,
  implied-bound, and lift-and-project disjunctive CGLP cuts, coordinated via `CutPool` overlay
  delta merging (`PoolDelta` / `merge_overlay_deltas`), basis-aware aging
  (`age_and_deactivate` / `settle_post_resolve`), and cross-node `CutScheduler` synchronization.
- **Exact `i128` presolve, postsolve & replay (`milp-presolve`):** lossless domain, clique,
  probing, parallel-row/column, dominance, and equality reductions—including bounded non-unit
  continuous substitutions up to `MAX_PIVOT_DENOM = 64` (`Record::ScaledSubstituted`)—with
  exact rational/scaled `Postsolve` uncrushing and independent infeasibility `Replay` verification.
- **Multi-prime Dixon & exact linear solving (`milp-exact`):** p-adic lifting and Wang rational
  reconstruction over `PRIME = 2^61 - 1` with `SECONDARY_PRIME = 2^61 - 31` fallback, bidirectional
  Markowitz modular LU pivoting, Hadamard-derived adaptive step ceilings, and sparse rational
  Markowitz fallback.
- **On-demand exact dual basis polishing (`NodeLp::exact_dual_polish`):** certifies exact rational
  dual lower bounds near zero gap (`<= 1e-7 * max(1, |inc|)`) when uncertified bounds trail the
  incumbent, complementing calibrated dual-simplex LU refactorization and equilibration.
- **Formal & differential-oracle verification:** 5 TLC-checked TLA+ specifications under `specs/`,
  structure-aware `libFuzzer` targets, and bare-vs-maximal `differential_oracle` suites
  (`crates/milp-mip/tests/differential_oracle.rs`, `crates/milp/tests/differential_oracle.rs`)
  cross-checking single-worker, 4-worker, lazy-constraint, tie-breaking, and VIPR 1.0 certified
  solves.

## CLI Quick Start

Build or run the `milp` binary from the workspace (`milp-cli` or `nix run`):

```sh
milp solve model.mps.gz --threads 4 --solution out.sol --vipr proof.vipr
milp check model.mps.gz out.sol
milp verify model.mps.gz proof.vipr
```

## Features

| Feature | Default | Purpose |
|---|---|---|
| `default` | Yes | Core modeling (`model`), incremental LP (`lp`), exact MILP search (`solve`, `lazy`, `options`), independent checking (`check`), bounded `ThreadPool` (`exec`), with zero `milp-format`/`flate2`/`serde`/`clap`/`rayon`/`tokio` dependencies |
| `vipr` | No | Independently checkable single-worker and parallel (`workers = N`) VIPR 1.0 proof export (`write_vipr`, `write_dir`) and built-in exact verification (`verify_vipr`) |
| `mps` | No | Exact decimal-preserving `.mps` and `.mps.gz` loading, solving, and rescaling back to original file units |
| `num-rational-interop` | No | Lossless `From` conversions between `milp::exact::Rational` and `num_rational::BigRational` |

## Benchmarks

The workspace ships SHA-256-verified benchmark manifests and an exact harness in `milp-bench`:

```sh
cargo run --release -p milp-bench -- fetch --suite netlib
cargo run --release -p milp-bench -- run --suite netlib --workers 4 --out netlib.tsv
cargo run --release -p milp-bench -- diff netlib-base.tsv netlib-cand.tsv --gate-netlib

cargo run --release -p milp-bench -- fetch --suite miplib
cargo run --release -p milp-bench -- run --suite miplib --data path/to/miplib \
  --only near-opt --budget 64 --workers 2 --threads 4 --permutations 3 --out miplib.tsv
cargo run --release -p milp-bench -- diff miplib-base.tsv miplib-cand.tsv --gate-panel
```

- **Netlib + Kennington LP (`bench/manifests/netlib.tsv`, 109 instances):** `109/109` exact dual
  simplex coverage verified against 32-digit published optima (Koch 2003), with paired regression
  gating via `milp-bench diff --gate-netlib`.
- **MIPLIB 2017 (`bench/manifests/miplib.tsv`, 185 instances):** deterministic calibrated work
  budgets (default `--budget 16`, or extended sweeps such as `--budget 64`), multi-worker and
  multi-threaded execution (`--workers`, `--threads`), deterministic row/column permutations
  (`--permutations`), custom benchmark cache directories (`--data`), diagnostic panels (`tight-gap`,
  `no-inc`, `proven`, and the 30-instance `--only near-opt` panel), Dual/Primal W/L tallies and
  shifted geometric mean optimality-gap reporting (`geomean_gap_ratio`), independent exact MPS
  solution checking, and paired gating via `--gate-miplib` or `--gate-panel`.

Every benchmark verdict is independently checked in exact rational arithmetic; soundness regressions
(`wrong` or `error` verdicts) fail the harness unconditionally.

## Documentation and Examples

- [ARCHITECTURE.md](https://github.com/binkynz/milp/blob/main/ARCHITECTURE.md) — 12-crate
  dependency graph, exact-vs-steering boundary, determinism guarantees, TLA+ formal specifications,
  and module conventions.
- [examples/](https://github.com/binkynz/milp/tree/main/crates/milp/examples) — runnable examples
  for LP (`lp`), MILP (`milp`), lexicographic objectives (`lexicographic`), lazy constraints
  (`lazy`), independent checking (`check`), warm starts / `ThreadPool` / cancellation (`warm_start`),
  parallel VIPR certificates (`certified`, `--features vipr`), and MPS files (`mps`, `--features mps`).
- API reference — run `cargo doc --workspace --no-deps --all-features --open`.

## License

Dual-licensed under [MIT](https://github.com/binkynz/milp/blob/main/LICENSE-MIT) or
[Apache-2.0](https://github.com/binkynz/milp/blob/main/LICENSE-APACHE), at your option.
