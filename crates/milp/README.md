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
cargo run --release -p milp-bench -- diff base.tsv cand.tsv --gate-netlib
```

- **Netlib + Kennington LP (`bench/manifests/netlib.tsv`, 109 instances):** exact dual simplex
  checked against 32-digit published optima (Koch 2003), with paired regression gating via
  `milp-bench diff --gate-netlib`.
- **MIPLIB 2017 (`bench/manifests/miplib.tsv`, 185 instances):** deterministic calibrated work
  budget (`--budget 16`) with `tight-gap`, `no-inc`, and `proven` panels, independent exact MPS
  solution checking, and paired gating via `milp-bench diff --gate-miplib`.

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
