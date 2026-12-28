# milp

[![ci](https://github.com/binkynz/milp/actions/workflows/ci.yml/badge.svg)](https://github.com/binkynz/milp/actions/workflows/ci.yml) [![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/binkynz/milp/blob/main/LICENSE-MIT)

`milp` is an exact, deterministic linear programming (LP) and mixed-integer linear programming
(MILP) solver written in pure safe Rust (`#![forbid(unsafe_code)]`). Every feasibility check, dual
bound, cutting plane, pruning decision, recession ray, and optional VIPR 1.0 proof certificate is
verified in exact integer or rational arithmetic, ensuring bit-for-bit reproducible trajectories.

Pure linear programs dispatch directly to the LP engine with automatic method selection across
simplex and barrier, with zero branch-and-bound overhead. Both `milp::model::Model` and `milp::lp::LpModel` accept any
`exact::Scalar` (`i64`, `exact::Rational`, or `exact::Decimal`) across intervals, native
indicators, cardinality rows, lexicographic `HoldRule` levels, and `LazyCallback` separators —
with user-intent `options::Options`, typed `outcome::Outcome`, independent `check` verification,
and caller-owned `exec::ThreadPool` parallelism.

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

## Key Features

- **Exact linear solving:** Dual simplex with steepest-edge pricing, bound-flipping ratio tests,
  multi-prime Dixon lifting with sparse rational fallback, and exact Farkas/ray certificates.
- **Native structure & exact presolve:** First-class `Indicator` (`If`, `OnlyIf`, `Iff`) and
  `Cardinality` constraints preserved through six-phase presolve, decomposition, postsolve, and replay.
- **Symmetry & nine cut families:** Tolerance-free bipartite automorphism breaking (orbitopal,
  static lex, orbital) plus knapsack, c-MIR, clique, zero-half, flow, strong CG, Gomory, implied, and CGLP cuts.
- **Parallel search & heuristics:** Fixed-point work-clocked barrier epochs, unified ROI-budgeted
  heuristics (Feasibility Pump 2.0, diving, set cover, shift/jump, LNS sub-MIPs), conflict learning, and `LazyCallback`.
- **Lexicographic holds & tie-breaking:** Multi-level `Exact`, `Relative`, and `Absolute` holds
  with `UnsettledPolicy` guards, optimal-face collapse, and exact tie resolution.
- **End-to-end verification:** Independent rational checking (`milp::check`), single/parallel VIPR 1.0
  proofs (`vipr`), five TLC-checked TLA+ specs, fuzz targets, and exact benchmark suites.

## Workspace

| Crate | Role |
|---|---|
| `milp-exact` | Wide/vast arithmetic; optional `bigint` rationals, decimals, Dixon & Markowitz solvers |
| `milp-core` | Deterministic `DetClock`, `ThreadPool`, `Problem` IR, exact scaling, checking, proof DAGs |
| `milp-simplex` | Consolidated bounded-variable dual simplex LP engine with exact certificates |
| `milp-format` | Decimal-preserving `.mps`/`.mps.gz` IR lowering, `.sol`/`.json` codecs, optional `vipr` |
| `milp-lp` | Exact-rational LP relaxation, scaling, basis reconstruction, and incremental session engine |
| `milp-model` | Unified MILP policy, exact kernel state, and LP relaxation bridge |
| `milp-presolve` | Exact deterministic presolve reductions and postsolve replay |
| `milp-cuts` | Exact cutting-plane separators, cut pool, and scheduling |
| `milp-sym` | Exact symmetry detection, orbitopes, and orbital propagation |
| `milp-heur` | Primal heuristics, sub-MIP neighborhoods, and ROI scheduling |
| `milp-cert` | Exact proof DAG stitching and VIPR 1.0 certificate emission |
| `milp-search` | Branching rules, node selection, parallel search, and lexicographic orchestration |
| `milp` | Public solver facade (`model`, `lp`, `options`, `outcome`, `check`, optional `mps`/`vipr`) |
| `milp-cli` | Standalone `milp` binary (`solve`, `check`, `verify`) *(unpublished)* |
| `milp-testkit` | Dev-only exact oracle, PRNG, and `test_model!` *(unpublished)* |
| `milp-bench` | Benchmark runner, manifests, panels, and diff gates (`bench/`) *(unpublished)* |

See [ARCHITECTURE.md](https://github.com/binkynz/milp/blob/main/ARCHITECTURE.md) for crate boundaries, data layers, and invariants.

## Benchmarks

Published checkpoint baselines (deterministic `status`, `verdict`, `work`, `nodes`, `pivots`,
`rel_gap`, and integrals; zero `.mps` fixtures committed) live under
[bench/baselines](https://github.com/binkynz/milp/tree/main/bench/baselines) — see
[bench/README.md](https://github.com/binkynz/milp/blob/main/bench/README.md) for reproduction
commands, hardware notes, and phase breakdowns. At commit `1762d73f`: **109/109 exact** on Netlib
+ Kennington (`16.03 s`), **185** MIPLIB 2017 (`--budget 16`: `8 proven`, `127 inc`, `183 bnd`,
`gap_integral=0.7760`, `primal_integral=0.6632`, including a **134-instance untouched holdout
slice**: `95 inc`, `132 bnd`), **22/22** generated multilevel models (`11 proven`, `50 levels_done`,
`10.40 s`), and **0 wrong verdicts** across all suites.

## Examples & Verification

Run curated examples under [crates/milp/examples](https://github.com/binkynz/milp/tree/main/crates/milp/examples):

```sh
cargo run -p milp --example quickstart
cargo run -p milp --example indicators
cargo run -p milp --example multi_objective
cargo run -p milp --features vipr --example vipr_proof
```

Run the checks with [`just`](https://just.systems). See
[CONTRIBUTING.md](https://github.com/binkynz/milp/blob/main/CONTRIBUTING.md) for the development
guide.

```sh
just fast   # hygiene, format, clippy, and tests
just ci     # everything CI runs except TLA+, MSRV, and Nix
just tla    # model-check the TLA+ specs
```

Default `cargo build --release` builds and CI remain portable. On hosts supporting `x86-64-v3`,
`just build-v3` (or `just build-v3 milp-bench`) compiles with `-C target-cpu=x86-64-v3` into
`target/v3/release` (following `CARGO_TARGET_DIR`), leaving exact certification and observed search
trajectories unchanged (`0/109` Netlib and `0/16` root-LP non-wall diffs; `-3.71%` Netlib and
`-2.66%` root-LP wall time).

## License

Dual-licensed under [MIT](https://github.com/binkynz/milp/blob/main/LICENSE-MIT) or
[Apache-2.0](https://github.com/binkynz/milp/blob/main/LICENSE-APACHE), at your option.
