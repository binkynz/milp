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
  handled exclusively via walk-consistent block `S_k` orbitopal fixing (via bounded `S_k` subgroup
  involution closure), static canonical `Omega`-lex propagation, or canonical-side (`Upper`/`Lower`)
  dynamic orbital fixing with CSR stabilizer indexing, work-capped propagation
  (`propagate_symmetry_with_work`), default node/depth gating
  (`SymmetryGateMode::AnyOf { min_nodes: 16, min_depth: 4 }`), and round-based cooldown backoff.
- **Lexicographic decomposition, optimal-face collapse & exact tie-breaking (`add_tie_coordinate`, `add_tie_break`):**
  canonical `O(N + M + nnz)` incidence-BFS component decomposition (`milp-presolve::component`) and
  exact `i128` enumeration for trivial integer blocks, held-row elision and GCD-reduced fractional
  hold scaling (`milp-mip::solve::holds_apply`), `Postsolve`-aware optimal-face reduced-cost
  fixings (`exact_optimal_face_fixings`), exact integer bound propagation, and GCD-reduced
  superincreasing trailing passes (`milp-mip::solve::tie_passes`).
- **9 exact cutting-plane families (`milp-cuts`):** lifted 0-1 knapsack covers (with variable
  upper/lower bound substitution, GUB-partitioned DP lifting over `Structure::gub_links` clique
  partitions, and DP-first lifting), steered and multi-row `c-MIR` (with complementation, `f0`
  rescue, and 3-row binary-continuous complementarity triplet aggregation), conflict cliques and odd
  cycles, `u64`-packed GF(2) parity `{0, 1/2}` zero-half (over pure-integer and rank-1 active cut
  bases), lifted flow covers (with facility VUB projection onto binary cover bases), strong
  Chvátal–Gomory (with continuous VUB/bound elimination and 25-quantile divisor sampling), Gomory
  mixed-integer (with continuous VUB substitution and dynamism-bounded relaxation), implied-bound
  (binary VUB, implication, probing, and `Structure::gub_links` clique cuts), and
  lift-and-project disjunctive CGLP cuts — with fallback exact VUB/VLB elimination for unbounded
  remainders, widened root-adaptive family activation (`CutFamilyBoost::Adaptive`), node-to-global
  `Region::Global` cut lifting, 64-bit modulo `sig_mask` orthogonality pre-filtering and in-place
  tightening in `CutPool`, copy-on-write overlay delta merging (`PoolDelta` /
  `merge_overlay_deltas`), basis-aware aging (`age_and_deactivate` / `settle_post_resolve`), and
  cross-node `CutScheduler` synchronization.
- **Exact `i128` presolve, indicator reduction, GUB structure, postsolve & replay (`milp-presolve`):**
  lossless domain, clique, generalized-upper-bound (`Structure::gub_links`), indicator-triggered
  probing (`IndicatorIndex`), `O(nnz)` stamped disjunctive covering refutation
  (`check_disjunctive_covering`), bounded permutation-invariant big-M `AtMostOne` switch probing
  (`detect_row_big_m_switch` / `probe_big_m_disjunctive_switches`), stamp-filtered
  parallel-row/column merging (`MergeLog` bulk sorting), priority-ordered lexicographic dominance
  (`LexCostProfile` with stamp-filtered partner deduplication), marginal dual-fixing, slack folding,
  `O(k)` prefix/suffix-GCD wide-row pivot selection (`pass::substitute`), unpinned objective GCD
  grid recovery (`derive_grid`), native indicator resolution with incremental live-indicator
  counts, big-M tightening, complementary binary-branch pairing (`pass::indicator`), conservative
  trigger/payload locks, bounded non-unit continuous substitutions up to `MAX_PIVOT_DENOM = 64`
  (`Record::ScaledSubstituted`), exact rational/scaled `Postsolve` uncrushing, and independent
  infeasibility/indicator/dominance/probing `Replay` verification.
- **Multi-prime Dixon, dual simplex & exact linear solving (`milp-exact`, `milp-simplex`, `milp-lp`):**
  p-adic lifting and Wang rational reconstruction over `PRIME = 2^61 - 1` with
  `SECONDARY_PRIME = 2^61 - 31` fallback, bidirectional Markowitz modular LU pivoting,
  Hadamard-derived adaptive step ceilings, `Crash::Auto` + bounded multi-prime Dixon-first exact
  `Completion` (`DixonPolicy::AlwaysFirst`) with sparse rational Markowitz fallback, division-free
  cross-multiplied CHUZR selection (`CrossBest`) on un-shortlisted small-row lists (`< 256` rows,
  covering `<= 200`-row LPs), sparse-vs-dense DSE weight updates, `wide_aspect_ratio`-locked DSE
  pricing (`Account::for_shape`), incremental two-pass windowed BFRT (`Breakpoints::collect_windowed`)
  preserving prefix flips across `Window` fallback, bounded Phase-II primal simplex cleanup
  fallback (`dual::cleanup`) when dual cleanup rounds exhaust, and exact column or steered-row
  recession rays (`View::row_ray`).
- **Primal heuristics, conflict analysis & LP relaxation integration (`milp-mip`, `milp-lp`):**
  watch-list-indexed `ActivityPropagator` deductions over `Structure::{gub_links, cliques,
  implications}`, LP-free `DepGraphSearch` and `RapidCliqueDfs` constructive heuristics,
  proportional work-anchored heuristic scheduling with failure-amortized earned allowance,
  `is_large_mip`-gated / `is_sparse_wide_mip`-capped pre-LP constructive search with wide-gap
  incumbent exemption (`PRE_LP_WIDE_GAP_PPM = 200_000`), Balas–Carrera Lagrangian `SetCover` with
  1-drop pruning (post-`Breakout` root-walk fallback), 4-pass shift-and-propagate breakpoint repair,
  coupled-equality 2-opt jump repair, 8-strategy diving (`BasisRoom`, `Conflict`, `Pseudocost`),
  constraint-propagated Feasibility Pump 2.0 with restarts and mid-pump `FeasibilityJump` repair,
  general-integer `LocalBranching`/`Proximity` and top-4 solution-pool `Crossover`/`Dins` sub-MIPs,
  `O(1)` column-indexed `DomainTrail` metadata with per-side symmetry taint tracking, flat CSR
  literal-arena `ConflictClauseStore` with separate lower/upper watch lists, GUB/relaxed
  explanations, and `ConflictSwitches::objective_prop` exact objective-cutoff propagation,
  fractional and root-cut lazy separation, epoch-indexed delta sync (`CutRevDelta`,
  `ClauseRevDelta`, `EpochDeltaSync`), pre-incumbent parallel local subtree batching
  (`MAX_LOCAL_NODES_PRE_INC = 5`), concurrent root LP racing and pre-frontier heuristic epochs,
  fail-closed component incumbent reassembly on cancellation, cached-basis/dual/Farkas VIPR leaf
  derivation (`CachedLpBasis`, `LeafHint`), root `Cutoff` basis/primal retention,
  `load_basis_or_adapt` basis transfer, `BoundEvaluationPolicy::{Direct, OnDemand, SteeringOnly}`
  and `NodeLp::solve_steered_primals`, and on-demand exact dual basis polishing
  (`NodeLp::exact_dual_polish`).
- **Formal & differential-oracle verification:** 5 TLC-checked TLA+ specifications under `specs/`,
  structure-aware `libFuzzer` targets, and bare-vs-maximal `differential_oracle` suites
  (`crates/milp-mip/tests/differential_oracle.rs`, `crates/milp/tests/differential_oracle.rs`)
  cross-checking single-worker, 4-worker, multi-level OR families, lazy-constraint (integral and
  fractional), tie-breaking, and VIPR 1.0 certified solves.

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

cargo run --release -p milp-bench -- run --suite multilevel --raw-work-limit 200000 \
  --workers 2 --threads 4 --permutations 3 --out multilevel.tsv
cargo run --release -p milp-bench -- diff multilevel-base.tsv multilevel-cand.tsv --gate-low-budget
```

- **Netlib + Kennington LP (`bench/manifests/netlib.tsv`, 109 instances):** `109/109` exact dual
  simplex coverage verified against 32-digit published optima (Koch 2003), with paired regression
  gating via `milp-bench diff --gate-netlib`.
- **MIPLIB 2017 (`bench/manifests/miplib.tsv`, 185 instances):** deterministic calibrated work
  budgets (default `--budget 16`, extended `--budget 64`, or explicit `--raw-work-limit`),
  multi-worker and multi-threaded execution (`--workers`, `--threads`), deterministic row/column
  permutations (`--permutations`), custom benchmark cache directories (`--data`), diagnostic panels
  (`tight-gap`, `no-inc`, `proven`, and the 30-instance `--only near-opt` panel), Dual/Primal W/L
  tallies and shifted geometric mean optimality-gap reporting (`geomean_gap_ratio`), independent
  exact MPS solution checking, and paired gating via `--gate-miplib` or `--gate-panel`.
- **Multilevel OR (`--suite multilevel`, 22 instances):** deterministically generated feasible
  multi-objective OR instances across 6 families (4 variants each of `block_assign_part`,
  `fac_cap_minmax`, `sparse_bundle_setpack`, and `multi_knap_fixed`, plus 3 variants each of
  `cond_card_cover` and `wide_sparse_assign`; 417–9,020 variables, 2–8 lexicographic levels, no
  download required), recording 21-column `BenchAnytime` progress (`levels_done`, `has_incumbent`,
  `root_heur_pct`, `root_lp_pct`, `rel_gap`) and supporting paired permutation-aggregate gating via
  `--gate-low-budget`.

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
