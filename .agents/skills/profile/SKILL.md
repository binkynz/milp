---
name: profile
description: Profile LP and MILP phase shares, work-unit efficiency, and wall-time hotspots while preserving exact verification and strict prefix determinism.
---

# Profiling `milp`

Separate **algorithmic efficiency** (12-phase `DetClock` work shares, nodes, pivots) from
**implementation throughput** (nanoseconds per pivot or node).

## 1. Measure 12-Phase Deterministic Shares & Counters

Use `milp-bench` (`bench/`) with `--phases-out` to break down `presolve`, `root_lp`, `root_cuts`,
`root_heuristics`, `node_lp`, `strong_branching`, `tree_cuts`, `propagation_conflict`,
`tree_heuristics`, `sub_mip`, `restart_lex_handoff`, and `node_overhead`:

```sh
cargo build --release -p milp-bench -p milp-cli
target/release/milp-bench run --suite canary --only <instance> \
  --budget 16 --phases-out phases.tsv --out bench.tsv
target/release/milp solve path/to/instance.mps.gz --mode auto --budget 16 --json
```

Use `--mode lp` to isolate pure dual simplex (`milp-simplex`) from branch-and-cut (`milp-mip`).
Pass `--vipr path/to/proof.vipr` and verify via `milp verify` to measure certification overhead.

## 2. Wall-Time Comparison with `hyperfine`

Compare two builds or `--settings` regimes on an idle machine (never during concurrent builds):

```sh
hyperfine --warmup 1 --runs 5 \
  "target/release/milp solve path/to/instance.mps.gz --budget 16"
```

## 3. CPU Sampling with Debug Symbols

Enable DWARF line info in release builds without altering optimization flags:

```sh
CARGO_PROFILE_RELEASE_DEBUG=true cargo build --release -p milp-cli
perf record --call-graph dwarf -F 997 -- \
  target/release/milp solve path/to/instance.mps.gz --budget 16
perf report --stdio --no-children --percent-limit 1.0
```

## 4. Determinism & Exactness Guardrails

After any optimization:
- Confirm zero `unsafe`, zero `HashMap`/`HashSet`, and zero wall-clock reads in algorithmic paths.
- Re-run the profiled instance twice without `--time-limit` and verify identical `work`, `nodes`,
  `pivots`, `objective`, and `bound`.
- Run `./scripts/ci.sh --fast` and paired `milp-bench diff` gates before keeping the change.
