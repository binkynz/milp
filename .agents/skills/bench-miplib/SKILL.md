---
name: bench-miplib
description: Fetch, run, and regression-gate the 185-instance MIPLIB 2017 benchmark suite, diagnostic panels, and Tier-1 canary via milp-bench (`bench/`).
---

# MIPLIB 2017 Benchmarking

The manifest at `bench/manifests/miplib.tsv` pins 185 MIPLIB 2017 instances with SHA-256 digests,
published statuses/values, structural classes (`core`, `mixed`, `free`, `scaling`, `large`), and
diagnostic panels (`tight-gap`, `no-inc`, `proven`, plus `--only near-opt`).

## 1. Fetch and Verify Instances

Files cache in `$MILP_BENCH_CACHE/miplib` (default `~/.cache/milp/benchmarks/miplib`):

```sh
cargo run --release -p milp-bench -- fetch --suite miplib
cargo run --release -p milp-bench -- fetch --suite miplib --only tight-gap,proven
```

## 2. Run Canary, Panel, or Full Calibrated Sweeps

Build `milp-bench` once before timed sweeps. Calibrated budgets use deterministic work units
(`--budget 16` default; each unit equals `441,706` user-facing `WorkUnits` = `441,706 * 1,024`
`DetClock` sub-ticks):

```sh
cargo build --release -p milp-bench

# Tier-1 canary (5 multilevel + 10 MIPLIB instances when --data is set):
target/release/milp-bench run \
  --suite canary --data path/to/miplib --budget 16 --workers 4 \
  --phases-out canary-phases.tsv --out canary.tsv

# Fast diagnostic panel sweep:
target/release/milp-bench run \
  --suite miplib --only tight-gap,proven --budget 16 --workers 4 \
  --phases-out panel-phases.tsv --out miplib-panel.tsv

# Full 185-instance calibrated sweep:
target/release/milp-bench run \
  --suite miplib --budget 16 --workers 4 --out miplib-cand.tsv
```

Pass `--settings path/to/settings.json` to override `effort`/`presolve`/`cuts`/`heuristics`/`seed`,
`--threads <M>` for multi-worker solving, and `--timeout <secs>` only as an external safety net.

## 3. Diff, Gate, and Verify

```sh
target/release/milp-bench diff miplib-base.tsv miplib-cand.tsv --gate-miplib
target/release/milp-bench diff panel-base.tsv panel-cand.tsv --gate-panel
./scripts/ci.sh --fast
```

## Acceptance Criteria

- Zero `wrong` or `error` verdicts: every solution is verified in exact rational arithmetic against
  the original MPS model and published bounds.
- No regression in `proven`, `inc`, or `bnd` counts under `--gate-miplib` / `--gate-panel`.
- Strict prefix determinism: identical `work`, `nodes`, and `pivots` across repeated runs without `--timeout`.
