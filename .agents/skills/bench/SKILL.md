---
name: bench
description: Run and regression-gate Netlib (109), MIPLIB 2017 (185 + panels), multilevel (22), and canary benchmarks with JSON ablation, --node-limit, --permutations, and --gate-dev.
---

# Benchmarking & Gating (`milp-bench`)

Never commit `.mps`/`.mps.gz` fixtures, never compile concurrently with wall-time sweeps, and use
a dedicated `CARGO_TARGET_DIR` when iterating alongside benchmarks.

## 1. Fetch & Build Once

Instances cache in `$MILP_BENCH_CACHE` (SHA-256 verified against `bench/manifests/*.tsv`):

```sh
cargo build --release -p milp-bench
target/release/milp-bench fetch --suite netlib
target/release/milp-bench fetch --suite miplib --only dev-core,cut-dev,feas-dev
```

## 2. Suites & Diagnostic Panels

- **`canary`:** Fetch-free deterministic subset (`multilevel` + optional `--data`/`--netlib-data`).
- **`netlib`:** 109 Netlib + Kennington LPs checked against exact rational optima.
- **`miplib`:** 185 MIPLIB 2017 instances with curated panels:
  - `dev-core` (45), `cut-dev` (26), `feas-dev` (20)
  - `tight-gap`, `no-inc`, `proven`, `near-opt`
- **`multilevel`:** 22 deterministic multi-objective OR models (no fetch required).

```sh
# Fast root-only or panel sweep with 12-phase telemetry:
target/release/milp-bench run --suite miplib --only dev-core \
  --budget 16 --workers 4 --node-limit 1 --phases-out phases.tsv --out cand.tsv

# Multi-seed sweep for statistically compensated dev gating:
target/release/milp-bench run --suite miplib --only cut-dev \
  --budget 16 --workers 4 --permutations 3 --out cand-perm.tsv

# Full Netlib 109 and MIPLIB 185 sweeps:
target/release/milp-bench run --suite netlib --scale equilibrated --workers 4 --out netlib.tsv
target/release/milp-bench run --suite miplib --budget 16 --workers 4 --out miplib.tsv
```

Pass `--settings settings.json` (`{"ablation": {"disabled": [...], "effort_per_mille": {...}}}`
— unknown fields at either level are rejected; integer per-mille map, `1_000` = default, `0` = off)
to ablate any registered rule, cut family, heuristic, or symmetry kind without recompiling. Use
`--timeout` only as an external safety net.

## 3. Diff & Gate

```sh
target/release/milp-bench diff base.tsv cand.tsv --gate-dev        # requires --permutations >= 3
target/release/milp-bench diff base.tsv cand.tsv --gate-netlib     # Netlib exact parity
target/release/milp-bench diff base.tsv cand.tsv --gate-panel      # MIPLIB panel gate
target/release/milp-bench diff base.tsv cand.tsv --gate-miplib     # Full MIPLIB 185 gate
```

## Acceptance Criteria

- Zero `wrong` or `error` verdicts unconditionally (exact rational checking against original MPS).
- Non-regressing solved/incumbent/bounded counts and `DualGapComparison` under the chosen gate.
- Identical `work`, `nodes`, and `pivots` across repeated runs without `--timeout`.
