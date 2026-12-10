---
name: bench-netlib
description: Fetch, run, and regression-gate the 109-instance Netlib + Kennington exact LP benchmark suite and Netlib canary via milp-bench (`bench/`).
---

# Netlib + Kennington LP Benchmarking

The manifest at `bench/manifests/netlib.tsv` pins 109 Netlib (93) and Kennington (16) LP instances
with SHA-256 digests and 32-digit published optima (Koch 2003).

## 1. Fetch and Verify Instances

Files cache in `$MILP_BENCH_CACHE/netlib` (default `~/.cache/milp/benchmarks/netlib`) and are
SHA-256 verified before and after `emps` expansion:

```sh
cargo run --release -p milp-bench -- fetch --suite netlib
cargo run --release -p milp-bench -- fetch --suite netlib --only afiro,adlittle,kennington
```

## 2. Run Canary or Full Paired Sweep

Avoid concurrent compilation during wall-time sweeps. Build `milp-bench` once first:

```sh
cargo build --release -p milp-bench

# Tier-1 Netlib canary subset (10 representative LPs):
target/release/milp-bench run \
  --suite canary --netlib-data path/to/netlib --only netlib --workers 4 --out canary-netlib.tsv

# Full 109-instance sweep:
target/release/milp-bench run \
  --suite netlib --scale equilibrated --workers 4 --out netlib-cand.tsv
```

Use `--scale none` to ablate equilibration scaling, or `--only <csv>` for targeted LP runs. Every
outcome is checked in exact rational arithmetic against the original MPS model and published optimum.

## 3. Diff, Gate, and Verify

```sh
target/release/milp-bench diff netlib-base.tsv netlib-cand.tsv --gate-netlib
./scripts/ci.sh --fast
```

## Acceptance Criteria

- Zero `wrong` or `error` verdicts (soundness mismatches fail unconditionally).
- Zero loss in `exact` solved count relative to baseline.
- Review shifted geometric mean wall time and pivot/work counts across paired runs.
- Deterministic parity: re-running a single instance without `--timeout` yields identical `work`
  and `pivots`.
