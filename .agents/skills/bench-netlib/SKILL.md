---
name: bench-netlib
description: Fetch, run, and regression-gate the 109-instance Netlib + Kennington exact LP benchmark suite via milp bench.
---

# Netlib + Kennington LP Benchmarking

The manifest at `bench/manifests/netlib.tsv` pins 109 Netlib (93) and Kennington (16) LP instances
with SHA-256 digests and 32-digit published optima (Koch 2003).

## 1. Fetch and Verify Instances

Files are cached in `$MILP_BENCH_CACHE/netlib` (default `~/.cache/milp/benchmarks/netlib`) and
SHA-256 verified both before and after `emps` expansion:

```sh
cargo run --release -p milp-cli -- bench fetch --suite netlib
# Or a subset by instance name or group (`netlib` / `kennington`):
cargo run --release -p milp-cli -- bench fetch --suite netlib --only afiro,adlittle,kennington
```

## 2. Run a Paired Sweep

Avoid running concurrent builds or other heavy workloads during wall-time sweeps. Build the release
binary once first, then run:

```sh
cargo build --release -p milp-cli
target/release/milp bench run \
  --suite netlib \
  --scale equilibrated \
  --workers 4 \
  --out /tmp/netlib-base.tsv
```

Use `--scale none` to ablate equilibration scaling, or `--only <csv>` for focused iteration. Every
instance is independently checked in exact rational arithmetic against both the original MPS model
and the published optimal value.

## 3. Diff and Gate

Compare baseline and candidate TSV ledgers using the Netlib regression gate:

```sh
target/release/milp bench diff /tmp/netlib-base.tsv /tmp/netlib-cand.tsv --gate-netlib
```

## Acceptance Criteria

- Zero `wrong` or `error` verdicts (any soundness mismatch exits non-zero unconditionally).
- No loss in `exact` solved count relative to baseline.
- Review shifted geometric mean wall time and pivot/work counts across all paired instances.
- Confirm deterministic parity: re-running a single instance without `--timeout` produces identical
  `work` and `pivots`.
