---
name: bench-miplib
description: Fetch, run, and regression-gate the 185-instance MIPLIB 2017 benchmark suite and diagnostic panels via milp bench.
---

# MIPLIB 2017 Benchmarking

The manifest at `bench/manifests/miplib.tsv` pins 185 MIPLIB 2017 benchmark instances with SHA-256
digests, published statuses/values, structural classes (`core`, `mixed`, `free`, `scaling`, `large`),
and diagnostic panels (`tight-gap`, `no-inc`, `proven`).

## 1. Fetch and Verify Instances

Files are cached in `$MILP_BENCH_CACHE/miplib` (default `~/.cache/milp/benchmarks/miplib`):

```sh
cargo run --release -p milp-cli -- bench fetch --suite miplib
# Or fetch only a diagnostic panel:
cargo run --release -p milp-cli -- bench fetch --suite miplib --only tight-gap,proven
```

## 2. Run Panel or Full Calibrated Sweeps

Build the release binary once before running timed sweeps. Calibrated runs use deterministic work
budgets (`--budget 16` by default; each unit equals 441,706 deterministic work ticks):

```sh
cargo build --release -p milp-cli

# Fast panel sweep for iteration:
target/release/milp bench run \
  --suite miplib \
  --only tight-gap,proven \
  --budget 16 \
  --workers 4 \
  --out /tmp/miplib-panel.tsv

# Full 185-instance calibrated sweep:
target/release/milp bench run \
  --suite miplib \
  --budget 16 \
  --workers 4 \
  --out /tmp/miplib-cand.tsv
```

Pass `--settings path/to/settings.json` to test solver configuration overrides without editing code,
and `--timeout <secs>` as an optional per-instance wall-clock safety net.

## 3. Diff and Gate

```sh
target/release/milp bench diff /tmp/miplib-base.tsv /tmp/miplib-cand.tsv --gate-miplib
```

## Acceptance Criteria

- Zero `wrong` or `error` verdicts: every returned primal solution is independently verified in
  exact rational arithmetic against the original MPS model, and dual bounds/optima are checked
  against published MIPLIB bounds.
- No loss in `proven`, `inc` (incumbent found), or `bnd` (finite dual bound) counts on paired runs.
- Any algorithmic change must preserve strict prefix determinism: identical `work`, `nodes`, and
  `pivots` across repeated runs without `--timeout`.
