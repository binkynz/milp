---
name: profile
description: Profile LP and MILP work-unit and wall-time bottlenecks cleanly while preserving exact verification and strict prefix determinism.
---

# Profiling `milp`

Separate **algorithmic efficiency** (deterministic work units, simplex pivots, branch-and-bound
nodes, cut rounds) from **implementation throughput** (nanoseconds per pivot or node).

## 1. Measure Deterministic Counters First

Run a single instance with structured JSON output so work, nodes, pivots, and wall time are exact:

```sh
cargo build --release -p milp-cli
target/release/milp solve path/to/instance.mps.gz --mode auto --budget 16 --json
```

Use `--mode lp` to isolate pure dual simplex (`milp-lp` / `milp-simplex`) from branch-and-cut (`milp-mip`).
Pass `--vipr path/to/proof.vipr` and verify with `milp verify` to measure certification overhead.

## 2. Wall-Time Micro-Comparison with `hyperfine`

Compare two binaries or settings files on a quiet machine (no concurrent compilation):

```sh
hyperfine --warmup 1 --runs 5 \
  "target/release/milp solve path/to/instance.mps.gz --budget 16"
```

## 3. CPU Sampling with Debug Symbols

Enable DWARF line info in release builds without changing optimization flags:

```sh
CARGO_PROFILE_RELEASE_DEBUG=true cargo build --release -p milp-cli
perf record --call-graph dwarf -F 997 -- \
  target/release/milp solve path/to/instance.mps.gz --budget 16
perf report --stdio --no-children --percent-limit 1.0
```

## 4. Determinism & Exactness Guardrails

After any performance change:
- Confirm zero `unsafe` and zero `HashMap`/`HashSet`.
- Confirm no decision reads `Instant`, `SystemTime`, or remaining time.
- Re-run the profiled instance twice and verify identical `work`, `nodes`, `pivots`, `objective`,
  and `bound`.
- Run `./scripts/ci.sh` and paired `milp-bench diff` gates before keeping the change.
