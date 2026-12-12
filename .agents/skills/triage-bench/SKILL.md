---
name: triage-bench
description: Workflow for bisecting benchmark regressions, algorithmic stalls, or determinism mismatches before tuning any threshold.
---

# Triaging Benchmark Regressions & Stalls

Diagnose regressions from telemetry and exact invariants down to root cause before adjusting any policy threshold.

## 1. Diff Baseline vs. Candidate with `--phases-out`

Capture both 21-column TSV rows and 12-phase deterministic shares (`presolve`, `root_lp`,
`root_cuts`, `root_heuristics`, `node_lp`, `strong_branching`, `tree_cuts`, `propagation_conflict`,
`tree_heuristics`, `sub_mip`, `restart_lex_handoff`, `node_overhead`) on `--suite canary` or the affected `--only` slice:

```sh
target/release/milp-bench run --suite canary --raw-work-limit 200000 \
  --phases-out base-phases.tsv --out base.tsv
target/release/milp-bench diff base.tsv cand.tsv --gate-low-budget
```

Check `heur_lp_raw`, `node_lp_raw`, `other_raw`, `Dual/Primal W/L`, and `geomean_gap_ratio` to
identify which phase expanded or lost progress.

## 2. Isolate the Single Instance & Regime

Re-run the worst regressing instance sequentially (`--workers 1 --threads 1`) and compare via CLI:

```sh
target/release/milp solve path/to/inst.mps.gz --mode auto --budget 16 --json
target/release/milp solve path/to/inst.mps.gz --mode lp --budget 16 --json
```

Use `--settings settings.json` (`effort`, `presolve`, `cuts`, `heuristics`) to isolate whether
presolve, root LP, cuts, heuristics, or tree search caused the change.

## 3. Check Work Honesty, Continuity & Determinism

- **Determinism parity:** Re-run the isolated instance twice without `--time-limit` and verify
  bit-identical `work`, `nodes`, `pivots`, `objective`, and `bound` (and matching doubled-budget prefixes).
- **Work honesty & cliffs:** Confirm no phase executes unpriced `O(N)` setup without `DetClock`
  ticks, speculative probes use `DummyClockGuard`, and `crates/milp-mip/tests/{search,cuts,presolve}.rs`
  continuity tests pass across dimension/cardinality boundaries.

## 4. Profile the Hot Phase & Fix Root Cause

Sample the isolated instance (`CARGO_PROFILE_RELEASE_DEBUG=true` + `perf record`/`perf report`) and
inspect the hot `milp-mip` or `milp-simplex` module. Fix algorithmic complexity, stale caches,
missing structural propagation, or unpriced work at the root (`principled-design`) rather than adding
dimension cutoffs or shifting budget constants, then re-gate with `milp-bench diff` and `./scripts/ci.sh --fast`.
