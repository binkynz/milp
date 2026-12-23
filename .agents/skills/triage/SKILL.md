---
name: triage
description: Diagnose benchmark regressions, stalls, or determinism mismatches via ablate-first JSON runs, multi-seed variance checks, --phases-out telemetry, and perf sampling.
---

# Triaging Regressions, Stalls & Hotspots

Separate **algorithmic efficiency** (`DetClock` phase shares, nodes, pivots) from **throughput**
(ns/pivot, ns/node). Diagnose root cause before editing solver code or tuning any control.

## 1. Diff Phase Shares with `--phases-out`

Compare baseline and candidate across the 12 deterministic phases (`presolve`, `root_lp`,
`root_cuts`, `root_heuristics`, `node_lp`, `strong_branching`, `tree_cuts`, `propagation_conflict`,
`tree_heuristics`, `sub_mip`, `restart_lex_handoff`, `node_overhead`):

```sh
target/release/milp-bench run --suite canary --raw-work-limit 200000 \
  --phases-out cand-phases.tsv --out cand.tsv
target/release/milp-bench diff base.tsv cand.tsv --gate-low-budget
```

Identify which phase expanded or lost dual/primal progress (`Dual/Primal W/L`,
`geomean_gap_ratio`, `DualGapComparison`, and incumbent attribution columns).

## 2. Ablate First via JSON

Before modifying Rust, isolate the responsible component with `--settings settings.json`
(`{"ablation": {"disabled": [...], "effort_per_mille": {...}}}`, wrapping `AblationOverrides`:
`disabled` list and `effort_per_mille` integer per-mille map over `PresolveRuleId`, `CutFamily`,
`HeurRuleId`, and `SymmetryKind`; unknown fields are rejected) on the worst regressing instance:

```sh
target/release/milp-bench run --suite miplib --only <instance> \
  --workers 1 --threads 1 --budget 16 --settings ablation.json --out ablated.tsv
```

## 3. Check Multi-Seed Variance & Determinism

- **Permutation noise:** Re-run with `--permutations >= 3` and `--gate-dev` to distinguish real
  algorithmic change from ordering variance.
- **Strict determinism:** Run the isolated instance twice without `--timeout` via `milp solve`
  (`--mode auto` or `--mode lp` with `--json`) and confirm bit-identical `work`, `nodes`,
  `pivots`, `objective`, and `bound`, plus doubled-budget prefix parity.

## 4. Sample Hot Code with `perf`

On an idle machine (never during concurrent builds):

```sh
CARGO_PROFILE_RELEASE_DEBUG=true cargo build --release -p milp-cli
perf record --call-graph dwarf -F 997 -- \
  target/release/milp solve path/to/inst.mps.gz --mode auto --budget 16
perf report --stdio --no-children --percent-limit 1.0
```

Fix root complexity, unpriced setup, stale caches, or missing structural propagation (see
`architecture`), then verify with `./scripts/dev.sh fast` and paired `milp-bench diff`.
