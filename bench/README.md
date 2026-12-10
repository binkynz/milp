# milp-bench

Internal workspace benchmark harness (`publish = false`) for `milp`.

## Suites

- **Netlib + Kennington LP (`--suite netlib`):** 109 LP instances pinned by SHA-256 in
  `bench/manifests/netlib.tsv` and checked against 32-digit published optima.
- **MIPLIB 2017 (`--suite miplib`):** 185 benchmark MILP instances pinned by SHA-256 in
  `bench/manifests/miplib.tsv` with panel filters (`tight-gap`, `no-inc`, `proven`, `near-opt`)
  and independent exact rational MPS solution checking.
- **Multilevel OR (`--suite multilevel`):** 22 deterministically generated multi-objective OR
  instances across 6 families (4 variants each of `block_assign_part`, `fac_cap_minmax`,
  `sparse_bundle_setpack`, and `multi_knap_fixed`, plus 3 variants each of `cond_card_cover` and
  `wide_sparse_assign`; 417–9,020 variables, 2–8 lexicographic levels, requiring no
  download/fetch).
- **Canary (`--suite canary`):** Curated deterministic Tier-1 subset combining 5 fast multilevel
  instances, 10 MIPLIB instances (when `--data <miplib_dir>` is provided), and 10 Netlib LPs
  (when `--netlib-data <netlib_dir>` is provided).

## Commands and Flags

```sh
cargo run --release -p milp-bench -- fetch --suite netlib
cargo run --release -p milp-bench -- fetch --suite miplib

cargo run --release -p milp-bench -- run --suite netlib --workers 4 --out netlib.tsv
cargo run --release -p milp-bench -- run --suite miplib --data path/to/miplib \
  --only near-opt --budget 16 --workers 2 --threads 4 --permutations 3 --out miplib.tsv
cargo run --release -p milp-bench -- run --suite multilevel --raw-work-limit 200000 \
  --workers 2 --threads 4 --permutations 3 --out multilevel.tsv

cargo run --release -p milp-bench -- run --suite canary --data path/to/miplib \
  --netlib-data path/to/netlib --raw-work-limit 200000 --out canary.tsv

cargo run --release -p milp-bench -- diff netlib-base.tsv netlib-cand.tsv --gate-netlib
cargo run --release -p milp-bench -- diff miplib-base.tsv miplib-cand.tsv --gate-panel
cargo run --release -p milp-bench -- diff multilevel-base.tsv multilevel-cand.tsv --gate-low-budget
```

Key flags on `run`:

- `--data <dir>`: directory containing fetched `.mps` / `.mps.gz` fixtures (defaults to `<cache>/<suite>`; MIPLIB directory on `--suite canary`).
- `--netlib-data <dir>`: optional Netlib LP fixture directory when running `--suite canary`.
- `--workers <N>`: outer parallel benchmark worker count (distinct instances in parallel).
- `--threads <M>`: per-instance solver thread count for `miplib` and `multilevel`.
- `--budget <K>`: calibrated deterministic work budget multiplier (default `16`, where `WORK_UNITS_PER_BUDGET_UNIT = 441_706`).
- `--raw-work-limit <W>`: exact per-instance deterministic work-unit limit (mutually exclusive with `--budget`).
- `--phases-out <path>`: optional per-instance 11-phase deterministic work-share export (`.tsv` or `.json`) recording `Presolve`, `RootLp`, `RootCuts`, `RootHeuristics`, `NodeLp`, `StrongBranching`, `TreeCuts`, `PropagationConflict`, `TreeHeuristics`, `SubMip`, and `RestartLexHandoff` shares and raw ticks alongside `heur_lp_raw`, `node_lp_raw`, and `other_raw`.
- `--only`, `--permutations`, `--scale`, `--settings`, `--timeout`, `--out`.

## Output & Regression Gates

Results write a 21-column TSV ledger (`BenchRow` / `BenchAnytime`) recording status, exact verdict,
dual/primal bounds, deterministic work units, nodes, simplex iterations, and anytime progress
(`levels_done`, `has_incumbent`, `root_heur_pct`, `root_lp_pct`, `rel_gap`). Every outcome is
independently checked in exact rational arithmetic; `wrong` or `error` verdicts fail unconditionally.

Paired `diff` regression gates:

- `--gate-netlib`: requires zero new wrong/unsolved outcomes and no loss in exact solved count.
- `--gate-miplib`: requires zero wrong outcomes, no loss in proven/bounded counts, and incumbent
  drop bounded by `--max-inc-drop` (default `0`).
- `--gate-panel`: requires zero wrong outcomes and non-regressing proven/bounded counts (allowing up
  to `--max-inc-drop` lost incumbents, default `1`, when proven count strictly increases or
  `Dual W/L` wins exceed losses and `geomean_gap_ratio < 0.99`).
- `--gate-low-budget`: enforces smooth aggregate low-budget gating across permutations (zero
  wrong/timeout outcomes, no aggregate drop in `has_incumbent` or `levels_done`, and non-regressing
  aggregate optimality gap and deterministic work).
