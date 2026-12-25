# milp-bench

Standalone workspace benchmark harness (`publish = false`) for `milp`.

## Suites

- **`netlib` (`--suite netlib`):** 109 Netlib + Kennington LPs pinned by SHA-256 in
  `bench/manifests/netlib.tsv` and checked against 32-digit published optima (`--scale equilibrated|none`).
- **`miplib` (`--suite miplib`):** 185 MIPLIB 2017 instances pinned by SHA-256 in
  `bench/manifests/miplib.tsv` with panel filters (`tight-gap`, `no-inc`, `proven`, `near-opt`) and exact MPS checks.
- **`multilevel` (`--suite multilevel`):** 22 deterministically generated multi-objective OR models
  across 6 families (2–8 lexicographic levels, no fetch required).
- **`canary` (`--suite canary`):** Curated deterministic Tier-1 subset (5 multilevel models, plus
  10 MIPLIB with `--data` and 10 Netlib with `--netlib-data`).

## Commands

```sh
cargo run --release -p milp-bench -- fetch --suite miplib --only tight-gap,proven
cargo run --release -p milp-bench -- run --suite canary --raw-work-limit 200000 --phases-out phases.tsv --out canary.tsv
cargo run --release -p milp-bench -- run --suite miplib --data path/to/miplib --budget 16 --workers 4 --out miplib.tsv
cargo run --release -p milp-bench -- diff miplib-base.tsv miplib-cand.tsv --gate-panel
```

Key `run` flags: `--data <dir>`, `--netlib-data <dir>`, `--only`, `--workers <N>`, `--threads <M>`,
`--budget <K>` (`441,706` work units/budget unit), `--raw-work-limit <W>`, `--node-limit <N>`,
`--permutations <P>`, `--scale`, `--method dual|primal|sifting|auto`, `--settings <json>`
(not with `--suite netlib`), `--timeout <secs>`, `--phases-out <path>`, `--out <path>`.

## Gates & Telemetry

Every row records 31-column anytime telemetry (`BenchRow`/`BenchAnytime`) and exact rational checks
(`wrong`/`error` fail unconditionally). Columns 22–25 attribute incumbents, columns 26–29 record
integrals and tree-size estimates, and columns 30–31 record constraint-matrix sparsity (`-` when
absent; earlier 16-, 21-, 25-, 27-, and 29-column files still parse):

| Column | Meaning |
|---|---|
| `first_inc_source` | Producer of the first verified incumbent: `node_lp` (integral relaxation), `start` (warm start), `caller`, or the heuristic rule name (for example `feasibility_jump`, `dive_guided`, `rins`) |
| `first_inc_stage` | Stage that found it: `pre_lp`, `root_lp`, `root_cuts`, `root_heuristics`, `tree`, or `sub_mip` |
| `first_inc_work` | Cumulative deterministic work units at which it was verified (compare with `work`) |
| `final_inc_source` | Producer of the final reported incumbent (same vocabulary as `first_inc_source`) |
| `gap_integral` | Primal-dual gap integral over the work budget (`integral::Integrals::gap`) |
| `primal_integral` | Primal gap integral against the published value (`integral::Integrals::primal`) |
| `tree_progress_final` | Final estimated tree progress (`estimate::TreeEstimate::progress_final`) |
| `tree_estimate_error` | Tree-size estimate error (`estimate::TreeEstimate::error`) |
| `nnz` | Total non-zero coefficients in the unscaled constraint matrix |
| `max_col_nnz` | Maximum non-zero entries in any single column of the constraint matrix |

Attribution is pure telemetry: recording it charges no work and never steers search.

Paired `diff` gates (`--gate-netlib`, `--gate-miplib`, `--gate-panel`, `--gate-low-budget`,
`--gate-dev`, with optional `--max-inc-drop`, `--budget`, and `--raw-work-limit`) enforce zero
soundness regressions and non-regressing gap/work.

## Published Baselines

Snapshot baselines in `bench/baselines/` (128 KB total, zero `.mps`/`.mps.gz` fixtures) were
captured at commit `e0ed20bb` on an AMD Ryzen 9 9900X reference machine. Columns `status`,
`verdict`, `check`, `work`, `nodes`, `pivots`, `rel_gap`, `gap_integral`, and `primal_integral`
are deterministic and reproducible across CPUs; `wall_ms` is reference hardware telemetry only and
is never used as a cross-machine CI gate. Baselines are refreshed at milestone checkpoints rather
than on every commit.

| Baseline | Suite / Slice | Command Flags | Summary | Reference Wall |
|---|---|---|---|---|
| `netlib.tsv` | 109 Netlib + Kennington | `--suite netlib --method auto --workers 1` | `109/109 exact`, `0 wrong` | `16.21 s` |
| `miplib.tsv` (+ `miplib-phases.tsv`) | 185 MIPLIB 2017 | `--suite miplib --budget 16 --workers 4` | `9 proven`, `130 inc`, `182 bnd`, `0 wrong`, `gap_integral=0.7764`, `primal_integral=0.6575` | `205.35 s` |
| `miplib.tsv` *(holdout slice)* | 134 (`m185 \ (dev-core ∪ cut-dev ∪ feas-dev)`) | *(filtered from `miplib.tsv`)* | `96 inc`, `131 bnd`, `0 wrong`, `gap_integral=0.8393`, `primal_integral=0.7093` | — |
| `multilevel.tsv` (+ `multilevel-phases.tsv`) | 22 generated multi-objective models | `--suite multilevel --budget 16 --workers 4` | `11 proven`, `22 inc`, `22 bnd`, `49 levels_done`, `0 wrong` | `10.23 s` |
| `canary.tsv` (+ `canary-phases.tsv`) | 5 fetch-free canary models | `--suite canary --raw-work-limit 200000` | `2 proven`, `5 inc`, `5 bnd`, `7 levels_done`, `0 wrong` | `0.17 s` |

The 134-instance holdout slice is excluded from routine development tuning so progress reported on
`dev-core`, `cut-dev`, and `feas-dev` can be audited for out-of-sample generalization.

To reproduce and diff against the published baselines:

```sh
cargo run --release -p milp-bench -- fetch --suite netlib
cargo run --release -p milp-bench -- fetch --suite miplib
cargo run --release -p milp-bench -- run --suite netlib --method auto --workers 1 --out netlib.tsv
cargo run --release -p milp-bench -- diff bench/baselines/netlib.tsv netlib.tsv --gate-netlib
cargo run --release -p milp-bench -- run --suite miplib --budget 16 --workers 4 --out miplib.tsv
cargo run --release -p milp-bench -- diff bench/baselines/miplib.tsv miplib.tsv --gate-miplib
cargo run --release -p milp-bench -- run --suite multilevel --budget 16 --workers 4 --out multilevel.tsv
cargo run --release -p milp-bench -- diff bench/baselines/multilevel.tsv multilevel.tsv
cargo run --release -p milp-bench -- run --suite canary --raw-work-limit 200000 --out canary.tsv
cargo run --release -p milp-bench -- diff bench/baselines/canary.tsv canary.tsv
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
