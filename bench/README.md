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
`--permutations <P>`, `--scale`, `--method dual|primal|sifting|auto`, `--settings <json>`,
`--timeout <secs>`, `--phases-out <path>`, `--out <path>`.

## Gates & Telemetry

Every row records 29-column anytime telemetry (`BenchRow`/`BenchAnytime`) and exact rational checks
(`wrong`/`error` fail unconditionally). Columns 22–25 attribute incumbents and columns 26–29 record
integrals and tree-size estimates (`-` when absent; earlier 16-, 21-, 25-, and 27-column files still
parse):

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

Attribution is pure telemetry: recording it charges no work and never steers search.

Paired `diff` gates (`--gate-netlib`, `--gate-miplib`, `--gate-panel`, `--gate-low-budget`,
`--gate-dev`, with optional `--max-inc-drop`, `--budget`, and `--raw-work-limit`) enforce zero
soundness regressions and non-regressing gap/work.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
