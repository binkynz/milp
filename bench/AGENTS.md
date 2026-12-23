# `bench` Agent Guide

Local rules for `milp-bench` (`publish = false`) sweeps, manifests, and regression gates (see root
[AGENTS.md](../AGENTS.md)).

- **Never commit fixtures:** Do not track `.mps` or `.mps.gz` files in git. Fetch suites into
  `$MILP_BENCH_CACHE` (SHA-256 verified against `bench/manifests/*.tsv`).
- **Build isolation:** Use a dedicated `CARGO_TARGET_DIR` when compiling alongside benchmarks, and
  never run `cargo build` or tests concurrently with wall-time sweeps.
- **Ablate first via JSON:** Before editing solver code for a regression or stall, isolate the
  component with `--settings ablation.json` using the required top-level wrapper
  `{"ablation": {"disabled": [...], "effort_per_mille": {...}}}` (`AblationOverrides`: integer
  per-mille multipliers, `1_000` = default, `0` = off; unknown fields at either level are rejected).
- **Multi-seed gating:** Pass `--permutations >= 3` whenever running `milp-bench diff --gate-dev`
  so permutation noise is quantified before claiming a speedup or regression.
- **Exactness is unconditional:** Any `wrong` or `error` verdict fails the gate immediately, even
  on development panels (`dev-core`, `cut-dev`, `feas-dev`, `near-opt`).
- **Hygiene:** Rust 2024 layout (zero `mod.rs`), zero `HashMap`/`HashSet`, and Rule-4 imports
  (`scripts/check_imports.py`).
