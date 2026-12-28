# Repository Agent Guide

Start here, then read [ARCHITECTURE.md](ARCHITECTURE.md) and [CONTRIBUTING.md](CONTRIBUTING.md).
The canonical executable source of truth for checks is [justfile](justfile).

## Commands

- `just fast` — clean-room, hygiene, nightly `fmt-check`, single-pass `clippy`, `dylint`, `dylint-test`, `nextest` under `[profile.fast]` (skips `slow_*`/`deep_*` tests; 32 property cases)
- `just verify` — `check-boundaries`, `wasm`, `doc` (`-D warnings`), `deny`
- `just ci` — runs `fast`, `verify`, full `test`, and `examples`
- `just test <crate>` — run tests for a single crate (e.g., `just test milp-core`)
- `just fmt` — format with nightly `rustfmt`

## Five Hard Invariants

1. **Pure safe Rust:** `#![forbid(unsafe_code)]` across every workspace crate; no FFI.
2. **Exact soundness:** Primal feasibility, dual validity, bounds, and certificates must hold over exact rationals (`Rational`), never unverified floating-point arithmetic.
3. **Deterministic execution:** Identical inputs, policy, and worker count produce identical outcomes. No `HashMap`/`HashSet`/`RandomState`, no wall-clock reads (`Instant::now`/`SystemTime::now`), no unseeded randomness. All work budgets use `Work`/`WorkMark`/`Ops`/`BudgetCap`/`StopCap`.
4. **Strict clean-room:** Never mention external or commercial solver names, AI tools/models/vendors or session strings, local filesystem paths, or internal planning identifiers in code, docs, tests, or commits.
5. **Crate & WASM boundaries:** `milp-exact` has zero default deps; `milp` defaults exclude `milp-format`/`serde`/`clap`/`tracing`; library crates must build cleanly on `wasm32-unknown-unknown --no-default-features`.

## Escalation Gates

Stop and request explicit human review before:

- Weakening any lint in `Cargo.toml`, `clippy.toml`, `deny.toml`, or `tools/dylint/`.
- Modifying the 6-crate dependency DAG or adding dependencies to `milp-exact`.
- Changing public API types, certificate formats, or exact-arithmetic rounding rules.
- Altering `justfile` clean-room or hygiene patterns.

## Data Hygiene

- Never commit `.mps`, `.mps.gz`, or `proptest-regressions/` files.
- Keep scratch benchmarks, downloaded datasets, and temporary scripts inside `scratch/`.
- Keep tests deterministic without hardcoded case counts or fixed seeds bypassing runner configuration.
