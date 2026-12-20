---
name: verify
description: Run the 4-tier milp verification loop (check_arch.py, contract_suite!, canary, full ci.sh, PROPTEST_CASES sweeps, libFuzzer targets, and TLC TLA+ model checking).
---

# Verifying `milp`

Use the lowest tier that catches the risk while iterating, then run full gates before finishing.

## Tier 0 — Inner Loop (`< 5s`)

```sh
python3 scripts/check_arch.py      # DAG, LOC/field ratchets, traits, AblationOverrides, skill sync
./scripts/dev.sh fast              # Fast arch check + targeted contract_suite! and unit tests
```

## Tier 1 — Crate & Integration Suite (`< 30s`)

```sh
./scripts/dev.sh test <crate>      # Single crate under [profile.ci]
cargo nextest run --profile ci --cargo-profile ci -p milp
```

Run `trybuild` compile-fail UI tests normally on the active toolchain (no hardcoded patch-version
skip); inspect `.stderr` diffs deliberately before updating with `TRYBUILD=overwrite`:

```sh
cargo test -p milp-simplex --test compile_fail
```

## Tier 2 — Fetch-Free Canary

```sh
./scripts/dev.sh canary            # Deterministic multilevel + synthetic models + exact check
```

Zero `wrong` or `error` verdicts are allowed; review `--phases-out` diffs for unexpected shifts.

## Tier 3 — Full CI, Deep Fuzzing & Formal Specs

```sh
./scripts/ci.sh --fast             # Hygiene, fmt, clippy, single workspace profile.ci pass
./scripts/ci.sh                    # Full mirror: docs, feature-matrix check, nextest, deny, package
./scripts/tla.sh                   # TLC check across all 5 specs/*.tla
```

Deep property sweeps and structure-aware fuzzing (`fuzz/` hosts 8 `libFuzzer` targets sharing
`milp-testkit`: `mps_parse`, `lp_exact`, `milp_exact`, `cut_validity`, `vipr_verify`,
`presolve_replay`, `parallel_determinism`, `anytime_contract`):

```sh
PROPTEST_CASES=10000 cargo nextest run --profile ci --cargo-profile ci --workspace --all-features
cargo +nightly fuzz run milp_exact -- -max_total_time=300
```

- Never commit opaque `proptest-regressions/` files: promote shrunk counterexamples into named,
  self-contained regression tests.
- Every property test must honor `PROPTEST_CASES` (no hardcoded `with_cases(N)` or `RngSeed::Fixed`).
- Verify clean-room compliance with `python3 scripts/check_clean_room.py` and keep
  `crates/milp-cli/tests/snapshots/` diffs deliberate.
