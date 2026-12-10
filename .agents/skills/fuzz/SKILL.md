---
name: fuzz
description: Run deep proptest sweeps, manage cargo-fuzz targets, and preserve deterministic regression seeds in proptest-regressions/.
---

# Fuzzing and Property Testing

`milp` combines seeded `proptest` suites (with committed `proptest-regressions/` seeds) and
structure-aware `cargo fuzz` targets under `fuzz/` (excluded from the root workspace in `Cargo.toml`).

## 1. Deep `proptest` Sweeps

Run the full property-test suite under `[profile.ci]` (release optimization with debug assertions
and overflow checks enabled) with an elevated case count:

```sh
PROPTEST_CASES=10000 cargo nextest run --profile ci --cargo-profile ci --workspace --all-features
```

Target a single property suite while iterating:

```sh
PROPTEST_CASES=5000 cargo test --profile ci -p milp-simplex --test properties
PROPTEST_CASES=5000 cargo test --profile ci -p milp-format --test adversarial
PROPTEST_CASES=5000 cargo test --profile ci -p milp-mip --test search
```

## 2. Regression Seeds (`proptest-regressions/`)

- **Never delete `proptest-regressions/` files.** Every committed seed guards a previously found
  edge case and replays deterministically in CI.
- When a deep run discovers a new failure, minimize the failing case, fix the root cause, and
  commit the updated `proptest-regressions/` entry alongside a targeted unit/integration test.

## 3. Running `cargo fuzz` Targets

`fuzz/` defines five structure-aware targets (`mps_parse`, `lp_exact`, `milp_exact`,
`cut_validity`, `vipr_verify`) with committed binary corpus seeds under `fuzz/corpus/<target>/`:

```sh
cargo +nightly fuzz list
cargo +nightly fuzz run milp_exact -- -max_total_time=300
```

## 4. Oracle Differential Invariants

Every fuzzer or property test over generated LP/MILP instances must assert:
- Exact feasibility and objective equality against `milp_core::check` / `milp::check`.
- Bit-for-bit identical trajectories across repeated solves and doubled `DetClock` budgets.
- Independent VIPR verification (`verify_vipr`) whenever certification is enabled.
