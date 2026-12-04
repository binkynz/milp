---
name: fuzz
description: Run deep proptest sweeps, manage cargo-fuzz targets, and preserve deterministic regression seeds in proptest-regressions/.
---

# Fuzzing and Property Testing

`milp` combines seeded `proptest` suites (with committed `proptest-regressions/` seeds) and
optional `cargo fuzz` targets under `fuzz/` (excluded from the root workspace in `Cargo.toml`).

## 1. Deep `proptest` Sweeps

Run the full property-test suite under `[profile.ci]` (release speed with debug assertions and
overflow checks enabled) with an elevated case count:

```sh
PROPTEST_CASES=10000 cargo nextest run --profile ci --cargo-profile ci --workspace --all-features
```

Target a single property suite while iterating:

```sh
PROPTEST_CASES=5000 cargo test --profile ci -p milp-simplex --test properties
PROPTEST_CASES=5000 cargo test --profile ci -p milp-format --test adversarial
PROPTEST_CASES=5000 cargo test --profile ci -p milp-testkit --test testkit
```

## 2. Regression Seeds (`proptest-regressions/`)

- **Never delete `proptest-regressions/` files.** Every committed seed guards a previously found
  edge case and replays deterministically in CI.
- When a deep run discovers a new failure, minimize the failing case, fix the root cause, and
  commit the updated `proptest-regressions/` entry alongside a targeted unit/integration test.

## 3. Running `cargo fuzz` Targets

`fuzz/` is excluded from the main workspace so `libfuzzer-sys` dependencies stay isolated, while the
shared structure-aware harnesses live in `milp-testkit::fuzz` (`mps_parse`, `lp_exact`,
`milp_exact`, `cut_validity`, `vipr_verify`):

```sh
# Replay committed corpus on stable Rust (identical to CI):
cargo nextest run --profile ci --cargo-profile ci -p milp-testkit --test fuzz_corpus

# List cargo-fuzz targets:
cargo +nightly fuzz list

# Time-boxed run (e.g., 5 minutes):
cargo +nightly fuzz run milp_exact -- -max_total_time=300
```

## 4. Oracle Differential Invariants

Every fuzzer or property test over generated LP/MILP instances must assert:
- Exact feasibility and objective equality against `milp-testkit::checker` (and `oracle` for small
  models).
- Bit-for-bit identical trajectories across two fresh solves of the same input.
- Independent VIPR verification (`verify_vipr`) whenever certification is enabled.
