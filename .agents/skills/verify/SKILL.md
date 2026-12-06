---
name: verify
description: Run the full milp verification matrix (formatting, clippy, rustdoc/doctests across all features, nextest under profile.ci, crate boundaries, cargo-deny, MSRV, and nix flake check).
---

# Verify `milp`

Run the local CI mirror from the workspace root:

```sh
./scripts/ci.sh
```

## Individual Checks

1. **Formatting & lints**

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

2. **Rustdoc & per-feature doctests** (catches broken intra-doc links behind feature flags)

```sh
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features --document-private-items
```

Run `scripts/ci.sh --docs-only` (or the `cargo metadata` loop inside `scripts/ci.sh`) to check
every workspace crate with `--no-default-features` and with each individual feature enabled.

3. **Tests under `[profile.ci]`** (release speed + `debug-assertions` + `overflow-checks`)

```sh
cargo nextest run --profile ci --cargo-profile ci --workspace --all-features
for crate in milp-exact milp-core milp-simplex milp-format milp-lp milp-presolve milp-cuts milp-mip milp; do
  cargo nextest run --profile ci --cargo-profile ci -p "$crate"
done
```

4. **Crate-boundary checks**

Verify normal dependency isolation with `cargo tree`:
- `milp-exact` (default) has zero dependencies.
- `milp-core` (default) does not depend on `num-bigint`, `num-rational`, `milp-simplex`, `milp-format`, or `milp-testkit`.
- `milp-simplex` does not depend on `num-bigint`, `num-rational`, `milp-format`, or `milp-testkit`.
- `milp-format` does not depend on `milp-simplex`, `milp-lp`, `milp-presolve`, `milp-cuts`, `milp-mip`, or `milp-testkit`.
- `milp-presolve` and `milp-mip` have zero direct `milp-simplex` dependencies.
- `milp` (default) does not depend on `milp-format`, `flate2`, `serde`, `clap`, `milp-testkit`, `rayon`, or `tokio`.
- `milp-cli` does not depend on `milp-testkit`, `proptest`, or direct `milp-simplex`.

5. **Advisories, MSRV, and Nix**

```sh
cargo deny check
nix flake check
```

## Updating UI and Snapshot Tests

- Compile-fail UI tests (`crates/milp/tests/compile_fail.rs`,
  `crates/milp-simplex/tests/compile_fail.rs`) run on the pinned toolchain (`1.97.1`). Regenerate
  expected `.stderr` files only on the pinned toolchain:
  ```sh
  TRYBUILD=overwrite cargo test -p milp --test compile_fail
  TRYBUILD=overwrite cargo test -p milp-simplex --test compile_fail
  ```
- CLI help/JSON output snapshots live under `crates/milp-cli/tests/snapshots/` (with volatile
  `wall_ms`, `work`, `nodes`, and `pivots` fields zeroed). Review every `insta` `.snap.new` diff
  before accepting so CLI contract changes are deliberate.
- Verify `README.md` and `crates/milp/README.md` stay identical (`diff -u README.md crates/milp/README.md`).
