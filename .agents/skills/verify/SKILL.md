---
name: verify
description: Run the tiered milp verification matrix (hygiene, formatting, clippy, rustdoc/doctests, nextest under profile.ci, crate boundaries, curated examples, cargo-deny, TLA+, and canary checks).
---

# Verify `milp`

Run the local CI mirror from the workspace root (`./scripts/ci.sh`):

```sh
./scripts/ci.sh --fast       # inner-loop: hygiene, fmt, clippy, single workspace test pass
./scripts/ci.sh --docs-only  # hygiene, workspace rustdoc, and optional-feature doctest matrix
./scripts/ci.sh              # full local CI mirror
./scripts/ci.sh --with-tla   # full local CI plus TLC verification of specs/*.tla
./scripts/ci.sh --with-nix   # full local CI plus `nix flake check`
```

## Individual Checks

1. **Hygiene, formatting & lints**

```sh
diff -u README.md crates/milp/README.md
python3 scripts/check_imports.py
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

2. **Rustdoc & optional-feature doctest matrix**

```sh
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features --document-private-items
cargo test --workspace --doc --all-features
./scripts/ci.sh --docs-only
```

3. **Tests under `[profile.ci]`** (release optimization + `debug-assertions` + `overflow-checks`)

```sh
cargo nextest run --profile ci --cargo-profile ci --workspace --all-features
for crate in milp-exact milp-core milp-simplex milp-format milp-mip milp; do
  cargo nextest run --profile ci --cargo-profile ci -p "$crate"
done
```

4. **7-crate + `bench/` boundary checks**

Verify normal dependency isolation with `cargo tree`:
- `milp-exact` (default) has zero dependencies.
- `milp-core` (default) excludes `num-bigint`, `num-rational`, `milp-simplex`, `milp-format`.
- `milp-simplex` excludes `num-bigint`, `num-rational`, `milp-format`.
- `milp-format` excludes `milp-simplex`, `milp-mip`.
- `milp-mip` (default) excludes `milp-format`.
- `milp` (default) excludes `milp-format`, `flate2`, `serde`, `clap`, `rayon`, `tokio`.
- `milp-cli` excludes `proptest` and direct `milp-simplex`.
- No published crate depends on `milp-cli` or `milp-bench` (`bench/`).

5. **Canary, advisories, MSRV, and UI snapshots**

- Run fast Tier-1 canary checks without external fixtures:
  ```sh
  cargo run --release -p milp-bench -- run --suite canary --raw-work-limit 200000 --out canary.tsv
  ```
- Regenerate `milp-simplex` compile-fail UI `.stderr` files only on the pinned toolchain (`1.97.1`):
  ```sh
  TRYBUILD=overwrite cargo test -p milp-simplex --test compile_fail
  ```
- Review `crates/milp-cli/tests/snapshots/` `.snap.new` diffs deliberately, and run
  `cargo deny check` / `nix flake check` before merging.
