---
name: release
description: Cut a versioned milp release across all 6 published crates in dependency order via tag-gated GitHub Actions Trusted Publishing.
---

# Releasing `milp`

All 6 published workspace crates release together at a single workspace version in dependency order:

1. `milp-exact`
2. `milp-core`
3. `milp-simplex`
4. `milp-format`
5. `milp-mip`
6. `milp`

`milp-cli`, `milp-bench` (`bench/`), and `milp-microbench` (`microbench/`) have `publish = false` and are
never published to crates.io.

## 1. Pre-Release Checklist

1. Ensure the working tree is clean on `main` and `./scripts/ci.sh` passes completely.
2. Verify `README.md` and `crates/milp/README.md` are identical:
   ```sh
   diff -u README.md crates/milp/README.md
   ```
3. Bump `[workspace.package].version` and the 6 `[workspace.dependencies]` versions in root
   `Cargo.toml` from `X.Y.Z-dev` to `X.Y.Z`.
4. Move entries under `## [Unreleased]` in `CHANGELOG.md` into `## [X.Y.Z] - YYYY-MM-DD` (the exact
   header format enforced by `.github/workflows/release.yml`).
5. Run `./scripts/ci.sh` and verify packaging locally:
   ```sh
   cargo package --workspace --allow-dirty --no-verify
   cargo publish --dry-run -p milp-exact
   ```

## 2. Tag and Publish

Commit the version bump (`chore(release): prepare vX.Y.Z`), create an annotated tag, and push only
when explicitly requested by the maintainer:

```sh
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin main vX.Y.Z
```

`.github/workflows/release.yml` automatically runs CI, verifies the version tag and `CHANGELOG.md`
header, exchanges GitHub's OIDC token via `rust-lang/crates-io-auth-action@v1`, and publishes all 6
crates in dependency order while skipping any already published at `<version>`.
