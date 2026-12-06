---
name: release
description: Cut a versioned milp release across all 9 published crates in dependency order via tag-gated GitHub Actions Trusted Publishing.
---

# Releasing `milp`

All 9 published workspace crates release together at a single workspace version in dependency order:

1. `milp-exact`
2. `milp-core`
3. `milp-simplex`
4. `milp-format`
5. `milp-lp`
6. `milp-presolve`
7. `milp-cuts`
8. `milp-mip`
9. `milp`

`milp-testkit`, `milp-bench`, and `milp-cli` have `publish = false` and are never published to crates.io.

## 1. Pre-Release Checklist

1. Ensure the working tree is clean on `main` and `./scripts/ci.sh` passes completely.
2. Verify `README.md` and `crates/milp/README.md` are identical:
   ```sh
   diff -u README.md crates/milp/README.md
   ```
3. Bump `[workspace.package].version` and the 9 `[workspace.dependencies]` versions in root
   `Cargo.toml` from `X.Y.Z-dev` to `X.Y.Z`.
4. Move entries under `## [Unreleased]` in `CHANGELOG.md` into `## [X.Y.Z] - YYYY-MM-DD` (the exact
   header format enforced by `.github/workflows/release.yml`).
5. Run `./scripts/ci.sh` and check packaging locally:
   ```sh
   cargo package --workspace --allow-dirty --no-verify
   ```
   Verify `cargo publish --dry-run -p milp-exact` succeeds cleanly.

## 2. Tag and Publish

Commit the version bump (`chore(release): prepare vX.Y.Z`), create an annotated tag, and push only
when explicitly requested by the maintainer:

```sh
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin main vX.Y.Z
```

`.github/workflows/release.yml` automatically:
1. Runs the full `.github/workflows/ci.yml` workflow on the tagged commit.
2. Verifies `v<version>` matches `milp`'s `Cargo.toml` version and `CHANGELOG.md` has
   `## [<version>] - `.
3. Exchanges GitHub's OIDC token via `rust-lang/crates-io-auth-action@v1` (Trusted Publishing — no
   long-lived crates.io token stored in repository secrets).
4. Checks the crates.io sparse index for each of the 9 crates, skips any already published at
   `<version>`, and publishes the remaining crates in dependency order (`milp-exact` ->
   `milp-core` -> `milp-simplex` -> `milp-format` -> `milp-lp` -> `milp-presolve` ->
   `milp-cuts` -> `milp-mip` -> `milp`).

If a transient crates.io error interrupts a release partway, re-run the workflow on the same tag —
already-published crates are skipped automatically.
