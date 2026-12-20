---
name: release
description: Cut a lockstep versioned release across the Option A-Full 13 published crates in dependency order with user-facing CHANGELOG.md validation.
---

# Releasing `milp`

All published crates share one workspace version with exact `=` internal pins and publish in
strict topological order via tag-gated GitHub Actions Trusted Publishing (OIDC).

## Option A-Full Publish Order (13 Crates)

1. `milp-exact`
2. `milp-core`
3. `milp-format`
4. `milp-simplex`
5. `milp-lp`
6. `milp-model`
7. `milp-presolve`
8. `milp-cuts`
9. `milp-sym`
10. `milp-heur`
11. `milp-cert`
12. `milp-search`
13. `milp`

*(During the transition tracked in `docs/arch-v2-plan.md`, publish only the crates present in
`Cargo.toml` and `.github/workflows/release.yml` in the same dependency order.)*

`milp-testkit`, `milp-cli`, `milp-bench` (`bench/`), and `milp-microbench` (`microbench/`) have
`publish = false` and are never published. No leaf crate may `dev-depend` on a sibling or higher
crate.

## Pre-Release Checklist

1. Confirm the tree is clean on `main`, `python3 scripts/check_arch.py` and
   `python3 scripts/check_clean_room.py` pass, and `./scripts/ci.sh --with-tla` is green.
2. Bump `[workspace.package].version` and internal `[workspace.dependencies]` `=` pins in root
   `Cargo.toml` from `X.Y.Z-dev` to `X.Y.Z`.
3. Move `## [Unreleased]` entries in `CHANGELOG.md` into `## [X.Y.Z] - YYYY-MM-DD` (exact header
   checked by `.github/workflows/release.yml`). Include **only user-facing public API, CLI, format,
   certification, or solver-contract changes** — no internal refactors or tuning tweaks.
4. Dry-run packaging and verify no fixtures or `.mps`/`.mps.gz` files enter any tarball:
   ```sh
   cargo package --workspace --allow-dirty --no-verify
   cargo publish --dry-run -p milp-exact
   ```

## Tag & Publish

Commit (`chore(release): prepare vX.Y.Z`), tag, and push only when explicitly requested:

```sh
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin main vX.Y.Z
```

`.github/workflows/release.yml` verifies CI, the version tag, and `CHANGELOG.md`, authenticates
via OIDC, polls the sparse index between crates, and skips any crate already at `<version>`.
