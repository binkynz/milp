# AGENTS.md

Contributor and coding-agent guide for `milp` (`https://github.com/binkynz/milp`). Read
[ARCHITECTURE.md](ARCHITECTURE.md) before modifying crate boundaries or solver invariants.

## Hard Rules

1. **Clean-room & public hygiene (strict):** Never name any external solver, company, private
   project, internal milestone/pass code, or local filesystem path anywhere in code, comments,
   rustdoc, scripts, CI workflows, or commit messages.
2. **Zero `unsafe` and zero panics:** `unsafe_code = "forbid"` workspace-wide. Never use `unwrap`,
   `expect`, `panic!`, `indexing_slicing`, `cast_lossless`, or `checked_conversions` outside tests
   (and avoid slice indexing and lossy casts in tests too). Use `.get(...)`, iterators, and checked
   or saturating arithmetic.
3. **Strict prefix determinism:** Zero `HashMap` or `HashSet` anywhere (use `BTreeMap`, `BTreeSet`,
   sorted `Vec`, or dense index tables). Never read `Instant`, `SystemTime`, or remaining wall-clock
   budget for any algorithmic decision — use deterministic work units only. Break ties by canonical
   index (`f64::total_cmp` then index). Floating point only steers; exact arithmetic certifies.
4. **4-group module-level imports:** Separate import groups by a blank line in this order:
   1. `std`
   2. third-party crates (types may be imported directly, e.g. `BigRational`, `Serialize`)
   3. workspace `milp_*` crates (import the module, not the leaf type, and reference items as
      `module::Type`)
   4. `crate` / `super`
5. **Documentation without a `docs/` directory:** Do not create a `docs/` directory. All 9 published
   crates (`milp`, `milp-exact`, `milp-core`, `milp-simplex`, `milp-format`, `milp-lp`,
   `milp-presolve`, `milp-cuts`, `milp-mip`) enforce
   `#![warn(missing_docs)]` and `#![cfg_attr(docsrs, feature(doc_cfg))]`. Write natural, informative
   `//!` module docs explaining what the module does, key invariants/design choices, and full
   academic citations inline (`Author (Year). Title. Venue.`). Never use `Technique:` or
   `Our design:` prefixes, and never link to nonexistent `docs/` files. Keep `README.md` and
   `crates/milp/README.md` identical.
6. **Pragmatic max-2-level module norm:** Zero `mod.rs` files; use 2-level
   `src/<subsystem>/<module>.rs` (`foo.rs` + `foo/bar.rs`) as the strong default. Keep one
   cohesive concept together in a meaty module, and merge tiny sibling shards rather than
   artificially micro-splitting or adding 3rd-level nesting.
7. **Keep `proptest-regressions/` intact:** Never delete committed `proptest-regressions/` files.
8. **Crate boundaries:** Preserve the dependency boundaries in [ARCHITECTURE.md](ARCHITECTURE.md)
   and enforced by `scripts/ci.sh`:
   - `milp-exact` default has zero external dependencies;
   - `milp-core` default has zero `num-bigint`/`num-rational`/`milp-simplex`/`milp-format`/`milp-testkit`;
   - `milp-simplex` has zero `num-bigint`/`num-rational`/`milp-format`/`milp-testkit`;
   - `milp-format` has zero `milp-simplex`/`milp-lp`/`milp-presolve`/`milp-cuts`/`milp-mip`/`milp-testkit`;
   - `milp-presolve` and `milp-mip` have zero direct `milp-simplex`;
   - `milp` default has zero `milp-format`/`flate2`/`serde`/`clap`/`milp-testkit`/`rayon`/`tokio`;
   - `milp-cli` (`milp` binary: `solve`, `check`, `verify`) has zero `milp-testkit`/`proptest`/direct `milp-simplex`, whereas `milp-bench` (`milp-bench` binary: `fetch`, `run`, `diff`) owns benchmark execution and manifest gating;
   - zero `milp-search` anywhere in the workspace, and no published crate depends on `milp-testkit`, `milp-cli`, or `milp-bench`.
9. **Types, style & formality:** Prefer domain-named two-variant enums over bare `bool` flags and checked newtypes over raw primitives; keep zero permissive `[workspace.lints.clippy]` allows, flat cohesive modules without `foo::bar::Bar` stutter, `<= 4`-sub-struct lifecycle decomposition, `<= 7` function parameters, whole-value construction, and one unambiguous optimization vocabulary.
10. **Commits & changelog:** Use Conventional Commits (`type(scope): subject`, `!` for breaking
    changes). Keep history linear — rebase or cherry-pick only, no merge commits. Record user-visible
    changes under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md).
11. **Generality & anti-shortcut discipline:** Solve bottlenecks generally; never paper over them with
    brittle heuristics or shape blacklists (follow the `principled-design` skill and audit every
    diff threshold explicitly):
    - **No matrix-shape blacklists or rectangular size walls** (e.g., `rows < X && cols > Y`,
      dimension-pinned shape structs, or tests pinning benchmark dimensions). Bound cost with
      continuous `WorkClock` budgets or true algorithmic complexity fixes (`O(nnz)` / watched literals
      / incremental indices), never dimension cutoffs.
    - **No self-destructing count cliffs or silent truncations** (e.g., clearing a table past `K`
      entries or skipping rows past an arbitrary small length). Rank candidates deterministically by
      impact and stop smoothly on a `WorkClock` budget while retaining work already completed.
    - **Fix root representations rather than downstream band-aids:** preserve general structural
      metadata end-to-end instead of reverse-engineering stripped rows downstream.
    - **No unpriced `O(rows)` / `O(cols)` / `O(nnz)` setup loops:** make setup incremental / `O(1)`
      or charge it honestly to `WorkClock`.
    - **No dead knobs, unwired variants, or unexercised config fields:** every new option, variant,
      or constant must have a live production caller and a test verifying it fires.
    - **Parametric continuity tests:** verify new presolve, cut, root-control, and parallel
      mechanisms across a scaling ladder (e.g., small/medium/large dimensions, `K = 1, 2, 3`, mixed
      structures) so hidden truncation cliffs fail immediately.

## Verification

Run the local CI mirror before committing:

```sh
./scripts/ci.sh
./scripts/ci.sh --docs-only   # fast rustdoc + per-feature doctest matrix
./scripts/ci.sh --with-tla    # full local CI plus TLC verification of specs/*.tla
./scripts/ci.sh --with-nix    # full local CI plus `nix flake check`
```

Key local checks covered by CI:

- **Formatting & lints:** `cargo fmt --all --check` and
  `cargo clippy --workspace --all-targets --all-features -- -D warnings`.
- **Docs & feature matrix:** `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features`
  (plus `--document-private-items`), `cargo test --workspace --doc --all-features`, and per-crate /
  per-feature `RUSTDOCFLAGS="-D warnings" cargo doc` + `cargo test --doc` across all 9 published
  crates (`milp-exact`, `milp-core`, `milp-simplex`, `milp-format`, `milp-lp`, `milp-presolve`,
  `milp-cuts`, `milp-mip`, `milp`).
- **Tests:** `cargo nextest run --profile ci --cargo-profile ci --workspace --all-features`
  (release optimization with `debug-assertions = true` and `overflow-checks = true`), followed by
  default-feature tests on all 9 published crates (`-p milp-exact -p milp-core -p milp-simplex -p milp-format -p milp-lp -p milp-presolve -p milp-cuts -p milp-mip -p milp`),
  fuzz corpus replay, and curated runnable examples across all 9 published crates.
- **TLA+ model checking:** `./scripts/tla.sh` verifies all 5 specifications under `specs/`
  (`ClockStackPrefix`, `PoolExecutionLifecycle`, `EpochCoordinator`, `LexHoldAndValidity`,
  `ViprTreeStitching`) with TLC.
- **Packaging & advisories:** `cargo package --list -p <crate>` on each of the 9 publishable
  crates (every tarball ships `src/**`, `Cargo.toml`, `README.md`, `LICENSE-MIT`, `LICENSE-APACHE`,
  and crate `examples/**`, with zero test fixtures or `.mps`/`.mps.gz` files), `cargo deny check`,
  and `nix build` / `nix flake check`.
- **Lockstep releases:** Workspace internal crates use exact `=` pins and publish in dependency
  order: `milp-exact` → `milp-core` → `milp-simplex` → `milp-format` → `milp-lp` →
  `milp-presolve` → `milp-cuts` → `milp-mip` → `milp`.

Use a dedicated `CARGO_TARGET_DIR` when iterating alongside benchmarks, and never run heavy builds
concurrently with wall-time benchmark sweeps. Never track `.mps` or `.mps.gz` fixtures in git.

## Repo-Local Skills

| Skill | Path | When to use |
|---|---|---|
| `verify` | `.agents/skills/verify/SKILL.md` | Full lint, rustdoc/feature matrix, nextest, crate boundaries, MSRV, deny, and Nix checks |
| `bench-netlib` | `.agents/skills/bench-netlib/SKILL.md` | Fetching, running, and regression-gating the 109-instance Netlib + Kennington LP suite |
| `bench-miplib` | `.agents/skills/bench-miplib/SKILL.md` | Fetching, running, and regression-gating the 185-instance MIPLIB 2017 benchmark suite |
| `profile` | `.agents/skills/profile/SKILL.md` | Work-unit and wall-time profiling of LP and MILP bottlenecks without breaking determinism |
| `principled-design` | `.agents/skills/principled-design/SKILL.md` | Audit changes for brittle shortcuts, count cliffs, shape walls, dead knobs, and unpriced loops |
| `fuzz` | `.agents/skills/fuzz/SKILL.md` | Deep `proptest` sweeps, `cargo fuzz` targets, and regression seed minimization |
| `release` | `.agents/skills/release/SKILL.md` | Version bump, changelog cut, dependency-order dry-run publish, and `v*` tag release |
