# AGENTS.md

Contributor and coding-agent guide for `milp` (`https://github.com/binkynz/milp`). Read
[ARCHITECTURE.md](ARCHITECTURE.md) before modifying crate boundaries or solver invariants.

## Workspace Layout

```text
crates/
  milp-exact/    Exact fixed-width, big-integer, and rational arithmetic (`dixon`, `linear`)
  milp-core/     Unified `DetClock` (`2^20` sub-ticks, `DummyClockGuard`, `QuantizedCap`),
                 immutable `Problem` IR (`Linear`, `Indicator`, `Cardinality`), `check`, `proof`
  milp-simplex/  Consolidated dual simplex LP engine (`session/`, `policy.rs`, `cert/`, `DetClock`)
  milp-format/   MPS, SOL, and VIPR parsing/writing, lowering directly to `milp_core::Problem`
  milp-mip/      Unified MIP engine (`policy`, `kernel`, `lp_bridge`, `presolve`, `symmetry`,
                 `cuts`, `branch`, `heur`, `search`, `cert`)
  milp/          Clean public facade, integration tests, and exact oracles
  milp-cli/      Thin `milp` binary (`solve`, `check`, `verify`)
bench/           Standalone benchmark runner, suite manifests, multilevel generator, and diff gates
microbench/      Criterion microbenchmarks over exact math, simplex kernels, and cut separation
specs/           TLC-verified TLA+ specifications (`ClockStackPrefix`, `PoolExecutionLifecycle`,
                 `EpochCoordinator`, `LexHoldAndValidity`, `ViprTreeStitching`)
fuzz/            Structure-aware `libFuzzer` targets and committed corpus seeds
scripts/         CI, TLA+, import-order, clean-room, and doc-sync checks
```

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
5. **Documentation without a `docs/` directory:** Do not create a `docs/` directory. All 6 published
   library crates (`milp-exact`, `milp-core`, `milp-simplex`, `milp-format`, `milp-mip`, `milp`)
   enforce `#![warn(missing_docs)]` and `#![cfg_attr(docsrs, feature(doc_cfg))]`. Write natural,
   informative `//!` module docs explaining what the module does, key invariants/design choices, and
   full academic citations inline (`Author (Year). Title. Venue.`). Never use `Technique:` or
   `Our design:` prefixes, and never link to nonexistent `docs/` files. Keep `README.md` and
   `crates/milp/README.md` identical.
6. **Uniform 2-level module hierarchy:** Zero `mod.rs` files; enforce a strict uniform 2-level
   module layout `src/<subsystem>.rs` + `src/<subsystem>/<module>.rs` across every crate (zero
   3rd-level nesting). Target ~200–700 lines per file (`> 1,000` lines triggers a split review),
   keeping one cohesive concept together and merging tiny sibling shards rather than artificially
   micro-splitting.
7. **Keep `proptest-regressions/` intact:** Never delete committed `proptest-regressions/` files.
8. **Crate boundaries:** Preserve the dependency boundaries in [ARCHITECTURE.md](ARCHITECTURE.md)
   and enforced by `scripts/ci.sh`:
   - `milp-exact` default has zero external or workspace dependencies;
   - `milp-core` depends only on `milp-exact` (default has zero `num-bigint`/`num-rational`/`milp-simplex`/`milp-format`);
   - `milp-simplex` depends only on `milp-exact` and `milp-core` (zero `num-bigint`/`num-rational`/`milp-format`);
   - `milp-format` depends only on `milp-exact` and `milp-core` (zero `milp-simplex`/`milp-mip`);
   - `milp-mip` depends on `milp-exact`, `milp-core`, and `milp-simplex` (zero `milp-format` normal dependency);
   - `milp` default has zero `milp-format`/`flate2`/`serde`/`clap`/`rayon`/`tokio`;
   - `milp-cli` (`milp` binary: `solve`, `check`, `verify`) depends on `milp` (zero `proptest` or direct `milp-simplex`), whereas standalone `bench/` owns benchmark execution and manifest gating;
   - zero `milp-testkit` or `milp-search` anywhere in the workspace, and no published crate depends on `milp-cli` or `bench/`.
9. **Types, style & formality:** Prefer domain-named two-variant enums over bare `bool` flags and checked newtypes over raw primitives; keep zero permissive `[workspace.lints.clippy]` allows, flat cohesive modules without `foo::bar::Bar` stutter, `<= 4`-sub-struct lifecycle decomposition, `<= 7` function parameters, whole-value construction, and one unambiguous optimization vocabulary.
10. **Commits & changelog:** Use Conventional Commits (`type(scope): subject`, `!` for breaking
    changes). Keep history linear — rebase or cherry-pick only, no merge commits. Record user-visible
    changes under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md).
11. **Generality & anti-shortcut discipline:** Solve bottlenecks generally; never paper over them with
    brittle heuristics or shape blacklists (follow the `principled-design` skill and audit every
    diff threshold explicitly):
    - **No matrix-shape blacklists or rectangular size walls** (e.g., `rows < X && cols > Y`,
      dimension-pinned shape structs, or tests pinning benchmark dimensions). Bound cost with
      continuous `DetClock` budgets or true algorithmic complexity fixes (`O(nnz)` / watched literals
      / incremental indices), never dimension cutoffs.
    - **No self-destructing count cliffs or silent truncations** (e.g., clearing a table past `K`
      entries or skipping rows past an arbitrary small length). Rank candidates deterministically by
      impact and stop smoothly on a `DetClock` budget while retaining work already completed.
    - **Fix root representations rather than downstream band-aids:** preserve general structural
      metadata end-to-end instead of reverse-engineering stripped rows downstream.
    - **No unpriced `O(rows)` / `O(cols)` / `O(nnz)` setup loops:** make setup incremental / `O(1)`
      or charge it honestly to `DetClock`.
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
  per-feature `RUSTDOCFLAGS="-D warnings" cargo doc` + `cargo test --doc` across all 6 published
  library crates (`milp-exact`, `milp-core`, `milp-simplex`, `milp-format`, `milp-mip`, `milp`).
- **Tests:** `cargo nextest run --profile ci --cargo-profile ci --workspace --all-features`
  (release optimization with `debug-assertions = true` and `overflow-checks = true`), followed by
  default-feature tests on all 6 published library crates (`-p milp-exact -p milp-core -p milp-simplex -p milp-format -p milp-mip -p milp`),
  fuzz corpus replay, and curated runnable examples across the published crates.
- **TLA+ model checking:** `./scripts/tla.sh` verifies all 5 specifications under `specs/`
  (`ClockStackPrefix`, `PoolExecutionLifecycle`, `EpochCoordinator`, `LexHoldAndValidity`,
  `ViprTreeStitching`) with TLC.
- **Packaging & advisories:** `cargo package --list -p <crate>` on each of the 6 publishable
  crates (every tarball ships `src/**`, `Cargo.toml`, `README.md`, `LICENSE-MIT`, `LICENSE-APACHE`,
  and crate `examples/**`, with zero test fixtures or `.mps`/`.mps.gz` files), `cargo deny check`,
  and `nix build` / `nix flake check`.
- **Lockstep releases:** Workspace internal crates use exact `=` pins and publish in dependency
  order: `milp-exact` → `milp-core` → `milp-simplex` → `milp-format` → `milp-mip` → `milp`.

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
