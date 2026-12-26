# Contributing

Run `just` to list every command. You need the Rust toolchain, [`just`](https://just.systems),
`ripgrep`, and `jq`. `cargo-nextest`, `cargo-deny`, and `mold` are used when present, and
`nix develop` provides everything except the linker.

## Before you open a pull request

```sh
just fast             # hygiene, format, clippy, and workspace tests
just test milp-cuts   # one crate, including its doctests
just ci               # everything CI runs except TLA+, MSRV, and Nix
just tla              # model-check specs/*.tla; run after touching clocks, epochs, holds, or proofs
```

Add an entry to `CHANGELOG.md` only when a user of the `milp` library or command-line tool would
notice the change.

## Standards

We follow these published guides rather than house rules:

- [Rust Style Guide](https://doc.rust-lang.org/style-guide/): default `cargo fmt`, no overrides.
- [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/): naming, traits, and docs.
- [TigerStyle](https://tigerstyle.dev): safety first, bounded work, and short functions.
- [Large Rust Workspaces](https://matklad.github.io/2021/08/22/large-rust-workspaces.html): flat
  `crates/` layout.
- [Push Ifs Up And Fors Down](https://matklad.github.io/2023/11/15/push-ifs-up-and-fors-down.html):
  decide once at the caller, then process batches.
- [Parse, Don't Validate](https://lexi-lambda.github.io/blog/2019/11/05/parse-don-t-validate/):
  carry checked facts in types.

In practice:

- **Imports** follow ordinary Rust style. Import types directly, or qualify them with their module
  when that reads better. Let `cargo fmt` order them.
- **Modules** use `foo.rs` with `foo/bar.rs`. Clippy rejects `mod.rs`.
- **Functions** stay under 100 lines. `just lint-fns` lists the ones that do not.
- **Errors** are typed and returned. Unwraps, panics, and unchecked indexing are denied in library
  code, and an internal fault must never become a silent default.
- **Collections** are ordered. `HashMap` and `HashSet` are denied because their iteration order
  would break determinism.
- **Tests** build models with `test_model!` from `milp-testkit`. Do not add `#[cfg(test)]` fields or
  branches to production types.

The solver also has invariants that a reviewer will check on every change. They are listed in
[AGENTS.md](AGENTS.md) and explained in [ARCHITECTURE.md](ARCHITECTURE.md).

## Adding a presolve rule, cut, or heuristic

1. Implement the trait in the crate that owns it.

   | Component | Trait | Crate |
   |---|---|---|
   | Presolve rule | `PresolveRule` | `milp-presolve` |
   | Cut family | `CutSeparator`, emitting through `CutSink` | `milp-cuts` |
   | Primal heuristic | `PrimalHeuristic` | `milp-heur` |

2. Add its ID to the matching enum in `milp_model::ablation` (`PresolveRuleId`, `CutFamily`, or
   `HeurRuleId`), and fill in each `EnumTable` the compiler reports. This also lets a benchmark
   turn it off through `--settings`.
3. Charge every scan and loop to `DetClock`. Decide from committed work, never from the remaining
   budget or the wall clock.
4. Put tuning in `milp_model::policy`. Public `Options` fields express user intent, so discuss new
   ones first.
5. Avoid size cut-offs such as "skip rows longer than K". Spend a budget that scales with the
   expected gain instead.
6. Test exactness with a property test against the `milp-testkit` oracle. Test determinism by
   checking that a doubled budget extends the same event prefix.
7. Compare benchmarks before and after, as described in [bench/README.md](bench/README.md).

## Testing notes

- Property tests honor `PROPTEST_CASES`. For a deep sweep, run `PROPTEST_CASES=10000 just test`.
- Turn a shrunk counterexample into a named regression test. Do not commit `proptest-regressions/`.
- Fuzz with `cargo +nightly fuzz run milp_exact -- -max_total_time=300`. `cargo fuzz list` shows
  the other targets.
- Review `trybuild` changes before accepting them with `TRYBUILD=overwrite`.

## Releasing

The 13 library crates share one version, pin each other exactly, and publish in this order:

`milp-exact` → `milp-core` → `milp-format` → `milp-simplex` → `milp-lp` → `milp-model` →
`milp-presolve` → `milp-cuts` → `milp-sym` → `milp-heur` → `milp-cert` → `milp-search` → `milp`

1. On a clean `main`, run `just ci` and `just tla`.
2. In the root `Cargo.toml`, change `X.Y.Z-dev` to `X.Y.Z` in `[workspace.package]` and in the
   internal dependency pins. Update `crateVersion` in `flake.nix` to match.
3. In `CHANGELOG.md`, move the `Unreleased` entries under `## [X.Y.Z] - YYYY-MM-DD`.
4. Commit, then push the tag `vX.Y.Z`.

The release workflow reruns CI, checks the tag against the version and changelog, and publishes the
crates. It skips any crate already published, so an interrupted release can be rerun.
