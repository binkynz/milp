# Changelog

All notable changes to the `milp` workspace crates. All published crates release together at one
workspace version. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the crates follow [Semantic Versioning](https://semver.org/) as Cargo applies it before 1.0.

## [Unreleased]

### Changed

- `refactor(facade)`: unified `milp::exact::Rational` and `milp::solve::Value` into a single
  canonical `exact::Rational` with a fast 128-bit reduced-fraction path and transparent
  arbitrary-precision promotion.
- `refactor(lp)`: removed redundant `Lp*` prefixes in `milp::lp` (`Status`, `Outcome`, `Error`,
  `Ray`) and added `Model::to_lp_solver` / `Model::into_lp_solver` with `Solver::var_for` and
  `Solver::row_for` handle mapping.
- `refactor(facade)`: trimmed domain-specific `options` (`PostPolish`, `TieBudget`), `solve`
  (`PolishHook`, `PolishContext`), and `lazy` (`LazyCapabilities`, `LazyLockDirection`) hooks
  from the public `milp` facade while keeping calibrated defaults internally.
- `refactor(core)`: collapsed tiny sibling shards in `milp-core` (`lp/{hold,trail,accounting}.rs`
  and `cut/{separation,node}.rs`) to maintain a pragmatic max-2-level module layout.

### Added (`0.1.0-dev`)

- `milp-exact`: zero-dependency exact fixed-width wide integers, unbounded big integers, exact
  `Rational` and `Decimal` arithmetic, Dixon $p$-adic linear system solving, and optional `bigint`
  interoperability.
- `milp-simplex`: exact-certified, deterministic bounded-variable dual simplex LP engine with sparse
  LU factorization, dual steepest-edge pricing, equilibration scaling, trailed bound tightening,
  exact primals/duals, Farkas infeasibility proofs, and unbounded recession rays.
- `milp-format`: `.mps` and `.mps.gz` reader/writer, exact rational boxing/scaling/snapping, and
  optional `vipr` VIPR 1.0 proof formatting and independent verification.
- `milp-core`: canonical MILP model, reversible domain/bound trail, node LP wrapper, deterministic
  work budgets, exact presolve/postsolve, exact cutting-plane separation, and exact continuous
  completion.
- `milp-search`: deterministic branch-and-cut search, conflict analysis, primal heuristics,
  lexicographic multi-objective orchestration, exact proof ledgers, and optional `serde` reporting.
- `milp`: caller-facing facade crate with unified LP/MILP modeling (`model`), incremental
  warm-started LP (`lp`), deterministic lazy constraints (`lazy`), transparent options (`options`),
  six runnable examples, and opt-in `vipr`, `mps`, and `num-rational-interop` features.
- `milp-testkit` and `milp-cli` *(unpublished)*: independent exact LP/MILP/MPS checkers,
  brute-force oracle, seeded generators, Netlib+Kennington (109) and MIPLIB 2017 (185) SHA-256
  manifests, and the `milp` CLI (`solve`, `check`, `verify`, `bench`).
- Native Nix flake (`flake.nix`, `.envrc`), GitHub Actions workflows (`ci.yml`, `stress.yml`,
  `release.yml`), and local CI mirror (`scripts/ci.sh`).
- Structure-aware `cargo-fuzz` workspace (`fuzz/` with `mps_parse`, `lp_exact`, `milp_exact`,
  `cut_validity`, and `vipr_verify`), 30 committed regression seeds (`fuzz/corpus/*`) replayed on
  stable Rust via `crates/milp-testkit/tests/fuzz_corpus.rs`, and Criterion microbenchmarks
  (`benches/` covering `exact_math`, `simplex_kernels`, and `cut_separation`).
