# Architecture

This document gives a bird's-eye map of `milp`: how the workspace crates fit together, where the
exact-vs-floating-point boundary lives, and which invariants hold everywhere. Detailed module
designs and academic citations live directly in each module's `//!` documentation rather than a
separate `docs/` tree.

## Crate Dependency Graph

```text
milp-exact (zero default deps; optional `bigint`)
   ├──▶ milp-simplex (exact-certified dual simplex LP engine)
   │       └──▶ milp-core (MIP model, node LP, trail, presolve, cuts, completion)
   │               └──▶ milp-search (heuristics, branch-and-cut, lex, certificates)
   │                       └──▶ milp (public facade; `mps`/`vipr`/`num-rational-interop` opt-in)
   └──▶ milp-format (MPS reader/writer, exact rational scaling, VIPR 1.0 codec/verifier)
           ▲
           └── optional (`mps` / `vipr`) in `milp`

Unpublished workspace crates (`publish = false`):
  milp-testkit  exact LP/MILP/MPS checkers, brute-force oracle, generators, benchmark manifests
  milp-cli      `milp` binary (`solve`, `check`, `verify`, `bench`)
```

Published crates release together at a single workspace version (exact `=` internal pins) in
dependency order (`milp-simplex` dev-depends on `milp-format`):
`milp-exact`, `milp-format`, `milp-simplex`, `milp-core`, `milp-search`, `milp`.

## Crate Codemap

- **`milp-exact`**: Fixed-width wide integer arithmetic (`wide`), unbounded big integers (`vast`),
  exact `Rational` and `Decimal` values, and Dixon $p$-adic exact linear system solving (`dixon`).
  Default features have zero external dependencies; `bigint` bridges to `num-bigint`/`num-rational`.
- **`milp-simplex`**: Bounded-variable dual simplex LP engine over integer data. Maintains a sparse
  LU basis factorization (`factor`), dual steepest-edge pricing (`dual`), trailed bound tightening
  (`trail`), equilibration scaling (`scale`), and exact primal/dual/Farkas/ray verification
  (`exact`, `certificate`, `ray`). Never depends on `num-bigint` or `milp-format`.
- **`milp-format`**: Fixed-field and free-format `.mps` / `.mps.gz` parsing and writing (`mps`),
  exact rational boxing/scaling/snapping (`entry`, `instance`), and optional VIPR 1.0 certificate
  formatting and independent verification (`vipr`). Independent of both LP and MILP solvers.
- **`milp-core`**: Canonical MILP problem representation (`model`), reversible domain-and-bound
  trail (`space`), node LP wrapper (`lp`), deterministic work accounting (`control`), exact presolve
  reductions and postsolve (`presolve`), exact cutting-plane separation (`cut`), exact continuous
  completion (`completion`), and certificate primitives (`certificate`).
- **`milp-search`**: Deterministic branch-and-cut search (`tree`, `node`, `branch`, `conflict`),
  primal heuristics (`heur`, `portfolio`, `formation`, `member`), lexicographic multi-objective
  orchestration (`lex`), proof ledger and VIPR assembly (`ledger`, `certificate`, `refute`), and
  reproducible settings/reporting (`settings`, `report`, `bundle`).
- **`milp`**: Caller-facing facade exposing `model`, `lp`, `exact`, `options`, `solve`, `lazy`,
  `certificate`, and optional `mps`. Pure linear programs dispatch directly to `milp-simplex` with
  no branch-and-bound overhead. Default features exclude `milp-format`, `flate2`, `serde`, and
  `clap`.
- **`milp-testkit`** *(unpublished)*: Independent exact LP/MILP/MPS checkers (`checker`), small-N
  brute-force oracle (`oracle`), seeded random generators (`generator`), and Netlib/MIPLIB manifest
  loaders, `emps` expander, and published-bound comparators (`manifest`).
- **`milp-cli`** *(unpublished)*: `clap`-based `milp` binary providing `solve`, `check`, `verify`,
  and `bench` (`fetch`, `run`, `diff`).

## Core Invariants

### 1. Exact-vs-Steering Boundary

Floating-point arithmetic (`f64`) is strictly advisory: it steers pricing weights, LU pivot choice,
cut scoring, branching pseudocosts, and primal heuristic candidates. It never certifies a claim.
Every primal solution, dual bound, cut validity check, Farkas infeasibility proof, unbounded
recession ray, fathoming step, and VIPR derivation step rests on exact integer or rational
arithmetic. If floating-point steering stalls or loses accuracy, the solver falls back to exact
verification or exact Dixon/rational reconstruction rather than returning an uncertified answer.

### 2. Strict Prefix Determinism

Given identical inputs and options without a wall-clock `TimeLimit`, every run executes the exact
same sequence of pivots, cuts, heuristics, and search nodes on every machine:

- Zero `HashMap` or `HashSet` anywhere in the workspace; use `BTreeMap`, `BTreeSet`, sorted `Vec`,
  or dense typed index tables.
- Ties break by canonical index; floating-point sorts order by `f64::total_cmp` followed by the
  canonical index.
- Algorithmic decisions never inspect `Instant`, `SystemTime`, or remaining wall-clock budget. All
  effort limits, restarts, cut rounds, and heuristic cadences are driven solely by deterministic
  work counters (`milp_core::control::work`). Wall-clock `TimeLimit` is strictly an external abort.

### 3. Memory Safety, Panic Freedom, and Typed Invariants

- `#![forbid(unsafe_code)]` across the entire workspace.
- Workspace clippy denies `unwrap_used`, `expect_used`, `panic`, `indexing_slicing`,
  `cast_lossless`, and `checked_conversions`. Library code uses `.get(...)`, iterators, and checked
  or saturating arithmetic so untrusted inputs cannot panic or silently wrap.
- Public enums, options, and outcomes are `#[non_exhaustive]`. Domain-named enums replace boolean
  flags, and checked newtypes keep invalid parameters unrepresentable.

### 4. Crate Boundaries and Feature Isolation

Each layer enforces strict dependency hygiene checked in CI via `cargo tree`:

- `milp-exact` (default) has zero external dependencies.
- `milp-simplex` depends only on `milp-exact` and `thiserror`.
- `milp-format` never depends on `milp-simplex`, `milp-core`, or `milp-search`.
- `milp-core` and `milp-search` never depend on `milp-format` or `milp-testkit`.
- `milp` default features never pull `milp-format`, `flate2`, `serde`, `clap`, or `milp-testkit`.

### 5. Documentation and Module Layout

- **Zero `docs/` directory**: Every module starts with natural, informative `//!` documentation
  covering what the module does, its invariants and design trade-offs, and full academic citations
  inline (`Author (Year). Title. Venue.`). All 6 published crates enable `#![warn(missing_docs)]`
  and `#![cfg_attr(docsrs, feature(doc_cfg))]`.
- **Pragmatic max-2-level modules**: Zero `mod.rs` files; submodules use Rust 2018+
  `src/<subsystem>/<module>.rs` (`foo.rs` + `foo/bar.rs`) as the strong default with a maximum
  nesting depth of two. Cohesive concepts stay together in meaty files, merging tiny sibling shards
  rather than artificially micro-splitting or introducing 3rd-level nesting.
- **Preserved regression seeds**: `proptest-regressions/` directories are committed and kept intact
  so discovered counterexamples remain permanent regression checks.

## Testing, Fuzzing, and Benchmarking

- **Profile `ci`**: Integration and property tests run under `[profile.ci]` (release optimization
  with `debug-assertions = true` and `overflow-checks = true`) so exact-arithmetic invariants and
  integer-overflow guards are checked at full solver throughput.
- **Structure-aware fuzzing**: `fuzz/` (excluded from the root workspace) defines 5 `libFuzzer`
  targets (`mps_parse`, `lp_exact`, `milp_exact`, `cut_validity`, `vipr_verify`) backed by
  `milp_testkit::fuzz`. Committed binary regression seeds live in `fuzz/corpus/<target>/*.bin`
  and are replayed deterministically in CI by `crates/milp-testkit/tests/fuzz_corpus.rs`.
- **Microbenchmarks & published suites**: `benches/` provides deterministic Criterion benchmarks
  for exact math, simplex kernels, and cut separation. Macro benchmarks run through `milp bench`
  against SHA-256-pinned manifests in `bench/manifests/{netlib,miplib}.tsv` without tracking any
  `.mps` or `.mps.gz` fixtures in the repository.
- **Packaging**: Each of the 6 published crate directories carries its own `README.md` (doctested
  via `#[cfg(doctest)]`), `LICENSE-MIT`, and `LICENSE-APACHE`, and specifies an explicit `include`
  list in `Cargo.toml` so published `.crate` tarballs ship zero test fixtures.
