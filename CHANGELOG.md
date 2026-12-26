# Changelog

Changes that users of the `milp` library or the `milp` command-line tool will notice. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) as Cargo applies it before 1.0.

## [Unreleased]

### Added

- **Modeling:** `model::Model` with integer, binary, and real variables, operator syntax, the
  `constraint!` macro (including `<=>` biconditional and `<-` reverse indicator arrows), native
  indicator and cardinality constraints, and multiple objectives in priority order. Coefficients can
  be `i64`, `exact::Rational`, or `exact::Decimal`.
- **Ergonomics:** `milp::prelude` for common modeling types and a unified `#[non_exhaustive]`
  `milp::Error` converting from every public error type (including `exact::ScalingError`).
- **Exact solving:** Every reported solution, bound, infeasibility proof, and unbounded ray is
  verified in exact arithmetic and returned as a typed `outcome::Outcome`.
- **Deterministic runs:** The same model and options give the same search and result on any machine,
  unless a wall-clock limit is set.
- **Parallel search:** Solve inline, on dedicated threads, or on a `ThreadPool` you own.
- **Multi-objective solves:** Earlier levels are held exactly or within a relative or absolute
  tolerance. If a level hits a limit, `UnsettledPolicy` decides whether lower levels continue.
- **Options:** Search emphasis, limits on work, time, and memory, a seed, cancellation, and
  overrides for each level.
- **Incremental LP:** `lp::LpModel` and `lp::LpSolver` re-solve from the previous basis and return
  exact duals, Farkas proofs, and rays. `lp::LpExpr` now matches `model::LinearExpr` operator
  ergonomics (note: `le`/`ge`/`eq` now accept `IntoLpRhs` instead of `IntoCoeff`).
- **Callbacks:** `LazyCallback` adds constraints during the search, and `Observer` reports progress.
- **Independent checking:** The `check` module verifies any outcome against the original model.
- **MPS files:** The `mps` feature loads, solves, and checks `.mps` and `.mps.gz` files without
  losing decimal precision.
- **Proof certificates:** The `vipr` feature writes and verifies VIPR 1.0 proofs.
- **Command-line tool:** `milp solve`, `milp check`, and `milp verify`, with `.sol` and `.json`
  solution files and `--json` output.
