# milp-bench

Type-composable, panic-fast, deterministic benchmark harness (`publish = false`) for `milp`.

All execution and telemetry are purely deterministic: zero wall-clock reads, zero timeouts, zero
custom error enums, zero `String` errors, zero free functions, and exact rational verification of
every terminal certificate against both the compiled simplex model and the original unscaled
`RawProblem` via `milp_core::check`.

## Library Architecture

Domain types own their invariants and compose strictly downward:

```text
{digest, emps} <- {netlib_gen, reference} <- catalog <- cache <- {ledger, diff} <- lp <- cli
```

- `Digest` — validated 32-byte SHA-256 digest (`of`, `parse`, `matches`, `verify`, `Display`).
- `Emps` — pure-Rust Netlib compressed LP expander (`Emps::expand`).
- `NetlibGen` — pure-Rust expanders for Netlib generator bundles (`qap8`/`qap12`/`qap15`, `truss`, `stocfor3`).
- `KochOptimum` / `NetlibRef` / `MiplibBound` / `BoundViolation` / `Scientific` — validated exact published references and typed comparators.
- `catalog::Netlib` / `catalog::Miplib` / `Selector` — validated catalogs filtered strictly by intrinsic attributes (name, Netlib group, MIPLIB class, or published status).
- `Cache` — SHA-256-verified fixture loader and fetcher (`$MILP_BENCH_CACHE` or `$HOME/.cache/milp/benchmarks`).
- `Ledger` / `Row` / `Shape` / `Counts` / `Diff` / `Flip` / `Violation` / `Gate` — 19-column deterministic TSV ledger and typed paired regression gates.
- `lp::Instance` / `SolveSpec` / `Executor` / `Comparison` / `FileSet` — preparation, parallel deterministic execution, independent certificate verification, comparison, and determinism checks.

## Suites

- **`netlib` (`--suite netlib`):** 143 Netlib LP, Kennington, and infeasible LP instances pinned
  by SHA-256 in `manifests/netlib.tsv` (`netlib`: 98, `kennington`: 16, `infeas`: 29), including
  pure-Rust generator expanders for `qap8`, `qap12`, `qap15`, `stocfor3`, and `truss`.
- **`miplib` (`--suite miplib`):** All 240 MIPLIB 2017 benchmark instances pinned by SHA-256 in
  `manifests/miplib.tsv` with intrinsic status (`opt`/`inf`/`best`), value, and class (`boxing`,
  `core`, `free`, `large`, `mixed`, `scaling`).
  Fetching, verification, and diff gates are ready; `run --suite miplib` panics with an
  unavailability message while the `milp` MILP engine is still a skeleton.
- **`files` (`--suite files`):** Ad-hoc local `.mps` / `.mps.gz` files and directories.

## Commands

```sh
cargo run --release -p milp-bench -- fetch --suite netlib
cargo run --release -p milp-bench -- fetch --suite miplib --only core
cargo run --release -p milp-bench -- run --suite netlib --only kennington --workers 2 --out kennington.tsv
cargo run --release -p milp-bench -- diff base.tsv kennington.tsv --gate-netlib
cargo run --release -p milp-bench -- compare --suite netlib afiro --mode primal-dual
cargo run --release -p milp-bench -- determinism --suite netlib afiro --runs 3 --threads 2
```

## Regression Gates

- `--gate-netlib`: zero `wrong`/`error` rows, zero status or objective flips, no drop in `exact`,
  no paired loss of `exact`, and no regression to `unsolved`.
- `--gate-miplib`: zero `wrong`/`error` rows, zero flips, no drop in `proven` or `bnd`, and
  incumbent drop bounded by `--max-inc-drop` (default `0`).
