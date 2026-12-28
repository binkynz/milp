# milp

A pure safe Rust, deterministic, exact LP and MILP solver.

- **Pure safe Rust:** `#![forbid(unsafe_code)]` across the entire workspace; zero FFI.
- **Exact arithmetic:** 384-bit fixed-width (`Value`) and optional arbitrary-precision (`Rational`) arithmetic, exact bound propagation, and verifiable VIPR 1.0 proof certificates.
- **Deterministic by construction:** Reproducible outcomes across runs for fixed policy and worker count (`W = 1..N`), driven by deterministic work units instead of wall-clock timers.
- **Zero public macros:** Ergonomic, strongly typed builder and query APIs with typed column spaces.
- **WASM-ready:** All five library crates compile cleanly for `wasm32-unknown-unknown --no-default-features`.
- **Rustdoc-first:** Every module documents its invariants and ownership rules under `-D warnings`.
- **MSRV:** Rust `1.88`.

## Workspace Crates

| Crate | Published | Status | Role |
| --- | --- | --- | --- |
| `milp-exact` | Yes | Implemented | Exact fixed-width & optional `bigint` rational arithmetic, `Dyadic`, `Decimal`, and exact sparse linear solver |
| `milp-core` | Yes | Implemented | Canonical model IR, typed indices, `Work`/`BudgetCap`, exact scaling, proof IR & verifier |
| `milp-format` | Yes | Implemented | Exact MPS, `.sol`, and VIPR 1.0 streaming codecs (`fs`, `mps`, `vipr` features) |
| `milp-simplex` | Yes | Implemented | Exact-certified LP solver (presolve, dual, primal, sifting, barrier, crossover) |
| `milp` | Yes | Skeleton | Planned MILP engine (presolve, cuts, symmetry, heuristics, search, API) |
| `milp-cli` | Yes | Skeleton | Planned command-line interface with automatic multi-core execution |
| `milp-testkit` | No | Implemented | Shared IEEE-754 edge alphabets and deterministic multi-scale LP generators |
| `milp-bench` | No | Skeleton | Planned benchmark harness and regression comparison CLI |

Additional sub-projects live in `fuzz/` (libFuzzer targets for MPS and VIPR codecs), `tools/dylint/` (11 custom structural lints), and `examples/wasm/` (WebAssembly demo skeleton).

## Quick Start

> The top-level `milp` public API is under active construction; the snippet below is marked `ignore` until the API stabilizes.

```rust,ignore
use milp::{Model, ObjSense, SolveStatus};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = Model::new(ObjSense::Maximize);
    let x = model.add_integer_var(0, 10, 3)?;
    let y = model.add_integer_var(0, 10, 2)?;
    model.add_le_constraint([(x, 1), (y, 1)], 8)?;

    let solution = model.solve()?;
    assert_eq!(solution.status(), SolveStatus::Optimal);
    Ok(())
}
```

## Development

All repository checks are driven by [justfile](justfile):

```bash
just fast      # clean-room, hygiene, nightly fmt-check, clippy, dylint, dylint-test, nextest
just verify    # crate boundary DAG, wasm32 check, rustdoc (-D warnings), cargo-deny
just ci        # complete CI verification suite
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for system design and [CONTRIBUTING.md](CONTRIBUTING.md) for conventions, naming vocabulary, and custom lint rules.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
