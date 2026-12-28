# milp

A pure safe Rust, deterministic, exact LP and MILP solver.

- **Pure safe Rust:** `#![forbid(unsafe_code)]` across the entire workspace; zero FFI.
- **Exact arithmetic:** Rational simplex, exact bound propagation, and verifiable VIPR-style proof certificates.
- **Deterministic by construction:** Reproducible outcomes across runs for fixed policy and worker count (`W = 1..N`), driven by deterministic work units instead of wall-clock timers.
- **Zero public macros:** Ergonomic, strongly typed builder and query APIs with typed column spaces.
- **WASM-ready:** All five library crates compile cleanly for `wasm32-unknown-unknown --no-default-features`.
- **Rustdoc-first:** Every module documents its invariants and ownership rules under `-D warnings`.

## Workspace Crates

| Crate | Published | Role |
| --- | --- | --- |
| `milp-exact` | Yes | Exact rational arithmetic primitives (zero default dependencies) |
| `milp-core` | Yes | Canonical model IR, typed indices, `Work`/`BudgetCap`, policy |
| `milp-format` | Yes | Problem and certificate format I/O (MPS, LP, VIPR) |
| `milp-simplex` | Yes | Exact/hybrid revised simplex LP solver and dual/Farkas certificates |
| `milp` | Yes | Exact MILP solver (presolve, cuts, symmetry, heuristics, search, certs) |
| `milp-cli` | Yes | Command-line interface with automatic multi-core execution |
| `milp-testkit` | No | Shared generators, property helpers, and certificate verifiers |
| `milp-bench` | No | Reproducible benchmark harness and regression comparison tools |

Additional sub-projects live in `fuzz/` (fuzzing harness), `tools/dylint/` (custom lints), and `examples/wasm/` (WebAssembly demo).

## Quick Start

> The public API is under active construction; the snippet below is marked `ignore` until the API stabilizes.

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
just fast      # clean-room, hygiene, nightly fmt-check, clippy, dylint, nextest
just verify    # crate boundary DAG, wasm32 check, rustdoc (-D warnings), cargo-deny
just ci        # complete CI verification suite
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for system design and [CONTRIBUTING.md](CONTRIBUTING.md) for conventions, naming vocabulary, and custom lint rules.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
