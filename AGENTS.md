# AGENTS.md

[ARCHITECTURE.md](ARCHITECTURE.md) maps the crates and [CONTRIBUTING.md](CONTRIBUTING.md) covers
style, extending the solver, and releases.

```sh
just fast           # hygiene, format, clippy, workspace tests
just test <crate>   # one crate, including doctests
just ci             # full local CI
just canary         # quick deterministic benchmark against the baseline
just tla            # model-check specs/*.tla
```

## Hard invariants

1. **Exact math certifies; `f64` only steers.** No bound, cut, prune, or solution is accepted on
   floating-point evidence.
2. **Same input, same run.** Order ties by `f64::total_cmp`, then canonical index. Algorithmic code
   reads committed `ClockView` work, never wall-clock time or the remaining budget.
3. **Faults are loud.** Return typed errors such as `milp_core::invariant::Error`. Never hide one
   behind `.ok()`, `unwrap_or_default()`, or `let _ =`. No `unsafe`, unwraps, or panics.
4. **Dependencies point down.** The five leaf crates (`presolve`, `cuts`, `sym`, `heur`, `cert`)
   never depend on each other or on `milp-search`.
5. **Clean room.** Never name external solvers, vendors, or AI tools, and never write local paths or
   planning jargon in files or commit messages.

Ask before adding a dependency, changing the crate graph, adding a public `Options` field, or
editing `specs/*.tla`. Never commit `.mps` files. Use a separate `CARGO_TARGET_DIR` when building
alongside benchmarks.
