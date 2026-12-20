# `milp-simplex` Agent Guide

Local invariants for the pure-`i64` simplex LP engine (see root [AGENTS.md](../../AGENTS.md)).

- **Dependency ceiling:** Depend only on `milp-exact` (default) and `milp-core` (default). Never
  introduce `num-bigint`, `num-rational`, or `milp-format` dependencies.
- **Unforgeable `cert` tokens:** Construct `Safe`, `Farkas`, `Ray`, and `Reduced` certificates only
  through private checked constructors inside `src/cert/`. Never bypass verification or wrap them
  in redundant outer proof structs downstream.
- **Deterministic IEEE 754 order:** Preserve exact accumulation order in pricing, residual, and
  factor-solve kernels; break ties by `f64::total_cmp` then canonical index. Never rely on
  non-associative re-ordering or unordered iteration.
- **Clean production structs:** Zero `#[cfg(test)]` fields or hooks in production structs. Expose
  narrow trait or view seams instead, and keep `compile_fail` UI tests unpinned from a single patch
  compiler version.
- **Monotonic verification:** Run `./scripts/dev.sh test milp-simplex` and keep files `<= 700` prod
  LOC (decompose borrow-cadence sub-structs rather than growing flat state bags).
