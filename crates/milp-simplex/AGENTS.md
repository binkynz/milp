# `milp-simplex` Agent Guide

Local invariants for the pure-`i64` simplex LP engine (see root [AGENTS.md](../../AGENTS.md)).

- **Dependency ceiling:** Depend only on `milp-exact` (default) and `milp-core` (default). Never
  introduce `num-bigint`, `num-rational`, or `milp-format` dependencies.
- **Unforgeable proof tokens:** Construct `Farkas`, `DualBound`, `Cutoff`, `Ray`, `Reduced`,
  `PrimalDual`, and `Binding` only through private checked constructors in `src/cert.rs` (and
  `Safe` in `src/bound.rs`). Never bypass verification or wrap them in redundant outer proof
  structs downstream.
- **Deterministic IEEE 754 order:** Preserve exact accumulation order in pricing, residual, and
  factor-solve kernels; break ties by `f64::total_cmp` then canonical index. Never rely on
  non-associative re-ordering or unordered iteration.
- **Loud invariants:** Propagate internal faults via `session::InvariantError` (never silent
  fallbacks, `unwrap()`, `expect()`, or `panic!`).
- **Module & ratchet hygiene:** Rust 2024 layout `foo.rs` + `foo/bar.rs` (zero `mod.rs`),
  `pub(super)` over verbose `pub(in crate::parent)`, zero `pub use super::...` shims, Rule-4
  imports (`scripts/check_imports.py`), zero `#[cfg(test)]` fields or hooks in production structs
  (`cfg_test_prod_hooks = 0`, `untested_subsystems = 0`), and `#![warn(missing_docs)]` clean.
  Keep `compile_fail` UI tests unpinned from a single patch compiler version.
- **Monotonic verification:** Run `./scripts/dev.sh test milp-simplex` and keep new prod files
  `<= 700` LOC and new prod structs `<= 12` fields (decompose borrow-cadence sub-structs rather
  than growing flat or ratcheted state bags).
