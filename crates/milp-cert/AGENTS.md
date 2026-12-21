# `milp-cert` Agent Guide

Local invariants for exact proof DAG construction, leaf dual/Farkas derivation, and VIPR 1.0
emission (see root [AGENTS.md](../../AGENTS.md)). Crate root is de-stuttered (`milp_cert::*`:
`basis`, `dag`, `derive`, `derive_cut`, `emit`, `leaf`, `remap`, `stitch`, and `ViprRecorder`).

- **Dependency hygiene:** Use `milp-format` with `default-features = false, features = ["vipr"]`
  only. Never pull `flate2` or MPS parsing into the certification dependency graph.
- **`ProofSink` scope and disjunction exactness:** Every emitted derivation step must stay anchored
  to a canonical `dag::StepScope` and preserve exact rational assumptions when closing a
  disjunction or combining a gridded cutoff premise.
- **`ProofDag` memory bounds:** Respect the configured `proof_cap` byte budget and use explicit
  iterative stacks for traversal and two-pass emission so deep trees cannot overflow the call stack.
- **Independent verification:** Every certified cut, leaf, and stitched tree proof must pass the
  standalone exact VIPR checker with zero silent fallbacks or unverified premises.
- **Module & ratchet hygiene:** Rust 2024 layout `foo.rs` + `foo/bar.rs` (zero `mod.rs`),
  `pub(super)` over verbose `pub(in crate::parent)`, zero `pub use super::...` shims, Rule-4
  imports (`scripts/check_imports.py`), zero `#[cfg(test)]` fields or hooks in production structs
  (`cfg_test_prod_hooks = 0`, `untested_subsystems = 0`), deterministic `BTreeMap` ordering, and
  `#![warn(missing_docs)]` clean. Keep new prod files `<= 700` LOC and new prod structs `<= 12`
  fields.
