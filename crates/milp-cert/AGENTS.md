# `milp-cert` Agent Guide

Local invariants for exact proof DAG construction, leaf dual/Farkas derivation, and VIPR 1.0
emission (see root [AGENTS.md](../../AGENTS.md)).

- **Dependency hygiene:** Use `milp-format` with `default-features = false, features = ["vipr"]`
  only. Never pull `flate2` or MPS parsing into the certification dependency graph.
- **`ProofSink` scope and disjunction exactness:** Every emitted derivation step must stay anchored
  to a canonical `StepScope` and preserve exact rational assumptions when closing a disjunction or
  combining a gridded cutoff premise.
- **`ProofDag` memory bounds:** Respect the configured `proof_cap` byte budget and use explicit
  iterative stacks for traversal and two-pass emission so deep trees cannot overflow the call stack.
- **Independent verification:** Every certified cut, leaf, and stitched tree proof must pass the
  standalone exact VIPR checker with zero silent fallbacks or unverified premises.
- **Clean production structs:** Zero `#[cfg(test)]` fields or hooks in production structs. Expose
  narrow views or seams instead, and keep files `<= 700` prod LOC with deterministic `BTreeMap`
  ordering.
