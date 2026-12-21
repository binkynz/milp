---
name: extend-solver
description: Add a presolve rule, cut separator, primal heuristic, branch rule, search hook, or option cleanly using the solver traits, EnumTable, AblationOverrides, and contract_suite!.
---

# Extending the `milp` Solver

Use the live trait boundaries and de-stuttered crate roots (`milp_presolve::*`, `milp_cuts::*`,
`milp_sym::*`, `milp_heur::*`, `milp_cert::*`, `milp_search::*`) rather than adding ad-hoc hooks,
shadow constants, or Layer-1 knobs. Check `ARCHITECTURE.md` for crate ownership.

## 1. Choose the Right Layer & Trait

- **`PresolveRule` (crate-root re-exports under `milp_presolve`):** Implement `id(&self) -> PresolveRuleId`,
  `cost_class(&self) -> CostClass`, and `run(&self, working, ctx, clock) -> Result<ReductionYield,
  record::PresolveError>`. Credit fixings, bounds, coefficients, removed rows, and implications in
  `ReductionYield` for the continuous ROI `PresolvePacer`. Emit lossless `postsolve::Postsolve`
  entries verified by `replay`.
- **`CutSeparator` + `CutSink` (`milp_cuts::separator`):** Implement `family(&self) -> CutFamily`,
  `phase(&self) -> CutPhase`, and `separate(&self, view, budget, sink, clock) ->
  Result<SeparatorOutcome, CutError>`. Follow `milp-cuts`'s layout (`vub.rs`,
  `pool/{index,obj,select,sync}.rs`, `control/{budget,record,round,tree_policy,types}.rs`,
  `families/*`). Borrow model, structure, and LP snapshot state via `SeparatorView`, honor the
  shared `(remaining_cuts, remaining_nnz, work_cap)` `CutPassBudget`, and emit exact cuts plus
  VIPR premise metadata through `CutSink`.
- **`PrimalHeuristic` + `HeurContext<'_>` (`milp_heur`):** Implement `rule(&self) ->
  Option<RuleFamily>`, `source(&self) -> CandidateSource`, `run(&mut self, input, clock) ->
  Result<HeurOutcome, HeurError>`, and `execute(&mut self, ctx, clock) -> Result<HeurExecResult,
  HeurError>`. Coordinate with `HeurManager` / `HeurScheduler`, `pool::CandidatePool`, and injected
  `&mut dyn SubSolveRunner` (strictly sequential `workers = 1`, `ProofDag`-isolated).
- **`BranchSelector` / `NodeQueue` / `SearchObserver` / `SolveDriver` / `LevelCoordinator`
  (`milp_search`):** Extend branching, node queuing, observation, or lexicographic holds
  (`holds`, `levels`, `tie_passes`) via traits. Never bypass traits with concrete downcasts or add
  `#[cfg(test)]` prod hooks.
- **Options & controls:** Keep Layer-1 `milp::options::Options` minimal caller intent (ask first
  before adding fields). Place continuous internal controls in `milp_model::policy::MipPolicy`
  using data-carrying ADTs (`PolishPolicy`, `IndicatorPresolve`) rather than `Switch` + orphan
  fields.

## 2. Register Completely (Compile-Time + Ratchet Checked)

1. Add the variant to the owning finite enum (`PresolveRuleId`, `CutFamily`, `HeurRuleId`, or
   `SymmetryKind` in `milp_model::ablation`, plus `milp_heur::RuleFamily` for heuristics).
2. Populate every exhaustive `EnumTable<K, V, N>` entry in canonical deterministic order.
3. Wire the component ID into `AblationOverrides` (`disabled` and `effort_per_mille` integer
   per-mille multipliers, `1_000` = default, `0` = off) so it can be ablated via JSON without
   recompiling.
4. Meter every setup, scan, and loop on `DetClock` via `ClockFrame` + `QuantizedCap` (inspect only
   `ClockView`; never remaining global budget or wall-clock time). Use `TrailScope` for infallible
   lexical probes and `DummyClockGuard` for read-only verification probes.
5. Follow Rust 2024 module layout (`foo.rs` + `foo/bar.rs`, zero `mod.rs`), `pub(super)`, zero
   `pub use super::...` shims, Rule-4 imports (`scripts/check_imports.py`), module-qualified
   non-`std` imports (refer to non-`std`/`core`/`alloc` types, enums, and free functions via their
   owning module, e.g. `domain::Bounds`, `foo::Bar`, never bare `use path::Type;`; traits for
   method resolution — prefer `Trait as _` — and macros exempt), new prod files `<= 700` LOC, new
   prod structs `<= 12` fields, and `#![warn(missing_docs)]` clean.

## 3. Verify with Contract & Continuity Tests

1. Add exact-witness property contract tests (using `milp-testkit` `test_model!` /
   `contract_suite!` and matching `crates/<crate>/tests/*_contracts.rs` patterns).
2. Add scaling continuity tests across problem sizes and `K = 1, 2, 3`, plus a doubled-budget
   prefix-determinism test.
3. Propagate invariant failures loudly as typed `Err(...)` (`milp_core::invariant::Error`,
   `milp_simplex::session::InvariantError`) — zero `.ok()` / `unwrap_or_default()` / `let _ =`
   swallowing.
4. Run `python3 scripts/check_arch.py`, `python3 scripts/check_imports.py`,
   `python3 scripts/check_clean_room.py`, `./scripts/dev.sh fast`, and `./scripts/dev.sh canary`.
