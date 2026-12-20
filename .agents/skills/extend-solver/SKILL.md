---
name: extend-solver
description: Add a presolve rule, cut separator, primal heuristic, branch rule, search hook, or option cleanly using arch/v2 traits, EnumTable, AblationOverrides, and contract_suite!.
---

# Extending the `milp` Solver (`arch/v2`)

Use the live trait boundaries rather than adding ad-hoc hooks, shadow constants, or Layer-1 knobs.
Check `ARCHITECTURE.md` for crate ownership and `docs/arch-v2-plan.md` for current stage status.

## 1. Choose the Right Layer & Trait

- **`PresolveRule` (`milp-presolve`):** Implement `id() -> PresolveRuleId`,
  `cost_class() -> CostClass`, and `run(model, log, budget, clock) -> Result<ReductionYield,
  PresolveError>`. Credit fixings, bounds, coefficients, removed rows, and implications in
  `ReductionYield` for the continuous ROI `PresolvePacer`. Emit lossless `PostsolveLog` entries
  verified by replay.
- **`CutSeparator` + `CutSink` (`milp-cuts`):** Implement `family() -> CutFamily`,
  `phase() -> CutPhase`, and `separate(view, budget, sink, clock) -> Result<SeparatorOutcome,
  CutError>`. Borrow `CompiledModel` + `StructuralIndex` + `LpSnapshot` directly, honor the shared
  `(remaining_cuts, remaining_nnz, work_cap)` `CutPassBudget`, and emit exact `Certified<Cut>`
  plus VIPR premise metadata via `CutSink`.
- **`PrimalHeuristic` + `HeurContext` (`milp-heur`):** Implement `id() -> HeurId`,
  `trigger() -> HeurTrigger`, and `run(ctx, clock) -> Result<HeurOutcome, HeurError>`. Execute
  inside the unified ROI `HeurManager` using `SolutionPool`, `PseudocostView`,
  `&mut dyn ExactLpRelaxation`, and injected `&mut dyn SubSolveRunner` (strictly sequential
  `workers = 1`, `ProofDag`-isolated).
- **`BranchRule` / `Frontier` / `SearchHook` (`milp-search`):** Consume `BranchView<'_>` or typed
  hook contexts (`RelaxationCtx`, `CandidateCtx`, `BranchingCtx`, `ProgressCtx`). Never bypass
  traits with concrete downcasts or add `#[cfg(test)]` prod hooks.
- **Options & controls:** Keep Layer-1 `milp::Options` minimal caller intent (ask first before
  adding fields). Place continuous internal controls in `EngineProfile` using data-carrying ADTs
  (no `Switch` + orphan fields).

## 2. Register Completely (Compile-Time + Ratchet Checked)

1. Add the variant to the owning finite enum (`PresolveRuleId`, `CutFamily`, `HeurId`).
2. Populate every exhaustive `EnumTable<K, V, N>` entry in canonical deterministic order.
3. Wire the component ID into `AblationOverrides` (`disabled` and `effort_scales`) so it can be
   ablated via JSON without recompiling.
4. Meter every setup, scan, and loop on `DetClock` via `ClockFrame` + `QuantizedCap` (inspect only
   `ClockView`; never remaining global budget or wall-clock time). Use `TrailScope` for infallible
   lexical probes and `DummyClockGuard` for read-only verification probes.

## 3. Verify with `contract_suite!` & Continuity Tests

1. Invoke `contract_suite!` for the new rule, separator, or heuristic using `test_model!`
   fixtures (covers exactness, replay/validity, and prefix determinism).
2. Add scaling continuity tests across problem sizes and `K = 1, 2, 3`, plus a doubled-budget
   prefix-determinism test.
3. Propagate invariant failures loudly as `Err(InvariantError)` (zero `.ok()` / `unwrap_or_default()`
   / `let _ =` swallowing).
4. Run `python3 scripts/check_arch.py`, `./scripts/dev.sh fast`, and `./scripts/dev.sh canary`.
