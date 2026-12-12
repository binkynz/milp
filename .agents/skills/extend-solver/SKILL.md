---
name: extend-solver
description: Checklist for adding a new option, cutting-plane family, primal heuristic, or presolve reduction cleanly to the solver.
---

# Extending the `milp` Solver

Follow every step below when adding an option, cut family, heuristic, or presolver.

## 1. Layout, Hygiene & Exhaustive Policy Wiring

- **Uniform 2-level layout:** Place code at `src/<subsystem>.rs` + `src/<subsystem>/<module>.rs`
  (zero `mod.rs`, zero 3rd-level nesting) with 4-group module-level imports (`check_imports.py`),
  zero `unsafe`, zero `HashMap`/`HashSet`, zero panics outside tests, and strict clean-room prose.
- **Exhaustive options & policies (`#![deny(dead_code)]`):** Add public user intent as checked
  newtypes or two-variant enums in `crates/milp/src/options.rs`, validate literals via
  compile-time macros if bounded, map every field exhaustively inside `derive_policies` into
  `DerivedPolicies`, and mirror engine knobs cleanly in `crates/milp-mip/src/policy.rs` (`MipPolicy`
  + `validate()`) or `crates/milp-simplex/src/policy.rs` (`SimplexPolicy`).
- **Tests:** Add unit coverage for policy validation and default/custom mapping in `options::tests`.

## 2. `DetClock` Accounting & Subsystem Registration

- **Work accounting:** Meter every setup, scan, and inner loop on `DetClock` via `ClockFrame` +
  `QuantizedCap` (inspect only `ClockView`, never wall-clock time or remaining budgets). Isolate
  speculative or verification probes inside `DummyClockGuard`.
- **Heuristics:** Register new rules in `heur::ledger::{RuleFamily, RULE_DESCRIPTORS}` (slots
  `1..=48`), `heur::suite::RuleAdapter`, and `HeuristicLedger` ROI accounting; return candidates
  checked in exact rational arithmetic (`heur::verify`).
- **Cutting planes:** Register new families in `cuts::cut::SeparatorSlot`,
  `cuts::round::SEPARATION_ORDER`, and `cuts::scheduler::CutLoopController` (`RoundBudget`),
  attaching exact `RowPremise`/`Validity` derivation metadata for VIPR and pool eviction safety.
- **Presolve:** Honor `Acceptance`, `Guard::Protected`, and native `Indicator`/`Cardinality`
  incidence locks; emit exact `Record`/`Contradiction` entries verified by `presolve::{postsolve, replay}`.

## 3. Exactness, Continuity & Rule #11 Audit

1. Verify every claimed bound, cut, candidate, and uncrushed assignment via `milp_core::check`,
   `replay`, or VIPR verification (`--features vipr`).
2. Add parametric scaling continuity tests across problem dimensions and `K = 1, 2, 3`
   (`crates/milp-mip/tests/{presolve,cuts,search,symmetry}.rs`) plus doubled-budget prefix-determinism
   tests (`strict_prefix_determinism_under_doubled_work_limit`).
3. Run the `principled-design` threshold/guard table audit on `git diff` (zero dimension walls,
   count cliffs, dead knobs, or unpriced `O(N)` setup), keep `README.md` and `crates/milp/README.md`
   in sync if public examples change, run `python3 scripts/check_imports.py`, and verify with
   `./scripts/ci.sh --fast` plus `milp-bench run --suite canary --raw-work-limit 200000`.
