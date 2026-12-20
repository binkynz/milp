---
name: architecture
description: Audit solver designs and diffs for algorithmic generality, arch/v2 structural invariants, Rust micro-architecture discipline, and check_arch.py ratchets.
---

# Architecture & Diff Veto (`arch/v2`)

Apply this checklist before designing a change or approving a non-trivial diff in `milp`.

## 1. Threshold & Guard Audit Table

Enumerate every new or modified numeric `const`, size/count guard, early return, fallback stub, or
lint suppression in `git diff`, and classify it strictly:

| Classification | Examples | Verdict |
|---|---|---|
| **Exactness / overflow invariant** | Dynamism checks, checked `i128` overflow fallbacks, singularity tolerances | **Allow** |
| **Continuous `DetClock` / ROI budget** | Monotonic ticks spent, marginal progress per work unit; stops smoothly and keeps completed work | **Allow** |
| **Dimension wall, count cliff, dead knob, unpriced loop** | `rows < X && cols > Y`, `if len > K { clear(); }`, skipping long rows silently, unexercised config fields, unpriced `O(N)` setup | **VETO** — redesign generically |

## 2. Structural Generality & Rust Discipline

1. **Fix the root representation:** Preserve native `Indicator`, `Cardinality`, clique, and bound
   metadata end-to-end across the 4 data layers (`Problem`, `WorkingModel`, `CompiledModel` +
   `StructuralIndex`, `RowActivityStore`) rather than pattern-matching stripped rows downstream.
2. **Respect the Option A-Full DAG:** Keep `milp-lp` pure linear, zero edges between the 5 leaf
   crates (`milp-presolve`, `milp-cuts`, `milp-sym`, `milp-heur`, `milp-cert`), and no `flate2` in
   `milp-format/vipr`. Check `ARCHITECTURE.md` before adding any crate dependency.
3. **Prefer sharp, safe idioms:**
   - Loud `Err(InvariantError)` + `debug_assert!` over silent `.ok()`, `unwrap_or_default()`, or
     `let _ =`.
   - Data-carrying ADTs (`Option<Config>`, `enum Polishing { Disabled, Active(Triggers) }`) over
     `Switch` flags with orphan fields.
   - Lexical `TrailScope` for infallible probes; explicit `TrailMark` for cross-call/fallible paths.
   - Boundary-only phantom space branding (`Col<Orig>`, `Col<Working>`, `Col<SubMip>`) and
     typestate for one-shot builders only (no cyclic typestate or ZST hot-path bloat).
4. **Zero `#[cfg(test)]` production hooks:** Expose narrow trait seams (`ExactLpRelaxation`,
   `CutSink`, `SearchHook`, `DetClock`) instead of test-only fields or branches in prod structs.

## 3. `scripts/check_arch.py` Ratchet Rules

Run `python3 scripts/check_arch.py` on every change; `scripts/arch-ratchet.toml` may only decrease:
- Acyclic Option A-Full DAG verified from `cargo metadata`.
- New prod files `<= 700` LOC; new prod structs `<= 12` fields.
- Zero new `#[cfg(test)]` items outside test modules; zero bypassed core traits.
- Zero new shadow tuning `const`s outside `EngineProfile` / ROI accountants.
- Every registered `PresolveRuleId`, `CutFamily`, and `HeurId` wired into `AblationOverrides` and
  `contract_suite!`; `AGENTS.md` skills table matches `.agents/skills/` 1:1.

## 4. Continuity & Clean-Room Check

Verify new mechanisms across a parametric scaling ladder (small/medium/large dimensions,
`K = 1, 2, 3`, mixed structures) so hidden cliffs fail immediately, and run
`python3 scripts/check_clean_room.py` before finishing.
