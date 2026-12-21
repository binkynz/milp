---
name: architecture
description: Audit solver designs and diffs for algorithmic generality, structural invariants, Rust micro-architecture discipline, and check_arch.py ratchets.
---

# Architecture & Diff Veto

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
   metadata end-to-end across the 4 data layers (`problem::Problem`,
   `milp_presolve::working::Working`, `milp_model::kernel::model::Model` +
   `structure::Structure`, `propagation` / `ActivityStore`) rather than pattern-matching stripped
   rows downstream.
2. **Respect the 13-crate workspace DAG & de-stuttered roots:** Use `milp_presolve::*`,
   `milp_cuts::*`, `milp_sym::*`, `milp_heur::*`, `milp_cert::*`, and `milp_search::*`. Keep
   `milp-lp` pure linear, zero edges between the 5 leaf crates (`milp-presolve`, `milp-cuts`,
   `milp-sym`, `milp-heur`, `milp-cert`), and no `flate2` in `milp-format/vipr` or `milp-cert`.
   Check `ARCHITECTURE.md` before adding any crate dependency.
3. **Prefer sharp, safe idioms:**
   - Loud typed `Err(...)` (`milp_core::invariant::Error`, `milp_simplex::session::InvariantError`)
     over silent `.ok()`, `unwrap_or_default()`, or `let _ =`.
   - Data-carrying ADTs (`PolishPolicy`, `IndicatorPresolve`) over `Switch` flags with orphan
     fields.
   - Lexical `TrailScope` for infallible probes; explicit trail marks for cross-call/fallible paths.
   - Boundary-only phantom space branding (`Col<Orig>`, `Col<Working>`, `Col<SubMip>`) and
     typestate for one-shot builders only (no cyclic typestate or ZST hot-path bloat).
4. **Module & import hygiene:** Rust 2024 layout `foo.rs` + `foo/bar.rs` (zero `mod.rs`),
   `pub(super)` over verbose `pub(in crate::parent)`, zero `pub use super::...` shims, Rule-4
   imports (`scripts/check_imports.py` — no blank line splitting group-4 imports), zero
   `HashMap`/`HashSet`, and `#![warn(missing_docs)]` clean. Refer to non-`std`
   (`std`/`core`/`alloc`) types, enums, and free functions via their owning module (e.g.
   `use milp_core::domain; ... domain::Bounds`, `use crate::foo; ... foo::Bar`), never bare
   `use path::Type;`; exempt: `std`/`core`/`alloc`, traits required in scope for method
   resolution (prefer `Trait as _` when not named), and macros.
5. **Zero `#[cfg(test)]` production hooks:** Expose narrow trait seams (`ExactLpRelaxation`,
   `CutSink`, `SearchObserver`, `DetClock`) instead of test-only fields or branches in prod structs.

## 3. `scripts/check_arch.py` Ratchet Rules

Run `python3 scripts/check_arch.py` on every change; `scripts/arch-ratchet.toml` may only decrease:
- Acyclic 13-crate workspace DAG verified from `cargo metadata`.
- New prod files `<= 700` LOC; new prod structs `<= 12` fields.
- Ratchets currently hold `cfg_test_prod_hooks = 0` and `untested_subsystems = 0`; zero bypassed
  core traits (`ExactLpRelaxation`, `PresolveRule`, `CutSeparator`, `CutSink`, `PrimalHeuristic`).
- Synchronized crate boundary checks across `scripts/ci.sh`, `.github/workflows/ci.yml`, and
  `flake.nix`.
- Registered `PresolveRuleId`, `CutFamily`, `HeurRuleId`, and `SymmetryKind` IDs wired into
  `AblationOverrides`; `AGENTS.md` skills table matches `.agents/skills/` 1:1.

## 4. Continuity & Clean-Room Check

Verify new mechanisms across a parametric scaling ladder (small/medium/large dimensions,
`K = 1, 2, 3`, mixed structures) so hidden cliffs fail immediately, and run
`python3 scripts/check_imports.py` and `python3 scripts/check_clean_room.py` before finishing.
