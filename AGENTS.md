# AGENTS.md

Concise contributor map for `milp`. Read [ARCHITECTURE.md](ARCHITECTURE.md) for the crate DAG,
data layers, trait boundaries, and formal invariants.

## Quick Commands

```sh
./scripts/dev.sh fast              # Tier 0: arch check + fast hygiene/fmt/clippy/tests
./scripts/dev.sh test <crate>      # Tier 1: run one crate's tests under profile.ci
./scripts/dev.sh canary            # Tier 2: fetch-free canary + exact check
python3 scripts/check_arch.py      # DAG, LOC/field/hook ratchets, live traits, skill sync
python3 scripts/check_imports.py   # Rule-4 import grouping + zero HashMap/HashSet
python3 scripts/check_clean_room.py # Clean-room, AI-free, jargon-free, path-free check
./scripts/ci.sh --fast             # Hygiene, fmt, clippy, workspace profile.ci test pass
./scripts/ci.sh                    # Full local CI mirror (docs, features, deny, package)
./scripts/tla.sh                   # TLC model checking for all 5 specs/*.tla
```

## Operational Boundaries

- **Always:** Run `python3 scripts/check_arch.py`, `python3 scripts/check_imports.py`,
  `python3 scripts/check_clean_room.py`, and the narrowest crate tests; promote shrunk property
  counterexamples into named regression tests; keep `CHANGELOG.md` strictly user-visible.
- **Ask first:** Adding external dependencies, changing the 13-crate workspace DAG, adding Layer-1
  `milp::options::Options` fields, or editing `specs/*.tla`.
- **Never:** Name external solvers/vendors/AI tools or local paths; write internal planning jargon;
  commit `.mps`/`.mps.gz` or opaque `proptest-regressions/`; add `#[cfg(test)]` hooks/fields in
  production structs; swallow invariants silently; read wall-clock time or remaining global budget
  in algorithmic code.

## Core Hard Invariants

1. **Clean-room strict:** Zero external solver, vendor, AI tool, milestone code, planning jargon,
   or local paths.
2. **Zero `unsafe` & zero panics:** `unsafe_code = "forbid"`; deny `unwrap_used`, `expect_used`,
   `panic`, `indexing_slicing`, `let_underscore_must_use`. Propagate loud typed `Err(...)`
   (`milp_core::invariant::Error`, `milp_simplex::session::InvariantError`).
3. **Strict prefix determinism:** Zero `HashMap`/`HashSet`; break ties by `f64::total_cmp` then
   canonical index; algorithmic code reads `ClockView` only; `f64` steers, exact math certifies.
4. **Module, import & ratchet hygiene:** Rust 2024 layout `foo.rs` + `foo/bar.rs` (zero `mod.rs`),
   `pub(super)` over verbose `pub(in crate::parent)`, zero `pub use super::...` shims, Rule-4
   imports (no blank line splitting group-4 `use crate::`/`use super::` imports), and
   `#![warn(missing_docs)]` clean. Always refer to non-`std` (`std`/`core`/`alloc`) types, enums,
   and free functions via their owning module (e.g. `domain::Bounds`, `foo::Bar`), never bare
   `use path::Type;` (traits for method resolution, preferably `Trait as _`, and macros exempt).
   New prod files `<= 700` LOC, new prod structs `<= 12` fields; ratchets hold
   `cfg_test_prod_hooks = 0` and `untested_subsystems = 0`.

## Preferred Idioms (GOOD vs BAD)

```rust
// (a) Loud typed Err vs silent fallback
let val = table.get(idx).ok_or_else(|| invariant::Error::new(&"mod::site"))?; // GOOD
let val = table.get(idx).copied().unwrap_or_default();                 // BAD

// (b) Lexical TrailScope (currently unwired primitive) vs manual rollback_to
let mut scope = TrailScope::new(&mut trail);         // GOOD: unwinds automatically on drop
let mark = trail.mark(); /* ... */ trail.rollback_to(mark); // BAD: leaks on early `?`

// (c) Data-carrying ADT vs Switch + orphan fields
enum PolishPolicy { Off, Auto { triggers: PolishTriggers, .. } } // GOOD
struct Config { enabled: Switch, triggers: PolishTriggers }      // BAD

// (d) test_model! + contract_suite! vs manual Builder::new()
let prob = test_model!(min: x + y; st: x + y >= 1; bin: x, y); // GOOD + contract_suite!
let mut b = Builder::new(); b.add_var(...); /* 30 lines */     // BAD
```

## Nested Guides & Skills

Local guides: [crates/milp-simplex/AGENTS.md](crates/milp-simplex/AGENTS.md),
[crates/milp-cert/AGENTS.md](crates/milp-cert/AGENTS.md), and
[bench/AGENTS.md](bench/AGENTS.md). Keep this table synced 1:1 with `.agents/skills/`:

| Skill | Path | When to use |
|---|---|---|
| `architecture` | `.agents/skills/architecture/SKILL.md` | Generality veto, Rust structural rules, and `check_arch.py` ratchets |
| `extend-solver` | `.agents/skills/extend-solver/SKILL.md` | Adding rules, cuts, heuristics, branch rules, or hooks via the solver traits |
| `verify` | `.agents/skills/verify/SKILL.md` | 4-tier verification loop, `PROPTEST_CASES`, `libFuzzer`, and TLA+ |
| `bench` | `.agents/skills/bench/SKILL.md` | Running Netlib, MIPLIB panels, canary, JSON ablation, and `--gate-dev` |
| `triage` | `.agents/skills/triage/SKILL.md` | Ablate-first diagnosis, multi-seed checks, `--phases-out`, and `perf` |
| `release` | `.agents/skills/release/SKILL.md` | 13-crate lockstep release order and user-facing `CHANGELOG.md` check |

Use a dedicated `CARGO_TARGET_DIR` when building alongside benchmarks.
