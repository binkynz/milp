# AGENTS.md

Concise contributor map for `milp`. Read [ARCHITECTURE.md](ARCHITECTURE.md) for the target
architecture.

## Quick Commands

```sh
./scripts/dev.sh fast              # Tier 0: arch check + targeted fast checks
./scripts/dev.sh test <crate>      # Tier 1: run one crate's tests under profile.ci
./scripts/dev.sh canary            # Tier 2: fetch-free canary + exact check
python3 scripts/check_arch.py      # Enforce DAG, LOC/field ratchets, trait & skill wiring
./scripts/ci.sh --fast             # Hygiene, fmt, clippy, workspace profile.ci test pass
./scripts/ci.sh                    # Full local CI mirror (docs, features, deny, package)
./scripts/tla.sh                   # TLC model checking for all 5 specs/*.tla
```

## Operational Boundaries

- **Always:** Run `python3 scripts/check_arch.py` and the narrowest crate tests; promote shrunk
  property counterexamples into named regression tests; keep `CHANGELOG.md` strictly user-visible.
- **Ask first:** Adding external dependencies, changing the 13-crate workspace DAG, adding Layer-1
  `milp::Options` fields, or editing `specs/*.tla`.
- **Never:** Name external solvers/vendors/AI tools or local paths; commit `.mps`/`.mps.gz` or
  opaque `proptest-regressions/`; add `#[cfg(test)]` hooks/fields in production structs; swallow
  invariants silently; read wall-clock time or remaining global budget in algorithmic code.

## Core Hard Invariants

1. **Clean-room strict:** Zero external solver, vendor, AI tool, milestone code, or local paths.
2. **Zero `unsafe` & zero panics:** `unsafe_code = "forbid"`; deny `unwrap_used`, `expect_used`,
   `panic`, `indexing_slicing`, `let_underscore_must_use`. Propagate loud `Err(InvariantError)`.
3. **Strict prefix determinism:** Zero `HashMap`/`HashSet`; break ties by `f64::total_cmp` then
   canonical index; algorithmic code reads `ClockView` only; `f64` steers, exact math certifies.
4. **File & seam hygiene:** Target `<= 700` prod LOC/file and `<= 12` fields/struct (ratcheted by
   `check_arch.py`), zero `#[cfg(test)]` prod hooks, and zero committed `proptest-regressions/`.
   Prefer natural nested submodules (`foo/tests.rs` over flat `foo_tests.rs`), `pub(super)` over
   verbose `pub(in crate::parent)` for direct child modules, and avoid backward-compat
   `pub use super::...` re-export shims.

## Preferred Idioms (GOOD vs BAD)

```rust
// (a) Loud Err(InvariantError) vs silent fallback
let val = table.get_checked(idx)?;                 // GOOD: explicit invariant error
let val = table.get(idx).unwrap_or_default();      // BAD: hides corrupted index

// (b) Lexical TrailScope vs manual pop_to
let mut scope = TrailScope::new(&mut trail);       // GOOD: unwinds automatically on drop
let mark = trail.mark(); /* ... */ trail.pop_to(mark); // BAD: leaks on early `?`

// (c) Data-carrying ADT vs Switch + orphan fields
enum Polishing { Disabled, Active(PolishTriggers) } // GOOD: illegal states unrepresentable
struct Config { enabled: Switch, triggers: PolishTriggers } // BAD: orphan fields when off

// (d) test_model! + contract_suite! vs manual Builder::new()
let prob = test_model!(min: x + y; st: x + y >= 1; bin: x, y); // GOOD + contract_suite!(Rule)
let mut b = Builder::new(); b.add_var(...); /* 30 lines */     // BAD: verbose boilerplate
```

## Nested Guides & Skills

Local crate invariants live in [crates/milp-simplex/AGENTS.md](crates/milp-simplex/AGENTS.md) and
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
