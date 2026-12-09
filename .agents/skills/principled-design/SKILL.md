---
name: principled-design
description: Audit solver designs and git diffs for brittle shortcuts, shape blacklists, self-destructing count cliffs, dead knobs, and unpriced loops before landing.
---

# Principled Solver Design & Diff Veto (`milp`)

Apply this checklist whenever designing an algorithmic change or performing an adversarial diff review on `milp`.

## 1. Mandatory Threshold & Guard Audit Table

For every non-trivial change, enumerate **every** new or modified numeric `const`, size/count guard, early return, fallback stub, or `#[expect(dead_code)]` in `git diff`, and classify each row strictly:

| Classification | Examples | Verdict |
|---|---|---|
| **Numerical / exactness / overflow invariant** | Dynamically checked coefficient dynamism limits, exact `i128` overflow fallbacks, singularity tolerances | **Allow** |
| **Continuous `WorkClock` / ROI-per-work budget** | Bounded by deterministic `WorkClock` ticks spent or marginal dual progress per work unit; stops smoothly and preserves completed reductions | **Allow** |
| **Dimension cutoff, count cliff, pattern-narrow workaround, dead knob, or unpriced setup** | Rectangular row/col walls, `ProblemShape` dimension gates, `if count > K { clear_all(); }`, skipping rows above length `8`, unexercised config fields/variants, unpriced `O(rows)` / `O(cols)` / `O(nnz)` setup loops | **VETO (`approved = false`)** — redesign generically before landing |

## 2. Structural Generality Rules

1. **Fix the root representation, not a downstream band-aid:** Preserve general structural metadata (indicators, bounds, cliques, implications) end-to-end across modeling, presolve, cuts, and branching rather than pattern-matching lowered rows downstream.
2. **Smooth priority + work budget over truncation cliffs:** Never discard an index or skip a pass past an arbitrary small element count (`16`, `64`). Score candidates deterministically and consume work monotonically up to a `WorkClock` budget.
3. **Price or eliminate `O(N)` setup:** Never paper over unpriced linear/quadratic setup loops with dimension blacklists. Make setup incremental / sparse-indexed (`O(nnz)` or `O(1)`), or charge every step to `WorkClock`.
4. **Zero dead knobs or half-wired variants:** Every new enum variant, threshold, or config field must have a live runtime caller and at least one test demonstrating active behavior.

## 3. Mandatory Parametric Continuity Tests

Test new presolve, cut, root-control, and parallel mechanisms across a scaling ladder rather than a single small fixture:
- Vary problem size across threshold boundaries (small, medium, large constraints and variable counts).
- Vary cardinality/arity parameters (`K = 1, 2, 3`, short vs long constraints) and mix unrelated constraints/indicators alongside target structures.
- Verify bit-exact repeatability and strict clean-room hygiene (`AGENTS.md` Hard Rules #1 and #3).
