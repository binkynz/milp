# milp-presolve

Exact, deterministic mixed-integer linear programming presolve, postsolve uncrushing,
infeasibility replay verification, and structural knowledge extraction for `milp-core`
and `milp-lp`.

All reductions rest strictly on exact integer (`i128`) and rational arithmetic with zero
floating-point tolerances or wall-clock inspection:

- **Bound, clique & equality reductions:** activity tightening, clique/implication and
  generalized-upper-bound link extraction (`Structure::gub_links`), indicator-triggered probing
  (`IndicatorIndex` pre-indexing live triggers by literal and promoting `forced <= 0` when fixed to
  `1`), `O(nnz)` stamped disjunctive covering refutation (`pass::probe::check_disjunctive_covering`
  with `DisjunctiveScratch` and `extract_probe_at_most_one`), bounded permutation-invariant big-M
  `AtMostOne` switch detection and probing (`detect_row_big_m_switch`,
  `probe_big_m_disjunctive_switches`, `MAX_BIG_M_SWITCH_COUNT = 16`), 2-SAT SCCs, stamp-filtered
  parallel-row/column merging (`MergeLog` bulk sorting), lexicographic dominance
  (`pass::dominated` with stamp-filtered partner deduplication), marginal dual fixing
  (`pass::dual_fix`), slack folding (`Record::SlackFolded`), `O(k)` prefix/suffix-GCD wide-row
  pivot selection (`pass::substitute::select_pivot`), and bounded non-unit continuous equality
  substitutions up to `MAX_PIVOT_DENOM = 64` (`Record::ScaledSubstituted`).
- **Indicator-aware presolve (`pass::indicator`):** keeps model indicator rows unpinned for
  reduction with incremental live-indicator column counts, attaches conservative trigger/payload
  locks, eliminates or promotes triggered indicators (`promote_triggered_indicator_row`,
  `promote_triggered_for_literal`: `lit == 0` retires, `lit == 1` enforces `forced <= 0`), tightens
  oversized indicator big-M coefficients and re-emits tightened live indicators when
  `scale >= upper`, and pairs complementary binary branches (`Record::ComplementaryTightened`,
  `Record::ComplementaryBranchEliminated`).
- **Multi-objective presolve & unpinned grid recovery (`working::objective`, `emit`):**
  priority-ordered `LexCostProfile` checks across declared levels allow multi-objective dominance
  and dual-fixing; objectives without attached rows or explicit grids remain
  `ObjectiveGuard::Mutable` across continuous substitutions and recover exact integer GCD grids via
  `emit`'s `derive_grid` when all surviving terms are integral.
- **Component decomposition & trivial exact solver (`component`):** `decompose` performs
  canonical `O(N + M + nnz)` incidence-BFS over unfixed columns, active rows, and indicators, and
  `solve_trivial` solves zero-row or bounded integer components (`<= 12` unfixed integers, Cartesian
  box `<= 4096`) in exact `i128` arithmetic without constructing an LP.
- **Exact postsolve, replay & deterministic scheduling:** GCD-reduced `Postsolve` rational/scaled-row
  uncrushing and lazy-row translation (`postsolve`), independent infeasibility/indicator/dominance
  `Replay` verification (`replay`), free-slot incremental clique reclamation, incremental
  bitset-backed dirty-queue/span tracking, and per-pass `YieldController` gating driven strictly
  by deterministic `WorkClock` ticks and optional cooperative `AtomicBool` cancellation tokens.

## Example

```rust
use milp_core::check;
use milp_core::domain;
use milp_core::model::{builder, column, row};
use milp_core::space::{acceptor, point};
use milp_exact::number;
use milp_presolve::{outcome, primal, settings};

let mut pb = builder::Builder::new();
let x0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
let x1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
let tag = row::Tag::new(0);
// 2*x0 + 2*x1 <= 3 implies x0 + x1 <= 1 after integer GCD scaling.
pb.row_domain(
    vec![(x0, 2), (x1, 2)],
    domain::Range::AtMost(3),
    row::Origin::Model(tag),
)?;
pb.objective(vec![(x0, -5), (x1, -3)])?;
let problem = pb.build();

let out = primal::Presolve::run(
    &problem,
    settings::Settings::strengthened(),
    &primal::NoHold::new(),
    acceptor::Acceptance::Every,
);

let reduced = match out {
    outcome::Outcome::Reduced(r) => r,
    other => return Err(format!("expected reduced problem, got {other:?}").into()),
};

// Map reduced solution x_red = (1, 0) back to the original coordinate space.
let red_pt = point::Point::new(vec![1, 0]);
let orig_pt = reduced.postsolve().uncrush(&red_pt);
let rational: Vec<number::Rational> = orig_pt
    .values()
    .iter()
    .copied()
    .map(number::Rational::from)
    .collect();
let obj_values = check::check_problem(&problem, &rational, check::CheckMode::Integral)?;
assert_eq!(obj_values, vec![number::Rational::from(-5_i64)]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Runnable Example

```sh
cargo run -p milp-presolve --example presolve_roundtrip
```
