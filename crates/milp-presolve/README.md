# milp-presolve

Exact, deterministic mixed-integer linear programming presolve, postsolve uncrushing,
infeasibility replay verification, and structural knowledge extraction for `milp-core`
and `milp-lp`.

All reductions rest strictly on exact integer (`i128`) and rational arithmetic with zero
floating-point tolerances or wall-clock inspection, covering activity tightening, clique/implication
extraction, probing and 2-SAT SCCs, parallel-row/column merging, dominance, dual fixing, and
bounded non-unit continuous equality substitutions up to `MAX_PIVOT_DENOM = 64`
(`Record::ScaledSubstituted`) with exact GCD-reduced `Postsolve` rational/scaled-row lifting and
independent infeasibility `Replay` verification. Incremental bitset-backed dirty-queue/span tracking
and per-pass `YieldController` gating schedule work strictly via deterministic `WorkClock` ticks
and optional cooperative `AtomicBool` cancellation tokens.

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
