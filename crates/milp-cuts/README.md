# milp-cuts

Exact, deterministic mixed-integer linear programming cutting-plane separators, persistent
cut-pool management, and cross-node separator scheduling for `milp-core` and `milp-lp`.

Every candidate inequality is validated in exact integer (`i64` / `i128`) arithmetic and tagged
with a self-contained [`milp_cuts::cut::CutProof`] (derivation multipliers or disjunctive split
certificates plus [`milp_core::space::validity::Validity`]) so exact proof checking remains valid
even after a cut is deactivated or evicted from [`milp_cuts::pool::CutPool`]. Floating-point
metrics steer selection and orthogonality filtering only; deterministic work accounting relies on
[`milp_core::clock::WorkClock`] and optional [`std::sync::atomic::AtomicBool`] cancellation.

## Separator Families

1. **Knapsack covers** (Gu, Nemhauser, and Savelsbergh 1998) — minimal and sequence-independent
   lifted cover cuts with variable upper/lower bound substitution (`BoundSubstitution`),
   GUB-partitioned DP cover lifting over `Structure::gub_links` clique partitions, and DP-first
   lifting (`KnapsackConfig`).
2. **Complemented Mixed-Integer Rounding** (Marchand and Wolsey 2001) — exact `c-MIR` aggregation
   and rounding with steered divisor scaling, complementation, fractionality `f0` rescue, two-row
   partner aggregation, and 3-row `(seed, b1, b2)` complementarity triplet aggregation across
   continuous targets sharing a fractional binary column.
3. **Cliques and odd cycles** (Padberg 1973; Atamtürk, Nemhauser, and Savelsbergh 2000) — conflict
   graph separation over `milp_lp::structure::Structure`.
4. **Zero-half** (Caprara and Fischetti 1996) — `u64`-packed GF(2) parity elimination (`ParityRow`)
   over pure-integer and rank-1 active cut bases (`CutRound::collect_cut_bases`) with nearest-bound
   shifts.
5. **Flow covers** (Padberg, Van Roy, and Wolsey 1985; Gu, Nemhauser, and Savelsbergh 1999) —
   lifted single-node fixed-charge flow cover inequalities supporting non-zero lower-bound shifts,
   VLB residual decomposition, and `CutRound` facility VUB projection into binary cover base
   inequalities.
6. **Strong Chvátal–Gomory** (Letchford and Lodi 2002) — strengthened Chvátal–Gomory rounding cuts
   with continuous VUB and bound elimination, quantile divisor sampling (`max_divisors = 25`
   expanded across `{1, 2, 4, 8}`), and rank-dependent dynamism caps.
7. **Gomory Mixed-Integer** (Gomory 1960; Balas, Ceria, Cornuéjols, and Natraj 1996) — exact
   scaled B-inverse tableau row separation with continuous VUB substitution and dynamism-bounded
   relaxation.
8. **Implied bounds** (Hoffman and Padberg 1991) — binary variable-upper-bound,
   `Structure::implications`, probing deduction, and `Structure::gub_links` clique implied-bound
   cuts (`emit_gub_link_cuts`).
9. **Lift-and-project disjunctive CGLP** (Balas, Ceria, and Cornuéjols 1993) — linear-programming
   split cut generation with cooperative cancellation.

All finalizations support fallback exact VUB/VLB elimination (`exact::{FallbackContext, RemainderSub}`,
`separate::finalize_cut_with_fallback`) for unbounded remainder columns during power-of-two
coefficient relaxation. Worker tasks fork copy-on-write `CutPool` overlays (`CutPool::fork_overlay`),
emit canonical `PoolDelta` (`BaseSlotOverride`) lifecycle transitions reconciled via
`CutPool::merge_overlay_deltas`, retire slack/dominated cuts via `CutRound::settle_post_resolve` and
`CutPool::age_and_deactivate`, retain eviction-safe derivation archives (`ProofRetention`), and sync
bandit/cooling statistics with `CutScheduler::sync_from_coordinator`. Candidate cuts carry 64-bit
modulo support signatures (`sig_mask`) for bitmask-accelerated normalized-direction deduplication,
in-place RHS tightening, and reused-scratch objective-parallelism and orthogonality selection
(`pool::selection`), while tree separators lift cuts to `Region::Global` whenever every supporting
row, implication, and variable bound holds globally.

## Example

```rust
use std::sync::Arc;

use milp_core::model::{builder, column, level, row};
use milp_core::{clock, row_origin};
use milp_cuts::{pool, round, scheduler, settings};
use milp_lp::{node, solver, structure};

let mut pb = builder::Builder::new();
let x = pb.add_column(column::Column::bounded(0, 1, column::Integrality::Integer)?)?;
let y = pb.add_column(column::Column::bounded(0, 1, column::Integrality::Integer)?)?;
pb.add_row(row::Row::at_most(
    vec![(x, 2), (y, 2)],
    3,
    row::Origin::Model(row::Tag::new(0)),
))?;
let obj = pb.objective(vec![(x, -3), (y, -2)])?;
pb.level(level::Level::new(
    obj,
    0,
    None,
    level::Rule::Exact,
    None,
    level::Position::Last,
))?;
let problem = Arc::new(pb.build());
let root_level = level::Id::new(0);

let mut lp = node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default())?;
let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
let _lp_out = lp.solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)?;

let mut cut_pool = pool::CutPool::new();
let mut cut_scheduler = scheduler::CutScheduler::new(16);
let stores = structure::Structure::new();
let driver = round::CutRound::new();

let outcome = driver.run(
    &mut lp,
    &mut cut_pool,
    &mut cut_scheduler,
    &mut clk,
    round::RoundRequest::new(
        root_level,
        problem.validity(),
        &stores,
        settings::CutSettings::standard(),
    ),
)?;

assert!(!outcome.applied_refs.is_empty());
assert!(matches!(
    outcome.applied_refs.first(),
    Some(row_origin::RowRef::Pool(_))
));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Runnable Example

```sh
cargo run -p milp-cuts --example separate_cuts
```
