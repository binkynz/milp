# milp-lp

Exact-verified linear programming layer for exact mixed-integer linear optimization.

`milp-lp` provides dual simplex solving paired with exact rational basis reconstruction (`milp-exact`),
automatic tight-tolerance basis polishing, on-demand exact dual basis polishing
(`NodeLp::exact_dual_polish`), selectable exactness policies (`BoundEvaluationPolicy::{Each, Direct,
OnDemand, SteeringOnly}` — including uncorrected dyadic `Direct` bounds, `OnDemand` direct-safe
bounds for probing and diving, and `SteeringOnly` approximate primals/objectives while still
certifying `Infeasible` and `Cutoff` — alongside `NodeLp::solve_steered_primals`), and
`load_basis_or_adapt` basis transfer across divergent cut sets. It also delivers exact `i128` LP
presolve/postsolve with unpresolved fallback, warm-started node LP relaxations (`NodeLp`), continuous
completion with held lexicographic objective rows (`Completion`, using `Crash::Auto` dual-simplex
initialization and bounded multi-prime Dixon-first exact reconstruction via
`DixonPolicy::AlwaysFirst` before Markowitz fallback), validity-scoped global structural knowledge
(`Structure`, including epigraph and negated-clique `gub_links`), exact `i128` domain propagation
(`propagation`, with watch-list-indexed `ActivityPropagator` deductions across `Structure::{gub_links,
cliques, implications}` emitting `PropagationOrigin::{Row, GubLink, Clique, Implication}`), and
exact colored bipartite symmetry detection and component-separated propagation (`symmetry`: `S_k`
block-involution closure orbitopal fixing, static `Omega`-lex, and canonical-direction dynamic
orbital fixing with CSR stabilizer indexing and work-capped `propagate_symmetry_with_work`).

## Incremental LP solving

```rust
use milp_core::{domain, raw};
use milp_exact::number;
use milp_lp::solver;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = solver::LpBuilder::new();
    let x = b.add_bounded(0, 10)?;
    let y = b.add_bounded(0, 10)?;
    b.add_ge([(x, 1), (y, 1)], 4)?;
    b.set_objective(raw::RawSense::Minimize, [(x, 3), (y, 2)])?;

    let mut lp = b.build()?;
    let root = lp.solve()?;
    assert_eq!(root.verdict(), solver::LpVerdict::Optimal);
    assert_eq!(root.objective(), Some(&number::Rational::from(8)));

    let mark = lp.mark();
    lp.tighten(y, solver::Side::Upper, 1)?;
    let child = lp.solve()?;
    assert_eq!(child.objective(), Some(&number::Rational::from(11)));

    lp.undo(mark)?;
    lp.add_row([(x, 1), (y, 2)], domain::Range::AtMost(6))?;
    let cut = lp.solve()?;
    assert_eq!(cut.objective(), Some(&number::Rational::from(10)));

    Ok(())
}
```

## Exact continuous completion

```rust
use milp_core::clock;
use milp_core::model::{builder, column, level, row};
use milp_exact::number;
use milp_lp::completion;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::bounded(0, 5, column::Integrality::Integer)?)?;
    let y = b.add_column(column::Column::bounded(0, 10, column::Integrality::Continuous)?)?;
    b.add_row(row::Row::at_least(
        vec![(x, 2), (y, 3)],
        7,
        row::Origin::Model(row::Tag::new(0)),
    ))?;
    let obj = b.objective(vec![(x, 1), (y, 2)])?;
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;
    let problem = b.build();

    let fixed = [completion::FixedVar::new(x, 2)];
    let costs = [(x, 1), (y, 2)];
    let req = completion::CompletionRequest::single_level(&problem, &fixed, &costs);
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let single = completion::Completion::complete(&req, &mut clk, None);
    assert_eq!(single.status, completion::CompletionStatus::Optimal);
    assert_eq!(single.objective, Some(number::Rational::from(4)));

    Ok(())
}
```

## Examples

```sh
cargo run -p milp-lp --example incremental_lp
cargo run -p milp-lp --example exact_completion
```
