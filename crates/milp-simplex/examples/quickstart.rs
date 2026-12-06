//! Minimal standalone `milp-simplex` LP build-and-solve quickstart.

use std::sync::Arc;

use milp_simplex::engine::{self, settings};
use milp_simplex::model::builder;
use milp_simplex::{bound, column, outcome, row, solve, term};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // min 3x + 2y subject to x + y ≥ 4, with x and y in [0, 10]
    let mut builder = builder::Builder::new();
    let x = builder.column(column::Bounds::new(0, 10)?)?;
    let y = builder.column(column::Bounds::new(0, 10)?)?;
    builder.row(
        term::Terms::from_values([(x, 1), (y, 1)])?,
        row::Range::AtLeast(4),
    )?;
    let (builder, _cost) = builder.objective(term::Terms::from_values([(x, 3), (y, 2)])?)?;

    let mut engine = engine::Engine::new(Arc::new(builder.build()), settings::Settings::default());
    let request = solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)));

    if let outcome::Outcome::Optimal(view) = engine.solve(request)? {
        let proven = view.safe()?.and_then(|safe| safe.value().ceil());
        println!(
            "root: {} (proven ≥ {proven:?}), y = {:?}",
            view.objective(),
            view.value(y)
        );
    }

    // A branch: y ≤ 1, re-solved from the root's basis, then undone.
    let mark = engine.mark();
    if engine.tighten(y, bound::Side::Upper, 1)? == bound::Tightened::Empty {
        println!("pruned: the box is empty");
    } else {
        match engine.solve(request)? {
            outcome::Outcome::Optimal(view) => println!("child: {}", view.objective()),
            outcome::Outcome::Infeasible(_) | outcome::Outcome::Cutoff(_) => println!("pruned"),
            outcome::Outcome::Unsolved(unsolved) => println!("open: {:?}", unsolved.cause),
            other => println!("other: {other:?}"),
        }
    }
    engine.undo(mark)?;
    Ok(())
}
