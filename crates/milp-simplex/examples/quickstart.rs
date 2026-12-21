//! Minimal standalone `milp-simplex` LP build-and-solve quickstart.

use std::sync::Arc;

use milp_simplex::model::{builder, column, row, term};
use milp_simplex::{bound, policy, session, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // min 3x + 2y subject to x + y >= 4, with x and y in [0, 10]
    let mut builder = builder::Builder::new();
    let x = builder.column(column::Bounds::new(0, 10)?)?;
    let y = builder.column(column::Bounds::new(0, 10)?)?;
    builder.row(
        term::Terms::from_values([(x, 1), (y, 1)])?,
        row::Range::AtLeast(4),
    )?;
    let (builder, _cost) = builder.objective(term::Terms::from_values([(x, 3), (y, 2)])?)?;

    let mut session =
        session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
    let request = solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)));

    if let solve::Outcome::Optimal(view) = session.solve(request)? {
        let proven = view.safe()?.and_then(|safe| safe.value().ceil());
        println!(
            "root: {} (proven >= {proven:?}), y = {:?}",
            view.objective()?,
            view.value(y)
        );
    }

    // Branch y <= 1, re-solve warm from the root basis, then undo.
    let mark = session.mark();
    if session.tighten(y, bound::Side::Upper, 1)? == bound::Tightened::Empty {
        println!("pruned: the box is empty");
    } else {
        match session.solve(request)? {
            solve::Outcome::Optimal(view) => println!("child: {}", view.objective()?),
            solve::Outcome::Infeasible(_) | solve::Outcome::Cutoff(_) => println!("pruned"),
            solve::Outcome::Unsolved(unsolved) => println!("open: {:?}", unsolved.cause),
            other => println!("other: {other:?}"),
        }
    }
    session.undo(mark)?;
    Ok(())
}
