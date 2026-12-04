// An infeasible node: the engine proves it with an exact Farkas certificate, which the caller can
// check again, and which goes stale once the engine moves off the node.
use std::error::Error;
use std::sync::Arc;

use milp_simplex::engine::{self, settings};
use milp_simplex::model::builder;
use milp_simplex::{bound, certificate, column, outcome, row, solve, term};

fn main() -> Result<(), Box<dyn Error>> {
    // min x + y subject to x + y ≤ 6, with x and y in [0, 10]
    let mut builder = builder::Builder::new();
    let x = builder.column(column::Bounds::new(0, 10)?)?;
    let y = builder.column(column::Bounds::new(0, 10)?)?;
    let cap = builder.row(
        term::Terms::from_values([(x, 1), (y, 1)])?,
        row::Range::AtMost(6),
    )?;
    let (builder, _cost) = builder.objective(term::Terms::from_values([(x, 1), (y, 1)])?)?;

    let mut engine = engine::Engine::new(Arc::new(builder.build()), settings::Settings::default());
    let request = solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(1_000),
        },
        cutoff: None,
        bound: solve::Bound::Each,
    };

    // x ≥ 4 and y ≥ 4 cannot both hold under x + y ≤ 6.
    let mark = engine.mark();
    let _ = engine.tighten(x, bound::Side::Lower, 4)?;
    let _ = engine.tighten(y, bound::Side::Lower, 4)?;

    let farkas = match engine.solve(request)? {
        outcome::Outcome::Infeasible(farkas) => farkas,
        other => return Err(format!("expected infeasible, got {other:?}").into()),
    };
    println!("infeasible; the certificate weighs the rows:");
    for (row, multiplier) in farkas.multipliers() {
        let value = multiplier.numerator() as f64 * (-f64::from(multiplier.exponent())).exp2();
        let name = if *row == cap {
            "x + y ≤ 6"
        } else {
            "another row"
        };
        println!("  {row} ({name}): {value}");
    }
    println!("margin {} > 0", farkas.margin().approximate());
    println!("checked again by the engine: {}", engine.verify(&farkas)?);

    engine.undo(mark)?;
    match engine.confirm(farkas.binding()) {
        Err(certificate::ConfirmationError::Stale) => {
            println!("after undo the certificate is stale")
        }
        other => return Err(format!("expected stale, got {other:?}").into()),
    }

    if let outcome::Outcome::Optimal(view) = engine.solve(request)? {
        println!("back at the root: optimal {}", view.objective());
    }
    Ok(())
}
