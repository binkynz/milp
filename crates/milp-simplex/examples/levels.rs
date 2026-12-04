// Lexicographic levels: solve the first objective, hold it at its optimum through a row that
// carries the same terms, then switch to the second objective in place and re-solve warm.
//
// Buy 10 units from three sources. First minimise the price; among the cheapest plans, buy as
// little as possible from the first source.
use std::error::Error;
use std::sync::Arc;

use milp_simplex::engine::{self, settings};
use milp_simplex::model::builder;
use milp_simplex::{bound, column, outcome, row, solve, term};

fn main() -> Result<(), Box<dyn Error>> {
    let mut builder = builder::Builder::new();
    let first = builder.column(column::Bounds::new(0, 10)?)?;
    let second = builder.column(column::Bounds::new(0, 10)?)?;
    let third = builder.column(column::Bounds::new(0, 10)?)?;
    let sources = [first, second, third];
    let price = [(first, 2), (second, 2), (third, 3)];

    builder.row(
        term::Terms::from_values(sources.map(|source| (source, 1)))?,
        row::Range::Equal(10),
    )?;
    // The price as a row with a loose range, clipped to its activity range, restricted later.
    let price_row = builder.row(term::Terms::from_values(price)?, row::Range::AtLeast(0))?;
    let (mut builder, price_level) = builder.objective(term::Terms::from_values(price)?)?;
    let first_source_level = builder.objective(term::Terms::from_values([(first, 1)])?)?;

    let mut engine = engine::Engine::new(Arc::new(builder.build()), settings::Settings::default());
    let request = solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(1_000),
        },
        cutoff: None,
        bound: solve::Bound::Each,
    };

    engine.activate(price_level)?;
    let incumbent = match engine.solve(request)? {
        outcome::Outcome::Optimal(view) => {
            let proven = view.safe()?.and_then(|safe| safe.value().ceil());
            println!("level 1, price: {} (proven ≥ {proven:?})", view.objective());
            // The vertex is integral here, so its price, summed in integers, is an incumbent.
            price
                .iter()
                .map(|&(source, cost)| view.value(source).map(|v| v.round() as i64 * cost))
                .sum::<Option<i64>>()
                .ok_or("no value")?
        }
        other => return Err(format!("level 1 not optimal: {other:?}").into()),
    };

    // Level 1 is done: later levels keep its price at the incumbent's (a caller may add a
    // tolerance here). The restriction is trailed, so `undo` takes it back.
    let _ = engine.restrict(price_row, bound::Side::Upper, incumbent)?;
    engine.activate(first_source_level)?;
    // A later level may wait for its perturbation's raise by another rule; it only schedules the
    // spread, so the optimum is the same under either.
    engine.set_raise(settings::Raise::Objective);
    match engine.solve(request)? {
        outcome::Outcome::Optimal(view) => {
            let amounts: Vec<f64> = sources.iter().filter_map(|&s| view.value(s)).collect();
            println!("level 2, from the first source: {}", view.objective());
            println!("amounts per source: {amounts:?}");
        }
        other => return Err(format!("level 2 not optimal: {other:?}").into()),
    }
    let counters = engine.counters();
    println!("{} solves, {} pivots", counters.solves, counters.pivots);
    Ok(())
}
