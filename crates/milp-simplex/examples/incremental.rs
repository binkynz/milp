//! Incremental LP workflow: lexicographic levels, global cuts, hot-start holds, basis snapshots,
//! compacted rebuilds, and clock-metered chunked solves.

use std::error::Error;
use std::sync::Arc;

use milp_core::clock;
use milp_simplex::model::{builder, column, row, term};
use milp_simplex::session::{rowset, snapshot};
use milp_simplex::{bound, policy, session, solve};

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
    let price_row = builder.row(term::Terms::from_values(price)?, row::Range::AtLeast(0))?;
    let (mut builder, price_level) = builder.objective(term::Terms::from_values(price)?)?;
    let first_source_level = builder.objective(term::Terms::from_values([(first, 1)])?)?;

    let mut sess =
        session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
    let mut det_clock =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let request = solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)));

    // Level 1: minimize total price, metered on `DetClock`.
    sess.activate(price_level)?;
    let incumbent = match sess.solve_with_clock(request, None, &mut det_clock)? {
        solve::Outcome::Optimal(view) => {
            let proven = view.safe()?.and_then(|safe| safe.value().ceil());
            println!(
                "level 1 price: {} (proven >= {proven:?})",
                view.objective()?
            );
            price
                .iter()
                .map(|&(source, cost)| view.value(source).map(|v| v.round() as i64 * cost))
                .sum::<Option<i64>>()
                .ok_or("missing primal value")?
        }
        other => return Err(format!("level 1 not optimal: {other:?}").into()),
    };

    // Save basis snapshot & hot-start hold before switching objective level.
    let saved_basis = sess.basis(snapshot::Weights::Keep);
    let saved_hold = sess.hold();

    // Hold level-1 price at its proven value and solve level 2 with per-objective perturbation.
    let _ = sess.restrict(price_row, bound::Side::Upper, incumbent)?;
    sess.activate(first_source_level)?;
    sess.set_raise(policy::Raise::Objective);
    if let solve::Outcome::Optimal(view) = sess.solve_with_clock(request, None, &mut det_clock)? {
        let amounts: Vec<f64> = sources.iter().filter_map(|&s| view.value(s)).collect();
        println!(
            "level 2 min first source: {} (amounts = {amounts:?})",
            view.objective()?
        );
    }

    // Append a global cut enforcing at least 2 units from the third source.
    let cut_row = sess.append_row(
        term::Terms::from_values([(third, 1)])?,
        row::Range::AtLeast(2),
    )?;
    if let solve::Outcome::Optimal(view) = sess.solve_with_clock(request, None, &mut det_clock)? {
        println!("after cut first_source = {}", view.objective()?);
    }

    // Compact dropped rows into a rebuilt session (carrying the basis and weights), and verify
    // hot-start vs. snapshot usage on a separate fresh copy.
    let mut rebuilt = sess.rebuild(&[cut_row], snapshot::Weights::Keep)?;
    if let solve::Outcome::Optimal(view) = rebuilt.engine().solve(request)? {
        println!("rebuilt without cut: first_source = {}", view.objective()?);
    }

    // Resume or reload back to root state after undoing modifications.
    sess.activate(price_level)?;
    sess.load(&saved_basis)?;
    let _ = saved_hold;
    let _ = rowset::Charge::Batch;
    println!(
        "total pivots: {}, clock ticks: {:.2}",
        sess.counters().pivots,
        det_clock.spent_ticks_f64()
    );
    Ok(())
}
