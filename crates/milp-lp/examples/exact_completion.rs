//! Demonstrates exact continuous-column completion across single-level and multi-level held
//! lexicographic constraints using [`milp_lp::completion::Completion`].

use milp_core::clock;
use milp_core::model::{builder, column, level, row};
use milp_exact::number;
use milp_lp::completion;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::bounded(0, 5, column::Integrality::Integer)?)?;
    let y = b.add_column(column::Column::bounded(
        0,
        10,
        column::Integrality::Continuous,
    )?)?;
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
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let single = completion::CompletionRequest::single_level(&problem, &fixed, &costs);
    let single_res = completion::Completion::complete(&single, &mut clk, None);
    println!(
        "single-level completion: status={:?} objective={:?} values={:?}",
        single_res.status, single_res.objective, single_res.values
    );

    let held = [completion::HeldConstraint::at_least(
        vec![(x, 1), (y, 1)],
        number::Rational::new(7, 2)?,
    )];
    let multi = completion::CompletionRequest::single_level(&problem, &fixed, &costs)
        .with_held_constraints(&held);
    let multi_res = completion::Completion::complete(&multi, &mut clk, None);
    println!(
        "held-constraint completion: status={:?} objective={:?} values={:?}",
        multi_res.status, multi_res.objective, multi_res.values
    );

    Ok(())
}
