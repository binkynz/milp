//! Mixed-integer linear program with integer, continuous, binary, and indicator constraints
//! plus exact rational solution inspection.

use milp::{model, options, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = model::Builder::new();
    let x = b.add_integer(0, 10)?;
    let y = b.add_continuous(0, 10)?;
    let z = b.add_binary()?;

    b.add_le([(x, 2), (y, 1)], 14)?;
    b.add_ge([(x, 1), (y, 2), (z, -4)], 3)?;
    b.add_indicator(z, model::ActiveOn::Zero, model::LinearLe::new([(x, 1)], 0)?)?;
    b.set_objective(model::Sense::Maximize, [(x, 5), (y, 3), (z, -4)])?;

    let outcome = b.build()?.solve(&options::Options::default())?;
    if outcome.status() == solve::Status::Optimal
        && let (Some(obj), Some(sol)) = (outcome.objective(), outcome.solution())
    {
        println!(
            "optimal = {obj} (nodes={}), x={:?}, y={:?}, z={:?}",
            outcome.stats().tree.nodes,
            sol.value(x),
            sol.value(y),
            sol.value(z),
        );
    }

    Ok(())
}
