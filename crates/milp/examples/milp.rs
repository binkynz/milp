//! Mixed-integer linear program with integer, continuous, binary, and indicator constraints
//! plus exact rational and decimal solution inspection.

use std::str::FromStr as _;

use milp::{exact, model, options, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = model::Builder::new();
    let x = b.add_integer(0, 10)?;
    let y = b.add_continuous(0, 10)?;
    let z = b.add_binary()?;

    b.add_le([(x, 2), (y, 1)], 14)?;
    b.add_ge([(x, 1), (y, 2), (z, -4)], 3)?;
    b.add_range(
        [
            (x, exact::Decimal::from_str("0.5")?),
            (y, exact::Decimal::from_str("0.5")?),
        ],
        exact::Decimal::from_str("0.0")?,
        exact::Decimal::from_str("6.0")?,
    )?;
    b.add_indicator(
        z,
        model::ActiveOn::Zero,
        [(x, 1)],
        model::LinearRange::le(0),
    )?;
    b.set_objective(model::Sense::Maximize, [(x, 5), (y, 3), (z, -4)])?;

    let outcome = b.build()?.solve(&options::Options::default())?;
    if outcome.status() == solve::Status::Optimal
        && let (Some(obj), Some(sol)) = (outcome.objective(), outcome.solution())
    {
        println!(
            "optimal = {obj} (decimal={:?}, nodes={}), x={:?}, y={:?}, z={:?}",
            obj.to_decimal_string(),
            outcome.stats().tree.nodes,
            sol.value(x),
            sol.value(y),
            sol.value(z),
        );
    }

    Ok(())
}
