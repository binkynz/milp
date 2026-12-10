//! Quickstart example for `milp` Kernel v3.

use std::str::FromStr as _;

use milp::{check, exact, model, options, outcome};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut m = model::Model::new();
    let x = m.int_var_named("x", 0..=10)?;
    let y = m.real_var_named("y", 0.0..=10.0)?;
    let z = m.bin_var_named("z")?;
    let w = m.bin_var_named("w")?;

    m.constrain(milp::constraint!(2 * x + y <= 14))?;
    m.constrain((x + 2 * y - 4 * z).ge(3))?;
    m.constrain((exact::Decimal::from_str("0.5")? * x + y).in_range(0.0..=12.0))?;
    m.indicator(z, model::ActiveOn::Zero, x.le(0))?;
    m.cardinality([z, w], model::CardinalitySense::AtMost, 1)?;
    m.maximize(5 * x + 3 * y - 4 * z)?;

    let built = m.build()?;
    let out = built.solve(&options::Options::default())?;
    check::check_outcome(&built, &out)?;

    if let outcome::Outcome::Optimal(opt) = out {
        println!("Optimal objective = {}", opt.objective());
        println!(
            "x = {:?}, y = {:?}, z = {:?}, w = {:?}",
            opt.get(x),
            opt.get(y),
            opt.get(z),
            opt.get(w)
        );
        return Ok(());
    }

    Err("expected optimal solution".into())
}
