//! Quickstart example for `milp`.

use std::str::FromStr as _;

use milp::check;
use milp::prelude::*;

fn main() -> Result<(), milp::Error> {
    let mut m = Model::new();
    let x = m.int_var_named("x", 0..=10)?;
    let y = m.real_var_named("y", 0.0..=10.0)?;
    let z = m.bin_var_named("z")?;
    let w = m.bin_var_named("w")?;

    m.constrain(constraint!(2 * x + y <= 14))?;
    m.constrain((x + 2 * y - 4 * z).ge(3))?;
    m.constrain((Decimal::from_str("0.5")? * x + y).in_range(0.0..=12.0))?;
    m.constrain(constraint!(z == 0 => x <= 0))?;
    m.cardinality([z, w], CardinalitySense::AtMost, 1)?;
    m.maximize(5 * x + 3 * y - 4 * z)?;

    let built = m.build()?;
    let out = built.solve(&Options::default())?;
    check::check_outcome(&built, &out)?;

    assert!(out.is_optimal(), "expected optimal outcome, got {out:?}");
    if let Outcome::Optimal(opt) = out {
        println!("Optimal objective = {}", opt.objective());
        println!(
            "x = {:?}, y = {:?}, z = {:?}, w = {:?}",
            opt.get(x),
            opt.get(y),
            opt.get(z),
            opt.get(w)
        );
    }

    Ok(())
}
