//! Independent exact rational feasibility and integrality verification via `milp::check`.

use milp::{check, exact, model, options, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = model::Builder::new();
    let x = b.add_integer(0, 10)?;
    let y = b.add_continuous(0, 10)?;
    b.add_le([(x, 2), (y, 1)], 11)?;
    b.add_ge([(x, 1), (y, 1)], 4)?;
    b.set_objective(model::Sense::Maximize, [(x, 3), (y, 4)])?;
    let mdl = b.build()?;

    let out = mdl.solve(&options::Options::default())?;
    assert_eq!(out.verdict(), solve::Verdict::Optimal);
    let sol = out.solution().ok_or("missing optimal solution")?;

    let checked_objs = check::check_model(&mdl, sol, check::CheckMode::Integral)?;
    println!("checked exact level objectives: {checked_objs:?}");

    let invalid_point = [exact::Rational::new(1, 2)?, exact::Rational::from(4)];
    match check::check_point(&mdl, &invalid_point, check::CheckMode::Integral) {
        Ok(_) => println!("unexpected acceptance"),
        Err(violation) => println!("rejected fractional integer variable: {violation}"),
    }

    let relaxed = check::check_point(&mdl, &invalid_point, check::CheckMode::Relaxed)?;
    println!("LP relaxation check accepted: {relaxed:?}");

    Ok(())
}
