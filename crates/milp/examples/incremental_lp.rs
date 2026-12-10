//! Demonstrates warm-started incremental exact LP solving (`mark`, `tighten`, `undo`, Farkas proof).

use milp::{exact, lp};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut builder = lp::LpModel::new();
    let x = builder.nonneg_var()?;
    let y = builder.real_var(0.0..=10.0)?;

    let r1 = builder.add_le([(x, 1), (y, 1)], 8)?;
    let _r2 = builder.add_ge([(x, 2), (y, 1)], 4)?;
    builder.minimize(lp::LpExpr::from(x) * 3 + lp::LpExpr::from(y) * 2)?;

    let mut solver = builder.build()?;
    let sol1 = solver.solve()?;
    println!(
        "Initial LP status={:?}, obj={:?}, x={:?}, y={:?}, dual(r1)={:?}, pivots={}",
        sol1.status(),
        sol1.objective(),
        sol1.primal(x),
        sol1.primal(y),
        sol1.dual(r1),
        sol1.pivots(),
    );

    // Tighten x >= 9, making x + y <= 8 infeasible, and inspect exact Farkas witness.
    let mark = solver.mark();
    solver.tighten_lower(x, 9)?;
    let sol_inf = solver.solve()?;
    if sol_inf.status() != lp::Status::Infeasible {
        return Err("expected Infeasible after x >= 9 tightening".into());
    }
    if let Some(farkas) = sol_inf.farkas() {
        println!(
            "Infeasible Farkas margin = {}, non-zero multipliers = {}",
            farkas.margin(),
            farkas.multipliers().len()
        );
    }

    // Undo tightening, add a rational cutting plane x <= 3/2, and re-solve incrementally.
    solver.undo(mark)?;
    let half_three = exact::Rational::new(3, 2)?;
    solver.add_le([(x, exact::Rational::ONE)], half_three)?;
    let sol2 = solver.solve()?;
    println!(
        "Post-undo + cut status={:?}, obj={:?}, x={:?}, y={:?}, cumulative_pivots={}",
        sol2.status(),
        sol2.objective(),
        sol2.primal(x),
        sol2.primal(y),
        sol2.pivots(),
    );

    Ok(())
}
