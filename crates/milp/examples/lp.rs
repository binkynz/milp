//! Pure exact LP via unified `model::Builder` (zero-B&B auto-dispatch) and incremental
//! warm-started `milp::lp::Solver` (exact primals, duals, reduced costs, cuts, bound tightening,
//! undo, and Farkas infeasibility proof).

use std::str::FromStr as _;

use milp::{exact, lp, model, options, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Pure LP through the unified `model::Builder` with fractional Decimal bounds & constraints.
    let mut mb = model::Builder::new();
    let x = mb.add_continuous(
        exact::Decimal::from_str("0.5")?,
        exact::Decimal::from_str("3.5")?,
    )?;
    let y = mb.add_continuous(0, 10)?;
    // 0.1 x + 0.2 y <= 0.5  (losslessly cleared to x + 2y <= 5)
    mb.add_le(
        [
            (x, exact::Decimal::from_str("0.1")?),
            (y, exact::Decimal::from_str("0.2")?),
        ],
        exact::Decimal::from_str("0.5")?,
    )?;
    mb.add_range([(x, 1), (y, 1)], 0, 4)?;
    mb.set_objective(model::Sense::Maximize, [(x, 3), (y, 4)])?;

    let mdl = mb.build()?;
    let unified = mdl.solve(&options::Options::default())?;
    if unified.status() == solve::Status::Optimal
        && let (Some(obj), Some(sol)) = (unified.objective(), unified.solution())
    {
        println!(
            "unified pure LP (nodes={}): optimal = {obj} (~{:.4}), x={:?}, y={:?}",
            unified.stats().tree.nodes,
            obj.to_f64_lossy(),
            sol.value(x),
            sol.value(y),
        );
    }

    // 2. Incremental warm-started exact LP via `milp::lp::Solver`.
    let mut lb = lp::Builder::new();
    let u = lb.add_bounded(0, 2)?;
    let v = lb.add_nonnegative()?;
    let cap = lb.add_le([(u, 1), (v, 1)], 4)?;
    lb.set_objective(model::Sense::Maximize, [(u, 3), (v, 2)])?;

    let mut solver = lb.build()?;
    let first = solver.solve()?;
    if first.status() == lp::Status::Optimal {
        println!(
            "incremental LP solve 1 (pivots={}): obj={:?}, u={:?}, v={:?}, dual(cap)={:?}, rc(u)={:?}",
            first.pivots(),
            first.objective(),
            first.primal(u),
            first.primal(v),
            first.dual(cap),
            first.reduced_cost(u),
        );
    }

    // Append an exact fractional cut warm-started from the current basis: (1/2)u + v <= 5/2.
    let _cut = solver.add_le(
        [
            (u, exact::Rational::new(1, 2)?),
            (v, exact::Rational::from(1)),
        ],
        exact::Rational::new(5, 2)?,
    )?;
    let after_cut = solver.solve()?;
    println!(
        "after cut (pivots={}): status={:?}, obj={:?}, v={:?}",
        after_cut.pivots(),
        after_cut.status(),
        after_cut.objective(),
        after_cut.primal(v),
    );

    // Tighten v >= 3 under a trail mark => proven infeasible (u >= 0 => u + 2v >= 6 > 5)
    // with an exact Farkas proof, then undo!
    let mark = solver.mark();
    let _ = solver.tighten_lower(v, 3)?;
    let inf = solver.solve()?;
    if let Some(farkas) = inf.farkas() {
        println!(
            "after tighten v>=3: status={:?}, farkas margin={}, multipliers={:?}",
            inf.status(),
            farkas.margin(),
            farkas.multipliers(),
        );
    }

    solver.undo(mark)?;
    let restored = solver.solve()?;
    println!(
        "after undo (pivots={}): status={:?}, obj={:?}",
        restored.pivots(),
        restored.status(),
        restored.objective(),
    );

    Ok(())
}
