//! Demonstrates building, solving, trailing (`mark`/`undo`), tightening, appending rows, and
//! warm-starting with [`milp_lp::solver::LpSolver`].

use milp_core::{clock, domain, raw};
use milp_lp::{basis, solver};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut builder = solver::LpBuilder::new();
    let x = builder.add_bounded(0, 10)?;
    let y = builder.add_bounded(0, 10)?;
    builder.add_ge([(x, 1), (y, 1)], 4)?;
    builder.set_objective(raw::RawSense::Minimize, [(x, 3), (y, 2)])?;

    let mut lp = builder.build_with_options(solver::LpOptions::new())?;
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let root = lp.solve_with_cancel(10_000, &mut clk, None)?;
    println!(
        "root: verdict={:?} objective={:?}",
        root.verdict(),
        root.objective()
    );
    let root_basis = lp.basis_snapshot(basis::WeightRetention::Keep);

    let mark = lp.mark();
    let tightened = lp.tighten(y, solver::Side::Upper, 1)?;
    let child = lp.solve_with_cancel(10_000, &mut clk, None)?;
    println!(
        "branch (y <= 1, {tightened:?}): verdict={:?} objective={:?}",
        child.verdict(),
        child.objective()
    );

    lp.undo(mark)?;
    lp.load_basis(&root_basis)?;
    lp.add_row([(x, 1), (y, 2)], domain::Range::AtMost(6))?;
    let cut = lp.solve_with_cancel(10_000, &mut clk, None)?;
    println!(
        "after undo + cut (x + 2y <= 6): verdict={:?} objective={:?} total_work={}",
        cut.verdict(),
        cut.objective(),
        clk.spent_raw()
    );

    Ok(())
}
