//! Demonstrates exact lexicographic multi-objective optimization with hold rules and tie-breaks.

use milp::prelude::*;
use milp::{check, options};

fn main() -> Result<(), milp::Error> {
    let mut m = Model::new();
    let x1 = m.int_var_named("x1", 0..=10)?;
    let x2 = m.int_var_named("x2", 0..=10)?;
    let x3 = m.int_var_named("x3", 0..=10)?;

    m.constrain(constraint!(x1 + x2 + x3 >= 6))?;
    m.constrain(constraint!(x1 + 2 * x2 + x3 <= 14))?;

    // Level 0: minimize total cost with 25% relative slack permitted for secondary goals.
    let rel_slack = options::tolerance_ratio!(1 / 4);
    let lvl0 = m.minimize_held(2 * x1 + 2 * x2 + 3 * x3, HoldRule::Relative(rel_slack))?;

    // Level 1: maximize secondary throughput subject to level 0 hold.
    let lvl1 = m.maximize(3 * x1 + x2 + 2 * x3)?;

    // Exact deterministic tie-breaker among equally optimal multi-objective solutions.
    m.add_tie_break(x1, TieDirection::Maximize)?;

    let opts = Options::new()
        .with_unsettled(options::UnsettledPolicy::Stop)
        .with_level_override(
            lvl0,
            options::LevelOptions::new().with_emphasis(Emphasis::Thorough),
        )
        .with_level_override(lvl1, options::LevelOptions::new());

    let built = m.build()?;
    let out = built.solve(&opts)?;
    check::check_outcome(&built, &out)?;

    assert!(
        out.is_optimal(),
        "expected optimal multi-objective outcome, got {out:?}"
    );
    if let Outcome::Optimal(opt) = out {
        for (idx, level) in opt.levels().iter().enumerate() {
            println!(
                "Level {idx}: status={:?}, obj={:?}, hold={:?}",
                level.status, level.objective, level.hold
            );
        }
        println!(
            "Solution: x1={:?}, x2={:?}, x3={:?}",
            opt.get(x1),
            opt.get(x2),
            opt.get(x3)
        );
    }

    Ok(())
}
