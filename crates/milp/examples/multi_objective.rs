//! Demonstrates exact lexicographic multi-objective optimization with hold rules and tie-breaks.

use milp::{check, model, options, outcome};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut m = model::Model::new();
    let x1 = m.int_var_named("x1", 0..=10)?;
    let x2 = m.int_var_named("x2", 0..=10)?;
    let x3 = m.int_var_named("x3", 0..=10)?;

    m.constrain((x1 + x2 + x3).ge(6))?;
    m.constrain((x1 + 2 * x2 + x3).le(14))?;

    // Level 0: minimize total cost with 25% relative slack permitted for secondary goals.
    let rel_slack = options::tolerance_ratio!(1 / 4);
    let lvl0 = m.minimize_held(
        2 * x1 + 2 * x2 + 3 * x3,
        model::HoldRule::Relative(rel_slack),
    )?;

    // Level 1: maximize secondary throughput subject to level 0 hold.
    let lvl1 = m.maximize(3 * x1 + x2 + 2 * x3)?;

    // Exact deterministic tie-breaker among equally optimal multi-objective solutions.
    m.add_tie_break(x1, model::TieDirection::Maximize)?;

    let opts = options::Options::new()
        .with_unsettled(options::UnsettledPolicy::Stop)
        .with_level_override(
            lvl0,
            options::LevelOptions::new().with_emphasis(options::Emphasis::Thorough),
        )
        .with_level_override(lvl1, options::LevelOptions::new());

    let built = m.build()?;
    let out = built.solve(&opts)?;
    check::check_outcome(&built, &out)?;

    let outcome::Outcome::Optimal(opt) = out else {
        return Err("expected optimal multi-objective outcome".into());
    };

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

    Ok(())
}
