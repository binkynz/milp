//! Multi-objective lexicographic solve with relative hold tolerance, per-level option
//! overrides, and deterministic tie-breaking.

use milp::{model, options, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = model::Builder::new();
    let f0 = b.add_binary()?;
    let f1 = b.add_binary()?;
    let q0 = b.add_integer(0, 5)?;
    let q1 = b.add_integer(0, 5)?;

    b.add_eq([(q0, 1), (q1, 1)], 4)?;
    b.add_le([(q0, 1), (f0, -5)], 0)?;
    b.add_le([(q1, 1), (f1, -5)], 0)?;

    let cost_lvl = b.add_level(
        model::Sense::Minimize,
        [(q0, 100), (q1, 105)],
        0,
        model::HoldRule::RelativeTolerance(options::tolerance_ratio!(2 / 100)),
    )?;
    let _facilities = b.add_level(
        model::Sense::Minimize,
        [(f0, 1), (f1, 1)],
        0,
        model::HoldRule::Exact,
    )?;
    b.add_tie_break(f0, model::TieDirection::Maximize)?;

    let mut level_cost_opts = options::LevelOptions::new();
    level_cost_opts.cuts = Some(options::Cuts::Standard);

    let opts = options::Options::default()
        .with_budget(options::Budget::Ticks(options::work_ticks!(50_000)))
        .with_level_override(cost_lvl, level_cost_opts)
        .with_time_limit(options::time_limit!(10 s));

    let out = b.build()?.solve(&opts)?;
    if out.verdict() == solve::Verdict::Optimal {
        for lvl in out.levels() {
            println!(
                "level {:?}: {:?} = {:?}",
                lvl.level,
                lvl.verdict(),
                lvl.objective
            );
        }
    }

    Ok(())
}
