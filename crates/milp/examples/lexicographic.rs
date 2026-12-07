//! Multi-objective lexicographic solve with relative hold tolerance, per-level fluent
//! `LevelOptions` overrides (`UnsettledExactPolicy`), exact `Decimal` objective coefficients,
//! and deterministic tie-breaking.

use std::str::FromStr as _;

use milp::{exact, model, options, solve};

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
        [
            (q0, exact::Decimal::from_str("100.0")?),
            (q1, exact::Decimal::from_str("105.0")?),
        ],
        exact::Decimal::from_str("0.0")?,
        model::HoldRule::RelativeTolerance(options::tolerance_ratio!(2 / 100)),
    )?;
    let facilities_lvl = b.add_level(
        model::Sense::Minimize,
        [(f0, 1), (f1, 1)],
        0,
        model::HoldRule::Exact,
    )?;
    b.add_tie_break(f0, model::TieDirection::Maximize)?;

    let level_cost_opts = options::LevelOptions::new()
        .with_cuts(options::Cuts::Standard)
        .with_budget(options::Budget::Units(options::work_units!(25_000)));
    let level_facilities_opts =
        options::LevelOptions::new().with_unsettled_exact(options::UnsettledExactPolicy::Stop);

    let opts = options::Options::default()
        .with_budget(options::Budget::Units(options::work_units!(50_000)))
        .with_level_override(cost_lvl, level_cost_opts)
        .with_level_override(facilities_lvl, level_facilities_opts)
        .with_time_limit(options::time_limit!(10 s));

    let out = b.build()?.solve(&opts)?;
    if out.status() == solve::Status::Optimal {
        for lvl in out.levels() {
            let dec = lvl
                .objective
                .as_ref()
                .and_then(exact::Rational::to_decimal_string);
            println!(
                "level {:?}: {:?} = {:?} (decimal={dec:?})",
                lvl.level, lvl.status, lvl.objective
            );
        }
    }

    Ok(())
}
