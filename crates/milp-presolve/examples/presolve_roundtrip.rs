//! Round-trip example demonstrating presolve reductions, `Structure` inspection, postsolve
//! uncrushing, and exact verification with `milp_core::check`.

use std::borrow::Cow;

use milp_core::check;
use milp_core::domain;
use milp_core::model::{builder, column, row};
use milp_core::space::{acceptor, point};
use milp_exact::number;
use milp_presolve::{outcome, primal, settings};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let s = pb.column_domain(domain::Bounds::new(0, 10)?, column::Integrality::Continuous)?;
    let tag = row::Tag::new(0);

    // Subsumed packing constraint `x0 + x1 <= 1` and strictly stronger `x0 + x1 + x2 <= 1`.
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    // Defining equality forcing `s` to become an implied integer equal to `2 - x0`.
    pb.row_domain(
        vec![(s, 1), (x0, 1)],
        domain::Range::Equal(2),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(x0, -4), (x1, -2), (x2, -1), (s, 1)])?;
    let original = pb.build();

    let res = primal::Presolve::run(
        &original,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );

    let reduced = match res {
        outcome::Outcome::Reduced(r) => r,
        other => return Err(format!("unexpected presolve outcome: {other:?}").into()),
    };

    let structure = reduced.structure();
    println!(
        "reduced: {} cols, {} rows | cliques={}, row_classes={}, implications={}",
        reduced.problem().columns().len(),
        reduced.problem().rows().len(),
        structure.cliques.records().len(),
        structure.row_classes.records().len(),
        structure.implications.records().len(),
    );

    // Construct a reduced integral solution setting `x0 = 1` (surviving columns depend on substitutions).
    let mut red_vals = vec![0_i64; reduced.problem().columns().len()];
    if let Some((orig_pos, _)) = reduced
        .problem()
        .columns()
        .iter()
        .enumerate()
        .find(|(_, (id, _))| reduced.postsolve().original(*id) == Some(x0))
        && let Some(slot) = red_vals.get_mut(orig_pos)
    {
        *slot = 1;
    }
    let red_pt = point::Point::new(red_vals);
    let orig_pt: Cow<'_, point::Point> = reduced.postsolve().uncrush(&red_pt);

    let rational: Vec<number::Rational> = orig_pt
        .values()
        .iter()
        .copied()
        .map(number::Rational::from)
        .collect();
    let levels = check::check_problem(&original, &rational, check::CheckMode::Integral)?;
    println!(
        "verified original point {:?} -> objective {:?}",
        orig_pt.values(),
        levels
    );

    Ok(())
}
