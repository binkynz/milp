//! Demonstrates lowering a mixed linear/indicator/cardinality problem into
//! `milp_model::kernel::model::Model`, running sparse propagation, solving the LP
//! relaxation via `milp_model::lp_bridge::session::LpSession`, and completing a
//! discrete assignment cleanly.

use std::error::Error;
use std::sync::Arc;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{builder, column, constraint, objective};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::lp_bridge::{completion, session};
use milp_model::policy;

fn main() -> Result<(), Box<dyn Error>> {
    let mut mb = builder::Builder::new();
    let sw = mb.add_binary()?;
    let x = mb.add_column(column::Column::bounded(
        0,
        10,
        column::Integrality::Continuous,
    )?)?;
    mb.add_linear_domain(
        vec![(sw, 1), (x, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )?;
    mb.add_indicator_domain(
        sw,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::If,
        vec![(x, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )?;
    mb.add_level(
        objective::Sense::Minimize,
        vec![(sw, 4), (x, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )?;

    let prob = mb.build()?;
    let pol = policy::MipPolicy::default();
    pol.validate()?;

    let km = Arc::new(model::Model::from_problem(&prob)?);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());

    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new(Arc::clone(&km));
    let prop_out = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
    println!("propagation: {prop_out:?}");

    let mut lp = session::LpSession::from_kernel_model(&km, pol.lp_bridge)?;
    let lp_out = lp.solve(
        session::LpRequest::from_policy(&pol.lp_bridge),
        None,
        &mut clk,
    )?;
    println!("lp relaxation: {lp_out:?}");

    let comp = completion::solve_exact_completion(
        &completion::CompletionRequest::new(&km, &[(sw, 1)], &pol.lp_bridge),
        None,
        &mut clk,
    );
    println!("exact completion (sw=1): {comp:?}");

    Ok(())
}
