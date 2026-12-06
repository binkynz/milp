//! Unit tests for LP-guided diving and root-sprint heuristics.

use std::sync::Arc;

use milp_core::clock;
use milp_core::model::{builder, column, level, row};
use milp_lp::{basis, node as lp_node, solver, structure};

use crate::config;
use crate::primal::{dive, sprint};

#[test]
fn diving_driver_and_root_sprint_find_candidates() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_least(
        vec![(x, 1), (y, 1)],
        1,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj = b.objective(vec![(x, 2), (y, 3)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = Arc::new(b.build());

    let mut nlp = lp_node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let _ = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    let parent_basis = nlp.save_basis(basis::WeightRetention::Keep);
    let store = structure::Structure::new();
    let cfg = config::EngineConfig::default();

    let mut frame = clk.push_frame(50_000);
    let dreq = dive::DiveRequest::new(
        &problem,
        &store,
        level::Id::new(0),
        dive::DiveStrategy::Coefficient,
        &[],
        &cfg.search.dive,
    );
    let d_out = dive::DivingDriver::new().run(&dreq, &mut nlp, Some(&parent_basis), &mut frame);
    assert!(matches!(d_out, dive::DiveOutcome::Candidate(_)));
    let _ = frame.finish();

    let mut rng = clock::DeterministicRng::new(1, 0, 0, clock::WorkerId::MAIN);
    let sreq = sprint::RootSprintRequest::new(&problem, &store, level::Id::new(0), &cfg, 0);
    let s_out = sprint::RootSprint::new().run(&sreq, &mut nlp, &mut clk, &mut rng);
    assert!(matches!(s_out, dive::DiveOutcome::Candidate(_)));
}
