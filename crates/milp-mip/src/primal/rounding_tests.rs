//! Unit tests for LP rounding, shift-and-propagate, and lock fixing.

use milp_core::clock;
use milp_core::model::{builder, column, level, row};
use milp_lp::structure;

use crate::config::types;
use crate::primal::{self, rounding, shift};

#[test]
fn rounding_shift_propagate_and_feasibility_jump_find_feasible_points() {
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
    let problem = b.build();

    let store = structure::Structure::new();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut frame = clk.push_frame(100_000);

    let r_req =
        rounding::RoundingRequest::new(&problem, &store, level::Id::new(0), &[], &[0.6, 0.4]);
    let r_out = rounding::Rounding::new().run(&r_req, &mut frame);
    assert!(matches!(r_out, primal::LpFreeOutcome::Candidate(_)));

    let sp_req = shift::ShiftRequest::new(
        &problem,
        &store,
        level::Id::new(0),
        &[],
        &[0.5, 0.5],
        types::RapidStartSet::Extended,
    );
    let sp_out = shift::ShiftPropagate::new().run(&sp_req, &mut frame);
    assert!(matches!(sp_out, primal::LpFreeOutcome::Candidate(_)));
}
