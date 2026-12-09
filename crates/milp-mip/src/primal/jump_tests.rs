//! Unit tests for feasibility-jump, cutoff-jump, and breakout walks.

use milp_core::clock;
use milp_core::model::{builder, column, level, row};

use crate::node::candidate;
use crate::primal::{self, jump};

#[test]
fn feasibility_jump_and_breakout_find_feasible_points() {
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

    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut frame = clk.push_frame(100_000);
    let mut rng = clock::DeterministicRng::new(7, 0, 0, clock::WorkerId::MAIN);
    let j_req = jump::JumpRequest::new(
        &problem,
        level::Id::new(0),
        &[],
        &[0, 0],
        jump::JumpConfig::default(),
    );
    let j_out = jump::FeasibilityJump::new().run(&j_req, &mut rng, &mut frame);
    assert!(matches!(j_out, primal::LpFreeOutcome::Candidate(_)));
    let b_req = jump::BreakoutRequest::new(&problem, level::Id::new(0), &[], &[0, 0]);
    let b_out = jump::Breakout::new().run(&b_req, &mut rng, &mut frame);
    assert!(matches!(b_out, primal::LpFreeOutcome::Candidate(_)));
}

#[test]
fn feasibility_jump_repairs_equality_constrained_variables() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    let z = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::equal(
        vec![(x, 1), (y, 1), (z, 1)],
        2,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj = b.objective(vec![(x, 1), (y, 2), (z, 3)]).unwrap();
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

    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut frame = clk.push_frame(100_000);
    let mut rng = clock::DeterministicRng::new(13, 0, 0, clock::WorkerId::MAIN);
    let j_req = jump::JumpRequest::new(
        &problem,
        level::Id::new(0),
        &[],
        &[0, 0, 0],
        jump::JumpConfig::default(),
    );
    let j_out = jump::FeasibilityJump::new().run(&j_req, &mut rng, &mut frame);
    assert!(matches!(j_out, primal::LpFreeOutcome::Candidate(_)));
}

#[test]
fn feasibility_jump_two_opt_repairs_coupled_equality_swap() {
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::equal(
        vec![(x0, 1), (x1, 1)],
        1,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    b.add_row(row::Row::at_least(
        vec![(x1, 1)],
        1,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    let obj = b.objective(vec![(x0, 1), (x1, 1)]).unwrap();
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

    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut frame = clk.push_frame(100_000);
    let mut rng = clock::DeterministicRng::new(29, 0, 0, clock::WorkerId::MAIN);
    let cfg = jump::JumpConfig {
        idle_limit: 0,
        ..jump::JumpConfig::default()
    };
    let req = jump::JumpRequest::new(&problem, level::Id::new(0), &[], &[1, 0], cfg);
    match jump::FeasibilityJump::new().run(&req, &mut rng, &mut frame) {
        primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt)) => {
            assert_eq!(pt.values(), &[0, 1]);
        }
        other => panic!("expected 2-opt equality swap to find [0, 1], got {other:?}"),
    }
}
