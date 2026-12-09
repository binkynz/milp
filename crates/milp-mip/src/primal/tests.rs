//! Unit tests for primal bounds helpers and incremental row evaluator.

use std::sync::Arc;

use milp_core::clock;
use milp_core::model::{builder, column, level, row};
use milp_core::space::point;
use milp_exact::number;
use milp_lp::structure;
use milp_presolve::postsolve;

use crate::config;
use crate::node::{candidate, state};
use crate::primal;

#[test]
fn submit_candidate_verifies_and_updates_shared_incumbent() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_least(
        vec![(x, 1), (y, 1)],
        1,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj = b.objective(vec![(x, 2), (y, 5)]).unwrap();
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

    let ctx = state::LevelContext::new(
        Arc::clone(&problem),
        Arc::clone(&problem),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        level::Id::new(0),
        Vec::new(),
    );
    let cfg = config::EngineConfig::default();
    let mut shared = state::SharedState::new(2, &cfg);
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let first = primal::submit_candidate(
        &ctx,
        &mut shared,
        candidate::CandidatePoint::OriginalIntegral(point::Point::new(vec![0, 1])),
        &mut clk,
    );
    assert!(first.is_some());
    assert_eq!(
        shared.incumbent_objective(),
        Some(&number::Rational::from(5))
    );

    let second = primal::submit_candidate(
        &ctx,
        &mut shared,
        candidate::CandidatePoint::OriginalIntegral(point::Point::new(vec![1, 0])),
        &mut clk,
    );
    assert!(second.is_some());
    assert_eq!(
        shared.incumbent_objective(),
        Some(&number::Rational::from(2))
    );
}

#[test]
fn exact_interval_floor_and_ceil_handle_all_sign_combinations_without_overflow() {
    let cases = [
        (5_i128, 2_i128, 2_i128, 3_i128),
        (-5, 2, -3, -2),
        (4, 2, 2, 2),
        (-4, 2, -2, -2),
        (5, -2, -3, -2),
        (-5, -2, 2, 3),
        (7, -3, -3, -2),
        (-7, -3, 2, 3),
        (6, -3, -2, -2),
        (-6, -3, 2, 2),
        (0, -3, 0, 0),
        (0, 3, 0, 0),
    ];
    for (num, den, expected_floor, expected_ceil) in cases {
        assert_eq!(
            primal::exact_interval_floor(num, den),
            expected_floor,
            "floor({num}/{den})"
        );
        assert_eq!(
            primal::exact_interval_ceil(num, den),
            expected_ceil,
            "ceil({num}/{den})"
        );
    }
    assert_eq!(primal::exact_interval_floor(5, 0), 0);
    assert_eq!(primal::exact_interval_ceil(5, 0), 0);
    assert_eq!(primal::exact_interval_floor(i128::MIN, -1), i128::MAX);
    assert_eq!(primal::exact_interval_ceil(i128::MIN, -1), i128::MAX);
    assert_eq!(primal::exact_interval_ceil(i128::MIN, 2), -(1_i128 << 126));
}
