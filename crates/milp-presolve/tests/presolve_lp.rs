#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Integration tests verifying presolve equality/probing substitutions preserve LP lowering.

use milp_core::{clock, domain, problem, space};
use milp_model::kernel::structure;
use milp_model::lp_bridge::direct;
use milp_model::policy;
use milp_presolve::{aggregate, emit, probing, record, replay, working};

#[test]
fn equality_substitution_declines_objective_above_coeff_limit_and_lowers_to_lp() {
    let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
    let half_limit = 1_i64 << 45;

    // Case 1: Substituting `x = 2 * y` updates `y`'s objective coeff to `3 * 2^45 > 2^46`.
    let mut b1 = problem::builder::Builder::new();
    let x1 = b1.add_integer(0, 10).expect("x1");
    let y1 = b1.add_integer(0, 5).expect("y1");
    b1.add_linear_domain(vec![(x1, 1), (y1, -2)], domain::Range::Equal(0), origin(0))
        .expect("eq1");
    b1.add_linear_domain(vec![(x1, 1), (y1, 1)], domain::Range::AtMost(9), origin(1))
        .expect("ineq1");
    b1.objective(vec![(x1, half_limit), (y1, half_limit)])
        .expect("obj1");
    let prob1 = b1.build().expect("prob1");

    let mut clk1 = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut ws1 = working::Working::from_problem(&prob1, None, &mut clk1).expect("ws1");
    let prog1 = aggregate::substitute_equalities_with_policy(
        &mut ws1,
        space::Acceptance::Every,
        policy::PerMille::const_clamped(500),
        policy::PositiveU64::const_new(1_000_000_000),
        None,
        &mut clk1,
    )
    .expect("aggregate 1");
    assert!(!prog1);
    assert!(
        !ws1.log
            .records
            .iter()
            .any(|r| matches!(r, record::Record::Substituted { .. })),
        "equality substitution must decline when objective coeff exceeds 2^46"
    );
    let red1 = emit::emit_reduced(&ws1, &prob1, None, &mut clk1).expect("emit_reduced 1");
    direct::lower_problem(&red1.problem).expect("LP lowering 1 must succeed");

    // Case 2: Substituting `x = 2^45 * y` updates `y`'s objective coeff to `2^91 > i64::MAX`.
    let mut b2 = problem::builder::Builder::new();
    let x2 = b2.add_integer(0, half_limit).expect("x2");
    let y2 = b2.add_binary().expect("y2");
    b2.add_linear_domain(
        vec![(x2, 1), (y2, -half_limit)],
        domain::Range::Equal(0),
        origin(10),
    )
    .expect("eq2");
    b2.add_linear_domain(
        vec![(x2, 1), (y2, 1)],
        domain::Range::AtMost(domain::BOUND_LIMIT),
        origin(11),
    )
    .expect("ineq2");
    b2.objective(vec![(x2, domain::COEFFICIENT_LIMIT)])
        .expect("obj2");
    let prob2 = b2.build().expect("prob2");

    let mut clk2 = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk2).expect("ws2");
    let prog2 = aggregate::substitute_equalities_with_policy(
        &mut ws2,
        space::Acceptance::Every,
        policy::PerMille::const_clamped(500),
        policy::PositiveU64::const_new(1_000_000_000),
        None,
        &mut clk2,
    )
    .expect("aggregate 2");
    assert!(!prog2);
    assert!(
        !ws2.log
            .records
            .iter()
            .any(|r| matches!(r, record::Record::Substituted { .. })),
        "equality substitution must decline when objective coeff exceeds i64::MAX"
    );
    let red2 = emit::emit_reduced(&ws2, &prob2, None, &mut clk2).expect("emit_reduced 2");
    direct::lower_problem(&red2.problem).expect("LP lowering 2 must succeed");
}

#[test]
fn probing_substitution_declines_objective_above_coeff_limit_and_lowers_to_lp() {
    let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
    let half_limit = 1_i64 << 45;

    // Case 1: Probing substitution would yield `3 * 2^45` in `(2^46, i64::MAX]`.
    let mut b1 = problem::builder::Builder::new();
    let z1 = b1.add_binary().expect("z1");
    let x1 = b1.add_integer(0, 4).expect("x1");
    b1.add_indicator(
        z1,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(x1, 1)],
        problem::scalar::LinearRange::eq(0),
        origin(10),
    )
    .expect("ind0");
    b1.add_indicator(
        z1,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x1, 1)],
        problem::scalar::LinearRange::eq(2),
        origin(11),
    )
    .expect("ind1");
    b1.add_linear_domain(
        vec![(x1, 1), (z1, 1)],
        domain::Range::AtMost(10),
        origin(12),
    )
    .expect("lin");
    b1.objective(vec![(x1, half_limit), (z1, half_limit)])
        .expect("obj1");
    let prob1 = b1.build().expect("prob1");

    let mut clk1 = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut ws1 = working::Working::from_problem(&prob1, None, &mut clk1).expect("ws1");
    let mut imps1 = structure::ImplicationTable::new();
    let _ = probing::run(
        &mut ws1,
        &mut imps1,
        space::Acceptance::Every,
        None,
        &mut clk1,
    )
    .expect("probing1");
    assert!(
        !ws1.log
            .records
            .iter()
            .any(|r| matches!(r, record::Record::ProbingAggregated { .. })),
        "probing aggregation must decline when objective coeff exceeds 2^46"
    );
    let red1 = emit::emit_reduced(&ws1, &prob1, None, &mut clk1).expect("emit_reduced 1");
    direct::lower_problem(&red1.problem).expect("LP lowering 1 must succeed");
    let mut rclk1 = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    replay::verify_replay(&prob1, &ws1.log.records, None, &mut rclk1).expect("replay 1");

    // Case 2: Probing substitution would yield `2^46 * 2^45 = 2^91 > i64::MAX`.
    let mut b2 = problem::builder::Builder::new();
    let z2 = b2.add_binary().expect("z2");
    let x2 = b2.add_integer(0, half_limit).expect("x2");
    b2.add_indicator(
        z2,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(x2, 1)],
        problem::scalar::LinearRange::eq(0),
        origin(20),
    )
    .expect("ind20");
    b2.add_indicator(
        z2,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x2, 1)],
        problem::scalar::LinearRange::eq(half_limit),
        origin(21),
    )
    .expect("ind21");
    b2.add_linear_domain(
        vec![(x2, 1), (z2, 1)],
        domain::Range::AtMost(domain::BOUND_LIMIT),
        origin(22),
    )
    .expect("lin2");
    b2.objective(vec![(x2, domain::COEFFICIENT_LIMIT)])
        .expect("obj2");
    let prob2 = b2.build().expect("prob2");

    let mut clk2 = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk2).expect("ws2");
    let mut imps2 = structure::ImplicationTable::new();
    let _ = probing::run(
        &mut ws2,
        &mut imps2,
        space::Acceptance::Every,
        None,
        &mut clk2,
    )
    .expect("probing2");
    assert!(
        !ws2.log
            .records
            .iter()
            .any(|r| matches!(r, record::Record::ProbingAggregated { .. })),
        "probing aggregation must decline when objective coeff exceeds i64::MAX"
    );
    let red2 = emit::emit_reduced(&ws2, &prob2, None, &mut clk2).expect("emit_reduced 2");
    direct::lower_problem(&red2.problem).expect("LP lowering 2 must succeed");
    let mut rclk2 = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    replay::verify_replay(&prob2, &ws2.log.records, None, &mut rclk2).expect("replay 2");
}
