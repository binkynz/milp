#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_core::{clock, raw, scale as core_scale};
use milp_exact::number;
use milp_simplex::{model as simplex_model, policy as simplex_policy};

use crate::polish;

#[test]
fn remaining_presolve_budget_reports_none_when_exhausted_and_zero_budget_blocks_polish() {
    let opts = crate::LpOptions::new().with_pivot_limit(5);
    let clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    assert!(super::remaining_presolve_budget_after_pivots(&opts, 4, &clk).is_some());
    assert!(super::remaining_presolve_budget_after_pivots(&opts, 5, &clk).is_none());
    assert!(super::remaining_presolve_budget_after_pivots(&opts, 9, &clk).is_none());

    let work_opts = crate::LpOptions::new().with_work_limit(1);
    let mut spent_clk =
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    spent_clk.record(
        clock::CounterFamily::Scan,
        clock::DetClock::work_units_to_sub_ticks(1),
    );
    assert!(super::remaining_presolve_budget_after_pivots(&work_opts, 0, &spent_clk).is_none());

    assert_eq!(polish::ZERO_BUDGET.pivots.get(), 0);
    assert_eq!(polish::ZERO_BUDGET.work, clock::QuantizedCap::ZERO);
}

#[test]
fn build_presolved_optimal_solution_returns_overflow_on_zero_col_scale() {
    let empty_terms = simplex_model::term::Terms::new([]).expect("empty terms");
    let (builder, _) = simplex_model::builder::Builder::new()
        .objective(empty_terms)
        .expect("objective");
    let model = builder.build();
    let obj = crate::MirrorObjective {
        sense: crate::LpSense::Minimize,
        terms: Vec::new(),
        rescale: core_scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            number::Rational::one(),
            number::Rational::zero(),
        ),
    };
    let col_scales = [number::Rational::zero()];
    let input = super::PresolveInput {
        model: &model,
        policy: simplex_policy::SimplexPolicy::default(),
        prime_bounds: &[(Some(0), Some(1))],
        rows: &[],
        objective: &obj,
        col_scales: &col_scales,
    };
    let err = super::build_presolved_optimal_solution(
        &input,
        &number::Rational::zero(),
        &[number::Rational::one()],
        0,
        0,
    )
    .expect_err("zero col scale must fail closed with Overflow");
    assert_eq!(err, crate::LpError::Overflow);
}
