#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Integration test covering filtered reduced-cost extraction paired with branch
//! trail fixing deduction.

use std::sync::Arc;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{builder, column, constraint, objective};
use milp_exact::{number, value};
use milp_model::kernel::structure;
use milp_model::lp_bridge::verify;
use milp_model::policy;
use milp_search::branch::{reduced_costs, trail};
use milp_simplex::{model as simplex_model, policy as simplex_policy, session, solve};

#[test]
fn filtered_reduced_cost_extraction_preserves_fixings_and_prunes_dominated() {
    // Problem: min x0 + 10 x1 + 2 x2 + 100 x_fixed + 5 x_cont,
    // s.t. x0 >= 1, x1 >= 0, x2 >= 0, x_fixed == 1, x_cont >= 0.
    let mut mb = builder::Builder::new();
    let px0 = mb.add_integer(1, 5).unwrap();
    let px1 = mb.add_binary().unwrap();
    let px2 = mb.add_integer(0, 10).unwrap();
    let pxf = mb.add_integer(1, 1).unwrap();
    let pxc = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(px0, 1), (px1, 1), (px2, 1), (pxf, 1), (pxc, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(px0, 1), (px1, 10), (px2, 2), (pxf, 100), (pxc, 5)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let mut sb = simplex_model::builder::Builder::new();
    let x0 = sb
        .column(simplex_model::column::Bounds::new(1, 5).unwrap())
        .unwrap();
    let x1 = sb
        .column(simplex_model::column::Bounds::new(0, 1).unwrap())
        .unwrap();
    let x2 = sb
        .column(simplex_model::column::Bounds::new(0, 10).unwrap())
        .unwrap();
    let xf = sb
        .column(simplex_model::column::Bounds::new(1, 1).unwrap())
        .unwrap();
    let xc = sb
        .column(simplex_model::column::Bounds::new(0, 10).unwrap())
        .unwrap();
    sb.row(
        simplex_model::term::Terms::from_values([(x0, 1), (x1, 1), (x2, 1), (xf, 1), (xc, 1)])
            .unwrap(),
        domain::Range::AtLeast(2),
    )
    .unwrap();
    let (sb, _) = sb
        .objective(
            simplex_model::term::Terms::from_values([
                (x0, 1),
                (x1, 10),
                (x2, 2),
                (xf, 100),
                (xc, 5),
            ])
            .unwrap(),
        )
        .unwrap();
    let sm = Arc::new(sb.build());
    let mut sess = session::Session::new(
        sm,
        simplex_policy::SimplexPolicy {
            bound: simplex_policy::BoundEvaluationPolicy::Direct,
            ..Default::default()
        },
    );
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
        .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
    let view = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
        solve::Outcome::Optimal(view) => view,
        other => panic!("expected optimal LP, got {other:?}"),
    };
    let col_map = [x0, x1, x2, xf, xc];
    let col_int = [
        column::Integrality::Integer,
        column::Integrality::Integer,
        column::Integrality::Integer,
        column::Integrality::Integer,
        column::Integrality::Continuous,
    ];
    let tr = trail::BranchTrail::from_problem(&prob).unwrap();

    // LP optimal objective = 1 + 100 = 101; nonbasic rc: x1=10, x2=2, xc=5.
    // Cutoff = 105 -> gap = 4: x1 (rc=10, delta=0 < 1) fixes x1<=0; x2 (rc=2, delta=2 < 10) fixes x2<=2.
    let cutoff = number::Rational::from(105_i64);
    let mut clk_all = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let bundle_all = verify::extract_safe_reduced_costs_filtered(
        &view,
        &col_map,
        &col_int,
        policy::BoundEvalMode::Direct,
        None,
        &mut clk_all,
    )
    .unwrap()
    .unwrap();
    let mut clk_filt = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let bundle_filt = verify::extract_safe_reduced_costs_filtered(
        &view,
        &col_map,
        &col_int,
        policy::BoundEvalMode::Direct,
        Some(&cutoff),
        &mut clk_filt,
    )
    .unwrap()
    .unwrap();

    assert!(
        bundle_filt.entries.len() <= bundle_all.entries.len(),
        "filtered entries should exclude fixed/non-tightening columns"
    );
    // Fixed column `xf` must not survive filtered extraction.
    assert!(!bundle_filt.entries.iter().any(|e| e.column == pxf));

    let lp_lb = number::Rational::from_value(bundle_all.lp_bound);
    let mut clk_prop_all =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let fix_all = reduced_costs::ReducedCostFixer::deduce_fixings_from_raw(
        &prob,
        &tr,
        &bundle_all,
        &lp_lb,
        &cutoff,
        structure::global_validity(),
        &mut clk_prop_all,
    );
    let mut clk_prop_filt =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let fix_filt = reduced_costs::ReducedCostFixer::deduce_fixings_from_raw(
        &prob,
        &tr,
        &bundle_filt,
        &lp_lb,
        &cutoff,
        structure::global_validity(),
        &mut clk_prop_filt,
    );
    assert_eq!(fix_filt, fix_all);
    assert!(
        clk_prop_filt.family_count(clock::CounterFamily::Propagation)
            <= clk_prop_all.family_count(clock::CounterFamily::Propagation)
    );

    // Looser cutoff where gap = 250 prevents both x1 (delta=25 >= 1) and x2 (delta=125 >= 10).
    let loose_cutoff = number::Rational::from(351_i64);
    let bundle_none = verify::extract_safe_reduced_costs_filtered(
        &view,
        &col_map,
        &col_int,
        policy::BoundEvalMode::Direct,
        Some(&loose_cutoff),
        &mut clk_filt,
    )
    .unwrap();
    assert!(bundle_none.is_none());

    // Dominated cutoff (< lp_bound = 101) returns None with zero Scan ops charged.
    let mut clk_dom = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let dom_cutoff = number::Rational::from(100_i64);
    let bundle_dom = verify::extract_safe_reduced_costs_filtered(
        &view,
        &col_map,
        &col_int,
        policy::BoundEvalMode::Direct,
        Some(&dom_cutoff),
        &mut clk_dom,
    )
    .unwrap();
    assert!(bundle_dom.is_none());
    assert_eq!(clk_dom.family_count(clock::CounterFamily::Scan), 0);
    assert_eq!(
        verify::ReducedCostMagnitude::from_positive_value(value::Value::from_i128(8)),
        verify::ReducedCostMagnitude::from_rational(number::Rational::from(8_i64)),
    );
}
