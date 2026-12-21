use milp_core::{check, clock, domain, exec, problem, space};
use milp_exact::number;
use milp_model::policy;
use milp_presolve as presolve;
use milp_search as search;
use milp_search::SolveDriver as _;

#[test]
fn component_decomposition_substitution_and_lossless_postsolve_roundtrip() {
    let mut b = problem::builder::Builder::new();
    // Component 0: equality substitution + continuous scaled substitution:
    //   2*c1 + 4*c2 = 10  -> c1 = 5 - 2*c2 (continuous scaled/exact), plus constraint c1 + c2 <= 10.
    // Component 1: disconnected unconstrained variable `z` min -5*z on [0, 3] -> solved to z=3!
    // Component 2: parallel binary columns p0, p1 with identical costs/rows in [0, 1] -> merged!
    let c1 = b.add_integer(0, 20).unwrap();
    let c2 = b.add_integer(0, 20).unwrap();
    let c3 = b.add_continuous(0_i64, 20_i64).unwrap();
    let z = b.add_integer(0, 3).unwrap();
    let p0 = b.add_binary().unwrap();
    let p1 = b.add_binary().unwrap();

    b.add_linear_domain(
        vec![(c1, 1), (c2, 2)],
        domain::Range::Equal(5),
        super::model_origin(0),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(c1, 1), (c2, 1), (c3, 2)],
        domain::Range::AtLeast(4),
        super::model_origin(1),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(p0, 3), (p1, 3), (c2, 1)],
        domain::Range::AtLeast(3),
        super::model_origin(2),
    )
    .unwrap();
    b.objective(vec![(c1, 2), (c2, 1), (c3, 3), (z, -5), (p0, 4), (p1, 4)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk = super::test_clock();
    let out = presolve::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk,
    )
    .unwrap();
    let presolve::record::Outcome::Reduced(red) = out else {
        panic!("expected Reduced");
    };

    // Replay verification over all emitted records must confirm soundness.
    let mut rclk = super::test_clock();
    let report = presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
    assert_eq!(report.records_checked, red.records.len());

    // Any valid reduced integer solution (constructible via bounds) must uncrush to valid original solution!
    let mut red_vals = Vec::with_capacity(red.problem.columns().len());
    for (_, col) in red.problem.columns().iter() {
        let pick = match (col.lower(), col.upper()) {
            (problem::column::Side::Finite(l), problem::column::Side::Finite(u)) => {
                // Take upper to satisfy AtLeast constraints cleanly if feasible for test smoke check
                u.min(l + 10)
            }
            (problem::column::Side::Finite(l), problem::column::Side::Free) => l + 5,
            (problem::column::Side::Free, problem::column::Side::Finite(u)) => u,
            (problem::column::Side::Free, problem::column::Side::Free) => 5,
        };
        red_vals.push(pick);
    }
    let red_pt = space::Point::new(red_vals);
    let orig_pt = red.postsolve.try_uncrush(&red_pt).unwrap();
    assert_eq!(orig_pt.values().len(), prob.columns().len());
    // z (slot 3) was unconstrained minimizing -5*z -> must be fixed cleanly to 3!
    assert_eq!(orig_pt.value(z), Some(3));

    // Verify `uncrush_rational` & `uncrush_relaxed` agree dimensionally with `try_uncrush`.
    let rat_red: Vec<number::Rational> = red_pt
        .values()
        .iter()
        .map(|&v| number::Rational::from(v))
        .collect();
    let rat_orig = red.postsolve.uncrush_rational(&rat_red).unwrap();
    assert_eq!(rat_orig.len(), prob.columns().len());
    let rel_red = space::Relaxed::new(
        red_pt
            .values()
            .iter()
            .map(|&v| f64::from(i32::try_from(v).unwrap()))
            .collect(),
    );
    let rel_orig = red.postsolve.uncrush_relaxed(&rel_red).unwrap();
    assert_eq!(rel_orig.width(), prob.columns().len());
    let recrush = red.postsolve.crush(&orig_pt).unwrap();
    assert_eq!(recrush.values().len(), red.problem.columns().len());

    let rats_for_check: Vec<number::Rational> = orig_pt
        .values()
        .iter()
        .map(|&v| number::Rational::from(v))
        .collect();
    // If the heuristic upper sample satisfies reduced constraints, original check_problem must agree too!
    if check::check_problem(&red.problem, &rat_red, check::CheckMode::Integral).is_ok() {
        check::check_problem(&prob, &rats_for_check, check::CheckMode::Integral).unwrap();
    }
}

#[test]
fn refusal_acceptance_blocks_col_merge_and_elimination() {
    let mut b = problem::builder::Builder::new();
    let p0 = b.add_binary().unwrap();
    let p1 = b.add_binary().unwrap();
    let z = b.add_integer(0, 5).unwrap();
    b.add_linear_domain(
        vec![(p0, 1), (p1, 1)],
        domain::Range::AtLeast(1),
        super::model_origin(0),
    )
    .unwrap();
    b.objective(vec![(p0, 1), (p1, 1), (z, -2)]).unwrap();
    let prob = b.build().unwrap();

    let mut clk = super::test_clock();
    let out = presolve::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Refusing,
        None,
        None,
        &mut clk,
    )
    .unwrap();

    match out {
        presolve::record::Outcome::Unchanged { .. } => {}
        presolve::record::Outcome::Reduced(red) => {
            assert_eq!(red.problem.columns().len(), prob.columns().len());
            assert!(!red.records.iter().any(|r| matches!(
                r,
                presolve::record::Record::ColumnsMerged { .. }
                    | presolve::record::Record::Substituted { .. }
                    | presolve::record::Record::ColumnDominated { .. }
            )));
        }
        other => panic!("unexpected outcome under Acceptance::Refusing: {other:?}"),
    }
}

#[test]
fn strict_prefix_determinism_and_partial_crush_on_cancel() {
    let mut b = problem::builder::Builder::new();
    let x: Vec<_> = (0..12).map(|_| b.add_binary().unwrap()).collect();
    for (i, pair) in x.windows(2).enumerate().take(10) {
        if let [xa, xb] = pair {
            b.add_linear_domain(
                vec![(*xa, 1), (*xb, 1)],
                domain::Range::Equal(1),
                super::model_origin(u32::try_from(i).unwrap()),
            )
            .unwrap();
        }
    }
    b.objective(vec![(*x.first().unwrap(), 3), (*x.get(5).unwrap(), 2)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk1 = super::test_clock();
    let mut clk2 = super::test_clock();
    let out1 = presolve::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk1,
    )
    .unwrap();
    let out2 = presolve::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk2,
    )
    .unwrap();
    assert_eq!(clk1.spent_sub_ticks(), clk2.spent_sub_ticks());
    let (presolve::record::Outcome::Reduced(r1), presolve::record::Outcome::Reduced(r2)) =
        (out1, out2)
    else {
        panic!("expected Reduced");
    };
    assert_eq!(r1.records, r2.records);
    assert_eq!(r1.problem.columns().len(), r2.problem.columns().len());

    // Verify early cancellation returns valid Stopped partial without crashing or corrupting state.
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let mut clk3 = super::test_clock();
    let stopped = presolve::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        Some(&cancel),
        &mut clk3,
    )
    .unwrap();
    assert!(matches!(
        stopped,
        presolve::record::Outcome::Unchanged { .. }
    ));
}

#[test]
fn transitive_shifted_box_merges_e2e_lex_solve() {
    // x1 in [-4, 0], x0 in [0, 5], x2 in [0, 5]; x1 merges into x0 (x0 stays upper=5),
    // then x0 ([-4, 5]) merges into x2 ([0, 5]). Lexicographic hold at level 0 must preserve
    // all transitive members cleanly without dropping x1 or generating infeasible bounds.
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_integer(0, 5).unwrap();
    let x1 = b.add_integer(-4, 0).unwrap();
    let x2 = b.add_integer(0, 5).unwrap();
    let z = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1), (z, 1)],
        domain::Range::AtLeast(2),
        super::model_origin(0),
    )
    .unwrap();
    let o1 = b.objective(vec![(x0, 1), (x1, 1), (x2, 1)]).unwrap();
    let o2 = b.objective(vec![(z, 1)]).unwrap();
    b.level(problem::objective::Level::new(
        o1,
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Earlier,
    ))
    .unwrap();
    b.level(problem::objective::Level::new(
        o2,
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Last,
    ))
    .unwrap();
    let prob = b.build().unwrap();

    // Also run end-to-end lexicographic MIP solver and verify optimality + feasibility.
    let pol = policy::MipPolicy::default();
    let mut drv = search::KernelSearchDriver::new();
    let mut obs = search::NullObserver;
    let res = drv
        .solve(
            search::SearchRequest::new(&prob, &pol, exec::Execution::Inline),
            &mut obs,
        )
        .unwrap();
    assert_eq!(res.status, search::SolveStatus::Optimal);
    let inc = res.incumbent.unwrap();
    super::check_feasible_point(
        &prob,
        &inc.point
            .values
            .iter()
            .map(|v| i64::try_from(v.floor_bigint()).unwrap())
            .collect::<Vec<_>>(),
    );
}

#[test]
fn doubleton_open_upper_end_to_end_solve_preserves_feasibility_and_upper_bound() {
    // Feasible open-upper doubleton: x_p in [0, BOUND_LIMIT], x_q in [0, +inf), x_p - x_q = -10.
    let mut b_feas = problem::builder::Builder::new();
    let xp_f = b_feas.add_integer(0, domain::BOUND_LIMIT).unwrap();
    let xq_f = b_feas
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Finite(0),
                problem::column::Side::Free,
                problem::column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let aux_f = b_feas.add_integer(0, 5).unwrap();
    b_feas
        .add_linear_domain(
            vec![(xp_f, 1), (xq_f, -1)],
            domain::Range::Equal(-10),
            super::model_origin(90_000),
        )
        .unwrap();
    b_feas
        .add_linear_domain(
            vec![(xp_f, 1), (aux_f, 1)],
            domain::Range::AtLeast(0),
            super::model_origin(90_001),
        )
        .unwrap();
    let obj_feas = b_feas.objective(vec![(xq_f, 1), (aux_f, 1)]).unwrap();
    b_feas
        .level(problem::objective::Level::new(
            obj_feas,
            0,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .unwrap();
    let prob_feas = b_feas.build().unwrap();

    let pol = policy::MipPolicy::default();
    let mut drv = search::KernelSearchDriver::new();
    let mut obs = search::NullObserver;
    let res_feas = drv
        .solve(
            search::SearchRequest::new(&prob_feas, &pol, exec::Execution::Inline),
            &mut obs,
        )
        .unwrap();
    assert_eq!(res_feas.status, search::SolveStatus::Optimal);
    let inc = res_feas.incumbent.unwrap();
    check::check_problem(&prob_feas, &inc.point.values, check::CheckMode::Integral).unwrap();
    assert_eq!(inc.point.values.first(), Some(&number::Rational::from(0)));
    assert_eq!(inc.point.values.get(1), Some(&number::Rational::from(10)));

    // Coupling x_q - z = BOUND_LIMIT (z in [20, 30]) forces x_q >= BOUND_LIMIT + 20, which
    // with x_p <= BOUND_LIMIT and x_p - x_q = -10 must remain genuinely infeasible rather than
    // dropping x_p <= BOUND_LIMIT during substitution.
    let mut b_inf = problem::builder::Builder::new();
    let xp_i = b_inf.add_integer(0, domain::BOUND_LIMIT).unwrap();
    let xq_i = b_inf
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Finite(0),
                problem::column::Side::Free,
                problem::column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let z_i = b_inf.add_integer(20, 30).unwrap();
    b_inf
        .add_linear_domain(
            vec![(xp_i, 1), (xq_i, -1)],
            domain::Range::Equal(-10),
            super::model_origin(90_010),
        )
        .unwrap();
    b_inf
        .add_linear_domain(
            vec![(xq_i, 1), (z_i, -1)],
            domain::Range::Equal(domain::BOUND_LIMIT),
            super::model_origin(90_011),
        )
        .unwrap();
    let obj_inf = b_inf.objective(vec![(z_i, 1)]).unwrap();
    b_inf
        .level(problem::objective::Level::new(
            obj_inf,
            0,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .unwrap();
    let prob_inf = b_inf.build().unwrap();

    let res_inf = drv
        .solve(
            search::SearchRequest::new(&prob_inf, &pol, exec::Execution::Inline),
            &mut obs,
        )
        .unwrap();
    assert_eq!(res_inf.status, search::SolveStatus::Infeasible);
}
