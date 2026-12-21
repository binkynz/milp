//! Integration tests for exact primal presolve, native indicators/cardinalities,
//! generalized cardinality covering refutation, postsolve, decomposition, and replay.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use proptest::prelude::*;

use milp_core::{check, clock, domain, exec, problem, space};
use milp_exact::number;
use milp_model::kernel;
use milp_model::policy;
use milp_presolve as presolve;
use milp_search as search;
use milp_search::SolveDriver as _;

fn test_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default())
}

fn model_origin(tag: u32) -> problem::constraint::Origin {
    problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
}

fn check_feasible_point(prob: &problem::Problem, vals: &[i64]) {
    let rats: Vec<number::Rational> = vals.iter().map(|&v| number::Rational::from(v)).collect();
    check::check_problem(prob, &rats, check::CheckMode::Integral).unwrap();
}

#[test]
fn generalized_cardinality_covering_refutation_ladder_all_budgets_and_scales() {
    // Test across N = 10, 25, 60 switches (exceeding legacy MAX_BIG_M_SWITCH_COUNT = 16 cliff)
    // and K = 1, 2, 3 (generalizing beyond AtMostOne-only refutation).
    for (n_switches, k_budget) in [(10_usize, 1_u32), (25, 2), (60, 3)] {
        let mut b = problem::builder::Builder::new();
        let mut switches = Vec::with_capacity(n_switches);
        let mut outputs = Vec::with_capacity(n_switches);

        for _ in 0..n_switches {
            switches.push(b.add_binary().unwrap());
            outputs.push(b.add_integer(0, 100).unwrap());
        }

        // Native cardinality sum_{s} u_s <= K
        b.add_cardinality(
            switches.clone(),
            problem::constraint::CardinalitySense::AtMost,
            k_budget,
            model_origin(0),
        )
        .unwrap();

        // Each switch activates a distinct output variable `y_s` via native Indicator:
        // alternating ActiveOn::One and ActiveOn::Zero patterns via `z_s == 0 => y_s <= 0`!
        let mut cover_terms = Vec::with_capacity(n_switches);
        for (i, (&u_s, &y_s)) in switches.iter().zip(outputs.iter()).enumerate() {
            // Alternate polarity cleanly: for even indices u_s == 0 => y_s == 0 (`ActiveOn::Zero`),
            // for odd indices y_s <= 10 * u_s (`linear`). Both paths must couple seamlessly!
            if i % 2 == 0 {
                b.add_indicator_domain(
                    u_s,
                    problem::constraint::ActiveOn::Zero,
                    problem::constraint::IndicatorMode::If,
                    vec![(y_s, 1)],
                    domain::Range::AtMost(0),
                    model_origin(u32::try_from(i + 1).unwrap()),
                )
                .unwrap();
                // And cap y_s when u_s == 1 via linear or indicator: y_s <= 20
                b.add_indicator_domain(
                    u_s,
                    problem::constraint::ActiveOn::One,
                    problem::constraint::IndicatorMode::If,
                    vec![(y_s, 1)],
                    domain::Range::AtMost(20),
                    model_origin(u32::try_from(n_switches + i + 1).unwrap()),
                )
                .unwrap();
            } else {
                // y_s - 20 * u_s <= 0 -> when u_s == 0, y_s <= 0; when u_s == 1, y_s <= 20.
                b.add_linear_domain(
                    vec![(y_s, 1), (u_s, -20)],
                    domain::Range::AtMost(0),
                    model_origin(u32::try_from(i + 1).unwrap()),
                )
                .unwrap();
            }
            cover_terms.push((y_s, 1));
        }

        // Covering target requires strictly MORE than K * 20: infeasible!
        let impossible_target = i64::from(k_budget) * 20 + 1;
        b.add_linear_domain(
            cover_terms,
            domain::Range::AtLeast(impossible_target),
            model_origin(10_000),
        )
        .unwrap();
        b.objective(vec![(*switches.first().unwrap(), 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut pol = policy::PresolvePolicy::default();
        pol.indicator = policy::IndicatorPresolve::SixPhase {
            big_m_numeric_limit: policy::PositiveU64::const_new(5),
        };
        let out =
            presolve::Presolve::run(&prob, pol, space::Acceptance::Every, None, None, &mut clk)
                .unwrap();

        match out {
            presolve::record::Outcome::Infeasible {
                contradiction,
                records,
                ..
            } => {
                let mut rclk = test_clock();
                let rep = presolve::replay::verify_replay(
                    &prob,
                    &records,
                    Some(&contradiction),
                    &mut rclk,
                );
                assert!(
                    rep.is_ok(),
                    "failed confirming infeasibility for N={n_switches}, K={k_budget}: {contradiction:?}, err={rep:?}"
                );
            }
            other => panic!(
                "expected Infeasible for N={n_switches}, K={k_budget}, target={impossible_target}, got {other:?}"
            ),
        }
    }
}

#[test]
fn indicator_probing_arbitrary_row_lengths_with_many_distractors() {
    // Verify row lengths 12, 30, 60 (exceeding legacy len > 8 cap) propagate cleanly
    // even when preceded by > 64 unrelated native indicators (`MAX_INDICATOR_PRIORITY_COUNT = 64` eliminated).
    for row_len in [12_usize, 30, 60] {
        let mut b = problem::builder::Builder::new();
        let n_distractors = 80_usize;
        let mut dist_lits = Vec::with_capacity(n_distractors);
        let mut dist_ys = Vec::with_capacity(n_distractors);
        for _ in 0..n_distractors {
            dist_lits.push(b.add_binary().unwrap());
            dist_ys.push(b.add_integer(0, 10).unwrap());
        }
        for (i, (&dl, &dy)) in dist_lits.iter().zip(dist_ys.iter()).enumerate() {
            let active = if i % 2 == 0 {
                problem::constraint::ActiveOn::One
            } else {
                problem::constraint::ActiveOn::Zero
            };
            b.add_indicator_domain(
                dl,
                active,
                problem::constraint::IndicatorMode::If,
                vec![(dy, 1)],
                domain::Range::AtMost(5),
                model_origin(u32::try_from(i).unwrap()),
            )
            .unwrap();
        }

        // Real coupled block: switch `z` + long payload row of length `row_len` + coupling inequality!
        let z = b.add_binary().unwrap();
        let mut long_vars = Vec::with_capacity(row_len);
        for _ in 0..row_len {
            long_vars.push(b.add_integer(0, 10).unwrap());
        }

        // z == 1 => sum_{j=0..row_len} v_j >= 5 * row_len  (possible)
        // coupled with unconditional row of length row_len: sum_{j=0..row_len} v_j <= 2 * row_len!
        // Thus z == 1 is infeasible over the full length-`row_len` row -> must probe-fix `z = 0`!
        let ind_terms: Vec<(problem::column::Id, i64)> =
            long_vars.iter().map(|&v| (v, 1)).collect();
        b.add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            ind_terms,
            domain::Range::AtLeast(i64::try_from(5 * row_len).unwrap()),
            model_origin(5_000),
        )
        .unwrap();

        let row_terms: Vec<(problem::column::Id, i64)> =
            long_vars.iter().map(|&v| (v, 1)).collect();
        b.add_linear_domain(
            row_terms,
            domain::Range::AtMost(i64::try_from(2 * row_len).unwrap()),
            model_origin(5_001),
        )
        .unwrap();
        b.objective(vec![(z, -10)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut pol = policy::PresolvePolicy::default();
        pol.indicator = policy::IndicatorPresolve::SixPhase {
            big_m_numeric_limit: policy::PositiveU64::const_new(5),
        };
        let out =
            presolve::Presolve::run(&prob, pol, space::Acceptance::Every, None, None, &mut clk)
                .unwrap();
        let presolve::record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced for row_len={row_len}");
        };

        let z_fixed_to_zero = red.records.iter().any(|r| {
            matches!(
                r,
                presolve::record::Record::ColumnFixed {
                    column,
                    value: 0,
                    ..
                } if *column == z
            )
        });
        assert!(
            z_fixed_to_zero,
            "probing must refute z=1 across row_len={row_len} past 80 distractors!"
        );

        let red_pt = space::Point::new(vec![0; red.problem.columns().len()]);
        let orig_pt = red.postsolve.try_uncrush(&red_pt).unwrap();
        check_feasible_point(&prob, orig_pt.values());
    }
}

#[test]
fn feasible_both_branch_tightening_harvested_and_checked() {
    // Switch z in {0, 1}, x in [0, 100]:
    //   z == 0 => x <= 7
    //   z == 1 => x <= 9
    // Neither branch fails, yet common bound `x <= 9` MUST be harvested cleanly!
    let mut b = problem::builder::Builder::new();
    let z = b.add_binary().unwrap();
    let x = b.add_integer(0, 100).unwrap();
    b.add_indicator_domain(
        z,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(x, 1)],
        domain::Range::AtMost(7),
        model_origin(0),
    )
    .unwrap();
    b.add_indicator_domain(
        z,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x, 1)],
        domain::Range::AtMost(9),
        model_origin(1),
    )
    .unwrap();
    // Couple z and x so trivial block solver doesn't just vanish without exercising indicator pairing/probing
    // (or add extra integer coupling variable w in [0, 200] with 3 vars >= 2 rows).
    let w = b.add_integer(0, 200).unwrap();
    let y = b.add_integer(0, 200).unwrap();
    let q = b.add_integer(0, 200).unwrap();
    let k = b.add_integer(0, 200).unwrap();
    b.add_linear_domain(
        vec![(x, 1), (w, 1), (y, 1), (q, 1), (k, 1)],
        domain::Range::AtLeast(5),
        model_origin(2),
    )
    .unwrap();
    b.objective(vec![(z, 1), (x, 2), (w, 1), (y, 1), (q, 1), (k, 1)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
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

    let tightened_x = red.records.iter().any(|r| {
        matches!(
            r,
            presolve::record::Record::BoundTightened {
                column,
                upper,
                ..
            } if *column == x && upper.is_some_and(|u| u <= 9)
        )
    });
    assert!(
        tightened_x,
        "expected common branch bound x <= 9 to be harvested: {:?}",
        red.records
    );
}

#[test]
fn top_k_gap_fixes_mandatory_switch_for_budget_k_eq_2() {
    // 5 switches u_0..u_4 with sum u_s <= 2.
    // u_0 yields delta=100, while u_1..u_4 each yield delta=10.
    // Covering constraint sum y_s >= 105: omitting u_0 gives max = 10 + 10 = 20 < 105!
    // Therefore generalized O(k log k) refutation MUST force u_0 = 1!
    let mut b = problem::builder::Builder::new();
    let u: Vec<_> = (0..5).map(|_| b.add_binary().unwrap()).collect();
    let y: Vec<_> = (0..5).map(|_| b.add_integer(0, 200).unwrap()).collect();

    b.add_cardinality(
        u.clone(),
        problem::constraint::CardinalitySense::AtMost,
        2,
        model_origin(0),
    )
    .unwrap();

    for (i, (&ui, &yi)) in u.iter().zip(y.iter()).enumerate() {
        let cap = if i == 0 { 100 } else { 10 };
        b.add_indicator_domain(
            ui,
            problem::constraint::ActiveOn::Zero,
            problem::constraint::IndicatorMode::If,
            vec![(yi, 1)],
            domain::Range::AtMost(0),
            model_origin(u32::try_from(i + 1).unwrap()),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(yi, 1)],
            domain::Range::AtMost(cap),
            model_origin(u32::try_from(10 + i).unwrap()),
        )
        .unwrap();
    }

    let cover: Vec<_> = y.iter().map(|&yi| (yi, 1)).collect();
    b.add_linear_domain(cover, domain::Range::AtLeast(105), model_origin(50))
        .unwrap();
    b.objective(vec![(*u.first().unwrap(), 10)]).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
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

    let u0 = *u.first().unwrap();
    let u0_fixed = red.records.iter().any(|r| {
        matches!(
            r,
            presolve::record::Record::ColumnFixed {
                column,
                value: 1,
                ..
            } if *column == u0
        )
    });
    assert!(
        u0_fixed,
        "expected top-K margin deduction to force u[0] = 1: {:?}",
        red.records
    );
}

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
        model_origin(0),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(c1, 1), (c2, 1), (c3, 2)],
        domain::Range::AtLeast(4),
        model_origin(1),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(p0, 3), (p1, 3), (c2, 1)],
        domain::Range::AtLeast(3),
        model_origin(2),
    )
    .unwrap();
    b.objective(vec![(c1, 2), (c2, 1), (c3, 3), (z, -5), (p0, 4), (p1, 4)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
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
    let mut rclk = test_clock();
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
        model_origin(0),
    )
    .unwrap();
    b.objective(vec![(p0, 1), (p1, 1), (z, -2)]).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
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
                model_origin(u32::try_from(i).unwrap()),
            )
            .unwrap();
        }
    }
    b.objective(vec![(*x.first().unwrap(), 3), (*x.get(5).unwrap(), 2)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk1 = test_clock();
    let mut clk2 = test_clock();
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
    let mut clk3 = test_clock();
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
fn probing_and_cover_continuity_ladder() {
    fn build_switch_cover_instance(
        m_switches: usize,
        r_rows: usize,
    ) -> (problem::Problem, problem::column::Id) {
        let mut b = problem::builder::Builder::new();
        let k_budget = u32::try_from((m_switches / 5).max(1)).unwrap();
        let mut switches = Vec::with_capacity(m_switches);
        let mut flow = Vec::with_capacity(m_switches);
        for _ in 0..m_switches {
            switches.push(b.add_binary().unwrap());
            flow.push(b.add_integer(0, 200).unwrap());
        }
        b.add_cardinality(
            switches.clone(),
            problem::constraint::CardinalitySense::AtMost,
            k_budget,
            model_origin(0),
        )
        .unwrap();
        for (idx, (&sw, &fl)) in switches.iter().zip(flow.iter()).enumerate() {
            let cap = if idx == 0 { 150_i64 } else { 5_i64 };
            b.add_indicator_domain(
                sw,
                problem::constraint::ActiveOn::Zero,
                problem::constraint::IndicatorMode::If,
                vec![(fl, 1)],
                domain::Range::AtMost(0),
                model_origin(u32::try_from(idx + 1).unwrap()),
            )
            .unwrap();
            b.add_linear_domain(
                vec![(fl, 1)],
                domain::Range::AtMost(cap),
                model_origin(u32::try_from(1_000 + idx).unwrap()),
            )
            .unwrap();
        }
        // Multiple mixed knapsack/cover constraints requiring switch 0 active (`u_0 == 1`).
        let rhs_cover = 150_i64;
        for r in 0..r_rows {
            let mut terms = Vec::with_capacity(m_switches);
            for (idx, &fl) in flow.iter().enumerate() {
                let coeff = if idx == 0 || r == 0 || (idx + r).is_multiple_of(3) {
                    1_i64
                } else {
                    2_i64
                };
                terms.push((fl, coeff));
            }
            b.add_linear_domain(
                terms,
                domain::Range::AtLeast(rhs_cover),
                model_origin(u32::try_from(2_000 + r).unwrap()),
            )
            .unwrap();
        }
        let u0 = *switches.first().unwrap();
        b.objective(vec![(u0, 10)]).unwrap();
        (b.build().unwrap(), u0)
    }

    let mut work_per_probe = Vec::new();
    for &(m_switches, r_rows) in &[
        (10_usize, 10_usize),
        (24, 15),
        (25, 15),
        (30, 15),
        (60, 20),
        (120, 30),
    ] {
        let (prob, u0) = build_switch_cover_instance(m_switches, r_rows);
        let mut clk = test_clock();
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
            panic!("expected Reduced for M={m_switches}, R={r_rows}");
        };
        let u0_fixed = red.records.iter().any(|r| {
            matches!(
                r,
                presolve::record::Record::ColumnFixed {
                    column,
                    value: 1,
                    ..
                } if *column == u0
            )
        });
        assert!(
            u0_fixed,
            "expected u0 forced to 1 across M={m_switches}, R={r_rows}"
        );
        let mut rclk = test_clock();
        let report = presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
        assert_eq!(report.records_checked, red.records.len());
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(red.counts.work_sub_ticks);
        let probes = u64::try_from(red.counts.columns_probed.max(1)).unwrap_or(1);
        work_per_probe.push((m_switches, spent_wu / probes));
    }

    // Check smooth continuity across legacy M=24 -> M=25 cliff without abrupt collapse or spike.
    let w24 = work_per_probe
        .iter()
        .find(|&&(m, _)| m == 24)
        .map(|&(_, w)| w)
        .unwrap_or(1);
    let w25 = work_per_probe
        .iter()
        .find(|&&(m, _)| m == 25)
        .map(|&(_, w)| w)
        .unwrap_or(1);
    assert!(
        w25 <= w24.saturating_mul(4).max(1_000),
        "discontinuity between M=24 ({w24}) and M=25 ({w25})"
    );

    // Budget prefix property at {25%, 50%, 75%, 100%, 200%} of completed work on (30, 15).
    let (prob_prefix, _) = build_switch_cover_instance(30, 15);
    let mut full_clk = test_clock();
    let presolve::record::Outcome::Reduced(full_red) = presolve::Presolve::run(
        &prob_prefix,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut full_clk,
    )
    .unwrap() else {
        panic!("expected Reduced on P(30, 15)");
    };
    let full_sub = full_red.counts.work_sub_ticks.max(10_240);
    for pct in [25_u64, 50, 75, 100, 200] {
        let cap_sub = full_sub.saturating_mul(pct) / 100;
        let mut pclk = test_clock();
        let mut frame = pclk.push_frame_sub_ticks(cap_sub);
        let res = presolve::Presolve::run(
            &prob_prefix,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            frame.clock_mut(),
        )
        .unwrap();
        let _ = frame.finish();
        let recs = match res {
            presolve::record::Outcome::Reduced(r) => r.records,
            presolve::record::Outcome::Stopped(s) => s.partial.records,
            presolve::record::Outcome::Unchanged { .. } => Vec::new(),
            other => panic!("unexpected prefix outcome at {pct}%: {other:?}"),
        };
        let mut vclk = test_clock();
        presolve::replay::verify_replay(&prob_prefix, &recs, None, &mut vclk).unwrap();
        assert!(
            full_red.records.starts_with(&recs),
            "expected strict record prefix at {pct}% ({} vs {} records)",
            recs.len(),
            full_red.records.len()
        );
        if pct >= 200 {
            assert_eq!(
                recs, full_red.records,
                "expected identical record list at {pct}% budget"
            );
        }
    }

    // Verify `probing_roi` policy toggle (`On` vs `Off`) executes cleanly and genuinely alters pacing:
    // 1) Yielding switch-cover problem still proves u0 == 1 under `Switch::Off`.
    let (prob_roi, u0_roi) = build_switch_cover_instance(30, 15);
    let mut pol_roi_off = policy::PresolvePolicy::default();
    pol_roi_off.probing_roi = policy::Switch::Off;
    let mut clk_roi_off = test_clock();
    let presolve::record::Outcome::Reduced(red_off) = presolve::Presolve::run(
        &prob_roi,
        pol_roi_off,
        space::Acceptance::Every,
        None,
        None,
        &mut clk_roi_off,
    )
    .unwrap() else {
        panic!("expected Reduced on switch-cover instance with probing_roi = Off");
    };
    assert!(
        red_off.records.iter().any(|r| {
            matches!(
                r,
                presolve::record::Record::ColumnFixed {
                    column,
                    value: 1,
                    ..
                } if *column == u0_roi
            )
        }),
        "expected u0 forced to 1 even when probing_roi = Switch::Off"
    );
    let mut vclk_off = test_clock();
    presolve::replay::verify_replay(&prob_roi, &red_off.records, None, &mut vclk_off).unwrap();

    // 2) High-yield probing gadget ladder: a 2-step binary chain `bin_i -> mid_i -> cont_ik >= 10`
    //    cannot be solved by 1-row complementary pairing, so probing harvests all tightenings
    //    under both `probing_roi = Switch::On` and `Switch::Off`, while on an unyielding model
    //    `Switch::On` halts strictly earlier than `Switch::Off`.
    let mut b_yield = problem::builder::Builder::new();
    let mut obj_yield = Vec::new();
    let n_yield_chains = 40_usize;
    let k_yield_cont = 2_usize;
    for i in 0..n_yield_chains {
        let bin_i = b_yield.add_binary().unwrap();
        let mid_i = b_yield.add_binary().unwrap();
        let origin = model_origin(u32::try_from(i).unwrap());
        obj_yield.push((bin_i, 1));
        obj_yield.push((mid_i, 1));
        // `bin_i == 0 => mid_i == 0` (`mid_i - bin_i <= 0`).
        b_yield
            .add_linear_domain(
                vec![(mid_i, 1), (bin_i, -1)],
                domain::Range::AtMost(0),
                origin,
            )
            .unwrap();
        for _k in 0..k_yield_cont {
            let cont_ik = b_yield.add_integer(0, 20).unwrap();
            // `mid_i == 0 => cont_ik >= 10` and `bin_i == 1 => cont_ik >= 10`.
            b_yield
                .add_linear_domain(
                    vec![(mid_i, 10), (cont_ik, 1)],
                    domain::Range::AtLeast(10),
                    origin,
                )
                .unwrap();
            b_yield
                .add_linear_domain(
                    vec![(bin_i, -10), (cont_ik, 1)],
                    domain::Range::AtLeast(0),
                    origin,
                )
                .unwrap();
            obj_yield.push((cont_ik, 1));
        }
    }
    b_yield.objective(obj_yield).unwrap();
    let prob_yield = b_yield.build().unwrap();

    let mut clk_yield_on = test_clock();
    let out_on = presolve::Presolve::run(
        &prob_yield,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk_yield_on,
    )
    .unwrap();
    let mut pol_yield_off = policy::PresolvePolicy::default();
    pol_yield_off.probing_roi = policy::Switch::Off;
    let mut clk_yield_off = test_clock();
    let out_off = presolve::Presolve::run(
        &prob_yield,
        pol_yield_off,
        space::Acceptance::Every,
        None,
        None,
        &mut clk_yield_off,
    )
    .unwrap();
    let counts_on = match out_on {
        presolve::record::Outcome::Reduced(r) => r.counts,
        presolve::record::Outcome::Stopped(s) => s.partial.counts,
        presolve::record::Outcome::Unchanged { counts, .. } => counts,
        other => panic!("unexpected probing_roi = On outcome: {other:?}"),
    };
    let counts_off = match out_off {
        presolve::record::Outcome::Reduced(r) => r.counts,
        presolve::record::Outcome::Stopped(s) => s.partial.counts,
        presolve::record::Outcome::Unchanged { counts, .. } => counts,
        other => panic!("unexpected probing_roi = Off outcome: {other:?}"),
    };
    assert!(
        counts_on.columns_probed >= n_yield_chains && counts_off.columns_probed >= n_yield_chains,
        "expected both On ({}) and Off ({}) to probe all {n_yield_chains} chains",
        counts_on.columns_probed,
        counts_off.columns_probed,
    );
    let expected_tight = n_yield_chains * k_yield_cont;
    assert!(
        counts_on.bounds_tightened >= expected_tight
            && counts_off.bounds_tightened >= expected_tight,
        "expected both On ({}) and Off ({}) to harvest >= {expected_tight} tightenings",
        counts_on.bounds_tightened,
        counts_off.bounds_tightened,
    );

    // Unyielding model: `probing_roi = Switch::On` halts early while `Switch::Off` probes more.
    // Two-row mixed-sense blocks `(3 + k) w_a + 3 w_b + z_i` prevent dual fixing, coefficient
    // tightening, lifting, and single-row tightening while exceeding the sublinear ROI ceiling.
    let mut b_unyield = problem::builder::Builder::new();
    let mut obj_unyield = Vec::new();
    let mut shared_pairs = Vec::new();
    for _ in 0..80_usize {
        let wa = b_unyield.add_continuous(0, 10).unwrap();
        let wb = b_unyield.add_continuous(0, 10).unwrap();
        obj_unyield.push((wa, 1));
        obj_unyield.push((wb, 1));
        shared_pairs.push((wa, wb));
    }
    for i in 0..800_usize {
        let bin_i = b_unyield.add_binary().unwrap();
        let origin = model_origin(u32::try_from(i).unwrap());
        obj_unyield.push((bin_i, 1));
        let (wa, wb) = *shared_pairs.get(i / 10).unwrap();
        for k in 0..16_i64 {
            let coeff_a = 3 + k;
            let rhs_up = 33 + 10 * k;
            b_unyield
                .add_linear_domain(
                    vec![(wa, coeff_a), (wb, 3), (bin_i, 1)],
                    domain::Range::AtMost(rhs_up),
                    origin,
                )
                .unwrap();
            b_unyield
                .add_linear_domain(
                    vec![(wa, coeff_a), (wb, 3), (bin_i, 1)],
                    domain::Range::AtLeast(3),
                    origin,
                )
                .unwrap();
        }
    }
    b_unyield.objective(obj_unyield).unwrap();
    let prob_unyield = b_unyield.build().unwrap();

    let mut clk_uy_on = test_clock();
    let out_uy_on = presolve::Presolve::run(
        &prob_unyield,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk_uy_on,
    )
    .unwrap();
    let mut pol_uy_off = policy::PresolvePolicy::default();
    pol_uy_off.probing_roi = policy::Switch::Off;
    let mut clk_uy_off = test_clock();
    let out_uy_off = presolve::Presolve::run(
        &prob_unyield,
        pol_uy_off,
        space::Acceptance::Every,
        None,
        None,
        &mut clk_uy_off,
    )
    .unwrap();
    let counts_uy_on = match out_uy_on {
        presolve::record::Outcome::Reduced(r) => r.counts,
        presolve::record::Outcome::Stopped(s) => s.partial.counts,
        presolve::record::Outcome::Unchanged { counts, .. } => counts,
        other => panic!("unexpected unyielding On outcome: {other:?}"),
    };
    let counts_uy_off = match out_uy_off {
        presolve::record::Outcome::Reduced(r) => r.counts,
        presolve::record::Outcome::Stopped(s) => s.partial.counts,
        presolve::record::Outcome::Unchanged { counts, .. } => counts,
        other => panic!("unexpected unyielding Off outcome: {other:?}"),
    };
    assert!(
        counts_uy_on.columns_probed < counts_uy_off.columns_probed,
        "expected unyielding probing_roi = On ({counts_uy_on:?}) to stop earlier than bypass Switch::Off ({counts_uy_off:?})"
    );
}

#[test]
fn probing_nonbinary_aggregation_and_lifting() {
    for n_blocks in [4_usize, 16, 64, 256] {
        for k_arity in [1_usize, 2, 3] {
            let mut b = problem::builder::Builder::new();
            let mut y_vars = Vec::with_capacity(n_blocks);
            let mut x_vars = Vec::with_capacity(n_blocks);
            let mut obj_terms = Vec::with_capacity(n_blocks * 2);

            for blk in 0..n_blocks {
                let y = b.add_binary().unwrap();
                // Non-binary integer variable with non-zero lower bound [-10, 20]:
                // When y = 0 => x == -3; when y = 1 => x == 7 (alpha0 = -3, alpha1 = 7).
                let x = b.add_integer(-10, 20).unwrap();
                let z = b.add_integer(0, 8).unwrap();
                let base_tag = u32::try_from(blk * 10 + k_arity * 10_000).unwrap();

                b.add_linear_domain(
                    vec![(x, 1), (y, -30)],
                    domain::Range::AtMost(-3),
                    model_origin(base_tag),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(x, 1), (y, 30)],
                    domain::Range::AtLeast(-3),
                    model_origin(base_tag + 1),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(x, 1), (y, 30)],
                    domain::Range::AtMost(37),
                    model_origin(base_tag + 2),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(x, 1), (y, -30)],
                    domain::Range::AtLeast(-23),
                    model_origin(base_tag + 3),
                )
                .unwrap();
                // Probing-dependent VUB + liftable knapsack inequality (`k_arity` terms):
                // y == 0 => z <= 5 (branch slack on 10*y + z <= 12 is 12 - 5 = 7 > global 12 - 8 = 4).
                b.add_linear_domain(
                    vec![(z, 1), (y, -3)],
                    domain::Range::AtMost(5),
                    model_origin(base_tag + 4),
                )
                .unwrap();
                let mut lift_terms = vec![(y, 10_i64), (z, 1_i64)];
                if k_arity >= 2 {
                    let w = b.add_integer(0, 1).unwrap();
                    b.add_linear_domain(
                        vec![(w, 1), (y, -1)],
                        domain::Range::AtMost(0),
                        model_origin(base_tag + 5),
                    )
                    .unwrap();
                    lift_terms.push((w, 1));
                }
                if k_arity >= 3 {
                    let q = b.add_integer(0, 1).unwrap();
                    b.add_linear_domain(
                        vec![(q, 1), (y, 1)],
                        domain::Range::AtMost(1),
                        model_origin(base_tag + 6),
                    )
                    .unwrap();
                    lift_terms.push((q, 1));
                }
                b.add_linear_domain(
                    lift_terms,
                    domain::Range::AtMost(12),
                    model_origin(base_tag + 7),
                )
                .unwrap();

                obj_terms.push((x, 2));
                obj_terms.push((y, 1));
                obj_terms.push((z, -1));
                y_vars.push(y);
                x_vars.push(x);
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                obj_terms,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .unwrap();
            let prob = b.build().unwrap();

            let mut clk = test_clock();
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
                panic!("expected Reduced for N={n_blocks}, K={k_arity}");
            };
            let mut rclk = test_clock();
            presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();

            let mut pclk = test_clock();
            let mut pws = presolve::working::Working::from_problem(&prob, None, &mut pclk).unwrap();
            let mut pimp = kernel::structure::ImplicationTable::new();
            let probe_prog = presolve::probing::run(
                &mut pws,
                &mut pimp,
                space::Acceptance::Every,
                None,
                &mut pclk,
            )
            .unwrap();
            assert!(
                probe_prog,
                "expected probing progress for N={n_blocks}, K={k_arity}"
            );
            let agg_count = pws
                .records()
                .iter()
                .filter(|r| {
                    matches!(
                        r,
                        presolve::record::Record::ProbingAggregated {
                            at_zero: -3,
                            at_one: 7,
                            ..
                        }
                    )
                })
                .count();
            assert!(
                agg_count >= 1,
                "expected Record::ProbingAggregated for N={n_blocks}, K={k_arity}"
            );

            if n_blocks == 4 {
                assert!(
                    red.records.iter().any(|r| matches!(
                        r,
                        presolve::record::Record::CoefficientTightened { .. }
                    )),
                    "expected Record::CoefficientTightened for N={n_blocks}, K={k_arity}"
                );
                // Verify MIP optimality parity against unpresolved solver and round-trip Postsolve.
                let mut pol_off = policy::MipPolicy::default();
                pol_off.presolve.enabled = policy::Switch::Off;
                let pol_on = policy::MipPolicy::default();

                let req_off = search::SearchRequest::new(&prob, &pol_off, exec::Execution::Inline);
                let mut drv_off = search::KernelSearchDriver::new();
                let mut obs_off = search::NullObserver;
                let res_off = drv_off.solve(req_off, &mut obs_off).unwrap();

                let req_on = search::SearchRequest::new(&prob, &pol_on, exec::Execution::Inline);
                let mut drv_on = search::KernelSearchDriver::new();
                let mut obs_on = search::NullObserver;
                let res_on = drv_on.solve(req_on, &mut obs_on).unwrap();

                assert_eq!(res_off.status, search::SolveStatus::Optimal);
                assert_eq!(res_on.status, search::SolveStatus::Optimal);
                let inc_off = res_off.incumbent.unwrap();
                let inc_on = res_on.incumbent.unwrap();
                assert_eq!(inc_off.point.objective, inc_on.point.objective);

                let int_vals: Vec<i64> = inc_on
                    .point
                    .values
                    .iter()
                    .map(|v| {
                        assert!(v.is_integer());
                        i64::try_from(v.floor_bigint()).expect("i64")
                    })
                    .collect();
                let orig_pt = space::Point::new(int_vals);
                let crushed = red.postsolve.crush(&orig_pt).unwrap();
                let uncrushed = red.postsolve.try_uncrush(&crushed).unwrap();
                check_feasible_point(&prob, uncrushed.values());
                let rat_vals: Vec<number::Rational> = uncrushed
                    .values()
                    .iter()
                    .map(|&v| number::Rational::from(v))
                    .collect();
                let crushed_rat = red.postsolve.crush_rational(&rat_vals).unwrap();
                let uncrushed_rat = red.postsolve.uncrush_rational(&crushed_rat).unwrap();
                assert_eq!(uncrushed_rat.len(), prob.columns().len());
                let red_f64: Vec<f64> = crushed_rat
                    .iter()
                    .map(number::Rational::to_f64_lossy)
                    .collect();
                let relaxed = red
                    .postsolve
                    .uncrush_relaxed(&space::Relaxed::new(red_f64))
                    .unwrap();
                assert_eq!(relaxed.width(), prob.columns().len());
            }
        }
    }
}

#[test]
fn aggregate_min_fill_dynamism_continuity() {
    // Part A: Sparse equality chains of arity L in [2, 3, 5, 16, 40] + divisibility implied integer.
    for len in [2_usize, 3, 5, 16, 40] {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..len)
            .map(|i| {
                if i == 0 {
                    b.add_column(
                        problem::column::Column::sided(
                            problem::column::Side::Free,
                            problem::column::Side::Free,
                            problem::column::Integrality::Continuous,
                        )
                        .unwrap(),
                    )
                    .unwrap()
                } else {
                    b.add_integer(0, 10).unwrap()
                }
            })
            .collect();
        let terms: Vec<_> = vars.iter().map(|&v| (v, 2_i64)).collect();
        b.add_linear_domain(terms, domain::Range::Equal(8), model_origin(0))
            .unwrap();
        // Second equation keeping non-free partners coupled.
        let mut t2 = Vec::with_capacity(len.saturating_sub(1));
        for &v in vars.iter().skip(1) {
            t2.push((v, 1_i64));
        }
        if !t2.is_empty() {
            b.add_linear_domain(t2, domain::Range::AtLeast(1), model_origin(1))
                .unwrap();
        }
        // Third row with continuous variable that must stay continuous (indivisible 2*x_bad + 3*y = 4):
        let x_bad = b.add_continuous(0, 20).unwrap();
        let y_int = b.add_integer(0, 10).unwrap();
        b.add_linear_domain(
            vec![(x_bad, 2), (y_int, 3)],
            domain::Range::Equal(4),
            model_origin(2),
        )
        .unwrap();
        b.objective(vec![(*vars.last().unwrap(), 1), (x_bad, 2)])
            .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = presolve::working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let _ = presolve::clean::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();
        // `vars[0]` has divisible `2*vars[0] + sum 2*y == 8`, so `clean::infer_implied_integers` marks it integer!
        assert!(
            matches!(
                ws.kinds().first().copied(),
                Some(problem::column::Integrality::Integer)
            ),
            "len={len}: expected divisible x_c promoted to implied integer"
        );
        // `x_bad` has indivisible `2*x_bad + 3*y == 4`, so it must stay continuous!
        assert!(
            matches!(
                ws.kinds().get(x_bad.slot()).copied(),
                Some(problem::column::Integrality::Continuous)
            ),
            "len={len}: expected indivisible x_bad kept continuous"
        );

        let mut pclk = test_clock();
        let out = presolve::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut pclk,
        )
        .unwrap();
        let presolve::record::Outcome::Reduced(red) = out else {
            panic!("len={len}: expected Reduced outcome");
        };
        let v0 = vars.first().copied().unwrap();
        assert!(
            red.records.iter().any(|r| {
                matches!(
                    r,
                    presolve::record::Record::Substituted { column, .. } if *column == v0
                )
            }),
            "len={len}: expected vars[0] eliminated by equality substitution"
        );
        let mut vclk = test_clock();
        presolve::replay::verify_replay(&prob, &red.records, None, &mut vclk).unwrap();
    }

    // Part B: Dynamism guard (`aggregate_max_dynamism`), full chain collapse, implied-free before
    // positive-fill ordering, and explicit positive-fill (`net_fill > 0`) budget gating.
    let mut b_dyn = problem::builder::Builder::new();
    let h = b_dyn
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Free,
                problem::column::Side::Free,
                problem::column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let z = b_dyn.add_integer(-10, 10).unwrap();
    let c_free = b_dyn
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Free,
                problem::column::Side::Free,
                problem::column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let partner = b_dyn.add_integer(0, 10).unwrap();
    // High-dynamism hub equality: 1 * h + 10_000_000 * z == 0 (blocked by default max_dynamism = 1_000_000).
    b_dyn
        .add_linear_domain(
            vec![(h, 1), (z, 10_000_000)],
            domain::Range::Equal(0),
            model_origin(0),
        )
        .unwrap();
    b_dyn
        .add_linear_domain(
            vec![(h, 1), (z, 1)],
            domain::Range::AtLeast(0),
            model_origin(1),
        )
        .unwrap();
    // Low-dynamism equality in same instance collapses cleanly regardless.
    b_dyn
        .add_linear_domain(
            vec![(c_free, 1), (partner, -2)],
            domain::Range::Equal(0),
            model_origin(2),
        )
        .unwrap();
    b_dyn
        .add_linear_domain(
            vec![(c_free, 1), (z, 1)],
            domain::Range::AtLeast(-5),
            model_origin(3),
        )
        .unwrap();
    b_dyn.objective(vec![(z, 3), (partner, 1)]).unwrap();
    let prob_dyn = b_dyn.build().unwrap();

    let mut clk_d1 = test_clock();
    let mut ws_d1 = presolve::working::Working::from_problem(&prob_dyn, None, &mut clk_d1).unwrap();
    presolve::aggregate::substitute_equalities_with_policy(
        &mut ws_d1,
        space::Acceptance::Every,
        policy::PerMille::const_clamped(0),
        policy::PositiveU64::const_new(1_000_000),
        None,
        &mut clk_d1,
    )
    .unwrap();
    assert!(
        !ws_d1.eliminated().first().copied().unwrap_or(true),
        "high-dynamism pivot h must be rejected under aggregate_max_dynamism = 1_000_000"
    );
    assert!(
        ws_d1
            .eliminated()
            .get(c_free.slot())
            .copied()
            .unwrap_or(false),
        "low-dynamism implied-free c_free must still collapse under fill_per_mille = 0"
    );

    let mut clk_d2 = test_clock();
    let mut ws_d2 = presolve::working::Working::from_problem(&prob_dyn, None, &mut clk_d2).unwrap();
    presolve::aggregate::substitute_equalities_with_policy(
        &mut ws_d2,
        space::Acceptance::Every,
        policy::PerMille::const_clamped(500),
        policy::PositiveU64::const_new(20_000_000),
        None,
        &mut clk_d2,
    )
    .unwrap();
    assert!(
        ws_d2.eliminated().first().copied().unwrap_or(false),
        "raising aggregate_max_dynamism above 10_000_000 must allow pivot h"
    );

    // Part C: Equality chain collapse, zero/negative-fill-before-positive-fill ordering, and
    // explicit positive-fill (`net_fill > 0`) budget gating.
    let mut b_fill = problem::builder::Builder::new();
    let x_pos = b_fill
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Free,
                problem::column::Side::Free,
                problem::column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let q1 = b_fill.add_integer(0, 10).unwrap();
    let q2 = b_fill.add_integer(0, 10).unwrap();
    let q3 = b_fill.add_integer(0, 10).unwrap();
    // Positive-fill equality on `x_pos`: row len = 4, total degree of `x_pos` = 9 ->
    // net_fill = (4 - 1)*(9 - 1) - (4 + 8) = +12 > 0, exceeding the -5 nnz saved by the chain.
    b_fill
        .add_linear_domain(
            vec![(x_pos, 1), (q1, 1), (q2, 1), (q3, 1)],
            domain::Range::Equal(10),
            model_origin(10),
        )
        .unwrap();
    for k in 0..8_u32 {
        let slack_k = b_fill.add_integer(0, 20).unwrap();
        b_fill
            .add_linear_domain(
                vec![(x_pos, 1), (slack_k, 1), (q1, 1)],
                domain::Range::AtLeast(i64::from(k) + 1),
                model_origin(11 + k),
            )
            .unwrap();
    }
    // Coupled 3-step zero/negative-fill equality chain: c1 -> c2 -> c3 -> q2 (all free).
    let chain: Vec<_> = (0..3)
        .map(|_| {
            b_fill
                .add_column(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Free,
                        problem::column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap()
        })
        .collect();
    let [c0, c1, c2] = chain.as_slice() else {
        panic!("expected 3 chain variables");
    };
    b_fill
        .add_linear_domain(
            vec![(*c0, 1), (*c1, -1)],
            domain::Range::Equal(0),
            model_origin(20),
        )
        .unwrap();
    b_fill
        .add_linear_domain(
            vec![(*c1, 1), (*c2, -1)],
            domain::Range::Equal(1),
            model_origin(21),
        )
        .unwrap();
    b_fill
        .add_linear_domain(
            vec![(*c2, 1), (q2, -1)],
            domain::Range::Equal(2),
            model_origin(22),
        )
        .unwrap();
    b_fill.objective(vec![(q1, 1), (q2, 2), (q3, 3)]).unwrap();
    let prob_fill = b_fill.build().unwrap();

    // `aggregate_fill_per_mille = 0` collapses the entire zero-fill chain while blocking `x_pos`.
    let mut clk_f0 = test_clock();
    let mut ws_f0 =
        presolve::working::Working::from_problem(&prob_fill, None, &mut clk_f0).unwrap();
    presolve::aggregate::substitute_equalities_with_policy(
        &mut ws_f0,
        space::Acceptance::Every,
        policy::PerMille::const_clamped(0),
        policy::PositiveU64::const_new(1_000_000),
        None,
        &mut clk_f0,
    )
    .unwrap();
    for (step, &c_id) in chain.iter().enumerate() {
        assert!(
            ws_f0
                .eliminated()
                .get(c_id.slot())
                .copied()
                .unwrap_or(false),
            "chain node {step} must collapse under fill_per_mille = 0"
        );
    }
    assert!(
        !ws_f0
            .eliminated()
            .get(x_pos.slot())
            .copied()
            .unwrap_or(true),
        "positive-fill pivot x_pos must be blocked under aggregate_fill_per_mille = 0"
    );

    // `aggregate_fill_per_mille = 500` pops all non-positive chain substitutions BEFORE positive-fill `x_pos`.
    let mut clk_f500 = test_clock();
    let mut ws_f500 =
        presolve::working::Working::from_problem(&prob_fill, None, &mut clk_f500).unwrap();
    presolve::aggregate::substitute_equalities_with_policy(
        &mut ws_f500,
        space::Acceptance::Every,
        policy::PerMille::const_clamped(500),
        policy::PositiveU64::const_new(1_000_000),
        None,
        &mut clk_f500,
    )
    .unwrap();
    assert!(
        ws_f500
            .eliminated()
            .get(x_pos.slot())
            .copied()
            .unwrap_or(false),
        "positive-fill pivot x_pos must be eliminated under aggregate_fill_per_mille = 500"
    );
    let _pos_x = ws_f500
        .records()
        .iter()
        .position(|r| {
            matches!(
                r,
                presolve::record::Record::Substituted { column, .. } if *column == x_pos
            )
        })
        .expect("x_pos must emit Substituted record");
    let chain_substs: Vec<_> = ws_f500
        .records()
        .iter()
        .enumerate()
        .filter_map(|(pos, r)| match r {
            presolve::record::Record::Substituted { column, .. } if chain.contains(column) => {
                Some(pos)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        chain_substs.len(),
        chain.len(),
        "expected every chain link to collapse via Substituted"
    );
    let mut vclk_fill = test_clock();
    presolve::replay::verify_replay(&prob_fill, ws_f500.records(), None, &mut vclk_fill).unwrap();

    // Part D: Pure 0-1 set-partitioning (`sum x_j == 1`) preserves multi-occurrence partitioning
    // columns (`deg >= 2`) instead of expanding dense complements into partner inequalities, while
    // zero-cost `deg == 1` singleton slacks across many equality rows remain `O(nnz)` fast.
    let mut b_part = problem::builder::Builder::new();
    let p_vars: Vec<_> = (0..5).map(|_| b_part.add_binary().unwrap()).collect();
    let part_terms: Vec<_> = p_vars.iter().map(|&v| (v, 1_i64)).collect();
    b_part
        .add_linear_domain(part_terms, domain::Range::Equal(1), model_origin(30))
        .unwrap();
    // Couple `p_vars[0]` to a clique/implication row and witness `sum_{1..5} p_vars <= 1`.
    b_part
        .add_linear_domain(
            p_vars.iter().skip(1).map(|&v| (v, 1_i64)).collect(),
            domain::Range::AtMost(1),
            model_origin(31),
        )
        .unwrap();
    let p0 = *p_vars.first().unwrap();
    let p1 = *p_vars.get(1).unwrap();
    b_part
        .add_linear_domain(
            vec![(p0, 1), (p1, -1)],
            domain::Range::AtMost(0),
            model_origin(32),
        )
        .unwrap();
    // Also add 40 equality rows each with a `deg == 1` zero-cost non-implied-free singleton slack
    // (`slack in [1, 100]` so `2 - p0 - p1` can drop below 1, exercising `AggregateTier::Singleton`).
    for row_i in 0..40_u32 {
        let slack = b_part.add_continuous(1, 100).unwrap();
        b_part
            .add_linear_domain(
                vec![(p0, 1), (p1, 1), (slack, 1)],
                domain::Range::Equal(2),
                model_origin(40 + row_i),
            )
            .unwrap();
    }
    b_part
        .objective(p_vars.iter().map(|&v| (v, 1_i64)).collect())
        .unwrap();
    let prob_part = b_part.build().unwrap();

    let mut clk_part = test_clock();
    let mut ws_part =
        presolve::working::Working::from_problem(&prob_part, None, &mut clk_part).unwrap();
    let before_part_wu = clock::DetClock::sub_ticks_to_work_units(clk_part.spent_sub_ticks());
    let progressed_part = presolve::aggregate::substitute_equalities_with_policy(
        &mut ws_part,
        space::Acceptance::Every,
        policy::PerMille::const_clamped(150),
        policy::PositiveU64::const_new(1_000_000),
        None,
        &mut clk_part,
    )
    .unwrap();
    let spent_part_wu = clock::DetClock::sub_ticks_to_work_units(clk_part.spent_sub_ticks())
        .saturating_sub(before_part_wu);
    assert!(progressed_part);
    for (idx, &pv) in p_vars.iter().enumerate() {
        assert!(
            !ws_part.eliminated().get(pv.slot()).copied().unwrap_or(true),
            "pure set-partitioning binary p_vars[{idx}] must stay intact"
        );
    }
    assert!(
        ws_part
            .records()
            .iter()
            .filter(|r| matches!(r, presolve::record::Record::BoundSubstituted { .. }))
            .count()
            == 40,
        "expected all 40 deg == 1 zero-cost singleton slacks eliminated"
    );
    assert!(
        spent_part_wu < 4_096,
        "expected targeted Singleton updates to finish in < 4_096 WU, spent {spent_part_wu}"
    );

    // Part E: Bounded `AggregateTier::Singleton` leaves its defining row live as an inequality,
    // so surviving degree-2 variables in that row must NOT have cached degrees falsely decremented.
    let mut b_deg = problem::builder::Builder::new();
    let c_shared = b_deg.add_continuous(0, 10).unwrap();
    let z_other = b_deg.add_continuous(0, 10).unwrap();
    let s_bounded = b_deg.add_continuous(0, 2).unwrap();
    let w_bounded = b_deg.add_continuous(0, 5).unwrap();
    let w2_bounded = b_deg.add_continuous(0, 5).unwrap();
    // Row 0: c_shared + z_other + s_bounded == 5 -> s_bounded eliminated (Singleton), row stays live as [3, 5]!
    b_deg
        .add_linear_domain(
            vec![(c_shared, 1), (z_other, 1), (s_bounded, 1)],
            domain::Range::Equal(5),
            model_origin(100),
        )
        .unwrap();
    // Row 1: c_shared + w_bounded + w2_bounded == 3 -> c_shared still has deg == 2 (live in Row 0 and Row 1),
    // so c_shared must NOT be eliminated as a Singleton!
    b_deg
        .add_linear_domain(
            vec![(c_shared, 1), (w_bounded, 1), (w2_bounded, 1)],
            domain::Range::Equal(3),
            model_origin(101),
        )
        .unwrap();
    b_deg
        .objective(vec![(z_other, 1), (w_bounded, 2), (w2_bounded, 2)])
        .unwrap();
    let prob_deg = b_deg.build().unwrap();

    let mut clk_deg = test_clock();
    let mut ws_deg =
        presolve::working::Working::from_problem(&prob_deg, None, &mut clk_deg).unwrap();
    presolve::aggregate::substitute_equalities_with_policy(
        &mut ws_deg,
        space::Acceptance::Every,
        policy::PerMille::const_clamped(0),
        policy::PositiveU64::const_new(1_000_000),
        None,
        &mut clk_deg,
    )
    .unwrap();
    assert!(
        !ws_deg
            .eliminated()
            .get(c_shared.slot())
            .copied()
            .unwrap_or(true),
        "c_shared remains degree-2 because bounded Singleton Row 0 stays live"
    );
}

#[test]
fn replay_synchronizes_probing_aggregation_column_merges_and_empty_contradictions() {
    // 1. ProbingAggregated cancels `x - y >= 2` into an empty infeasible row `0 >= 2`.
    let mut b1 = problem::builder::Builder::new();
    let y = b1.add_binary().unwrap();
    let x = b1.add_integer(0, 10).unwrap();
    let r_other = b1
        .add_linear_domain(
            vec![(x, 1), (y, -1)],
            domain::Range::AtLeast(2),
            model_origin(1),
        )
        .unwrap();
    b1.objective(vec![(y, 1)]).unwrap();
    let prob1 = b1.build().unwrap();
    let recs1 = vec![presolve::record::Record::ProbingAggregated {
        column: x,
        binary: y,
        at_zero: 0,
        at_one: 1,
    }];
    let mut rclk1 = test_clock();
    let rep1 = presolve::replay::verify_replay(&prob1, &recs1, None, &mut rclk1)
        .expect("ProbingAggregated empty_infeasible with contradiction=None must verify");
    assert_eq!(rep1.records_checked, 1);
    assert!(!rep1.contradiction_confirmed);

    let err1 = presolve::record::Contradiction::Row {
        row: r_other,
        least: 0,
        most: 0,
    };
    let mut rclk1_err = test_clock();
    let rep1_err = presolve::replay::verify_replay(&prob1, &recs1, Some(&err1), &mut rclk1_err)
        .expect("ProbingAggregated empty-row contradiction witness must confirm");
    assert!(rep1_err.contradiction_confirmed);

    // 2. ColumnsMerged removes `absorbed` from rows so Contradiction::Row does not double-count `absorbed`.
    let mut b2 = problem::builder::Builder::new();
    let c0 = b2.add_integer(0, 2).unwrap();
    let c1 = b2.add_integer(0, 2).unwrap();
    let r_cap = b2
        .add_linear_domain(
            vec![(c0, 1), (c1, 1)],
            domain::Range::AtLeast(3),
            model_origin(10),
        )
        .unwrap();
    b2.objective(vec![(c0, 1), (c1, 1)]).unwrap();
    let prob2 = b2.build().unwrap();
    let recs2 = vec![
        presolve::record::Record::BoundTightened {
            column: c0,
            lower: Some(0),
            upper: Some(1),
            fixing: presolve::record::Fixing::Probed,
        },
        presolve::record::Record::BoundTightened {
            column: c1,
            lower: Some(0),
            upper: Some(1),
            fixing: presolve::record::Fixing::Probed,
        },
        presolve::record::Record::ColumnsMerged {
            into: c0,
            absorbed: c1,
        },
    ];
    let err2 = presolve::record::Contradiction::Row {
        row: r_cap,
        least: 0,
        most: 2,
    };
    let mut rclk2 = test_clock();
    let rep2 = presolve::replay::verify_replay(&prob2, &recs2, Some(&err2), &mut rclk2)
        .expect("ColumnsMerged must strip absorbed from ws.rows before confirm_contradiction");
    assert!(rep2.contradiction_confirmed);
}

#[test]
fn transitive_shifted_box_merges_flatten_run_split_and_preserve_optimal_face_bounds() {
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
        model_origin(0),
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

    let mut clk = test_clock();
    let mut ws = presolve::working::Working::from_problem(&prob, None, &mut clk).unwrap();
    // Simulate two-round transitive shifted merge: Round 0 merges x1 [-4, 0] -> x0 [0, 5];
    // Round 1 merges x0 [-4, 5] -> x2 [0, 5].
    let m1 = presolve::working::ParallelMerge {
        absorbed: u32::try_from(x1.slot()).unwrap(),
        rep: u32::try_from(x0.slot()).unwrap(),
        absorbed_lower: -4,
        absorbed_upper: 0,
        rep_lower: 0,
    };
    let m2 = presolve::working::ParallelMerge {
        absorbed: u32::try_from(x0.slot()).unwrap(),
        rep: u32::try_from(x2.slot()).unwrap(),
        absorbed_lower: -4,
        absorbed_upper: 5,
        rep_lower: 0,
    };
    if let Some(b_slot) = ws.boxes_mut().get_mut(x0.slot()) {
        *b_slot = domain::Bounds::new(-4, 5).unwrap();
    }
    ws.remove_column_from_rows(u32::try_from(x1.slot()).unwrap());
    if let Some(e_slot) = ws.eliminated_mut().get_mut(x1.slot()) {
        *e_slot = true;
    }
    ws.push_merge(m1);
    if let Some(b_slot) = ws.boxes_mut().get_mut(x2.slot()) {
        *b_slot = domain::Bounds::new(-4, 10).unwrap();
    }
    ws.remove_column_from_rows(u32::try_from(x0.slot()).unwrap());
    if let Some(e_slot) = ws.eliminated_mut().get_mut(x0.slot()) {
        *e_slot = true;
    }
    ws.push_merge(m2);

    let emitted = presolve::emit::emit_reduced(&ws, &prob, None, &mut clk).unwrap();
    assert_eq!(emitted.postsolve.runs().len(), 1);
    let run = emitted.postsolve.runs().first().unwrap();
    assert_eq!(run.orig_rep, x2);
    assert_eq!((run.orig_rep_lower, run.orig_rep_upper), (0, 5));
    assert_eq!(
        run.members,
        vec![(x0, 0, 5), (x1, -4, 0)],
        "transitive RunSplit must flatten both x0 and x1 with exact lower/upper hints"
    );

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
    check_feasible_point(
        &prob,
        &inc.point
            .values
            .iter()
            .map(|v| i64::try_from(v.floor_bigint()).unwrap())
            .collect::<Vec<_>>(),
    );
}

#[test]
fn mixed_structure_indicators_shifted_cols_dominance() {
    // (a) Zero-indicator fast path uses minimal scan WU when ws.indicators().is_empty(),
    //     and multi-term WorkingIndicator catches infeasibility triggered on payload term [2].
    let mut b_no_ind = problem::builder::Builder::new();
    let mut obj_no = Vec::new();
    for i in 0..80_usize {
        let y = b_no_ind.add_binary().unwrap();
        let x = b_no_ind.add_integer(0, 100).unwrap();
        b_no_ind
            .add_linear_domain(
                vec![(x, 1), (y, -50)],
                domain::Range::AtMost(10),
                model_origin(u32::try_from(i).unwrap()),
            )
            .unwrap();
        obj_no.push((x, 1));
    }
    b_no_ind.objective(obj_no).unwrap();
    let prob_no_ind = b_no_ind.build().unwrap();
    let mut clk_ind = test_clock();
    let mut ws_ind =
        presolve::working::Working::from_problem(&prob_no_ind, None, &mut clk_ind).unwrap();
    let before_wu = clock::DetClock::sub_ticks_to_work_units(clk_ind.spent_sub_ticks());
    let progressed = presolve::indicator::run(
        &mut ws_ind,
        &prob_no_ind,
        policy::IndicatorPresolveMode::SixPhase,
        Some(16),
        space::Acceptance::Every,
        None,
        &mut clk_ind,
    )
    .unwrap();
    let spent_wu = clock::DetClock::sub_ticks_to_work_units(clk_ind.spent_sub_ticks())
        .saturating_sub(before_wu);
    assert!(!progressed);
    assert!(
        spent_wu <= 10,
        "expected <= 10 WU on empty indicators, spent {spent_wu}"
    );

    // Multi-term indicator (k = 3) with infeasibility anchored on terms[2] -> z forced to 0.
    let mut b_mi = problem::builder::Builder::new();
    let z_ind = b_mi.add_binary().unwrap();
    let t0 = b_mi.add_binary().unwrap();
    let t1 = b_mi.add_binary().unwrap();
    let t2 = b_mi.add_integer(5, 10).unwrap();
    b_mi.add_indicator_domain(
        z_ind,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(t0, 1), (t1, 1), (t2, 1)],
        domain::Range::AtMost(4),
        model_origin(0),
    )
    .unwrap();
    b_mi.add_linear_domain(
        vec![(z_ind, 1), (t0, 1)],
        domain::Range::AtLeast(1),
        model_origin(1),
    )
    .unwrap();
    b_mi.objective(vec![(z_ind, -5), (t0, 1), (t1, 1), (t2, 1)])
        .unwrap();
    let prob_mi = b_mi.build().unwrap();
    let mut clk_mi = test_clock();
    let out_mi = presolve::Presolve::run(
        &prob_mi,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk_mi,
    )
    .unwrap();
    let presolve::record::Outcome::Reduced(red_mi) = out_mi else {
        panic!("expected Reduced on multi-term indicator");
    };
    assert!(
        red_mi
            .records
            .iter()
            .any(|r| matches!(r, presolve::record::Record::ColumnFixed { column, value: 0, .. } if *column == z_ind))
    );

    // (b) Dense long inequality coefficient tightening (`O(L)` work without quadratic blowup).
    for len in [10_usize, 100, 1_000] {
        let mut b_long = problem::builder::Builder::new();
        let vars: Vec<_> = (0..len).map(|_| b_long.add_binary().unwrap()).collect();
        let terms: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, if i == 0 { 10_000_i64 } else { 1 }))
            .collect();
        b_long
            .add_linear_domain(terms, domain::Range::AtMost(10_500), model_origin(0))
            .unwrap();
        b_long.objective(vec![(*vars.first().unwrap(), 1)]).unwrap();
        let prob_long = b_long.build().unwrap();
        let mut clk_long = test_clock();
        let mut ws_long =
            presolve::working::Working::from_problem(&prob_long, None, &mut clk_long).unwrap();
        let b_wu = clk_long.spent_sub_ticks();
        let changed =
            presolve::reduce::tighten_coefficients(&mut ws_long, None, &mut clk_long).unwrap();
        let wu = clock::DetClock::sub_ticks_to_work_units(
            clk_long.spent_sub_ticks().saturating_sub(b_wu),
        );
        assert!(changed);
        assert!(
            wu <= u64::try_from(len).unwrap().saturating_mul(16).max(64),
            "len={len}: tighten_coefficients took {wu} WU"
        );
    }

    // (c) Trivial columns interacting with `level_cols` are protected from elimination.
    let mut b_lvl = problem::builder::Builder::new();
    let lx0 = b_lvl.add_binary().unwrap();
    let lx1 = b_lvl.add_binary().unwrap();
    let obj_main = b_lvl.objective(vec![(lx0, 1)]).unwrap();
    let obj_last = b_lvl.objective(vec![(lx1, 1)]).unwrap();
    b_lvl
        .level(problem::objective::Level::new(
            obj_main,
            0,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Earlier,
        ))
        .unwrap();
    b_lvl
        .level(problem::objective::Level::new(
            obj_last,
            0,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .unwrap();
    b_lvl
        .tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            lx0,
            1,
        ))
        .unwrap();
    let prob_lvl = b_lvl.build().unwrap();
    let mut clk_lvl = test_clock();
    let mut ws_lvl =
        presolve::working::Working::from_problem(&prob_lvl, None, &mut clk_lvl).unwrap();
    let _ =
        presolve::clean::run(&mut ws_lvl, space::Acceptance::Every, None, &mut clk_lvl).unwrap();
    assert!(!ws_lvl.eliminated().first().copied().unwrap_or(true));

    // (d) Shifted-box parallel column groups of size M in [2, 3, 5] with non-zero lower bounds.
    let box_templates = [(5_i64, 12_i64), (-4, 3), (0, 7), (-10, -2), (1, 9)];
    for m_group in [2_usize, 3, 5] {
        let mut b_shift = problem::builder::Builder::new();
        let mut cols = Vec::with_capacity(m_group);
        for &box_spec in box_templates.iter().take(m_group) {
            cols.push(b_shift.add_integer(box_spec.0, box_spec.1).unwrap());
        }
        let c_sum: Vec<_> = cols.iter().map(|&c| (c, 1_i64)).collect();
        b_shift
            .add_linear_domain(c_sum.clone(), domain::Range::AtLeast(1), model_origin(0))
            .unwrap();
        b_shift.objective(c_sum).unwrap();
        let prob_shift = b_shift.build().unwrap();

        let mut clk_s = test_clock();
        let mut ws_s =
            presolve::working::Working::from_problem(&prob_shift, None, &mut clk_s).unwrap();
        assert!(
            presolve::reduce::merge_parallel_cols(
                &mut ws_s,
                space::Acceptance::Every,
                None,
                &mut clk_s,
            )
            .unwrap()
        );
        let red_s = presolve::emit::emit_reduced(&ws_s, &prob_shift, None, &mut clk_s).unwrap();
        let merges_recorded = red_s
            .postsolve
            .records()
            .iter()
            .filter(|r| matches!(r, presolve::record::Record::ColumnsMerged { .. }))
            .count();
        assert_eq!(merges_recorded, m_group.saturating_sub(1));

        // Construct a mid-range reduced point and verify round-trip try_uncrush / uncrush_rational / uncrush_relaxed / crush.
        let mut mid_sum = 0_i64;
        for &box_spec in box_templates.iter().take(m_group) {
            mid_sum += (box_spec.0 + box_spec.1) / 2;
        }
        mid_sum = mid_sum.max(1);
        let red_pt = space::Point::new(vec![mid_sum]);
        let orig_pt = red_s.postsolve.try_uncrush(&red_pt).unwrap();
        check_feasible_point(&prob_shift, orig_pt.values());
        let crushed = red_s.postsolve.crush(&orig_pt).unwrap();
        assert_eq!(crushed.values(), &[mid_sum]);
        let rats = [number::Rational::from(mid_sum)];
        let orig_rat = red_s.postsolve.uncrush_rational(&rats).unwrap();
        let rel_rat = red_s
            .postsolve
            .uncrush_relaxed(&space::Relaxed::new(vec![
                rats.first().unwrap().to_f64_lossy(),
            ]))
            .unwrap();
        let recrushed = red_s.postsolve.crush_rational(&orig_rat).unwrap();
        assert_eq!(rel_rat.width(), orig_rat.len());
        for (i, rat) in orig_rat.iter().enumerate() {
            let cid = problem::column::Id::new(u32::try_from(i).unwrap());
            assert_eq!(rel_rat.value(cid), Some(rat.to_f64_lossy()));
        }
        assert_eq!(recrushed, rats);
    }

    // (e) Bounded binary clique dominance (`x_0 + x_1 <= 1`, closed `[0, 1]` bounds).
    let mut b_dom = problem::builder::Builder::new();
    let d0 = b_dom.add_binary().unwrap();
    let d1 = b_dom.add_binary().unwrap();
    let d2 = b_dom.add_binary().unwrap();
    b_dom
        .add_linear_domain(
            vec![(d0, 1), (d1, 1)],
            domain::Range::AtMost(1),
            model_origin(0),
        )
        .unwrap();
    b_dom
        .add_linear_domain(
            vec![(d0, 1), (d1, 1), (d2, 1)],
            domain::Range::AtLeast(1),
            model_origin(1),
        )
        .unwrap();
    b_dom.objective(vec![(d0, 2), (d1, 5), (d2, 10)]).unwrap();
    let prob_dom = b_dom.build().unwrap();
    let mut clk_dom = test_clock();
    let mut ws_dom =
        presolve::working::Working::from_problem(&prob_dom, None, &mut clk_dom).unwrap();
    assert!(
        presolve::reduce::fix_dominated_cols(
            &mut ws_dom,
            space::Acceptance::Every,
            None,
            &mut clk_dom,
        )
        .unwrap()
    );
    assert_eq!(ws_dom.fixed_value(1), Some(0));
}

type RawRowSpec = (Vec<(usize, i64)>, u8, i64);

struct ProptestMipSpec<'a> {
    n_cols: usize,
    is_int: &'a [bool],
    bounds: &'a [(i64, i64)],
    rows: &'a [RawRowSpec],
    ind_spec: Option<(usize, usize, i64, i64)>,
    card_cols: &'a [usize],
    obj1: &'a [i64],
    obj2: &'a [i64],
}

fn build_proptest_mip(spec: &ProptestMipSpec<'_>) -> Option<problem::Problem> {
    let ProptestMipSpec {
        n_cols,
        is_int,
        bounds,
        rows,
        ind_spec,
        card_cols,
        obj1,
        obj2,
    } = *spec;
    let mut b = problem::builder::Builder::new();
    let mut cols = Vec::with_capacity(n_cols);
    for i in 0..n_cols {
        let &(lo, hi) = bounds.get(i)?;
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let col = if *is_int.get(i)? {
            b.add_integer(lo, hi).ok()?
        } else {
            b.add_continuous(lo, hi).ok()?
        };
        cols.push(col);
    }
    for (r_idx, (r_terms, sense, rhs)) in rows.iter().enumerate() {
        let mut terms = Vec::new();
        for &(c_idx, coeff) in r_terms {
            if coeff != 0
                && let Some(&col) = cols.get(c_idx)
            {
                terms.push((col, coeff));
            }
        }
        if terms.is_empty() {
            continue;
        }
        let range = match sense % 3 {
            0 => domain::Range::AtMost(*rhs),
            1 => domain::Range::AtLeast(*rhs),
            _ => domain::Range::Equal(*rhs),
        };
        let _ = b.add_linear_domain(terms, range, model_origin(u32::try_from(r_idx).ok()?));
    }
    if let Some((bin_idx, pay_idx, coeff, rhs)) = ind_spec
        && let (Some(&bcol), Some(&pcol)) = (cols.get(bin_idx), cols.get(pay_idx))
        && *is_int.get(bin_idx)?
        && bounds.get(bin_idx) == Some(&(0, 1))
        && coeff != 0
    {
        let _ = b.add_indicator_domain(
            bcol,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(pcol, coeff)],
            domain::Range::AtMost(rhs),
            model_origin(10_000),
        );
    }
    let mut uniq_bins = Vec::new();
    for &c_idx in card_cols {
        if let Some(&col) = cols.get(c_idx)
            && *is_int.get(c_idx)?
            && bounds.get(c_idx) == Some(&(0, 1))
            && !uniq_bins.contains(&col)
        {
            uniq_bins.push(col);
        }
    }
    if uniq_bins.len() >= 2 {
        let _ = b.add_cardinality(
            uniq_bins,
            problem::constraint::CardinalitySense::AtMost,
            1,
            model_origin(10_001),
        );
    }
    let o1_terms: Vec<_> = cols
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| Some((c, *obj1.get(i)?)))
        .collect();
    let o2_terms: Vec<_> = cols
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| Some((c, *obj2.get(i)?)))
        .collect();
    let id1 = b.objective(o1_terms).ok()?;
    let id2 = b.objective(o2_terms).ok()?;
    b.level(problem::objective::Level::new(
        id1,
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Earlier,
    ))
    .ok()?;
    b.level(problem::objective::Level::new(
        id2,
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Last,
    ))
    .ok()?;

    b.build().ok()
}

fn check_presolve_equivalence_and_determinism(spec: &ProptestMipSpec<'_>) {
    let Some(prob) = build_proptest_mip(spec) else {
        return;
    };

    // 1. Verify strict determinism across identical presolve runs and verify_replay soundness.
    let mut clk1 = test_clock();
    let mut clk2 = test_clock();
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
    match (&out1, &out2) {
        (presolve::record::Outcome::Reduced(r1), presolve::record::Outcome::Reduced(r2)) => {
            assert_eq!(&r1.records, &r2.records);
            let mut vclk = test_clock();
            presolve::replay::verify_replay(&prob, &r1.records, None, &mut vclk).unwrap();
        }
        (
            presolve::record::Outcome::Infeasible {
                records,
                contradiction,
                ..
            },
            presolve::record::Outcome::Infeasible { .. },
        ) => {
            let mut vclk = test_clock();
            let rep =
                presolve::replay::verify_replay(&prob, records, Some(contradiction), &mut vclk)
                    .unwrap();
            assert!(rep.contradiction_confirmed);
        }
        _ => {}
    }

    // 2. Compare full MIP solve with presolve OFF vs default presolve ON.
    let mut pol_off = policy::MipPolicy::default();
    pol_off.presolve.enabled = policy::Switch::Off;
    let pol_on = policy::MipPolicy::default();

    let mut drv_off = search::KernelSearchDriver::new();
    let mut drv_on = search::KernelSearchDriver::new();
    let mut obs_off = search::NullObserver;
    let mut obs_on = search::NullObserver;
    let res_off = drv_off
        .solve(
            search::SearchRequest::new(&prob, &pol_off, exec::Execution::Inline),
            &mut obs_off,
        )
        .unwrap();
    let res_on = drv_on
        .solve(
            search::SearchRequest::new(&prob, &pol_on, exec::Execution::Inline),
            &mut obs_on,
        )
        .unwrap();

    let work_stopped = |st: search::SolveStatus| {
        matches!(
            st,
            search::SolveStatus::FeasibleStopped {
                reason: clock::StopReason::WorkLimit
            } | search::SolveStatus::UnsettledStopped {
                reason: clock::StopReason::WorkLimit
            }
        )
    };
    if !work_stopped(res_off.status) && !work_stopped(res_on.status) {
        assert_eq!(res_off.status, res_on.status);
    } else {
        assert!(
            res_off.status != search::SolveStatus::Infeasible
                && res_on.status != search::SolveStatus::Infeasible,
            "WorkLimit stop must not coexist with Infeasible: off={:?}, on={:?}",
            res_off.status,
            res_on.status
        );
    }
    if let Some(inc_off) = res_off.incumbent.as_ref() {
        check::check_problem(&prob, &inc_off.point.values, check::CheckMode::Integral).unwrap();
    }
    if let Some(inc_on) = res_on.incumbent.as_ref() {
        check::check_problem(&prob, &inc_on.point.values, check::CheckMode::Integral).unwrap();
    }
    if res_off.status == search::SolveStatus::Optimal
        && res_on.status == search::SolveStatus::Optimal
    {
        let inc_off = res_off.incumbent.as_ref().unwrap();
        let inc_on = res_on.incumbent.as_ref().unwrap();
        assert_eq!(&inc_off.point.objective, &inc_on.point.objective);
        let rank_on =
            check::check_problem(&prob, &inc_on.point.values, check::CheckMode::Integral).unwrap();
        let rank_off =
            check::check_problem(&prob, &inc_off.point.values, check::CheckMode::Integral).unwrap();
        assert_eq!(rank_on, rank_off);
    }
}

#[test]
fn regression_presolve_equivalence_case_1() {
    let is_int = [false, true, true, false, false, true, false];
    let bounds = [(0, 0), (-1, 0), (1, -1), (0, 0), (0, 0), (0, 3), (0, 0)];
    let raw_rows = [
        (vec![(2, 5), (5, -7), (1, -6)], 2, -11),
        (vec![(0, 0)], 0, 0),
    ];
    let obj1 = [0, 0, 0, 0, 0, 0, 0];
    let obj2 = [0, 0, 0, 0, 0, 3, 10];
    check_presolve_equivalence_and_determinism(&ProptestMipSpec {
        n_cols: 6,
        is_int: &is_int,
        bounds: &bounds,
        rows: &raw_rows,
        ind_spec: Some((0, 0, 1, 0)),
        card_cols: &[],
        obj1: &obj1,
        obj2: &obj2,
    });
}

#[test]
fn regression_presolve_equivalence_case_2() {
    let is_int = [false, false, false, false, true, true, false];
    let bounds = [(0, 0), (2, 0), (0, 0), (0, 0), (0, 1), (0, 0), (0, 0)];
    let raw_rows = [(vec![(4, 1)], 1, 1), (vec![(0, 0)], 0, 0)];
    let obj1 = [0, 0, 0, 0, 0, 0, 0];
    let obj2 = [0, 0, 0, 0, 0, 0, 1];
    check_presolve_equivalence_and_determinism(&ProptestMipSpec {
        n_cols: 6,
        is_int: &is_int,
        bounds: &bounds,
        rows: &raw_rows,
        ind_spec: Some((4, 0, 1, -1)),
        card_cols: &[],
        obj1: &obj1,
        obj2: &obj2,
    });
}

#[test]
fn regression_presolve_equivalence_case_3() {
    let is_int = [false, true, false, false, false, false, false];
    let bounds = [(0, 0), (0, 1), (1, 1), (0, 0), (0, 0), (-1, 0), (0, 0)];
    let raw_rows = [
        (vec![(5, 13), (2, -6), (1, 14)], 1, -6),
        (vec![(0, 0)], 0, 0),
    ];
    let obj1 = [0, 0, 0, 0, 0, 0, 0];
    let obj2 = [0, 5, 5, -2, -2, 6, -12];
    check_presolve_equivalence_and_determinism(&ProptestMipSpec {
        n_cols: 6,
        is_int: &is_int,
        bounds: &bounds,
        rows: &raw_rows,
        ind_spec: Some((2, 0, 1, 0)),
        card_cols: &[],
        obj1: &obj1,
        obj2: &obj2,
    });
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(32))]
    #[test]
    fn presolve_exact_equivalence_and_determinism(
        n_cols in 3_usize..=7,
        is_int in prop::collection::vec(any::<bool>(), 7),
        bounds in prop::collection::vec((-4_i64..=2, -2_i64..=6), 7),
        raw_rows in prop::collection::vec(
            (
                prop::collection::vec((0_usize..7, -15_i64..=15), 1..=4),
                0_u8..=2,
                -20_i64..=20,
            ),
            2..=8,
        ),
        ind_bin in 0_usize..7,
        ind_pay in 0_usize..7,
        ind_coeff in 1_i64..=10,
        ind_rhs in -10_i64..=20,
        card_cols in prop::collection::vec(0_usize..7, 0..=4),
        obj1 in prop::collection::vec(-20_i64..=20, 7),
        obj2 in prop::collection::vec(-20_i64..=20, 7),
    ) {
        check_presolve_equivalence_and_determinism(&ProptestMipSpec {
            n_cols,
            is_int: &is_int,
            bounds: &bounds,
            rows: &raw_rows,
            ind_spec: Some((ind_bin, ind_pay, ind_coeff, ind_rhs)),
            card_cols: &card_cols,
            obj1: &obj1,
            obj2: &obj2,
        });
    }
}

#[test]
fn replay_applies_column_dominated_and_implied_integer() {
    let mut pb = problem::builder::Builder::new();
    let x = pb.add_integer(0, 3).unwrap();
    let y = pb.add_continuous(0, 3).unwrap();
    let c_dom = pb
        .add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtMost(10),
            model_origin(0),
        )
        .unwrap();
    let o_id = pb.objective(vec![(x, 1), (y, 2)]).unwrap();
    pb.level(problem::objective::Level::new(
        o_id,
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Last,
    ))
    .unwrap();
    let prob = pb.build().unwrap();

    // 1. ColumnDominated followed by contradictory ColumnFixed must confirm contradiction.
    let recs = vec![
        presolve::record::Record::ColumnDominated {
            column: x,
            value: 0,
        },
        presolve::record::Record::ColumnFixed {
            column: x,
            value: 1,
            fixing: presolve::record::Fixing::Activity,
            witness: Some(c_dom),
        },
    ];
    let mut clk = test_clock();
    let report = presolve::replay::verify_replay(
        &prob,
        &recs,
        Some(&presolve::record::Contradiction::Column {
            column: x,
            row: Some(c_dom),
        }),
        &mut clk,
    )
    .expect("ColumnDominated + contradictory ColumnFixed should confirm contradiction");
    assert!(report.contradiction_confirmed);
    assert_eq!(report.records_checked, 2);

    // 2. ImpliedInteger enables integer GCD rounding in subsequent RowScaled replay (`2*sy >= 1`
    // and `2*sy <= 1` are feasible for continuous `sy = 0.5`, so without ImpliedInteger neither
    // RowScaled scales nor `clean::run` refutes; once ImpliedInteger promotes `sy` to Integer,
    // RowScaled rounds `sy >= 1` and `sy <= 0`, which `confirm_contradiction` refutes).
    let mut pb_scale = problem::builder::Builder::new();
    let sy = pb_scale.add_continuous(0, 3).unwrap();
    let sz = pb_scale.add_integer(0, 3).unwrap();
    let sc_ge = pb_scale
        .add_linear_domain(vec![(sy, 2)], domain::Range::AtLeast(1), model_origin(0))
        .unwrap();
    let sc_le = pb_scale
        .add_linear_domain(vec![(sy, 2)], domain::Range::AtMost(1), model_origin(1))
        .unwrap();
    pb_scale
        .add_linear_domain(
            vec![(sy, 2), (sz, -2)],
            domain::Range::Equal(0),
            model_origin(2),
        )
        .unwrap();
    let so_id = pb_scale.objective(vec![(sy, 1)]).unwrap();
    pb_scale
        .level(problem::objective::Level::new(
            so_id,
            0,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .unwrap();
    let prob_scale = pb_scale.build().unwrap();
    let recs_scale = vec![
        presolve::record::Record::ImpliedInteger { column: sy },
        presolve::record::Record::RowScaled { row: sc_ge, gcd: 2 },
        presolve::record::Record::RowScaled { row: sc_le, gcd: 2 },
    ];
    let mut clk2 = test_clock();
    let scale_rep = presolve::replay::verify_replay(
        &prob_scale,
        &recs_scale,
        Some(&presolve::record::Contradiction::Row {
            row: sc_le,
            least: 1,
            most: 3,
        }),
        &mut clk2,
    )
    .expect("ImpliedInteger + RowScaled rounding must confirm contradiction");
    assert!(scale_rep.contradiction_confirmed);
    assert_eq!(scale_rep.records_checked, 3);

    let recs_without_implied = vec![
        presolve::record::Record::RowScaled { row: sc_ge, gcd: 2 },
        presolve::record::Record::RowScaled { row: sc_le, gcd: 2 },
    ];
    let mut clk3 = test_clock();
    assert!(
        presolve::replay::verify_replay(
            &prob_scale,
            &recs_without_implied,
            Some(&presolve::record::Contradiction::Row {
                row: sc_le,
                least: 1,
                most: 3,
            }),
            &mut clk3,
        )
        .is_err(),
        "continuous sy = 0.5 must NOT be refuted without ImpliedInteger"
    );
}

#[test]
fn replay_confirms_indicator_and_parallel_row_contradictions() {
    // 1. Fixed trigger promotes indicator payload whose span contradicts fixed continuous col.
    let mut pb_ind = problem::builder::Builder::new();
    let x = pb_ind.add_continuous(0, 0).unwrap();
    let b = pb_ind.add_integer(0, 1).unwrap();
    pb_ind
        .add_linear_domain(vec![(b, 1)], domain::Range::Equal(1), model_origin(0))
        .unwrap();
    let ind_id = pb_ind
        .add_indicator_domain(
            b,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x, 1)],
            domain::Range::AtMost(-1),
            model_origin(1),
        )
        .unwrap();
    let o1 = pb_ind.objective(vec![(x, 1)]).unwrap();
    pb_ind
        .level(problem::objective::Level::new(
            o1,
            0,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .unwrap();
    let prob_ind = pb_ind.build().unwrap();
    let mut clk1 = test_clock();
    let out1 = presolve::Presolve::run(
        &prob_ind,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk1,
    )
    .unwrap();
    let presolve::record::Outcome::Infeasible {
        records: recs1,
        contradiction: c1,
        ..
    } = out1
    else {
        panic!("expected indicator contradiction, got {out1:?}");
    };
    assert!(matches!(c1, presolve::record::Contradiction::Row { row, .. } if row == ind_id));
    let mut vclk1 = test_clock();
    let rep1 = presolve::replay::verify_replay(&prob_ind, &recs1, Some(&c1), &mut vclk1)
        .expect("promoted indicator contradiction must be confirmed by replay");
    assert!(rep1.contradiction_confirmed);

    // 2. Fixing an integer column turns two continuous rows into conflicting parallel rows.
    let mut pb_par = problem::builder::Builder::new();
    let xc = pb_par.add_continuous(0, 2).unwrap();
    let xi = pb_par.add_integer(-1, 1).unwrap();
    pb_par
        .add_linear_domain(
            vec![(xc, 8), (xi, 1)],
            domain::Range::AtLeast(16),
            model_origin(0),
        )
        .unwrap();
    pb_par
        .add_linear_domain(
            vec![(xi, 10), (xc, -6)],
            domain::Range::AtLeast(1),
            model_origin(1),
        )
        .unwrap();
    let o2 = pb_par.objective(vec![(xc, 1)]).unwrap();
    pb_par
        .level(problem::objective::Level::new(
            o2,
            0,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .unwrap();
    let prob_par = pb_par.build().unwrap();
    let mut clk2 = test_clock();
    let out2 = presolve::Presolve::run(
        &prob_par,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk2,
    )
    .unwrap();
    let presolve::record::Outcome::Infeasible {
        records: recs2,
        contradiction: c2,
        ..
    } = out2
    else {
        panic!("expected parallel row contradiction, got {out2:?}");
    };
    let mut vclk2 = test_clock();
    let rep2 = presolve::replay::verify_replay(&prob_par, &recs2, Some(&c2), &mut vclk2)
        .expect("parallel row contradiction must be confirmed by replay");
    assert!(rep2.contradiction_confirmed);
}

#[test]
fn probing_roi_and_aggregation_scaling_ladder() {
    // 1. Probing ROI scaling across small/medium/large dimensions:
    //    - Early yielding probes never decay away under long mixed/unyielding tails, while
    //      extended fruitless tails still stop smoothly.
    for &(n_yield, n_tail) in &[(16_usize, 120_usize), (48, 360), (96, 800)] {
        let mut b = problem::builder::Builder::new();
        let mut obj = Vec::new();
        let mut y_vars = Vec::with_capacity(n_yield);
        for i in 0..n_yield {
            let y = b.add_binary().unwrap();
            let origin = model_origin(u32::try_from(i).unwrap());
            obj.push((y, 1));
            for _k in 0..4_usize {
                let x = b.add_integer(0, 20).unwrap();
                b.add_linear_domain(vec![(y, 10), (x, 1)], domain::Range::AtLeast(10), origin)
                    .unwrap();
                b.add_linear_domain(vec![(y, -10), (x, 1)], domain::Range::AtLeast(0), origin)
                    .unwrap();
                obj.push((x, 1));
            }
            y_vars.push(y);
        }
        let mut tail_pairs = Vec::new();
        for _ in 0..n_tail.div_ceil(10) {
            let wa = b.add_continuous(0, 10).unwrap();
            let wb = b.add_continuous(0, 10).unwrap();
            obj.push((wa, 1));
            obj.push((wb, 1));
            tail_pairs.push((wa, wb));
        }
        for i in 0..n_tail {
            let z = b.add_binary().unwrap();
            let origin = model_origin(u32::try_from(10_000 + i).unwrap());
            obj.push((z, 1));
            let (wa, wb) = *tail_pairs.get(i / 10).unwrap();
            for k in 0..16_i64 {
                let coeff_a = 3 + k;
                let rhs_up = 33 + 10 * k;
                b.add_linear_domain(
                    vec![(wa, coeff_a), (wb, 3), (z, 1)],
                    domain::Range::AtMost(rhs_up),
                    origin,
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(wa, coeff_a), (wb, 3), (z, 1)],
                    domain::Range::AtLeast(3),
                    origin,
                )
                .unwrap();
            }
        }
        b.objective(obj).unwrap();
        let prob = b.build().unwrap();

        let mut clk_on = test_clock();
        let out_on = presolve::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut clk_on,
        )
        .unwrap();
        let presolve::record::Outcome::Reduced(red_on) = out_on else {
            panic!("expected Reduced for ({n_yield}, {n_tail})");
        };
        assert!(
            red_on.counts.bounds_tightened >= 4 * n_yield,
            "expected all {} yielding probes harvested (got {} bounds_tightened)",
            4 * n_yield,
            red_on.counts.bounds_tightened
        );
        let mut pol_off = policy::PresolvePolicy::default();
        pol_off.probing_roi = policy::Switch::Off;
        let mut clk_off = test_clock();
        let out_off = presolve::Presolve::run(
            &prob,
            pol_off,
            space::Acceptance::Every,
            None,
            None,
            &mut clk_off,
        )
        .unwrap();
        let presolve::record::Outcome::Reduced(red_off) = out_off else {
            panic!("expected Reduced with probing_roi=Off for ({n_yield}, {n_tail})");
        };
        if n_tail >= 800 {
            assert!(
                red_on.counts.columns_probed < red_off.counts.columns_probed,
                "({n_yield}, {n_tail}): expected ROI tail guard ({}) < Off ({})",
                red_on.counts.columns_probed,
                red_off.counts.columns_probed,
            );
        }
        let mut vclk = test_clock();
        presolve::replay::verify_replay(&prob, &red_on.records, None, &mut vclk).unwrap();
    }

    // 2. Equality aggregation scaling ladder across small/medium/large dimensions:
    //    - 2-term equalities break ties by minimum column degree rather than raw slot index;
    //    - high-fill implied pivots (net_fill > 12) remain blocked even under high fill_per_mille;
    //    - incremental zero/negative-fill pivots still commit under tight DetClock frames without
    //      returning Ok(false) empty-handed, and repeat bit-exactly.
    for &n_rows in &[24_usize, 120, 480] {
        let mut b = problem::builder::Builder::new();
        let hub = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let leaf = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        // 2-term equality: hub has slot=0 (smaller slot!) and high degree, leaf has slot=1 and degree=1.
        // Minimum-degree tie-breaking must eliminate `leaf` rather than `hub`.
        b.add_linear_domain(
            vec![(hub, 1), (leaf, -1)],
            domain::Range::Equal(0),
            model_origin(0),
        )
        .unwrap();
        // Give `hub` high degree plus 3 extra terms in another equality (`net_fill > 12`).
        let p_a = b.add_integer(0, 10).unwrap();
        let p_b = b.add_integer(0, 10).unwrap();
        let p_c = b.add_integer(0, 10).unwrap();
        b.add_linear_domain(
            vec![(hub, 1), (p_a, 1), (p_b, 1), (p_c, 1)],
            domain::Range::Equal(10),
            model_origin(1),
        )
        .unwrap();
        for r_i in 0..14_u32 {
            let aux = b.add_integer(0, 10).unwrap();
            b.add_linear_domain(
                vec![(hub, 1), (aux, 1)],
                domain::Range::AtLeast(1),
                model_origin(10 + r_i),
            )
            .unwrap();
        }
        // Add `n_rows` sparse zero-fill 2-term equality pairs `(u_i, v_i)`.
        let mut u_vars = Vec::with_capacity(n_rows);
        let mut obj = vec![(hub, 1_i64), (p_a, 1), (p_b, 1), (p_c, 1)];
        for i in 0..n_rows {
            let u = b
                .add_column(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Free,
                        problem::column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let v = b.add_integer(0, 20).unwrap();
            let orig = model_origin(u32::try_from(1_000 + i).unwrap());
            b.add_linear_domain(vec![(u, 1), (v, -2)], domain::Range::Equal(0), orig)
                .unwrap();
            b.add_linear_domain(vec![(u, 1), (v, 1)], domain::Range::AtLeast(1), orig)
                .unwrap();
            obj.push((v, 1));
            u_vars.push(u);
        }
        b.objective(obj).unwrap();
        let prob = b.build().unwrap();

        // Full run: `leaf` is eliminated (not `hub`!), high-fill `hub` is kept, and all `u_i` collapse.
        let mut clk1 = test_clock();
        let mut ws1 = presolve::working::Working::from_problem(&prob, None, &mut clk1).unwrap();
        let prog1 = presolve::aggregate::substitute_equalities_with_policy(
            &mut ws1,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000),
            None,
            &mut clk1,
        )
        .unwrap();
        assert!(prog1);
        assert!(
            ws1.eliminated().get(leaf.slot()).copied().unwrap_or(false),
            "n={n_rows}: low-degree leaf must be eliminated before high-degree hub"
        );
        assert!(
            !ws1.eliminated().get(hub.slot()).copied().unwrap_or(true),
            "n={n_rows}: high-fill hub (net_fill > 12) must remain blocked by per-pivot cap"
        );
        let collapsed = u_vars
            .iter()
            .filter(|u| ws1.eliminated().get(u.slot()).copied().unwrap_or(false))
            .count();
        assert_eq!(
            collapsed, n_rows,
            "n={n_rows}: expected all {n_rows} zero-fill pairs collapsed"
        );

        // Repeatability check.
        let mut clk2 = test_clock();
        let mut ws2 = presolve::working::Working::from_problem(&prob, None, &mut clk2).unwrap();
        let _ = presolve::aggregate::substitute_equalities_with_policy(
            &mut ws2,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000),
            None,
            &mut clk2,
        )
        .unwrap();
        assert_eq!(ws1.records(), ws2.records());
        assert_eq!(clk1.spent_sub_ticks(), clk2.spent_sub_ticks());

        // Tight DetClock sub-frame must commit partial zero-fill progress instead of returning false.
        let full_sub = clk1.spent_sub_ticks().max(2_048);
        let mut clk_tight = test_clock();
        let mut ws_tight =
            presolve::working::Working::from_problem(&prob, None, &mut clk_tight).unwrap();
        let mut frame = clk_tight.push_frame_sub_ticks(full_sub / 3);
        let prog_tight = presolve::aggregate::substitute_equalities_with_policy(
            &mut ws_tight,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(20),
            policy::PositiveU64::const_new(1_000),
            None,
            frame.clock_mut(),
        )
        .unwrap();
        let _ = frame.finish();
        assert!(
            prog_tight,
            "n={n_rows}: tight DetClock frame must still make incremental zero-fill progress"
        );
        assert!(!ws_tight.records().is_empty());
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, ws_tight.records(), None, &mut rclk).unwrap();
    }
}

#[test]
fn round_sweep_aggregation_policy_and_dynamism_scaling_ladder() {
    for &n_blocks in &[8_usize, 32, 96] {
        for &k_arity in &[1_usize, 2, 3] {
            let mut b = problem::builder::Builder::new();
            let mut obj = Vec::new();
            let mut zero_fill_vars = Vec::with_capacity(n_blocks);
            let mut wide_dyn_vars = Vec::with_capacity(n_blocks);
            let mut pos_fill_vars = Vec::with_capacity(n_blocks);

            for blk in 0..n_blocks {
                let base_tag = u32::try_from(blk * 20 + k_arity * 10_000).unwrap();
                // 1) Zero-fill free integer pair: zf - partner == 0.
                let zf = b
                    .add_column(
                        problem::column::Column::sided(
                            problem::column::Side::Free,
                            problem::column::Side::Free,
                            problem::column::Integrality::Integer,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let partner = b.add_integer(0, 10).unwrap();
                b.add_linear_domain(
                    vec![(zf, 1), (partner, -1)],
                    domain::Range::Equal(0),
                    model_origin(base_tag),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(zf, 1), (partner, 1)],
                    domain::Range::AtLeast(0),
                    model_origin(base_tag + 1),
                )
                .unwrap();
                obj.push((partner, 1));
                zero_fill_vars.push(zf);

                // 2) Wide-dynamism (ratio = 5_000 <= default 1_000_000) equality: wd + 5000*partner == 5000.
                let wd = b
                    .add_column(
                        problem::column::Column::sided(
                            problem::column::Side::Free,
                            problem::column::Side::Free,
                            problem::column::Integrality::Integer,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                b.add_linear_domain(
                    vec![(wd, 1), (partner, 5_000)],
                    domain::Range::Equal(5_000),
                    model_origin(base_tag + 2),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(wd, 1), (partner, 1)],
                    domain::Range::AtLeast(0),
                    model_origin(base_tag + 3),
                )
                .unwrap();
                wide_dyn_vars.push(wd);

                // 3) Positive-fill single-witness equality (`net_fill > 0`):
                //    pf + q_base + sum_{j=0..k_arity} q_j == 2, with `deg(pf) = 6`
                //    (`row_len = 2 + k_arity >= 3`, `net_fill in [2, 10] <= 12`).
                let pf = b
                    .add_column(
                        problem::column::Column::sided(
                            problem::column::Side::Free,
                            problem::column::Side::Free,
                            problem::column::Integrality::Integer,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let q_base = b.add_integer(0, 5).unwrap();
                obj.push((q_base, 1));
                let mut eq_terms = vec![(pf, 1_i64), (q_base, 1_i64)];
                for j in 0..k_arity {
                    let q = b.add_integer(0, 5).unwrap();
                    eq_terms.push((q, 1));
                    obj.push((q, 1 + i64::try_from(j).unwrap()));
                }
                b.add_linear_domain(
                    eq_terms,
                    domain::Range::Equal(2),
                    model_origin(base_tag + 4),
                )
                .unwrap();
                for r in 0..5_u32 {
                    let s = b.add_integer(0, 10).unwrap();
                    b.add_linear_domain(
                        vec![(pf, 1), (s, 1)],
                        domain::Range::AtLeast(1),
                        model_origin(base_tag + 5 + r),
                    )
                    .unwrap();
                    obj.push((s, 1));
                }
                pos_fill_vars.push(pf);
            }

            // High-dynamism hub exceeding 1_000_000 (`ratio = 10_000_000`): blocked under default dynamism.
            let hi_dyn = b
                .add_column(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Free,
                        problem::column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let hi_p = b.add_integer(0, 5).unwrap();
            b.add_linear_domain(
                vec![(hi_dyn, 1), (hi_p, 10_000_000)],
                domain::Range::Equal(0),
                model_origin(900_000 + u32::try_from(k_arity).unwrap()),
            )
            .unwrap();
            b.add_linear_domain(
                vec![(hi_dyn, 1), (hi_p, 1)],
                domain::Range::AtLeast(0),
                model_origin(900_100 + u32::try_from(k_arity).unwrap()),
            )
            .unwrap();
            obj.push((hi_p, 1));
            b.objective(obj).unwrap();
            let prob = b.build().unwrap();

            // `fill_per_mille = 0` eliminates zero-fill and wide-dynamism (`<= 1_000_000`) pivots
            // while strictly blocking positive-fill `pf` and high-dynamism `hi_dyn`.
            let mut clk_zero = test_clock();
            let mut ws_zero =
                presolve::working::Working::from_problem(&prob, None, &mut clk_zero).unwrap();
            let prog_zero = presolve::aggregate::substitute_equalities_with_policy(
                &mut ws_zero,
                space::Acceptance::Every,
                policy::PerMille::const_clamped(0),
                policy::PositiveU64::const_new(1_000_000),
                None,
                &mut clk_zero,
            )
            .unwrap();
            assert!(prog_zero);
            for &v in &zero_fill_vars {
                assert!(ws_zero.eliminated().get(v.slot()).copied().unwrap_or(false));
            }
            for &v in &wide_dyn_vars {
                assert!(ws_zero.eliminated().get(v.slot()).copied().unwrap_or(false));
            }
            for &v in &pos_fill_vars {
                assert!(!ws_zero.eliminated().get(v.slot()).copied().unwrap_or(true));
            }
            assert!(
                !ws_zero
                    .eliminated()
                    .get(hi_dyn.slot())
                    .copied()
                    .unwrap_or(true)
            );
            let mut rclk0 = test_clock();
            presolve::replay::verify_replay(&prob, ws_zero.records(), None, &mut rclk0).unwrap();

            // `fill_per_mille = 200` admits bounded positive-fill `pf` (`net_fill > 0`) while still
            // enforcing `aggregate_max_dynamism = 1_000_000` on `hi_dyn`, and repeats bit-exactly.
            let mut clk_pos1 = test_clock();
            let mut ws_pos1 =
                presolve::working::Working::from_problem(&prob, None, &mut clk_pos1).unwrap();
            let prog_pos = presolve::aggregate::substitute_equalities_with_policy(
                &mut ws_pos1,
                space::Acceptance::Every,
                policy::PerMille::const_clamped(200),
                policy::PositiveU64::const_new(1_000_000),
                None,
                &mut clk_pos1,
            )
            .unwrap();
            assert!(prog_pos);
            let elim_pos = pos_fill_vars
                .iter()
                .filter(|v| ws_pos1.eliminated().get(v.slot()).copied().unwrap_or(false))
                .count();
            assert!(
                elim_pos > 0,
                "n={n_blocks} k={k_arity}: expected bounded positive-fill eliminations"
            );
            assert!(
                !ws_pos1
                    .eliminated()
                    .get(hi_dyn.slot())
                    .copied()
                    .unwrap_or(true)
            );

            let mut clk_pos2 = test_clock();
            let mut ws_pos2 =
                presolve::working::Working::from_problem(&prob, None, &mut clk_pos2).unwrap();
            let _ = presolve::aggregate::substitute_equalities_with_policy(
                &mut ws_pos2,
                space::Acceptance::Every,
                policy::PerMille::const_clamped(200),
                policy::PositiveU64::const_new(1_000_000),
                None,
                &mut clk_pos2,
            )
            .unwrap();
            assert_eq!(ws_pos1.records(), ws_pos2.records());
            assert_eq!(clk_pos1.spent_sub_ticks(), clk_pos2.spent_sub_ticks());
            let mut rclk1 = test_clock();
            presolve::replay::verify_replay(&prob, ws_pos1.records(), None, &mut rclk1).unwrap();
        }
    }
}

#[test]
fn probing_lifting_integer_only_no_deletion_and_roi_ladder() {
    for &n_blocks in &[4_usize, 16, 48] {
        for &k_arity in &[1_usize, 2, 3] {
            let mut b = problem::builder::Builder::new();
            let mut obj = Vec::new();
            let mut y_vars = Vec::with_capacity(n_blocks);
            let mut cont_vub_rows = Vec::with_capacity(n_blocks);
            let mut zero_del_rows = Vec::with_capacity(n_blocks);
            let mut int_lift_rows = Vec::with_capacity(n_blocks);

            for blk in 0..n_blocks {
                let tag_base = u32::try_from(blk * 16 + k_arity * 10_000).unwrap();
                let y = b.add_binary().unwrap();
                let x_cont = b.add_continuous(0, 500).unwrap();
                let z_int = b.add_integer(0, 8).unwrap();
                let w_int = b.add_integer(0, 5).unwrap();

                // Continuous/mixed VUB row (`x_cont - 480 * y <= 0` where global `x_cont <= 500`,
                // while probing `y == 1` gives `x_cont <= 120` via `x_cont + 380 * y <= 500`):
                // global `tighten_coefficients` cannot lift it, and probing lifting must leave
                // continuous/mixed rows untouched.
                let r_vub = b
                    .add_linear_domain(
                        vec![(x_cont, 1), (y, -480)],
                        domain::Range::AtMost(0),
                        model_origin(tag_base),
                    )
                    .unwrap();
                b.add_linear_domain(
                    vec![(x_cont, 1), (y, 380)],
                    domain::Range::AtMost(500),
                    model_origin(tag_base + 1),
                )
                .unwrap();

                // All-integer row where lifting would delete `y` (`na64 == 0`):
                // `y == 0 => z_int <= 5`, and `2 * y + z_int <= 7` (`slack = 7 - 5 = 2 == a_y`)
                // must NOT zero out `y`.
                b.add_linear_domain(
                    vec![(z_int, 1), (y, -3)],
                    domain::Range::AtMost(5),
                    model_origin(tag_base + 2),
                )
                .unwrap();
                let r_zdel = b
                    .add_linear_domain(
                        vec![(y, 2), (z_int, 1)],
                        domain::Range::AtMost(7),
                        model_origin(tag_base + 3),
                    )
                    .unwrap();

                // All-integer knapsack row where `na64 != 0` (`10 * y + z_int (+ extras) <= 12`):
                // lifting reduces `10` safely without deleting `y`.
                let mut int_terms = vec![(y, 10_i64), (z_int, 1_i64)];
                for extra in 1..k_arity {
                    let q = b.add_integer(0, 1).unwrap();
                    b.add_linear_domain(
                        vec![(q, 1), (y, -1)],
                        domain::Range::AtMost(0),
                        model_origin(tag_base + 4 + u32::try_from(extra).unwrap()),
                    )
                    .unwrap();
                    int_terms.push((q, 1));
                    obj.push((q, 1));
                }
                let r_int = b
                    .add_linear_domain(
                        int_terms,
                        domain::Range::AtMost(12),
                        model_origin(tag_base + 10),
                    )
                    .unwrap();

                // Give `w_int` a row coupled to `y` so `y` remains live.
                b.add_linear_domain(
                    vec![(w_int, 1), (y, 1)],
                    domain::Range::AtLeast(1),
                    model_origin(tag_base + 11),
                )
                .unwrap();

                obj.push((y, 2));
                obj.push((x_cont, 1));
                obj.push((z_int, -1));
                obj.push((w_int, 1));
                y_vars.push(y);
                cont_vub_rows.push(r_vub);
                zero_del_rows.push(r_zdel);
                int_lift_rows.push(r_int);
            }
            b.objective(obj).unwrap();
            let prob = b.build().unwrap();

            let mut clk1 = test_clock();
            let out1 = presolve::Presolve::run(
                &prob,
                policy::PresolvePolicy::default(),
                space::Acceptance::Every,
                None,
                None,
                &mut clk1,
            )
            .unwrap();
            let presolve::record::Outcome::Reduced(red1) = out1 else {
                panic!("expected Reduced for n={n_blocks}, k={k_arity}");
            };

            // Probing alone must NOT lift or perturb row coefficients.
            let mut pclk = test_clock();
            let mut pws = presolve::working::Working::from_problem(&prob, None, &mut pclk).unwrap();
            let mut pimp = kernel::structure::ImplicationTable::new();
            let _ = presolve::probing::run(
                &mut pws,
                &mut pimp,
                space::Acceptance::Every,
                None,
                &mut pclk,
            )
            .unwrap();
            assert!(
                !pws.records().iter().any(|rec| matches!(
                    rec,
                    presolve::record::Record::CoefficientTightened { .. }
                )),
                "n={n_blocks}, k={k_arity}: probing must not modify row coefficients"
            );

            // Full presolve still tightens via reduce::tighten_coefficients without zero-deleting `y`.
            for (&r_zdel, &y) in zero_del_rows.iter().zip(y_vars.iter()) {
                assert!(
                    !red1.records.iter().any(|rec| matches!(
                        rec,
                        presolve::record::Record::CoefficientTightened { row, column, coeff: 0 }
                            if *row == r_zdel && *column == y
                    )),
                    "zero-deletion lifting must never drop probe_col {y:?} from {r_zdel:?}"
                );
            }
            let _ = cont_vub_rows;
            // All-integer non-zeroing knapsack rows tighten cleanly via coefficient tightening.
            let lifted_int = int_lift_rows
                .iter()
                .filter(|&&r_int| {
                    red1.records.iter().any(|rec| {
                        matches!(
                            rec,
                            presolve::record::Record::CoefficientTightened { row, coeff, .. }
                                if *row == r_int && *coeff > 0
                        )
                    })
                })
                .count();
            assert!(
                lifted_int >= 1,
                "n={n_blocks}, k={k_arity}: expected valid all-integer knapsack rows tightened"
            );

            // Repeatability and replay verification.
            let mut clk2 = test_clock();
            let out2 = presolve::Presolve::run(
                &prob,
                policy::PresolvePolicy::default(),
                space::Acceptance::Every,
                None,
                None,
                &mut clk2,
            )
            .unwrap();
            let presolve::record::Outcome::Reduced(red2) = out2 else {
                panic!("expected Reduced on repeat");
            };
            assert_eq!(red1.records, red2.records);
            assert_eq!(clk1.spent_sub_ticks(), clk2.spent_sub_ticks());
            let mut rclk = test_clock();
            presolve::replay::verify_replay(&prob, &red1.records, None, &mut rclk).unwrap();
        }
    }
}

#[test]
fn substitute_equalities_rejects_objective_indivisible_scaled_pivots() {
    let mut b = problem::builder::Builder::new();
    // Indivisible objective coeff `3` with pivot `2 * x + y = 2` (denom = 2).
    let x = b.add_continuous(0, 10).unwrap();
    let y = b.add_integer(0, 10).unwrap();
    // Divisible objective coeff `4` with pivot `2 * z + w = 2` (denom = 2).
    let z = b.add_continuous(0, 10).unwrap();
    let w = b.add_integer(0, 10).unwrap();

    b.add_linear_domain(
        vec![(x, 2), (y, 1)],
        domain::Range::Equal(2),
        model_origin(1),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(z, 2), (w, 1)],
        domain::Range::Equal(2),
        model_origin(2),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x, 1), (z, 1)],
        domain::Range::AtLeast(1),
        model_origin(3),
    )
    .unwrap();
    b.objective(vec![(x, 3), (y, 1), (z, 4), (w, 1)]).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = presolve::working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let pol = policy::PresolvePolicy::default();
    let changed = presolve::aggregate::substitute_equalities_with_policy(
        &mut ws,
        space::Acceptance::Every,
        pol.aggregate.fill_per_mille,
        pol.aggregate.max_dynamism,
        None,
        &mut clk,
    )
    .unwrap();
    assert!(changed);
    assert!(
        !ws.eliminated().get(x.slot()).copied().unwrap_or(true),
        "scaled pivot whose objective coeff is indivisible by denom must stay uneliminated"
    );
    assert!(
        ws.eliminated().get(z.slot()).copied().unwrap_or(false),
        "scaled pivot whose objective coeff is divisible by denom should eliminate"
    );

    let mut rclk = test_clock();
    presolve::replay::verify_replay(&prob, ws.records(), None, &mut rclk).unwrap();
}

#[test]
fn pure_linear_vub_complementary_pairing_scaling_ladder() {
    for &n_blocks in &[4_usize, 16, 64] {
        for &native_inds in &[0_usize, 1] {
            let mut b = problem::builder::Builder::new();
            let mut obj = Vec::new();
            let mut xs = Vec::with_capacity(n_blocks);

            for i in 0..native_inds {
                let yi = b.add_binary().unwrap();
                let xi = b.add_integer(0, 50).unwrap();
                b.add_indicator_domain(
                    yi,
                    problem::constraint::ActiveOn::One,
                    problem::constraint::IndicatorMode::If,
                    vec![(xi, 1)],
                    domain::Range::AtMost(10),
                    model_origin(u32::try_from(100_000 + i).unwrap()),
                )
                .unwrap();
                obj.push((yi, 1));
                obj.push((xi, 1));
            }

            for blk in 0..n_blocks {
                let y = b.add_binary().unwrap();
                let x = b.add_integer(0, 100).unwrap();
                let tag = u32::try_from(blk * 4 + native_inds * 10_000).unwrap();
                // y == 0 => x <= 7, y == 1 => x <= 17
                b.add_linear_domain(
                    vec![(x, 1), (y, -10)],
                    domain::Range::AtMost(7),
                    model_origin(tag),
                )
                .unwrap();
                // y == 0 => x <= 17, y == 1 => x <= 9
                b.add_linear_domain(
                    vec![(x, 1), (y, 8)],
                    domain::Range::AtMost(17),
                    model_origin(tag + 1),
                )
                .unwrap();
                obj.push((x, 1));
                obj.push((y, 2));
                xs.push(x);
            }
            b.objective(obj).unwrap();
            let prob = b.build().unwrap();

            let mut clk = test_clock();
            let mut ws = presolve::working::Working::from_problem(&prob, None, &mut clk).unwrap();
            let progressed = presolve::indicator::run(
                &mut ws,
                &prob,
                policy::IndicatorPresolveMode::SixPhase,
                Some(10_000),
                space::Acceptance::Every,
                None,
                &mut clk,
            )
            .unwrap();
            assert!(
                progressed,
                "expected complementary pairing for n={n_blocks}, inds={native_inds}"
            );
            for &x in &xs {
                assert_eq!(
                    ws.boxes().get(x.slot()).map(|bx| bx.upper()),
                    Some(9),
                    "expected x upper bound tightened to 9 for n={n_blocks}, inds={native_inds}"
                );
            }
        }
    }
}

#[test]
fn witness_single_row_non_combining_and_fill_limit_ladder() {
    // 1) Multi-row split witnesses (row A proves lo_ok, different row B proves hi_ok) must NOT
    //    combine to eliminate the pivot, whereas a single row C closing both sides succeeds.
    // 2) `|a_k| == 1` permits `net_fill in 9..=12`, whereas `|a_k| > 1` (even when `denom == 1`)
    //    uses `MAX_SCALED_SUBSTITUTE_FILL = 8`.
    // 3) Long incident witness lists (`deg in [8, 32, 128]`) complete without per-row clock expiry.
    for &deg in &[8_usize, 32, 128] {
        let mut b = problem::builder::Builder::new();
        let mut obj = Vec::new();

        let p_split = b.add_integer(0, 10).unwrap();
        let q1 = b.add_integer(0, 20).unwrap();
        let q2 = b.add_integer(0, 20).unwrap();
        let s_lo = b.add_integer(-10, 0).unwrap();
        let s_hi = b.add_integer(0, 10).unwrap();
        b.add_linear_domain(
            vec![(p_split, 1), (q1, 1), (q2, -1)],
            domain::Range::Equal(0),
            model_origin(1),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(p_split, 1), (s_lo, 1)],
            domain::Range::AtLeast(0),
            model_origin(2),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(p_split, 1), (s_hi, 1)],
            domain::Range::AtMost(10),
            model_origin(3),
        )
        .unwrap();
        // Keep q1 and q2 non-implied-free so p_split's row cannot pivot on q1 or q2.
        b.add_linear_domain(
            vec![(q1, 1), (q2, 1)],
            domain::Range::AtLeast(0),
            model_origin(4),
        )
        .unwrap();
        obj.push((q1, 1));
        obj.push((q2, 2));
        obj.push((s_lo, 1));
        obj.push((s_hi, 1));

        let p_single = b.add_integer(0, 10).unwrap();
        let r_partner = b.add_integer(0, 8).unwrap();
        let z_wit = b.add_integer(0, 5).unwrap();
        // `p_single + 2*r_partner = 10` (row_len=2 => net_fill=-2 for any deg):
        // integer `r_partner` has denom=2 (ineligible), while `p_single` has hi_piv=true and
        // needs the single witness row `p_single - z_wit >= 0` for lo_ok=true.
        b.add_linear_domain(
            vec![(p_single, 1), (r_partner, 2)],
            domain::Range::Equal(10),
            model_origin(10),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(r_partner, 1), (q1, 1)],
            domain::Range::AtLeast(0),
            model_origin(12),
        )
        .unwrap();
        for w in 0..deg {
            let aux = b.add_integer(0, 5).unwrap();
            b.add_linear_domain(
                vec![(p_single, 1), (aux, 1)],
                domain::Range::AtMost(100),
                model_origin(u32::try_from(100 + w).unwrap()),
            )
            .unwrap();
            obj.push((aux, 1));
        }
        b.add_linear_domain(
            vec![(p_single, 1), (z_wit, -1)],
            domain::Range::AtLeast(0),
            model_origin(11),
        )
        .unwrap();
        obj.push((r_partner, 1));
        obj.push((z_wit, 1));

        // Fill threshold distinction (`|a_k| == 1` vs `|a_k| == 2, denom == 1`):
        // Row len = 4, deg = 8 => net_fill = (4-1)*(8-1) - (4+7) = 21 - 11 = +10 (in 9..=12).
        let p_unit = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let p_scaled_coeff = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let u1 = b.add_integer(0, 10).unwrap();
        let u2 = b.add_integer(0, 10).unwrap();
        let u3 = b.add_integer(0, 10).unwrap();
        b.add_linear_domain(
            vec![(p_unit, 1), (u1, 1), (u2, 1), (u3, 1)],
            domain::Range::Equal(5),
            model_origin(20),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(p_scaled_coeff, 2), (u1, 2), (u2, 2), (u3, 2)],
            domain::Range::Equal(6),
            model_origin(21),
        )
        .unwrap();
        for r in 0..7_u32 {
            let s1 = b.add_integer(0, 10).unwrap();
            let s2 = b.add_integer(0, 10).unwrap();
            b.add_linear_domain(
                vec![(p_unit, 1), (s1, 1)],
                domain::Range::AtLeast(1),
                model_origin(500 + r),
            )
            .unwrap();
            b.add_linear_domain(
                vec![(p_scaled_coeff, 1), (s2, 1)],
                domain::Range::AtLeast(1),
                model_origin(600 + r),
            )
            .unwrap();
            obj.push((s1, 1));
            obj.push((s2, 1));
        }
        obj.push((u1, 1));
        obj.push((u2, 1));
        obj.push((u3, 1));
        b.objective(obj).unwrap();
        let prob = b.build().unwrap();

        let mut clk1 = test_clock();
        let mut ws1 = presolve::working::Working::from_problem(&prob, None, &mut clk1).unwrap();
        let prog1 = presolve::aggregate::substitute_equalities_with_policy(
            &mut ws1,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            &mut clk1,
        )
        .unwrap();
        assert!(prog1, "deg={deg}: expected substitution progress");
        assert!(
            !ws1.eliminated()
                .get(p_split.slot())
                .copied()
                .unwrap_or(true),
            "deg={deg}: split-row witnesses must never combine to eliminate p_split"
        );
        assert!(
            ws1.eliminated()
                .get(p_single.slot())
                .copied()
                .unwrap_or(false),
            "deg={deg}: single witness row after {deg} non-closing rows must eliminate p_single"
        );
        assert!(
            ws1.eliminated()
                .get(p_unit.slot())
                .copied()
                .unwrap_or(false),
            "deg={deg}: unit |a_k|==1 pivot with net_fill=10 must eliminate"
        );
        assert!(
            !ws1.eliminated()
                .get(p_scaled_coeff.slot())
                .copied()
                .unwrap_or(true),
            "deg={deg}: |a_k|==2 pivot (even with denom==1) must enforce MAX_SCALED_SUBSTITUTE_FILL=8"
        );

        let mut clk2 = test_clock();
        let mut ws2 = presolve::working::Working::from_problem(&prob, None, &mut clk2).unwrap();
        let _ = presolve::aggregate::substitute_equalities_with_policy(
            &mut ws2,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            &mut clk2,
        )
        .unwrap();
        assert_eq!(ws1.records(), ws2.records());
        assert_eq!(clk1.spent_sub_ticks(), clk2.spent_sub_ticks());
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, ws1.records(), None, &mut rclk).unwrap();
    }
}

#[test]
fn parallel_cols_row_heavy_transpose_and_append_only_inc_ladder() {
    for &n_rows in &[200_usize, 1_000, 4_000] {
        let mut b = problem::builder::Builder::new();
        let p0 = b.add_integer(0, 5).unwrap();
        let p1 = b.add_integer(0, 7).unwrap();
        let fixed_c = b.add_integer(2, 2).unwrap();
        let other = b.add_integer(0, 10).unwrap();

        for r in 0..n_rows {
            let aux = b.add_integer(0, 10).unwrap();
            let coeff_p = if r % 2 == 0 { 1_i64 } else { 2_i64 };
            b.add_linear_domain(
                vec![(p0, coeff_p), (p1, coeff_p), (aux, 1), (fixed_c, 1)],
                domain::Range::AtLeast(3),
                model_origin(u32::try_from(r).unwrap()),
            )
            .unwrap();
        }
        b.add_linear_domain(
            vec![(other, 1), (p0, 1), (p1, 1)],
            domain::Range::AtLeast(1),
            model_origin(99_999),
        )
        .unwrap();
        b.objective(vec![(p0, 3), (p1, 3), (other, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = presolve::working::Working::from_problem(&prob, None, &mut clk).unwrap();
        // Fold fixed column in place across all `n_rows` and verify exact `live_nnz`.
        for r_idx in 0..n_rows {
            let _ = ws.fold_linear_row_in_place(r_idx);
        }
        assert_eq!(ws.total_live_nnz(), ws.compute_live_nnz());

        // Merge parallel columns `(p0, p1)` across `n_rows` without mid-transpose expiry.
        let merged = presolve::reduce::merge_parallel_cols(
            &mut ws,
            space::Acceptance::Every,
            None,
            &mut clk,
        )
        .unwrap();
        assert!(
            merged,
            "n_rows={n_rows}: expected parallel columns p0/p1 merged"
        );
        assert!(ws.eliminated().get(p1.slot()).copied().unwrap_or(false));
        assert_eq!(ws.total_live_nnz(), ws.compute_live_nnz());

        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, ws.records(), None, &mut rclk).unwrap();
    }
}

#[test]
fn delayed_yield_probing_cumulative_roi_ladder() {
    // Cumulative ROI pacing (`MIN_WARMUP_PROBES = 24`, `MIN_REDUCTIONS_PER_K_WU = 2`) retains
    // earned ROI budget across an unyielding middle stretch (`> 2,500` WU) to harvest later
    // reductions, rather than tripping a short-window tail cutoff.
    for &(n_early, n_gap, n_late) in &[(24_usize, 120_usize, 8_usize), (32, 240, 16)] {
        let mut b = problem::builder::Builder::new();
        let mut obj = Vec::new();
        let mut late_conts = Vec::with_capacity(n_late);

        // Group A (highest ind_impact): 2-step chains harvesting reductions early.
        for i in 0..n_early {
            let y = b.add_binary().unwrap();
            let mid = b.add_binary().unwrap();
            let x = b.add_integer(0, 20).unwrap();
            let orig = model_origin(u32::try_from(i).unwrap());
            b.add_indicator_domain(
                y,
                problem::constraint::ActiveOn::Zero,
                problem::constraint::IndicatorMode::If,
                vec![(mid, 1)],
                domain::Range::AtMost(0),
                orig,
            )
            .unwrap();
            b.add_linear_domain(vec![(mid, 10), (x, 1)], domain::Range::AtLeast(10), orig)
                .unwrap();
            b.add_linear_domain(vec![(y, -10), (x, 1)], domain::Range::AtLeast(0), orig)
                .unwrap();
            // Extra open rows on `mid` boost Group A's `coupled_deg` above Group B and Group C.
            for _r in 0..40_usize {
                let d = b.add_integer(0, 5).unwrap();
                b.add_linear_domain(vec![(mid, 1), (d, 1)], domain::Range::AtLeast(0), orig)
                    .unwrap();
                obj.push((d, 1));
            }
            obj.push((y, 1));
            obj.push((mid, 1));
            obj.push((x, 1));
        }

        // Group B (medium ind_impact): unyielding indicator triggers consuming > 2,500 WU.
        for j in 0..n_gap {
            let g = b.add_binary().unwrap();
            let wa = b.add_continuous(0, 10).unwrap();
            let wb = b.add_continuous(0, 10).unwrap();
            let orig = model_origin(u32::try_from(10_000 + j).unwrap());
            b.add_indicator_domain(
                g,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(wa, 1), (wb, 1)],
                domain::Range::AtMost(15),
                orig,
            )
            .unwrap();
            for r in 0..6_i64 {
                b.add_linear_domain(
                    vec![(wa, 3 + r), (wb, 3), (g, 1)],
                    domain::Range::AtMost(33 + 10 * r),
                    orig,
                )
                .unwrap();
            }
            obj.push((wa, 1));
            obj.push((wb, 1));
            obj.push((g, 1));
        }

        // Group C (lowest ind_impact): delayed 2-step chains behind Group B.
        for k in 0..n_late {
            let y = b.add_binary().unwrap();
            let mid = b.add_binary().unwrap();
            let x = b.add_integer(0, 20).unwrap();
            let orig = model_origin(u32::try_from(50_000 + k).unwrap());
            b.add_indicator_domain(
                y,
                problem::constraint::ActiveOn::Zero,
                problem::constraint::IndicatorMode::If,
                vec![(mid, 1)],
                domain::Range::AtMost(0),
                orig,
            )
            .unwrap();
            b.add_linear_domain(vec![(mid, 10), (x, 1)], domain::Range::AtLeast(10), orig)
                .unwrap();
            b.add_linear_domain(vec![(y, -10), (x, 1)], domain::Range::AtLeast(0), orig)
                .unwrap();
            obj.push((y, 1));
            obj.push((mid, 1));
            obj.push((x, 1));
            late_conts.push(x);
        }

        b.objective(obj).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = presolve::working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let mut imp = kernel::structure::ImplicationTable::new();
        let progressed =
            presolve::probing::run(&mut ws, &mut imp, space::Acceptance::Every, None, &mut clk)
                .unwrap();
        assert!(progressed);
        for &x in &late_conts {
            assert_eq!(
                ws.boxes().get(x.slot()).map(|bx| bx.lower()),
                Some(10),
                "({n_early}, {n_gap}, {n_late}): cumulative ROI must preserve budget across unyielding middle gap to tighten late chain"
            );
        }
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, ws.records(), None, &mut rclk).unwrap();
    }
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
            model_origin(90_000),
        )
        .unwrap();
    b_feas
        .add_linear_domain(
            vec![(xp_f, 1), (aux_f, 1)],
            domain::Range::AtLeast(0),
            model_origin(90_001),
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
            model_origin(90_010),
        )
        .unwrap();
    b_inf
        .add_linear_domain(
            vec![(xq_i, 1), (z_i, -1)],
            domain::Range::Equal(domain::BOUND_LIMIT),
            model_origin(90_011),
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

#[test]
fn replay_guards_probing_aggregated_and_columns_merged_consistently() {
    // 1. ProbingAggregated rejects targets appearing in a live indicator or cardinality.
    for use_indicator in [true, false] {
        let mut b = problem::builder::Builder::new();
        let bin = b.add_binary().unwrap();
        let target = b.add_binary().unwrap();
        if use_indicator {
            b.add_indicator_domain(
                bin,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(target, 1)],
                domain::Range::AtLeast(1),
                model_origin(91_000),
            )
            .unwrap();
        } else {
            b.add_cardinality(
                vec![bin, target],
                problem::constraint::CardinalitySense::AtMost,
                1,
                model_origin(91_001),
            )
            .unwrap();
        }
        b.objective(vec![(bin, 1), (target, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let res = presolve::replay::verify_replay(
            &prob,
            &[presolve::record::Record::ProbingAggregated {
                column: target,
                binary: bin,
                at_zero: 0,
                at_one: 1,
            }],
            None,
            &mut clk,
        );
        assert!(matches!(
            res,
            Err(presolve::replay::ReplayError::InvalidRecord { index: 0 })
        ));
    }

    // 2. ColumnsMerged rejects eliminated columns.
    {
        let mut b = problem::builder::Builder::new();
        let c0 = b.add_integer(0, 3).unwrap();
        let c1 = b.add_integer(0, 3).unwrap();
        let c2 = b.add_integer(0, 3).unwrap();
        b.add_linear_domain(
            vec![(c0, 1), (c1, 1), (c2, 1)],
            domain::Range::AtMost(5),
            model_origin(91_010),
        )
        .unwrap();
        b.objective(vec![(c0, 1), (c1, 1), (c2, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let res = presolve::replay::verify_replay(
            &prob,
            &[
                presolve::record::Record::ColumnsMerged {
                    into: c2,
                    absorbed: c1,
                },
                presolve::record::Record::ColumnsMerged {
                    into: c0,
                    absorbed: c1,
                },
            ],
            None,
            &mut clk,
        );
        assert!(matches!(
            res,
            Err(presolve::replay::ReplayError::InvalidRecord { index: 1 })
        ));
    }

    // 3. ColumnsMerged rejects protected columns (lazy family), tie/level_cols, and live indicator/card.
    struct GuardFamily {
        frozen: problem::column::Id,
    }
    impl space::lazy::LazyFamily for GuardFamily {
        fn id(&self) -> space::lazy::Id {
            space::lazy::Id::new(0)
        }
        fn capabilities(&self) -> space::lazy::Capabilities {
            space::lazy::Capabilities::IntegralOnly
        }
        fn support(&self) -> &[problem::column::Id] {
            std::slice::from_ref(&self.frozen)
        }
        fn owned(&self) -> &[problem::column::Id] {
            &[]
        }
        fn check(&self, _: &space::Point, _: &mut space::lazy::Meter) -> space::lazy::Verdict {
            space::lazy::Verdict::Holds
        }
        fn complete(&self, pt: &space::Point, _: &mut space::lazy::Meter) -> Option<space::Point> {
            Some(pt.clone())
        }
        fn separate(
            &self,
            _: &space::Relaxed,
            _: &mut Vec<problem::constraint::LinearConstraint>,
            _: &mut space::lazy::Meter,
        ) {
        }
        fn locks(&self, _: problem::column::Id) -> Option<space::lazy::Locks> {
            None
        }
    }

    {
        let mut b = problem::builder::Builder::new();
        let c0 = b.add_integer(0, 3).unwrap();
        let c1 = b.add_integer(0, 3).unwrap();
        b.add_linear_domain(
            vec![(c0, 1), (c1, 1)],
            domain::Range::AtMost(5),
            model_origin(91_020),
        )
        .unwrap();
        b.objective(vec![(c0, 1), (c1, 1)]).unwrap();
        let fam = space::lazy::Families::new(vec![std::sync::Arc::new(GuardFamily { frozen: c1 })]);
        let prob = b.build().unwrap().with_families(fam).unwrap();
        let mut clk = test_clock();
        let res = presolve::replay::verify_replay(
            &prob,
            &[presolve::record::Record::ColumnsMerged {
                into: c0,
                absorbed: c1,
            }],
            None,
            &mut clk,
        );
        assert!(matches!(
            res,
            Err(presolve::replay::ReplayError::InvalidRecord { index: 0 })
        ));
    }

    {
        let mut b = problem::builder::Builder::new();
        let c0 = b.add_integer(0, 3).unwrap();
        let c1 = b.add_integer(0, 3).unwrap();
        b.add_linear_domain(
            vec![(c0, 1), (c1, 1)],
            domain::Range::AtMost(5),
            model_origin(91_030),
        )
        .unwrap();
        b.objective(vec![(c0, 1), (c1, 1)]).unwrap();
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            c1,
            1,
        ))
        .unwrap();
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        let res = presolve::replay::verify_replay(
            &prob,
            &[presolve::record::Record::ColumnsMerged {
                into: c0,
                absorbed: c1,
            }],
            None,
            &mut clk,
        );
        assert!(matches!(
            res,
            Err(presolve::replay::ReplayError::InvalidRecord { index: 0 })
        ));
    }

    for use_indicator in [true, false] {
        let mut b = problem::builder::Builder::new();
        let c0 = b.add_binary().unwrap();
        let c1 = b.add_binary().unwrap();
        if use_indicator {
            b.add_indicator_domain(
                c0,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(c1, 1)],
                domain::Range::AtLeast(1),
                model_origin(91_040),
            )
            .unwrap();
        } else {
            b.add_cardinality(
                vec![c0, c1],
                problem::constraint::CardinalitySense::AtMost,
                1,
                model_origin(91_041),
            )
            .unwrap();
        }
        b.objective(vec![(c0, 1), (c1, 1)]).unwrap();
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        let res = presolve::replay::verify_replay(
            &prob,
            &[presolve::record::Record::ColumnsMerged {
                into: c0,
                absorbed: c1,
            }],
            None,
            &mut clk,
        );
        assert!(matches!(
            res,
            Err(presolve::replay::ReplayError::InvalidRecord { index: 0 })
        ));
    }
}

#[test]
fn iff_compression_and_indicator_promotions_replay_through_downstream_substitutions() {
    // 1. Iff compression (`z == 1 <=> x == 1`) -> `Substituted` on `x` using `r_ind`.
    {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().unwrap();
        let x = b.add_binary().unwrap();
        let y = b.add_integer(0, 10).unwrap();
        let r_ind = b
            .add_indicator_domain(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::Iff,
                vec![(x, 1)],
                domain::Range::Equal(1),
                model_origin(92_000),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x, 2), (y, 1)],
            domain::Range::AtLeast(1),
            model_origin(92_001),
        )
        .unwrap();
        // Give `z` higher degree than `x` so `aggregate` substitutes `x` via `r_ind`.
        b.add_linear_domain(
            vec![(z, 2), (y, 1)],
            domain::Range::AtLeast(1),
            model_origin(92_002),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(z, 3), (y, 1)],
            domain::Range::AtLeast(1),
            model_origin(92_003),
        )
        .unwrap();
        b.objective(vec![(z, 2), (y, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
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
        let ind_pos = red
            .records
            .iter()
            .position(|r| matches!(r, presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind))
            .unwrap_or_else(|| panic!("expected IndicatorReduced for compressed Iff: {:?}", red.records));
        let sub_pos = red
            .records
            .iter()
            .position(|r| matches!(r, presolve::record::Record::Substituted { column, row } if (*column == x || *column == z) && *row == r_ind))
            .unwrap_or_else(|| panic!("expected Substituted on promoted Iff row: {:?}", red.records));
        assert!(ind_pos < sub_pos);

        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
    }

    // 2. Fixed-trigger promotion (`resolve_fixed_triggers`) -> `Substituted` on `r_ind`.
    {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().unwrap();
        let x = b.add_integer(0, 10).unwrap();
        let y = b.add_integer(0, 10).unwrap();
        b.add_linear_domain(
            vec![(z, 1)],
            domain::Range::AtLeast(1),
            model_origin(92_010),
        )
        .unwrap();
        let r_ind = b
            .add_indicator_domain(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(x, 1), (y, -1)],
                domain::Range::Equal(0),
                model_origin(92_011),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x, 1), (y, 2)],
            domain::Range::AtLeast(3),
            model_origin(92_012),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(y, 1), (x, 3)],
            domain::Range::AtLeast(4),
            model_origin(92_013),
        )
        .unwrap();
        b.objective(vec![(x, 1), (y, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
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
        assert!(red.records.iter().any(|r| matches!(
            r,
            presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind
        )));
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
    }

    // 3. Single-var `If` Big-M linearization (`can_linearize_single_var_if`) -> `RowMerged` on `r_ind`.
    {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().unwrap();
        let x = b.add_integer(0, 9).unwrap();
        let w = b.add_integer(0, 9).unwrap();
        let r_ind = b
            .add_indicator_domain(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(x, 1)],
                domain::Range::AtMost(5),
                model_origin(92_020),
            )
            .unwrap();
        let r_par = b
            .add_linear_domain(
                vec![(x, 1), (z, 4)],
                domain::Range::AtMost(9),
                model_origin(92_021),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x, 1), (w, -1), (z, 1)],
            domain::Range::AtLeast(-5),
            model_origin(92_022),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(w, 1), (x, 1)],
            domain::Range::AtLeast(1),
            model_origin(92_023),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(w, 1), (x, -1)],
            domain::Range::AtMost(5),
            model_origin(92_024),
        )
        .unwrap();
        b.objective(vec![(x, -1), (z, 1), (w, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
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
        assert!(red.records.iter().any(|r| matches!(
            r,
            presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind
        )));
        assert!(
            red.records.iter().any(|r| matches!(
                r,
                presolve::record::Record::RowMerged { into, absorbed }
                    if (*into == r_par && *absorbed == r_ind) || (*into == r_ind && *absorbed == r_par)
            )),
            "expected RowMerged({r_par:?}, {r_ind:?}) in {:?}",
            red.records
        );
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
    }
}

#[test]
fn indicator_payload_folding_scaling_and_coeff_tightening_replays_cleanly() {
    let mut b = problem::builder::Builder::new();
    let z = b.add_binary().unwrap();
    let f = b.add_integer(0, 1).unwrap();
    let x = b.add_binary().unwrap();
    let y = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(f, 1)],
        domain::Range::AtLeast(1),
        model_origin(92_030),
    )
    .unwrap();
    // After folding `f = 1`: `6*x + 4*y <= 6` -> `RowScaled(gcd=2)`: `3*x + 2*y <= 3` -> `CoefficientTightened(x -> 1)`.
    let r_ind = b
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(f, 2), (x, 6), (y, 4)],
            domain::Range::AtMost(8),
            model_origin(92_031),
        )
        .unwrap();
    // Keep z, x, y coupled and unfixed so neither dual-fix nor probing eliminates them prematurely.
    b.add_linear_domain(
        vec![(z, 1), (x, 1), (y, 1)],
        domain::Range::AtLeast(1),
        model_origin(92_032),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(z, 1), (x, -1), (y, 1)],
        domain::Range::AtMost(1),
        model_origin(92_033),
    )
    .unwrap();
    b.objective(vec![(z, 1), (x, 2), (y, 3), (f, 1)]).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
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
    let fold_pos = red
        .records
        .iter()
        .position(|r| matches!(r, presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind))
        .expect("expected IndicatorReduced for payload folding");
    let scale_pos = red
        .records
        .iter()
        .position(
            |r| matches!(r, presolve::record::Record::RowScaled { row, gcd: 2 } if *row == r_ind),
        )
        .expect("expected RowScaled(gcd=2) on indicator payload");
    let tight_pos = red
        .records
        .iter()
        .position(|r| matches!(r, presolve::record::Record::CoefficientTightened { row, column, coeff: 2 } if *row == r_ind && *column == x))
        .expect("expected CoefficientTightened on scaled indicator payload");
    assert!(fold_pos < scale_pos && scale_pos < tight_pos);

    let mut rclk = test_clock();
    presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
}

#[test]
fn binary_equivalent_aggregate_then_row_merged_replays_cleanly() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let b_aux = b.add_binary().unwrap();
    let c_aux = b.add_binary().unwrap();
    let y = b.add_integer(0, 3).unwrap();
    let w = b.add_integer(0, 3).unwrap();

    // Implication cycle: x0 == !b_aux == x1 == !c_aux == x0 via non-parallel 2-var inequalities.
    b.add_linear_domain(
        vec![(x0, 1), (b_aux, 1)],
        domain::Range::AtMost(1),
        model_origin(92_040),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x1, 1), (b_aux, 1)],
        domain::Range::AtLeast(1),
        model_origin(92_041),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x1, 1), (c_aux, 1)],
        domain::Range::AtMost(1),
        model_origin(92_042),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x0, 1), (c_aux, 1)],
        domain::Range::AtLeast(1),
        model_origin(92_043),
    )
    .unwrap();

    // Once `aggregate` substitutes `x1 = x0` from the `BinaryEquivalent` row, `r_keep` and `r_abs` become parallel!
    let r_keep = b
        .add_linear_domain(
            vec![(x0, 1), (y, 1), (w, 1)],
            domain::Range::AtLeast(2),
            model_origin(92_044),
        )
        .unwrap();
    let r_abs = b
        .add_linear_domain(
            vec![(x1, 2), (y, 2), (w, 2)],
            domain::Range::AtLeast(6),
            model_origin(92_045),
        )
        .unwrap();
    // Extra rows on `x0`, `y`, `w` so none are dual-fixed or tightened and `x0` survives as representative.
    b.add_linear_domain(
        vec![(x0, 1), (y, 2), (w, 1)],
        domain::Range::AtLeast(1),
        model_origin(92_046),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x0, 1), (y, -1), (w, -1)],
        domain::Range::AtMost(0),
        model_origin(92_047),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(y, 1), (w, 1)],
        domain::Range::AtMost(5),
        model_origin(92_048),
    )
    .unwrap();
    b.objective(vec![
        (x0, 5),
        (x1, 1),
        (b_aux, 1),
        (c_aux, 1),
        (y, 2),
        (w, 3),
    ])
    .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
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
    assert!(
        red.records.iter().any(|r| matches!(
            r,
            presolve::record::Record::BinaryEquivalent { target, source, relation: presolve::record::Relation::Equal }
                if *target == x1 && *source == x0
        )),
        "expected BinaryEquivalent in {:?}",
        red.records
    );
    assert!(red.records.iter().any(|r| matches!(
        r,
        presolve::record::Record::SyntheticSubstituted { column, .. } if *column == x1
    )));
    assert!(
        red.records.iter().any(|r| matches!(
            r,
            presolve::record::Record::RowMerged { into, absorbed }
                if *into == r_keep && *absorbed == r_abs
        )),
        "expected RowMerged({r_keep:?}, {r_abs:?}) in {:?}",
        red.records
    );

    let mut rclk = test_clock();
    presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
}

#[test]
fn replay_enforces_structural_guards_and_open_bound_limits() {
    struct GuardFamily {
        frozen: problem::column::Id,
    }
    impl space::lazy::LazyFamily for GuardFamily {
        fn id(&self) -> space::lazy::Id {
            space::lazy::Id::new(0)
        }
        fn capabilities(&self) -> space::lazy::Capabilities {
            space::lazy::Capabilities::IntegralOnly
        }
        fn support(&self) -> &[problem::column::Id] {
            std::slice::from_ref(&self.frozen)
        }
        fn owned(&self) -> &[problem::column::Id] {
            &[]
        }
        fn check(&self, _: &space::Point, _: &mut space::lazy::Meter) -> space::lazy::Verdict {
            space::lazy::Verdict::Holds
        }
        fn complete(&self, pt: &space::Point, _: &mut space::lazy::Meter) -> Option<space::Point> {
            Some(pt.clone())
        }
        fn separate(
            &self,
            _: &space::Relaxed,
            _: &mut Vec<problem::constraint::LinearConstraint>,
            _: &mut space::lazy::Meter,
        ) {
        }
        fn locks(&self, _: problem::column::Id) -> Option<space::lazy::Locks> {
            None
        }
    }

    // 1. Open-side bound validation rejects out-of-range and inverted bounds.
    {
        let mut b = problem::builder::Builder::new();
        let x_free = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        b.objective(vec![(x_free, 1)]).unwrap();
        let prob = b.build().unwrap();

        for bad_rec in [
            presolve::record::Record::BoundTightened {
                column: x_free,
                lower: Some(domain::BOUND_LIMIT + 10),
                upper: Some(5),
                fixing: presolve::record::Fixing::Activity,
            },
            presolve::record::Record::BoundTightened {
                column: x_free,
                lower: Some(-domain::BOUND_LIMIT - 10),
                upper: Some(5),
                fixing: presolve::record::Fixing::Activity,
            },
            presolve::record::Record::BoundTightened {
                column: x_free,
                lower: Some(10),
                upper: Some(5),
                fixing: presolve::record::Fixing::Activity,
            },
            presolve::record::Record::BoundTightened {
                column: x_free,
                lower: None,
                upper: None,
                fixing: presolve::record::Fixing::Activity,
            },
            presolve::record::Record::ColumnFixed {
                column: x_free,
                value: domain::BOUND_LIMIT + 10,
                fixing: presolve::record::Fixing::Activity,
                witness: None,
            },
            presolve::record::Record::ColumnDominated {
                column: x_free,
                value: -domain::BOUND_LIMIT - 10,
            },
        ] {
            let mut clk = test_clock();
            assert!(
                matches!(
                    presolve::replay::verify_replay(
                        &prob,
                        std::slice::from_ref(&bad_rec),
                        None,
                        &mut clk,
                    ),
                    Err(presolve::replay::ReplayError::InvalidRecord { index: 0 })
                ),
                "expected InvalidRecord for {bad_rec:?}"
            );
        }
    }

    // 2. Substituted, SlackFolded, BoundSubstituted reject protected/level/indicator-card columns.
    enum GuardMode {
        Lazy,
        Tie,
        Indicator,
        Cardinality,
    }
    for mode in [
        GuardMode::Lazy,
        GuardMode::Tie,
        GuardMode::Indicator,
        GuardMode::Cardinality,
    ] {
        let mut b = problem::builder::Builder::new();
        let c0 = b.add_continuous(0, 10).unwrap();
        let y = b.add_binary().unwrap();
        let r_eq = b
            .add_linear_domain(
                vec![(c0, 1), (y, 1)],
                domain::Range::Equal(1),
                model_origin(92_050),
            )
            .unwrap();
        let r_le = b
            .add_linear_domain(
                vec![(c0, 1), (y, 2)],
                domain::Range::AtMost(5),
                model_origin(92_051),
            )
            .unwrap();
        if matches!(mode, GuardMode::Indicator) {
            b.add_indicator_domain(
                y,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(c0, 1)],
                domain::Range::AtMost(4),
                model_origin(92_052),
            )
            .unwrap();
        } else if matches!(mode, GuardMode::Cardinality) {
            let z = b.add_binary().unwrap();
            b.add_cardinality(
                vec![y, z],
                problem::constraint::CardinalitySense::AtMost,
                1,
                model_origin(92_053),
            )
            .unwrap();
        }
        b.objective(vec![(y, 1)]).unwrap();
        let pivot_col = if matches!(mode, GuardMode::Cardinality | GuardMode::Tie) {
            y
        } else {
            c0
        };
        if matches!(mode, GuardMode::Tie) {
            b.tie(problem::metadata::TieEntry::new(
                problem::metadata::TieCoordinate::new(0),
                pivot_col,
                1,
            ))
            .unwrap();
        }
        let mut prob = b.build().unwrap();
        if matches!(mode, GuardMode::Lazy) {
            let fam = space::lazy::Families::new(vec![std::sync::Arc::new(GuardFamily {
                frozen: pivot_col,
            })]);
            prob = prob.with_families(fam).unwrap();
        }

        let mut bad_recs = vec![
            presolve::record::Record::Substituted {
                column: pivot_col,
                row: r_eq,
            },
            presolve::record::Record::BoundSubstituted {
                column: pivot_col,
                row: r_eq,
            },
        ];
        if matches!(
            mode,
            GuardMode::Lazy | GuardMode::Tie | GuardMode::Indicator
        ) {
            bad_recs.push(presolve::record::Record::SlackFolded {
                column: pivot_col,
                row: r_le,
            });
        }
        for bad_rec in bad_recs {
            let mut clk = test_clock();
            assert!(
                matches!(
                    presolve::replay::verify_replay(
                        &prob,
                        std::slice::from_ref(&bad_rec),
                        None,
                        &mut clk,
                    ),
                    Err(presolve::replay::ReplayError::InvalidRecord { index: 0 })
                ),
                "expected InvalidRecord for {bad_rec:?}"
            );
        }
    }

    // 3. Protected row (via Level::row) rejects Substituted, SlackFolded, BoundSubstituted, and CoefficientTightened.
    for case in 0..4_usize {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().unwrap();
        let c = b.add_continuous(0, 10).unwrap();
        let r_eq = b
            .add_linear_domain(
                vec![(c, 1), (x, 1)],
                domain::Range::Equal(1),
                model_origin(92_060),
            )
            .unwrap();
        let r_le = b
            .add_linear_domain(
                vec![(c, 1), (x, 2)],
                domain::Range::AtMost(2),
                model_origin(92_061),
            )
            .unwrap();
        let r_tight = b
            .add_linear_domain(
                vec![(x, 4), (c, 1)],
                domain::Range::AtMost(4),
                model_origin(92_062),
            )
            .unwrap();
        let obj_id = b.objective(vec![(x, 1)]).unwrap();
        let (r_prot, bad_rec) = match case {
            0 => (
                r_eq,
                presolve::record::Record::Substituted {
                    column: c,
                    row: r_eq,
                },
            ),
            1 => (
                r_eq,
                presolve::record::Record::BoundSubstituted {
                    column: c,
                    row: r_eq,
                },
            ),
            2 => (
                r_le,
                presolve::record::Record::SlackFolded {
                    column: c,
                    row: r_le,
                },
            ),
            _ => (
                r_tight,
                presolve::record::Record::CoefficientTightened {
                    row: r_tight,
                    column: x,
                    coeff: 1,
                },
            ),
        };
        b.level(problem::objective::Level::new(
            obj_id,
            0,
            None,
            problem::objective::HoldRule::Exact,
            Some(r_prot),
            problem::objective::Position::Last,
        ))
        .unwrap();
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        assert!(
            matches!(
                presolve::replay::verify_replay(
                    &prob,
                    std::slice::from_ref(&bad_rec),
                    None,
                    &mut clk,
                ),
                Err(presolve::replay::ReplayError::InvalidRecord { index: 0 })
            ),
            "expected InvalidRecord for protected row on {bad_rec:?}"
        );
    }

    // 4. BoundSubstituted rejects `live_degree > 1` or nonzero objective cost when retaining `r_idx`.
    {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_continuous(0, 5).unwrap();
        let x1 = b.add_continuous(0, 5).unwrap();
        let y = b.add_integer(0, 5).unwrap();
        let r_eq0 = b
            .add_linear_domain(
                vec![(x0, 1), (y, 1)],
                domain::Range::Equal(3),
                model_origin(92_070),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x0, 1), (y, 2)],
            domain::Range::AtMost(8),
            model_origin(92_071),
        )
        .unwrap();
        let r_eq1 = b
            .add_linear_domain(
                vec![(x1, 1), (y, 1)],
                domain::Range::Equal(3),
                model_origin(92_072),
            )
            .unwrap();
        b.objective(vec![(x1, 2), (y, 1)]).unwrap();
        let prob = b.build().unwrap();

        for bad_rec in [
            // `x0` has live_degree == 2.
            presolve::record::Record::BoundSubstituted {
                column: x0,
                row: r_eq0,
            },
            // `x1` has nonzero objective cost `2`.
            presolve::record::Record::BoundSubstituted {
                column: x1,
                row: r_eq1,
            },
        ] {
            let mut clk = test_clock();
            assert!(
                matches!(
                    presolve::replay::verify_replay(
                        &prob,
                        std::slice::from_ref(&bad_rec),
                        None,
                        &mut clk,
                    ),
                    Err(presolve::replay::ReplayError::InvalidRecord { index: 0 })
                ),
                "expected InvalidRecord for {bad_rec:?}"
            );
        }
    }

    // 5. Eliminated column rejects Substituted, SlackFolded, BoundSubstituted, and CoefficientTightened.
    {
        let mut b = problem::builder::Builder::new();
        let c_elim = b.add_continuous(0, 10).unwrap();
        let c_other = b.add_continuous(0, 10).unwrap();
        let x_bin = b.add_binary().unwrap();
        let r_def = b
            .add_linear_domain(
                vec![(c_elim, 1), (c_other, -1)],
                domain::Range::Equal(0),
                model_origin(92_080),
            )
            .unwrap();
        let r_eq = b
            .add_linear_domain(
                vec![(c_elim, 1), (x_bin, 1)],
                domain::Range::Equal(1),
                model_origin(92_081),
            )
            .unwrap();
        let r_le = b
            .add_linear_domain(
                vec![(c_elim, 1), (x_bin, 2)],
                domain::Range::AtMost(3),
                model_origin(92_082),
            )
            .unwrap();
        let r_tight = b
            .add_linear_domain(
                vec![(x_bin, 4), (c_other, 1)],
                domain::Range::AtMost(4),
                model_origin(92_083),
            )
            .unwrap();
        let r_bin_elim = b
            .add_linear_domain(
                vec![(x_bin, 1)],
                domain::Range::Equal(1),
                model_origin(92_084),
            )
            .unwrap();
        b.objective(vec![(c_other, 1)]).unwrap();
        let prob = b.build().unwrap();

        for (first, second) in [
            (
                presolve::record::Record::Substituted {
                    column: c_elim,
                    row: r_def,
                },
                presolve::record::Record::Substituted {
                    column: c_elim,
                    row: r_eq,
                },
            ),
            (
                presolve::record::Record::Substituted {
                    column: c_elim,
                    row: r_def,
                },
                presolve::record::Record::SlackFolded {
                    column: c_elim,
                    row: r_le,
                },
            ),
            (
                presolve::record::Record::Substituted {
                    column: c_elim,
                    row: r_def,
                },
                presolve::record::Record::BoundSubstituted {
                    column: c_elim,
                    row: r_eq,
                },
            ),
            (
                presolve::record::Record::Substituted {
                    column: x_bin,
                    row: r_bin_elim,
                },
                presolve::record::Record::CoefficientTightened {
                    row: r_tight,
                    column: x_bin,
                    coeff: 1,
                },
            ),
        ] {
            let mut clk = test_clock();
            assert!(
                matches!(
                    presolve::replay::verify_replay(&prob, &[first, second], None, &mut clk),
                    Err(presolve::replay::ReplayError::InvalidRecord { index: 1 })
                ),
                "expected InvalidRecord at index 1"
            );
        }
    }
}

#[test]
fn iff_dual_lock_requires_unfixed_binary_and_rejects_fixed_trigger_and_level_cols() {
    // 1a. Fixed-off trigger (`ActiveOn::One`, `z = 0`) + continuous payload `Iff` must NOT be
    //     weakened to `If` (and then retired) by dual-lock simplification, and must replay cleanly.
    {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().unwrap();
        let x = b.add_continuous(0, 10).unwrap();
        b.add_linear_domain(vec![(z, 1)], domain::Range::AtMost(0), model_origin(93_000))
            .unwrap();
        let r_ind = b
            .add_indicator_domain(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::Iff,
                vec![(x, 1)],
                domain::Range::AtMost(5),
                model_origin(93_001),
            )
            .unwrap();
        // Negative cost pushes `z` toward `active_on = One`, with only `Iff`'s up-lock on `z`.
        b.objective(vec![(z, -1), (x, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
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
        let has_live_iff = red.problem.constraints().iter().any(|(_, con)| {
            matches!(
                con.kind(),
                problem::constraint::ConstraintKind::Indicator(ind)
                    if matches!(ind.mode(), problem::constraint::IndicatorMode::Iff)
            )
        });
        assert!(
            has_live_iff,
            "fixed-off trigger continuous Iff indicator must remain Iff, not relax to If"
        );
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();

        // Spurious `IndicatorReduced` after `z` is fixed off (no payload change) must fail replay.
        let mut bad_clk = test_clock();
        let err = presolve::replay::verify_replay(
            &prob,
            &[
                presolve::record::Record::ColumnFixed {
                    column: z,
                    value: 0,
                    fixing: presolve::record::Fixing::SingletonRow,
                    witness: None,
                },
                presolve::record::Record::IndicatorReduced { constraint: r_ind },
            ],
            None,
            &mut bad_clk,
        );
        assert!(
            matches!(
                err,
                Err(presolve::replay::ReplayError::InvalidRecord { index: 1 })
            ),
            "expected InvalidRecord at index 1 for fixed-off Iff->If replay, got {err:?}"
        );
    }

    // 1b. Fixed-off trigger (`ActiveOn::One`, `z = 0`) + continuous payload with fixed term `f = 1`:
    //     payload folding emits `IndicatorReduced`, `Iff` stays `Iff`, and `verify_replay` succeeds.
    {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().unwrap();
        let f = b.add_integer(0, 1).unwrap();
        let x = b.add_continuous(0, 10).unwrap();
        b.add_linear_domain(vec![(z, 1)], domain::Range::AtMost(0), model_origin(93_010))
            .unwrap();
        b.add_linear_domain(
            vec![(f, 1)],
            domain::Range::AtLeast(1),
            model_origin(93_011),
        )
        .unwrap();
        let r_ind = b
            .add_indicator_domain(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::Iff,
                vec![(x, 1), (f, 1)],
                domain::Range::AtMost(5),
                model_origin(93_012),
            )
            .unwrap();
        b.objective(vec![(z, -2), (x, 1), (f, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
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
        assert!(red.records.iter().any(|r| matches!(
            r,
            presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind
        )));
        let kept_iff = red.problem.constraints().iter().any(|(_, con)| {
            matches!(
                con.kind(),
                problem::constraint::ConstraintKind::Indicator(ind)
                    if matches!(ind.mode(), problem::constraint::IndicatorMode::Iff)
                        && ind.terms().len() == 1
                        && ind.range().bounds() == (None, Some(4))
            )
        });
        assert!(
            kept_iff,
            "expected folded continuous Iff payload `x <= 4` to remain Iff"
        );
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
    }

    // 1c. Fixed-off trigger (`ActiveOn::Zero`, `z = 1`) + continuous payload `Iff` also remains `Iff`.
    {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().unwrap();
        let x = b.add_continuous(0, 10).unwrap();
        b.add_linear_domain(
            vec![(z, 1)],
            domain::Range::AtLeast(1),
            model_origin(93_020),
        )
        .unwrap();
        b.add_indicator_domain(
            z,
            problem::constraint::ActiveOn::Zero,
            problem::constraint::IndicatorMode::Iff,
            vec![(x, 1)],
            domain::Range::AtMost(5),
            model_origin(93_021),
        )
        .unwrap();
        b.objective(vec![(z, 1), (x, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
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
        assert!(red.problem.constraints().iter().any(|(_, con)| {
            matches!(
                con.kind(),
                problem::constraint::ConstraintKind::Indicator(ind)
                    if matches!(ind.mode(), problem::constraint::IndicatorMode::Iff)
            )
        }));
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
    }

    // 1d. Unfixed binary trigger in `level_cols` (tie entry) must NOT weaken `Iff` -> `If`,
    //     and `verify_replay` must reject a spurious `IndicatorReduced`.
    {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().unwrap();
        let x = b.add_continuous(0, 10).unwrap();
        let r_ind = b
            .add_indicator_domain(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::Iff,
                vec![(x, 1)],
                domain::Range::AtMost(5),
                model_origin(93_030),
            )
            .unwrap();
        b.objective(vec![(z, -1), (x, 1)]).unwrap();
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            z,
            1,
        ))
        .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = presolve::working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let _progressed = presolve::indicator::run(
            &mut ws,
            &prob,
            policy::IndicatorPresolveMode::SixPhase,
            Some(10_000),
            space::Acceptance::Every,
            None,
            &mut clk,
        )
        .unwrap();
        assert!(!ws.records().iter().any(|r| matches!(
            r,
            presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind
        )));
        assert!(ws.indicators().iter().any(|ind| {
            ind.live && matches!(ind.mode, problem::constraint::IndicatorMode::Iff)
        }));

        let mut bad_clk = test_clock();
        let err = presolve::replay::verify_replay(
            &prob,
            &[presolve::record::Record::IndicatorReduced { constraint: r_ind }],
            None,
            &mut bad_clk,
        );
        assert!(matches!(
            err,
            Err(presolve::replay::ReplayError::InvalidRecord { index: 0 })
        ));
    }

    // 1e. Positive control: unfixed open binary trigger with non-opposing up-lock and negative
    //     objective cost weakens `Iff` -> `If` and replays cleanly.
    {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().unwrap();
        let x1 = b.add_continuous(0, 10).unwrap();
        let x2 = b.add_continuous(0, 10).unwrap();
        let r_ind = b
            .add_indicator_domain(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::Iff,
                vec![(x1, 1), (x2, 1)],
                domain::Range::AtMost(5),
                model_origin(93_040),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x1, 1), (x2, -1)],
            domain::Range::AtLeast(0),
            model_origin(93_041),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(x2, 1), (x1, -1)],
            domain::Range::AtLeast(0),
            model_origin(93_042),
        )
        .unwrap();
        b.objective(vec![(z, -1), (x1, 1), (x2, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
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
        assert!(red.records.iter().any(|r| matches!(
            r,
            presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind
        )));
        assert!(red.problem.constraints().iter().any(|(_, con)| {
            matches!(
                con.kind(),
                problem::constraint::ConstraintKind::Indicator(ind)
                    if matches!(ind.mode(), problem::constraint::IndicatorMode::If)
            )
        }));
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
    }
}

#[test]
fn big_m_shadow_does_not_absorb_parallel_promoted_row_and_replays_cleanly() {
    // Round 1 materializes a Big-M shadow row `x + y + 15*z1 <= 20` (`shadow_of_indicator = Some(0)`).
    // Probing in Round 1 fixes `z2 = 1`, so Round 2 promotes `r_ind2` (`z2 == 1 => x + y + 15*z1 <= 18`)
    // into a linear row with the exact same term signature after the shadow row.
    // `merge_parallel_rows` must NOT let the shadow row absorb/delete the promoted row or break replay.
    let mut b = problem::builder::Builder::new();
    let z1 = b.add_binary().unwrap();
    let z2 = b.add_binary().unwrap();
    let z3 = b.add_binary().unwrap();
    let x = b.add_integer(0, 10).unwrap();
    let y = b.add_integer(0, 10).unwrap();

    b.add_indicator_domain(
        z1,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x, 1), (y, 1)],
        domain::Range::AtMost(5),
        model_origin(93_100),
    )
    .unwrap();
    let r_ind2 = b
        .add_indicator_domain(
            z2,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x, 1), (y, 1), (z1, 15)],
            domain::Range::AtMost(18),
            model_origin(93_101),
        )
        .unwrap();
    // Coupling clauses forcing `z2 == 1` only under 2-var probing (`z2 + z3 >= 1` and `z2 - z3 >= 0`):
    b.add_linear_domain(
        vec![(z2, 1), (z3, 1)],
        domain::Range::AtLeast(1),
        model_origin(93_102),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(z2, 1), (z3, -1)],
        domain::Range::AtLeast(0),
        model_origin(93_103),
    )
    .unwrap();
    // Keep `x`, `y`, `z1` coupled so none are dual-fixed or substituted away trivially.
    b.add_linear_domain(
        vec![(x, 1), (y, -1), (z1, 2)],
        domain::Range::AtLeast(0),
        model_origin(93_104),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(y, 1), (x, -1), (z1, 1)],
        domain::Range::AtLeast(0),
        model_origin(93_105),
    )
    .unwrap();
    let obj_id = b
        .objective(vec![(x, -1), (y, -1), (z1, 1), (z2, 1), (z3, 1)])
        .unwrap();
    b.level(problem::objective::Level::new(
        obj_id,
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Last,
    ))
    .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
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
    let shadow_pos = red
        .records
        .iter()
        .position(|r| matches!(r, presolve::record::Record::ShadowMaterialized { .. }))
        .expect("expected ShadowMaterialized in Round 1");
    let ind2_pos = red
        .records
        .iter()
        .position(|r| {
            matches!(
                r,
                presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind2
            )
        })
        .unwrap_or_else(|| {
            panic!(
                "expected r_ind2 to be promoted after z2 is probed to 1: {:?}",
                red.records
            )
        });
    assert!(
        shadow_pos < ind2_pos,
        "expected Big-M shadow to exist before r_ind2 promotion: {:?}",
        red.records
    );
    let mut rclk = test_clock();
    presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();

    // Solve both with presolve OFF and presolve ON to verify optimal objective `-17`
    // (x=y=9, z1=0, z2=1) is preserved; losing `<= 18` into `z1`'s `<= 20` Big-M shadow would
    // allow `x=y=10` (`-19`).
    let mut pol_off = policy::MipPolicy::default();
    pol_off.presolve.enabled = policy::Switch::Off;
    let pol_on = policy::MipPolicy::default();

    let mut drv_off = search::KernelSearchDriver::new();
    let mut drv_on = search::KernelSearchDriver::new();
    let mut obs_off = search::NullObserver;
    let mut obs_on = search::NullObserver;
    let res_off = drv_off
        .solve(
            search::SearchRequest::new(&prob, &pol_off, exec::Execution::Inline),
            &mut obs_off,
        )
        .unwrap();
    let res_on = drv_on
        .solve(
            search::SearchRequest::new(&prob, &pol_on, exec::Execution::Inline),
            &mut obs_on,
        )
        .unwrap();
    assert_eq!(res_off.status, search::SolveStatus::Optimal);
    assert_eq!(res_on.status, search::SolveStatus::Optimal);
    let inc_off = res_off.incumbent.as_ref().unwrap();
    let inc_on = res_on.incumbent.as_ref().unwrap();
    let rank_off =
        check::check_problem(&prob, &inc_off.point.values, check::CheckMode::Integral).unwrap();
    let rank_on =
        check::check_problem(&prob, &inc_on.point.values, check::CheckMode::Integral).unwrap();
    assert_eq!(rank_off, rank_on);
    assert_eq!(inc_on.point.objective.to_string(), "-17");
}

#[test]
fn half_open_bound_tightened_then_bound_substituted_and_coeff_tightened_replays_cleanly() {
    // `s` is half-open `[0, +oo)`. `y = 1` tightens `s` via `s + y >= 2` -> `BoundTightened`
    // (preserving `upper: None`), then `s + 3*z + x1 + x2 = 5` undergoes `BoundSubstituted`
    // -> `3*z + x1 + x2 <= 4`, and `CoefficientTightened` shrinks `z`'s coeff from `3` to `1`.
    let mut b = problem::builder::Builder::new();
    let s = b
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Finite(0),
                problem::column::Side::Free,
                problem::column::Integrality::Continuous,
            )
            .expect("s_col"),
        )
        .expect("s");
    let y = b.add_binary().expect("y");
    let z = b.add_binary().expect("z");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let w = b
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Finite(0),
                problem::column::Side::Free,
                problem::column::Integrality::Integer,
            )
            .expect("w_col"),
        )
        .expect("w");

    b.add_linear_domain(
        vec![(y, 1)],
        domain::Range::AtLeast(1),
        model_origin(94_001),
    )
    .expect("r_y");
    let r_tight = b
        .add_linear_domain(
            vec![(s, 1), (y, 1)],
            domain::Range::AtLeast(2),
            model_origin(94_002),
        )
        .expect("r_tight");
    let r_eq = b
        .add_linear_domain(
            vec![(s, 1), (z, 3), (x1, 1), (x2, 1), (w, -2)],
            domain::Range::Equal(5),
            model_origin(94_003),
        )
        .expect("r_eq");
    // Couple `z, x1, x2, w` so none are dual-fixed or substituted away before coeff tightening.
    b.add_linear_domain(
        vec![(z, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        model_origin(94_004),
    )
    .expect("r_c1");
    b.add_linear_domain(
        vec![(z, 1), (x2, 1)],
        domain::Range::AtLeast(1),
        model_origin(94_005),
    )
    .expect("r_c2");
    b.add_linear_domain(
        vec![(x1, 1), (x2, 1)],
        domain::Range::AtLeast(1),
        model_origin(94_006),
    )
    .expect("r_c3");
    b.add_linear_domain(
        vec![(w, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        model_origin(94_007),
    )
    .expect("r_c4");
    b.objective(vec![(y, 1), (z, 1), (x1, 1), (x2, 1), (w, 1)])
        .expect("obj");
    let prob = b.build().expect("prob");

    let mut clk = test_clock();
    let out = presolve::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk,
    )
    .expect("presolve");
    let presolve::record::Outcome::Reduced(red) = out else {
        panic!("expected Reduced");
    };

    let bound_tight_pos = red
        .records
        .iter()
        .position(|r| {
            matches!(
                r,
                presolve::record::Record::BoundTightened {
                    column,
                    lower: Some(1),
                    upper: None,
                    ..
                } if *column == s
            )
        })
        .unwrap_or_else(|| {
            panic!(
                "expected open-upper BoundTightened on s near {r_tight:?}: {:?}",
                red.records
            )
        });
    let bound_subst_pos = red
        .records
        .iter()
        .position(|r| {
            matches!(
                r,
                presolve::record::Record::BoundSubstituted { column, row }
                    if *column == s && *row == r_eq
            )
        })
        .unwrap_or_else(|| panic!("expected BoundSubstituted on s: {:?}", red.records));
    let coeff_tight_pos = red
        .records
        .iter()
        .position(|r| {
            matches!(
                r,
                presolve::record::Record::CoefficientTightened { row, column, .. }
                    if *row == r_eq && *column == z
            )
        })
        .unwrap_or_else(|| panic!("expected CoefficientTightened on r_eq: {:?}", red.records));

    assert!(bound_tight_pos < bound_subst_pos);
    assert!(bound_subst_pos < coeff_tight_pos);

    let mut rclk = test_clock();
    let rep = presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk)
        .expect("verify_replay must preserve half-open upper bound across BoundTightened");
    assert_eq!(rep.records_checked, red.records.len());
}

#[test]
fn simplify_spans_fixed_trigger_with_two_sided_if_indicator_replays_cleanly() {
    // `ind0` (`z == 1 <= x0 >= 0`, `x0 in [0, 5]`) fixes `z = 1` inside
    // `simplify_spans_and_dual_locks`. `ind1` shares trigger `z` and is a two-sided `If`
    // indicator `z == 1 => 1 <= x1 + x2 <= 6` where `x1 in [2, 5], x2 in [0, 4]` makes
    // the lower side non-binding (`2 >= 1`) while the upper side (`<= 6`) remains binding.
    let mut b = problem::builder::Builder::new();
    let z = b.add_binary().expect("z");
    let x0 = b.add_integer(0, 5).expect("x0");
    let x1 = b.add_integer(2, 5).expect("x1");
    let x2 = b.add_integer(0, 4).expect("x2");

    let r_ind0 = b
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::OnlyIf,
            vec![(x0, 1)],
            domain::Range::AtLeast(0),
            model_origin(94_101),
        )
        .expect("ind0");
    let r_ind1 = b
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x1, 1), (x2, 1)],
            domain::Range::between(1, 6).expect("between"),
            model_origin(94_102),
        )
        .expect("ind1");
    // Couple variables so nothing is fixed or retired before `simplify_spans_and_dual_locks`.
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(4),
        model_origin(94_103),
    )
    .expect("r_c1");
    b.add_linear_domain(
        vec![(x0, 1), (x2, 1)],
        domain::Range::AtLeast(2),
        model_origin(94_104),
    )
    .expect("r_c2");
    b.objective(vec![(z, 1), (x0, 1), (x1, 1), (x2, 1)])
        .expect("obj");
    let prob = b.build().expect("prob");

    let mut clk = test_clock();
    let out = presolve::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk,
    )
    .expect("presolve");
    let presolve::record::Outcome::Reduced(red) = out else {
        panic!("expected Reduced");
    };
    let z_fix_pos = red
        .records
        .iter()
        .position(|r| {
            matches!(
                r,
                presolve::record::Record::ColumnFixed {
                    column,
                    value: 1,
                    fixing: presolve::record::Fixing::IndicatorOrCardinality,
                    witness: Some(w),
                } if *column == z && *w == r_ind0
            )
        })
        .unwrap_or_else(|| {
            panic!(
                "expected ind0 to fix z = 1 in simplify_spans_and_dual_locks: {:?}",
                red.records
            )
        });
    assert!(red.records.iter().any(|r| matches!(
        r,
        presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind0
    )));
    let ind1_pos = red
        .records
        .iter()
        .position(|r| {
            matches!(
                r,
                presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind1
            )
        })
        .unwrap_or_else(|| panic!("expected IndicatorReduced for ind1: {:?}", red.records));
    assert!(z_fix_pos < ind1_pos);

    let mut rclk = test_clock();
    let rep = presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk)
        .expect("verify_replay must cleanly replay shared-trigger ind0->ind1");
    assert_eq!(rep.records_checked, red.records.len());
}
