//! Integration tests for exact primal presolve, native indicators/cardinalities,
//! generalized cardinality covering refutation, postsolve, decomposition, and replay.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_core::{check, clock, domain, problem, space};
use milp_exact::number;
use milp_mip::{policy, presolve};

fn test_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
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
        pol.big_m_numeric_limit = policy::PositiveU64::const_new(5);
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
        pol.big_m_numeric_limit = policy::PositiveU64::const_new(5);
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
            } if *column == x && *upper <= 9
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
