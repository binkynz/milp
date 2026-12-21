use milp_core::{clock, domain, exec, problem, space};
use milp_exact::number;
use milp_model::policy;
use milp_presolve as presolve;
use milp_search as search;
use milp_search::SolveDriver as _;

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
            super::model_origin(0),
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
                    super::model_origin(u32::try_from(i + 1).unwrap()),
                )
                .unwrap();
                // And cap y_s when u_s == 1 via linear or indicator: y_s <= 20
                b.add_indicator_domain(
                    u_s,
                    problem::constraint::ActiveOn::One,
                    problem::constraint::IndicatorMode::If,
                    vec![(y_s, 1)],
                    domain::Range::AtMost(20),
                    super::model_origin(u32::try_from(n_switches + i + 1).unwrap()),
                )
                .unwrap();
            } else {
                // y_s - 20 * u_s <= 0 -> when u_s == 0, y_s <= 0; when u_s == 1, y_s <= 20.
                b.add_linear_domain(
                    vec![(y_s, 1), (u_s, -20)],
                    domain::Range::AtMost(0),
                    super::model_origin(u32::try_from(i + 1).unwrap()),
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
            super::model_origin(10_000),
        )
        .unwrap();
        b.objective(vec![(*switches.first().unwrap(), 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = super::test_clock();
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
                let mut rclk = super::test_clock();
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
                super::model_origin(u32::try_from(i).unwrap()),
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
            super::model_origin(5_000),
        )
        .unwrap();

        let row_terms: Vec<(problem::column::Id, i64)> =
            long_vars.iter().map(|&v| (v, 1)).collect();
        b.add_linear_domain(
            row_terms,
            domain::Range::AtMost(i64::try_from(2 * row_len).unwrap()),
            super::model_origin(5_001),
        )
        .unwrap();
        b.objective(vec![(z, -10)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = super::test_clock();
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
        super::check_feasible_point(&prob, orig_pt.values());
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
        super::model_origin(0),
    )
    .unwrap();
    b.add_indicator_domain(
        z,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x, 1)],
        domain::Range::AtMost(9),
        super::model_origin(1),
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
        super::model_origin(2),
    )
    .unwrap();
    b.objective(vec![(z, 1), (x, 2), (w, 1), (y, 1), (q, 1), (k, 1)])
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
        super::model_origin(0),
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
            super::model_origin(u32::try_from(i + 1).unwrap()),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(yi, 1)],
            domain::Range::AtMost(cap),
            super::model_origin(u32::try_from(10 + i).unwrap()),
        )
        .unwrap();
    }

    let cover: Vec<_> = y.iter().map(|&yi| (yi, 1)).collect();
    b.add_linear_domain(cover, domain::Range::AtLeast(105), super::model_origin(50))
        .unwrap();
    b.objective(vec![(*u.first().unwrap(), 10)]).unwrap();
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
            super::model_origin(0),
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
                super::model_origin(u32::try_from(idx + 1).unwrap()),
            )
            .unwrap();
            b.add_linear_domain(
                vec![(fl, 1)],
                domain::Range::AtMost(cap),
                super::model_origin(u32::try_from(1_000 + idx).unwrap()),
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
                super::model_origin(u32::try_from(2_000 + r).unwrap()),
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
        let mut rclk = super::test_clock();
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
    let mut full_clk = super::test_clock();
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
        let mut pclk = super::test_clock();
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
        let mut vclk = super::test_clock();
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
    let mut clk_roi_off = super::test_clock();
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
    let mut vclk_off = super::test_clock();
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
        let origin = super::model_origin(u32::try_from(i).unwrap());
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

    let mut clk_yield_on = super::test_clock();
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
    let mut clk_yield_off = super::test_clock();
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
        let origin = super::model_origin(u32::try_from(i).unwrap());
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

    let mut clk_uy_on = super::test_clock();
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
    let mut clk_uy_off = super::test_clock();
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
fn probing_nonbinary_aggregation_and_lifting_e2e_parity() {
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
                    super::model_origin(base_tag),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(x, 1), (y, 30)],
                    domain::Range::AtLeast(-3),
                    super::model_origin(base_tag + 1),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(x, 1), (y, 30)],
                    domain::Range::AtMost(37),
                    super::model_origin(base_tag + 2),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(x, 1), (y, -30)],
                    domain::Range::AtLeast(-23),
                    super::model_origin(base_tag + 3),
                )
                .unwrap();
                // Probing-dependent VUB + liftable knapsack inequality (`k_arity` terms):
                // y == 0 => z <= 5 (branch slack on 10*y + z <= 12 is 12 - 5 = 7 > global 12 - 8 = 4).
                b.add_linear_domain(
                    vec![(z, 1), (y, -3)],
                    domain::Range::AtMost(5),
                    super::model_origin(base_tag + 4),
                )
                .unwrap();
                let mut lift_terms = vec![(y, 10_i64), (z, 1_i64)];
                if k_arity >= 2 {
                    let w = b.add_integer(0, 1).unwrap();
                    b.add_linear_domain(
                        vec![(w, 1), (y, -1)],
                        domain::Range::AtMost(0),
                        super::model_origin(base_tag + 5),
                    )
                    .unwrap();
                    lift_terms.push((w, 1));
                }
                if k_arity >= 3 {
                    let q = b.add_integer(0, 1).unwrap();
                    b.add_linear_domain(
                        vec![(q, 1), (y, 1)],
                        domain::Range::AtMost(1),
                        super::model_origin(base_tag + 6),
                    )
                    .unwrap();
                    lift_terms.push((q, 1));
                }
                b.add_linear_domain(
                    lift_terms,
                    domain::Range::AtMost(12),
                    super::model_origin(base_tag + 7),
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
                panic!("expected Reduced for N={n_blocks}, K={k_arity}");
            };
            let mut rclk = super::test_clock();
            presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();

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
                super::check_feasible_point(&prob, uncrushed.values());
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
