use milp_core::{check, domain, exec, problem, space};
use milp_model::policy;
use milp_presolve as presolve;
use milp_search as search;
use milp_search::SolveDriver as _;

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
                super::model_origin(92_000),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x, 2), (y, 1)],
            domain::Range::AtLeast(1),
            super::model_origin(92_001),
        )
        .unwrap();
        // Give `z` higher degree than `x` so `aggregate` substitutes `x` via `r_ind`.
        b.add_linear_domain(
            vec![(z, 2), (y, 1)],
            domain::Range::AtLeast(1),
            super::model_origin(92_002),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(z, 3), (y, 1)],
            domain::Range::AtLeast(1),
            super::model_origin(92_003),
        )
        .unwrap();
        b.objective(vec![(z, 2), (y, 1)]).unwrap();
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

        let mut rclk = super::test_clock();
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
            super::model_origin(92_010),
        )
        .unwrap();
        let r_ind = b
            .add_indicator_domain(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(x, 1), (y, -1)],
                domain::Range::Equal(0),
                super::model_origin(92_011),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x, 1), (y, 2)],
            domain::Range::AtLeast(3),
            super::model_origin(92_012),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(y, 1), (x, 3)],
            domain::Range::AtLeast(4),
            super::model_origin(92_013),
        )
        .unwrap();
        b.objective(vec![(x, 1), (y, 1)]).unwrap();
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
        assert!(red.records.iter().any(|r| matches!(
            r,
            presolve::record::Record::IndicatorReduced { constraint } if *constraint == r_ind
        )));
        let mut rclk = super::test_clock();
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
                super::model_origin(92_020),
            )
            .unwrap();
        let r_par = b
            .add_linear_domain(
                vec![(x, 1), (z, 4)],
                domain::Range::AtMost(9),
                super::model_origin(92_021),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x, 1), (w, -1), (z, 1)],
            domain::Range::AtLeast(-5),
            super::model_origin(92_022),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(w, 1), (x, 1)],
            domain::Range::AtLeast(1),
            super::model_origin(92_023),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(w, 1), (x, -1)],
            domain::Range::AtMost(5),
            super::model_origin(92_024),
        )
        .unwrap();
        b.objective(vec![(x, -1), (z, 1), (w, 1)]).unwrap();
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
        let mut rclk = super::test_clock();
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
        super::model_origin(92_030),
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
            super::model_origin(92_031),
        )
        .unwrap();
    // Keep z, x, y coupled and unfixed so neither dual-fix nor probing eliminates them prematurely.
    b.add_linear_domain(
        vec![(z, 1), (x, 1), (y, 1)],
        domain::Range::AtLeast(1),
        super::model_origin(92_032),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(z, 1), (x, -1), (y, 1)],
        domain::Range::AtMost(1),
        super::model_origin(92_033),
    )
    .unwrap();
    b.objective(vec![(z, 1), (x, 2), (y, 3), (f, 1)]).unwrap();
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

    let mut rclk = super::test_clock();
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
        super::model_origin(92_040),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x1, 1), (b_aux, 1)],
        domain::Range::AtLeast(1),
        super::model_origin(92_041),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x1, 1), (c_aux, 1)],
        domain::Range::AtMost(1),
        super::model_origin(92_042),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x0, 1), (c_aux, 1)],
        domain::Range::AtLeast(1),
        super::model_origin(92_043),
    )
    .unwrap();

    // Once `aggregate` substitutes `x1 = x0` from the `BinaryEquivalent` row, `r_keep` and `r_abs` become parallel!
    let r_keep = b
        .add_linear_domain(
            vec![(x0, 1), (y, 1), (w, 1)],
            domain::Range::AtLeast(2),
            super::model_origin(92_044),
        )
        .unwrap();
    let r_abs = b
        .add_linear_domain(
            vec![(x1, 2), (y, 2), (w, 2)],
            domain::Range::AtLeast(6),
            super::model_origin(92_045),
        )
        .unwrap();
    // Extra rows on `x0`, `y`, `w` so none are dual-fixed or tightened and `x0` survives as representative.
    b.add_linear_domain(
        vec![(x0, 1), (y, 2), (w, 1)],
        domain::Range::AtLeast(1),
        super::model_origin(92_046),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x0, 1), (y, -1), (w, -1)],
        domain::Range::AtMost(0),
        super::model_origin(92_047),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(y, 1), (w, 1)],
        domain::Range::AtMost(5),
        super::model_origin(92_048),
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

    let mut rclk = super::test_clock();
    presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();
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
        super::model_origin(93_100),
    )
    .unwrap();
    let r_ind2 = b
        .add_indicator_domain(
            z2,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x, 1), (y, 1), (z1, 15)],
            domain::Range::AtMost(18),
            super::model_origin(93_101),
        )
        .unwrap();
    // Coupling clauses forcing `z2 == 1` only under 2-var probing (`z2 + z3 >= 1` and `z2 - z3 >= 0`):
    b.add_linear_domain(
        vec![(z2, 1), (z3, 1)],
        domain::Range::AtLeast(1),
        super::model_origin(93_102),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(z2, 1), (z3, -1)],
        domain::Range::AtLeast(0),
        super::model_origin(93_103),
    )
    .unwrap();
    // Keep `x`, `y`, `z1` coupled so none are dual-fixed or substituted away trivially.
    b.add_linear_domain(
        vec![(x, 1), (y, -1), (z1, 2)],
        domain::Range::AtLeast(0),
        super::model_origin(93_104),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(y, 1), (x, -1), (z1, 1)],
        domain::Range::AtLeast(0),
        super::model_origin(93_105),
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
    let mut rclk = super::test_clock();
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
        super::model_origin(94_001),
    )
    .expect("r_y");
    let r_tight = b
        .add_linear_domain(
            vec![(s, 1), (y, 1)],
            domain::Range::AtLeast(2),
            super::model_origin(94_002),
        )
        .expect("r_tight");
    let r_eq = b
        .add_linear_domain(
            vec![(s, 1), (z, 3), (x1, 1), (x2, 1), (w, -2)],
            domain::Range::Equal(5),
            super::model_origin(94_003),
        )
        .expect("r_eq");
    // Couple `z, x1, x2, w` so none are dual-fixed or substituted away before coeff tightening.
    b.add_linear_domain(
        vec![(z, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        super::model_origin(94_004),
    )
    .expect("r_c1");
    b.add_linear_domain(
        vec![(z, 1), (x2, 1)],
        domain::Range::AtLeast(1),
        super::model_origin(94_005),
    )
    .expect("r_c2");
    b.add_linear_domain(
        vec![(x1, 1), (x2, 1)],
        domain::Range::AtLeast(1),
        super::model_origin(94_006),
    )
    .expect("r_c3");
    b.add_linear_domain(
        vec![(w, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        super::model_origin(94_007),
    )
    .expect("r_c4");
    b.objective(vec![(y, 1), (z, 1), (x1, 1), (x2, 1), (w, 1)])
        .expect("obj");
    let prob = b.build().expect("prob");

    let mut clk = super::test_clock();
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

    let mut rclk = super::test_clock();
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
            super::model_origin(94_101),
        )
        .expect("ind0");
    let r_ind1 = b
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x1, 1), (x2, 1)],
            domain::Range::between(1, 6).expect("between"),
            super::model_origin(94_102),
        )
        .expect("ind1");
    // Couple variables so nothing is fixed or retired before `simplify_spans_and_dual_locks`.
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(4),
        super::model_origin(94_103),
    )
    .expect("r_c1");
    b.add_linear_domain(
        vec![(x0, 1), (x2, 1)],
        domain::Range::AtLeast(2),
        super::model_origin(94_104),
    )
    .expect("r_c2");
    b.objective(vec![(z, 1), (x0, 1), (x1, 1), (x2, 1)])
        .expect("obj");
    let prob = b.build().expect("prob");

    let mut clk = super::test_clock();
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

    let mut rclk = super::test_clock();
    let rep = presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk)
        .expect("verify_replay must cleanly replay shared-trigger ind0->ind1");
    assert_eq!(rep.records_checked, red.records.len());
}
