use milp_core::{domain, problem, space};
use milp_model::policy;
use milp_presolve as presolve;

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
            super::model_origin(1),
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
    let mut rclk1 = super::test_clock();
    let rep1 = presolve::replay::verify_replay(&prob1, &recs1, None, &mut rclk1)
        .expect("ProbingAggregated empty_infeasible with contradiction=None must verify");
    assert_eq!(rep1.records_checked, 1);
    assert!(!rep1.contradiction_confirmed);

    let err1 = presolve::record::Contradiction::Row {
        row: presolve::record::RowRef::Original(r_other),
        least: 0,
        most: 0,
    };
    let mut rclk1_err = super::test_clock();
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
            super::model_origin(10),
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
        row: presolve::record::RowRef::Original(r_cap),
        least: 0,
        most: 2,
    };
    let mut rclk2 = super::test_clock();
    let rep2 = presolve::replay::verify_replay(&prob2, &recs2, Some(&err2), &mut rclk2)
        .expect("ColumnsMerged must strip absorbed from ws.rows before confirm_contradiction");
    assert!(rep2.contradiction_confirmed);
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
            super::model_origin(0),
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
    let mut clk = super::test_clock();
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
    let sc_le = pb_scale
        .add_linear_domain(
            vec![(sy, 2)],
            domain::Range::AtMost(1),
            super::model_origin(1),
        )
        .unwrap();
    let sc_ge = pb_scale
        .add_linear_domain(
            vec![(sy, 2)],
            domain::Range::AtLeast(1),
            super::model_origin(0),
        )
        .unwrap();
    pb_scale
        .add_linear_domain(
            vec![(sy, 2), (sz, -2)],
            domain::Range::Equal(0),
            super::model_origin(2),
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
    let mut clk2 = super::test_clock();
    let scale_rep = presolve::replay::verify_replay(
        &prob_scale,
        &recs_scale,
        Some(&presolve::record::Contradiction::Column {
            column: sy,
            row: Some(sc_ge),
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
    let mut clk3 = super::test_clock();
    assert!(
        presolve::replay::verify_replay(
            &prob_scale,
            &recs_without_implied,
            Some(&presolve::record::Contradiction::Column {
                column: sy,
                row: Some(sc_ge),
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
        .add_linear_domain(
            vec![(b, 1)],
            domain::Range::Equal(1),
            super::model_origin(0),
        )
        .unwrap();
    let ind_id = pb_ind
        .add_indicator_domain(
            b,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x, 1)],
            domain::Range::AtMost(-1),
            super::model_origin(1),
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
    let mut clk1 = super::test_clock();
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
    assert!(matches!(
        c1,
        presolve::record::Contradiction::Row { row, .. }
            if row == presolve::record::RowRef::Original(ind_id)
    ));
    let mut vclk1 = super::test_clock();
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
            super::model_origin(0),
        )
        .unwrap();
    pb_par
        .add_linear_domain(
            vec![(xi, 10), (xc, -6)],
            domain::Range::AtLeast(1),
            super::model_origin(1),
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
    let mut clk2 = super::test_clock();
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
    let mut vclk2 = super::test_clock();
    let rep2 = presolve::replay::verify_replay(&prob_par, &recs2, Some(&c2), &mut vclk2)
        .expect("parallel row contradiction must be confirmed by replay");
    assert!(rep2.contradiction_confirmed);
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
                super::model_origin(91_000),
            )
            .unwrap();
        } else {
            b.add_cardinality(
                vec![bin, target],
                problem::constraint::CardinalitySense::AtMost,
                1,
                super::model_origin(91_001),
            )
            .unwrap();
        }
        b.objective(vec![(bin, 1), (target, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = super::test_clock();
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
            super::model_origin(91_010),
        )
        .unwrap();
        b.objective(vec![(c0, 1), (c1, 1), (c2, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = super::test_clock();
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
            super::model_origin(91_020),
        )
        .unwrap();
        b.objective(vec![(c0, 1), (c1, 1)]).unwrap();
        let fam = space::lazy::Families::new(vec![std::sync::Arc::new(GuardFamily { frozen: c1 })]);
        let prob = b.build().unwrap().with_families(fam).unwrap();
        let mut clk = super::test_clock();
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
            super::model_origin(91_030),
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
        let mut clk = super::test_clock();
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
                super::model_origin(91_040),
            )
            .unwrap();
        } else {
            b.add_cardinality(
                vec![c0, c1],
                problem::constraint::CardinalitySense::AtMost,
                1,
                super::model_origin(91_041),
            )
            .unwrap();
        }
        b.objective(vec![(c0, 1), (c1, 1)]).unwrap();
        let prob = b.build().unwrap();
        let mut clk = super::test_clock();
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
            let mut clk = super::test_clock();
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
                super::model_origin(92_050),
            )
            .unwrap();
        let r_le = b
            .add_linear_domain(
                vec![(c0, 1), (y, 2)],
                domain::Range::AtMost(5),
                super::model_origin(92_051),
            )
            .unwrap();
        if matches!(mode, GuardMode::Indicator) {
            b.add_indicator_domain(
                y,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(c0, 1)],
                domain::Range::AtMost(4),
                super::model_origin(92_052),
            )
            .unwrap();
        } else if matches!(mode, GuardMode::Cardinality) {
            let z = b.add_binary().unwrap();
            b.add_cardinality(
                vec![y, z],
                problem::constraint::CardinalitySense::AtMost,
                1,
                super::model_origin(92_053),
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
            let mut clk = super::test_clock();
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
                super::model_origin(92_060),
            )
            .unwrap();
        let r_le = b
            .add_linear_domain(
                vec![(c, 1), (x, 2)],
                domain::Range::AtMost(2),
                super::model_origin(92_061),
            )
            .unwrap();
        let r_tight = b
            .add_linear_domain(
                vec![(x, 4), (c, 1)],
                domain::Range::AtMost(4),
                super::model_origin(92_062),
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
        let mut clk = super::test_clock();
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
                super::model_origin(92_070),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x0, 1), (y, 2)],
            domain::Range::AtMost(8),
            super::model_origin(92_071),
        )
        .unwrap();
        let r_eq1 = b
            .add_linear_domain(
                vec![(x1, 1), (y, 1)],
                domain::Range::Equal(3),
                super::model_origin(92_072),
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
            let mut clk = super::test_clock();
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
                super::model_origin(92_080),
            )
            .unwrap();
        let r_eq = b
            .add_linear_domain(
                vec![(c_elim, 1), (x_bin, 1)],
                domain::Range::Equal(1),
                super::model_origin(92_081),
            )
            .unwrap();
        let r_le = b
            .add_linear_domain(
                vec![(c_elim, 1), (x_bin, 2)],
                domain::Range::AtMost(3),
                super::model_origin(92_082),
            )
            .unwrap();
        let r_tight = b
            .add_linear_domain(
                vec![(x_bin, 4), (c_other, 1)],
                domain::Range::AtMost(4),
                super::model_origin(92_083),
            )
            .unwrap();
        let r_bin_elim = b
            .add_linear_domain(
                vec![(x_bin, 1)],
                domain::Range::Equal(1),
                super::model_origin(92_084),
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
            let mut clk = super::test_clock();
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
