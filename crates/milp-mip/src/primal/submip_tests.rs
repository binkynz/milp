//! Unit tests for neighborhood sub-MIP construction and execution.

use milp_core::clock;
use milp_core::model::{builder, column, level, priority, row, tie};
use milp_exact::number;

use crate::config;
use crate::primal::{neighborhood, submip};

#[test]
fn submip_runner_builds_and_runs_all_four_neighborhoods_inline_with_chunking() {
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x2 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x3 = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_least(
        vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
        2,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj = b
        .objective(vec![(x0, 5), (x1, 1), (x2, 2), (x3, 4)])
        .unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let runner = submip::SubMipRunner::new();
    let cfg = config::EngineConfig::default();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // RINS: LP agrees with incumbent on x0=0 and x3=0, frees x1, x2 -> finds optimum x1=1, x2=1.
    let rins_spec = neighborhood::NeighborhoodSpec::new(
        &problem,
        level::Id::new(0),
        &[],
        submip::SubMipKind::Rins,
    )
    .with_references(Some(&[0.0, 0.5, 0.5, 0.0]), Some(&[0, 1, 0, 1]));
    let rins_out = runner.run_inline(&rins_spec, &cfg, 100_000, &mut clk, None);
    assert!(matches!(rins_out, submip::SubMipStepOutcome::Found { .. }));

    // RENS: builds valid restricted child problem.
    let rens_spec = neighborhood::NeighborhoodSpec::new(
        &problem,
        level::Id::new(0),
        &[],
        submip::SubMipKind::Rens,
    )
    .with_references(Some(&[0.0, 0.5, 0.5, 0.0]), None);
    assert!(runner.build_neighborhood(&rens_spec).is_some());

    // LocalBranching with k=2 over 4 binaries.
    let lb_spec = neighborhood::NeighborhoodSpec::new(
        &problem,
        level::Id::new(0),
        &[],
        submip::SubMipKind::LocalBranching,
    )
    .with_references(None, Some(&[1, 0, 0, 1]))
    .with_params(cfg.search.heur.submip.rins.floor_per_mille, 2, None);
    let lb_out = runner.run_inline(&lb_spec, &cfg, 100_000, &mut clk, None);
    assert!(matches!(lb_out, submip::SubMipStepOutcome::Found { .. }));

    // Proximity targeting objective <= 4 from [1, 0, 0, 1] (obj=9).
    let prox_spec = neighborhood::NeighborhoodSpec::new(
        &problem,
        level::Id::new(0),
        &[],
        submip::SubMipKind::Proximity,
    )
    .with_references(None, Some(&[1, 0, 0, 1]))
    .with_params(cfg.search.heur.submip.rins.floor_per_mille, 2, Some(4));
    let prox_out = runner.run_inline(&prox_spec, &cfg, 100_000, &mut clk, None);
    assert!(matches!(prox_out, submip::SubMipStepOutcome::Found { .. }));

    // Fixing half the integer columns leaves a solvable residual child MIP.
    let fixed = vec![(x0, 0), (x1, 1)];
    let fix_spec = neighborhood::NeighborhoodSpec::new(
        &problem,
        level::Id::new(0),
        &[],
        submip::SubMipKind::Fixing,
    )
    .with_fixed_assignments(Some(&fixed));
    let fix_out = runner.run_inline(&fix_spec, &cfg, 100_000, &mut clk, None);
    assert!(matches!(fix_out, submip::SubMipStepOutcome::Found { .. }));

    // Tiny slice/budget session accounts every step's clock delta without spinning.
    let mut session = runner
        .start_session(&rins_spec, &cfg, 512)
        .expect("RINS session should open");
    let mut slice_clk =
        clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut frame = slice_clk.push_frame(128);
    let first = session.step(frame.clock_mut(), None);
    let _ = frame.finish();
    let spent_after_first = match first {
        submip::SubMipStepOutcome::Yielded { spent_raw }
        | submip::SubMipStepOutcome::Found { spent_raw, .. }
        | submip::SubMipStepOutcome::Exhausted { spent_raw }
        | submip::SubMipStepOutcome::Infeasible { spent_raw }
        | submip::SubMipStepOutcome::Cancelled { spent_raw } => spent_raw,
    };
    assert!(spent_after_first > 0);
    assert!(session.total_spent_raw() > 0);
}

#[test]
fn submip_preserves_metadata_general_int_slacks_and_fractional_continuous() {
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b
        .add_column(column::Column::bounded(0, 4, column::Integrality::Integer).unwrap())
        .unwrap();
    let x2 = b
        .add_column(column::Column::bounded(0, 4, column::Integrality::Integer).unwrap())
        .unwrap();
    let x3_cont = b
        .add_column(column::Column::bounded(0, 100, column::Integrality::Continuous).unwrap())
        .unwrap();
    let y_frac = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();

    // Indicator row: x1 + 4 * x0 <= 4
    let ind_row = b
        .add_row(row::Row::at_most(
            vec![(x1, 1), (x0, 4)],
            4,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    b.indicator(x0, x1, ind_row).unwrap();
    // Force fractional continuous y_frac = 3/2 when x1 + x2 = 1 or 2*y_frac + x1 >= 3.
    b.add_row(row::Row::at_least(
        vec![(x1, 1), (x2, 1)],
        2,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    b.add_row(row::Row::at_least(
        vec![(y_frac, 2), (x1, 1)],
        3,
        row::Origin::Model(row::Tag::new(2)),
    ))
    .unwrap();
    b.add_row(row::Row::at_least(
        vec![(x3_cont, 1), (x2, 1)],
        1,
        row::Origin::Model(row::Tag::new(3)),
    ))
    .unwrap();

    let obj = b
        .objective(vec![(x0, 5), (x1, 1), (x2, 2), (x3_cont, 1), (y_frac, 4)])
        .unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    b.tie(tie::Entry::new(tie::Coordinate::new(0), x1, 1))
        .unwrap();
    b.priorities(
        vec![
            Some(priority::Class::new(0)),
            Some(priority::Class::new(1)),
            None,
            None,
            None,
        ],
        Some(priority::Class::new(0)),
    )
    .unwrap();
    let problem = b.build();

    let runner = submip::SubMipRunner::new();
    let cfg = config::EngineConfig::default();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // RENS leaving x0 and x1 unfixed preserves indicators, priorities, and tie entries.
    let rens_spec = neighborhood::NeighborhoodSpec::new(
        &problem,
        level::Id::new(0),
        &[],
        submip::SubMipKind::Rens,
    )
    .with_references(Some(&[0.5, 1.5, 2.0, 0.0, 1.5]), None);
    let rens_child = runner
        .build_neighborhood(&rens_spec)
        .expect("RENS child should build");
    assert_eq!(rens_child.indicators().records().len(), 1);
    assert_eq!(rens_child.tie().entries().len(), 1);
    assert_eq!(
        rens_child.priorities().indicators(),
        Some(priority::Class::new(0))
    );
    assert_eq!(
        rens_child.priorities().class(x1),
        Some(priority::Class::new(1))
    );
    assert_eq!(
        rens_child.columns().get(x3_cont).unwrap().integrality(),
        column::Integrality::Continuous
    );

    // RINS fixing the indicator literal x0=0 drops invalid indicator metadata without failing.
    let rins_spec = neighborhood::NeighborhoodSpec::new(
        &problem,
        level::Id::new(0),
        &[],
        submip::SubMipKind::Rins,
    )
    .with_references(Some(&[0.0, 0.5, 1.5, 0.0, 1.25]), Some(&[0, 0, 2, 0, 2]));
    let rins_child = runner
        .build_neighborhood(&rins_spec)
        .expect("RINS fixing indicator switch should still build");
    assert!(rins_child.indicators().records().is_empty());

    // LocalBranching over mixed binary + general integers (`x0, x1, x2`, radius=2) finds optimal
    // fractional continuous coordinate y_frac = 3/2 when x1=0, x2=2 (not truncated to 0!).
    let lb_spec = neighborhood::NeighborhoodSpec::new(
        &problem,
        level::Id::new(0),
        &[],
        submip::SubMipKind::LocalBranching,
    )
    .with_references(None, Some(&[1, 0, 4, 0, 2]))
    .with_params(cfg.search.heur.submip.rins.floor_per_mille, 2, None);
    let lb_out = runner.run_inline(&lb_spec, &cfg, 200_000, &mut clk, None);
    match lb_out {
        submip::SubMipStepOutcome::Found { values, .. } => {
            assert_eq!(values.len(), problem.columns().len());
            let y_val = values.get(y_frac.slot()).expect("y_frac value");
            assert_eq!(*y_val, number::Rational::new(3, 2).unwrap());
        }
        other => panic!("expected LocalBranching Found with rational y_frac, got {other:?}"),
    }

    // Proximity on pure general integers builds binary distance slacks and improves objective.
    let mut gb = builder::Builder::new();
    let g0 = gb
        .add_column(column::Column::bounded(0, 5, column::Integrality::Integer).unwrap())
        .unwrap();
    let g1 = gb
        .add_column(column::Column::bounded(0, 5, column::Integrality::Integer).unwrap())
        .unwrap();
    let gc = gb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    gb.add_row(row::Row::at_least(
        vec![(g0, 1), (g1, 1)],
        2,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    gb.add_row(row::Row::at_least(
        vec![(gc, 2), (g0, 1)],
        3,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    let gobj = gb.objective(vec![(g0, 3), (g1, 1), (gc, 2)]).unwrap();
    gb.level(level::Level::new(
        gobj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let gen_prob = gb.build();
    let prox_spec = neighborhood::NeighborhoodSpec::new(
        &gen_prob,
        level::Id::new(0),
        &[],
        submip::SubMipKind::Proximity,
    )
    .with_references(None, Some(&[2, 2, 1]))
    .with_params(cfg.search.heur.submip.rins.floor_per_mille, 2, Some(6));
    let prox_out = runner.run_inline(&prox_spec, &cfg, 200_000, &mut clk, None);
    match prox_out {
        submip::SubMipStepOutcome::Found { values, .. } => {
            assert_eq!(values.len(), gen_prob.columns().len());
        }
        other => panic!("expected Proximity Found on general integers, got {other:?}"),
    }

    // Top-4 solution pool deduplicates, sorts best-first, and caps at 4 entries.
    let mut b_cut = builder::Builder::new();
    let c0 = b_cut.add_column(column::Column::binary().unwrap()).unwrap();
    let c1 = b_cut.add_column(column::Column::binary().unwrap()).unwrap();
    let c2 = b_cut.add_column(column::Column::binary().unwrap()).unwrap();
    b_cut
        .add_row(row::Row::at_least(
            vec![(c0, 1), (c1, 1), (c2, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let cut_obj = b_cut.objective(vec![(c0, 4), (c1, 2), (c2, 1)]).unwrap();
    b_cut
        .level(level::Level::new(
            cut_obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let cut_prob = b_cut.build();

    let mut pool_inc = submip::SubMipIncumbent::default();
    for v in [5_i64, 3, 1, 4, 2, 1] {
        pool_inc.record_solution(number::Rational::from(v), vec![number::Rational::from(v)]);
    }
    assert_eq!(pool_inc.pool.len(), 4);
    assert_eq!(pool_inc.best_obj, Some(number::Rational::from(1)));
    assert_eq!(
        pool_inc
            .pool
            .iter()
            .map(|(o, _)| o.clone())
            .collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
            .into_iter()
            .map(number::Rational::from)
            .collect::<Vec<_>>()
    );

    // Crossover and DINS build valid neighborhoods from pooled solutions and solve sub-MIPs.
    let sol_pool = vec![vec![0_i64, 1, 1], vec![0_i64, 1, 0], vec![1_i64, 1, 0]];
    let cross_spec = neighborhood::NeighborhoodSpec::new(
        &cut_prob,
        level::Id::new(0),
        &[],
        submip::SubMipKind::Rins,
    )
    .with_solution_pool(Some(&sol_pool))
    .with_params(cfg.search.heur.submip.rins.floor_per_mille, 2, Some(2));
    assert!(runner.build_crossover(&cross_spec).is_some());
    let mut cross_session = runner
        .start_crossover_session_with_cancel(&cross_spec, &cfg, 100_000, None)
        .expect("Crossover session should open");
    let mut cross_clk =
        clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut cross_frame = cross_clk.push_frame(100_000);
    let cross_out = cross_session.step(cross_frame.clock_mut(), None);
    let _ = cross_frame.finish();
    assert!(matches!(
        cross_out,
        submip::SubMipStepOutcome::Found { .. } | submip::SubMipStepOutcome::Yielded { .. }
    ));

    let dins_spec = cross_spec.with_references(Some(&[0.0, 0.5, 0.5]), Some(&[0, 1, 1]));
    let mut dins_session = runner
        .start_dins_session_with_cancel(&dins_spec, &cfg, 100_000, None)
        .expect("DINS session should open");
    let mut dins_clk =
        clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut dins_frame = dins_clk.push_frame(100_000);
    let dins_out = dins_session.step(dins_frame.clock_mut(), None);
    let _ = dins_frame.finish();
    assert!(matches!(
        dins_out,
        submip::SubMipStepOutcome::Found { .. } | submip::SubMipStepOutcome::Yielded { .. }
    ));
}
