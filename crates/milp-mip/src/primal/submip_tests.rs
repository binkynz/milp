//! Unit tests for neighborhood sub-MIP construction and execution.

use milp_core::clock;
use milp_core::model::{builder, column, level, row};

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
