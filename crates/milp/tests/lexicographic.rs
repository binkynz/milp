#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp::{exact, model, options, solve};

#[test]
fn lexicographic_relative_tolerance_and_tie_break() {
    let mut b = model::Builder::new();
    let f0 = b.add_binary().unwrap();
    let f1 = b.add_binary().unwrap();
    let q0 = b.add_integer(0, 5).unwrap();
    let q1 = b.add_integer(0, 5).unwrap();

    b.add_eq([(q0, 1), (q1, 1)], 4).unwrap();
    b.add_le([(q0, 1), (f0, -5)], 0).unwrap();
    b.add_le([(q1, 1), (f1, -5)], 0).unwrap();

    let cost = b
        .add_level(
            model::Sense::Minimize,
            [(q0, 100), (q1, 105)],
            0,
            model::HoldRule::RelativeTolerance(options::tolerance_ratio!(2 / 100)),
        )
        .unwrap();
    let facilities = b
        .add_objective(model::Sense::Minimize, [(f0, 1), (f1, 1)])
        .unwrap();
    b.add_tie_break(f0, model::TieDirection::Maximize).unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.levels().len(), 2);
    assert_eq!(out.levels().first().unwrap().level, cost);
    assert_eq!(
        out.levels().first().unwrap().objective,
        Some(exact::Rational::from(400))
    );
    assert_eq!(out.levels().get(1).unwrap().level, facilities);
    assert_eq!(
        out.levels().get(1).unwrap().objective,
        Some(exact::Rational::from(1))
    );
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(f0), Some(1));
    assert_eq!(sol.int_value(f1), Some(0));
}

#[test]
fn lexicographic_absolute_tolerance_trades_level0_for_level1() {
    let mut b = model::Builder::new();
    let a = b.add_binary().unwrap();
    let c = b.add_binary().unwrap();
    b.add_eq([(a, 1), (c, 1)], 1).unwrap();
    b.add_level(
        model::Sense::Minimize,
        [(a, 10), (c, 12)],
        0,
        model::HoldRule::AbsoluteTolerance(2),
    )
    .unwrap();
    b.add_level(
        model::Sense::Maximize,
        [(a, 1), (c, 5)],
        0,
        model::HoldRule::Exact,
    )
    .unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(a), Some(0));
    assert_eq!(sol.int_value(c), Some(1));
    assert_eq!(
        out.levels().get(1).unwrap().objective,
        Some(exact::Rational::from(5))
    );
}

#[test]
fn lexicographic_mixed_continuous_enforces_earlier_hold() {
    let mut b = model::Builder::new();
    let x = b.add_binary().unwrap();
    let y = b.add_continuous(0, 4).unwrap();
    b.add_ge([(y, 2), (x, 2)], 1).unwrap();
    b.add_objective(model::Sense::Minimize, [(y, 2), (x, 2)])
        .unwrap();
    b.add_objective(model::Sense::Maximize, [(x, 1)]).unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(x), Some(0));
    assert_eq!(sol.value(y), exact::Rational::new(1, 2).as_ref().ok());
}

#[test]
fn tie_breaking_directions_and_validation() {
    let build_tie = |dir: model::TieDirection| {
        let mut b = model::Builder::new();
        let x0 = b.add_binary().unwrap();
        let x1 = b.add_binary().unwrap();
        b.add_eq([(x0, 1), (x1, 1)], 1).unwrap();
        b.set_objective(model::Sense::Minimize, [(x0, 1), (x1, 1)])
            .unwrap();
        b.add_tie_coordinate([(x0, 2), (x1, 1)], dir).unwrap();
        let opts = options::Options::default();
        let out = b.build().unwrap().solve(&opts).unwrap();
        assert_eq!(out.status(), solve::Status::Optimal);
        let sol = out.solution().unwrap();
        (sol.int_value(x0).unwrap(), sol.int_value(x1).unwrap())
    };
    assert_eq!(build_tie(model::TieDirection::Maximize), (1, 0));
    assert_eq!(build_tie(model::TieDirection::Minimize), (0, 1));

    let mut b = model::Builder::new();
    let c = b.add_continuous(0, 5).unwrap();
    let f = b.add_free_integer().unwrap();
    assert!(matches!(
        b.add_tie_break(c, model::TieDirection::Maximize),
        Err(model::BuildError::InvalidTieBreak { .. })
    ));
    assert!(matches!(
        b.add_tie_break(f, model::TieDirection::Minimize),
        Err(model::BuildError::InvalidTieBreak { .. })
    ));
}

#[test]
fn middle_level_unbounded_marks_later_levels_unknown_and_suppresses_observer_events() {
    struct Collector {
        events: Vec<solve::ProgressEvent>,
    }
    impl solve::Observer for Collector {
        fn on_event(&mut self, event: &solve::ProgressEvent) {
            self.events.push(event.clone());
        }
    }

    let mut b = model::Builder::new();
    let x = b.add_integer(0, 5).unwrap();
    let y = b.add_nonnegative_integer().unwrap();
    let z = b.add_binary().unwrap();
    let l0 = b.add_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
    let l1 = b.add_objective(model::Sense::Maximize, [(y, 1)]).unwrap();
    let l2 = b.add_objective(model::Sense::Minimize, [(z, 1)]).unwrap();
    let mdl = b.build().unwrap();

    let with_override = options::Options::default().with_level_override(
        l0,
        options::LevelOptions::default().with_cuts(options::Cuts::Off),
    );
    let override_out = mdl.solve(&with_override).unwrap();
    assert_eq!(override_out.status(), solve::Status::Unbounded);

    let mut dummy_b = model::Builder::new();
    let dv = dummy_b.add_binary().unwrap();
    for _ in 0..3 {
        dummy_b
            .add_objective(model::Sense::Minimize, [(dv, 1)])
            .unwrap();
    }
    let bogus = dummy_b
        .add_objective(model::Sense::Minimize, [(dv, 1)])
        .unwrap();
    let bad_opts =
        options::Options::default().with_level_override(bogus, options::LevelOptions::default());
    assert!(matches!(
        mdl.solve(&bad_opts),
        Err(solve::SolveError::UnknownLevelOverride(id)) if id == bogus
    ));

    let mut obs = Collector { events: Vec::new() };
    let out = mdl
        .solve_with_observer(&options::Options::default(), &mut obs)
        .unwrap();
    assert_eq!(out.status(), solve::Status::Unbounded);
    let ray = out.ray().unwrap();
    assert_eq!(ray.level(), l1);
    assert_eq!(ray.get(x), None);
    assert!(ray.get(y).unwrap_or(0) > 0);

    assert_eq!(out.levels().len(), 3);
    assert_eq!(out.levels().first().unwrap().status, solve::Status::Optimal);
    assert_eq!(
        out.levels().get(1).unwrap().status,
        solve::Status::Unbounded
    );
    let l2_out = out.levels().get(2).unwrap();
    assert_eq!(l2_out.level, l2);
    assert_eq!(l2_out.status, solve::Status::Unknown);
    assert_eq!(l2_out.objective, None);
    assert_eq!(l2_out.bound, None);

    let l2_events = obs.events.iter().any(|ev| match ev {
        solve::ProgressEvent::LevelStarted { level }
        | solve::ProgressEvent::Incumbent { level, .. }
        | solve::ProgressEvent::Bound { level, .. }
        | solve::ProgressEvent::LevelFinished { level, .. } => *level == l2,
        _ => false,
    });
    assert!(!l2_events);
}

#[test]
fn fractional_held_level_followed_by_unbounded_level_confirms_unbounded() {
    let mut b = model::Builder::new();
    let y = b.add_continuous(0, 5).unwrap();
    let z = b.add_nonnegative_integer().unwrap();
    b.add_ge([(y, 2)], 1).unwrap();
    let _l0 = b.add_objective(model::Sense::Minimize, [(y, 1)]).unwrap();
    let l1 = b.add_objective(model::Sense::Maximize, [(z, 1)]).unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Unbounded);
    let sol = out.solution().unwrap();
    assert_eq!(sol.value(y), exact::Rational::new(1, 2).as_ref().ok());
    let ray = out.ray().unwrap();
    assert_eq!(ray.level(), l1);
    assert!(ray.get(z).unwrap_or(0) > 0);
}

#[test]
fn root_bound_reflects_level_zero_only_not_later_levels() {
    let mut b = model::Builder::new();
    let y = b.add_integer(0, 5).unwrap();
    b.add_ge([(y, 2)], 1).unwrap();
    b.add_level(model::Sense::Maximize, [], 7, model::HoldRule::Exact)
        .unwrap();
    b.add_level(model::Sense::Minimize, [(y, 1)], 0, model::HoldRule::Exact)
        .unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.root_bound(), Some(7.0));
}

#[test]
fn multi_level_overrides_apply_per_level_cuts_presolve_and_work_budget() {
    let mut b = model::Builder::new();
    let n = 16_usize;
    let vars: Vec<model::Var> = (0..n).map(|_| b.add_binary().unwrap()).collect();
    let weights = [
        3_i64, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
    ];
    b.add_le(vars.iter().copied().zip(weights), 140).unwrap();
    let l0 = b
        .add_level(
            model::Sense::Maximize,
            vars.iter().copied().zip(weights),
            0,
            model::HoldRule::AbsoluteTolerance(5),
        )
        .unwrap();
    let l1 = b
        .add_level(
            model::Sense::Minimize,
            vars.iter().enumerate().map(|(i, &v)| {
                let c = i64::try_from((i % 5) + 1).unwrap_or(1);
                (v, c)
            }),
            0,
            model::HoldRule::Exact,
        )
        .unwrap();
    let mdl = b.build().unwrap();

    let override_l0 = options::LevelOptions::new()
        .with_presolve(options::Presolve::Disabled)
        .with_cuts(options::Cuts::Off);
    let override_l1 = options::LevelOptions::new()
        .with_heuristics(options::Heuristics::Off)
        .with_budget(options::Budget::Ticks(options::work_ticks!(100_000)));
    let opts = options::Options::default()
        .with_level_override(l0, override_l0)
        .with_level_override(l1, override_l1)
        .with_seed(5);

    let out = mdl.solve(&opts).unwrap();
    assert_eq!(out.verdict(), solve::Verdict::Optimal);
    assert_eq!(out.levels().len(), 2);

    let tight_l1 =
        options::LevelOptions::new().with_budget(options::Budget::Ticks(options::work_ticks!(1)));
    let tight_opts = options::Options::default().with_level_override(l1, tight_l1);
    let tight_out = mdl.solve(&tight_opts).unwrap();
    assert_eq!(
        tight_out.levels().first().unwrap().verdict(),
        solve::Verdict::Optimal
    );
    assert_eq!(tight_out.stop_reason(), solve::StopReason::WorkLimit);
}
