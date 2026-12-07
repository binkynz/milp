#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::str::FromStr as _;

use milp::{check, exact, exec, model, options, solve};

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
        .add_level(
            model::Sense::Minimize,
            [(f0, 1), (f1, 1)],
            0,
            model::HoldRule::Exact,
        )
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
        out.levels().first().unwrap().hold_kind,
        solve::HoldKind::Relative
    );
    assert_eq!(
        out.levels().first().unwrap().objective,
        Some(exact::Rational::from(400))
    );
    assert_eq!(out.levels().get(1).unwrap().level, facilities);
    assert_eq!(
        out.levels().get(1).unwrap().hold_kind,
        solve::HoldKind::None
    );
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
        model::HoldRule::absolute(2).unwrap(),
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
    b.add_level(
        model::Sense::Minimize,
        [(y, 2), (x, 2)],
        0,
        model::HoldRule::Exact,
    )
    .unwrap();
    b.add_level(model::Sense::Maximize, [(x, 1)], 0, model::HoldRule::Exact)
        .unwrap();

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
    let l0 = b
        .add_level(model::Sense::Minimize, [(x, 1)], 0, model::HoldRule::Exact)
        .unwrap();
    let l1 = b
        .add_level(model::Sense::Maximize, [(y, 1)], 0, model::HoldRule::Exact)
        .unwrap();
    let l2 = b
        .add_level(model::Sense::Minimize, [(z, 1)], 0, model::HoldRule::Exact)
        .unwrap();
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
            .add_level(model::Sense::Minimize, [(dv, 1)], 0, model::HoldRule::Exact)
            .unwrap();
    }
    let bogus = dummy_b
        .add_level(model::Sense::Minimize, [(dv, 1)], 0, model::HoldRule::Exact)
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
    let _l0 = b
        .add_level(model::Sense::Minimize, [(y, 1)], 0, model::HoldRule::Exact)
        .unwrap();
    let l1 = b
        .add_level(model::Sense::Maximize, [(z, 1)], 0, model::HoldRule::Exact)
        .unwrap();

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
            model::HoldRule::absolute(5).unwrap(),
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
        .with_budget(options::Budget::Units(options::work_units!(100_000)));
    let opts = options::Options::default()
        .with_level_override(l0, override_l0)
        .with_level_override(l1, override_l1)
        .with_seed(5);

    let out = mdl.solve(&opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.levels().len(), 2);

    let tight_l1 =
        options::LevelOptions::new().with_budget(options::Budget::Units(options::work_units!(1)));
    let tight_opts = options::Options::default().with_level_override(l1, tight_l1);
    let tight_out = mdl.solve(&tight_opts).unwrap();
    assert_eq!(
        tight_out.levels().first().unwrap().status,
        solve::Status::Optimal
    );
    assert_eq!(
        tight_out.levels().first().unwrap().hold_kind,
        solve::HoldKind::Relative
    );
    assert_eq!(tight_out.stop_reason(), solve::StopReason::WorkLimit);
    assert_eq!(
        tight_out.levels().get(1).unwrap().hold_kind,
        solve::HoldKind::None
    );
}

fn hard_two_level_model(
    l0_rule: model::HoldRule,
) -> (
    model::Model,
    model::LevelId,
    model::LevelId,
    solve::WarmStart,
) {
    let mut b = model::Builder::new();
    let weights = [
        7_i64, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45,
    ];
    let profits = [
        11_i64, 14, 17, 19, 23, 25, 29, 31, 35, 37, 41, 43, 47, 49, 53, 55, 59, 61, 65, 67,
    ];
    let vars: Vec<model::Var> = (0..weights.len())
        .map(|_| b.add_binary().unwrap())
        .collect();
    b.add_le(vars.iter().copied().zip(weights), 173).unwrap();
    let l0 = b
        .add_level(
            model::Sense::Maximize,
            vars.iter().copied().zip(profits),
            0,
            l0_rule,
        )
        .unwrap();
    let x0 = *vars.first().unwrap();
    let l1 = b
        .add_level(model::Sense::Minimize, [(x0, 1)], 0, model::HoldRule::Exact)
        .unwrap();
    let mdl = b.build().unwrap();
    let ws = solve::WarmStart::new([(x0, 0)]);

    (mdl, l0, l1, ws)
}

#[test]
fn unsettled_exact_policy_defaults_to_stop_and_drop_hold_advances_with_work_limit_stop_reason() {
    let (exact_mdl, l0, l1, ws) = hard_two_level_model(model::HoldRule::Exact);

    // Default UnsettledExactPolicy::Stop halts at level 0 with HoldKind::None.
    let stop_opts = options::Options::default().with_level_override(
        l0,
        options::LevelOptions::new().with_budget(options::Budget::Units(options::work_units!(1))),
    );
    let stop_out = exact_mdl
        .solve_with_warm_starts(&stop_opts, std::slice::from_ref(&ws), None)
        .unwrap();
    assert_eq!(stop_out.status(), solve::Status::Feasible);
    assert_eq!(stop_out.stop_reason(), solve::StopReason::WorkLimit);
    assert_eq!(stop_out.levels().len(), 2);
    assert_eq!(stop_out.levels().first().unwrap().level, l0);
    assert_eq!(
        stop_out.levels().first().unwrap().status,
        solve::Status::Feasible
    );
    assert_eq!(
        stop_out.levels().first().unwrap().hold_kind,
        solve::HoldKind::None
    );
    assert_eq!(stop_out.levels().get(1).unwrap().level, l1);
    assert_eq!(
        stop_out.levels().get(1).unwrap().status,
        solve::Status::Unknown
    );
    assert_eq!(
        stop_out.levels().get(1).unwrap().hold_kind,
        solve::HoldKind::None
    );

    // Opt-in UnsettledExactPolicy::DropHold drops level 0's hold and advances to level 1,
    // returning (Feasible, WorkLimit) even though level 1 proves Optimal.
    let drop_opts = options::Options::default().with_level_override(
        l0,
        options::LevelOptions::new()
            .with_budget(options::Budget::Units(options::work_units!(1)))
            .with_unsettled_exact(options::UnsettledExactPolicy::DropHold),
    );
    let drop_out = exact_mdl
        .solve_with_warm_starts(&drop_opts, std::slice::from_ref(&ws), None)
        .unwrap();
    assert_eq!(drop_out.status(), solve::Status::Feasible);
    assert_eq!(drop_out.stop_reason(), solve::StopReason::WorkLimit);
    assert_eq!(
        drop_out.levels().first().unwrap().status,
        solve::Status::Feasible
    );
    assert_eq!(
        drop_out.levels().first().unwrap().hold_kind,
        solve::HoldKind::Drop
    );
    assert_eq!(
        drop_out.levels().get(1).unwrap().status,
        solve::Status::Optimal
    );
    assert_eq!(
        drop_out.levels().get(1).unwrap().hold_kind,
        solve::HoldKind::None
    );

    // Relative tolerance advances unsettled level 0 with HoldKind::Relative and preserves
    // StopReason::WorkLimit when level 1 reaches Optimal.
    let (rel_mdl, rel_l0, _rel_l1, rel_ws) =
        hard_two_level_model(model::HoldRule::absolute(5).unwrap());
    let rel_opts = options::Options::default().with_level_override(
        rel_l0,
        options::LevelOptions::new().with_budget(options::Budget::Units(options::work_units!(1))),
    );
    let rel_out = rel_mdl
        .solve_with_warm_starts(&rel_opts, &[rel_ws], None)
        .unwrap();
    assert_eq!(rel_out.status(), solve::Status::Feasible);
    assert_eq!(rel_out.stop_reason(), solve::StopReason::WorkLimit);
    assert_eq!(
        rel_out.levels().first().unwrap().status,
        solve::Status::Feasible
    );
    assert_eq!(
        rel_out.levels().first().unwrap().hold_kind,
        solve::HoldKind::Relative
    );
    assert_eq!(
        rel_out.levels().get(1).unwrap().status,
        solve::Status::Optimal
    );
    assert_eq!(
        rel_out.levels().get(1).unwrap().hold_kind,
        solve::HoldKind::None
    );
}

#[test]
fn global_budget_clamps_level_budget_overrides_including_unlimited() {
    let (mdl, l0, l1, ws) = hard_two_level_model(model::HoldRule::Exact);

    // Global budget of 1 clamps level 0's Unlimited override and blocks DropHold advancement.
    let global_tight_opts = options::Options::default()
        .with_budget(options::Budget::Units(options::work_units!(1)))
        .with_level_override(
            l0,
            options::LevelOptions::new()
                .with_budget(options::Budget::Unlimited)
                .with_unsettled_exact(options::UnsettledExactPolicy::DropHold),
        );
    let out = mdl
        .solve_with_warm_starts(&global_tight_opts, &[ws], None)
        .unwrap();
    assert_eq!(out.status(), solve::Status::Feasible);
    assert_eq!(out.stop_reason(), solve::StopReason::WorkLimit);
    assert_eq!(out.levels().first().unwrap().level, l0);
    assert_eq!(
        out.levels().first().unwrap().hold_kind,
        solve::HoldKind::None
    );
    assert_eq!(out.levels().get(1).unwrap().level, l1);
    assert_eq!(out.levels().get(1).unwrap().status, solve::Status::Unknown);
    assert_eq!(
        out.levels().get(1).unwrap().hold_kind,
        solve::HoldKind::None
    );

    // Easy level 0 followed by hard level 1 with Budget::Unlimited override is still clamped
    // by global budget.
    let mut b = model::Builder::new();
    let weights = [
        7_i64, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45,
    ];
    let profits = [
        11_i64, 14, 17, 19, 23, 25, 29, 31, 35, 37, 41, 43, 47, 49, 53, 55, 59, 61, 65, 67,
    ];
    let vars: Vec<model::Var> = (0..weights.len())
        .map(|_| b.add_binary().unwrap())
        .collect();
    b.add_le(vars.iter().copied().zip(weights), 173).unwrap();
    let x0 = *vars.first().unwrap();
    let easy_l0 = b
        .add_level(model::Sense::Minimize, [(x0, 1)], 0, model::HoldRule::Exact)
        .unwrap();
    let hard_l1 = b
        .add_level(
            model::Sense::Maximize,
            vars.iter().copied().zip(profits),
            0,
            model::HoldRule::Exact,
        )
        .unwrap();
    let easy_hard = b.build().unwrap();

    let baseline = easy_hard
        .solve(
            &options::Options::default().with_level_override(
                hard_l1,
                options::LevelOptions::new()
                    .with_budget(options::Budget::Units(options::work_units!(1))),
            ),
        )
        .unwrap();
    let l0_work = baseline.levels().first().unwrap().stats.work.work_units;
    let global_units = options::WorkUnits::new(l0_work.saturating_add(5)).unwrap();
    let clamped_opts = options::Options::default()
        .with_budget(options::Budget::Units(global_units))
        .with_level_override(
            hard_l1,
            options::LevelOptions::new().with_budget(options::Budget::Unlimited),
        );
    let clamped_out = easy_hard.solve(&clamped_opts).unwrap();
    assert_eq!(clamped_out.stop_reason(), solve::StopReason::WorkLimit);
    assert_eq!(clamped_out.levels().first().unwrap().level, easy_l0);
    assert_eq!(
        clamped_out.levels().first().unwrap().status,
        solve::Status::Optimal
    );
    assert_eq!(
        clamped_out.levels().first().unwrap().hold_kind,
        solve::HoldKind::Exact
    );
    assert_eq!(clamped_out.levels().get(1).unwrap().level, hard_l1);
    assert_ne!(
        clamped_out.levels().get(1).unwrap().status,
        solve::Status::Optimal
    );
}

#[test]
fn lexicographic_continuous_relative_tolerance_holds_exact_fractional_limit() {
    // Level 0 minimizes x + 2*y over x + y >= 3, x,y in [0, 10] continuous => opt = 3 (x=3, y=0).
    // RelativeTolerance(1/2) => exact hold x + 2*y <= 3 + 3/2 = 9/2.
    // Level 1 maximizes y - x => optimal at x + y = 3, x + 2*y = 9/2 => y = 3/2, x = 3/2, obj = 0.
    // (Integer-floored slack floor(3/2)=1 would hold x + 2*y <= 4 => y=1, x=2, obj=-1.)
    let mut b = model::Builder::new();
    let x = b.add_continuous(0, 10).unwrap();
    let y = b.add_continuous(0, 10).unwrap();
    b.add_ge([(x, 1), (y, 1)], 3).unwrap();
    b.add_level(
        model::Sense::Minimize,
        [(x, 1), (y, 2)],
        0,
        model::HoldRule::RelativeTolerance(options::tolerance_ratio!(1 / 2)),
    )
    .unwrap();
    b.add_level(
        model::Sense::Maximize,
        [(y, 1), (x, -1)],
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
    assert_eq!(
        out.levels().first().unwrap().objective,
        Some(exact::Rational::new(9, 2).unwrap())
    );
    assert_eq!(
        out.levels().get(1).unwrap().objective,
        Some(exact::Rational::from(0))
    );
    let sol = out.solution().unwrap();
    assert_eq!(sol.value(x), exact::Rational::new(3, 2).as_ref().ok());
    assert_eq!(sol.value(y), exact::Rational::new(3, 2).as_ref().ok());
}

#[test]
fn decimal_and_rational_multilevel_maximize_minimize_and_rescale_invariance() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    // Model A: Maximize 0.2*x + 0.4*y + 0.1 (x in {0,1}, y in [0, 5] cont)
    // with constraint x + y <= 4, HoldRule::RelativeTolerance(1/10).
    // Opt level 0: x = 0, y = 4 => 0.4*4 + 0.1 = 1.7 = 17/10.
    // 10% tolerance on 17/10 = 17/100 => level 0 held >= 153/100 = 1.53.
    // Level 1: Minimize (1/3)*x + (1/6)*y + 1/2.
    // At x = 1: 0.2 + 0.4*y + 0.1 >= 1.53 => 0.4*y >= 1.23 => y >= 123/40 (and y <= 3).
    // Since 123/40 = 3.075 > 3, x = 1 is infeasible; so x = 0 and y >= (1.53 - 0.1)/0.4 = 143/40.
    // Level 1 value at x = 0, y = 143/40: (1/6)*(143/40) + 1/2 = 143/240 + 120/240 = 263/240.
    let build_scaled = |factor: i64| {
        let mut b = model::Builder::new();
        let x = b.add_binary().unwrap();
        let y = b.add_continuous(0, 5).unwrap();
        b.add_le([(x, 1), (y, 1)], 4).unwrap();
        let f_dec = exact::Decimal::from_i64(factor);
        let c_x = (dec("0.2").to_rational().numerator_i128().unwrap()) * i128::from(factor);
        let d_x = dec("0.2").to_rational().denominator_i128().unwrap();
        let c_y = (dec("0.4").to_rational().numerator_i128().unwrap()) * i128::from(factor);
        let d_y = dec("0.4").to_rational().denominator_i128().unwrap();
        let off = i128::from(factor);
        let _ = f_dec;
        b.add_level(
            model::Sense::Maximize,
            [(x, rat(c_x, d_x)), (y, rat(c_y, d_y))],
            rat(off, 10),
            model::HoldRule::RelativeTolerance(options::tolerance_ratio!(1 / 10)),
        )
        .unwrap();
        b.add_level(
            model::Sense::Minimize,
            [(x, rat(1, 3)), (y, rat(1, 6))],
            rat(1, 2),
            model::HoldRule::Exact,
        )
        .unwrap();
        (b.build().unwrap(), x, y)
    };

    let (mdl1, x1, y1) = build_scaled(1);
    let (mdl10, x10, y10) = build_scaled(10);

    struct EventLog(Vec<solve::ProgressEvent>);
    impl solve::Observer for EventLog {
        fn on_event(&mut self, event: &solve::ProgressEvent) {
            self.0.push(event.clone());
        }
    }
    let mut events = EventLog(Vec::new());
    let cancel = exec::CancelToken::new();
    let out1 = mdl1
        .solve_with_observer(&options::Options::default(), &mut events)
        .unwrap();
    let out1_cancel = mdl1
        .solve_with_cancel(&options::Options::default(), &cancel)
        .unwrap();
    let out10 = mdl10.solve(&options::Options::default()).unwrap();

    assert_eq!(out1.status(), solve::Status::Optimal);
    assert_eq!(out1_cancel.status(), solve::Status::Optimal);
    assert_eq!(out10.status(), solve::Status::Optimal);

    let expected_l0 = rat(153, 100);
    let expected_l1 = rat(263, 240);
    assert_eq!(
        out1.levels().first().unwrap().objective,
        Some(expected_l0.clone())
    );
    assert_eq!(out1.levels().first().unwrap().bound, Some(rat(17, 10)));
    assert_eq!(
        out1.levels().get(1).unwrap().objective,
        Some(expected_l1.clone())
    );
    assert_eq!(
        out1_cancel.levels().get(1).unwrap().objective,
        Some(expected_l1.clone())
    );

    // Rescale invariance: multiplying level 0 by 10 scales level 0 objective by 10, while
    // leaving primal point (x, y) and level 1 objective identical.
    assert_eq!(
        out10.levels().first().unwrap().objective,
        Some(rat(153, 10))
    );
    assert_eq!(
        out10.levels().get(1).unwrap().objective,
        Some(expected_l1.clone())
    );

    let sol1 = out1.solution().unwrap();
    let sol10 = out10.solution().unwrap();
    assert_eq!(sol1.value(x1), Some(&exact::Rational::zero()));
    assert_eq!(sol1.value(y1), Some(&rat(143, 40)));
    assert_eq!(sol10.value(x10), Some(&exact::Rational::zero()));
    assert_eq!(sol10.value(y10), Some(&rat(143, 40)));

    // Observer events report unscaled level 0 bound (17/10).
    assert!(events.0.iter().any(|ev| matches!(
        ev,
        solve::ProgressEvent::Bound { bound, .. } if *bound == rat(17, 10)
    )));

    // Independent check_model verifies unscaled multi-level objectives.
    let checked = check::check_model(&mdl1, sol1, check::CheckMode::Integral).unwrap();
    assert_eq!(checked, vec![expected_l0, expected_l1]);

    // Also verify Minimize + Decimal + AbsoluteTolerance(1) on integer vars.
    let mut b_abs = model::Builder::new();
    let a = b_abs.add_binary().unwrap();
    let c = b_abs.add_binary().unwrap();
    b_abs.add_eq([(a, 1), (c, 1)], 1).unwrap();
    b_abs
        .add_level(
            model::Sense::Minimize,
            [(a, dec("2.5")), (c, dec("3.5"))],
            dec("0.25"),
            model::HoldRule::absolute(1).unwrap(),
        )
        .unwrap();
    b_abs
        .add_level(
            model::Sense::Maximize,
            [(a, dec("0.5")), (c, dec("4.5"))],
            dec("1.0"),
            model::HoldRule::Exact,
        )
        .unwrap();
    let mdl_abs = b_abs.build().unwrap();
    let out_abs = mdl_abs.solve(&options::Options::default()).unwrap();
    assert_eq!(out_abs.status(), solve::Status::Optimal);
    // Level 0 opt: a=1, c=0 => 2.5 + 0.25 = 2.75 = 11/4. AbsoluteTolerance(1) allows <= 3.75.
    // With a=0, c=1 => level 0 is 3.5 + 0.25 = 3.75 <= 3.75, and level 1 maximizes to 4.5 + 1.0 = 5.5 = 11/2!
    assert_eq!(
        out_abs.levels().first().unwrap().objective,
        Some(rat(15, 4))
    );
    assert_eq!(out_abs.levels().get(1).unwrap().objective, Some(rat(11, 2)));
}

#[test]
fn lexicographic_fractional_absolute_tolerance_across_senses_and_rescaled_decimals() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    // 1. Minimize + continuous variables + Decimal 0.25 tolerance.
    // min x + y s.t. x + y >= 2 (x, y >= 0 continuous), hold 0.25 => x + y <= 9/4.
    // L1: max y - x => optimal at x = 0, y = 9/4.
    let mut b_min = model::Builder::new();
    let x_min = b_min.add_continuous(0, 10).unwrap();
    let y_min = b_min.add_continuous(0, 10).unwrap();
    b_min.add_ge([(x_min, 1), (y_min, 1)], 2).unwrap();
    b_min
        .add_level(
            model::Sense::Minimize,
            [(x_min, 1), (y_min, 1)],
            0,
            model::HoldRule::absolute(dec("0.25")).unwrap(),
        )
        .unwrap();
    b_min
        .add_level(
            model::Sense::Maximize,
            [(y_min, 1), (x_min, -1)],
            0,
            model::HoldRule::exact(),
        )
        .unwrap();
    let mdl_min = b_min.build().unwrap();
    let out_min = mdl_min.solve(&options::Options::default()).unwrap();
    assert_eq!(out_min.status(), solve::Status::Optimal);
    assert_eq!(out_min.levels().first().unwrap().objective, Some(rat(9, 4)));
    assert_eq!(out_min.levels().get(1).unwrap().objective, Some(rat(9, 4)));
    let sol_min = out_min.solution().unwrap();
    assert_eq!(sol_min.value(x_min), Some(&exact::Rational::zero()));
    assert_eq!(sol_min.value(y_min), Some(&rat(9, 4)));
    assert_eq!(
        check::check_model(&mdl_min, sol_min, check::CheckMode::Integral).unwrap(),
        vec![rat(9, 4), rat(9, 4)]
    );

    // 2. Maximize + mixed binary/continuous + Rational 1/4 tolerance.
    // max 10*x + c (x binary, c in [0, 5] continuous), opt = 15, hold 1/4 => 10*x + c >= 59/4.
    // L1: min 10*x + c => optimal 59/4 at x = 1, c = 19/4.
    let mut b_max = model::Builder::new();
    let x_max = b_max.add_binary().unwrap();
    let c_max = b_max.add_continuous(0, 5).unwrap();
    b_max
        .add_level(
            model::Sense::Maximize,
            [(x_max, 10), (c_max, 1)],
            0,
            model::HoldRule::absolute(rat(1, 4)).unwrap(),
        )
        .unwrap();
    b_max
        .add_level(
            model::Sense::Minimize,
            [(x_max, 10), (c_max, 1)],
            0,
            model::HoldRule::exact(),
        )
        .unwrap();
    let mdl_max = b_max.build().unwrap();
    let out_max = mdl_max.solve(&options::Options::default()).unwrap();
    assert_eq!(out_max.status(), solve::Status::Optimal);
    assert_eq!(out_max.levels().first().unwrap().bound, Some(rat(15, 1)));
    assert_eq!(
        out_max.levels().first().unwrap().objective,
        Some(rat(59, 4))
    );
    assert_eq!(out_max.levels().get(1).unwrap().objective, Some(rat(59, 4)));
    let sol_max = out_max.solution().unwrap();
    assert_eq!(
        check::check_model(&mdl_max, sol_max, check::CheckMode::Integral).unwrap(),
        vec![rat(59, 4), rat(59, 4)]
    );

    // 3. Rescaled decimal Minimize + Decimal 0.25 tolerance.
    // a binary, c in [0, 2] continuous, a + c >= 1.5.
    // L0: min 2.5*a + 1.0*c + 0.25 => opt = 1.75 (a=0, c=1.5), hold 0.25 => L0 <= 2.0 (c <= 1.75).
    // L1: max 0.5*a + 2.0*c + 0.5 => at a=0, c=1.75 => L0 = 2.0, L1 = 4.0.
    let mut b_dec_min = model::Builder::new();
    let a = b_dec_min.add_binary().unwrap();
    let c = b_dec_min.add_continuous(0, 2).unwrap();
    b_dec_min
        .add_ge([(a, dec("1.0")), (c, dec("1.0"))], dec("1.5"))
        .unwrap();
    b_dec_min
        .add_level(
            model::Sense::Minimize,
            [(a, dec("2.5")), (c, dec("1.0"))],
            dec("0.25"),
            model::HoldRule::absolute(dec("0.25")).unwrap(),
        )
        .unwrap();
    b_dec_min
        .add_level(
            model::Sense::Maximize,
            [(a, dec("0.5")), (c, dec("2.0"))],
            dec("0.5"),
            model::HoldRule::exact(),
        )
        .unwrap();
    let mdl_dec_min = b_dec_min.build().unwrap();
    let out_dec_min = mdl_dec_min.solve(&options::Options::default()).unwrap();
    assert_eq!(out_dec_min.status(), solve::Status::Optimal);
    assert_eq!(
        out_dec_min.levels().first().unwrap().objective,
        Some(rat(2, 1))
    );
    assert_eq!(
        out_dec_min.levels().get(1).unwrap().objective,
        Some(rat(4, 1))
    );
    let sol_dec_min = out_dec_min.solution().unwrap();
    assert_eq!(
        check::check_model(&mdl_dec_min, sol_dec_min, check::CheckMode::Integral).unwrap(),
        vec![rat(2, 1), rat(4, 1)]
    );

    // 4. Rescaled decimal Maximize + Rational 1/4 tolerance on integer + continuous vars.
    // x integer in [0, 2], y continuous in [0, 2], x + y <= 2.5.
    // L0: max 2.5*x + 2.0*y + 0.25 => opt = 6.25 (25/4) at x=2, y=0.5; hold 1/4 => >= 6.0.
    // L1: min y => optimal at x=2, y=3/8 (L0 = 6.0, L1 = 3/8).
    let mut b_dec_max = model::Builder::new();
    let xi = b_dec_max.add_integer(0, 2).unwrap();
    let yc = b_dec_max.add_continuous(0, 2).unwrap();
    b_dec_max
        .add_le([(xi, dec("1.0")), (yc, dec("1.0"))], dec("2.5"))
        .unwrap();
    b_dec_max
        .add_level(
            model::Sense::Maximize,
            [(xi, dec("2.5")), (yc, dec("2.0"))],
            dec("0.25"),
            model::HoldRule::absolute(rat(1, 4)).unwrap(),
        )
        .unwrap();
    b_dec_max
        .add_level(
            model::Sense::Minimize,
            [(yc, dec("1.0"))],
            dec("0.0"),
            model::HoldRule::exact(),
        )
        .unwrap();
    let mdl_dec_max = b_dec_max.build().unwrap();
    let out_dec_max = mdl_dec_max.solve(&options::Options::default()).unwrap();
    assert_eq!(out_dec_max.status(), solve::Status::Optimal);
    assert_eq!(
        out_dec_max.levels().first().unwrap().bound,
        Some(rat(25, 4))
    );
    assert_eq!(
        out_dec_max.levels().first().unwrap().objective,
        Some(rat(6, 1))
    );
    assert_eq!(
        out_dec_max.levels().get(1).unwrap().objective,
        Some(rat(3, 8))
    );
    let sol_dec_max = out_dec_max.solution().unwrap();
    assert_eq!(sol_dec_max.int_value(xi), Some(2));
    assert_eq!(sol_dec_max.value(yc), Some(&rat(3, 8)));
    assert_eq!(
        check::check_model(&mdl_dec_max, sol_dec_max, check::CheckMode::Integral).unwrap(),
        vec![rat(6, 1), rat(3, 8)]
    );
}

#[test]
fn lexicographic_fractional_continuous_bounds_minimize_maximize_and_rescaled_holds() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    // Fractional continuous bounds across all shapes + binary switch + 3 lexicographic levels:
    //   z binary
    //   x in [0.5, 2.5]  (Decimal between, s_x = 2)
    //   y >= 1/3         (Rational at_least, s_y = 3)
    //   w <= 3/2         (Rational at_most, s_w = 2)
    //   f == 0.25        (Decimal fixed, s_f = 4)
    // Constraints:
    //   x + y + w <= 4
    //   y <= w + 0.5  (caps y <= 2)
    //   z == 1 => x >= 1.5
    //
    // Level 0 (Minimize, exact hold): 0.5*x + 1.5*y + 0.25*z + f
    //   To minimize: z = 0, x = 0.5, y = 1/3, f = 0.25 => L0* = 0.25 + 0.5 + 0 + 0.25 = 1.0.
    //   Wait: let's test AbsoluteTolerance(Decimal("0.25")) on Level 0!
    //   Then L0 <= 1.25 (5/4).
    //
    // Level 1 (Maximize, RelativeTolerance(1/10)): (2/3)*x + (1/2)*w
    //   With L0 = 0.5*x + 1.5*y + 0.25*z + 0.25 <= 1.25 => 0.5*x + 1.5*y + 0.25*z <= 1.0.
    //   Since y >= 1/3 => 1.5*y >= 0.5 => 0.5*x + 0.25*z <= 0.5 => at z=0, x <= 1.0!
    //   And w <= 3/2 (with x + y + w = 1 + 1/3 + 3/2 = 17/6 <= 4 and y = 1/3 <= 3/2 + 0.5).
    //   So L1* = (2/3)*1 + (1/2)*(3/2) = 2/3 + 3/4 = 17/12!
    //   With RelativeTolerance(1/10): L1 >= (9/10) * (17/12) = 153/120 = 51/40.
    //
    // Level 2 (Minimize, exact hold): w - x
    //   L1 = (2/3)*x + (1/2)*w >= 51/40, w <= 3/2, x <= 1.0, 0.5*x <= 0.5 => x <= 1.0.
    //   Wait: to minimize w - x: maximize x (= 1.0) and minimize w subject to (2/3)*1 + (1/2)*w >= 51/40:
    //   (1/2)*w >= 51/40 - 2/3 = (153 - 80)/120 = 73/120 => w >= 73/60 (which is <= 3/2 = 90/60!).
    //   So x = 1, y = 1/3, w = 73/60, z = 0, f = 1/4:
    //   L0 = 0.5*1 + 1.5*(1/3) + 0 + 0.25 = 0.5 + 0.5 + 0.25 = 5/4!
    //   L1 = 2/3 + (1/2)*(73/60) = 80/120 + 73/120 = 153/120 = 51/40!
    //   L2 = 73/60 - 1 = 13/60!
    let mut b = model::Builder::new();
    let z = b.add_binary().unwrap();
    let x = b.add_continuous(dec("0.5"), dec("2.5")).unwrap();
    let y = b
        .add_var(
            model::Bounds::at_least(rat(1, 3)).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let w = b
        .add_var(
            model::Bounds::at_most(rat(3, 2)).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let f = b
        .add_var(
            model::Bounds::fixed(dec("0.25")).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();

    b.add_le([(x, 1), (y, 1), (w, 1)], 4).unwrap();
    b.add_le([(y, dec("1.0")), (w, dec("-1.0"))], dec("0.5"))
        .unwrap();
    b.add_indicator(
        z,
        model::ActiveOn::One,
        [(x, dec("1.0"))],
        model::LinearRange::ge(dec("1.5")),
    )
    .unwrap();

    b.add_level(
        model::Sense::Minimize,
        [
            (x, dec("0.5")),
            (y, dec("1.5")),
            (z, dec("0.25")),
            (f, dec("1.0")),
        ],
        dec("0.0"),
        model::HoldRule::absolute(dec("0.25")).unwrap(),
    )
    .unwrap();
    b.add_level(
        model::Sense::Maximize,
        [(x, rat(2, 3)), (w, rat(1, 2))],
        exact::Rational::zero(),
        model::HoldRule::relative(options::tolerance_ratio!(1 / 10)),
    )
    .unwrap();
    b.add_level(
        model::Sense::Minimize,
        [(w, 1), (x, -1)],
        0,
        model::HoldRule::exact(),
    )
    .unwrap();

    struct Recorder(Vec<solve::ProgressEvent>);
    impl solve::Observer for Recorder {
        fn on_event(&mut self, event: &solve::ProgressEvent) {
            self.0.push(event.clone());
        }
    }

    let mdl = b.build().unwrap();
    let mut events = Recorder(Vec::new());
    let out = mdl
        .solve_with_observer(&options::Options::default(), &mut events)
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);

    assert_eq!(out.levels().first().unwrap().bound, Some(rat(1, 1)));
    assert_eq!(out.levels().first().unwrap().objective, Some(rat(5, 4)));
    assert_eq!(out.levels().get(1).unwrap().bound, Some(rat(17, 12)));
    assert_eq!(out.levels().get(1).unwrap().objective, Some(rat(51, 40)));
    assert_eq!(out.levels().get(2).unwrap().objective, Some(rat(13, 60)));

    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(z), Some(0));
    assert_eq!(sol.value(x), Some(&rat(1, 1)));
    assert_eq!(sol.value(y), Some(&rat(1, 3)));
    assert_eq!(sol.value(w), Some(&rat(73, 60)));
    assert_eq!(sol.value(f), Some(&rat(1, 4)));

    assert!(events.0.iter().any(|ev| matches!(
        ev,
        solve::ProgressEvent::Bound { level, bound, .. } if level.index() == 0 && *bound == rat(1, 1)
    )));

    let checked = check::check_model(&mdl, sol, check::CheckMode::Integral).unwrap();
    assert_eq!(checked, vec![rat(5, 4), rat(51, 40), rat(13, 60)]);
}
