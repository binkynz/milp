#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::str::FromStr as _;

#[cfg(feature = "vipr")]
use milp::certificate;
use milp::{check, exact, exec, lazy, model, options, solve};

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

#[test]
fn bit_packed_tie_10_choose_3_single_and_16_coordinates() {
    // Variant A: N = 10 binary vars, K = 3 (2 * sum x_i <= 7 forces fractional LP 3.5),
    // side constraint x_9 + x_8 <= 1, single bit-packed coordinate peaking at 1 << 43 on x_9.
    let mut b_single = model::Builder::new();
    let vars_single: Vec<model::Var> = (0..10).map(|_| b_single.add_binary().unwrap()).collect();
    b_single
        .add_le(vars_single.iter().map(|&v| (v, 2_i64)), 7)
        .unwrap();
    b_single
        .add_le(
            [
                (*vars_single.get(9).unwrap(), 1),
                (*vars_single.get(8).unwrap(), 1),
            ],
            1,
        )
        .unwrap();
    b_single
        .set_objective(
            model::Sense::Maximize,
            vars_single.iter().map(|&v| (v, 1_i64)),
        )
        .unwrap();
    let tie_terms_single: Vec<(model::Var, i64)> = vars_single
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, 1_i64 << (7 + 4 * i)))
        .collect();
    b_single
        .add_tie_coordinate(tie_terms_single, model::TieDirection::Maximize)
        .unwrap();
    let mdl_single = b_single.build().unwrap();
    let out_single = mdl_single.solve(&options::Options::default()).unwrap();
    assert_eq!(out_single.status(), solve::Status::Optimal);
    assert_eq!(out_single.objective(), Some(&exact::Rational::from(3)));
    let sol_single = out_single.solution().unwrap();
    let ones_single: Vec<usize> = vars_single
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (sol_single.int_value(v) == Some(1)).then_some(i))
        .collect();
    assert_eq!(ones_single, vec![6, 7, 9]);

    // Variant B: N = 10, K = 3 with 16 tie coordinates (including 1 << 43 bit-packed leading coords)
    // and N = 16, K = 3 single bit-packed 1 << 43 coordinate.
    let mut b_16_coords = model::Builder::new();
    let vars_16c: Vec<model::Var> = (0..10).map(|_| b_16_coords.add_binary().unwrap()).collect();
    b_16_coords
        .add_le(vars_16c.iter().map(|&v| (v, 2_i64)), 7)
        .unwrap();
    b_16_coords
        .add_le(
            [
                (*vars_16c.get(9).unwrap(), 1),
                (*vars_16c.get(8).unwrap(), 1),
            ],
            1,
        )
        .unwrap();
    b_16_coords
        .set_objective(model::Sense::Maximize, vars_16c.iter().map(|&v| (v, 1_i64)))
        .unwrap();
    b_16_coords
        .add_tie_coordinate(
            [
                (*vars_16c.get(9).unwrap(), 1_i64 << 43),
                (*vars_16c.get(8).unwrap(), 1_i64 << 10),
            ],
            model::TieDirection::Maximize,
        )
        .unwrap();
    for coord_idx in 1..16_usize {
        let var_idx = 9_usize.saturating_sub(coord_idx % 10);
        b_16_coords
            .add_tie_coordinate(
                [(*vars_16c.get(var_idx).unwrap(), 1)],
                model::TieDirection::Maximize,
            )
            .unwrap();
    }
    let out_16c = b_16_coords
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out_16c.status(), solve::Status::Optimal);
    assert_eq!(out_16c.objective(), Some(&exact::Rational::from(3)));
    let sol_16c = out_16c.solution().unwrap();
    let ones_16c: Vec<usize> = vars_16c
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (sol_16c.int_value(v) == Some(1)).then_some(i))
        .collect();
    assert_eq!(ones_16c, vec![6, 7, 9]);

    let mut b_n16 = model::Builder::new();
    let vars_n16: Vec<model::Var> = (0..16).map(|_| b_n16.add_binary().unwrap()).collect();
    b_n16
        .add_le(vars_n16.iter().map(|&v| (v, 2_i64)), 7)
        .unwrap();
    b_n16
        .add_le(
            [
                (*vars_n16.get(15).unwrap(), 1),
                (*vars_n16.get(14).unwrap(), 1),
            ],
            1,
        )
        .unwrap();
    b_n16
        .set_objective(model::Sense::Maximize, vars_n16.iter().map(|&v| (v, 1_i64)))
        .unwrap();
    let tie_n16: Vec<(model::Var, i64)> = vars_n16
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, 1_i64 << (13 + 2 * i)))
        .collect();
    b_n16
        .add_tie_coordinate(tie_n16, model::TieDirection::Maximize)
        .unwrap();
    let out_n16 = b_n16
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out_n16.status(), solve::Status::Optimal);
    let sol_n16 = out_n16.solution().unwrap();
    let ones_n16: Vec<usize> = vars_n16
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (sol_n16.int_value(v) == Some(1)).then_some(i))
        .collect();
    assert_eq!(ones_n16, vec![12, 13, 15]);
}

#[test]
fn bit_packed_tie_15_choose_3_solves_within_50000_work_units() {
    let mut b = model::Builder::new();
    let vars: Vec<model::Var> = (0..15).map(|_| b.add_binary().unwrap()).collect();
    b.add_le(vars.iter().map(|&v| (v, 2_i64)), 7).unwrap();
    b.add_le(
        [(*vars.get(14).unwrap(), 1), (*vars.get(13).unwrap(), 1)],
        1,
    )
    .unwrap();
    b.set_objective(model::Sense::Maximize, vars.iter().map(|&v| (v, 1_i64)))
        .unwrap();
    let tie_terms: Vec<(model::Var, i64)> = vars
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, 1_i64 << (1 + 3 * i)))
        .collect();
    b.add_tie_coordinate(tie_terms, model::TieDirection::Maximize)
        .unwrap();

    let mdl = b.build().unwrap();
    let opts = options::Options::default()
        .with_budget(options::Budget::Units(options::work_units!(50_000)));
    let out = mdl.solve(&opts).unwrap();

    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.stop_reason(), solve::StopReason::Completed);
    assert_eq!(out.objective(), Some(&exact::Rational::from(3)));
    assert!(
        out.stats().work.work_units <= 50_000,
        "expected <= 50_000 work units, got {}",
        out.stats().work.work_units
    );
    let sol = out.solution().unwrap();
    let ones: Vec<usize> = vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (sol.int_value(v) == Some(1)).then_some(i))
        .collect();
    assert_eq!(ones, vec![11, 12, 14]);
}

#[test]
fn tie_non_superincreasing_carries_100_60_50_beats_greedy_split() {
    // 2*x0 + x1 + x2 <= 2 admits both (1, 0, 0) [tie = 100] and (0, 1, 1) [tie = 110].
    // Non-superincreasing weights [100, 60, 50] must NOT split [100] from [60, 50].
    for scale in [1_i64, 1_i64 << 20] {
        let mut b = model::Builder::new();
        let x0 = b.add_binary().unwrap();
        let x1 = b.add_binary().unwrap();
        let x2 = b.add_binary().unwrap();
        b.add_le([(x0, 2), (x1, 1), (x2, 1)], 2).unwrap();
        b.set_objective(model::Sense::Maximize, [(x0, 2), (x1, 1), (x2, 1)])
            .unwrap();
        b.add_tie_coordinate(
            [(x0, 100 * scale), (x1, 60 * scale), (x2, 50 * scale)],
            model::TieDirection::Maximize,
        )
        .unwrap();

        let out = b
            .build()
            .unwrap()
            .solve(&options::Options::default())
            .unwrap();
        assert_eq!(out.status(), solve::Status::Optimal);
        assert_eq!(out.objective(), Some(&exact::Rational::from(2)));
        let sol = out.solution().unwrap();
        assert_eq!(sol.int_value(x0), Some(0));
        assert_eq!(sol.int_value(x1), Some(1));
        assert_eq!(sol.int_value(x2), Some(1));
    }
}

#[test]
fn tie_unique_optimum_fast_collapses_within_one_node() {
    let mut b = model::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    b.add_ge([(x0, 1), (x1, 1), (x2, 1)], 1).unwrap();
    b.add_le([(x0, 1), (x1, 1)], 1).unwrap();
    b.set_objective(model::Sense::Minimize, [(x0, 1), (x1, 2), (x2, 3)])
        .unwrap();
    b.add_tie_coordinate(
        [(x0, 1), (x1, 1_i64 << 21), (x2, 1_i64 << 43)],
        model::TieDirection::Maximize,
    )
    .unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(1)));
    assert!(
        out.stats().tree.nodes <= 1,
        "expected unique-optimum fast collapse with nodes <= 1, got {}",
        out.stats().tree.nodes
    );
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(x0), Some(1));
    assert_eq!(sol.int_value(x1), Some(0));
    assert_eq!(sol.int_value(x2), Some(0));

    // Also verify optimal-face propagation collapses fixed equalities across coordinates at root.
    let mut b_eq = model::Builder::new();
    let y0 = b_eq.add_binary().unwrap();
    let y1 = b_eq.add_binary().unwrap();
    b_eq.add_eq([(y0, 1), (y1, 1)], 1).unwrap();
    b_eq.set_objective(model::Sense::Minimize, [(y0, 1)])
        .unwrap();
    b_eq.add_tie_coordinate([(y0, 1_i64 << 43), (y1, 1)], model::TieDirection::Maximize)
        .unwrap();
    b_eq.add_tie_break(y1, model::TieDirection::Minimize)
        .unwrap();
    let out_eq = b_eq
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out_eq.status(), solve::Status::Optimal);
    assert!(
        out_eq.stats().tree.nodes <= 1,
        "expected equality propagation fast collapse with nodes <= 1, got {}",
        out_eq.stats().tree.nodes
    );
    let sol_eq = out_eq.solution().unwrap();
    assert_eq!(sol_eq.int_value(y0), Some(0));
    assert_eq!(sol_eq.int_value(y1), Some(1));
}

#[test]
fn multilevel_relative_tolerance_flat_last_level_and_tie_break() {
    let mut b = model::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    b.add_eq([(x0, 1), (x1, 1), (x2, 1)], 2).unwrap();

    // L0 opt = 20 (x0=1, x1=1, x2=0); RelativeTolerance(1/10) holds <= 22, admitting x2=1.
    let l0 = b
        .add_level(
            model::Sense::Minimize,
            [(x0, 10), (x1, 10), (x2, 12)],
            0,
            model::HoldRule::relative(options::tolerance_ratio!(1 / 10)),
        )
        .unwrap();
    // L1 is completely flat constant = 5.
    let l1 = b
        .add_level(
            model::Sense::Minimize,
            std::iter::empty::<(model::Var, i64)>(),
            5,
            model::HoldRule::exact(),
        )
        .unwrap();
    b.add_tie_coordinate(
        [(x2, 1_i64 << 30), (x1, 1_i64 << 10), (x0, 1)],
        model::TieDirection::Maximize,
    )
    .unwrap();

    let mdl = b.build().unwrap();
    let out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.levels().len(), 2);
    assert_eq!(out.levels().first().unwrap().level, l0);
    assert_eq!(
        out.levels().first().unwrap().hold_kind,
        solve::HoldKind::Relative
    );
    assert_eq!(
        out.levels().first().unwrap().objective,
        Some(exact::Rational::from(22))
    );
    assert_eq!(out.levels().get(1).unwrap().level, l1);
    assert_eq!(out.levels().get(1).unwrap().status, solve::Status::Optimal);
    assert_eq!(
        out.levels().get(1).unwrap().hold_kind,
        solve::HoldKind::None
    );
    assert_eq!(
        out.levels().get(1).unwrap().objective,
        Some(exact::Rational::from(5))
    );

    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(x0), Some(0));
    assert_eq!(sol.int_value(x1), Some(1));
    assert_eq!(sol.int_value(x2), Some(1));
    assert_eq!(
        check::check_model(&mdl, sol, check::CheckMode::Integral).unwrap(),
        vec![exact::Rational::from(22), exact::Rational::from(5)]
    );
}

#[test]
fn work_limit_expiry_during_tie_breaking_reports_feasible_with_optimal_levels() {
    // Easy declared level on (x0, x1) followed by a branching tie-breaking knapsack over 20 vars.
    let mut b = model::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    b.add_ge([(x0, 1), (x1, 1)], 1).unwrap();
    let z: Vec<model::Var> = (0..20).map(|_| b.add_binary().unwrap()).collect();
    let weights = [
        11_i64, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
    ];
    let values = [
        17_i64, 20, 26, 29, 35, 44, 47, 56, 62, 65, 71, 80, 89, 92, 101, 107, 110, 119, 125, 134,
    ];
    b.add_le(z.iter().copied().zip(weights), 311).unwrap();
    let l0 = b
        .add_level(
            model::Sense::Minimize,
            [(x0, 1), (x1, 1)],
            0,
            model::HoldRule::exact(),
        )
        .unwrap();
    b.add_tie_coordinate(z.iter().copied().zip(values), model::TieDirection::Maximize)
        .unwrap();
    let mdl = b.build().unwrap();

    let full_opts = options::Options::default()
        .with_heuristics(options::Heuristics::Off)
        .with_cuts(options::Cuts::Off);
    let full_out = mdl.solve(&full_opts).unwrap();
    assert_eq!(full_out.status(), solve::Status::Optimal);
    let declared_work = full_out.levels().first().unwrap().stats.work.work_units;
    assert!(
        full_out.stats().work.work_units > declared_work + 50,
        "tie-breaking work ({}) must exceed declared level work ({declared_work})",
        full_out.stats().work.work_units
    );

    let tight_budget = options::WorkUnits::new(declared_work.saturating_add(5)).unwrap();
    let tight_opts = full_opts.with_budget(options::Budget::Units(tight_budget));
    let tight_out = mdl.solve(&tight_opts).unwrap();

    assert_eq!(tight_out.status(), solve::Status::Feasible);
    assert_eq!(tight_out.stop_reason(), solve::StopReason::WorkLimit);
    assert_eq!(tight_out.levels().len(), 1);
    assert_eq!(tight_out.levels().first().unwrap().level, l0);
    assert_eq!(
        tight_out.levels().first().unwrap().status,
        solve::Status::Optimal
    );
    assert_eq!(
        tight_out.levels().first().unwrap().hold_kind,
        solve::HoldKind::None
    );
    let sol = tight_out.solution().unwrap();
    assert_eq!(
        check::check_model(&mdl, sol, check::CheckMode::Integral).unwrap(),
        vec![exact::Rational::from(1)]
    );
}

#[test]
fn certified_solve_with_tie_breaking_verifies_vipr() {
    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB));

    // Single-level model with non-trivial tie-break.
    let mut b_single = model::Builder::new();
    let x0 = b_single
        .add_named_var("x0", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let x1 = b_single
        .add_named_var("x1", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let x2 = b_single
        .add_named_var("x2", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    b_single.add_le([(x0, 2), (x1, 2), (x2, 2)], 5).unwrap();
    b_single
        .set_objective(model::Sense::Maximize, [(x0, 1), (x1, 1), (x2, 1)])
        .unwrap();
    b_single
        .add_tie_coordinate([(x2, 1_i64 << 25), (x1, 1)], model::TieDirection::Maximize)
        .unwrap();
    let mdl_single = b_single.build().unwrap();
    let out_single = mdl_single.solve_certified(&cert_opts).unwrap();
    assert_eq!(out_single.status(), solve::Status::Optimal);
    assert_eq!(out_single.objective(), Some(&exact::Rational::from(2)));
    let sol_single = out_single.solution().unwrap();
    assert_eq!(sol_single.int_value(x0), Some(0));
    assert_eq!(sol_single.int_value(x1), Some(1));
    assert_eq!(sol_single.int_value(x2), Some(1));

    let cert_single = out_single.certificate().unwrap();
    #[cfg(not(feature = "vipr"))]
    assert!(!cert_single.is_certified());
    #[cfg(feature = "vipr")]
    {
        assert!(cert_single.is_certified());
        let path = std::env::temp_dir().join("milp-test-certified-tie-single.vipr");
        cert_single.write_vipr(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        certificate::verify_vipr(&text).unwrap();
    }

    // Multi-level model with tie-break.
    let mut b_multi = model::Builder::new();
    let a0 = b_multi
        .add_named_var("a0", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let a1 = b_multi
        .add_named_var("a1", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let a2 = b_multi
        .add_named_var("a2", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let a3 = b_multi
        .add_named_var("a3", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    b_multi.add_ge([(a0, 1), (a1, 1)], 1).unwrap();
    b_multi.add_ge([(a2, 1), (a3, 1)], 1).unwrap();
    let l0 = b_multi
        .add_level(
            model::Sense::Minimize,
            [(a0, 1), (a1, 1)],
            0,
            model::HoldRule::exact(),
        )
        .unwrap();
    let l1 = b_multi
        .add_level(
            model::Sense::Minimize,
            [(a2, 1), (a3, 1)],
            0,
            model::HoldRule::exact(),
        )
        .unwrap();
    b_multi
        .add_tie_coordinate([(a1, 1), (a3, 2)], model::TieDirection::Maximize)
        .unwrap();
    let mdl_multi = b_multi.build().unwrap();
    let out_multi = mdl_multi.solve_certified(&cert_opts).unwrap();
    assert_eq!(out_multi.status(), solve::Status::Optimal);
    let sol_multi = out_multi.solution().unwrap();
    assert_eq!(sol_multi.int_value(a0), Some(0));
    assert_eq!(sol_multi.int_value(a1), Some(1));
    assert_eq!(sol_multi.int_value(a2), Some(0));
    assert_eq!(sol_multi.int_value(a3), Some(1));

    let cert_multi = out_multi.certificate().unwrap();
    #[cfg(not(feature = "vipr"))]
    assert!(!cert_multi.is_certified());
    #[cfg(feature = "vipr")]
    {
        assert!(cert_multi.is_certified());
        assert_eq!(
            cert_multi.level_status(l0),
            certificate::LevelCertification::Certified
        );
        assert_eq!(
            cert_multi.level_status(l1),
            certificate::LevelCertification::Certified
        );
        let dir = std::env::temp_dir().join("milp-test-certified-tie-multi");
        let _ = std::fs::remove_dir_all(&dir);
        cert_multi.write_dir(&dir).unwrap();
        let lvl0_text = std::fs::read_to_string(dir.join("level-0.vipr")).unwrap();
        let lvl1_text = std::fs::read_to_string(dir.join("level-1.vipr")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        certificate::verify_vipr(&lvl0_text).unwrap();
        certificate::verify_vipr(&lvl1_text).unwrap();
    }
    let _ = (l0, l1);
}

#[test]
fn parallel_determinism_workers_1_vs_4_with_tie_breaking() {
    let mut b = model::Builder::new();
    let vars: Vec<model::Var> = (0..12).map(|_| b.add_binary().unwrap()).collect();
    b.add_le(vars.iter().map(|&v| (v, 2_i64)), 7).unwrap();
    b.add_le(
        [(*vars.get(11).unwrap(), 1), (*vars.get(10).unwrap(), 1)],
        1,
    )
    .unwrap();
    b.add_le([(*vars.get(9).unwrap(), 1), (*vars.get(8).unwrap(), 1)], 1)
        .unwrap();
    b.set_objective(model::Sense::Maximize, vars.iter().map(|&v| (v, 1_i64)))
        .unwrap();
    let tie_terms: Vec<(model::Var, i64)> = vars
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, 1_i64 << (10 + 3 * i)))
        .collect();
    b.add_tie_coordinate(tie_terms, model::TieDirection::Maximize)
        .unwrap();
    b.add_tie_coordinate(
        [(*vars.get(6).unwrap(), 1), (*vars.get(5).unwrap(), 2)],
        model::TieDirection::Maximize,
    )
    .unwrap();
    let mdl = b.build().unwrap();

    let w1_opts = options::Options::default().with_execution(exec::Execution::Dedicated(
        exec::WorkerCount::new(1).unwrap(),
    ));
    let w4_opts = options::Options::default().with_execution(exec::Execution::Dedicated(
        exec::WorkerCount::new(4).unwrap(),
    ));

    let out_w1 = mdl.solve(&w1_opts).unwrap();
    let out_w4_a = mdl.solve(&w4_opts).unwrap();
    let out_w4_b = mdl.solve(&w4_opts).unwrap();

    assert_eq!(out_w1.status(), solve::Status::Optimal);
    assert_eq!(out_w4_a.status(), solve::Status::Optimal);
    assert_eq!(out_w1.stop_reason(), out_w4_a.stop_reason());
    assert_eq!(out_w1.objective(), out_w4_a.objective());
    assert_eq!(out_w1.bound(), out_w4_a.bound());
    assert_eq!(
        out_w1.solution().unwrap().as_slice(),
        out_w4_a.solution().unwrap().as_slice()
    );
    assert_eq!(
        out_w4_a.solution().unwrap().as_slice(),
        out_w4_b.solution().unwrap().as_slice()
    );
    assert_eq!(out_w4_a.stats(), out_w4_b.stats());

    let ones: Vec<usize> = vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (out_w4_a.solution().unwrap().int_value(v) == Some(1)).then_some(i))
        .collect();
    assert_eq!(ones, vec![7, 9, 11]);
}

#[test]
fn root_prop_reduced_cost_anchor_presolve_disabled_with_tie_break() {
    // Bug 1 regression: with Presolve::Disabled, root activity propagation derives x >= 2 from
    // 2*x >= 3, tightening node_lp before root LP. If SafeReducedCostTable anchors x at 0
    // instead of node_lp's tightened lower bound 2, exact_zero_gap_fixings emits x <= 0 which
    // contradicts 2*x >= 3 and turns Optimal into Feasible.
    let mut b = model::Builder::new();
    let x = b.add_integer(0, 10).unwrap();
    let y0 = b.add_binary().unwrap();
    let y1 = b.add_binary().unwrap();
    b.add_ge([(x, 2)], 3).unwrap();
    b.add_eq([(y0, 1), (y1, 1)], 1).unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
    b.add_tie_break(y0, model::TieDirection::Maximize).unwrap();
    let mdl = b.build().unwrap();

    let opts = options::Options::default().with_presolve(options::Presolve::Disabled);
    let out = mdl.solve(&opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(2)));
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(x), Some(2));
    assert_eq!(sol.int_value(y0), Some(1));
    assert_eq!(sol.int_value(y1), Some(0));

    // Also exercise non-zero-gap B&B reduced-cost derive_fixings when root prop tightens x >= 3
    // from 2*x >= 5 on Presolve::Disabled: optimal is (x=3, z=1) with obj=13 < (5, 0) obj=15.
    let mut b2 = model::Builder::new();
    let x2 = b2.add_integer(0, 10).unwrap();
    let z2 = b2.add_binary().unwrap();
    b2.add_ge([(x2, 2)], 5).unwrap();
    b2.add_ge([(x2, 1), (z2, 3)], 5).unwrap();
    b2.set_objective(model::Sense::Minimize, [(x2, 3), (z2, 4)])
        .unwrap();
    b2.add_tie_break(z2, model::TieDirection::Maximize).unwrap();
    let out2 = b2.build().unwrap().solve(&opts).unwrap();
    assert_eq!(out2.status(), solve::Status::Optimal);
    assert_eq!(out2.objective(), Some(&exact::Rational::from(13)));
    let sol2 = out2.solution().unwrap();
    assert_eq!(sol2.int_value(x2), Some(3));
    assert_eq!(sol2.int_value(z2), Some(1));
}

#[test]
fn wide_integer_box_tie_break_solves_end_to_end() {
    // Bug 2 end-to-end regression: x0 in [0, 2^53], x1/x2 in {0, 1} with tie weights
    // (2^40, 2^39, 1). Merging [x0, x1] exceeds Bounds::LIMIT (2^53); splitting x0 alone solves
    // to Optimal.
    let mut b = model::Builder::new();
    let max_b = 1_i64 << 53;
    let x0 = b.add_integer(0, max_b).unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    let y0 = b.add_binary().unwrap();

    b.add_le([(x0, 1), (y0, 1)], max_b).unwrap();
    b.add_ge([(y0, 1)], 1).unwrap();
    b.add_eq([(x1, 1), (x2, 1)], 1).unwrap();
    b.set_objective(model::Sense::Minimize, [(y0, 1)]).unwrap();
    b.add_tie_coordinate(
        [(x0, 1_i64 << 40), (x1, 1_i64 << 39), (x2, 1)],
        model::TieDirection::Maximize,
    )
    .unwrap();

    let opts = options::Options::default().with_presolve(options::Presolve::Disabled);
    let out = b.build().unwrap().solve(&opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(x0), Some(i128::from(max_b - 1)));
    assert_eq!(sol.int_value(x1), Some(1));
    assert_eq!(sol.int_value(x2), Some(0));
    assert_eq!(sol.int_value(y0), Some(1));
}

#[test]
fn tie_break_presolve_lazy_continuous_relative_tol_and_i64_min() {
    struct CapX0 {
        x0: model::Var,
        z: model::Var,
        support: [model::Var; 2],
    }
    impl lazy::LazyFamily for CapX0 {
        fn support(&self) -> &[model::Var] {
            &self.support
        }
        fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
            if point.int_value(self.x0) == Some(1) && point.int_value(self.z) == Some(1) {
                lazy::LazyVerdict::Reject(vec![lazy::LazyCut::le([(self.x0, 1), (self.z, 1)], 1)])
            } else {
                lazy::LazyVerdict::Accept
            }
        }
    }

    // Exercise a continuous variable, non-identity presolve (extra fixed column + substitution),
    // earlier RelativeTolerance level, LazyFamily, fixed tie column, and extreme COEFFICIENT_LIMIT
    // (2^46) tie coordinates.
    let mut b = model::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let z = b.add_binary().unwrap();
    let fixed_aux = b.add_integer(3, 3).unwrap();
    let cont = b
        .add_var(
            model::Bounds::new(Some(0), Some(10)).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();

    b.add_ge([(cont, 2), (x0, 2)], 3).unwrap();
    b.add_eq([(x0, 1), (x1, 1)], 1).unwrap();
    b.add_eq([(z, 1)], 1).unwrap();
    b.add_le([(fixed_aux, 1)], 3).unwrap();

    // L0 = 2*cont + 2*x0 + b0 has min 3; RelativeTolerance(1/3) holds <= 4 so L1 maximizes b0=1.
    let b0 = b.add_binary().unwrap();
    let _l0 = b
        .add_level(
            model::Sense::Minimize,
            [(cont, 2), (x0, 2), (b0, 1)],
            0,
            model::HoldRule::RelativeTolerance(options::tolerance_ratio!(1 / 3)),
        )
        .unwrap();
    let _l1 = b
        .add_level(model::Sense::Maximize, [(b0, 1)], 0, model::HoldRule::Exact)
        .unwrap();
    b.add_lazy_family(CapX0 {
        x0,
        z,
        support: [x0, z],
    })
    .unwrap();
    // Extreme COEFFICIENT_LIMIT (2^46) weights together with fixed_aux and x1.
    let coeff_lim = 1_i64 << 46;
    b.add_tie_coordinate([(x0, -coeff_lim)], model::TieDirection::Minimize)
        .unwrap();
    b.add_tie_coordinate(
        [(x0, -coeff_lim), (fixed_aux, 7), (x1, 1)],
        model::TieDirection::Maximize,
    )
    .unwrap();

    let mdl = b.build().unwrap();
    let out_nopre = mdl
        .solve(&options::Options::default().with_presolve(options::Presolve::Disabled))
        .unwrap();
    let out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(out_nopre.status(), solve::Status::Optimal);
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(
        out_nopre.solution().unwrap().as_slice(),
        out.solution().unwrap().as_slice()
    );
    let sol = out.solution().unwrap();
    // CapX0 rejects x0=1 since z=1, so x0=0, x1=1, z=1, b0=1, cont=3/2.
    assert_eq!(sol.int_value(x0), Some(0));
    assert_eq!(sol.int_value(x1), Some(1));
    assert_eq!(sol.int_value(b0), Some(1));
    assert_eq!(
        sol.value(cont),
        Some(&exact::Rational::from_str("3/2").unwrap())
    );
}

#[test]
fn certified_preserves_vipr_validity_with_root_prop_and_tie() {
    let mut b = model::Builder::new();
    let x = b.add_integer(0, 5).unwrap();
    let y0 = b.add_binary().unwrap();
    let y1 = b.add_binary().unwrap();
    let cont = b
        .add_var(
            model::Bounds::new(Some(0), Some(4)).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    b.add_ge([(x, 2)], 3).unwrap();
    b.add_ge([(cont, 2)], 1).unwrap();
    b.add_eq([(y0, 1), (y1, 1)], 1).unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 1), (cont, 2)])
        .unwrap();
    b.add_tie_break(y0, model::TieDirection::Maximize).unwrap();
    let mdl = b.build().unwrap();

    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(32 MiB));
    let out = mdl.solve_certified(&cert_opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(3)));
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(x), Some(2));
    assert_eq!(sol.int_value(y0), Some(1));
    assert_eq!(sol.int_value(y1), Some(0));
    assert_eq!(
        sol.value(cont),
        Some(&exact::Rational::from_str("1/2").unwrap())
    );

    let cert = out.certificate().unwrap();
    #[cfg(not(feature = "vipr"))]
    assert!(!cert.is_certified());
    #[cfg(feature = "vipr")]
    {
        assert!(cert.is_certified());
        let dir = std::env::temp_dir().join("milp-test-certified-root-prop-tie");
        let _ = std::fs::remove_dir_all(&dir);
        cert.write_dir(&dir).unwrap();
        let lvl0_text = std::fs::read_to_string(dir.join("level-0.vipr")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        certificate::verify_vipr(&lvl0_text).unwrap();
    }
}

#[test]
fn cancelled_component_reassembly_preserves_feasible_solution() {
    // Two disjoint component blocks: Level 0 has unique optimum `x0 = 1, y0 = 1` forcing face
    // fixings (`parent_fixed`) and component splitting before Level 1 runs; cancelling during
    // Level 1 must still reassemble and return `Some(solution)` for any `Status::Feasible` result.
    let mut b = model::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let y0 = b.add_binary().unwrap();
    let y1 = b.add_binary().unwrap();
    let z = b.add_integer(0, 10).unwrap();

    b.add_eq([(x0, 1), (x1, 1)], 1).unwrap();
    b.add_eq([(y0, 1), (y1, 1)], 1).unwrap();
    b.add_le([(z, 1), (x1, -5)], 5).unwrap();

    b.add_level(
        model::Sense::Minimize,
        [(x0, 1), (y0, 1)],
        0,
        model::HoldRule::Exact,
    )
    .unwrap();
    b.add_level(
        model::Sense::Minimize,
        [(z, 1), (x1, 2), (y1, 3)],
        0,
        model::HoldRule::Exact,
    )
    .unwrap();

    struct CancelAfterLevel0(exec::CancelToken);
    impl solve::Observer for CancelAfterLevel0 {
        fn on_event(&mut self, event: &solve::ProgressEvent) {
            if matches!(
                event,
                solve::ProgressEvent::LevelFinished { level, .. } if level.index() == 0
            ) {
                self.0.cancel();
            }
        }
    }

    let mdl = b.build().unwrap();
    let cancel = exec::CancelToken::new();
    let mut opts = options::Options::default();
    opts.runtime.cancel = Some(cancel.clone());
    let mut obs = CancelAfterLevel0(cancel);
    let out = mdl.solve_with_observer(&opts, &mut obs).unwrap();

    assert_eq!(out.stop_reason(), solve::StopReason::Cancelled);
    assert!(
        matches!(
            out.status(),
            solve::Status::Feasible | solve::Status::Optimal
        ),
        "expected Feasible or Optimal after completing Level 0, got {:?}",
        out.status()
    );
    let sol = out
        .solution()
        .expect("Status::Feasible/Optimal must always carry Some(solution)");
    assert_eq!(
        check::check_model(&mdl, sol, check::CheckMode::Integral)
            .unwrap()
            .first()
            .cloned(),
        Some(exact::Rational::from(0))
    );
}

#[test]
fn public_indicator_active_on_zero_disjunctive_covering_solves_level0_fast() {
    // Public API path (`add_indicator(v, ActiveOn::Zero, ...)`) lowers to big-M linear form.
    // Level 0 (`Minimize v`) must refute `v = 0` in presolve and optimize Levels 1..2 directly.
    let mut b = model::Builder::new();
    let v = b.add_binary().unwrap();
    let u: Vec<model::Var> = (0..6).map(|_| b.add_binary().unwrap()).collect();
    let rows_groups: [&[usize]; 6] = [
        &[0, 2, 4],
        &[0, 3, 5],
        &[1, 2, 4, 5],
        &[0, 3, 5],
        &[0, 1, 4],
        &[1, 2, 3],
    ];

    b.add_indicator(
        v,
        model::ActiveOn::Zero,
        u.iter().map(|&ug| (ug, 1_i64)),
        model::LinearRange::le(1),
    )
    .unwrap();
    b.add_le(u.iter().map(|&ug| (ug, 1_i64)), 2).unwrap();

    let t_max = b.add_integer(0, 100).unwrap();
    let mut cost_terms: Vec<(model::Var, i64)> = Vec::new();
    let mut dur_by_group: Vec<Vec<(model::Var, i64)>> = vec![Vec::new(); 6];
    for (p, &groups) in rows_groups.iter().enumerate() {
        let mut cover_terms = Vec::with_capacity(groups.len());
        for &g in groups {
            let x = b.add_binary().unwrap();
            let ug = *u.get(g).unwrap();
            b.add_le([(x, 1), (ug, -1)], 0).unwrap();
            cover_terms.push((x, 1));
            cost_terms.push((x, i64::try_from((p + 1) * (g + 1) + 5).unwrap()));
            dur_by_group
                .get_mut(g)
                .unwrap()
                .push((x, i64::try_from(p + g + 2).unwrap()));
        }
        b.add_eq(cover_terms, 1).unwrap();
    }
    for g_terms in dur_by_group {
        let mut epi = g_terms;
        epi.push((t_max, -1));
        b.add_le(epi, 0).unwrap();
    }

    b.add_level(model::Sense::Minimize, [(v, 1)], 0, model::HoldRule::Exact)
        .unwrap();
    b.add_level(
        model::Sense::Minimize,
        cost_terms,
        0,
        model::HoldRule::Exact,
    )
    .unwrap();
    b.add_level(
        model::Sense::Minimize,
        [(t_max, 1)],
        0,
        model::HoldRule::Exact,
    )
    .unwrap();

    let mdl = b.build().unwrap();
    let opts = options::Options::default()
        .with_budget(options::Budget::Units(options::work_units!(250_000)));
    let out = mdl.solve(&opts).unwrap();

    assert_eq!(out.status(), solve::Status::Optimal);
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(v), Some(1));
    assert_eq!(out.levels().len(), 3);
    assert!(
        out.levels()
            .iter()
            .all(|lvl| lvl.status == solve::Status::Optimal)
    );
}
