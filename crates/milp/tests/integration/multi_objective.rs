//! Integration tests for lexicographic multi-objective optimization, [`milp::model::HoldRule`],
//! [`milp::options::UnsettledPolicy`], [`milp::model::TieDirection`], and per-level overrides.

use std::collections::BTreeSet;
use std::num::NonZeroU64;

use milp::{check, exact, model, options, outcome};

use crate::support;

#[test]
fn lex_levels_hold_rules_exact_absolute_and_relative_produce_distinct_optima() {
    // Primary level: minimize x in {2, 3, 4, 5, 6} -> optimal x = 2.
    // Secondary level: maximize x (rewarded under tolerance around primary optimum!).
    let make_model = |rule: model::HoldRule| {
        let mut m = model::Model::new();
        let x = m.int_var(2..=6).unwrap();
        let y = m.bin_var().unwrap();
        m.constrain((x + y).ge(2)).unwrap();
        let l0 = m.minimize_held(x, rule).unwrap();
        let l1 = m
            .add_level(model::Sense::Maximize, x + 2 * y, model::HoldRule::Exact)
            .unwrap();
        (m.build().unwrap(), x, y, l0, l1)
    };

    // 1. Exact hold: x must stay == 2 => y=1 => secondary obj = 2 + 2 = 4.
    let (b_exact, x_e, y_e, l0_e, l1_e) = make_model(model::HoldRule::Exact);
    let o_exact = b_exact.solve(&options::Options::default()).unwrap();
    check::check_outcome(&b_exact, &o_exact).unwrap();
    support::assert_outcome_valid("lex_exact", &b_exact, &o_exact);
    let outcome::Outcome::Optimal(opt_e) = o_exact else {
        panic!("expected Optimal, got {o_exact:?}");
    };
    assert_eq!(
        opt_e.objectives(),
        &[exact::Rational::from(2), exact::Rational::from(4)]
    );
    assert_eq!(opt_e.get(x_e).unwrap(), &exact::Rational::from(2));
    assert_eq!(opt_e.get(y_e).unwrap(), &exact::Rational::ONE);
    assert_eq!(opt_e.levels().first().unwrap().level, l0_e);
    assert_eq!(opt_e.levels().get(1).unwrap().level, l1_e);
    assert_eq!(
        opt_e.levels().first().unwrap().hold,
        outcome::LevelHold::Enforced(exact::Rational::from(2))
    );

    // 2. Absolute hold (+3): x <= 2 + 3 = 5 => secondary max x + 2*y = 5 + 2 = 7.
    let abs_tol = options::AbsoluteTolerance::new(exact::Rational::from(3)).unwrap();
    let (b_abs, x_a, y_a, _, _) = make_model(model::HoldRule::Absolute(abs_tol));
    let o_abs = b_abs.solve(&options::Options::default()).unwrap();
    support::assert_outcome_valid("lex_abs", &b_abs, &o_abs);
    let outcome::Outcome::Optimal(opt_a) = o_abs else {
        panic!("expected Optimal, got {o_abs:?}");
    };
    assert_eq!(
        opt_a.objectives(),
        &[exact::Rational::from(5), exact::Rational::from(7)]
    );
    assert_eq!(opt_a.get(x_a).unwrap(), &exact::Rational::from(5));
    assert_eq!(opt_a.get(y_a).unwrap(), &exact::Rational::ONE);
    assert_eq!(
        opt_a.levels().first().unwrap().hold,
        outcome::LevelHold::Enforced(exact::Rational::from(5))
    );

    // 3. Relative hold (50% of optimal 2 = 1): x <= 2 * (1 + 1/2) = 3 => secondary = 3 + 2 = 5.
    let rel_tol = milp::tolerance_ratio!(1 / 2);
    let (b_rel, x_r, _, _, _) = make_model(model::HoldRule::Relative(rel_tol));
    let o_rel = b_rel.solve(&options::Options::default()).unwrap();
    support::assert_outcome_valid("lex_rel", &b_rel, &o_rel);
    let outcome::Outcome::Optimal(opt_r) = o_rel else {
        panic!("expected Optimal, got {o_rel:?}");
    };
    assert_eq!(
        opt_r.objectives(),
        &[exact::Rational::from(3), exact::Rational::from(5)]
    );
    assert_eq!(opt_r.get(x_r).unwrap(), &exact::Rational::from(3));
    assert_eq!(
        opt_r.levels().first().unwrap().hold,
        outcome::LevelHold::Enforced(exact::Rational::from(3))
    );
}

#[test]
fn unsettled_stop_halts_early_while_drop_hold_never_falsely_reports_optimal_at_facade() {
    let build_knap = || {
        let mut m = model::Model::new();
        let xs: Vec<_> = (0..10).map(|_| m.bin_var().unwrap()).collect();
        let sum_expr: model::LinearExpr = xs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(2 + (i % 5)).unwrap()))
            .collect();
        m.constrain(sum_expr.ge(11)).unwrap();

        let obj0: model::LinearExpr = xs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(5 + ((i * 3) % 7)).unwrap()))
            .collect();
        let obj1: model::LinearExpr = xs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(1 + (i % 3)).unwrap()))
            .collect();
        let l0 = m.minimize(obj0).unwrap();
        let l1 = m
            .add_level(model::Sense::Minimize, obj1, model::HoldRule::Exact)
            .unwrap();
        (m.build().unwrap(), l0, l1)
    };

    let (built, l0, l1) = build_knap();
    let tiny = milp::work_units!(1);

    // 1. UnsettledPolicy::Stop (default): must NOT drop holds or settle l1 without proven l0.
    let stop_opts = options::Options::new()
        .with_emphasis(options::Emphasis::SearchOnly)
        .with_limits(options::Limits::work(tiny))
        .with_unsettled(options::UnsettledPolicy::Stop);
    let out_stop = built.solve(&stop_opts).unwrap();
    support::assert_outcome_valid("lex_stop", &built, &out_stop);
    assert!(
        !out_stop.is_optimal(),
        "Stop policy must not report Optimal on 1 WU budget"
    );
    let _ = (l0, l1);

    // 2. UnsettledPolicy::DropHold: never falsely reports Outcome::Optimal at the facade.
    let drop_opts = options::Options::new()
        .with_limits(options::Limits::work(tiny))
        .with_unsettled(options::UnsettledPolicy::DropHold);
    let out_drop = built.solve(&drop_opts).unwrap();
    assert!(
        !out_drop.is_optimal(),
        "DropHold unsettled level must never report Outcome::Optimal: {out_drop:?}"
    );
    support::assert_outcome_valid("lex_drop_hold", &built, &out_drop);
    if !out_drop.levels().is_empty()
        && let Some(first) = out_drop.levels().first()
        && first.status != outcome::LevelStatus::Optimal
    {
        assert!(matches!(
            first.hold,
            outcome::LevelHold::DroppedUnsettled | outcome::LevelHold::None
        ));
    }
}

#[test]
fn tie_breaking_breaks_symmetrical_optima_deterministically() {
    for (dir_a, dir_b) in [
        (model::TieDirection::Minimize, model::TieDirection::Maximize),
        (model::TieDirection::Maximize, model::TieDirection::Minimize),
    ] {
        let mut m = model::Model::new();
        let a = m.bin_var().unwrap();
        let b = m.bin_var().unwrap();
        let c = m.bin_var().unwrap();
        m.constrain((a + b + c).eq(2)).unwrap();
        m.minimize(a + b + c).unwrap();
        m.add_tie_break(a, dir_a).unwrap();
        m.add_tie_break(b, dir_b).unwrap();

        let built = m.build().unwrap();
        let out1 = built.solve(&options::Options::default()).unwrap();
        let out2 = built.solve(&options::Options::default()).unwrap();
        support::assert_outcome_valid("tie_break", &built, &out1);
        let outcome::Outcome::Optimal(opt1) = out1 else {
            panic!("expected Optimal, got {out1:?}");
        };
        let outcome::Outcome::Optimal(opt2) = out2 else {
            panic!("expected Optimal, got {out2:?}");
        };
        assert_eq!(opt1.objective(), &exact::Rational::from(2));
        assert_eq!(opt1.values(), opt2.values());
        assert_eq!(opt1.stats().work_units, opt2.stats().work_units);
    }
}

#[test]
fn lex_working_clone_presolve_transitions_disconnected_components_and_level_overrides() {
    // Two disconnected integer blocks optimized across 3 levels (Min, Max, Min) + observer check.
    let mut m = model::Model::new();
    let x1 = m.int_var(0..=5).unwrap();
    let x2 = m.int_var(0..=5).unwrap();
    let y1 = m.int_var(0..=4).unwrap();
    let y2 = m.int_var(0..=4).unwrap();

    m.constrain((x1 + x2).ge(4)).unwrap();
    m.constrain((y1 + y2).le(5)).unwrap();

    // Level 0: min x1 + x2 (best is 4); Relative 1/2 hold -> x1 + x2 <= 6
    let l0 = m
        .minimize_held(
            x1 + x2,
            model::HoldRule::Relative(milp::tolerance_ratio!(1 / 2)),
        )
        .unwrap();
    // Level 1: max 2*y1 + x1 (y1 can go up to 4 cleanly while x1 goes up to 6 clipped by x1<=5 -> 2*4 + 5 = 13)
    let l1 = m
        .add_level(model::Sense::Maximize, 2 * y1 + x1, model::HoldRule::Exact)
        .unwrap();
    // Level 2: minimize y2 + x2 (with x1=5 and x1+x2>=4, min x2=0, y2=0 => obj=0)
    let l2 = m
        .add_level(model::Sense::Minimize, y2 + x2, model::HoldRule::Exact)
        .unwrap();

    let built = m.build().unwrap();
    assert_eq!(built.num_levels(), 3);

    let mut saw_stage = false;
    let mut settled_levels = BTreeSet::new();
    let mut obs = outcome::FnObserver::new(|ev| match ev {
        outcome::ProgressEvent::StageEntered { .. } => saw_stage = true,
        outcome::ProgressEvent::LevelSettled { outcome } => {
            settled_levels.insert(outcome.level);
        }
        _ => {}
    });

    let opts = options::Options::new()
        .with_level_override(
            l0,
            options::LevelOptions::new()
                .with_emphasis(options::Emphasis::Thorough)
                .with_limits(options::Limits::nodes(NonZeroU64::new(500).unwrap())),
        )
        .with_level_override(
            l1,
            options::LevelOptions::new().with_emphasis(options::Emphasis::Fast),
        )
        .with_level_override(
            l2,
            options::LevelOptions::new().with_emphasis(options::Emphasis::SearchOnly),
        );

    let out = built.solve_with(&opts, &[], None, Some(&mut obs)).unwrap();
    support::assert_outcome_valid("lex_3lvl", &built, &out);
    assert!(
        saw_stage,
        "expected at least one StageEntered observer event"
    );
    assert_eq!(settled_levels.len(), 3);
    assert!(settled_levels.contains(&l0));
    assert!(settled_levels.contains(&l1));
    assert!(settled_levels.contains(&l2));

    let outcome::Outcome::Optimal(opt) = out else {
        panic!("expected Optimal across all 3 lex levels, got {out:?}");
    };
    assert_eq!(
        opt.objectives(),
        &[
            exact::Rational::from(5),
            exact::Rational::from(13),
            exact::Rational::from(0),
        ]
    );
    assert_eq!(opt.get(x1).unwrap(), &exact::Rational::from(5));
    assert_eq!(opt.get(x2).unwrap(), &exact::Rational::ZERO);
    assert_eq!(opt.get(y1).unwrap(), &exact::Rational::from(4));
    assert_eq!(opt.get(y2).unwrap(), &exact::Rational::ZERO);
}

#[test]
fn per_level_overrides_enforce_work_node_and_unsettled_policies_strictly_per_level() {
    let mut m = model::Model::new();
    let x0 = m.bin_var().unwrap();
    let mut clique = Vec::with_capacity(8);
    for _ in 0..8 {
        clique.push(m.bin_var().unwrap());
    }
    for i in 0..8 {
        for j in (i + 1)..8 {
            let u = clique.get(i).copied().unwrap();
            let v = clique.get(j).copied().unwrap();
            m.constrain((u + v).le(1)).unwrap();
        }
    }
    let y2 = m.bin_var().unwrap();

    let l0 = m.minimize(x0).unwrap();
    let l1_expr: model::LinearExpr = clique
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, -10_i64 - i64::try_from(i).unwrap()))
        .collect();
    let l1 = m
        .add_level(model::Sense::Minimize, l1_expr, model::HoldRule::Exact)
        .unwrap();
    let l2 = m
        .add_level(model::Sense::Minimize, y2, model::HoldRule::Exact)
        .unwrap();

    let built = m.build().unwrap();

    // Level 0 uses DropHold + generous work, while Level 1 uses SearchOnly + 1 node + Stop.
    // Level 0's DropHold must NOT leak into Level 1: Level 1 must stop before Level 2.
    let opts_stop = options::Options::new()
        .with_emphasis(options::Emphasis::Minimal)
        .with_level_override(
            l0,
            options::LevelOptions::new()
                .with_emphasis(options::Emphasis::Minimal)
                .with_limits(options::Limits::work(milp::work_units!(100_000)))
                .with_unsettled(options::UnsettledPolicy::DropHold),
        )
        .with_level_override(
            l1,
            options::LevelOptions::new()
                .with_emphasis(options::Emphasis::Minimal)
                .with_limits(options::Limits::nodes(NonZeroU64::new(1).unwrap()))
                .with_unsettled(options::UnsettledPolicy::Stop),
        )
        .with_level_override(
            l2,
            options::LevelOptions::new().with_emphasis(options::Emphasis::Minimal),
        );

    let out_stop = built.solve(&opts_stop).unwrap();
    support::assert_outcome_valid("per_lvl_stop", &built, &out_stop);
    assert!(!out_stop.is_optimal());
    assert_eq!(out_stop.levels().len(), 2);
    assert_eq!(
        out_stop.levels().first().unwrap().status,
        outcome::LevelStatus::Optimal
    );
    assert_ne!(
        out_stop.levels().get(1).unwrap().status,
        outcome::LevelStatus::Optimal
    );

    // Switching only Level 1 to DropHold + 1 work unit advances to Level 2 without dropping Level 0's hold.
    let opts_drop = options::Options::new()
        .with_emphasis(options::Emphasis::Minimal)
        .with_level_override(
            l0,
            options::LevelOptions::new()
                .with_emphasis(options::Emphasis::Minimal)
                .with_limits(options::Limits::work(milp::work_units!(100_000))),
        )
        .with_level_override(
            l1,
            options::LevelOptions::new()
                .with_emphasis(options::Emphasis::Minimal)
                .with_limits(options::Limits::work(milp::work_units!(1)))
                .with_unsettled(options::UnsettledPolicy::DropHold),
        )
        .with_level_override(
            l2,
            options::LevelOptions::new().with_emphasis(options::Emphasis::Minimal),
        );

    let out_drop = built.solve(&opts_drop).unwrap();
    support::assert_outcome_valid("per_lvl_drop", &built, &out_drop);
    assert!(!out_drop.is_optimal());
    assert_eq!(out_drop.levels().len(), 3);
    assert_eq!(
        out_drop.levels().get(1).unwrap().hold,
        outcome::LevelHold::DroppedUnsettled
    );
}

// Level 0's objective (coprime coefficients) spans an activity range past the 2^53 bound limit
// by a growing factor over wide boxes; the levels still lower, and reach the single-level optimum
// x = 6, y = 4 of level 0 (10k - 4), then y = 4.
#[test]
fn levels_whose_objective_activity_passes_the_bound_limit_lower_and_solve() {
    let wide = 1_i64 << 40;
    for scale in [1_i64 << 13, 1 << 20, 1 << 30] {
        for integer in [false, true] {
            let mut m = model::Model::new();
            let x = if integer {
                m.int_var(0..=wide).unwrap()
            } else {
                m.real_var(0..=wide).unwrap()
            };
            let y = m.real_var(0..=wide).unwrap();
            m.constrain((x + y).le(10)).unwrap();
            m.constrain((x - y).le(2)).unwrap();
            m.maximize(scale * x + (scale - 1) * y).unwrap();
            m.minimize(y).unwrap();
            let built = m.build().unwrap();

            let out = built.solve(&options::Options::default()).unwrap();
            check::check_outcome(&built, &out).unwrap();
            let outcome::Outcome::Optimal(opt) = out else {
                panic!("scale {scale} integer {integer}: {out:?}");
            };
            assert_eq!(
                opt.objectives(),
                &[
                    exact::Rational::from(10 * scale - 4),
                    exact::Rational::from(4)
                ],
                "scale {scale} integer {integer}"
            );
        }
    }
}

#[test]
fn epoch_committed_carries_level_and_unscaled_dual_bounds_across_senses_and_scaling() {
    // Level 0 Minimize (with rational coefficients + offset) and Level 1 Maximize (with rational
    // coefficients + offset) under SearchOnly so both levels branch into EpochCommitted.
    let opts = options::Options::new().with_emphasis(options::Emphasis::SearchOnly);
    let mut epoch_levels_seen = BTreeSet::new();
    for n in [12_usize, 18, 24, 30, 36, 42] {
        let mut m = model::Model::new();
        let xs: Vec<model::Var> = (0..n).map(|_| m.bin_var().unwrap()).collect();
        let cap = i64::try_from(4 * n + 1).unwrap();
        let r0: model::LinearExpr = xs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(3 + (i * 5) % 13).unwrap()))
            .collect();
        let r1: model::LinearExpr = xs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(2 + (i * 7) % 11).unwrap()))
            .collect();
        m.constrain(r0.ge(cap)).unwrap();
        m.constrain(r1.le(cap + 25)).unwrap();

        let third = exact::Rational::new(1, 3).unwrap();
        let fifth = exact::Rational::new(2, 5).unwrap();
        let mut obj0 = model::LinearExpr::constant(exact::Rational::from(100));
        let mut obj1 = model::LinearExpr::constant(exact::Rational::from(-50));
        for (i, &v) in xs.iter().enumerate() {
            let c0 = exact::Rational::from(i64::try_from(4 + (i * 3) % 9).unwrap()) * &third;
            let c1 = exact::Rational::from(i64::try_from(3 + (i * 5) % 7).unwrap()) * &fifth;
            obj0 += c0 * v;
            obj1 += c1 * v;
        }
        let l0 = m
            .minimize_held(
                obj0,
                model::HoldRule::Absolute(
                    options::AbsoluteTolerance::new(exact::Rational::from(4)).unwrap(),
                ),
            )
            .unwrap();
        let l1 = m
            .add_level(model::Sense::Maximize, obj1, model::HoldRule::Exact)
            .unwrap();
        let built = m.build().unwrap();

        let mut l0_epochs = Vec::new();
        let mut l1_epochs = Vec::new();
        let mut obs = outcome::FnObserver::new(|ev| {
            if let outcome::ProgressEvent::EpochCommitted {
                level,
                epoch,
                dual_bound,
                ..
            } = ev
            {
                assert!(*epoch >= 1, "epoch ordinals are 1-based");
                if *level == l0 {
                    l0_epochs.push(dual_bound.clone());
                } else if *level == l1 {
                    l1_epochs.push(dual_bound.clone());
                }
            }
        });

        let out = built.solve_with(&opts, &[], None, Some(&mut obs)).unwrap();
        let outcome::Outcome::Optimal(opt) = &out else {
            panic!("n={n}: expected Optimal, got {out:?}");
        };
        check::check_outcome(&built, &out).unwrap();
        let opt0 = opt.objectives().first().unwrap();
        let opt1 = opt.objectives().get(1).unwrap();

        if !l0_epochs.is_empty() {
            epoch_levels_seen.insert(l0);
            let vals: Vec<_> = l0_epochs.into_iter().flatten().collect();
            // Level 0 is Minimize: every committed dual bound must be <= opt0 and non-decreasing.
            assert!(
                vals.iter().all(|b| b <= opt0),
                "n={n}: l0 bound above opt0={opt0}: {vals:?}"
            );
            assert!(
                vals.windows(2).all(|w| w.first() <= w.get(1)),
                "n={n}: l0 bounds not monotone: {vals:?}"
            );
        }
        if !l1_epochs.is_empty() {
            epoch_levels_seen.insert(l1);
            let vals: Vec<_> = l1_epochs.into_iter().flatten().collect();
            // Level 1 is Maximize: every committed dual bound must be >= opt1 and non-increasing.
            assert!(
                vals.iter().all(|b| b >= opt1),
                "n={n}: l1 bound below opt1={opt1}: {vals:?}"
            );
            assert!(
                vals.windows(2).all(|w| w.first() >= w.get(1)),
                "n={n}: l1 bounds not monotone: {vals:?}"
            );
        }
        if n >= 24 && epoch_levels_seen.len() == 2 {
            break;
        }
    }
    assert_eq!(
        epoch_levels_seen.len(),
        2,
        "expected EpochCommitted events on both level 0 and level 1 across the ladder"
    );
}
