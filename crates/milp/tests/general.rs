#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::str::FromStr as _;

use milp::{check, exact, model, options, solve};

#[test]
fn general_mixed_mip_with_indicator_active_on_zero_and_one() {
    let mut b = model::Builder::new();
    let x = b.add_integer(0, 10).unwrap();
    let y = b.add_continuous(0, 10).unwrap();
    let z = b.add_binary().unwrap();

    b.add_le([(x, 2), (y, 1)], 14).unwrap();
    b.add_ge([(x, 1), (y, 2), (z, -4)], 3).unwrap();
    b.add_indicator(
        z,
        model::ActiveOn::Zero,
        [(x, 1)],
        model::LinearRange::le(0),
    )
    .unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 5), (y, 3), (z, -4)])
        .unwrap();

    let mdl = b.build().unwrap();
    assert_eq!(mdl.num_vars(), 3);
    assert_eq!(mdl.num_rows(), 3);
    assert_eq!(mdl.num_levels(), 1);
    assert!(mdl.is_boxed());
    assert!(!mdl.is_pure_lp());

    let out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.stop_reason(), solve::StopReason::Completed);
    assert_eq!(out.objective(), Some(&exact::Rational::from(36)));
    assert_eq!(out.bound(), Some(&exact::Rational::from(36)));
    if let Some(root) = out.root_bound() {
        assert!(root >= 36.0 - 1e-6, "maximize root bound {root} < 36");
    }
    let sol = out.solution().unwrap();
    assert_eq!(sol.int_value(x), Some(2));
    assert_eq!(sol.int_value(y), Some(10));
    assert_eq!(sol.int_value(z), Some(1));

    let mut b2 = model::Builder::new();
    let x2 = b2.add_integer(0, 3).unwrap();
    let z2 = b2.add_binary().unwrap();
    b2.add_indicator(
        z2,
        model::ActiveOn::One,
        [(x2, 1)],
        model::LinearRange::le(0),
    )
    .unwrap();
    b2.set_objective(model::Sense::Maximize, [(x2, 4), (z2, 5)])
        .unwrap();
    let out2 = b2
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out2.status(), solve::Status::Optimal);
    assert_eq!(out2.objective(), Some(&exact::Rational::from(12)));
    assert_eq!(out2.solution().unwrap().int_value(x2), Some(3));
    assert_eq!(out2.solution().unwrap().int_value(z2), Some(0));
}

#[test]
fn pure_lp_auto_dispatches_to_simplex_with_zero_bb_nodes() {
    // 1. Optimal bounded pure LP with exact Decimal & Rational row scaling + add_range.
    let mut b = model::Builder::new();
    let x = b.add_continuous(0, 10).unwrap();
    let y = b.add_continuous(0, 10).unwrap();
    // 0.1x + 0.2y <= 0.5  <=>  x + 2y <= 5
    b.add_le(
        [
            (x, exact::Decimal::from_str("0.1").unwrap()),
            (y, exact::Decimal::from_str("0.2").unwrap()),
        ],
        exact::Decimal::from_str("0.5").unwrap(),
    )
    .unwrap();
    // (1/3)x + (1/3)y <= 4/3  <=>  x + y <= 4
    b.add_le(
        [
            (x, exact::Rational::new(1, 3).unwrap()),
            (y, exact::Rational::new(1, 3).unwrap()),
        ],
        exact::Rational::new(4, 3).unwrap(),
    )
    .unwrap();
    // 1 <= x + y <= 4 via add_range
    b.add_range([(x, 1), (y, 1)], 1, 4).unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 3), (y, 4)])
        .unwrap();

    let mdl = b.build().unwrap();
    assert!(mdl.is_pure_lp());

    struct Collector {
        events: Vec<solve::ProgressEvent>,
    }
    impl solve::Observer for Collector {
        fn on_event(&mut self, event: &solve::ProgressEvent) {
            self.events.push(event.clone());
        }
    }
    let mut obs = Collector { events: Vec::new() };
    let out = mdl
        .solve_with_observer(&options::Options::default(), &mut obs)
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.stop_reason(), solve::StopReason::Completed);
    assert_eq!(out.stats().tree.nodes, 0, "pure LP must bypass B&B search");
    // Intersection of x + 2y = 5 and x + y = 4 is x = 3, y = 1 => obj = 9 + 4 = 13.
    assert_eq!(out.objective(), Some(&exact::Rational::from(13)));
    assert_eq!(out.bound(), Some(&exact::Rational::from(13)));
    let sol = out.solution().unwrap();
    assert_eq!(sol.value(x), Some(&exact::Rational::from(3)));
    assert_eq!(sol.value(y), Some(&exact::Rational::from(1)));
    assert!(
        obs.events
            .iter()
            .any(|e| matches!(e, solve::ProgressEvent::LevelStarted { .. }))
    );
    assert!(
        obs.events
            .iter()
            .any(|e| matches!(e, solve::ProgressEvent::LevelFinished { .. }))
    );

    // 2. Infeasible pure LP dispatches directly with nodes == 0.
    let mut inf_b = model::Builder::new();
    let u = inf_b.add_continuous(0, 10).unwrap();
    let v = inf_b.add_continuous(0, 10).unwrap();
    inf_b.add_le([(u, 1), (v, 1)], 2).unwrap();
    inf_b.add_ge([(u, 1), (v, 1)], 5).unwrap();
    inf_b
        .set_objective(model::Sense::Minimize, [(u, 1), (v, 1)])
        .unwrap();
    let inf_out = inf_b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(inf_out.status(), solve::Status::Infeasible);
    assert_eq!(inf_out.stats().tree.nodes, 0);

    // 3. Unbounded pure LP dispatches directly with nodes == 0 and exact ray.
    let mut unb_b = model::Builder::new();
    let p = unb_b.add_nonnegative_continuous().unwrap();
    let q = unb_b.add_nonnegative_continuous().unwrap();
    unb_b.add_le([(p, 1), (q, -2)], 2).unwrap();
    unb_b
        .set_objective(model::Sense::Maximize, [(p, 1), (q, 1)])
        .unwrap();
    let unb_mdl = unb_b.build().unwrap();
    assert!(unb_mdl.is_pure_lp());
    let unb_out = unb_mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(unb_out.status(), solve::Status::Unbounded);
    assert_eq!(unb_out.stats().tree.nodes, 0);
    let ray = unb_out.ray().unwrap();
    let dp = ray.get(p).unwrap_or(0);
    let dq = ray.get(q).unwrap_or(0);
    assert!(dp >= 0 && dq >= 0);
    assert!(dp - 2 * dq <= 0);
    assert!(dp + dq > 0);
}

#[test]
fn exact_decimal_and_rational_row_scaling_preserves_fractional_milp() {
    // 0.1*x + 0.2*y == 0.3, x binary, y continuous in [0, 5], Maximize 5x + 4y.
    // x = 0 => y = 3/2, obj = 6; x = 1 => y = 1, obj = 9.
    let mut b = model::Builder::new();
    let x = b.add_binary().unwrap();
    let y = b.add_continuous(0, 5).unwrap();
    b.add_eq(
        [
            (x, exact::Decimal::from_str("0.1").unwrap()),
            (y, exact::Decimal::from_str("0.2").unwrap()),
        ],
        exact::Decimal::from_str("0.3").unwrap(),
    )
    .unwrap();
    b.add_range(
        [
            (x, exact::Rational::new(1, 2).unwrap()),
            (y, exact::Rational::new(1, 4).unwrap()),
        ],
        exact::Rational::new(1, 4).unwrap(),
        exact::Rational::new(3, 4).unwrap(),
    )
    .unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 5), (y, 4)])
        .unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(9)));
    assert_eq!(out.solution().unwrap().int_value(x), Some(1));
    assert_eq!(out.solution().unwrap().int_value(y), Some(1));
}

#[test]
fn indicator_active_on_one_with_half_bounded_variable() {
    let mut b = model::Builder::new();
    let x = b
        .add_var(model::Bounds::at_most(5).unwrap(), model::VarKind::Integer)
        .unwrap();
    let z = b.add_binary().unwrap();
    b.add_ge([(x, 1)], -2).unwrap();
    b.add_indicator(z, model::ActiveOn::One, [(x, 1)], model::LinearRange::le(0))
        .unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 1), (z, 3)])
        .unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(5)));
    assert_eq!(out.solution().unwrap().int_value(x), Some(5));
    assert_eq!(out.solution().unwrap().int_value(z), Some(0));
}

#[test]
fn objective_grid_includes_offset_not_divisible_by_term_gcd() {
    let mut b = model::Builder::new();
    let x = b.add_binary().unwrap();
    b.set_objective_with_offset(model::Sense::Minimize, [(x, 2)], 1)
        .unwrap();
    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(1)));
    assert_eq!(out.bound(), Some(&exact::Rational::from(1)));

    let mut b2 = model::Builder::new();
    let y = b2.add_binary().unwrap();
    b2.set_objective_with_offset(model::Sense::Maximize, [(y, 2)], 1)
        .unwrap();
    let out2 = b2
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out2.status(), solve::Status::Optimal);
    assert_eq!(out2.objective(), Some(&exact::Rational::from(3)));
    assert_eq!(out2.bound(), Some(&exact::Rational::from(3)));
}

#[test]
fn infeasible_mip_detected_in_search_and_at_build() {
    let mut b = model::Builder::new();
    let x = b.add_integer(0, 5).unwrap();
    b.add_eq([(x, 2)], 1).unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Infeasible);
    assert_eq!(out.stop_reason(), solve::StopReason::Completed);
    assert!(out.solution().is_none());

    let mut b2 = model::Builder::new();
    let x2 = b2.add_binary().unwrap();
    b2.add_ge([(x2, 1)], 5).unwrap();
    b2.set_objective(model::Sense::Minimize, [(x2, 1)]).unwrap();
    assert!(matches!(b2.build(), Err(model::BuildError::UnreachableRow)));
}

#[test]
fn unbounded_and_infeasible_or_unbounded_with_free_and_half_bounded_vars() {
    let mut b = model::Builder::new();
    let x = b.add_nonnegative_integer().unwrap();
    let y = b.add_free_continuous().unwrap();
    b.add_le([(x, 1), (y, -1)], 1).unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 1), (y, 1)])
        .unwrap();
    let mdl = b.build().unwrap();
    assert!(!mdl.is_boxed());

    let out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Unbounded);
    assert_eq!(out.stop_reason(), solve::StopReason::Completed);
    assert!(out.solution().is_some());
    let ray = out.ray().unwrap();
    assert_eq!(ray.level(), out.levels().first().unwrap().level);
    let dx = ray.get(x).unwrap_or(0);
    let dy = ray.get(y).unwrap_or(0);
    assert!(dx >= 0);
    assert!(dx - dy <= 0);
    assert!(dx + dy > 0);

    let mut b2 = model::Builder::new();
    let u = b2.add_nonnegative_integer().unwrap();
    let v = b2.add_nonnegative_integer().unwrap();
    b2.add_eq([(u, 2), (v, -2)], 1).unwrap();
    b2.set_objective(model::Sense::Maximize, [(u, 1), (v, 1)])
        .unwrap();
    let out2 = b2
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert!(matches!(
        out2.status(),
        solve::Status::Infeasible | solve::Status::InfeasibleOrUnbounded
    ));
    assert!(out2.solution().is_none());
}

#[test]
fn fractional_continuous_optimum_and_offset() {
    let mut b = model::Builder::new();
    let y = b.add_continuous(0, 5).unwrap();
    b.add_ge([(y, 2)], 1).unwrap();
    b.set_objective_with_offset(model::Sense::Minimize, [(y, 3)], 10)
        .unwrap();
    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.stats().tree.nodes, 0);
    assert_eq!(out.objective(), exact::Rational::new(23, 2).as_ref().ok());
    assert_eq!(out.bound(), exact::Rational::new(23, 2).as_ref().ok());
    if let Some(root) = out.root_bound() {
        assert!(root <= 11.5 + 1e-6, "minimize root bound {root} > 11.5");
    }
    let sol = out.solution().unwrap();
    assert_eq!(sol.value(y), exact::Rational::new(1, 2).as_ref().ok());
    assert!(sol.int_value(y).is_none());
    assert!((sol.value(y).unwrap().to_f64_lossy() - 0.5).abs() < 1e-12);

    #[cfg(feature = "num-rational-interop")]
    {
        let rat: num_rational::BigRational = out.objective().unwrap().into();
        assert_eq!(rat, num_rational::BigRational::new(23.into(), 2.into()));
        let exact_rat: exact::Rational = rat.clone().into();
        assert_eq!(exact_rat.as_ratio(), Some((23, 2)));
        let back: num_rational::BigRational = exact_rat.into();
        assert_eq!(back, rat);
    }
}

#[test]
fn builder_validation_errors() {
    assert!(matches!(
        model::Bounds::between(5, 2),
        Err(model::BoundsError::Crossed { lower: 5, upper: 2 })
    ));
    assert!(matches!(
        model::Bounds::at_least(model::Bounds::MAX.saturating_add(1)),
        Err(model::BoundsError::LimitExceeded { .. })
    ));

    let mut b = model::Builder::new();
    assert!(matches!(
        b.add_named_var("", model::Bounds::binary(), model::VarKind::Integer),
        Err(model::BuildError::InvalidName { .. })
    ));
    assert!(matches!(
        b.add_named_var("bad name", model::Bounds::binary(), model::VarKind::Integer),
        Err(model::BuildError::InvalidName { .. })
    ));
    assert!(matches!(
        b.add_named_var("bad\x07", model::Bounds::binary(), model::VarKind::Integer),
        Err(model::BuildError::InvalidName { .. })
    ));
    let _x = b
        .add_named_var("dup", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    assert!(matches!(
        b.add_named_var("dup", model::Bounds::binary(), model::VarKind::Integer),
        Err(model::BuildError::InvalidName { .. })
    ));
    assert!(matches!(b.build(), Err(model::BuildError::NoObjective)));

    let mut b2 = model::Builder::new();
    let v = b2.add_binary().unwrap();
    b2.set_objective(model::Sense::Minimize, [(v, 1)]).unwrap();
    assert!(matches!(
        b2.set_objective(model::Sense::Maximize, [(v, 1)]),
        Err(model::BuildError::ObjectiveAlreadySet)
    ));
    assert!(matches!(
        b2.add_level(model::Sense::Minimize, [(v, 1)], 0, model::HoldRule::Exact),
        Err(model::BuildError::ObjectiveAlreadySet)
    ));
}

#[test]
fn end_to_end_implied_integer_and_chained_substituted_equalities() {
    let mut b = model::Builder::new();
    let x = b.add_integer(0, 4).unwrap();
    let y = b.add_integer(0, 4).unwrap();
    let t = b.add_continuous(0, 20).unwrap();
    let s = b.add_integer(-50, 50).unwrap();
    let z = b.add_continuous(0, 5).unwrap();
    let u = b.add_continuous(-100, 100).unwrap();

    b.add_eq([(t, 1), (x, -2), (y, -2)], 0).unwrap();
    b.add_eq([(s, 1), (t, -1), (x, -1)], -1).unwrap();
    b.add_eq([(u, 1), (z, -3), (s, -1)], 0).unwrap();
    b.add_ge([(t, 1), (y, 1)], 5).unwrap();
    b.add_ge([(z, 3), (x, 1)], 2).unwrap();
    b.add_le([(u, 1), (y, 2)], 25).unwrap();
    b.set_objective_with_offset(
        model::Sense::Minimize,
        [(x, 7), (y, 5), (t, 2), (s, 3), (z, 4), (u, 1)],
        10,
    )
    .unwrap();

    let mdl = b.build().unwrap();
    let opts_on = options::Options::default().with_presolve(options::Presolve::Enabled);
    let opts_off = options::Options::default().with_presolve(options::Presolve::Disabled);

    let out_on = mdl.solve(&opts_on).unwrap();
    let out_off = mdl.solve(&opts_off).unwrap();
    assert_eq!(out_on.status(), solve::Status::Optimal);
    assert_eq!(out_off.status(), solve::Status::Optimal);
    assert_eq!(out_on.objective(), out_off.objective());
    assert_eq!(out_on.bound(), out_off.bound());

    let sol = out_on.solution().unwrap();
    let x_v = sol.int_value(x).unwrap();
    let y_v = sol.int_value(y).unwrap();
    let t_v = sol.int_value(t).unwrap();
    let s_v = sol.int_value(s).unwrap();
    assert_eq!(t_v, 2 * x_v + 2 * y_v);
    assert_eq!(s_v, t_v + x_v - 1);
    let (z_num, z_den) = sol.value(z).unwrap().as_ratio().unwrap();
    let (u_num, u_den) = sol.value(u).unwrap().as_ratio().unwrap();
    assert_eq!(u_num * z_den, (3 * z_num + s_v * z_den) * u_den);
}

#[test]
fn independent_check_model_and_check_point_verify_and_reject_violations() {
    let mut b = model::Builder::new();
    let x = b
        .add_named_var(
            "x",
            model::Bounds::between(0, 5).unwrap(),
            model::VarKind::Integer,
        )
        .unwrap();
    let y = b
        .add_named_var(
            "y",
            model::Bounds::between(0, 5).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    b.add_le([(x, 1), (y, 1)], 4).unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 3), (y, 2)])
        .unwrap();
    let mdl = b.build().unwrap();

    let out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    let sol = out.solution().unwrap();

    let objs = check::check_model(&mdl, sol, check::CheckMode::Integral).unwrap();
    assert_eq!(objs, vec![exact::Rational::from(12)]);

    let frac_point = [
        exact::Rational::new(3, 2).unwrap(),
        exact::Rational::from(1),
    ];
    assert!(matches!(
        check::check_point(&mdl, &frac_point, check::CheckMode::Integral),
        Err(check::Violation::Integrality(_))
    ));
    assert!(check::check_point(&mdl, &frac_point, check::CheckMode::Relaxed).is_ok());

    let bad_row = [exact::Rational::from(3), exact::Rational::from(3)];
    assert!(matches!(
        check::check_point(&mdl, &bad_row, check::CheckMode::Integral),
        Err(check::Violation::RowUpper(_))
    ));

    let bad_bound = [exact::Rational::from(6), exact::Rational::from(0)];
    assert!(matches!(
        check::check_point(&mdl, &bad_bound, check::CheckMode::Integral),
        Err(check::Violation::ColumnUpper(_))
    ));
}

#[test]
fn indicator_decimal_and_rational_support_le_ge_eq_and_range() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    let mut b = model::Builder::new();
    let z_le = b.add_binary().unwrap();
    let z_ge = b.add_binary().unwrap();
    let z_eq = b.add_binary().unwrap();
    let z_rng = b.add_binary().unwrap();
    let x = b.add_continuous(0, 10).unwrap();
    let y = b.add_continuous(0, 10).unwrap();

    // z_le == 1 => 0.5*x + 0.25*y <= 1.5
    let c_le = b
        .add_indicator(
            z_le,
            model::ActiveOn::One,
            [(x, dec("0.5")), (y, dec("0.25"))],
            model::LinearRange::le(dec("1.5")),
        )
        .unwrap();
    assert_eq!(c_le.len(), 1);

    // z_ge == 0 => (1/3)*x + (1/6)*y >= 2/3
    let c_ge = b
        .add_indicator(
            z_ge,
            model::ActiveOn::Zero,
            [(x, rat(1, 3)), (y, rat(1, 6))],
            model::LinearRange::ge(rat(2, 3)),
        )
        .unwrap();
    assert_eq!(c_ge.len(), 1);

    // z_eq == 1 => 0.2*x == 0.6  <=>  x == 3
    let c_eq = b
        .add_indicator(
            z_eq,
            model::ActiveOn::One,
            [(x, dec("0.2"))],
            model::LinearRange::eq(dec("0.6")),
        )
        .unwrap();
    assert_eq!(c_eq.len(), 2);

    // z_rng == 1 => 1/2 <= (1/4)*y <= 3/4  <=>  2 <= y <= 3
    let c_rng = b
        .add_indicator(
            z_rng,
            model::ActiveOn::One,
            [(y, rat(1, 4))],
            model::LinearRange::between(rat(1, 2), rat(3, 4)).unwrap(),
        )
        .unwrap();
    assert_eq!(c_rng.len(), 2);

    // Force z_le = 1, z_ge = 0, z_eq = 1, z_rng = 1, maximize x + y.
    // x == 3 from z_eq=1; 0.5*3 + 0.25*y <= 1.5 => y <= 0, wait: z_rng=1 forces y >= 2!
    // So set z_le = 0 (not active), z_ge = 0, z_eq = 1, z_rng = 1 => x = 3, y in [2, 3].
    b.add_eq([(z_le, 1)], 0).unwrap();
    b.add_eq([(z_ge, 1)], 0).unwrap();
    b.add_eq([(z_eq, 1)], 1).unwrap();
    b.add_eq([(z_rng, 1)], 1).unwrap();
    b.add_level(
        model::Sense::Maximize,
        [(x, dec("0.5")), (y, dec("0.25"))],
        dec("0.125"),
        model::HoldRule::Exact,
    )
    .unwrap();

    let mdl = b.build().unwrap();
    assert_eq!(mdl.num_rows(), 10);
    let out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    // Max at x = 3, y = 3 => 0.5*3 + 0.25*3 + 0.125 = 1.5 + 0.75 + 0.125 = 2.375 = 19/8.
    let expected = rat(19, 8);
    assert_eq!(out.objective(), Some(&expected));
    assert_eq!(expected.to_decimal_string().as_deref(), Some("2.375"));
    assert_eq!(expected.numerator_string(), "19");
    assert_eq!(expected.denominator_string(), "8");
    assert_eq!(expected.as_i128_ratio(), Some((19, 8)));

    let sol = out.solution().unwrap();
    assert_eq!(sol.value(x), Some(&exact::Rational::from(3)));
    assert_eq!(sol.value(y), Some(&exact::Rational::from(3)));
    let checked = check::check_model(&mdl, sol, check::CheckMode::Integral).unwrap();
    assert_eq!(checked, vec![expected]);
}

#[test]
fn scalar_integer_literal_inference_works_with_empty_and_non_empty_iterators() {
    let mut b = model::Builder::new();
    let z = b.add_binary().unwrap();
    let x = b.add_integer(0, 5).unwrap();

    // Empty iterators with integer literals must infer `i64` unambiguously.
    b.add_le([], 5).unwrap();
    b.add_ge([], -1).unwrap();
    b.add_eq([], 0).unwrap();
    b.add_range([], -1, 1).unwrap();
    b.add_indicator(z, model::ActiveOn::One, [], model::LinearRange::le(0))
        .unwrap();

    // Non-empty iterators with integer literals on rows, indicators, set_objective, and add_level.
    b.add_le([(x, 1)], 5).unwrap();
    b.add_indicator(
        z,
        model::ActiveOn::Zero,
        [(x, 1)],
        model::LinearRange::le(0),
    )
    .unwrap();
    b.add_level(model::Sense::Maximize, [], 2, model::HoldRule::Exact)
        .unwrap();
    b.add_level(model::Sense::Maximize, [(x, 1)], 0, model::HoldRule::Exact)
        .unwrap();

    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(
        out.levels().first().unwrap().objective,
        Some(exact::Rational::from(2))
    );
    assert_eq!(
        out.levels().get(1).unwrap().objective,
        Some(exact::Rational::from(5))
    );

    // Single-objective builder with empty terms + integer literal offset.
    let mut b2 = model::Builder::new();
    let _y = b2.add_binary().unwrap();
    b2.set_objective_with_offset(model::Sense::Minimize, [], 7)
        .unwrap();
    let out2 = b2
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out2.status(), solve::Status::Optimal);
    assert_eq!(out2.objective(), Some(&exact::Rational::from(7)));
}
