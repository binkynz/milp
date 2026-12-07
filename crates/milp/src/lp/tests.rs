//! Unit tests for incremental [`lp::Builder`], [`lp::Solver`], rescaling, and trail undo.

use std::str::FromStr as _;

use crate::{exact, lp, model};

#[test]
fn lp_builder_and_solver_debug_handles_and_from_model_rejections() {
    let mut b = lp::Builder::new();
    let x = b.add_bounded(0, 4).unwrap();
    let r = b.add_ge([(x, 1)], 1).unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
    assert!(format!("{b:?}").contains("lp::Builder"));

    let s = b.build().unwrap();
    assert!(format!("{s:?}").contains("lp::Solver"));
    assert_eq!(s.var(0), Some(x));
    assert_eq!(s.var(1), None);
    assert_eq!(s.row(0), Some(r));
    assert_eq!(s.row(1), None);

    // Multi-level model rejected by from_model.
    let mut mb_lex = model::Builder::new();
    let c0 = mb_lex.add_continuous(0, 2).unwrap();
    mb_lex
        .add_level(model::Sense::Minimize, [(c0, 1)], 0, model::HoldRule::Exact)
        .unwrap();
    mb_lex
        .add_level(model::Sense::Maximize, [(c0, 1)], 0, model::HoldRule::Exact)
        .unwrap();
    let mdl_lex = mb_lex.build().unwrap();
    assert!(matches!(
        lp::Solver::from_model(&mdl_lex),
        Err(lp::Error::NotPureLp { .. })
    ));

    // Indicator model rejected by from_model.
    let mut mb_ind = model::Builder::new();
    let lit = mb_ind.add_binary().unwrap();
    let c1 = mb_ind.add_continuous(0, 2).unwrap();
    mb_ind
        .add_indicator(
            lit,
            model::ActiveOn::One,
            [(c1, 1)],
            model::LinearRange::le(1),
        )
        .unwrap();
    mb_ind
        .set_objective(model::Sense::Minimize, [(c1, 1)])
        .unwrap();
    let mdl_ind = mb_ind.build().unwrap();
    assert!(matches!(
        lp::Solver::from_model(&mdl_ind),
        Err(lp::Error::NotPureLp { .. })
    ));
}

#[test]
fn lp_solver_multi_rescale_tighten_upper_lower_and_nested_undo() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    let mut b = lp::Builder::new();
    let x = b
        .add_var(model::Bounds::between(dec("0.5"), dec("5.5")).unwrap())
        .unwrap();
    let y = b
        .add_var(model::Bounds::at_least(rat(1, 3)).unwrap())
        .unwrap();
    b.add_ge([(x, 1), (y, 1)], 2).unwrap();
    b.set_objective_with_offset(
        model::Sense::Minimize,
        [(x, dec("1.5")), (y, dec("2.5"))],
        dec("0.25"),
    )
    .unwrap();

    let mut solver = b.build().unwrap();
    let m0 = solver.mark();

    // First rescale on x (s_x: 2 -> 6) via Side::Upper with Rational(11, 3).
    assert_eq!(
        solver.tighten(x, lp::Side::Upper, rat(11, 3)).unwrap(),
        lp::Tightened::Applied
    );
    assert_eq!(solver.bounds(x), None);
    assert_eq!(
        solver.bounds_rational(x),
        Some(model::Bounds::between(rat(1, 2), rat(11, 3)).unwrap())
    );
    assert_eq!(
        solver.tighten_upper(x, rat(4, 1)),
        Err(lp::Error::WidensBound)
    );
    assert_eq!(
        solver.tighten_upper(x, rat(11, 3)).unwrap(),
        lp::Tightened::Unchanged
    );
    assert_eq!(
        solver.tighten_upper(x, rat(1, 4)).unwrap(),
        lp::Tightened::Empty
    );

    let m1 = solver.mark();
    // Second rescale on y (s_y: 3 -> 15) via Side::Lower with Decimal 0.6 (= 3/5).
    assert_eq!(
        solver.tighten(y, lp::Side::Lower, dec("0.6")).unwrap(),
        lp::Tightened::Applied
    );
    assert_eq!(
        solver.bounds_rational(y),
        Some(model::Bounds::at_least(rat(3, 5)).unwrap())
    );
    // Add incremental Scalar cuts after rescales: x + y <= 4.0 and x == 1.5 => y = 0.6? Wait: x + y >= 2 => y >= 0.5, x = 1.5, y = 0.6 => x + y = 2.1.
    solver.add_eq([(x, dec("0.5"))], dec("0.75")).unwrap(); // x == 1.5
    let out = solver.solve().unwrap();
    assert_eq!(out.status(), lp::Status::Optimal);
    assert_eq!(out.primal(x), Some(&rat(3, 2)));
    assert_eq!(out.primal(y), Some(&rat(3, 5)));
    // obj = 1.5*(1.5) + 2.5*(0.6) + 0.25 = 2.25 + 1.5 + 0.25 = 4.0.
    assert_eq!(out.objective(), Some(&rat(4, 1)));

    // Undo m1 restores y >= 1/3 while keeping permanent cut x == 1.5.
    solver.undo(m1).unwrap();
    assert_eq!(
        solver.bounds_rational(y),
        Some(model::Bounds::at_least(rat(1, 3)).unwrap())
    );
    let out_m1 = solver.solve().unwrap();
    assert_eq!(out_m1.status(), lp::Status::Optimal);
    // x = 1.5, x + y >= 2 => y = 0.5, obj = 2.25 + 1.25 + 0.25 = 3.75 = 15/4.
    assert_eq!(out_m1.objective(), Some(&rat(15, 4)));

    // Undo m0 restores x <= 5.5 while keeping cut x == 1.5.
    solver.undo(m0).unwrap();
    assert_eq!(
        solver.bounds_rational(x),
        Some(model::Bounds::between(rat(1, 2), rat(11, 2)).unwrap())
    );
    assert_eq!(solver.undo(m1), Err(lp::Error::StaleMark));
}

#[test]
fn lp_from_model_with_fractional_bounds_and_decimal_objective_maps_handles() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    let mut mb = model::Builder::new();
    let x = mb
        .add_var(
            model::Bounds::fixed(dec("1.5")).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let y = mb
        .add_var(
            model::Bounds::at_most(rat(7, 2)).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let r = mb.add_ge([(x, 1), (y, 1)], 3).unwrap();
    mb.set_objective_with_offset(
        model::Sense::Minimize,
        [(x, dec("0.5")), (y, dec("2.0"))],
        dec("0.25"),
    )
    .unwrap();
    let mdl = mb.build().unwrap();

    let mut solver = lp::Solver::from_model(&mdl).unwrap();
    let lx = solver.var_for(x).unwrap();
    let ly = solver.var_for(y).unwrap();
    let lr = solver.row_for(r).unwrap();

    // Out-of-range foreign handles return None.
    let mut other = model::Builder::new();
    let _ = other.add_continuous(0, 1).unwrap();
    let _ = other.add_continuous(0, 1).unwrap();
    let foreign_v = other.add_continuous(0, 1).unwrap();
    let _ = other.add_le([(foreign_v, 1)], 1).unwrap();
    let foreign_r = other.add_le([(foreign_v, 1)], 2).unwrap();
    assert_eq!(solver.var_for(foreign_v), None);
    assert_eq!(solver.row_for(foreign_r), None);

    let out = solver.solve().unwrap();
    assert_eq!(out.status(), lp::Status::Optimal);
    // x = 1.5, y = 1.5 => obj = 0.5*1.5 + 2.0*1.5 + 0.25 = 0.75 + 3.0 + 0.25 = 4.
    assert_eq!(out.objective(), Some(&rat(4, 1)));
    assert_eq!(out.bound(), Some(&rat(4, 1)));
    assert_eq!(out.primal(lx), Some(&rat(3, 2)));
    assert_eq!(out.primal(ly), Some(&rat(3, 2)));
    assert_eq!(out.dual(lr), Some(&rat(2, 1)));
    assert_eq!(out.reduced_cost(lx), Some(&rat(-3, 2)));
    assert_eq!(out.reduced_cost(ly), Some(&exact::Rational::zero()));

    // Incremental Scalar range cut: 1.75 <= 0.5*y <= 2.0 => y >= 3.5 (intersected with y <= 3.5 gives y = 3.5).
    solver
        .add_range([(ly, dec("0.5"))], dec("1.75"), dec("2.0"))
        .unwrap();
    let out2 = solver.solve().unwrap();
    assert_eq!(out2.status(), lp::Status::Optimal);
    assert_eq!(out2.primal(ly), Some(&rat(7, 2)));
    assert_eq!(out2.objective(), Some(&rat(8, 1)));
}
