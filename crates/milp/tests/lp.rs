#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::str::FromStr as _;

use milp::{exact, lp, model, options, solve};

#[test]
fn incremental_lp_primals_duals_reduced_costs_cuts_and_trail() {
    // min 3x + 2y s.t. x + y >= 4, 2x + y >= 5, x, y in [0, 10]
    // Intersection: x = 1, y = 3 => obj = 9.
    // Active rows: r0 (x+y>=4), r1 (2x+y>=5).
    // Dual system: y0 + 2 y1 = 3, y0 + y1 = 2 => y0 = 1, y1 = 1.
    let mut b = lp::Builder::new();
    let x = b.add_bounded(0, 10).unwrap();
    let y = b.add_bounded(0, 10).unwrap();
    let r0 = b.add_ge([(x, 1), (y, 1)], 4).unwrap();
    let r1 = b.add_ge([(x, 2), (y, 1)], 5).unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 3), (y, 2)])
        .unwrap();

    let mut solver = b.build().unwrap();
    let out = solver.solve().unwrap();
    assert_eq!(out.status(), lp::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(9)));
    assert_eq!(out.bound(), Some(&exact::Rational::from(9)));
    assert_eq!(out.primal(x), Some(&exact::Rational::from(1)));
    assert_eq!(out.primal(y), Some(&exact::Rational::from(3)));
    assert_eq!(out.dual(r0), Some(&exact::Rational::from(1)));
    assert_eq!(out.dual(r1), Some(&exact::Rational::from(1)));
    assert_eq!(out.reduced_cost(x), Some(&exact::Rational::from(0)));
    assert_eq!(out.reduced_cost(y), Some(&exact::Rational::from(0)));

    // Tighten x >= 2 under a mark and warm-solve: x = 2, y = 2 => obj = 10.
    let m1 = solver.mark();
    assert_eq!(solver.tighten_lower(x, 2).unwrap(), lp::Tightened::Applied);
    assert_eq!(
        solver.bounds(x),
        Some(model::Bounds::between(2, 10).unwrap())
    );
    let out2 = solver.solve().unwrap();
    assert_eq!(out2.status(), lp::Status::Optimal);
    assert_eq!(out2.objective(), Some(&exact::Rational::from(10)));
    assert_eq!(out2.primal(x), Some(&exact::Rational::from(2)));
    assert_eq!(out2.primal(y), Some(&exact::Rational::from(2)));
    // Shadow price of r0 is 2, reduced cost of x is 3 - 2 = 1.
    assert_eq!(out2.dual(r0), Some(&exact::Rational::from(2)));
    assert_eq!(out2.dual(r1), Some(&exact::Rational::from(0)));
    assert_eq!(out2.reduced_cost(x), Some(&exact::Rational::from(1)));

    // Nested mark: tighten y <= 1 => x >= 2, y <= 1, x+y>=4 still feasible at x=3, y=1 (obj=11).
    let m2 = solver.mark();
    assert_eq!(solver.tighten_upper(y, 1).unwrap(), lp::Tightened::Applied);
    let out3 = solver.solve().unwrap();
    assert_eq!(out3.status(), lp::Status::Optimal);
    assert_eq!(out3.objective(), Some(&exact::Rational::from(11)));

    // Append permanent cut x <= 2 via add_le => now x=2, y<=1 => x+y<=3 < 4 => Infeasible + Farkas!
    let _cut = solver.add_le([(x, 1)], 2).unwrap();
    assert_eq!(solver.num_rows(), 3);
    let inf = solver.solve().unwrap();
    assert_eq!(inf.status(), lp::Status::Infeasible);
    let farkas = inf.farkas().unwrap();
    assert!(farkas.margin() > &exact::Rational::from(0));
    assert!(!farkas.multipliers().is_empty());

    // Undo m2 (restores y <= 10, keeps permanent cut x <= 2): optimal returns to x=2, y=2, obj=10.
    solver.undo(m2).unwrap();
    let after_m2 = solver.solve().unwrap();
    assert_eq!(after_m2.status(), lp::Status::Optimal);
    assert_eq!(after_m2.objective(), Some(&exact::Rational::from(10)));

    // Undo m1 (restores x >= 0, keeps permanent cut x <= 2): optimal returns to x=1, y=3, obj=9.
    solver.undo(m1).unwrap();
    let after_m1 = solver.solve().unwrap();
    assert_eq!(after_m1.status(), lp::Status::Optimal);
    assert_eq!(after_m1.objective(), Some(&exact::Rational::from(9)));
}

#[test]
fn incremental_lp_unbounded_ray_and_exact_decimal_input() {
    let mut b = lp::Builder::new();
    let x = b.add_nonnegative().unwrap();
    let y = b.add_free().unwrap();
    // 0.5*x - 0.5*y <= 1.0  <=>  x - y <= 2
    b.add_le(
        [
            (x, exact::Decimal::from_str("0.5").unwrap()),
            (y, exact::Decimal::from_str("-0.5").unwrap()),
        ],
        exact::Decimal::from_str("1.0").unwrap(),
    )
    .unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 1), (y, 1)])
        .unwrap();

    let mut solver = b.build().unwrap();
    let out = solver.solve().unwrap();
    assert_eq!(out.status(), lp::Status::Unbounded);
    let ray = out.ray().unwrap();
    let dx = ray.get(x).unwrap_or(0);
    let dy = ray.get(y).unwrap_or(0);
    assert!(dx >= 0);
    assert!(dx - dy <= 0);
    assert!(dx + dy > 0);
}

#[test]
fn incremental_lp_error_paths_and_pivot_limit() {
    let mut b = lp::Builder::new();
    let _x = b.add_bounded(0, 5).unwrap();
    assert_eq!(b.add_le([], 5), Err(lp::Error::EmptyRow));
    assert!(matches!(b.build(), Err(lp::Error::NoObjective)));

    let mut b2 = lp::Builder::new();
    let v = b2.add_bounded(2, 5).unwrap();
    b2.set_objective(model::Sense::Minimize, [(v, 1)]).unwrap();
    let mut s = b2.build().unwrap();
    assert_eq!(s.tighten_lower(v, 1), Err(lp::Error::WidensBound));
    assert_eq!(s.tighten_lower(v, 6).unwrap(), lp::Tightened::Empty);

    let mark = s.mark();
    s.undo(mark).unwrap();
    // A second solver's mark must fail as stale/foreign.
    let mut b3 = lp::Builder::new();
    let w = b3.add_bounded(0, 1).unwrap();
    b3.set_objective(model::Sense::Minimize, [(w, 1)]).unwrap();
    let other = b3.build().unwrap();
    assert_eq!(s.undo(other.mark()), Err(lp::Error::StaleMark));
}

#[test]
fn free_side_tighten_past_and_at_steering_span_and_add_row_work_soundly() {
    // Default steering span on small data is 1_000_000.
    let span: i64 = 1_000_000;

    // (a) tighten_lower past steering span must apply, not return Empty.
    let mut b = lp::Builder::new();
    let y = b.add_var(model::Bounds::nonnegative()).unwrap();
    b.set_objective(model::Sense::Minimize, [(y, 1)]).unwrap();
    let mut s = b.build().unwrap();
    let m0 = s.mark();
    assert_eq!(
        s.tighten_lower(y, span + 1).unwrap(),
        lp::Tightened::Applied
    );
    assert_eq!(
        s.bounds(y),
        Some(model::Bounds::at_least(span + 1).unwrap())
    );
    let out = s.solve().unwrap();
    assert_eq!(out.status(), lp::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(span + 1)));
    s.undo(m0).unwrap();
    assert_eq!(s.bounds(y), Some(model::Bounds::nonnegative()));

    // (b) tighten_upper past steering span must apply, not return WidensBound.
    assert_eq!(
        s.tighten_upper(y, span + 5).unwrap(),
        lp::Tightened::Applied
    );
    assert_eq!(
        s.bounds(y),
        Some(model::Bounds::between(0, span + 5).unwrap())
    );
    s.undo(m0).unwrap();

    // (c) tighten_upper AT exact steering span must mark upper finite and block recession rays.
    let mut b_max = lp::Builder::new();
    let z = b_max.add_var(model::Bounds::nonnegative()).unwrap();
    b_max
        .set_objective(model::Sense::Maximize, [(z, 1)])
        .unwrap();
    let mut s_max = b_max.build().unwrap();
    assert_eq!(
        s_max.tighten_upper(z, span).unwrap(),
        lp::Tightened::Applied
    );
    assert_eq!(
        s_max.bounds(z),
        Some(model::Bounds::between(0, span).unwrap())
    );
    let out_max = s_max.solve().unwrap();
    assert_eq!(out_max.status(), lp::Status::Optimal);
    assert_eq!(out_max.objective(), Some(&exact::Rational::from(span)));

    // (d) add_row requiring y >= span + 1 on [0, +inf) must expand steering box instead of failing.
    let mut b_row = lp::Builder::new();
    let w = b_row.add_var(model::Bounds::nonnegative()).unwrap();
    b_row
        .set_objective(model::Sense::Minimize, [(w, 1)])
        .unwrap();
    let mut s_row = b_row.build().unwrap();
    let _r = s_row.add_ge([(w, 1)], span + 1).unwrap();
    let out_row = s_row.solve().unwrap();
    assert_eq!(out_row.status(), lp::Status::Optimal, "out_row={out_row:?}");
    assert_eq!(out_row.objective(), Some(&exact::Rational::from(span + 1)));
    // Genuinely unreachable row (w <= -1 on w >= 0) still fails cleanly.
    assert_eq!(s_row.add_le([(w, 1)], -1), Err(lp::Error::UnreachableRow));
}

#[test]
fn nonbasic_free_and_half_bounded_columns_in_coupled_rows_solve_optimally() {
    // min y s.t. x + y >= 10, y >= 1, x free (doubly free).
    let mut b_free = lp::Builder::new();
    let x = b_free.add_var(model::Bounds::free()).unwrap();
    let y = b_free.add_var(model::Bounds::nonnegative()).unwrap();
    b_free.add_ge([(x, 1), (y, 1)], 10).unwrap();
    b_free.add_ge([(y, 1)], 1).unwrap();
    b_free
        .set_objective(model::Sense::Minimize, [(y, 1)])
        .unwrap();
    let mut s_free = b_free.build().unwrap();
    let out_free = s_free.solve().unwrap();
    assert_eq!(out_free.status(), lp::Status::Optimal);
    assert_eq!(out_free.objective(), Some(&exact::Rational::from(1)));

    // min y s.t. x + y >= 10, y >= 1, x >= 0 (single-sided free upper).
    let mut b_half = lp::Builder::new();
    let xh = b_half.add_var(model::Bounds::nonnegative()).unwrap();
    let yh = b_half.add_var(model::Bounds::nonnegative()).unwrap();
    b_half.add_ge([(xh, 1), (yh, 1)], 10).unwrap();
    b_half.add_ge([(yh, 1)], 1).unwrap();
    b_half
        .set_objective(model::Sense::Minimize, [(yh, 1)])
        .unwrap();
    let mut s_half = b_half.build().unwrap();
    let out_half = s_half.solve().unwrap();
    assert_eq!(out_half.status(), lp::Status::Optimal);
    assert_eq!(out_half.objective(), Some(&exact::Rational::from(1)));
}

#[test]
fn pure_lp_auto_dispatch_is_prefix_deterministic_with_time_limit() {
    let mut b = model::Builder::new();
    let x = b
        .add_var(
            model::Bounds::between(0, 100).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let y = b
        .add_var(
            model::Bounds::between(0, 100).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    b.add_ge([(x, 1), (y, 1)], 10).unwrap();
    b.add_ge([(x, 2), (y, 1)], 15).unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 3), (y, 2)])
        .unwrap();
    let mdl = b.build().unwrap();

    struct EventLog(Vec<&'static str>);
    impl solve::Observer for EventLog {
        fn on_event(&mut self, event: &solve::ProgressEvent) {
            let tag = match event {
                solve::ProgressEvent::LevelStarted { .. } => "start",
                solve::ProgressEvent::Incumbent { .. } => "inc",
                solve::ProgressEvent::Bound { .. } => "bnd",
                solve::ProgressEvent::LevelFinished { .. } => "finish",
                _ => "other",
            };
            self.0.push(tag);
        }
    }

    let mut log_a = EventLog(Vec::new());
    let out_a = mdl
        .solve_with_observer(&options::Options::default(), &mut log_a)
        .unwrap();

    let mut opts_timed = options::Options::default();
    opts_timed.limits.time_limit = Some(options::TimeLimit::from_secs(60).unwrap());
    let mut log_b = EventLog(Vec::new());
    let out_b = mdl.solve_with_observer(&opts_timed, &mut log_b).unwrap();

    assert_eq!(out_a.status(), solve::Status::Optimal);
    assert_eq!(out_a.status(), out_b.status());
    assert_eq!(out_a.objective(), out_b.objective());
    assert_eq!(out_a.stats(), out_b.stats());
    assert_eq!(log_a.0, log_b.0);
    assert_eq!(log_a.0.iter().filter(|&&t| t == "start").count(), 1);
    assert_eq!(log_a.0.iter().filter(|&&t| t == "finish").count(), 1);
}

#[test]
fn model_into_lp_solver_lowers_pure_lp_with_offset_and_rejects_milp() {
    let mut b = model::Builder::new();
    let x = b.add_continuous(0, 10).unwrap();
    let y = b.add_nonnegative_continuous().unwrap();
    let r = b.add_ge([(x, 1), (y, 1)], 4).unwrap();
    b.set_objective_with_offset(model::Sense::Minimize, [(x, 3), (y, 2)], 5)
        .unwrap();
    let mdl = b.build().unwrap();

    let mut solver = mdl.to_lp_solver().unwrap();
    let lx = solver.var_for(x).unwrap();
    let ly = solver.var_for(y).unwrap();
    let lr = solver.row_for(r).unwrap();

    let out = solver.solve().unwrap();
    assert_eq!(out.status(), lp::Status::Optimal);
    // x = 0, y = 4 => 0 + 8 + 5 = 13.
    assert_eq!(out.objective(), Some(&exact::Rational::from(13)));
    assert_eq!(out.primal(lx), Some(&exact::Rational::from(0)));
    assert_eq!(out.primal(ly), Some(&exact::Rational::from(4)));
    assert_eq!(out.dual(lr), Some(&exact::Rational::from(2)));

    // Add a cut x <= 2 incrementally and re-solve warm-started.
    solver.add_le([(lx, 1)], 2).unwrap();
    let out2 = solver.solve().unwrap();
    assert_eq!(out2.status(), lp::Status::Optimal);
    assert_eq!(out2.objective(), Some(&exact::Rational::from(13)));

    // Consuming into_lp_solver works identically for Maximize with offset.
    let mut b_max = model::Builder::new();
    let u = b_max.add_continuous(0, 3).unwrap();
    b_max
        .set_objective_with_offset(model::Sense::Maximize, [(u, 4)], 10)
        .unwrap();
    let mut s_max = b_max.build().unwrap().into_lp_solver().unwrap();
    let out_max = s_max.solve().unwrap();
    assert_eq!(out_max.status(), lp::Status::Optimal);
    assert_eq!(out_max.objective(), Some(&exact::Rational::from(22)));

    // MILP models are rejected cleanly with NotPureLp.
    let mut b_int = model::Builder::new();
    let k = b_int.add_binary().unwrap();
    b_int
        .set_objective(model::Sense::Minimize, [(k, 1)])
        .unwrap();
    assert!(matches!(
        b_int.build().unwrap().into_lp_solver(),
        Err(lp::Error::NotPureLp { .. })
    ));
}

#[test]
fn wide_row_spread_pure_lp_solves_via_model_and_lp_solver() {
    // Pure LP with row coefficient spreads well above 4 binary exponents (2^14 and 2^18),
    // exercising equilibrated scaling on both direct_lp (Model::solve) and lp::Solver.
    let mut mdl = model::Builder::new();
    let x0 = mdl.add_continuous(0, 10_000).unwrap();
    let x1 = mdl.add_continuous(0, 10_000).unwrap();
    let x2 = mdl.add_continuous(0, 10_000).unwrap();
    let x3 = mdl.add_continuous(0, 10_000).unwrap();

    mdl.add_ge([(x0, 16_384), (x1, 1)], 32_771).unwrap();
    mdl.add_le([(x1, 1), (x2, 16_384)], 49_155).unwrap();
    mdl.add_ge([(x2, 262_144), (x3, 1)], 786_436).unwrap();
    mdl.add_ge([(x0, 1), (x1, 1), (x2, 1), (x3, 1)], 12)
        .unwrap();
    mdl.add_le([(x0, 1), (x3, -1)], -2).unwrap();
    mdl.set_objective(
        model::Sense::Minimize,
        [(x0, 16_386), (x1, 2), (x2, 229_379), (x3, 5)],
    )
    .unwrap();

    let built = mdl.build().unwrap();
    let out = built.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(720_935)));
    assert_eq!(out.stats().tree.nodes, 0);

    let mut lp_solver = built.into_lp_solver().unwrap();
    let lp_out = lp_solver.solve().unwrap();
    assert_eq!(lp_out.status(), lp::Status::Optimal);
    assert_eq!(lp_out.objective(), Some(&exact::Rational::from(720_935)));
}

#[test]
fn direct_lp_presolve_reduces_and_postsolves_exact_optimum_with_offset() {
    let mut mdl = model::Builder::new();
    let fixed = mdl.add_continuous(3, 3).unwrap();
    let free = mdl
        .add_var(model::Bounds::free(), model::VarKind::Continuous)
        .unwrap();
    let p1 = mdl.add_continuous(0, 5).unwrap();
    let p2 = mdl.add_continuous(0, 5).unwrap();
    let mut extras = Vec::new();
    for _ in 0..16 {
        extras.push(mdl.add_continuous(0, 10).unwrap());
    }
    // free + 2*p1 + 2*p2 = 10; fixed = 3; extras[i] >= 1 (16 singleton rows)
    mdl.add_eq([(free, 1), (p1, 2), (p2, 2)], 10).unwrap();
    mdl.add_ge([(p1, 1), (p2, 1)], 3).unwrap();
    for &ex in &extras {
        mdl.add_ge([(ex, 1), (fixed, 1)], 4).unwrap();
    }
    // Redundant row over p1 + p2 <= 100
    mdl.add_le([(p1, 1), (p2, 1)], 100).unwrap();

    let mut obj = vec![(fixed, 10), (free, 3), (p1, 10), (p2, 10)];
    for &ex in &extras {
        obj.push((ex, 2));
    }
    mdl.set_objective_with_offset(model::Sense::Minimize, obj, 5)
        .unwrap();
    let built = mdl.build().unwrap();
    let out = built.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    // fixed=3 (30) + free=4,p1+p2=3 (12+30? 3*4 + 10*3 = 42) + 16*(2*1) (32) + offset(5) = 109
    assert_eq!(out.objective(), Some(&exact::Rational::from(109)));
    assert_eq!(out.bound(), Some(&exact::Rational::from(109)));
    assert_eq!(out.stats().tree.nodes, 0);
}

#[test]
fn pure_lp_auto_dispatch_honors_tight_work_budget_within_one_chunk() {
    let mut mdl = model::Builder::new();
    let x0 = mdl.add_continuous(0, 10_000).unwrap();
    let x1 = mdl.add_continuous(0, 10_000).unwrap();
    let x2 = mdl.add_continuous(0, 10_000).unwrap();
    let x3 = mdl.add_continuous(0, 10_000).unwrap();

    mdl.add_ge([(x0, 16_384), (x1, 1)], 32_771).unwrap();
    mdl.add_le([(x1, 1), (x2, 16_384)], 49_155).unwrap();
    mdl.add_ge([(x2, 262_144), (x3, 1)], 786_436).unwrap();
    mdl.add_ge([(x0, 1), (x1, 1), (x2, 1), (x3, 1)], 12)
        .unwrap();
    mdl.set_objective(
        model::Sense::Minimize,
        [(x0, 16_386), (x1, 2), (x2, 229_379), (x3, 5)],
    )
    .unwrap();

    let built = mdl.build().unwrap();
    let opts =
        options::Options::default().with_budget(options::Budget::Units(options::work_units!(1)));
    let out = built.solve(&opts).unwrap();
    assert_eq!(out.stop_reason(), solve::StopReason::WorkLimit);
    assert_eq!(out.status(), solve::Status::Unknown);
}

#[test]
fn lp_builder_add_range_and_scalar_inference_with_rational_decimal_and_int() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    let mut b = lp::Builder::new();
    let x = b.add_bounded(0, 10).unwrap();
    let y = b.add_bounded(0, 10).unwrap();

    // Empty-iterator integer literal inference: `0 * vars <= 5` -> EmptyRow.
    assert_eq!(b.add_le([], 5), Err(lp::Error::EmptyRow));
    assert_eq!(b.add_ge([], 0), Err(lp::Error::EmptyRow));
    assert_eq!(b.add_eq([], 0), Err(lp::Error::EmptyRow));
    assert_eq!(b.add_range([], 0, 1), Err(lp::Error::EmptyRow));

    // Decimal range: 1.5 <= 0.5*x + 0.5*y <= 4.0  <=>  3 <= x + y <= 8.
    b.add_range([(x, dec("0.5")), (y, dec("0.5"))], dec("1.5"), dec("4.0"))
        .unwrap();
    // Rational range: 2/3 <= (1/3)*x <= 2  <=>  2 <= x <= 6.
    b.add_range([(x, rat(1, 3))], rat(2, 3), rat(2, 1)).unwrap();
    // Integer literal inference on non-empty iterator: x + y >= 4.
    b.add_ge([(x, 1), (y, 1)], 4).unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 1), (y, 3)])
        .unwrap();

    let mut solver = b.build().unwrap();
    // Empty-iterator integer literal inference on incremental lp::Solver.
    assert_eq!(solver.add_le([], 5), Err(lp::Error::EmptyRow));
    assert_eq!(solver.add_range([], 0, 1), Err(lp::Error::EmptyRow));

    let first = solver.solve().unwrap();
    assert_eq!(first.status(), lp::Status::Optimal);
    // x = 4, y = 0 => obj = 4.
    assert_eq!(first.objective(), Some(&exact::Rational::from(4)));

    // Incremental Rational & Decimal rows via unified methods.
    solver.add_le([(x, dec("0.5"))], dec("1.5")).unwrap(); // x <= 3
    let second = solver.solve().unwrap();
    assert_eq!(second.status(), lp::Status::Optimal);
    // x = 3, y = 1 => obj = 3 + 3 = 6.
    assert_eq!(second.objective(), Some(&exact::Rational::from(6)));
}

#[test]
fn model_to_lp_solver_rejects_fractional_objective_and_offset() {
    let mut b_coeff = model::Builder::new();
    let x = b_coeff.add_continuous(0, 5).unwrap();
    b_coeff.add_ge([(x, 1)], 1).unwrap();
    b_coeff
        .set_objective(
            model::Sense::Minimize,
            [(x, exact::Rational::new(1, 2).unwrap())],
        )
        .unwrap();
    let mdl_coeff = b_coeff.build().unwrap();
    assert!(matches!(
        mdl_coeff.to_lp_solver(),
        Err(lp::Error::NotPureLp { .. })
    ));

    let mut b_off = model::Builder::new();
    let y = b_off.add_continuous(0, 5).unwrap();
    b_off.add_ge([(y, 1)], 1).unwrap();
    b_off
        .set_objective_with_offset(
            model::Sense::Minimize,
            [(y, exact::Decimal::from_i64(2))],
            exact::Decimal::from_str("0.5").unwrap(),
        )
        .unwrap();
    let mdl_off = b_off.build().unwrap();
    assert!(matches!(
        mdl_off.to_lp_solver(),
        Err(lp::Error::NotPureLp { .. })
    ));
}
