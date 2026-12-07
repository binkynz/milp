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
fn model_to_lp_solver_lowers_fractional_objective_and_offset() {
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
    let mut s_coeff = mdl_coeff.to_lp_solver().unwrap();
    let out_coeff = s_coeff.solve().unwrap();
    assert_eq!(out_coeff.status(), lp::Status::Optimal);
    assert_eq!(
        out_coeff.objective(),
        Some(&exact::Rational::new(1, 2).unwrap())
    );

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
    let mut s_off = mdl_off.to_lp_solver().unwrap();
    let out_off = s_off.solve().unwrap();
    assert_eq!(out_off.status(), lp::Status::Optimal);
    assert_eq!(
        out_off.objective(),
        Some(&exact::Rational::new(5, 2).unwrap())
    );
}

#[test]
fn lp_full_scalar_parity_duals_reduced_costs_farkas_and_rays() {
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();

    // Case 1 (Maximize):
    //   x in [0.5, 3.0] (s_x = 2)
    //   y in [0, 2.5]   (s_y = 2)
    //   r0: 0.5*x + 0.5*y <= 2.0  (alpha_0 = 4 -> x' + y' <= 8? No: (0.5/2)x' + (0.5/2)y' <= 2 => x' + y' <= 8, alpha_0 = 4)
    //   max z = (1/3)*x + (2/3)*y + 1/5
    // Optimum: maximize y first (higher obj coeff), so y = 2.5, x = 1.5 (since x+y <= 4),
    //   z = (1/3)*(3/2) + (2/3)*(5/2) + 1/5 = 1/2 + 5/3 + 1/5 = 71/30.
    // Dual: r0 is tight (x+y=4), y is at upper bound 2.5, x is strictly interior (1.5 in (0.5, 3.0)).
    //   So reduced_cost(x) = 0 => y_0 * 0.5 = 1/3 => y_0 = 2/3!
    //   And reduced_cost(y) = 2/3 - 0.5*(2/3) = 1/3!
    let mut b_max = lp::Builder::new();
    let x = b_max.add_bounded(dec("0.5"), dec("3.0")).unwrap();
    let y = b_max.add_bounded(rat(0, 1), rat(5, 2)).unwrap();
    let r0 = b_max
        .add_le([(x, dec("0.5")), (y, dec("0.5"))], dec("2.0"))
        .unwrap();
    b_max
        .set_objective_with_offset(
            model::Sense::Maximize,
            [(x, rat(1, 3)), (y, rat(2, 3))],
            rat(1, 5),
        )
        .unwrap();
    let mut s_max = b_max.build().unwrap();
    let out_max = s_max.solve().unwrap();
    assert_eq!(out_max.status(), lp::Status::Optimal);
    assert_eq!(out_max.objective(), Some(&rat(71, 30)));
    assert_eq!(out_max.bound(), Some(&rat(71, 30)));
    assert_eq!(out_max.primal(x), Some(&rat(3, 2)));
    assert_eq!(out_max.primal(y), Some(&rat(5, 2)));
    assert_eq!(out_max.dual(r0), Some(&rat(2, 3)));
    assert_eq!(out_max.reduced_cost(x), Some(&exact::Rational::zero()));
    assert_eq!(out_max.reduced_cost(y), Some(&rat(1, 3)));

    // Append infeasible cut x >= 2.0 (now x >= 2, y >= 0, wait: make x + y >= 5.0 so it conflicts with r0: 0.5*x + 0.5*y <= 2.0)
    let r1 = s_max.add_ge([(x, 1), (y, 1)], 5).unwrap();
    let inf_max = s_max.solve().unwrap();
    assert_eq!(inf_max.status(), lp::Status::Infeasible);
    let farkas = inf_max.farkas().unwrap();
    assert!(farkas.margin() > &exact::Rational::zero());
    // Verify unscaled Farkas multipliers: V_0 * 0.5 + V_1 * 1 == 0 on x & y (since both appear),
    // actually let's verify exact Farkas signs and combination on original matrix:
    // r0 is <= 2.0 (so V_0 <= 0), r1 is >= 5 (so V_1 >= 0).
    let mut v0 = exact::Rational::zero();
    let mut v1 = exact::Rational::zero();
    for (row, mult) in farkas.multipliers() {
        if *row == r0 {
            v0 = mult.clone();
        } else if *row == r1 {
            v1 = mult.clone();
        }
    }
    assert!(v0 < exact::Rational::zero());
    assert!(v1 > exact::Rational::zero());
    // Both x and y have coeff 0.5 in r0 and 1 in r1, and bounded, so at least one bound holds:
    // specifically V_0 * 0.5 + V_1 = 0 when interior, or contradiction margin matches unscaled RHS:
    // -V_0 * 2.0 <= V_1 * 5 => V_1 * 5 + V_0 * 2 = 0? No, for V_0 * 0.5 + V_1 = 0 => V_0 = -2 V_1,
    // then V_0 * 2 + V_1 * 5 = V_1 > 0!
    assert_eq!(
        v0.to_f64_lossy() * 2.0 + v1.to_f64_lossy() * 5.0,
        farkas.margin().to_f64_lossy()
    );

    // Case 2 (Minimize with fractional bounds + Minimize objective scaling + offset):
    //   u in [0.25, 2.0] (s_u = 4)
    //   v in [0.5, 4.0]  (s_v = 2)
    //   r0: (1/4)*u + (1/2)*v >= 1  => u + 2v >= 4
    //   min z = (1/2)*u + (3/2)*v - 1/4
    // At u = 2.0, v = 1.0: obj = 1 + 3/2 - 1/4 = 9/4.
    //Wait: u=2, v=1 -> 1 + 1.5 = 2.5. At u=0.25, v=1.875 -> 0.125 + 2.8125 = 2.9375.
    // So u = 2.0 (at upper bound!), v = 1.0 (interior), r0 tight!
    // Dual: y_0 * (1/2) = 3/2 => y_0 = 3.
    // Reduced cost: rc(u) = 1/2 - 3*(1/4) = -1/4; rc(v) = 0.
    let mut b_min = lp::Builder::new();
    let u = b_min.add_bounded(dec("0.25"), dec("2.0")).unwrap();
    let v = b_min.add_bounded(rat(1, 2), rat(4, 1)).unwrap();
    let row_min = b_min
        .add_ge([(u, rat(1, 4)), (v, rat(1, 2))], rat(1, 1))
        .unwrap();
    b_min
        .set_objective_with_offset(
            model::Sense::Minimize,
            [(u, rat(1, 2)), (v, rat(3, 2))],
            rat(-1, 4),
        )
        .unwrap();
    let mut s_min = b_min.build().unwrap();
    let out_min = s_min.solve().unwrap();
    assert_eq!(out_min.status(), lp::Status::Optimal);
    assert_eq!(out_min.objective(), Some(&rat(9, 4)));
    assert_eq!(out_min.primal(u), Some(&rat(2, 1)));
    assert_eq!(out_min.primal(v), Some(&rat(1, 1)));
    assert_eq!(out_min.dual(row_min), Some(&rat(3, 1)));
    assert_eq!(out_min.reduced_cost(u), Some(&rat(-1, 4)));
    assert_eq!(out_min.reduced_cost(v), Some(&exact::Rational::zero()));

    // Case 3 (Unbounded Ray with s_x != 1, s_y != 1):
    //   x >= 0.5 (s_x = 2), y >= 1/3 (s_y = 3), x - 2*y == 0, max x + y
    //   Along ray: dx = 2*dy > 0 -> exact ratio dx / dy = 2!
    let mut b_ray = lp::Builder::new();
    let rx = b_ray
        .add_var(model::Bounds::at_least(dec("0.5")).unwrap())
        .unwrap();
    let ry = b_ray
        .add_var(model::Bounds::at_least(rat(1, 3)).unwrap())
        .unwrap();
    b_ray.add_eq([(rx, 1), (ry, -2)], 0).unwrap();
    b_ray
        .set_objective(model::Sense::Maximize, [(rx, 1), (ry, 1)])
        .unwrap();
    let mut s_ray = b_ray.build().unwrap();
    let out_ray = s_ray.solve().unwrap();
    assert_eq!(out_ray.status(), lp::Status::Unbounded);
    let ray = out_ray.ray().unwrap();
    let dx = ray.get_rational(rx).unwrap();
    let dy = ray.get_rational(ry).unwrap();
    assert!(dy.is_positive());
    assert_eq!(dx.checked_div(dy), Some(rat(2, 1)));
    assert_eq!(ray.get(rx), Some(2));
    assert_eq!(ray.get(ry), Some(1));
}

#[test]
fn lp_solver_fractional_tighten_bounds_rational_and_mark_undo_across_rescale() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    let mut b = lp::Builder::new();
    let x = b.add_bounded(0, 10).unwrap();
    let y = b.add_bounded(0, 10).unwrap();
    let r0 = b.add_ge([(x, 1), (y, 1)], 4).unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 3), (y, 2)])
        .unwrap();
    let mut s = b.build().unwrap();

    assert_eq!(s.bounds(x), Some(model::Bounds::between(0, 10).unwrap()));
    assert_eq!(
        s.bounds_rational(x),
        Some(model::Bounds::between(rat(0, 1), rat(10, 1)).unwrap())
    );

    // Mark before fractional tighten (triggers s_x rescale from 1 -> 2).
    let m0 = s.mark();
    assert_eq!(
        s.tighten_lower(x, dec("2.5")).unwrap(),
        lp::Tightened::Applied
    );
    // bounds() returns None when endpoint is fractional; bounds_rational() is exact.
    assert_eq!(s.bounds(x), None);
    assert_eq!(
        s.bounds_rational(x),
        Some(model::Bounds::between(rat(5, 2), rat(10, 1)).unwrap())
    );
    // WidensBound, Unchanged, Empty checks in rational space:
    assert_eq!(s.tighten_lower(x, dec("2.0")), Err(lp::Error::WidensBound));
    assert_eq!(
        s.tighten_lower(x, rat(5, 2)).unwrap(),
        lp::Tightened::Unchanged
    );
    assert_eq!(
        s.tighten_lower(x, dec("10.5")).unwrap(),
        lp::Tightened::Empty
    );

    let out1 = s.solve().unwrap();
    assert_eq!(out1.status(), lp::Status::Optimal);
    // x = 2.5, y = 1.5 => obj = 7.5 + 3.0 = 10.5 = 21/2.
    assert_eq!(out1.objective(), Some(&rat(21, 2)));
    assert_eq!(out1.primal(x), Some(&rat(5, 2)));
    assert_eq!(out1.primal(y), Some(&rat(3, 2)));
    assert_eq!(out1.dual(r0), Some(&rat(2, 1)));
    assert_eq!(out1.reduced_cost(x), Some(&rat(1, 1)));
    let pivots_after_1 = s.pivots();
    assert!(pivots_after_1 > 0);

    // Nested mark after rescale + permanent cut x <= 3.5 + second tighten x >= 3.0.
    let m1 = s.mark();
    let _cut = s
        .add_le([(x, exact::Decimal::from_i64(1))], dec("3.5"))
        .unwrap();
    assert_eq!(s.tighten_lower(x, 3).unwrap(), lp::Tightened::Applied);
    assert_eq!(s.bounds(x), Some(model::Bounds::between(3, 10).unwrap()));
    let out2 = s.solve().unwrap();
    assert_eq!(out2.status(), lp::Status::Optimal);
    // x = 3, y = 1 => obj = 9 + 2 = 11.
    assert_eq!(out2.objective(), Some(&rat(11, 1)));
    assert!(s.pivots() >= pivots_after_1);

    // Undo m1 (same scale_gen): restores x >= 2.5 while keeping cut x <= 3.5.
    s.undo(m1).unwrap();
    assert_eq!(
        s.bounds_rational(x),
        Some(model::Bounds::between(rat(5, 2), rat(10, 1)).unwrap())
    );
    // m1 is now stale after undo(m1) popped? No, undo(m1) keeps m1 at top, undo(m0) pops m1.
    let out3 = s.solve().unwrap();
    assert_eq!(out3.objective(), Some(&rat(21, 2)));

    // Undo m0 (crosses rescale rebuild): restores x >= 0 while keeping permanent cut x <= 3.5.
    s.undo(m0).unwrap();
    assert_eq!(s.bounds(x), Some(model::Bounds::between(0, 10).unwrap()));
    assert_eq!(s.undo(m1), Err(lp::Error::StaleMark));
    let out4 = s.solve().unwrap();
    assert_eq!(out4.status(), lp::Status::Optimal);
    // x = 0, y = 4 => obj = 8.
    assert_eq!(out4.objective(), Some(&rat(8, 1)));
}

#[test]
fn model_to_lp_solver_with_fractional_bounds_rows_objective_and_offset() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    let mut b = model::Builder::new();
    let x = b.add_continuous(dec("0.5"), dec("2.5")).unwrap();
    let y = b.add_continuous(rat(1, 3), rat(4, 3)).unwrap();
    let r = b
        .add_le([(x, dec("0.5")), (y, dec("1.5"))], dec("2.5"))
        .unwrap();
    b.set_objective_with_offset(
        model::Sense::Maximize,
        [(x, rat(2, 3)), (y, rat(1, 2))],
        rat(1, 4),
    )
    .unwrap();
    let mdl = b.build().unwrap();

    let model_out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(model_out.status(), solve::Status::Optimal);

    let mut lp_solver = mdl.clone().into_lp_solver().unwrap();
    let lx = lp_solver.var_for(x).unwrap();
    let ly = lp_solver.var_for(y).unwrap();
    let lr = lp_solver.row_for(r).unwrap();
    let lp_out = lp_solver.solve().unwrap();
    assert_eq!(lp_out.status(), lp::Status::Optimal);
    assert_eq!(lp_out.objective(), model_out.objective());
    assert_eq!(lp_out.primal(lx), model_out.solution().unwrap().value(x));
    assert_eq!(lp_out.primal(ly), model_out.solution().unwrap().value(y));
    assert!(lp_out.dual(lr).is_some());
}

#[test]
fn lp_builder_decimal_objectives_and_from_model_with_duals_reduced_costs_ray_and_scalar_cuts() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();

    // 1. lp::Builder with Decimal objectives (Minimize + Maximize + offsets) and all fractional bound shapes.
    //   x in [0.5, 3.5] (Decimal)
    //   y >= 0.25       (Decimal at_least)
    //   f == 0.5        (Decimal fixed)
    //   r0: 0.5*x + y <= 3.0
    //   Maximize: 0.4*x + 0.6*y + 0.1*f + 0.2
    //   With f = 0.5: x in [0.5, 3.5], y >= 0.25, y <= 3.0 - 0.5*x.
    //   Since y has higher objective coeff (0.6 > 0.4 * 2? Wait: at x=0.5, y=2.75 => 0.2 + 1.65 = 1.85;
    //   at x=3.5, y=1.25 => 1.4 + 0.75 = 2.15!).
    //   Wait: check slope of 0.4*x + 0.6*(3.0 - 0.5*x) = 1.8 + 0.1*x => increasing in x!
    //   So x = 3.5 (at upper bound!), y = 1.25 (interior, y >= 0.25), r0 tight!
    //   obj = 0.4*(3.5) + 0.6*(1.25) + 0.1*(0.5) + 0.2 = 1.4 + 0.75 + 0.05 + 0.2 = 2.4 = 12/5.
    //   Dual: y_0 * 1 = 0.6 => y_0 = 3/5.
    //   rc(x) = 0.4 - 0.5*(3/5) = 2/5 - 3/10 = 1/10.
    //   rc(y) = 0, rc(f) = 1/10.
    let mut b_max = lp::Builder::new();
    let x = b_max.add_bounded(dec("0.5"), dec("3.5")).unwrap();
    let y = b_max
        .add_var(model::Bounds::at_least(dec("0.25")).unwrap())
        .unwrap();
    let f = b_max
        .add_var(model::Bounds::fixed(dec("0.5")).unwrap())
        .unwrap();
    let r0 = b_max
        .add_le([(x, dec("0.5")), (y, dec("1.0"))], dec("3.0"))
        .unwrap();
    b_max
        .set_objective_with_offset(
            model::Sense::Maximize,
            [(x, dec("0.4")), (y, dec("0.6")), (f, dec("0.1"))],
            dec("0.2"),
        )
        .unwrap();
    let mut s_max = b_max.build().unwrap();
    let out_max = s_max.solve().unwrap();
    assert_eq!(out_max.status(), lp::Status::Optimal);
    assert_eq!(out_max.objective(), Some(&rat(12, 5)));
    assert_eq!(out_max.bound(), Some(&rat(12, 5)));
    assert_eq!(out_max.primal(x), Some(&rat(7, 2)));
    assert_eq!(out_max.primal(y), Some(&rat(5, 4)));
    assert_eq!(out_max.primal(f), Some(&rat(1, 2)));
    assert_eq!(out_max.dual(r0), Some(&rat(3, 5)));
    assert_eq!(out_max.reduced_cost(x), Some(&rat(1, 10)));
    assert_eq!(out_max.reduced_cost(y), Some(&exact::Rational::zero()));
    assert_eq!(out_max.reduced_cost(f), Some(&rat(1, 10)));

    // 2. lp::Builder Minimize with Decimal objective + offset + fractional at_most bound.
    //   u <= 2.5 (at_most), v in [0.5, 4.0], 0.5*u + v >= 3.0, min 0.2*u + 0.8*v + 0.3
    //   Slope: u is cheaper (0.2/0.5 = 0.4 < 0.8), so u = 2.5 (upper bound), v = 1.75 (interior, r0 tight).
    //   obj = 0.2*2.5 + 0.8*1.75 + 0.3 = 0.5 + 1.4 + 0.3 = 2.2 = 11/5.
    //   Dual: y_0 * 1 = 0.8 = 4/5.
    //   rc(u) = 0.2 - 0.5*(4/5) = 1/5 - 2/5 = -1/5, rc(v) = 0.
    let mut b_min = lp::Builder::new();
    let u = b_min
        .add_var(model::Bounds::at_most(dec("2.5")).unwrap())
        .unwrap();
    let v = b_min.add_bounded(dec("0.5"), dec("4.0")).unwrap();
    let r_min = b_min
        .add_ge([(u, dec("0.5")), (v, dec("1.0"))], dec("3.0"))
        .unwrap();
    b_min
        .set_objective_with_offset(
            model::Sense::Minimize,
            [(u, dec("0.2")), (v, dec("0.8"))],
            dec("0.3"),
        )
        .unwrap();
    let mut s_min = b_min.build().unwrap();
    let out_min = s_min.solve().unwrap();
    assert_eq!(out_min.status(), lp::Status::Optimal);
    assert_eq!(out_min.objective(), Some(&rat(11, 5)));
    assert_eq!(out_min.bound(), Some(&rat(11, 5)));
    assert_eq!(out_min.primal(u), Some(&rat(5, 2)));
    assert_eq!(out_min.primal(v), Some(&rat(7, 4)));
    assert_eq!(out_min.dual(r_min), Some(&rat(4, 5)));
    assert_eq!(out_min.reduced_cost(u), Some(&rat(-1, 5)));
    assert_eq!(out_min.reduced_cost(v), Some(&exact::Rational::zero()));

    // 3. Model::to_lp_solver() & lp::Solver::from_model() checking primal, objective, bound,
    //    reduced costs, and incremental Scalar cuts (i64, Rational, Decimal).
    let mut mb = model::Builder::new();
    let mx = mb.add_continuous(dec("0.5"), dec("3.0")).unwrap();
    let my = mb
        .add_var(
            model::Bounds::at_least(rat(1, 4)).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let mr = mb
        .add_le([(mx, dec("0.5")), (my, dec("1.0"))], dec("2.5"))
        .unwrap();
    mb.set_objective_with_offset(
        model::Sense::Maximize,
        [(mx, rat(1, 2)), (my, rat(3, 2))],
        rat(1, 4),
    )
    .unwrap();
    let mdl = mb.build().unwrap();

    for mut s in [
        mdl.to_lp_solver().unwrap(),
        lp::Solver::from_model(&mdl).unwrap(),
    ] {
        let lx = s.var_for(mx).unwrap();
        let ly = s.var_for(my).unwrap();
        let lr = s.row_for(mr).unwrap();

        // At mx = 0.5 (lower bound!), my = 2.25 (r tight):
        // obj = 0.5*0.5 + 1.5*2.25 + 0.25 = 0.25 + 3.375 + 0.25 = 3.875 = 31/8.
        // Dual: y_0 = 3/2, rc(mx) = 1/2 - 0.5*(3/2) = -1/4, rc(my) = 0.
        let o1 = s.solve().unwrap();
        assert_eq!(o1.status(), lp::Status::Optimal);
        assert_eq!(o1.objective(), Some(&rat(31, 8)));
        assert_eq!(o1.bound(), Some(&rat(31, 8)));
        assert_eq!(o1.primal(lx), Some(&rat(1, 2)));
        assert_eq!(o1.primal(ly), Some(&rat(9, 4)));
        assert_eq!(o1.dual(lr), Some(&rat(3, 2)));
        assert_eq!(o1.reduced_cost(lx), Some(&rat(-1, 4)));
        assert_eq!(o1.reduced_cost(ly), Some(&exact::Rational::zero()));

        // Incremental cuts over all 3 Scalar types:
        //   i64 add_ge: mx >= 1
        //   Rational add_le: (1/2)*my <= 3/4  => my <= 3/2
        //   Decimal add_range: 1.0 <= 0.5*mx + 0.5*my <= 2.0  => 2 <= mx + my <= 4
        //   Decimal add_eq: 0.25*mx == 0.25  => mx == 1 (so my = 3/2, 0.5 + 1.5 = 2.0 <= 2.5!)
        s.add_ge([(lx, 1)], 1).unwrap();
        s.add_le([(ly, rat(1, 2))], rat(3, 4)).unwrap();
        s.add_range([(lx, dec("0.5")), (ly, dec("0.5"))], dec("1.0"), dec("2.0"))
            .unwrap();
        s.add_eq([(lx, dec("0.25"))], dec("0.25")).unwrap();

        let o2 = s.solve().unwrap();
        assert_eq!(o2.status(), lp::Status::Optimal);
        // mx = 1, my = 3/2 => obj = 1/2 + (3/2)*(3/2) + 1/4 = 1/2 + 9/4 + 1/4 = 3.
        assert_eq!(o2.objective(), Some(&rat(3, 1)));
        assert_eq!(o2.bound(), Some(&rat(3, 1)));
        assert_eq!(o2.primal(lx), Some(&rat(1, 1)));
        assert_eq!(o2.primal(ly), Some(&rat(3, 2)));
    }

    // 4. Model::to_lp_solver() / lp::Solver::from_model() unbounded ray with fractional bounds.
    let mut mb_ray = model::Builder::new();
    let rx = mb_ray
        .add_var(
            model::Bounds::at_least(dec("0.5")).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let ry = mb_ray
        .add_var(
            model::Bounds::at_least(rat(1, 3)).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    mb_ray.add_eq([(rx, 1), (ry, -3)], 0).unwrap();
    mb_ray
        .set_objective(model::Sense::Maximize, [(rx, 1), (ry, 1)])
        .unwrap();
    let mdl_ray = mb_ray.build().unwrap();
    let mut s_ray = lp::Solver::from_model(&mdl_ray).unwrap();
    let lrx = s_ray.var_for(rx).unwrap();
    let lry = s_ray.var_for(ry).unwrap();
    let out_ray = s_ray.solve().unwrap();
    assert_eq!(out_ray.status(), lp::Status::Unbounded);
    let ray = out_ray.ray().unwrap();
    assert_eq!(ray.get(lrx), Some(3));
    assert_eq!(ray.get(lry), Some(1));
    assert_eq!(
        ray.get_rational(lrx)
            .unwrap()
            .checked_div(ray.get_rational(lry).unwrap()),
        Some(rat(3, 1))
    );
}
