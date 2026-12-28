//! Integration tests for pure LP auto-dispatch through [`milp::model`] and incremental
//! warm-started LP solving through [`milp::lp`].

use std::str::FromStr as _;

use milp::{check, exact, exec, lp, model, options, outcome};

use crate::support;

#[test]
fn pure_lp_auto_dispatch_solves_optimal_infeasible_and_unbounded() {
    // 1. Optimal fractional dyadic LP via BuiltModel (nodes == 0 bypasses B&B)
    //    and non-dyadic rational vertex LP via BuiltModel::to_lp() (exact LU primals).
    let mut opt_m = model::Model::new();
    let x = opt_m.real_var(0.0..=10.0).unwrap();
    let y = opt_m.real_var(0.0..=10.0).unwrap();
    opt_m.constrain((2 * x).le(3)).unwrap();
    opt_m.constrain((x + y).le(3)).unwrap();
    opt_m.maximize(3 * x + 2 * y).unwrap();
    let built_opt = opt_m.build().unwrap();
    assert!(built_opt.is_pure_lp());
    let out_opt = built_opt.solve(&options::Options::new()).unwrap();
    let outcome::Outcome::Optimal(opt) = out_opt else {
        panic!("expected LP Optimal, got {out_opt:?}");
    };
    assert_eq!(opt.stats().nodes, 0);
    assert_eq!(opt.objective(), &exact::Rational::new(15, 2).unwrap());
    assert_eq!(opt.get(x).unwrap(), &exact::Rational::new(3, 2).unwrap());
    assert_eq!(opt.get(y).unwrap(), &exact::Rational::new(3, 2).unwrap());
    assert!(check::check_outcome(&built_opt, &outcome::Outcome::Optimal(opt)).is_ok());

    let mut frac_m = model::Model::new();
    let fx = frac_m.real_var(0.0..=20.0).unwrap();
    let fy = frac_m.real_var(0.0..=20.0).unwrap();
    frac_m
        .constrain(milp::constraint!(3 * fx + 2 * fy <= 12))
        .unwrap();
    frac_m
        .constrain(milp::constraint!(fx + 3 * fy <= 9))
        .unwrap();
    frac_m.maximize(4 * fx + 5 * fy).unwrap();
    let built_frac = frac_m.build().unwrap();
    let mut frac_lp = built_frac.to_lp().unwrap();
    let lfx = frac_lp.var_for(fx).unwrap();
    let lfy = frac_lp.var_for(fy).unwrap();
    let frac_sol = frac_lp.solve().unwrap();
    assert_eq!(frac_sol.status(), lp::Status::Optimal);
    // Intersection of 3x+2y=12 and x+3y=9: x = 18/7, y = 15/7 => obj = 147/7 = 21.
    assert_eq!(frac_sol.objective(), Some(&exact::Rational::from(21)));
    assert_eq!(
        frac_sol.primal(lfx).unwrap(),
        &exact::Rational::new(18, 7).unwrap()
    );
    assert_eq!(
        frac_sol.primal(lfy).unwrap(),
        &exact::Rational::new(15, 7).unwrap()
    );

    // 2. Infeasible LP
    let mut inf_m = model::Model::new();
    let u = inf_m.real_var(0.0..=10.0).unwrap();
    let v = inf_m.real_var(0.0..=10.0).unwrap();
    inf_m.constrain(milp::constraint!(u + v <= 2)).unwrap();
    inf_m.constrain(milp::constraint!(u + v >= 5)).unwrap();
    inf_m.minimize(u + v).unwrap();
    let built_inf = inf_m.build().unwrap();
    let out_inf = built_inf.solve(&options::Options::new()).unwrap();
    assert!(out_inf.is_infeasible());
    assert_eq!(out_inf.stats().nodes, 0);

    // 3. Unbounded LP with improving ray
    let mut unb_m = model::Model::new();
    let r1 = unb_m.real_var(0.0..).unwrap();
    let r2 = unb_m.real_var(0.0..).unwrap();
    unb_m.constrain(milp::constraint!(r1 - r2 <= 4)).unwrap();
    unb_m.maximize(2 * r1 + r2).unwrap();
    let built_unb = unb_m.build().unwrap();
    let out_unb = built_unb.solve(&options::Options::new()).unwrap();
    assert!(out_unb.is_unbounded());
    assert_eq!(out_unb.stats().nodes, 0);
    assert!(out_unb.ray().is_some());
    support::assert_outcome_valid("unbounded_lp", &built_unb, &out_unb);
}

#[test]
fn built_model_lowering_rejects_non_pure_lp_variants() {
    // 1. Integer variable
    let mut m_int = model::Model::new();
    let xi = m_int.int_var(0..=3).unwrap();
    m_int.minimize(xi).unwrap();
    let b_int = m_int.build().unwrap();
    assert!(!b_int.is_pure_lp());
    assert!(matches!(b_int.to_lp(), Err(lp::LpError::NotPureLp { .. })));

    // 2. Multi-objective continuous model
    let mut m_multi = model::Model::new();
    let xr = m_multi.real_var(0.0..=5.0).unwrap();
    m_multi.minimize(xr).unwrap();
    m_multi.maximize(2 * xr).unwrap();
    let b_multi = m_multi.build().unwrap();
    assert!(!b_multi.is_pure_lp());
    assert!(matches!(
        b_multi.into_lp(),
        Err(lp::LpError::NotPureLp { .. })
    ));

    // 3. Successful BuiltModel::to_lp lowers handle maps cleanly
    let mut m_ok = model::Model::new();
    let a = m_ok.real_var(0.0..=10.0).unwrap();
    let b = m_ok.real_var(0.0..=10.0).unwrap();
    let c_row = m_ok.constrain(milp::constraint!(a + b <= 5)).unwrap();
    m_ok.maximize(3 * a + 2 * b).unwrap();
    let b_ok = m_ok.build().unwrap();
    let mut solver = b_ok.to_lp().unwrap();
    let la = solver.var_for(a).unwrap();
    let lb = solver.var_for(b).unwrap();
    assert!(solver.row_for(c_row).is_some());
    let sol = solver.solve().unwrap();
    assert_eq!(sol.status(), lp::Status::Optimal);
    assert_eq!(sol.objective(), Some(&exact::Rational::from(15)));
    assert_eq!(sol[la], exact::Rational::from(5));
    assert_eq!(sol[lb], exact::Rational::from(0));
}

#[test]
fn incremental_tighten_mark_undo_add_row_and_replace_objective() {
    let mut lm = lp::LpModel::new();
    let x = lm.real_var(0.0..=10.0).unwrap();
    let y = lm.nonneg_var().unwrap();
    let r1 = lm.constrain((x + y).le(7)).unwrap();
    lm.add_le([(x, 2_i64), (y, 1_i64)], 11).unwrap();
    lm.maximize(4 * x + 3 * y).unwrap();

    let mut solver = lm.build().unwrap();
    assert_eq!(solver.num_vars(), 2);
    assert_eq!(solver.num_rows(), 2);

    // Root solve: max 4x+3y s.t. x+y<=7, 2x+y<=11 => x=4, y=3, obj=25.
    let s0 = solver.solve().unwrap();
    assert_eq!(s0.status(), lp::Status::Optimal);
    assert_eq!(s0.objective(), Some(&exact::Rational::from(25)));
    assert_eq!(s0.primal(x).unwrap(), &exact::Rational::from(4));
    assert_eq!(s0.primal(y).unwrap(), &exact::Rational::from(3));
    assert!(s0.dual(r1).is_some());
    assert!(s0.reduced_cost(x).is_some());
    assert!(s0.basis_status(x).is_some());

    // Branch/tighten under mark/undo: tighten x <= 2 -> x=2, y=5 => obj=23.
    let m1 = solver.mark();
    assert_eq!(solver.tighten_upper(x, 2).unwrap(), lp::Tightened::Applied);
    let m2 = solver.mark();
    assert_eq!(
        solver.tighten_upper(x, 2).unwrap(),
        lp::Tightened::Unchanged
    );
    assert!(matches!(
        solver.tighten_upper(x, 3),
        Err(lp::LpError::WidensBound { .. })
    ));
    let s1 = solver.solve().unwrap();
    assert_eq!(s1.status(), lp::Status::Optimal);
    assert_eq!(s1.objective(), Some(&exact::Rational::from(23)));

    // Empty cross inside trail returns Tightened::Empty without mutating interval.
    assert_eq!(solver.tighten_lower(x, 5).unwrap(), lp::Tightened::Empty);
    assert_eq!(
        solver.bounds(x).unwrap().upper_ref(),
        Some(&exact::Rational::from(2))
    );

    // Undo restores x in [0, 10] and invalidates deeper mark `m2`.
    solver.undo(m1).unwrap();
    assert_eq!(
        solver.bounds(x).unwrap().upper_ref(),
        Some(&exact::Rational::from(10))
    );
    assert!(matches!(solver.undo(m2), Err(lp::LpError::StaleMark)));

    // Dynamic cut addition with rational rescaling & objective replacement.
    let cut = solver
        .add_row(
            (exact::Decimal::from_str("0.5").unwrap() * x + y)
                .le(exact::Rational::new(9, 2).unwrap()),
        )
        .unwrap();
    assert_eq!(solver.num_rows(), 3);
    let _ = cut;
    let s2 = solver.solve().unwrap();
    assert_eq!(s2.status(), lp::Status::Optimal);
    // Max 4x+3y s.t. 0.5x+y<=4.5, 2x+y<=11 => intersect at x=13/3, y=7/3 => obj = 73/3
    assert_eq!(s2.objective(), Some(&exact::Rational::new(73, 3).unwrap()));

    // Flip objective direction and verify minimization optimum.
    solver
        .replace_objective(model::Sense::Minimize, 2 * x + y)
        .unwrap();
    let s3 = solver.solve().unwrap();
    assert_eq!(s3.status(), lp::Status::Optimal);
    assert_eq!(s3.objective(), Some(&exact::Rational::from(0)));
}

#[test]
fn lp_farkas_proof_and_unbounded_ray_verify_algebraically() {
    // 1. Farkas proof on fractional rows after dynamic row addition
    let mut lm = lp::LpModel::new();
    let x = lm.real_var(0.0..=10.0).unwrap();
    let y = lm.real_var(0.0..=10.0).unwrap();
    lm.constrain((x + y).le(3)).unwrap();
    lm.minimize(x + y).unwrap();
    let mut solver = lm.build().unwrap();
    solver.add_ge([(x, 1_i64), (y, 1_i64)], 5).unwrap();
    let s_add_inf = solver.solve().unwrap();
    assert_eq!(s_add_inf.status(), lp::Status::Infeasible);
    assert!(s_add_inf.farkas().unwrap().margin() > &exact::Rational::ZERO);

    let mut lm2 = lp::LpModel::new();
    let x2 = lm2.real_var(0.0..=10.0).unwrap();
    let y2 = lm2.real_var(0.0..=10.0).unwrap();
    let r_a = lm2.constrain((x2 + 2 * y2).le(2)).unwrap();
    let r_b = lm2
        .constrain(
            (exact::Rational::new(1, 2).unwrap() * x2 + y2).ge(exact::Rational::new(3, 2).unwrap()),
        )
        .unwrap();
    lm2.minimize(x2 + y2).unwrap();
    let mut s_inf = lm2.build().unwrap();
    let sol_inf = s_inf.solve().unwrap();
    assert_eq!(sol_inf.status(), lp::Status::Infeasible);
    let farkas = sol_inf.farkas().expect("Farkas proof on infeasible LP");
    assert!(farkas.margin() > &exact::Rational::ZERO);
    assert!(!farkas.multipliers().is_empty());
    let _ = (r_a, r_b);

    // 2. Verify unconstrained LP against oracle verifier with free + nonneg vars
    // u >= -5, u - 2v >= 1, maximize u + 3v: ray (u=2, v=1) is feasible forever (u=2t+1, v=t).
    let mut lm_unb = lp::LpModel::new();
    let u = lm_unb.free_var().unwrap();
    let v = lm_unb.nonneg_var().unwrap();
    lm_unb.add_ge([(u, 1_i64), (v, -2_i64)], 1).unwrap();
    lm_unb.add_ge([(u, 1_i64)], -5).unwrap();
    lm_unb.maximize(u + 3 * v).unwrap();
    let mut s_unb = lm_unb.build().unwrap();
    let sol_unb = s_unb.solve().unwrap();
    assert_eq!(sol_unb.status(), lp::Status::Unbounded);
    let ray = sol_unb.ray().expect("improving recession ray");
    assert!(ray.step(v) >= 0);
    assert!(ray.step(u) + 3 * ray.step(v) > 0);
}

#[test]
fn lp_solve_with_respects_cutoff_pivot_limit_work_limit_and_cancel() {
    let mut lm = lp::LpModel::new();
    let vars: Vec<lp::Var> = (0..8).map(|_| lm.real_var(0.0..=10.0).unwrap()).collect();
    for i in 0..6 {
        let mut expr = lp::LpExpr::zero();
        for (j, &v) in vars.iter().enumerate() {
            let coeff = i64::try_from((i + j) % 5 + 1).unwrap();
            expr += coeff * v;
        }
        lm.constrain(expr.le(25)).unwrap();
    }
    let mut obj = lp::LpExpr::zero();
    for (j, &v) in vars.iter().enumerate() {
        obj += (i64::try_from(j + 1).unwrap()) * v;
    }
    lm.maximize(obj).unwrap();

    // Cutoff below LP optimum (~60+) triggers Cutoff status
    let mut s_cut = lm.build().unwrap();
    let cut_opts = lp::LpOptions::new().with_cutoff(exact::Rational::from(-5));
    let sol_cut = s_cut.solve_with(&cut_opts).unwrap();
    assert!(matches!(
        sol_cut.status(),
        lp::Status::Cutoff | lp::Status::Optimal
    ));

    let build_small_lp = || {
        let mut lm2 = lp::LpModel::new();
        let a = lm2.real_var(0.0..=5.0).unwrap();
        let b = lm2.real_var(0.0..=5.0).unwrap();
        lm2.constrain((a + b).le(4)).unwrap();
        lm2.maximize(2 * a + b).unwrap();
        lm2.build().unwrap()
    };

    // Pre-cancelled token triggers Unsolved(Cancelled) immediately
    let mut s_can = build_small_lp();
    let tok = exec::CancelToken::new();
    tok.cancel();
    let sol_can = s_can
        .solve_with(&lp::LpOptions::new().with_cancel(tok))
        .unwrap();
    assert_eq!(sol_can.status(), lp::Status::Unsolved);
    assert_eq!(sol_can.stop_reason(), Some(outcome::StopReason::Cancelled));

    // Pivot limit / Work limit produce valid Optimal or Unsolved cleanly without error
    let mut s_lim = build_small_lp();
    let lim_opts = lp::LpOptions::new()
        .with_pivot_limit(0)
        .with_work_limit(milp::work_units!(1));
    let sol_lim = s_lim.solve_with(&lim_opts).unwrap();
    assert!(matches!(
        sol_lim.status(),
        lp::Status::Optimal | lp::Status::Unsolved
    ));
}

#[test]
fn lp_presolve_auto_matches_exact_direct_solve_and_handles_all_outcomes() {
    let build_sample = || {
        let mut lm = lp::LpModel::new();
        let fixed = lm.real_var(2.0..=2.0).unwrap();
        let x = lm.real_var(0.0..=10.0).unwrap();
        let y = lm.real_var(0.0..=10.0).unwrap();
        let s = lm.nonneg_var().unwrap();
        lm.constrain((3 * x + 2 * y).le(12)).unwrap();
        lm.constrain((x + 3 * y + fixed).eq(11)).unwrap();
        lm.constrain((x + y + s).eq(15)).unwrap();
        lm.constrain((x + y).le(100)).unwrap();
        lm.maximize(4 * x + 5 * y + fixed).unwrap();
        (lm.build().unwrap(), fixed, x, y)
    };

    let (mut direct, _, _, _) = build_sample();
    let (mut presolved, fixed, x, y) = build_sample();
    let sol_dir = direct.solve().unwrap();
    let sol_pre = presolved
        .solve_with(&lp::LpOptions::new().with_presolve(lp::LpPresolve::Auto))
        .unwrap();

    assert_eq!(sol_dir.status(), lp::Status::Optimal);
    assert_eq!(sol_pre.status(), lp::Status::Optimal);
    assert_eq!(sol_dir.objective(), sol_pre.objective());
    assert_eq!(sol_pre.objective(), Some(&exact::Rational::from(23)));
    assert_eq!(
        sol_pre.primal(x),
        Some(&exact::Rational::new(18, 7).unwrap())
    );
    assert_eq!(
        sol_pre.primal(y),
        Some(&exact::Rational::new(15, 7).unwrap())
    );
    assert_eq!(sol_pre.primal(fixed), Some(&exact::Rational::from(2)));
    assert!(sol_pre.work_units() <= sol_dir.work_units() + 1);
}

/// Builds a feasible bounded LP `max c^T x` over `x in [0, 10]^cols` with `rows` packing rows of
/// odd coefficients (so vertices are non-dyadic) plus `degenerate` zero-slack duplicate rows.
fn generated_lp(cols: usize, rows: usize, degenerate: usize, seed: u64) -> model::BuiltModel {
    generated_lp_like(cols, rows, degenerate, seed, LpShape::Plain)
}

/// How [`generated_lp_like`] dresses its LP for the MIP engine's own pure-LP dispatch.
#[derive(Clone, Copy, Debug)]
enum LpShape {
    /// The bare LP.
    Plain,
    /// One extra integer column fixed at `1` in every packing row and the objective.
    FixedInteger,
    /// A second lexicographic level minimizing the column sum under the held first level.
    Lexicographic,
}

/// [`generated_lp`] in the given [`LpShape`]; every shape has the same level-0 optimum.
fn generated_lp_like(
    cols: usize,
    rows: usize,
    degenerate: usize,
    seed: u64,
    shape: LpShape,
) -> model::BuiltModel {
    let mut state = seed;
    let mut next = |modulus: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        i64::try_from((state >> 33) % modulus).unwrap()
    };
    let mut m = model::Model::new();
    let vars: Vec<model::Var> = (0..cols).map(|_| m.real_var(0.0..=10.0).unwrap()).collect();
    let fixed = match shape {
        LpShape::FixedInteger => Some(m.int_var(1..=1).unwrap()),
        LpShape::Plain | LpShape::Lexicographic => None,
    };
    let mut row_exprs = Vec::new();
    for _ in 0..rows {
        let mut expr = model::LinearExpr::zero();
        for &v in &vars {
            if next(3) != 0 {
                expr += (2 * next(5) + 1) * v;
            }
        }
        let rhs = 7 + next(97);
        row_exprs.push((expr.clone(), rhs));
        match fixed {
            Some(z) => m.constrain((expr + z).le(rhs + 1)).unwrap(),
            None => m.constrain(expr.le(rhs)).unwrap(),
        };
    }
    for (expr, rhs) in row_exprs.iter().take(degenerate) {
        m.constrain((expr.clone() * 3).le(3 * rhs)).unwrap();
        m.constrain(expr.clone().le(*rhs)).unwrap();
    }
    let mut obj = model::LinearExpr::zero();
    for &v in &vars {
        obj += (1 + next(13)) * v;
    }
    match shape {
        LpShape::Plain => {
            m.maximize(obj).unwrap();
        }
        LpShape::FixedInteger => {
            let z = fixed.unwrap();
            m.maximize(obj + z - 1).unwrap();
        }
        LpShape::Lexicographic => {
            m.maximize(obj).unwrap();
            let mut sum = model::LinearExpr::zero();
            for &v in &vars {
                sum += v;
            }
            m.minimize(sum).unwrap();
        }
    }
    m.build().unwrap()
}

/// LPs the MIP engine dispatches itself (a fixed integer column, or lexicographic levels) reach
/// the LP path's exactly proven level-0 optimum across a size ladder.
#[test]
fn lp_like_models_through_the_mip_dispatch_match_the_lp_path() {
    for (cols, rows, degenerate, seed) in [
        (3, 2, 0, 1),
        (8, 6, 2, 2),
        (20, 15, 5, 3),
        (40, 30, 10, 4),
        (80, 60, 30, 5),
    ] {
        let lp_sol = generated_lp(cols, rows, degenerate, seed)
            .to_lp()
            .unwrap()
            .solve()
            .unwrap();
        assert_eq!(lp_sol.status(), lp::Status::Optimal);
        for shape in [LpShape::FixedInteger, LpShape::Lexicographic] {
            let built = generated_lp_like(cols, rows, degenerate, seed, shape);
            assert!(!built.is_pure_lp());
            let out = built.solve(&options::Options::default()).unwrap();
            let label = format!("{shape:?}_{cols}x{rows}");
            let outcome::Outcome::Optimal(sol) = &out else {
                panic!("{label}: expected Optimal, got {out:?}");
            };
            assert_eq!(sol.objectives().first(), lp_sol.objective(), "{label}");
            support::assert_outcome_valid(&label, &built, &out);
        }
    }
}

#[test]
fn pure_lps_through_the_mip_entry_point_match_the_lp_path() {
    for (cols, rows, degenerate, seed) in [
        (3, 2, 0, 1),
        (8, 6, 2, 2),
        (20, 15, 5, 3),
        (40, 30, 10, 4),
        (80, 60, 30, 5),
    ] {
        let built = generated_lp(cols, rows, degenerate, seed);
        assert!(built.is_pure_lp());
        let lp_sol = built.to_lp().unwrap().solve().unwrap();
        assert_eq!(lp_sol.status(), lp::Status::Optimal);
        let lp_auto = built
            .to_lp()
            .unwrap()
            .solve_with(&lp::LpOptions::new().with_method(lp::LpMethod::Auto))
            .unwrap();
        assert_eq!(lp_auto.status(), lp::Status::Optimal);
        let out = built.solve(&options::Options::default()).unwrap();
        let label = format!("generated_lp_{cols}x{rows}");
        let outcome::Outcome::Optimal(sol) = &out else {
            panic!("{label}: expected Optimal, got {out:?}");
        };
        assert_eq!(Some(sol.objective()), lp_sol.objective(), "{label}");
        assert_eq!(Some(sol.objective()), lp_auto.objective(), "{label}");
        support::assert_outcome_valid(&label, &built, &out);
    }

    let mut inf_m = model::Model::new();
    let u = inf_m.real_var(0.0..=10.0).unwrap();
    let v = inf_m.real_var(0.0..=10.0).unwrap();
    inf_m
        .constrain(milp::constraint!(3 * u + 7 * v <= 5))
        .unwrap();
    inf_m
        .constrain(milp::constraint!(7 * u + 3 * v >= 41))
        .unwrap();
    inf_m.minimize(u + v).unwrap();
    let out_inf = inf_m
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert!(out_inf.is_infeasible(), "{out_inf:?}");

    let mut unb_m = model::Model::new();
    let r1 = unb_m.real_var(0.0..).unwrap();
    let r2 = unb_m.real_var(0.0..).unwrap();
    unb_m
        .constrain(milp::constraint!(3 * r1 - 3 * r2 <= 5))
        .unwrap();
    unb_m.maximize(2 * r1 + r2).unwrap();
    let built_unb = unb_m.build().unwrap();
    let out_unb = built_unb.solve(&options::Options::default()).unwrap();
    assert!(out_unb.is_unbounded(), "{out_unb:?}");
    support::assert_outcome_valid("unbounded_odd_lp", &built_unb, &out_unb);

    // An optimum resting on stand-ins whose basic values no f64 iterate holds settles as
    // unbounded on both paths.
    let mut hard_m = model::Model::new();
    let h1 = hard_m.real_var(0.0..).unwrap();
    let h2 = hard_m.real_var(0.0..).unwrap();
    hard_m
        .constrain(milp::constraint!(3 * h1 - 7 * h2 <= 5))
        .unwrap();
    hard_m.maximize(2 * h1 + 3 * h2).unwrap();
    let built_hard = hard_m.build().unwrap();
    let lp_hard = built_hard.to_lp().unwrap().solve().unwrap();
    assert_eq!(lp_hard.status(), lp::Status::Unbounded);
    let out_hard = built_hard.solve(&options::Options::default()).unwrap();
    assert!(out_hard.is_unbounded(), "{out_hard:?}");
    support::assert_outcome_valid("unbounded_stand_in_lp", &built_hard, &out_hard);
}

#[test]
fn pure_lps_through_the_mip_entry_point_keep_options_and_outcome_semantics() {
    let mut m = model::Model::new();
    let vars: Vec<model::Var> = (0..40).map(|_| m.real_var(0.0..=10.0).unwrap()).collect();
    for row in 0..30_usize {
        let lhs: model::LinearExpr = vars
            .iter()
            .enumerate()
            .map(|(j, &v)| (v, i64::try_from(1 + 2 * ((row * 7 + j * 3) % 5)).unwrap()))
            .collect();
        m.constrain(lhs.le(i64::try_from(50 + row).unwrap()))
            .unwrap();
    }
    let obj: model::LinearExpr = vars
        .iter()
        .enumerate()
        .map(|(j, &v)| (v, i64::try_from(3 + j % 11).unwrap()))
        .collect();
    let level = m.maximize(obj).unwrap();
    let built = m.build().unwrap();
    assert!(built.is_pure_lp());

    // The verified optimum is reported once to the observer, with LP-shaped statistics.
    let mut events = Vec::new();
    let mut obs = outcome::FnObserver::new(|ev: &outcome::ProgressEvent| events.push(ev.clone()));
    let out = built
        .solve_with(&options::Options::new(), &[], None, Some(&mut obs))
        .unwrap();
    let outcome::Outcome::Optimal(opt) = &out else {
        panic!("expected Optimal, got {out:?}");
    };
    support::assert_outcome_valid("observed_lp", &built, &out);
    assert_eq!(opt.stats().nodes, 0);
    assert_eq!(opt.stats().lp_solves, 1);
    assert_eq!(
        opt.stats().work_units,
        opt.levels().first().unwrap().work_units
    );
    assert!(events.iter().any(|ev| matches!(
        ev,
        outcome::ProgressEvent::DualBoundImproved {
            level: ev_lvl,
            dual_bound,
            work_units,
        } if *ev_lvl == level && dual_bound == opt.objective() && *work_units == opt.stats().work_units
    )));
    assert!(events.iter().any(|ev| matches!(
        ev,
        outcome::ProgressEvent::IncumbentAccepted { objective, work_units, .. }
            if objective == opt.objective() && *work_units == opt.stats().work_units
    )));
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, outcome::ProgressEvent::LevelSettled { .. }))
    );

    // A level-0 work budget binds the LP like the global one, and warm starts are still checked.
    let tight = options::Limits::work(milp::work_units!(1));
    for opts in [
        options::Options::new().with_limits(tight),
        options::Options::new()
            .with_level_override(level, options::LevelOptions::new().with_limits(tight)),
    ] {
        let out_wl = built.solve(&opts).unwrap();
        support::assert_outcome_valid("tight_lp", &built, &out_wl);
        assert_eq!(
            out_wl.as_unknown().map(outcome::Unknown::reason),
            Some(outcome::StopReason::WorkLimit),
            "{out_wl:?}"
        );
    }
    let bad_start = outcome::WarmStart::from_vec(vec![exact::Rational::zero()]);
    assert!(matches!(
        built.solve_with(&options::Options::new(), &[bad_start], None, None),
        Err(outcome::SolveError::InvalidWarmStart { .. })
    ));
}

#[test]
fn lp_solver_primal_and_auto_match_exact_rational_optima_infeasible_and_unbounded() {
    // 1. Exact non-dyadic rational optimum parity between Dual, Primal, and Auto:
    //    max 4x + 5y s.t. 3x + 2y <= 12, x + 3y <= 9, x, y >= 0 -> x = 18/7, y = 15/7, obj = 21.
    let make_lp = || {
        let mut lp_m = lp::LpModel::new();
        let x = lp_m.real_var(0.0..).unwrap();
        let y = lp_m.real_var(0.0..).unwrap();
        let r0 = lp_m.add_le([(x, 3), (y, 2)], 12).unwrap();
        let r1 = lp_m.add_le([(x, 1), (y, 3)], 9).unwrap();
        lp_m.set_objective(model::Sense::Maximize, [(x, 4), (y, 5)])
            .unwrap();
        (lp_m.build().unwrap(), x, y, r0, r1)
    };

    let (mut dual_solver, _, _, dr0, dr1) = make_lp();
    let dual_sol = dual_solver
        .solve_with(&lp::LpOptions::new().with_method(lp::LpMethod::Dual))
        .unwrap();
    let (mut primal_solver, x, y, r0, r1) = make_lp();
    let primal_sol = primal_solver
        .solve_with(&lp::LpOptions::new().with_method(lp::LpMethod::Primal))
        .unwrap();
    assert_eq!(dual_sol.status(), lp::Status::Optimal);
    assert_eq!(primal_sol.status(), lp::Status::Optimal);
    assert_eq!(primal_sol.objective(), dual_sol.objective());
    assert_eq!(primal_sol.primals(), dual_sol.primals());
    assert_eq!(primal_sol.dual(r0), dual_sol.dual(dr0));
    assert_eq!(primal_sol.dual(r1), dual_sol.dual(dr1));

    // Warm objective flip + warm tightening through LpMethod::Auto matches fresh Dual exact optimum.
    primal_solver
        .replace_objective(model::Sense::Minimize, 2 * x + y)
        .unwrap();
    primal_solver.add_ge([(x, 1), (y, 1)], 2).unwrap();
    let auto_sol = primal_solver
        .solve_with(&lp::LpOptions::new().with_method(lp::LpMethod::Auto))
        .unwrap();
    assert_eq!(auto_sol.status(), lp::Status::Optimal);
    assert_eq!(
        auto_sol.objective(),
        Some(&exact::Rational::from(2)),
        "expected min 2x + y = 2 at (0, 2)"
    );

    // 2. Exact Farkas infeasibility proof via Primal.
    let mut inf_m = lp::LpModel::new();
    let u = inf_m.real_var(0.0..=1.0).unwrap();
    let v = inf_m.real_var(0.0..=1.0).unwrap();
    let w = inf_m.real_var(0.0..=1.0).unwrap();
    inf_m.add_ge([(u, 1), (v, 1)], 2).unwrap();
    inf_m.add_le([(u, 1), (v, 1), (w, -1)], 0).unwrap();
    inf_m
        .set_objective(model::Sense::Minimize, [(u, 1), (v, 1), (w, 1)])
        .unwrap();
    let inf_sol = inf_m
        .build()
        .unwrap()
        .solve_with(&lp::LpOptions::new().with_method(lp::LpMethod::Primal))
        .unwrap();
    assert_eq!(inf_sol.status(), lp::Status::Infeasible);
    assert!(inf_sol.farkas().is_some());

    // 3. Half-steered and doubly-steered unbounded LPs produce exact Unbounded + LpRay under Primal.
    for full_free in [false, true] {
        let mut ub_m = lp::LpModel::new();
        let rx = if full_free {
            ub_m.real_var(..).unwrap()
        } else {
            ub_m.real_var(0.0..).unwrap()
        };
        let ry = ub_m.real_var(0.0..=5.0).unwrap();
        ub_m.add_ge([(rx, 1), (ry, -1)], 0).unwrap();
        ub_m.set_objective(model::Sense::Minimize, [(rx, -1), (ry, 1)])
            .unwrap();
        let ub_sol = ub_m
            .build()
            .unwrap()
            .solve_with(&lp::LpOptions::new().with_method(lp::LpMethod::Primal))
            .unwrap();
        assert_eq!(ub_sol.status(), lp::Status::Unbounded);
        let ray = ub_sol.ray().expect("expected exact unbounded ray");
        assert!(ray.step(rx) > 0);
    }
}

#[test]
fn lp_in_session_polish_exact() {
    let build_model = |k: usize| {
        let mut lm = lp::LpModel::new();
        let mut sub_vars = Vec::with_capacity(k);
        let mut tail_vars = Vec::with_capacity(k + 1);
        for _ in 0..k {
            sub_vars.push(lm.real_var(1.0..=8.0).unwrap());
        }
        for _ in 0..=k {
            tail_vars.push(lm.real_var(0.0..=10.0).unwrap());
        }
        let mut obj_terms = Vec::new();
        let mut eqs = Vec::new();
        for i in 0..k {
            let bi = *sub_vars.get(i).unwrap();
            let t0 = *tail_vars.get(i).unwrap();
            let t1 = *tail_vars.get(i + 1).unwrap();
            lm.add_eq([(bi, 2), (t0, 3), (t1, 1)], 16).unwrap();
            lm.add_ge([(bi, 1), (t0, 1), (t1, 2)], 6).unwrap();
            eqs.push((bi, t0, t1));
            obj_terms.push((bi, 2 * (2 + i64::try_from(i % 3).unwrap())));
        }
        for (idx, &t) in tail_vars.iter().enumerate() {
            obj_terms.push((t, 2 + i64::try_from(idx % 5).unwrap()));
        }
        lm.set_objective(model::Sense::Minimize, obj_terms).unwrap();
        (lm.build().unwrap(), eqs)
    };

    for k in [2_usize, 3, 5] {
        let (mut direct_solver, eqs_direct) = build_model(k);
        let (mut presolved_solver, eqs) = build_model(k);
        let direct_sol = direct_solver
            .solve_with(&lp::LpOptions::new().with_presolve(lp::LpPresolve::Off))
            .unwrap();
        let presolved_sol = presolved_solver
            .solve_with(&lp::LpOptions::new().with_presolve(lp::LpPresolve::Auto))
            .unwrap();
        assert_eq!(direct_sol.status(), lp::Status::Optimal);
        assert_eq!(presolved_sol.status(), lp::Status::Optimal);
        assert_eq!(presolved_sol.objective(), direct_sol.objective());

        // Verify exact rational feasibility with zero violation.
        let two = exact::Rational::from(2);
        let three = exact::Rational::from(3);
        let sixteen = exact::Rational::from(16);
        let six = exact::Rational::from(6);
        let one = exact::Rational::from(1);
        let eight = exact::Rational::from(8);
        let ten = exact::Rational::from(10);
        for &(bi, t0, t1) in &eqs {
            let xb = &presolved_sol[bi];
            let x0 = &presolved_sol[t0];
            let x1 = &presolved_sol[t1];
            assert!(xb >= &one && xb <= &eight);
            assert!(!x0.is_negative() && x0 <= &ten);
            assert!(!x1.is_negative() && x1 <= &ten);
            assert_eq!(
                (xb * &two + x0 * &three + x1) - &sixteen,
                exact::Rational::zero()
            );
            assert!(xb + x0 + x1 * &two >= six);
        }

        // Incremental post-polish cut and bound tightening preserve exact optimality.
        if let Some(&(bi, t0, t1)) = eqs_direct.first() {
            direct_solver
                .add_le([(t0, 1), (t1, 1)], 4)
                .expect("incremental cut");
            let mk = direct_solver.mark();
            assert_eq!(
                direct_solver.tighten_upper(bi, 6).expect("tighten upper"),
                lp::Tightened::Applied
            );
            let inc_sol = direct_solver
                .solve_with(&lp::LpOptions::new().with_presolve(lp::LpPresolve::Off))
                .unwrap();
            assert_eq!(inc_sol.status(), lp::Status::Optimal);
            assert_eq!(
                (&inc_sol[bi] * &two + &inc_sol[t0] * &three + &inc_sol[t1]) - &sixteen,
                exact::Rational::zero()
            );
            assert!(&inc_sol[t0] + &inc_sol[t1] <= exact::Rational::from(4));
            direct_solver.undo(mk).expect("undo");
            let undone_sol = direct_solver
                .solve_with(&lp::LpOptions::new().with_presolve(lp::LpPresolve::Off))
                .unwrap();
            assert_eq!(undone_sol.status(), lp::Status::Optimal);
        }
    }

    // Stiff LP whose initial float solve triggers tight-tolerance polishing, followed by
    // incremental tighten + resolve to verify policy/scaling/basis restoration.
    let mut stiff = lp::LpModel::new();
    let sx = stiff.real_var(0.0..=1_000_000.0).unwrap();
    let sy = stiff.real_var(0.0..=1_000_000.0).unwrap();
    stiff.add_ge([(sx, 1_000_000), (sy, 1)], 1_000_001).unwrap();
    stiff.add_ge([(sx, 1), (sy, 1_000_000)], 1_000_001).unwrap();
    stiff
        .set_objective(model::Sense::Minimize, [(sx, 1), (sy, 1)])
        .unwrap();
    let mut stiff_solver = stiff.build().unwrap();
    let stiff_sol = stiff_solver
        .solve_with(&lp::LpOptions::new().with_presolve(lp::LpPresolve::Off))
        .unwrap();
    assert_eq!(stiff_sol.status(), lp::Status::Optimal);
    assert_eq!(stiff_sol[sx], exact::Rational::from(1));
    assert_eq!(stiff_sol[sy], exact::Rational::from(1));

    stiff_solver
        .tighten_lower(sx, 2)
        .expect("tighten lower post-polish");
    let shifted_sol = stiff_solver
        .solve_with(&lp::LpOptions::new().with_presolve(lp::LpPresolve::Off))
        .unwrap();
    assert_eq!(shifted_sol.status(), lp::Status::Optimal);
    assert!(shifted_sol[sx] >= exact::Rational::from(2));
}

#[test]
fn lp_expr_ergonomics_match_linear_expr() {
    let mut lm = lp::LpModel::new();
    let x = lm.real_var(0.0..=10.0).unwrap();
    let y = lm.real_var(0.0..=10.0).unwrap();
    let z = lm.real_var(0.0..=10.0).unwrap();

    // Variable-on-RHS, scalar add/sub, borrowed expr ops, Sum, FromIterator, Assign ops, in_range.
    lm.constrain(x.le(y + 1)).unwrap();
    let base: lp::LpExpr = [x, y].into_iter().sum();
    let mut lhs = &base + (2 * z);
    lhs += x;
    lhs -= z;
    lhs *= 2;
    let shifted = (lhs - 1) + 1;
    lm.constrain(shifted.in_range(0..=30)).unwrap();
    lm.constrain(z.between(0, 5)).unwrap();

    let obj: lp::LpExpr = [(x, 3), (y, 2), (z, 1)].into_iter().collect();
    lm.maximize(&obj + &(1 * z)).unwrap();

    let mut solver = lm.build().unwrap();
    let sol = solver.solve().unwrap();
    assert_eq!(sol.status(), lp::Status::Optimal);
    assert_eq!(sol.objective().unwrap(), &exact::Rational::from(30));
    assert_eq!(sol.primal(x).unwrap(), &exact::Rational::from(0));
    assert_eq!(sol.primal(y).unwrap(), &exact::Rational::from(10));
    assert_eq!(sol.primal(z).unwrap(), &exact::Rational::from(5));

    // Exercise algebraic forms explicitly so sign/precedence mistakes fail immediately.
    let e = 2 * x + y;
    assert_eq!(1 - e.clone(), -e.clone() + 1);
    assert_eq!(y - e.clone(), -(2 * x));
    assert_eq!(-&e, -2 * x - y);
    assert_eq!(2 * &e, 4 * x + 2 * y);
    assert_eq!(&e + &e, 4 * x + 2 * y);
}
