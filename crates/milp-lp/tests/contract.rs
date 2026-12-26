#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Blackbox mathematical invariant and contract tests for `milp-lp`.

use num_traits::{One as _, Signed as _, Zero as _};

use milp_core::{clock, domain};
use milp_exact::{integer, linear, number};
use milp_lp::ExactLpRelaxation as _;
use milp_lp::dyadic;
use milp_lp::recession;
use milp_lp::reconstruct;
use milp_lp::scale;
use milp_lp::verify;
use milp_simplex::policy as simplex_policy;
use milp_simplex::session::snapshot as simplex_snapshot;

fn rat(n: i128, d: i128) -> number::Rational {
    number::Rational::new(n, d).expect("valid rational")
}

fn big_rat(n: i128, d: i128) -> num_rational::BigRational {
    num_rational::BigRational::new(num_bigint::BigInt::from(n), num_bigint::BigInt::from(d))
}

fn main_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
}

fn solve_generic<R: milp_lp::ExactLpRelaxation>(
    relax: &mut R,
    opts: &milp_lp::LpOptions,
    clk: &mut clock::DetClock,
) -> milp_lp::LpSolution {
    relax.solve(opts, clk).expect("solve succeeds")
}

fn make_sample_session() -> (milp_lp::ExactLpSession, milp_lp::Var, milp_lp::Var) {
    // max 3x + 2y  s.t.  0 <= x <= 2, y >= 0, x + y <= 4
    let x = milp_lp::Var::from_slot(0);
    let y = milp_lp::Var::from_slot(1);
    let sess = milp_lp::ExactLpSession::from_rational(
        &[(Some(rat(0, 1)), Some(rat(2, 1))), (Some(rat(0, 1)), None)],
        &[(vec![(x, rat(1, 1)), (y, rat(1, 1))], None, Some(rat(4, 1)))],
        milp_lp::LpSense::Maximize,
        &[(x, rat(3, 1)), (y, rat(2, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("builds session");
    (sess, x, y)
}

#[test]
fn optimal_strong_duality_cut_and_trail_roundtrip() {
    let (mut sess, x, y) = make_sample_session();
    let mut clk = main_clock();

    let sol = solve_generic(&mut sess, &milp_lp::LpOptions::new(), &mut clk);
    assert_eq!(sol.status(), milp_lp::Status::Optimal);
    assert_eq!(sol.stop_reason(), Some(milp_lp::StopReason::Completed));
    assert_eq!(sol.objective(), Some(&rat(10, 1)));
    assert_eq!(sol.safe_dual_bound(), Some(&rat(10, 1)));
    assert_eq!(sol.primal(x), Some(&rat(2, 1)));
    assert_eq!(sol.primal(y), Some(&rat(2, 1)));
    assert!(sol.dual(milp_lp::Row::from_slot(0)).is_some());
    assert!(sol.reduced_cost(x).is_some());
    assert_eq!(sol.basis_status(x), Some(milp_lp::BasisStatus::Upper));
    assert_eq!(sol.basis_status(y), Some(milp_lp::BasisStatus::Basic));
    assert_eq!(sol.work_units(), sess.work_units());

    let kappa = sess.estimated_kappa();
    assert!(kappa.is_some_and(|k| k.is_finite() && k >= 1.0));

    // Append a fractional cut via add_cut_row: x + 2y <= 5 (x=2, y=3/2 => obj=9).
    let cut = sess
        .add_cut_row(
            &[(x, rat(1, 1)), (y, rat(2, 1))],
            Some(domain::Range::AtMost(5)),
        )
        .expect("cut appends");
    assert_eq!(cut, milp_lp::Row::from_slot(1));
    let sol_cut = sess
        .solve(&milp_lp::LpOptions::new(), &mut clk)
        .expect("solves cut");
    assert_eq!(sol_cut.status(), milp_lp::Status::Optimal);
    assert_eq!(sol_cut.objective(), Some(&rat(9, 1)));
    assert_eq!(sol_cut.primal(x), Some(&rat(2, 1)));
    assert_eq!(sol_cut.primal(y), Some(&rat(3, 2)));

    // Verify integer tighten + infeasible Farkas + restore.
    let mark1 = sess.mark();
    assert_eq!(
        sess.tighten_bound(y, milp_lp::Side::Lower, &rat(3, 1))
            .expect("tighten"),
        milp_lp::Tightened::Applied
    );
    let inf = sess
        .solve(&milp_lp::LpOptions::new(), &mut clk)
        .expect("inf solve");
    assert_eq!(inf.status(), milp_lp::Status::Infeasible);
    let farkas = inf.farkas().expect("farkas proof");
    assert!(farkas.margin().is_positive());
    assert!(!farkas.multipliers().is_empty());

    // Widening rejected loudly.
    assert!(matches!(
        sess.tighten_bound(y, milp_lp::Side::Lower, &rat(1, 1)),
        Err(milp_lp::LpError::WidensBound { .. })
    ));

    // Restore back to mark1 recovers exact optimum 9.
    sess.restore(mark1).expect("restore");
    let restored = sess
        .solve(&milp_lp::LpOptions::new(), &mut clk)
        .expect("restored");
    assert_eq!(restored.status(), milp_lp::Status::Optimal);
    assert_eq!(restored.objective(), Some(&rat(9, 1)));

    // Stale mark from another session is rejected.
    let (mut other, _, _) = make_sample_session();
    let other_mark = other.mark();
    assert_eq!(sess.restore(other_mark), Err(milp_lp::LpError::StaleMark));

    // Fractional tighten triggers column rescaling and restores cleanly.
    let mark2 = sess.mark();
    assert_eq!(
        sess.tighten_bound(y, milp_lp::Side::Upper, &rat(5, 4))
            .expect("fractional tighten"),
        milp_lp::Tightened::Applied
    );
    let frac_sol = sess
        .solve(&milp_lp::LpOptions::new(), &mut clk)
        .expect("frac solve");
    assert_eq!(frac_sol.status(), milp_lp::Status::Optimal);
    assert_eq!(frac_sol.primal(y), Some(&rat(5, 4)));
    assert_eq!(frac_sol.objective(), Some(&rat(17, 2)));

    sess.restore(mark2).expect("restore fractional scale");
    let after_frac = sess
        .solve(&milp_lp::LpOptions::new(), &mut clk)
        .expect("after frac");
    assert_eq!(after_frac.status(), milp_lp::Status::Optimal);
    assert_eq!(after_frac.objective(), Some(&rat(9, 1)));
    assert_eq!(after_frac.primal(y), Some(&rat(3, 2)));
}

#[test]
fn scaling_method_and_presolve_mode_parity() {
    let x = milp_lp::Var::from_slot(0);
    let y = milp_lp::Var::from_slot(1);
    let z = milp_lp::Var::from_slot(2);
    let make_session = || {
        milp_lp::ExactLpSession::from_rational(
            &[
                (Some(rat(0, 1)), Some(rat(10, 1))),
                (Some(rat(0, 1)), Some(rat(10, 1))),
                (Some(rat(0, 1)), Some(rat(10, 1))),
            ],
            &[
                (
                    vec![(x, rat(1, 1)), (y, rat(2, 1)), (z, rat(1, 1))],
                    Some(rat(4, 1)),
                    Some(rat(8, 1)),
                ),
                (vec![(x, rat(3, 1)), (y, rat(-1, 1))], Some(rat(1, 1)), None),
                (vec![(z, rat(1, 1))], Some(rat(2, 1)), Some(rat(2, 1))),
            ],
            milp_lp::LpSense::Minimize,
            &[(x, rat(5, 1)), (y, rat(1, 1)), (z, rat(3, 1))],
            &rat(2, 1),
            simplex_policy::SimplexPolicy::default(),
        )
        .expect("builds session")
    };

    let mut base_clk = main_clock();
    let mut base_sess = make_session();
    let base = base_sess
        .solve(&milp_lp::LpOptions::new(), &mut base_clk)
        .expect("base solves");
    assert_eq!(base.status(), milp_lp::Status::Optimal);
    let expected_obj = base.objective().expect("obj").clone();

    for scaling in [milp_lp::LpScaling::Equilibrated, milp_lp::LpScaling::None] {
        for method in [
            milp_lp::LpMethod::Dual,
            milp_lp::LpMethod::Primal,
            milp_lp::LpMethod::Sifting,
            milp_lp::LpMethod::Auto,
        ] {
            for presolve in [
                milp_lp::LpPresolve::Off,
                milp_lp::LpPresolve::Auto,
                milp_lp::LpPresolve::Force,
            ] {
                let mut sess = make_session();
                let mut clk = main_clock();
                let opts = milp_lp::LpOptions::new()
                    .with_scaling(scaling)
                    .with_method(method)
                    .with_presolve(presolve)
                    .with_seed(42);
                let sol = sess.solve(&opts, &mut clk).expect("solves");
                assert_eq!(
                    sol.status(),
                    milp_lp::Status::Optimal,
                    "{scaling:?} {method:?} {presolve:?}"
                );
                assert_eq!(
                    sol.objective(),
                    Some(&expected_obj),
                    "{scaling:?} {method:?} {presolve:?}"
                );
            }
        }
    }
}

#[test]
fn scaling_and_seed_propagate_on_non_presolved_and_modified_sessions() {
    let (mut sess, x, _) = make_sample_session();
    let mut clk = main_clock();

    // Non-presolved fresh solve must update both scaling mode and seed on the inner session.
    let opts_none = milp_lp::LpOptions::new()
        .with_presolve(milp_lp::LpPresolve::Off)
        .with_scaling(milp_lp::LpScaling::None)
        .with_seed(99);
    let sol1 = sess.solve(&opts_none, &mut clk).expect("solves none");
    assert_eq!(sol1.status(), milp_lp::Status::Optimal);
    assert_eq!(sol1.objective(), Some(&rat(10, 1)));
    assert_eq!(
        sess.inner_session().policy().scaling.mode,
        simplex_policy::Scaling::BoxRow
    );
    assert_eq!(sess.inner_session().policy().perturbation.seed, 99);

    // Already-solved (modified) session switching back to Equilibrated with a new seed.
    let opts_eq = milp_lp::LpOptions::new()
        .with_presolve(milp_lp::LpPresolve::Off)
        .with_scaling(milp_lp::LpScaling::Equilibrated)
        .with_seed(123);
    let sol2 = sess.solve(&opts_eq, &mut clk).expect("solves equilibrated");
    assert_eq!(sol2.status(), milp_lp::Status::Optimal);
    assert_eq!(sol2.objective(), Some(&rat(10, 1)));
    assert_eq!(
        sess.inner_session().policy().scaling.mode,
        simplex_policy::Scaling::Equilibrated
    );
    assert_eq!(sess.inner_session().policy().perturbation.seed, 123);

    // After tightening a bound, switching back to None still takes effect and preserves optimum.
    assert_eq!(
        sess.tighten_bound(x, milp_lp::Side::Upper, &rat(1, 1))
            .expect("tightens x"),
        milp_lp::Tightened::Applied
    );
    let opts_after = milp_lp::LpOptions::new()
        .with_presolve(milp_lp::LpPresolve::Off)
        .with_scaling(milp_lp::LpScaling::None)
        .with_seed(7);
    let sol3 = sess
        .solve(&opts_after, &mut clk)
        .expect("solves after tighten");
    assert_eq!(sol3.status(), milp_lp::Status::Optimal);
    assert_eq!(sol3.objective(), Some(&rat(9, 1)));
    assert_eq!(
        sess.inner_session().policy().scaling.mode,
        simplex_policy::Scaling::BoxRow
    );
    assert_eq!(sess.inner_session().policy().perturbation.seed, 7);
}

#[test]
fn unbounded_coupled_recession_ray_and_bounded_cone() {
    // Free x, y with -3 <= x - y <= 1, min -x - 2y: no single edge carries x = y = t.
    let x = milp_lp::Var::from_slot(0);
    let y = milp_lp::Var::from_slot(1);
    let mut sess = milp_lp::ExactLpSession::from_rational(
        &[(None, None), (None, None)],
        &[(
            vec![(x, rat(1, 1)), (y, rat(-1, 1))],
            Some(rat(-3, 1)),
            Some(rat(1, 1)),
        )],
        milp_lp::LpSense::Minimize,
        &[(x, rat(-1, 1)), (y, rat(-2, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("builds unbounded session");

    let mut clk = main_clock();
    let sol = sess
        .solve(&milp_lp::LpOptions::new(), &mut clk)
        .expect("solves unbounded");
    assert_eq!(sol.status(), milp_lp::Status::Unbounded);
    let ray = sol.ray().expect("ray present");
    assert_eq!(ray.step(x), ray.step(y));
    assert!(ray.step(x) > 0);
    assert!(recession::verify_linear_recession_ray(
        sess.mirror().prime_bounds(),
        sess.mirror().rows(),
        &sess.mirror().objective().terms,
        &[ray.step(x), ray.step(y)],
    ));

    // Bounded recession cone check: x, y free, 3x + y >= 5, x + 2y >= 4, min x + y.
    let bounded_sess = milp_lp::ExactLpSession::from_rational(
        &[(None, None), (None, None)],
        &[
            (vec![(x, rat(3, 1)), (y, rat(1, 1))], Some(rat(5, 1)), None),
            (vec![(x, rat(1, 1)), (y, rat(2, 1))], Some(rat(4, 1)), None),
        ],
        milp_lp::LpSense::Minimize,
        &[(x, rat(1, 1)), (y, rat(1, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("builds bounded free session");
    let mirror = bounded_sess.mirror().as_view();
    let mut rec_clk = main_clock();
    let verdict = recession::try_settle(
        &mirror,
        simplex_policy::SimplexPolicy::default(),
        milp_simplex::solve::Budget::new(milp_simplex::solve::Pivots::new(1000)),
        None,
        &mut rec_clk,
    )
    .expect("settles the recession cone");
    assert_eq!(verdict, recession::RecessionVerdict::Bounded);

    // Shifted-point feasibility helper.
    assert!(recession::shifted_point_feasible(
        &[(None, None), (None, None)],
        &[milp_lp::MirrorRow {
            terms: vec![(0, 1), (1, -1)],
            range: Some(domain::Range::between(-3, 1).expect("range")),
            scale: rat(1, 1),
        }],
        &[big_rat(0, 1), big_rat(0, 1)],
        &[big_rat(1, 1), big_rat(1, 1)],
    ));
}

#[test]
fn detclock_prefix_determinism_and_cancellation() {
    let run = |opts: &milp_lp::LpOptions| {
        let (mut sess, _, _) = make_sample_session();
        let mut clk = main_clock();
        let sol = sess.solve(opts, &mut clk).expect("solves");
        (sol, clk.spent_sub_ticks())
    };

    let (sol_a, ticks_a) = run(&milp_lp::LpOptions::new().with_seed(17));
    let (sol_b, ticks_b) = run(&milp_lp::LpOptions::new().with_seed(17));
    assert_eq!(sol_a, sol_b);
    assert_eq!(ticks_a, ticks_b);

    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let (sol_c, _) = run(&milp_lp::LpOptions::new().with_cancel(cancel));
    assert_eq!(sol_c.status(), milp_lp::Status::Unsolved);
    assert_eq!(sol_c.stop_reason(), Some(milp_lp::StopReason::Cancelled));
}

#[test]
fn verify_i128_and_bigint_fallback_parity() {
    let col = verify::ActiveCol {
        lower: 0,
        upper: 10,
        free_lower: verify::SideFreedom::Bounded,
        free_upper: verify::SideFreedom::Bounded,
    };
    let cols = [col, col, col];
    let terms0 = [(0_usize, 1_i64), (1_usize, 2_i64)];
    let terms1 = [(1_usize, 1_i64), (2_usize, 1_i64)];
    let rows = [
        verify::RowInfo {
            terms: &terms0,
            range: Some(domain::Range::AtLeast(4)),
            box_lower: 4,
            box_upper: 30,
            free_lower: verify::SideFreedom::Bounded,
            free_upper: verify::SideFreedom::Free,
        },
        verify::RowInfo {
            terms: &terms1,
            range: Some(domain::Range::AtLeast(3)),
            box_lower: 3,
            box_upper: 20,
            free_lower: verify::SideFreedom::Bounded,
            free_upper: verify::SideFreedom::Free,
        },
    ];
    let costs_min = [3_i64, 5, 2];
    let col_statuses = [
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Basic,
        simplex_snapshot::Status::Basic,
    ];
    let row_statuses = [
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Lower,
    ];
    let col_to_basic = [u32::MAX, 0, 1];
    let nonbasic_rows = [0_u32, 1];

    let ctx = verify::EvalContext {
        cols: &cols,
        rows: &rows,
        costs_min: &costs_min,
        offset_min: 7,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        need_duals: verify::NeedDuals::Yes,
    };

    // Solution: x0=0, x1=2, x2=1; y0=3/2, y1=2 (since 2*y0+y1=5, y1=2 => rc0=3-3/2=3/2 >= 0).
    let factor: num_bigint::BigInt = num_bigint::BigInt::from(1_i128) << 130_usize;
    let x_small = [num_bigint::BigInt::from(2), num_bigint::BigInt::from(1)];
    let x_big = [
        num_bigint::BigInt::from(2) * &factor,
        num_bigint::BigInt::from(1) * &factor,
    ];
    let d_small = num_bigint::BigInt::one();
    let d_big = factor.clone();

    let p_small =
        verify::verify_primals(&ctx, &[0, 0, 0], &x_small, &d_small).expect("small primal");
    let p_big = verify::verify_primals(&ctx, &[0, 0, 0], &x_big, &d_big).expect("big primal");
    assert_eq!(p_small, p_big);
    assert!(matches!(p_small, verify::PrimalCheck::Exact { .. }));

    let y_small = [num_bigint::BigInt::from(3), num_bigint::BigInt::from(4)];
    let y_big = [
        num_bigint::BigInt::from(3) * &factor,
        num_bigint::BigInt::from(4) * &factor,
    ];
    let yd_small = num_bigint::BigInt::from(2);
    let yd_big = num_bigint::BigInt::from(2) * &factor;

    let d_check_small = verify::verify_duals(&ctx, &y_small, &yd_small).expect("small dual");
    let d_check_big = verify::verify_duals(&ctx, &y_big, &yd_big).expect("big dual");
    assert_eq!(d_check_small, d_check_big);
    assert!(matches!(d_check_small, verify::DualCheck::Exact { .. }));

    let b_small = verify::verify_duals_and_bound(&ctx, &y_small, &yd_small).expect("small bound");
    let b_big = verify::verify_duals_and_bound(&ctx, &y_big, &yd_big).expect("big bound");
    assert_eq!(b_small, b_big);
    // obj = offset(7) + 3/2 * 4 + 2 * 3 = 7 + 6 + 6 = 19.
    assert_eq!(b_small, rat(19, 1));

    // Direct helper checks.
    let mut nums = vec![num_bigint::BigInt::from(3), num_bigint::BigInt::from(-5)];
    let mut den = num_bigint::BigInt::from(-2);
    verify::normalize_positive_den(&mut nums, &mut den);
    assert_eq!(den, num_bigint::BigInt::from(2));
    assert_eq!(
        nums,
        vec![num_bigint::BigInt::from(-3), num_bigint::BigInt::from(5)]
    );
    assert_eq!(verify::rational_from_i128_pair(6, 4), Some(rat(3, 2)));
    assert_eq!(verify::rational_from_i128_pair(6, 0), None);
    assert_eq!(
        verify::rational_from_big_pair(
            &(num_bigint::BigInt::from(6) * &factor),
            &(num_bigint::BigInt::from(4) * &factor)
        ),
        Some(rat(3, 2))
    );
    assert_eq!(
        verify::rational_from_big_pair(&num_bigint::BigInt::from(1), &num_bigint::BigInt::from(0)),
        None
    );
    assert!(verify::dual_row_sign_ok(
        &rows[0],
        simplex_snapshot::Status::Lower,
        verify::SignClass::Positive
    ));
    assert!(!verify::rc_sign_ok(
        &cols[0],
        simplex_snapshot::Status::Lower,
        verify::SignClass::Negative
    ));

    // Per-row rational verification across i128 and BigInt prime denominators.
    let big_p: [i128; 3] = [1_000_000_000_039, 1_000_000_000_061, 1_000_000_000_063];
    let vals: Vec<number::Rational> = big_p.into_iter().map(|p| rat(1, p)).collect();
    assert!(verify::verify_linear_row_rational(
        &[(0, 1), (1, 1), (2, 1)],
        domain::Range::AtMost(1),
        &vals,
    ));
    let bad_vals = vec![rat(1, 1), rat(1, big_p[1]), rat(1, big_p[2])];
    assert!(!verify::verify_linear_row_rational(
        &[(0, 1), (1, 1), (2, 1)],
        domain::Range::AtMost(1),
        &bad_vals,
    ));
}

#[test]
fn scale_dyadic_and_reconstruct_helpers() {
    // scale_rational_row + outward scaling + shift ceiling
    let cleared =
        scale::scale_rational_row([(0_u32, rat(1, 2)), (1, rat(1, 3))], None, Some(rat(5, 6)))
            .expect("clears");
    assert_eq!(cleared.terms, vec![(0, 3), (1, 2)]);
    assert_eq!(cleared.upper, Some(5));

    let outward = scale::scale_rational_row_outward(
        &[(0_u32, big_rat(1, 2)), (1, big_rat(1, 3))],
        None,
        Some(&big_rat(5, 6)),
        20,
    )
    .expect("outward");
    assert_eq!(outward.terms, vec![(0, 3), (1, 2)]);
    assert_eq!(outward.range, domain::Range::AtMost(5));

    assert!(matches!(
        scale::scale_rational_row_outward(
            &[(0_u32, big_rat(1, 1024))],
            None,
            Some(&big_rat(1, 1)),
            5
        ),
        Err(scale::ScalingError::MultiplierTooLarge { max_shift: 5 })
    ));
    assert_eq!(
        integer::lcm_bigint(&num_bigint::BigInt::from(6), &num_bigint::BigInt::from(10)),
        num_bigint::BigInt::from(30)
    );
    assert_eq!(
        scale::floor_rational(&big_rat(-5, 2)),
        num_bigint::BigInt::from(-3)
    );
    assert_eq!(
        scale::ceil_rational(&big_rat(-5, 2)),
        num_bigint::BigInt::from(-2)
    );

    // dyadic normalization
    assert_eq!(dyadic::from_simplex_parts(0, 0), None);
    assert_eq!(dyadic::from_simplex_parts(1, 1025), None);
    let m = dyadic::from_simplex_parts(12, 5).expect("normalized");
    assert_eq!(m.numerator, 3);
    assert_eq!(m.exponent, 3);
    assert_eq!(m.to_rational(), rat(3, 8));
    assert_eq!(dyadic::dyadic_parts_to_rational(3, -2), rat(12, 1));

    // reconstruct: DirectLinearSystem + RhsAcc + abort
    let mut rhs = reconstruct::RhsAcc::new(10);
    rhs.sub_prod(i64::MAX, i64::MAX);
    assert!(rhs.into_bigint().is_negative());

    let mut sys = reconstruct::DirectLinearSystem::with_capacity(2);
    sys.push_row(&[(0, 2), (1, 1)], num_bigint::BigInt::from(5));
    sys.push_row(&[(0, 1), (1, 3)], num_bigint::BigInt::from(5));
    let solved = sys
        .solve(
            2,
            linear::DixonPolicy::AlwaysFirst,
            linear::Limit::Unlimited,
            None,
        )
        .expect("solves 2x2");
    let (nums, den) = solved.solution;
    assert_eq!(
        reconstruct::rational_from_scaled_numerator(nums.first().expect("n0").clone(), &den),
        Some(rat(2, 1))
    );
    assert_eq!(
        reconstruct::rational_from_scaled_numerator(nums.get(1).expect("n1").clone(), &den),
        Some(rat(1, 1))
    );

    let aborted = clock::CancelToken::new();
    aborted.cancel();
    assert!(
        reconstruct::solve_primal_basis_system(
            2,
            &[vec![(0, 2), (1, 1)], vec![(0, 1), (1, 3)]],
            &[num_bigint::BigInt::from(5), num_bigint::BigInt::from(5)],
            linear::Limit::Unlimited,
            Some(&aborted),
        )
        .is_none()
    );
    assert!(
        reconstruct::solve_dual_basis_system(
            2,
            &[vec![(0, 2), (1, 1)], vec![(0, 1), (1, 3)]],
            &[num_bigint::BigInt::from(1), num_bigint::BigInt::from(1)],
            linear::Limit::Unlimited,
            Some(&aborted),
        )
        .is_none()
    );
}

#[test]
fn scale_outward_rejects_crossed_infinite_and_combines_duplicates() {
    // Regression: crossed rational range [5/4, 6/5] must not round outward into [1, 2].
    assert_eq!(
        scale::scale_rational_row_outward(
            &[(0_u32, big_rat(1, 1))],
            Some(&big_rat(5, 4)),
            Some(&big_rat(6, 5)),
            20,
        ),
        Err(scale::ScalingError::CrossedRange)
    );
    assert_eq!(
        scale::scale_rational_row_outward(&[(0_u32, big_rat(1, 1))], None, None, 20),
        Err(scale::ScalingError::InfiniteConstraint)
    );
    // Duplicate terms that cancel to zero must return EmptyTerms.
    assert_eq!(
        scale::scale_rational_row_outward(
            &[(0_u32, big_rat(1, 3)), (0_u32, big_rat(-1, 3))],
            None,
            Some(&big_rat(0, 1)),
            20,
        ),
        Err(scale::ScalingError::EmptyTerms)
    );
    // Duplicate non-cancelling terms must be summed cleanly in ascending key order.
    let combined = scale::scale_rational_row_outward(
        &[
            (1_u32, big_rat(1, 2)),
            (0_u32, big_rat(1, 3)),
            (0_u32, big_rat(1, 6)),
        ],
        Some(&big_rat(0, 1)),
        Some(&big_rat(1, 1)),
        20,
    )
    .expect("combines duplicates");
    assert_eq!(combined.terms, vec![(0, 1), (1, 1)]);
    assert_eq!(combined.range, domain::Range::between(0, 2).expect("range"));

    // Exact clearing rejects coefficients exceeding i64 domain limits and duplicate cancellation.
    assert_eq!(
        scale::scale_rational_row(
            [(0_u32, rat(1, 1)), (0, rat(-1, 1))],
            Some(rat(0, 1)),
            Some(rat(0, 1)),
        ),
        Err(scale::ScalingError::EmptyTerms)
    );
    assert_eq!(
        scale::scale_rational_row(
            [(0_u32, rat(i128::from(i64::MAX) + 1, 1))],
            Some(rat(1, 1)),
            None,
        ),
        Err(scale::ScalingError::OutOfRange)
    );
}

#[test]
fn dyadic_and_direct_linear_system_extreme_edge_cases() {
    // Boundary exponents and i64::MIN normalization.
    let min_num = dyadic::from_simplex_parts(i64::MIN, 0).expect("i64::MIN normalized");
    assert_eq!(min_num.numerator, -1);
    assert_eq!(min_num.exponent, -63);
    assert_eq!(min_num.to_rational(), rat(i128::from(i64::MIN), 1));

    assert!(dyadic::from_simplex_parts(1, i16::try_from(dyadic::MAX_EXPONENT).unwrap()).is_some());
    assert!(dyadic::from_simplex_parts(1, -i16::try_from(dyadic::MAX_EXPONENT).unwrap()).is_some());
    assert_eq!(
        dyadic::from_simplex_parts(1, -i16::try_from(dyadic::MAX_EXPONENT + 1).unwrap()),
        None
    );

    // Zero denominator rejected.
    assert_eq!(
        reconstruct::rational_from_scaled_numerator(
            num_bigint::BigInt::from(1),
            &num_bigint::BigInt::zero()
        ),
        None
    );

    // DirectLinearSystem promotes cleanly to BigInt when duplicate terms overflow i64.
    let mut sys = reconstruct::DirectLinearSystem::with_capacity(2);
    sys.push_row(
        &[(0, i64::MAX), (0, 2), (1, 1)],
        num_bigint::BigInt::from(i64::MAX) + 3,
    );
    sys.push_row(&[(1, 1)], num_bigint::BigInt::from(1));
    assert_eq!(sys.row_count(), 2);
    assert_eq!(sys.nnz(), 3);
    let solved = sys
        .solve(
            2,
            linear::DixonPolicy::AlwaysFirst,
            linear::Limit::Unlimited,
            None,
        )
        .expect("solves promoted wide system");
    let (nums, den) = solved.solution;
    assert_eq!(
        reconstruct::rational_from_scaled_numerator(nums.first().expect("x0").clone(), &den),
        Some(rat(1, 1))
    );
    assert_eq!(
        reconstruct::rational_from_scaled_numerator(nums.get(1).expect("x1").clone(), &den),
        Some(rat(1, 1))
    );
}

#[test]
fn verify_empty_row_dual_sign_only_allows_zero() {
    // Regression: a tautological empty row carries Free sides and only admits a zero dual.
    let empty_row = verify::RowInfo {
        terms: &[],
        range: None,
        box_lower: 0,
        box_upper: 0,
        free_lower: verify::SideFreedom::Free,
        free_upper: verify::SideFreedom::Free,
    };
    assert!(verify::dual_row_sign_ok(
        &empty_row,
        simplex_snapshot::Status::Lower,
        verify::SignClass::Zero,
    ));
    assert!(!verify::dual_row_sign_ok(
        &empty_row,
        simplex_snapshot::Status::Lower,
        verify::SignClass::Positive,
    ));
    assert!(!verify::dual_row_sign_ok(
        &empty_row,
        simplex_snapshot::Status::Upper,
        verify::SignClass::Negative,
    ));

    // Active rows built by external verifiers may set `range: None` with bounded sides and
    // must still accept complementary nonzero multipliers.
    let active_bounded = verify::RowInfo {
        terms: &[(0, 1)],
        range: None,
        box_lower: 2,
        box_upper: 5,
        free_lower: verify::SideFreedom::Bounded,
        free_upper: verify::SideFreedom::Bounded,
    };
    assert!(verify::dual_row_sign_ok(
        &active_bounded,
        simplex_snapshot::Status::Lower,
        verify::SignClass::Positive,
    ));
    assert!(verify::dual_row_sign_ok(
        &active_bounded,
        simplex_snapshot::Status::Upper,
        verify::SignClass::Negative,
    ));
    assert!(!verify::dual_row_sign_ok(
        &active_bounded,
        simplex_snapshot::Status::Lower,
        verify::SignClass::Negative,
    ));
}

#[test]
fn free_vars_empty_rows_zero_rhs_and_maximize_unbounded_ray() {
    // Doubly free and singly free variables with zero RHS equality and tautological cuts.
    let x = milp_lp::Var::from_slot(0);
    let y = milp_lp::Var::from_slot(1);
    let mut sess = milp_lp::ExactLpSession::from_rational(
        &[(None, None), (None, Some(rat(5, 1)))],
        &[
            (
                vec![(x, rat(1, 1)), (y, rat(-1, 1))],
                Some(rat(0, 1)),
                Some(rat(0, 1)),
            ),
            (
                vec![(x, rat(1, 1)), (y, rat(1, 1))],
                Some(rat(2, 1)),
                Some(rat(6, 1)),
            ),
        ],
        milp_lp::LpSense::Maximize,
        &[(x, rat(1, 1)), (y, rat(2, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");

    // Empty / cancelling tautological rows accepted; contradicting empty row rejected.
    let empty_id = sess.add_cut_row(&[], None).expect("empty tautological row");
    assert_eq!(empty_id, milp_lp::Row::from_slot(2));
    let cancel_ok = sess
        .add_cut_row(
            &[(x, rat(2, 1)), (x, rat(-2, 1))],
            Some(domain::Range::Equal(0)),
        )
        .expect("cancelling zero row");
    assert_eq!(cancel_ok, milp_lp::Row::from_slot(3));
    assert_eq!(
        sess.add_cut_row(
            &[(x, rat(1, 1)), (x, rat(-1, 1))],
            Some(domain::Range::AtLeast(1)),
        ),
        Err(milp_lp::LpError::UnreachableRow)
    );

    let mut clk = main_clock();
    for scaling in [milp_lp::LpScaling::Equilibrated, milp_lp::LpScaling::None] {
        let sol = sess
            .solve(
                &milp_lp::LpOptions::new()
                    .with_scaling(scaling)
                    .with_presolve(milp_lp::LpPresolve::Off),
                &mut clk,
            )
            .expect("solves");
        assert_eq!(sol.status(), milp_lp::Status::Optimal);
        assert_eq!(sol.primal(x), Some(&rat(3, 1)));
        assert_eq!(sol.primal(y), Some(&rat(3, 1)));
        assert_eq!(sol.objective(), Some(&rat(9, 1)));
    }

    // Maximize unbounded ray sign convention: x + y -> +inf along (+1, +1) with c_min^T d < 0.
    let mut unb = milp_lp::ExactLpSession::from_rational(
        &[(Some(rat(0, 1)), None), (Some(rat(0, 1)), None)],
        &[(
            vec![(x, rat(1, 1)), (y, rat(-1, 1))],
            Some(rat(0, 1)),
            Some(rat(0, 1)),
        )],
        milp_lp::LpSense::Maximize,
        &[(x, rat(2, 1)), (y, rat(3, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("unbounded max session");
    let unb_sol = unb
        .solve(&milp_lp::LpOptions::new(), &mut clk)
        .expect("solves unbounded max");
    assert_eq!(unb_sol.status(), milp_lp::Status::Unbounded);
    let ray = unb_sol.ray().expect("ray");
    assert!(ray.step(x) > 0);
    assert_eq!(ray.step(x), ray.step(y));
    assert!(recession::verify_linear_recession_ray(
        unb.mirror().prime_bounds(),
        unb.mirror().rows(),
        &unb.mirror().objective().terms,
        &[ray.step(x), ray.step(y)],
    ));

    // Out-of-bounds term slot in verify_linear_recession_ray must fail closed.
    assert!(!recession::verify_linear_recession_ray(
        &[(None, None)],
        &[milp_lp::MirrorRow {
            terms: vec![(5, 1)],
            range: Some(domain::Range::AtMost(0)),
            scale: rat(1, 1),
        }],
        &[(0, -1)],
        &[1],
    ));
    assert!(!recession::verify_linear_recession_ray(
        &[(None, None)],
        &[],
        &[(3, -1)],
        &[1],
    ));
    // i128 overflow in verify_linear_recession_ray fails closed.
    assert!(!recession::verify_linear_recession_ray(
        &[(None, None)],
        &[milp_lp::MirrorRow {
            terms: vec![(0, i64::MAX)],
            range: Some(domain::Range::Equal(0)),
            scale: rat(1, 1),
        }],
        &[(0, -1)],
        &[i128::MAX],
    ));
}

#[test]
fn fractional_bounds_farkas_scaling_parity_and_chained_rescales() {
    // Fractional variable bounds + fractional rows: individually reachable rows whose
    // combination is infeasible under both scaling modes (forces a real multi-row Farkas proof).
    let x = milp_lp::Var::from_slot(0);
    let y = milp_lp::Var::from_slot(1);
    for scaling in [milp_lp::LpScaling::Equilibrated, milp_lp::LpScaling::None] {
        let mut sess = milp_lp::ExactLpSession::from_rational(
            &[
                (Some(rat(0, 1)), Some(rat(1, 2))),
                (Some(rat(0, 1)), Some(rat(1, 1))),
            ],
            &[
                (vec![(x, rat(1, 1)), (y, rat(1, 1))], Some(rat(1, 1)), None),
                (vec![(x, rat(1, 1)), (y, rat(-1, 1))], Some(rat(1, 2)), None),
            ],
            milp_lp::LpSense::Minimize,
            &[(x, rat(1, 1)), (y, rat(1, 1))],
            &rat(0, 1),
            simplex_policy::SimplexPolicy::default(),
        )
        .expect("infeasible fractional session");
        let mut clk = main_clock();
        let sol = sess
            .solve(
                &milp_lp::LpOptions::new()
                    .with_scaling(scaling)
                    .with_presolve(milp_lp::LpPresolve::Off),
                &mut clk,
            )
            .expect("solves");
        assert_eq!(sol.status(), milp_lp::Status::Infeasible);
        let farkas = sol.farkas().expect("farkas proof");
        assert!(farkas.margin().is_positive());
        let mults = farkas.multipliers();
        assert!(!mults.is_empty());
        // Contract: non-zero multipliers sorted in strictly ascending row order.
        for pair in mults {
            assert!(!pair.1.is_zero());
        }
        for win in mults.windows(2) {
            if let [a, b] = win {
                assert!(a.0 < b.0);
            }
        }
    }

    // Chained fractional tighten_bound calls rescale column twice, then restore cleanly.
    let mut sess = milp_lp::ExactLpSession::from_rational(
        &[(Some(rat(0, 1)), Some(rat(2, 1)))],
        &[(vec![(x, rat(1, 1))], Some(rat(0, 1)), Some(rat(2, 1)))],
        milp_lp::LpSense::Maximize,
        &[(x, rat(6, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");
    let mut clk = main_clock();
    let m0 = sess.mark();
    assert_eq!(
        sess.tighten_bound(x, milp_lp::Side::Lower, &rat(1, 3))
            .expect("lo 1/3"),
        milp_lp::Tightened::Applied
    );
    assert_eq!(
        sess.tighten_bound(x, milp_lp::Side::Upper, &rat(1, 2))
            .expect("hi 1/2"),
        milp_lp::Tightened::Applied
    );
    assert_eq!(
        sess.tighten_bound(x, milp_lp::Side::Upper, &rat(1, 2))
            .expect("same hi"),
        milp_lp::Tightened::Unchanged
    );
    assert_eq!(
        sess.tighten_bound(x, milp_lp::Side::Lower, &rat(2, 3))
            .expect("crossed"),
        milp_lp::Tightened::Empty
    );
    assert!(matches!(
        sess.tighten_bound(x, milp_lp::Side::Lower, &rat(1, 4)),
        Err(milp_lp::LpError::WidensBound { .. })
    ));
    let s1 = sess
        .solve(&milp_lp::LpOptions::new(), &mut clk)
        .expect("s1");
    assert_eq!(s1.status(), milp_lp::Status::Optimal);
    assert_eq!(s1.primal(x), Some(&rat(1, 2)));
    assert_eq!(s1.objective(), Some(&rat(3, 1)));

    sess.restore(m0).expect("restore m0");
    let s0 = sess
        .solve(&milp_lp::LpOptions::new(), &mut clk)
        .expect("s0");
    assert_eq!(s0.status(), milp_lp::Status::Optimal);
    assert_eq!(s0.primal(x), Some(&rat(2, 1)));
    assert_eq!(s0.objective(), Some(&rat(12, 1)));
}

#[test]
fn work_limit_zero_cancel_and_presolve_pivot_limit_stop_reason() {
    let (mut sess, _, _) = make_sample_session();
    let mut clk = main_clock();

    // Pre-set cancel takes effect even when work_limit is 0.
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let cancelled = sess
        .solve(
            &milp_lp::LpOptions::new()
                .with_cancel(cancel)
                .with_work_limit(0),
            &mut clk,
        )
        .expect("cancelled");
    assert_eq!(cancelled.status(), milp_lp::Status::Unsolved);
    assert_eq!(
        cancelled.stop_reason(),
        Some(milp_lp::StopReason::Cancelled)
    );
    assert_eq!(clk.spent_sub_ticks(), 0);

    // work_limit = 0 stops immediately with WorkLimit and spends zero clock work.
    let zero_work = sess
        .solve(
            &milp_lp::LpOptions::new()
                .with_presolve(milp_lp::LpPresolve::Auto)
                .with_work_limit(0),
            &mut clk,
        )
        .expect("work limit 0");
    assert_eq!(zero_work.status(), milp_lp::Status::Unsolved);
    assert_eq!(
        zero_work.stop_reason(),
        Some(milp_lp::StopReason::WorkLimit)
    );
    assert_eq!(clk.spent_sub_ticks(), 0);

    // Regression: pivot_limit hit during presolved solve must report StopReason::WorkLimit.
    let x = milp_lp::Var::from_slot(0);
    let y = milp_lp::Var::from_slot(1);
    let z = milp_lp::Var::from_slot(2);
    let mut ps_sess = milp_lp::ExactLpSession::from_rational(
        &[
            (Some(rat(0, 1)), Some(rat(10, 1))),
            (Some(rat(0, 1)), Some(rat(10, 1))),
            (Some(rat(0, 1)), Some(rat(10, 1))),
        ],
        &[
            (
                vec![(x, rat(1, 1)), (y, rat(2, 1)), (z, rat(1, 1))],
                Some(rat(4, 1)),
                Some(rat(8, 1)),
            ),
            (vec![(x, rat(3, 1)), (y, rat(-1, 1))], Some(rat(1, 1)), None),
        ],
        milp_lp::LpSense::Minimize,
        &[(x, rat(5, 1)), (y, rat(1, 1)), (z, rat(3, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("presolve session");
    let mut ps_clk = main_clock();
    let piv_stop = ps_sess
        .solve(
            &milp_lp::LpOptions::new()
                .with_presolve(milp_lp::LpPresolve::Force)
                .with_pivot_limit(0),
            &mut ps_clk,
        )
        .expect("pivot limit 0");
    assert_eq!(piv_stop.status(), milp_lp::Status::Unsolved);
    assert_eq!(piv_stop.stop_reason(), Some(milp_lp::StopReason::WorkLimit));
}
