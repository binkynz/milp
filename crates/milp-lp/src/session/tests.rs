#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_core::clock;
use milp_exact::number;
use milp_simplex::policy as simplex_policy;

use crate::ExactLpRelaxation as _;

fn rat(n: i128, d: i128) -> number::Rational {
    number::Rational::new(n, d).expect("valid rational")
}

#[test]
fn session_replace_objective_and_incremental_restore_preserve_warm_model() {
    let x = crate::Var::from_slot(0);
    let y = crate::Var::from_slot(1);
    let mut sess = super::ExactLpSession::from_rational(
        &[
            (Some(rat(0, 1)), Some(rat(4, 1))),
            (Some(rat(0, 1)), Some(rat(4, 1))),
        ],
        &[(vec![(x, rat(1, 1)), (y, rat(1, 1))], None, Some(rat(5, 1)))],
        crate::LpSense::Maximize,
        &[(x, rat(1, 1)), (y, rat(2, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let s1 = sess.solve(&crate::LpOptions::new(), &mut clk).expect("s1");
    assert_eq!(s1.status(), crate::Status::Optimal);
    assert_eq!(s1.objective(), Some(&rat(9, 1)));

    sess.replace_objective(
        crate::LpSense::Maximize,
        &[(x, rat(3, 1)), (y, rat(1, 1))],
        &rat(1, 1),
    )
    .expect("replace obj");
    let s2 = sess.solve(&crate::LpOptions::new(), &mut clk).expect("s2");
    assert_eq!(s2.status(), crate::Status::Optimal);
    assert_eq!(s2.objective(), Some(&rat(14, 1)));

    let mark = sess.mark();
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Upper, &rat(2, 1))
            .expect("tighten"),
        crate::Tightened::Applied
    );
    let s3 = sess.solve(&crate::LpOptions::new(), &mut clk).expect("s3");
    assert_eq!(s3.objective(), Some(&rat(10, 1)));
    sess.restore(mark).expect("restore");
    let s4 = sess.solve(&crate::LpOptions::new(), &mut clk).expect("s4");
    assert_eq!(s4.objective(), Some(&rat(14, 1)));
}

#[test]
fn session_rejects_empty_bounds_and_unreachable_row() {
    let x = crate::Var::from_slot(0);
    assert!(
        super::ExactLpSession::from_rational(
            &[(Some(rat(5, 1)), Some(rat(2, 1)))],
            &[],
            crate::LpSense::Minimize,
            &[],
            &rat(0, 1),
            simplex_policy::SimplexPolicy::default(),
        )
        .is_err()
    );

    let mut sess = super::ExactLpSession::from_rational(
        &[(Some(rat(0, 1)), Some(rat(2, 1)))],
        &[],
        crate::LpSense::Minimize,
        &[(x, rat(1, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");
    assert!(sess.add_rational_row(&[], Some(rat(1, 1)), None).is_err());
}

#[test]
fn restore_across_rescaling_preserves_appended_rows_and_replaced_objective() {
    let x = crate::Var::from_slot(0);
    let y = crate::Var::from_slot(1);
    let mut sess = super::ExactLpSession::from_rational(
        &[
            (Some(rat(0, 1)), Some(rat(4, 1))),
            (Some(rat(0, 1)), Some(rat(4, 1))),
        ],
        &[(vec![(x, rat(1, 1)), (y, rat(1, 1))], None, Some(rat(5, 1)))],
        crate::LpSense::Minimize,
        &[(x, rat(1, 1)), (y, rat(1, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let m1 = sess.mark();
    // Fractional tightenings trigger two column rescalings on `x` (scale 1 -> 3 -> 6).
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 3))
            .expect("lo 1/3"),
        crate::Tightened::Applied
    );
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 2))
            .expect("lo 1/2"),
        crate::Tightened::Applied
    );
    // Global non-trailed mutations after rescaling.
    sess.add_rational_row(&[(x, rat(1, 1)), (y, rat(1, 1))], None, Some(rat(3, 1)))
        .expect("append global cut");
    sess.replace_objective(
        crate::LpSense::Maximize,
        &[(x, rat(2, 1)), (y, rat(1, 1))],
        &rat(5, 1),
    )
    .expect("replace objective");
    assert_eq!(sess.num_rows(), 2);

    // Restore across both rescalings: `x` lower bound reverts to 0, while cut row and new obj persist.
    sess.restore(m1).expect("restore m1");
    assert_eq!(sess.num_rows(), 2);
    assert_eq!(
        sess.bounds(x),
        Some(crate::scale::EndpointPair {
            lower: Some(rat(0, 1)),
            upper: Some(rat(4, 1)),
        })
    );

    let sol = sess
        .solve(&crate::LpOptions::new(), &mut clk)
        .expect("solve");
    assert_eq!(sol.status(), crate::Status::Optimal);
    // Max 2x + y + 5 subject to x + y <= 3, 0 <= x, y <= 4 -> x = 3, y = 0, obj = 11.
    assert_eq!(sol.primal(x), Some(&rat(3, 1)));
    assert_eq!(sol.primal(y), Some(&rat(0, 1)));
    assert_eq!(sol.objective(), Some(&rat(11, 1)));
}

#[test]
fn restore_rejects_stale_mark_from_dead_rescaled_branch() {
    let x = crate::Var::from_slot(0);
    let mut sess = super::ExactLpSession::from_rational(
        &[(Some(rat(0, 1)), Some(rat(4, 1)))],
        &[],
        crate::LpSense::Minimize,
        &[(x, rat(1, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("session");

    let m1 = sess.mark();
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 3))
            .expect("rescale 1/3"),
        crate::Tightened::Applied
    );
    let m2 = sess.mark();
    sess.restore(m1).expect("restore m1");
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 5))
            .expect("rescale 1/5"),
        crate::Tightened::Applied
    );
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(2, 7))
            .expect("rescale 2/7"),
        crate::Tightened::Applied
    );
    assert_eq!(
        sess.restore(m2),
        Err(crate::LpError::StaleMark),
        "mark from undone rescaled branch must be rejected as stale"
    );

    // Mixed in-place -> restore -> rescale branch must also invalidate the old mark.
    sess.restore(m1).expect("restore m1 again");
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 1))
            .expect("in-place 1"),
        crate::Tightened::Applied
    );
    let m_inplace = sess.mark();
    sess.restore(m1).expect("restore m1 before rescale");
    assert_eq!(
        sess.tighten_bound(x, crate::Side::Lower, &rat(1, 3))
            .expect("rescale 1/3 again"),
        crate::Tightened::Applied
    );
    assert_eq!(
        sess.restore(m_inplace),
        Err(crate::LpError::StaleMark),
        "in-place mark from undone branch must be rejected after rescaled regrowth"
    );
}

#[test]
fn recession_settle_with_pivots_reports_executed_simplex_pivots() {
    let x = crate::Var::from_slot(0);
    let y = crate::Var::from_slot(1);
    let bounded_sess = super::ExactLpSession::from_rational(
        &[(None, None), (None, None)],
        &[
            (vec![(x, rat(3, 1)), (y, rat(1, 1))], Some(rat(5, 1)), None),
            (vec![(x, rat(1, 1)), (y, rat(2, 1))], Some(rat(4, 1)), None),
        ],
        crate::LpSense::Minimize,
        &[(x, rat(1, 1)), (y, rat(1, 1))],
        &rat(0, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .expect("bounded free session");
    let mirror = bounded_sess.mirror().as_view();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let (verdict, pivots) = crate::recession::settle_with_pivots(
        &mirror,
        simplex_policy::SimplexPolicy::default(),
        milp_simplex::solve::Budget::new(milp_simplex::solve::Pivots::new(1000)),
        None,
        &mut clk,
    );
    assert_eq!(verdict, crate::recession::RecessionVerdict::Bounded);
    assert!(
        pivots > 0,
        "recession LP solve must report its executed simplex pivots"
    );
}

#[test]
fn from_problem_indexes_rescale_objectives_by_objective_slot() {
    use milp_core::problem;

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // Case 1: unused ObjectiveId(0) + active Maximize ObjectiveId(1) with sigma != 1 and constant != 0.
    let mut b = problem::builder::Builder::new();
    let x = b.add_continuous(0_i64, 4_i64).expect("col");
    let _unused = b.objective(vec![(x, 1)]).expect("unused obj");
    let _lvl = b
        .add_level(
            problem::objective::Sense::Maximize,
            vec![(x, rat(1, 2))],
            rat(7, 2),
            problem::objective::HoldRule::Exact,
        )
        .expect("level");
    let prob = b.build().expect("build");
    let (_, lvl0) = prob.objectives().levels().next().expect("lvl0");
    assert_eq!(lvl0.objective().slot(), 1);
    let mut sess =
        super::ExactLpSession::from_problem(&prob, simplex_policy::SimplexPolicy::default())
            .expect("from_problem");
    let sol = sess
        .solve(&crate::LpOptions::new(), &mut clk)
        .expect("solve");
    assert_eq!(sol.status(), crate::Status::Optimal);
    // max (1/2)x + 7/2 on [0, 4] = 2 + 7/2 = 11/2.
    assert_eq!(sol.objective(), Some(&rat(11, 2)));

    // Case 2: unused ObjectiveId(0) + rescaled PendingLevel::Raw on ObjectiveId(1) with non-zero offset.
    let mut b_raw = problem::builder::Builder::new();
    let y = b_raw
        .add_continuous(rat(0, 1), rat(3, 2))
        .expect("scaled col");
    let _unused_raw = b_raw.objective(vec![(y, 1)]).expect("unused raw obj");
    let obj1 = b_raw.objective(vec![(y, 2)]).expect("active raw obj");
    assert_eq!(obj1.slot(), 1);
    b_raw
        .level(problem::objective::Level::new(
            obj1,
            11,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .expect("raw level");
    let prob_raw = b_raw.build().expect("build raw");
    let (_, lvl0_raw) = prob_raw.objectives().levels().next().expect("lvl0 raw");
    assert_eq!(lvl0_raw.offset(), 0);
    let mut sess_raw =
        super::ExactLpSession::from_problem(&prob_raw, simplex_policy::SimplexPolicy::default())
            .expect("from_problem raw");
    let sol_raw = sess_raw
        .solve(&crate::LpOptions::new(), &mut clk)
        .expect("solve raw");
    assert_eq!(sol_raw.status(), crate::Status::Optimal);
    // min 2 * y_scaled + 11 for y_scaled in [0, 3] = 11.
    assert_eq!(sol_raw.objective(), Some(&rat(11, 1)));
}
