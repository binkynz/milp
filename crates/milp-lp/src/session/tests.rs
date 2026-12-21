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
