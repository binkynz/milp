//! What an optimal solve reports, and the bound it falls back on when verification fails.

use milp_core::clock;
use milp_exact::number;
use milp_simplex::{policy as simplex_policy, solve as simplex_solve};

use crate::session::{self, solve};
use crate::{ExactLpRelaxation as _, verify};

/// Free columns, so the safe bound rests on corrected multipliers. The optimum is 13/5 + 1.
fn free_columns() -> session::ExactLpSession {
    let (x, y) = (crate::Var::from_slot(0), crate::Var::from_slot(1));
    let rat = super::rat;

    session::ExactLpSession::from_rational(
        &[(None, None), (None, None)],
        &[
            (vec![(x, rat(3, 1)), (y, rat(1, 1))], Some(rat(5, 1)), None),
            (vec![(x, rat(1, 1)), (y, rat(2, 1))], Some(rat(4, 1)), None),
        ],
        crate::LpSense::Minimize,
        &[(x, rat(1, 1)), (y, rat(1, 1))],
        &rat(1, 1),
        simplex_policy::SimplexPolicy::default(),
    )
    .unwrap()
}

fn main_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
}

#[test]
fn a_failed_verification_reports_the_bound_read_at_the_optimum() {
    let mut lp = free_columns();
    let mut clk = main_clock();
    let anchor = lp.session.mark();
    let budget = simplex_solve::Budget::new(simplex_solve::Pivots::new(1_000));
    let request = simplex_solve::Request::new(budget)
        .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
    let simplex_solve::Outcome::Optimal(view) = lp
        .session
        .solve_with_clock(request, None, &mut clk)
        .unwrap()
    else {
        panic!("expected an optimum");
    };
    let standing = view.defer(anchor).unwrap();
    let eager = view.safe().unwrap().unwrap();
    let eager = lp
        .model
        .objective()
        .rescale
        .unscale(&number::Rational::from_value(eager.value()))
        .unwrap();

    // The count a verified optimum must leave at zero.
    assert!(lp.session.counters().touched.passes.bound > 0);

    // Cancelled, exact reconstruction gives up and so does polishing.
    let cancelled = clock::CancelToken::new();
    cancelled.cancel();
    let stopped = lp
        .finish_optimal(
            solve::CallBudget::from_options(&crate::LpOptions::new()),
            &standing,
            verify::NeedDuals::Yes,
            Some(&cancelled),
            &mut clk,
        )
        .unwrap();
    assert_eq!(stopped.status(), crate::Status::Unsolved);
    assert_eq!(stopped.stop_reason(), Some(crate::StopReason::Cancelled));
    assert_eq!(stopped.safe_dual_bound(), Some(&eager));
    assert!(eager <= super::rat(18, 5));
}

#[test]
fn a_verified_optimum_never_evaluates_its_safe_bound() {
    let mut lp = free_columns();
    let solution = lp
        .solve(&crate::LpOptions::new(), &mut main_clock())
        .unwrap();
    assert_eq!(solution.objective(), Some(&super::rat(18, 5)));
    assert_eq!(solution.safe_dual_bound(), solution.objective());
    assert_eq!(lp.session.counters().touched.passes.bound, 0);
}

#[test]
fn skipping_duals_changes_nothing_else() {
    let solve = |duals| {
        let mut lp = free_columns();
        let mut clk = main_clock();
        let options = crate::LpOptions::new().with_duals(duals);
        let first = lp.solve(&options, &mut clk).unwrap();
        let again = lp.solve(&options, &mut clk).unwrap();
        (first, again, clk.take_delta())
    };
    let (full, full_again, full_work) = solve(crate::LpDuals::Report);
    let (bare, bare_again, bare_work) = solve(crate::LpDuals::Skip);
    assert_eq!(full_work, bare_work);
    for (full, bare) in [(full, bare), (full_again, bare_again)] {
        assert_eq!(full.duals(), [super::rat(1, 5), super::rat(2, 5)]);
        assert_eq!(full.reduced_costs().len(), 2);
        assert!(bare.duals().is_empty() && bare.reduced_costs().is_empty());

        assert_eq!(full.status(), bare.status());
        assert_eq!(full.objective(), bare.objective());
        assert_eq!(full.safe_dual_bound(), bare.safe_dual_bound());
        assert_eq!(full.primals(), bare.primals());
        assert_eq!(full.basis(), bare.basis());
        assert_eq!(full.pivots(), bare.pivots());
        assert_eq!(full.work_units(), bare.work_units());
    }
}
