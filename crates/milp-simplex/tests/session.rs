#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Public integration tests for `Session`, `SimplexPolicy`, `DetClock` chunked prefix determinism,
//! `DummyClockGuard` certificate verification, and `BoundEvaluationPolicy`.

use std::sync::Arc;

use milp_core::clock;
use milp_simplex::model::{builder, column, row, term};
use milp_simplex::{bound, cert, policy, session, solve};

fn knapsack_lp() -> (Arc<milp_simplex::model::Model>, Vec<column::Id>) {
    let mut b = builder::Builder::new();
    let cols: Vec<_> = (0..6)
        .map(|_| b.column(column::Bounds::new(0, 1).unwrap()).unwrap())
        .collect();
    let weights = [4_i64, 3, 5, 2, 6, 3];
    let costs = [7_i64, 5, 9, 3, 10, 4];

    b.row(
        term::Terms::from_values(cols.iter().copied().zip(weights)).unwrap(),
        row::Range::AtLeast(11),
    )
    .unwrap();
    b.row(
        term::Terms::from_values(cols.iter().copied().zip([1, 2, 1, 1, 2, 1])).unwrap(),
        row::Range::AtMost(5),
    )
    .unwrap();
    let (b, _) = b
        .objective(term::Terms::from_values(cols.iter().copied().zip(costs)).unwrap())
        .unwrap();
    (Arc::new(b.build()), cols)
}

#[test]
fn det_clock_chunked_quantized_cap_matches_unchunked_solve() {
    let (model, cols) = knapsack_lp();
    let mut whole = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let mut whole_clock =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let whole_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)));
    let whole_obj = match whole
        .solve_with_clock(whole_req, None, &mut whole_clock)
        .unwrap()
    {
        solve::Outcome::Optimal(view) => view.objective(),
        other => panic!("expected Optimal, got {other:?}"),
    };

    let mut chunked = session::Session::new(model, policy::SimplexPolicy::default());
    let mut chunk_clock =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let cap_req = solve::Request::new(
        solve::Budget::new(solve::Pivots::new(1_000)).with_work(clock::QuantizedCap::from_ticks(1)),
    );
    let mut final_obj = None;
    for _ in 0..32 {
        match chunked
            .solve_with_clock(cap_req, None, &mut chunk_clock)
            .unwrap()
        {
            solve::Outcome::Optimal(view) => {
                for &c in &cols {
                    assert!(view.value(c).is_some());
                }
                final_obj = Some(view.objective());
                break;
            }
            solve::Outcome::Unsolved(unsolved) => {
                assert_eq!(unsolved.cause, solve::Cause::Budget);
            }
            other => panic!("unexpected chunked outcome: {other:?}"),
        }
    }
    assert_eq!(final_obj, Some(whole_obj));
    assert_eq!(chunked.counters().pivots, whole.counters().pivots);
    assert!(whole_clock.spent_ticks_f64() > 0.0);
}

#[test]
fn primal_dual_and_farkas_verify_under_dummy_clock_guard_zero_charge() {
    let mut b = builder::Builder::new();
    let x = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
    let y = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
    b.row(
        term::Terms::from_values([(x, 1), (y, 1)]).unwrap(),
        row::Range::AtMost(6),
    )
    .unwrap();
    let (b, _) = b
        .objective(term::Terms::from_values([(x, 1), (y, 2)]).unwrap())
        .unwrap();
    let model = Arc::new(b.build());

    let mut sess = session::Session::new(model, policy::SimplexPolicy::default());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)));

    let pd = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
        solve::Outcome::Optimal(view) => {
            assert!(view.safe_direct().unwrap().is_some());
            view.primal_dual().unwrap().unwrap()
        }
        other => panic!("expected Optimal, got {other:?}"),
    };
    let ticks_before_pd = clk.spent_ticks_f64();
    assert!(sess.verify_primal_dual_with_clock(&pd, &mut clk).unwrap());
    assert_eq!(clk.spent_ticks_f64(), ticks_before_pd);

    let mark = sess.mark();
    let _ = sess.tighten(x, bound::Side::Lower, 4).unwrap();
    let _ = sess.tighten(y, bound::Side::Lower, 4).unwrap();
    assert!(matches!(
        sess.verify_primal_dual(&pd),
        Err(cert::ConfirmationError::Stale)
    ));

    let farkas = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
        solve::Outcome::Infeasible(cert) => cert,
        other => panic!("expected Infeasible, got {other:?}"),
    };
    let ticks_before_farkas = clk.spent_ticks_f64();
    assert!(sess.verify_with_clock(&farkas, &mut clk).unwrap());
    assert_eq!(clk.spent_ticks_f64(), ticks_before_farkas);

    sess.undo(mark).unwrap();
    assert!(matches!(
        sess.verify_with_clock(&farkas, &mut clk),
        Err(cert::ConfirmationError::Stale)
    ));
}

#[test]
fn bound_evaluation_policies_steering_only_direct_each_asked() {
    let (model, _) = knapsack_lp();
    for mode in [
        policy::BoundEvaluationPolicy::Each,
        policy::BoundEvaluationPolicy::Direct,
        policy::BoundEvaluationPolicy::Asked,
        policy::BoundEvaluationPolicy::SteeringOnly,
    ] {
        let mut sess = session::Session::new(
            Arc::clone(&model),
            policy::SimplexPolicy {
                bound: mode,
                ..policy::SimplexPolicy::default()
            },
        );
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1))).with_bound(mode);
        let outcome = sess.solve(req).unwrap();
        match outcome {
            solve::Outcome::Unsolved(unsolved) => {
                if matches!(
                    mode,
                    policy::BoundEvaluationPolicy::Asked
                        | policy::BoundEvaluationPolicy::SteeringOnly
                ) {
                    assert!(unsolved.bound.is_none());
                }
            }
            solve::Outcome::Optimal(_) => {}
            other => panic!("unexpected outcome: {other:?}"),
        }
    }
}
