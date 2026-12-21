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
        solve::Outcome::Optimal(view) => view.objective().unwrap(),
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
                final_obj = Some(view.objective().unwrap());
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

fn scaled_knapsack_lp(n: usize) -> (Arc<milp_simplex::model::Model>, Vec<column::Id>) {
    let mut b = builder::Builder::new();
    let cols: Vec<_> = (0..n)
        .map(|_| b.column(column::Bounds::new(0, 1).unwrap()).unwrap())
        .collect();
    let weights: Vec<i64> = (0..n)
        .map(|i| i64::try_from((i % 5) + 2).unwrap())
        .collect();
    let costs: Vec<i64> = (0..n)
        .map(|i| i64::try_from((i % 7) + 3).unwrap())
        .collect();
    let rhs = i64::try_from(n * 2).unwrap();

    b.row(
        term::Terms::from_values(cols.iter().copied().zip(weights)).unwrap(),
        row::Range::AtLeast(rhs),
    )
    .unwrap();
    let ones = std::iter::repeat_n(1_i64, n);
    b.row(
        term::Terms::from_values(cols.iter().copied().zip(ones)).unwrap(),
        row::Range::AtMost(i64::try_from(n).unwrap()),
    )
    .unwrap();
    let (b, _) = b
        .objective(term::Terms::from_values(cols.iter().copied().zip(costs)).unwrap())
        .unwrap();
    (Arc::new(b.build()), cols)
}

#[test]
fn cold_dual_start_with_tight_frame_exits_promptly_with_budget_and_recovers() {
    for n in [6_usize, 12, 24] {
        let (model, cols) = scaled_knapsack_lp(n);

        let mut ref_sess =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let mut ref_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let full_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)));
        let ref_obj = match ref_sess
            .solve_with_clock(full_req, None, &mut ref_clk)
            .unwrap()
        {
            solve::Outcome::Optimal(view) => view.objective().unwrap(),
            other => panic!("n={n}: expected reference Optimal, got {other:?}"),
        };

        for cap_sub in [1_u64, 16, 256] {
            let mut sess =
                session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let tight_req = solve::Request::new(
                solve::Budget::new(solve::Pivots::new(1_000))
                    .with_work(clock::QuantizedCap::from_sub_ticks(cap_sub)),
            );
            let tight_out = sess.solve_with_clock(tight_req, None, &mut clk).unwrap();
            match tight_out {
                solve::Outcome::Unsolved(unsolved) => {
                    assert_eq!(unsolved.cause, solve::Cause::Budget, "n={n} cap={cap_sub}");
                    assert!(unsolved.bound.is_none(), "n={n} cap={cap_sub}");
                }
                other => panic!("n={n} cap={cap_sub}: expected Unsolved(Budget), got {other:?}"),
            }

            // Resuming the same session with sufficient budget reaches the exact reference optimum.
            let resumed = sess.solve_with_clock(full_req, None, &mut clk).unwrap();
            match resumed {
                solve::Outcome::Optimal(view) => {
                    for &c in &cols {
                        assert!(view.value(c).is_some());
                    }
                    assert!(
                        (view.objective().unwrap() - ref_obj).abs() <= 1e-9,
                        "n={n} cap={cap_sub}: obj {} vs ref {ref_obj}",
                        view.objective().unwrap()
                    );
                }
                other => panic!("n={n} cap={cap_sub}: expected Optimal on recovery, got {other:?}"),
            }
        }
    }
}

#[test]
fn undo_invalid_mark_preserves_optimal_and_stopped_session_state() {
    let (model, cols) = scaled_knapsack_lp(12);
    let x = *cols.first().unwrap();
    let other_sess = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let foreign_mark = other_sess.mark();
    let full_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)));

    // 1. Optimal session: foreign and stale marks must fail without losing optimum/tableau/proof.
    let mut opt_sess = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let root = opt_sess.mark();
    // Create a non-root stale mark by actually tightening x's [0, 1] box to [1, 1] and unwinding it.
    let _ = opt_sess.tighten(x, bound::Side::Lower, 1).unwrap();
    let stale_mark = opt_sess.mark();
    assert_ne!(stale_mark, root);
    opt_sess.undo(root).unwrap();

    let pd = match opt_sess.solve(full_req).unwrap() {
        solve::Outcome::Optimal(view) => view.primal_dual().unwrap(),
        other => panic!("expected Optimal, got {other:?}"),
    };
    assert!(opt_sess.tableau().is_some());
    assert!(opt_sess.iterate().is_some());

    assert!(matches!(
        opt_sess.undo(foreign_mark),
        Err(session::trail::Error::Foreign { .. })
    ));
    assert!(opt_sess.tableau().is_some());
    assert!(opt_sess.iterate().is_some());
    if let Some(ref cert) = pd {
        assert!(opt_sess.verify_primal_dual(cert).unwrap());
    }

    assert!(matches!(
        opt_sess.undo(stale_mark),
        Err(session::trail::Error::Stale { .. })
    ));
    assert!(opt_sess.tableau().is_some());
    assert!(opt_sess.iterate().is_some());
    if let Some(ref cert) = pd {
        assert!(opt_sess.verify_primal_dual(cert).unwrap());
    }

    // 2. Budget-stopped session: foreign and stale marks must fail without losing iterate/continuation.
    let mut ref_sess = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let mut ref_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let _ = ref_sess
        .solve_with_clock(full_req, None, &mut ref_clk)
        .unwrap();
    let ref_pivots = ref_sess.counters().pivots;

    let mut stopped = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let stopped_root = stopped.mark();
    let _ = stopped.tighten(x, bound::Side::Lower, 1).unwrap();
    let stopped_stale_mark = stopped.mark();
    assert_ne!(stopped_stale_mark, stopped_root);
    stopped.undo(stopped_root).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let tight_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1)));
    match stopped.solve_with_clock(tight_req, None, &mut clk).unwrap() {
        solve::Outcome::Unsolved(unsolved) => assert_eq!(unsolved.cause, solve::Cause::Budget),
        other => panic!("expected Unsolved(Budget), got {other:?}"),
    }
    assert!(stopped.iterate().is_some());

    assert!(matches!(
        stopped.undo(foreign_mark),
        Err(session::trail::Error::Foreign { .. })
    ));
    assert!(stopped.iterate().is_some());
    assert!(matches!(
        stopped.undo(stopped_stale_mark),
        Err(session::trail::Error::Stale { .. })
    ));
    assert!(stopped.iterate().is_some());

    let resumed = stopped.solve_with_clock(full_req, None, &mut clk).unwrap();
    assert!(matches!(resumed, solve::Outcome::Optimal(_)));
    assert_eq!(stopped.counters().pivots, ref_pivots);
}
