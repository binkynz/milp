//! The threads a session may use change how long a race takes, never what it does.

use std::collections::BTreeMap;

use milp_core::{clock, exec};
use milp_exact::number;
use milp_simplex::{policy as simplex_policy, session as simplex_session};

use crate::{ExactLpRelaxation as _, session};

// Everything a caller can tell two solves apart by.
#[derive(Debug, PartialEq)]
struct Seen {
    status: crate::Status,
    objective: Option<number::Rational>,
    report: Option<simplex_session::race::Report>,
    pivots: u64,
    work: clock::ClockDelta,
}

/// Equality rows over a sliding window of columns, met by a planted integer point.
fn staircase(rows: u32, columns: u32) -> session::ExactLpSession {
    let mut state = 12_345_u64;
    let mut draw = move |below: u32| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32 % below
    };
    let point: Vec<_> = (0..columns).map(|_| i128::from(draw(21))).collect();
    let rows: Vec<session::RationalRowSpec> = (0..rows)
        .map(|row| {
            let start = row * columns / rows;
            let picked: BTreeMap<_, _> = (0..12)
                .map(|_| ((start + draw(40)) % columns, i128::from(1 + draw(9))))
                .collect();
            let sum = picked
                .iter()
                .map(|(&at, &c)| c * point.get(at as usize).unwrap())
                .sum();
            let terms = picked
                .iter()
                .map(|(&at, &c)| (crate::Var::from_slot(at), super::rat(c, 1)));
            (
                terms.collect(),
                Some(super::rat(sum, 1)),
                Some(super::rat(sum, 1)),
            )
        })
        .collect();
    let cost: Vec<_> = (0..columns)
        .map(|at| {
            (
                crate::Var::from_slot(at),
                super::rat(10 + i128::from(draw(90)), 3),
            )
        })
        .collect();
    let mut policy = simplex_policy::SimplexPolicy {
        race: simplex_policy::RacePolicy::Auto(simplex_policy::RaceBudget {
            solo_work: 4_000,
            solo_passes: 0,
            analysis_share: 1.0,
            steps: 1,
            epochs: 16,
            early: None,
        }),
        ..simplex_policy::SimplexPolicy::default()
    };
    policy.dispatch.method = simplex_policy::Method::Auto;

    session::ExactLpSession::from_rational(
        &vec![(Some(super::rat(0, 1)), Some(super::rat(20, 1))); columns as usize],
        &rows,
        crate::LpSense::Minimize,
        &cost,
        &super::rat(0, 1),
        policy,
    )
    .unwrap()
}

fn solve(execution: exec::Execution, presolve: crate::LpPresolve) -> Seen {
    let mut lp = staircase(60, 100);
    lp.set_execution(execution);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let options = crate::LpOptions::new()
        .with_presolve(presolve)
        .with_method(crate::LpMethod::Auto);
    let solution = lp.solve(&options, &mut clk).unwrap();

    Seen {
        status: solution.status(),
        objective: solution.objective().cloned(),
        report: lp.session.race_report(),
        pivots: lp.pivots(),
        work: clk.take_delta(),
    }
}

#[test]
fn a_race_ends_the_same_on_any_execution() {
    let workers = |count| exec::WorkerCount::new(count).unwrap();
    for presolve in [crate::LpPresolve::Off, crate::LpPresolve::Auto] {
        let inline = solve(exec::Execution::Inline, presolve);
        assert_eq!(inline.status, crate::Status::Optimal);
        assert_eq!(
            solve(exec::Execution::Dedicated(workers(2)), presolve),
            inline
        );

        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers(4))).unwrap();
        let unused = pool.next_solve_id().get() + 1;
        let shared = exec::Execution::Pool {
            pool: pool.clone(),
            workers: workers(4),
        };
        assert_eq!(solve(shared, presolve), inline);
        // Every epoch that advances both arms at once draws one id.
        assert!(pool.next_solve_id().get() > unused, "{presolve:?}");
    }
}
