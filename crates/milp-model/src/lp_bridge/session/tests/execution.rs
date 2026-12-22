//! The threads a session may use change how long a race takes, never what it does.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::problem::{self, builder, column, constraint, objective};
use milp_core::{clock, domain, exec};
use milp_simplex::policy as simplex_policy;
use milp_simplex::session::{self as simplex_session, race};

use crate::lp_bridge::session;
use crate::policy;

// Everything a caller can tell two solves apart by.
#[derive(Debug, PartialEq)]
struct Seen {
    warm: Option<session::PresolveWarmOutcome>,
    outcome: session::LpOutcome,
    report: Option<race::Report>,
    pivots: u64,
    work: clock::ClockDelta,
}

fn workers(count: u16) -> exec::WorkerCount {
    exec::WorkerCount::new(count).unwrap()
}

fn pool(threads: u16) -> exec::Execution {
    let config = exec::ThreadPoolConfig::new(workers(threads));

    exec::Execution::Pool {
        pool: exec::ThreadPool::new(config).unwrap(),
        workers: workers(threads),
    }
}

/// Equality rows over a sliding window of columns, met by a planted integer point: many pivots
/// and little fill, so its cold solve races.
fn staircase(rows: usize, columns: usize) -> problem::Problem {
    const PER_ROW: usize = 12;
    const WINDOW: usize = 100;

    let mut b = builder::Builder::new();
    let mut state = 12_345_u64;
    let mut draw = move |below: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % below
    };
    let columns: Vec<_> = (0..columns)
        .map(|_| {
            let column = column::Column::bounded(0, 20, column::Integrality::Continuous);
            (b.add_column(column.unwrap()).unwrap(), draw(21) as i64)
        })
        .collect();
    for row in 0..rows {
        let start = row * columns.len() / rows;
        let picked: BTreeMap<_, _> = (0..PER_ROW)
            .map(|_| {
                let at = (start + draw(WINDOW)) % columns.len();
                let &(id, value) = columns.get(at).unwrap();
                (id, (1 + draw(9) as i64, value))
            })
            .collect();
        let sum = picked.values().map(|&(coeff, value)| coeff * value).sum();
        b.add_linear_domain(
            picked
                .into_iter()
                .map(|(id, (coeff, _))| (id, coeff))
                .collect(),
            domain::Range::Equal(sum),
            constraint::Origin::Model(constraint::Tag::new(row as u32)),
        )
        .unwrap();
    }
    let cost: Vec<_> = columns
        .iter()
        .map(|&(id, _)| (id, 10 + draw(90) as i64))
        .collect();
    let hold = objective::HoldRule::exact();
    b.add_level(objective::Sense::Minimize, cost, 0_i64, hold)
        .unwrap();

    b.build().unwrap()
}

fn session(prob: &problem::Problem, execution: &exec::Execution) -> session::LpSession {
    let mut lp = session::LpSession::from_problem(prob, policy::LpBridgePolicy::default()).unwrap();
    lp.set_execution(execution.clone());
    lp
}

/// A session whose race starts so early that both arms have work left to do at once.
fn eager(prob: &problem::Problem, execution: &exec::Execution) -> session::LpSession {
    let mut lp = session(prob, execution);
    let race = simplex_policy::RacePolicy::Auto(simplex_policy::RaceBudget {
        solo_work: 4_000,
        solo_passes: 0,
        analysis_share: 1.0,
        steps: 1,
        epochs: 16,
        early: None,
    });
    let model = Arc::new(lp.simplex.model().clone());
    let settings = simplex_policy::SimplexPolicy {
        race,
        ..lp.simplex.policy()
    };
    lp.simplex = simplex_session::Session::new(model, settings);
    lp
}

fn solve(lp: &mut session::LpSession, presolve: policy::Switch) -> Seen {
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let request = session::LpRequest {
        work: policy::DetBudget::from_sub_ticks(u64::MAX / 4),
        ..session::LpRequest::from_policy(&policy::LpBridgePolicy::default())
    };
    let warm = presolve
        .is_on()
        .then(|| lp.presolve_warm_start(request, 0, None, &mut clk).unwrap());
    let outcome = lp.solve(request, None, &mut clk).unwrap();

    Seen {
        warm,
        outcome,
        report: lp.race_report(),
        pivots: lp.last_solve_pivots(),
        work: clk.take_delta(),
    }
}

/// Solve ids drawn from the pool so far, this call's own included.
fn drawn(execution: &exec::Execution) -> u64 {
    match execution {
        exec::Execution::Pool { pool, .. } => pool.next_solve_id().get(),
        _ => unreachable!("a pool"),
    }
}

#[test]
fn a_race_ends_the_same_on_any_execution() {
    let prob = staircase(60, 100);
    let inline = solve(
        &mut eager(&prob, &exec::Execution::Inline),
        policy::Switch::Off,
    );
    assert!(inline.report.unwrap().finish.is_some(), "{inline:?}");

    let dedicated = exec::Execution::Dedicated(workers(2));
    let seen = solve(&mut eager(&prob, &dedicated), policy::Switch::Off);
    assert_eq!(seen, inline);
    for execution in [pool(2), pool(4)] {
        let before = drawn(&execution);
        let seen = solve(&mut eager(&prob, &execution), policy::Switch::Off);
        assert_eq!(seen, inline, "{execution:?}");
        // Every epoch that advances both arms at once draws one id.
        assert!(drawn(&execution) > before + 1);
    }
}

#[test]
fn a_presolved_start_ends_the_same_on_any_execution() {
    let prob = staircase(300, 450);
    let [inline, shared] = [exec::Execution::Inline, pool(4)]
        .map(|execution| solve(&mut session(&prob, &execution), policy::Switch::On));

    assert!(matches!(inline.outcome, session::LpOutcome::Optimal { .. }));
    assert_eq!(shared, inline);
}

// A session keeps the execution it was given, so it may well be solved on a worker of that pool.
#[test]
fn a_session_solved_on_a_worker_of_its_own_pool_races_inline() {
    let prob = Arc::new(staircase(60, 100));
    let inline = solve(
        &mut eager(&prob, &exec::Execution::Inline),
        policy::Switch::Off,
    );
    let execution = pool(2);
    let nested = execution.clone();
    let before = drawn(&execution);
    let seen = execution
        .execute_epoch(exec::SolveId::new(1), None, move |_| {
            solve(&mut eager(&prob, &nested), policy::Switch::Off)
        })
        .unwrap();

    assert_eq!(seen.len(), 2);
    assert!(seen.iter().all(|seen| *seen == inline));
    assert_eq!(drawn(&execution), before + 1);
}
