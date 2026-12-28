use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::exec::Execution;
use milp_exact::value::Value;

use crate::counter::RunControl;
use crate::model::Model;
use crate::outcome::LpOutcome;
use crate::policy::{EngineKind, SimplexPolicy, SolveStrategy};
use crate::session::Session;

fn fresh_clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

#[test]
fn tighten_solve_and_restore_warm_start_session() {
    let mut builder = Model::builder();
    let x = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).unwrap(),
            2,
        )
        .unwrap();
    let y = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).unwrap(),
            3,
        )
        .unwrap();
    let row = builder
        .add_row(Interval::new(Endpoint::Finite(4), Endpoint::Unbounded).unwrap())
        .unwrap();
    builder.add_entry(row, x, 1).unwrap();
    builder.add_entry(row, y, 1).unwrap();
    let model = builder.build().unwrap();

    let policy = SimplexPolicy::default().with_strategy(SolveStrategy::Auto);
    let mut session = Session::new(model, policy).unwrap();

    let mut clock = fresh_clock();
    let LpOutcome::Optimal(cert1) = session
        .solve(&Execution::Inline, &mut RunControl::new(&mut clock))
        .unwrap()
    else {
        panic!("expected Optimal");
    };
    session.reverify_optimal(&cert1).unwrap();
    assert_eq!(cert1.objective(), Value::from_i64(8));
    assert!(session.has_factor());

    let change = session
        .tighten_col(x, BoundSide::Upper, Endpoint::Finite(2))
        .unwrap()
        .unwrap();
    let LpOutcome::Optimal(cert2) = session
        .solve(&Execution::Inline, &mut RunControl::new(&mut clock))
        .unwrap()
    else {
        panic!("expected Optimal");
    };
    session.reverify_optimal(&cert2).unwrap();
    assert_eq!(cert2.objective(), Value::from_i64(10));
    assert!(session.reverify_optimal(&cert1).is_err());

    session.restore(&change).unwrap();
    let LpOutcome::Optimal(cert3) = session
        .solve(&Execution::Inline, &mut RunControl::new(&mut clock))
        .unwrap()
    else {
        panic!("expected Optimal");
    };
    session.reverify_optimal(&cert3).unwrap();
    assert_eq!(cert3.objective(), Value::from_i64(8));
}

#[test]
fn session_preserves_policy_after_fallback() {
    let mut builder = Model::builder();
    let x = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).unwrap(),
            -1,
        )
        .unwrap();
    let y = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).unwrap(),
            -1,
        )
        .unwrap();
    let r0 = builder
        .add_row(Interval::new(Endpoint::Finite(2), Endpoint::Unbounded).unwrap())
        .unwrap();
    builder.add_entry(r0, x, 1).unwrap();
    builder.add_entry(r0, y, -1).unwrap();
    let r1 = builder
        .add_row(Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).unwrap())
        .unwrap();
    builder.add_entry(r1, x, 1).unwrap();
    builder.add_entry(r1, y, -1).unwrap();
    let model = builder.build().unwrap();

    let policy = SimplexPolicy::default().with_strategy(SolveStrategy::Explicit(EngineKind::Dual));
    let mut session = Session::new(model, policy).unwrap();
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = session.solve(&Execution::Inline, &mut control).unwrap();
    let LpOutcome::Infeasible(cert) = outcome else {
        panic!("expected Infeasible, got {outcome:?}");
    };
    session.reverify_infeasible(&cert).unwrap();
    assert_eq!(*session.policy(), policy);
}

#[test]
fn concurrent_session_respects_tightened_col_and_row_bounds() {
    let mut builder = Model::builder();
    let x = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).unwrap(),
            2,
        )
        .unwrap();
    let y = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).unwrap(),
            3,
        )
        .unwrap();
    let row = builder
        .add_row(Interval::new(Endpoint::Finite(4), Endpoint::Unbounded).unwrap())
        .unwrap();
    builder.add_entry(row, x, 1).unwrap();
    builder.add_entry(row, y, 1).unwrap();
    let model = builder.build().unwrap();

    let policy = SimplexPolicy::default()
        .with_strategy(SolveStrategy::Concurrent)
        .with_presolve(crate::policy::PresolveMode::Off);
    let mut session = Session::new(model, policy).unwrap();
    let col_change = session
        .tighten_col(x, BoundSide::Upper, Endpoint::Finite(2))
        .unwrap()
        .unwrap();
    let row_change = session
        .tighten_row(row, BoundSide::Lower, Endpoint::Finite(5))
        .unwrap()
        .unwrap();

    let assert_concurrent_solution = |session: &mut Session, exec: &Execution| {
        let mut clock = fresh_clock();
        let LpOutcome::Optimal(cert) = session
            .solve(exec, &mut RunControl::new(&mut clock))
            .unwrap()
        else {
            panic!("expected Optimal");
        };
        session.reverify_optimal(&cert).unwrap();
        assert_eq!(cert.objective(), Value::from_i64(13));
    };

    assert_concurrent_solution(&mut session, &Execution::Inline);
    #[cfg(feature = "threads")]
    {
        let workers = milp_core::exec::WorkerCount::new(2).unwrap();
        assert_concurrent_solution(&mut session, &Execution::Dedicated(workers));
    }

    session.restore(&row_change).unwrap();
    session.restore(&col_change).unwrap();
    let mut clock = fresh_clock();
    let LpOutcome::Optimal(cert) = session
        .solve(&Execution::Inline, &mut RunControl::new(&mut clock))
        .unwrap()
    else {
        panic!("expected Optimal");
    };
    session.reverify_optimal(&cert).unwrap();
    assert_eq!(cert.objective(), Value::from_i64(8));
}
