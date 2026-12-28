use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_exact::value::Value;

use crate::counter::RunControl;
use crate::model::Model;
use crate::outcome::LpOutcome;
use crate::policy::{Method, SimplexPolicy};
use crate::session::Session;

fn fresh_clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

#[test]
fn tighten_solve_and_restore_warm_start_session() {
    // min 2 x + 3 y  s.t.  x + y >= 4,  x, y >= 0  -> opt x=4, y=0, obj=8.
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

    let policy = SimplexPolicy::default().with_method(Method::Auto);
    let mut session = Session::new(model, policy).unwrap();

    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let LpOutcome::Optimal(cert1) = session.solve(&mut control).unwrap() else {
        panic!("expected Optimal");
    };
    cert1.reverify(session.model()).unwrap();
    assert_eq!(cert1.objective(), Value::from_i64(8));
    assert!(session.core().factor().is_some());

    // Tighten x <= 2 -> opt x=2, y=2, obj=10.
    let change = session
        .tighten_var(x, BoundSide::Upper, Endpoint::Finite(2))
        .unwrap()
        .unwrap();
    let mut control = RunControl::new(&mut clock);
    let LpOutcome::Optimal(cert2) = session.solve(&mut control).unwrap() else {
        panic!("expected Optimal");
    };
    cert2.reverify(session.model()).unwrap();
    assert_eq!(cert2.objective(), Value::from_i64(10));

    // Restore x <= +inf -> opt returns to 8.
    session.restore(&change).unwrap();
    let mut control = RunControl::new(&mut clock);
    let LpOutcome::Optimal(cert3) = session.solve(&mut control).unwrap() else {
        panic!("expected Optimal");
    };
    cert3.reverify(session.model()).unwrap();
    assert_eq!(cert3.objective(), Value::from_i64(8));
}

#[test]
fn session_preserves_policy_after_fallback() {
    // Primal- and dual-infeasible LP triggers Dual -> Primal fallback; Session must keep
    // its caller-configured policy (Method::Dual and original tolerances) afterward.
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

    let policy = SimplexPolicy::default().with_method(Method::Dual);
    let mut session = Session::new(model, policy).unwrap();
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = session.solve(&mut control).unwrap();
    assert!(matches!(outcome, LpOutcome::Infeasible(_)));
    assert_eq!(*session.core().policy(), policy);
}
