//! Exact certificates: Farkas infeasibility proof, paired primal-dual certificate, direct vs.
//! steering-only bound modes, and binding invalidation after trail unwinds.

use std::error::Error;
use std::sync::Arc;

use milp_core::clock;
use milp_simplex::model::{builder, column, row, term};
use milp_simplex::{bound, cert, policy, session, solve};

fn main() -> Result<(), Box<dyn Error>> {
    // min x + y subject to x + y <= 6, with x and y in [0, 10]
    let mut builder = builder::Builder::new();
    let x = builder.column(column::Bounds::new(0, 10)?)?;
    let y = builder.column(column::Bounds::new(0, 10)?)?;
    let cap = builder.row(
        term::Terms::from_values([(x, 1), (y, 1)])?,
        row::Range::AtMost(6),
    )?;
    let (builder, _cost) = builder.objective(term::Terms::from_values([(x, 1), (y, 1)])?)?;

    let mut sess =
        session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
    let request = solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)));
    let mut det_clock =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // Branch to an infeasible node: x >= 4 and y >= 4 cannot both hold under x + y <= 6.
    let mark = sess.mark();
    let _ = sess.tighten(x, bound::Side::Lower, 4)?;
    let _ = sess.tighten(y, bound::Side::Lower, 4)?;

    let farkas = match sess.solve_with_clock(request, None, &mut det_clock)? {
        solve::Outcome::Infeasible(farkas) => farkas,
        other => return Err(format!("expected infeasible, got {other:?}").into()),
    };
    println!("infeasible; Farkas multipliers:");
    for (row_id, multiplier) in farkas.multipliers() {
        let value = multiplier.numerator() as f64 * (-f64::from(multiplier.exponent())).exp2();
        let label = if *row_id == cap { "x + y <= 6" } else { "row" };
        println!("  {row_id} ({label}): {value}");
    }
    println!("margin {} > 0", farkas.margin().approximate());
    println!(
        "re-verified under DummyClockGuard: {}",
        sess.verify_with_clock(&farkas, &mut det_clock)?
    );

    // Unwind to feasible root: `farkas` goes stale and primal-dual certificate is issued instead.
    sess.undo(mark)?;
    match sess.confirm(farkas.binding()) {
        Err(cert::ConfirmationError::Stale) => println!("after undo: Farkas binding is stale"),
        other => return Err(format!("expected stale confirmation, got {other:?}").into()),
    }

    let steering_req = request.with_bound(policy::BoundEvaluationPolicy::SteeringOnly);
    if let solve::Outcome::Optimal(view) =
        sess.solve_with_clock(steering_req, None, &mut det_clock)?
    {
        let direct = view.safe_direct()?;
        let pd = view
            .primal_dual()?
            .ok_or("expected primal-dual certificate")?;
        println!(
            "root optimal = {}, direct safe bound = {:?}, primal-dual multipliers = {}",
            view.objective()?,
            direct.map(|s| s.value().approximate()),
            pd.multipliers().len()
        );
        let ticks_before = det_clock.spent_ticks_f64();
        assert!(sess.verify_primal_dual_with_clock(&pd, &mut det_clock)?);
        assert_eq!(det_clock.spent_ticks_f64(), ticks_before);
    }
    Ok(())
}
