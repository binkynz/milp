//! Which arm wins a race, and that nothing but the work decides it.

use std::sync::Arc;

use milp_core::{clock, exec};

use crate::barrier::{self, arm, fixture, stepper};
use crate::model::generator;
use crate::model::{self, fixture as instances};
use crate::session::{driver, race, rebuilt, snapshot};
use crate::{bound, policy, session, solve};

// Everything a caller can tell two solves apart by.
#[derive(Debug, PartialEq)]
struct Seen {
    optimum: Option<u64>,
    basis: snapshot::Snapshot,
    report: Option<race::Report>,
    pivots: u64,
    work: clock::ClockDelta,
}

const PLANTED: fixture::Planted = fixture::Planted {
    rows: 200,
    columns: 400,
    dense: 0,
    seed: 3,
};

// Its columns fill the normal equations.
const SCATTERED: fixture::Planted = fixture::Planted {
    rows: 500,
    columns: 520,
    ..PLANTED
};

// Races as soon as the analysis is done with, and expects a solve to take `steps`.
fn racing(steps: u32) -> policy::RacePolicy {
    policy::RacePolicy::Auto(policy::RaceBudget {
        solo_work: 0,
        solo_passes: 32,
        analysis_share: 1.0,
        steps,
        epochs: 16,
        early: None,
    })
}

// Races on the forecast alone, as soon as the analysis is done with. The barrier may get `steps`
// ahead, in epochs no longer than by default.
fn forecast(steps: u32) -> policy::RacePolicy {
    let policy::RacePolicy::Auto(budget) = racing(steps) else {
        unreachable!();
    };

    policy::RacePolicy::Auto(policy::RaceBudget {
        early: Some(policy::EarlyStart {
            column_nonzeros: 1,
            sample: 1,
            pivots: 1_000,
            steps: 1,
            analysis_share: 1.0,
        }),
        epochs: steps.div_ceil(4).max(budget.epochs),
        ..budget
    })
}

fn session(model: &Arc<model::Model>, race: policy::RacePolicy) -> session::Session {
    let mut settings = policy::SimplexPolicy {
        race,
        ..policy::SimplexPolicy::default()
    };
    settings.dispatch.method = policy::Method::Auto;

    session::Session::new(Arc::clone(model), settings)
}

fn request() -> solve::Request {
    solve::Request::new(solve::Budget::new(solve::Pivots::new(u32::MAX)))
        .with_bound(solve::Bound::Asked)
}

// Solves on, and stops once the solve has taken `stop` sub-ticks.
fn advance(
    session: &mut session::Session,
    stop: u64,
    clock: &mut clock::DetClock,
) -> Result<f64, solve::Cause> {
    let mut frame = clock.push_stop_frame_sub_ticks(stop);
    match session
        .solve_with_clock(request(), None, frame.clock_mut())
        .unwrap()
    {
        solve::Outcome::Optimal(view) => Ok(view.objective().unwrap()),
        solve::Outcome::Unsolved(unsolved) => Err(unsolved.cause),
        other => panic!("{other:?}"),
    }
}

fn seen(session: &mut session::Session, stop: u64) -> Seen {
    let mut work = fixture::clock();
    let optimum = advance(session, stop, &mut work).ok().map(f64::to_bits);

    Seen {
        optimum,
        basis: session.basis(snapshot::Weights::Keep),
        report: session.race_report(),
        pivots: session.counters().pivots,
        work: work.take_delta(),
    }
}

// Raises the lower side of a boxed column the planted optimum rests on or near.
fn tighten(session: &mut session::Session) {
    let column = model::column::Id::new(2);
    let bounds = session.bounds(bound::Target::Column(column)).unwrap();
    let _ = session
        .tighten(column, bound::Side::Lower, bounds.lower() + 1)
        .unwrap();
}

fn close(value: f64, optimum: i64) -> bool {
    (value - optimum as f64).abs() <= 1e-6 * (1.0 + (optimum as f64).abs())
}

fn executions() -> [exec::Execution; 3] {
    let workers = |count| exec::WorkerCount::new(count).unwrap();
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers(4))).unwrap();

    [
        exec::Execution::Inline,
        exec::Execution::Dedicated(workers(2)),
        exec::Execution::Pool {
            pool,
            workers: workers(4),
        },
    ]
}

#[test]
fn a_race_ends_the_same_on_any_number_of_threads() {
    let mut winners = Vec::new();
    for (program, race) in [
        (PLANTED.program(), racing(1)),
        (PLANTED.banded(4), racing(1)),
        (PLANTED.banded(12), racing(64)),
        (fixture::transport(20, 20, 7), racing(1)),
        (PLANTED.program(), forecast(64)),
        (PLANTED.banded(12), forecast(2)),
        (PLANTED.banded(12), forecast(64)),
        (fixture::transport(20, 20, 7), forecast(64)),
    ] {
        let optimum = program.optimum;
        let model = Arc::new(program.model);
        let runs = executions().map(|execution| {
            let mut session = session(&model, race);
            session.set_execution(execution);
            seen(&mut session, u64::MAX)
        });
        let [inline, dedicated, pool] = &runs;

        assert_eq!(inline, dedicated);
        assert_eq!(inline, pool);
        assert!(close(f64::from_bits(inline.optimum.unwrap()), optimum));
        winners.push(inline.report.unwrap().finish.map(|(arm, _)| arm));
    }

    assert!(winners.contains(&Some(race::Arm::Barrier)), "{winners:?}");
    assert!(winners.contains(&Some(race::Arm::Simplex)), "{winners:?}");
}

// What the caller has left may cut a race short, never change what it did up to there.
#[test]
fn a_stop_cuts_a_race_short_without_steering_it() {
    for race in [racing(8), forecast(4), forecast(64)] {
        cut_short(race);
    }
}

fn cut_short(race: policy::RacePolicy) {
    let model = Arc::new(PLANTED.banded(12).model);
    let whole = seen(&mut session(&model, race), u64::MAX);
    let total = whole.work.sub_ticks();
    let ended = whole.report.unwrap();
    assert!(ended.barrier_sub_ticks > 0, "{ended:?}");

    let mut before = race::Report {
        factor_operations: None,
        simplex_sub_ticks: 0,
        barrier_sub_ticks: 0,
        finish: None,
    };
    for part in 1..=24 {
        let stop = total * part / 24;
        let cut = seen(&mut session(&model, race), stop);
        if cut.optimum.is_some() {
            assert_eq!(cut, whole, "stopped at {stop} of {total}");
            continue;
        }
        let report = cut.report.unwrap();

        assert!(cut.work.sub_ticks() >= stop);
        assert_eq!(report.finish, None);
        assert!(report.simplex_sub_ticks >= before.simplex_sub_ticks);
        assert!(report.barrier_sub_ticks >= before.barrier_sub_ticks);
        assert!(report.simplex_sub_ticks <= ended.simplex_sub_ticks);
        if report.factor_operations.is_some() {
            assert_eq!(report.factor_operations, ended.factor_operations);
        }
        before = report;
    }
    let roomy = seen(&mut session(&model, race), total + 1);
    assert_eq!(roomy, whole, "a stop just past the end");
}

// A budget is visible to planning where a stop is not.
#[test]
fn a_planning_budget_never_steers_a_race() {
    let model = Arc::new(PLANTED.banded(12).model);
    let whole = seen(&mut session(&model, racing(8)), u64::MAX);
    let total = whole.work.sub_ticks();
    for budget in [total, total + 1, 2 * total] {
        let mut session = session(&model, racing(8));
        let mut work = fixture::clock();
        let budget = solve::Budget::new(solve::Pivots::new(u32::MAX))
            .with_work(clock::QuantizedCap::from_sub_ticks(budget));
        let request = solve::Request::new(budget).with_bound(solve::Bound::Asked);
        let outcome = session.solve_with_clock(request, None, &mut work).unwrap();

        assert!(matches!(outcome, solve::Outcome::Optimal(_)));
        assert_eq!(session.race_report(), whole.report);
        assert_eq!(session.basis(snapshot::Weights::Keep), whole.basis);
    }
}

#[test]
fn a_race_stopped_again_and_again_still_reaches_the_optimum() {
    for (program, steps) in [(PLANTED.banded(12), 8), (PLANTED.program(), 1)] {
        let model = Arc::new(program.model);
        let total = seen(&mut session(&model, racing(steps)), u64::MAX)
            .work
            .sub_ticks();
        let mut session = session(&model, racing(steps));
        let mut work = fixture::clock();
        let mut stops = 0;
        let value = loop {
            match advance(&mut session, total / 9, &mut work) {
                Ok(value) => break value,
                Err(cause) => assert_eq!(cause, solve::Cause::Budget),
            }
            stops += 1;
            assert!(stops < 100);
        };

        assert!(stops > 1);
        assert!(close(value, program.optimum), "{value}");
        assert!(session.is_optimal());
    }
}

// The normal equations of the second program hardly fill.
#[test]
fn heavy_fill_keeps_the_barrier_out_before_anything_is_factored() {
    let [filled, banded] = [SCATTERED.program(), PLANTED.banded(12)].map(|program| {
        let mut session = session(&Arc::new(program.model), racing(24));
        let run = seen(&mut session, u64::MAX);

        assert!(close(f64::from_bits(run.optimum.unwrap()), program.optimum));
        run.report.unwrap()
    });

    assert!(
        filled.factor_operations.unwrap() > 30 * banded.factor_operations.unwrap(),
        "{filled:?} {banded:?}"
    );
    assert_eq!(filled.barrier_sub_ticks, 0, "{filled:?}");
    assert_eq!(filled.finish, None, "{filled:?}");
    assert!(
        matches!(banded.finish, Some((race::Arm::Barrier, _))),
        "{banded:?}"
    );
}

#[test]
fn a_forecast_gives_the_barrier_a_bounded_head_start() {
    let program = PLANTED.banded(12);
    let model = Arc::new(program.model);
    let alone = seen(&mut session(&model, racing(1 << 20)), u64::MAX);
    assert_eq!(alone.report.unwrap().barrier_sub_ticks, 0);

    let [ample, scant] = [1 << 20, 1].map(|steps| {
        let run = seen(&mut session(&model, forecast(steps)), u64::MAX);
        assert!(close(f64::from_bits(run.optimum.unwrap()), program.optimum));
        run.report.unwrap()
    });
    assert!(
        matches!(ample.finish, Some((race::Arm::Barrier, _))),
        "{ample:?}"
    );
    assert!(scant.barrier_sub_ticks > 0, "{scant:?}");
    assert!(
        scant.simplex_sub_ticks > ample.simplex_sub_ticks,
        "{scant:?} {ample:?}"
    );
}

// The barrier has no vertex to end at, so its head start comes to nothing.
#[test]
fn a_barrier_that_gives_up_leaves_the_solve_to_the_simplex() {
    let model = Arc::new(fixture::transport(20, 20, 21).model);
    for execution in executions() {
        let mut session = session(&model, forecast(1 << 20));
        session.set_execution(execution);
        let outcome = session.solve(request()).unwrap();
        assert!(
            matches!(outcome, solve::Outcome::Infeasible(_)),
            "{outcome:?}"
        );
        let report = session.race_report().unwrap();

        assert!(report.barrier_sub_ticks > 0, "{report:?}");
        assert_eq!(report.finish, None, "{report:?}");
    }
}

// A vertex that strict tolerances do not mend is replaced by what the simplex finds on its own.
#[test]
fn a_rejected_vertex_restarts_the_simplex() {
    let program = PLANTED.banded(12);
    let model = Arc::new(program.model);
    let [strict, next, ..] = policy::Polish::LADDER;
    let mut alone = session(&model, policy::RacePolicy::Off);
    let own = seen(&mut alone, u64::MAX);

    for (race, restarts) in [(forecast(1 << 20), true), (racing(1 << 20), false)] {
        let mut session = session(&model, race);
        let _ = seen(&mut session, u64::MAX);
        let mut backup = session.begin_polish();
        session
            .apply_polish_step(strict, &mut backup, session::PolishBasisSource::Live)
            .unwrap();
        let _ = seen(&mut session, u64::MAX);

        let before = session.counters().pivots;
        session
            .apply_polish_step(
                next,
                &mut backup,
                session::PolishBasisSource::RestoreInitial,
            )
            .unwrap();
        let again = seen(&mut session, u64::MAX);
        assert!(close(
            f64::from_bits(again.optimum.unwrap()),
            program.optimum
        ));
        assert_eq!(again.pivots - before == own.pivots, restarts, "{again:?}");
        if restarts {
            assert_eq!(again.basis, own.basis);
        }

        // The rung after the restart polishes what the simplex found.
        let before = session.counters().pivots;
        session
            .apply_polish_step(
                next,
                &mut backup,
                session::PolishBasisSource::RestoreInitial,
            )
            .unwrap();
        let polished = seen(&mut session, u64::MAX);
        assert!(polished.pivots - before < own.pivots / 2, "{polished:?}");
        session
            .finish_polish(backup, None, &mut fixture::clock())
            .unwrap();
        assert_eq!(
            session.policy().race,
            race,
            "the race is the caller's again"
        );
    }
}

// Neither pivots nor passes that promise too little, nor columns far too sparse, let the analysis
// begin before its time.
#[test]
fn a_short_forecast_changes_nothing() {
    let model = Arc::new(PLANTED.banded(12).model);
    let policy::RacePolicy::Auto(budget) = racing(24) else {
        unreachable!();
    };
    let without = seen(&mut session(&model, racing(24)), u64::MAX);
    for (column_nonzeros, pivots, steps) in [(1, 0, 1), (1, 2, u32::MAX), (1 << 20, 1_000, 1)] {
        let early = policy::EarlyStart {
            column_nonzeros,
            pivots,
            steps,
            ..policy::EarlyStart::default()
        };
        let race = policy::RacePolicy::Auto(policy::RaceBudget {
            early: Some(early),
            ..budget
        });

        assert_eq!(seen(&mut session(&model, race), u64::MAX), without);
    }
}

#[test]
fn an_analysis_beyond_its_share_is_given_up_for_a_while() {
    let model = Arc::new(PLANTED.program().model);
    let policy::RacePolicy::Auto(budget) = racing(8) else {
        unreachable!();
    };
    let tight = policy::RacePolicy::Auto(policy::RaceBudget {
        analysis_share: 0.0,
        ..budget
    });
    let alone = seen(&mut session(&model, policy::RacePolicy::Off), u64::MAX);
    let declined = seen(&mut session(&model, tight), u64::MAX);

    assert_eq!(declined.report.unwrap().factor_operations, None);
    assert_eq!(declined.optimum, alone.optimum);
    assert_eq!(declined.basis, alone.basis);
    assert_eq!(declined.pivots, alone.pivots);
}

// Cold solves below the solo work and warm ones never see a race, down to the last sub-tick.
#[test]
fn quick_and_warm_solves_cost_what_they_do_without_a_race() {
    let model = Arc::new(PLANTED.banded(4).model);
    let mut on = session(&model, policy::RacePolicy::default());
    let mut off = session(&model, policy::RacePolicy::Off);
    let (cold_on, cold_off) = (seen(&mut on, u64::MAX), seen(&mut off, u64::MAX));

    assert_eq!(cold_on.report.unwrap().factor_operations, None);
    assert_eq!(cold_off.report, None);
    assert_eq!(cold_on.work, cold_off.work);
    assert_eq!(cold_on.basis, cold_off.basis);

    let report = on.race_report();
    for session in [&mut on, &mut off] {
        tighten(session);
    }
    let (warm_on, warm_off) = (seen(&mut on, u64::MAX), seen(&mut off, u64::MAX));

    assert_eq!(warm_on.work, warm_off.work);
    assert_eq!(warm_on.basis, warm_off.basis);
    assert_eq!(warm_on.report, report);
}

#[test]
fn a_session_solves_on_from_the_vertex_the_barrier_won() {
    let model = Arc::new(PLANTED.banded(12).model);
    let mut raced = session(&model, racing(1));
    let mut alone = session(&model, policy::RacePolicy::Off);
    let mark = raced.mark();
    let won = seen(&mut raced, u64::MAX);
    assert!(matches!(
        won.report.unwrap().finish,
        Some((race::Arm::Barrier, _))
    ));
    seen(&mut alone, u64::MAX);

    for session in [&mut raced, &mut alone] {
        tighten(session);
    }
    let [warm, expected] = [&mut raced, &mut alone]
        .map(|session| f64::from_bits(seen(session, u64::MAX).optimum.unwrap()));
    assert!((warm - expected).abs() <= 1e-6 * (1.0 + expected.abs()));

    raced.undo(mark).unwrap();
    let back = f64::from_bits(seen(&mut raced, u64::MAX).optimum.unwrap());
    let first = f64::from_bits(won.optimum.unwrap());
    assert!((back - first).abs() <= 1e-6 * (1.0 + first.abs()));
}

#[test]
fn a_cancelled_race_hands_back_and_the_session_can_solve_again() {
    let program = PLANTED.banded(12);
    let model = Arc::new(program.model);
    let mut session = session(&model, racing(8));
    let total = seen(&mut self::session(&model, racing(8)), u64::MAX)
        .work
        .sub_ticks();
    let mut work = fixture::clock();
    assert_eq!(
        advance(&mut session, total / 2, &mut work),
        Err(solve::Cause::Budget)
    );
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let outcome = session
        .solve_with_clock(request(), Some(&cancel), &mut work)
        .unwrap();
    assert!(matches!(
        outcome,
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Cancelled,
            ..
        })
    ));

    let value = advance(&mut session, u64::MAX, &mut work).unwrap();
    assert!(close(value, program.optimum), "{value}");
}

#[test]
fn committed_instances_end_alike_with_and_without_a_race() {
    for instance in generator::committed() {
        let model = Arc::new(instances::model(&instance));
        let ends = [racing(1), policy::RacePolicy::Off].map(|race| {
            let mut session = session(&model, race);
            match session.solve(request()).unwrap() {
                solve::Outcome::Optimal(view) => Some(view.objective().unwrap()),
                solve::Outcome::Infeasible(_) => None,
                other => panic!("{other:?}"),
            }
        });
        match ends {
            [Some(raced), Some(alone)] => {
                assert!((raced - alone).abs() <= 1e-6 * (1.0 + alone.abs()));
            }
            ends => assert_eq!(ends, [None, None]),
        }
    }
}

fn optimum(session: &mut session::Session) -> f64 {
    f64::from_bits(seen(session, u64::MAX).optimum.unwrap())
}

// The first row the optimum of `model` leans on.
fn binding_row(model: &Arc<model::Model>) -> model::row::Id {
    let whole = optimum(&mut session(model, policy::RacePolicy::Off));
    (0..model.rows())
        .map(model::row::Id::new)
        .find(|&row| {
            let mut alone = session(model, policy::RacePolicy::Off);
            let _ = alone.deactivate(&[row]).unwrap();
            optimum(&mut alone) < whole - 1.0
        })
        .unwrap()
}

// Deactivating a row leaves no trail, and the barrier would solve the model with the row.
#[test]
fn a_cold_session_with_a_deactivated_row_never_races() {
    let model = Arc::new(PLANTED.banded(12).model);
    let row = binding_row(&model);
    let [mut raced, mut alone] = [racing(1), policy::RacePolicy::Off].map(|race| {
        let mut session = session(&model, race);
        let _ = session.deactivate(&[row]).unwrap();
        session
    });
    let (value, expected) = (optimum(&mut raced), optimum(&mut alone));

    assert!((value - expected).abs() <= 1e-6 * (1.0 + expected.abs()));
    assert!(raced.row_deactivated(row));
    assert_eq!(raced.race_report(), None);
}

// A rebuilt engine starts an empty trail over the boxes of the old one.
#[test]
fn a_rebuilt_session_over_moved_boxes_never_races() {
    let model = Arc::new(PLANTED.banded(12).model);
    let [mut raced, mut alone] = [racing(1), policy::RacePolicy::Off].map(|race| {
        let mut session = session(&model, race);
        tighten(&mut session);
        let rebuilt = session.rebuild(&[], snapshot::Weights::Keep).unwrap();
        assert_eq!(rebuilt.start(), rebuilt::Start::Whole);
        rebuilt.into_parts().0
    });
    let (value, expected) = (optimum(&mut raced), optimum(&mut alone));

    assert!((value - expected).abs() <= 1e-6 * (1.0 + expected.abs()));
    assert_eq!(raced.race_report(), None);
}

// Races whose first epoch lasts as long as the barrier is expected to take.
fn one_epoch(steps: u32) -> policy::RacePolicy {
    let policy::RacePolicy::Auto(budget) = racing(steps) else {
        unreachable!();
    };

    policy::RacePolicy::Auto(policy::RaceBudget {
        epochs: 1,
        ..budget
    })
}

// Whether the simplex arm of the paused race has ended while the barrier has yet to catch up.
fn simplex_waits(session: &session::Session) -> bool {
    session.lanes.paused.as_ref().is_some_and(|race| {
        race.simplex == driver::Continuation::Fresh && matches!(&race.stage, race::Stage::Racing(_))
    })
}

// A stop between the simplex finish and the horizon keeps both: whichever arm has the lower count
// still wins once the barrier is through.
#[test]
fn a_finish_behind_the_horizon_survives_a_stop() {
    let close_run = fixture::Planted {
        columns: 240,
        seed: 5,
        ..PLANTED
    };
    for (program, steps, winner) in [
        (close_run.braided(12, 4), 17, race::Arm::Barrier),
        (fixture::transport(20, 20, 7), 7, race::Arm::Simplex),
    ] {
        let model = Arc::new(program.model);
        let whole = seen(&mut session(&model, one_epoch(steps)), u64::MAX);
        let finish = whole.report.unwrap().finish;
        assert_eq!(finish.map(|(arm, _)| arm), Some(winner), "{whole:?}");

        let total = whole.work.sub_ticks();
        let mut paused = (80..=108)
            .step_by(2)
            .map(|part| {
                let mut session = session(&model, one_epoch(steps));
                let cut = seen(&mut session, total / 100 * part);
                (session, cut)
            })
            .find(|(session, _)| simplex_waits(session))
            .unwrap();
        let (session, cut) = (&mut paused.0, &paused.1);
        assert_eq!(cut.optimum, None);
        assert!(!session.is_optimal());

        // The optimum in waiting is no start for another engine to go on from.
        let mut copy = session.rebuild(&[], snapshot::Weights::Keep).unwrap();
        assert_eq!(copy.start(), rebuilt::Start::Whole);
        assert_eq!(copy.engine().continuation(), driver::Continuation::Fresh);
        assert!(close(optimum(copy.engine()), program.optimum));

        let end = seen(session, u64::MAX);
        assert_eq!(end.report.unwrap().finish.unwrap().0, winner, "{end:?}");
        assert!(close(f64::from_bits(end.optimum.unwrap()), program.optimum));
        assert!(session.is_optimal());
        assert_eq!(end.pivots, whole.pivots);
        assert!(session.tableau().is_some());
    }
}

// A paused race is over once the session moves, whichever way.
#[test]
fn a_paused_race_ends_with_any_change() {
    let model = Arc::new(PLANTED.banded(12).model);
    let row = binding_row(&model);
    let total = seen(&mut session(&model, racing(8)), u64::MAX)
        .work
        .sub_ticks();
    let changes: [&dyn Fn(&mut session::Session); 4] = [
        &|session| {
            let _ = session.deactivate(&[row]).unwrap();
        },
        &tighten,
        &|session| {
            session
                .replace_objective(model::term::Terms::default())
                .unwrap();
        },
        &|session| {
            let basis = session.basis(snapshot::Weights::Keep);
            session.load(&basis).unwrap();
        },
    ];
    for change in changes {
        let [mut raced, mut alone] =
            [racing(8), policy::RacePolicy::Off].map(|race| session(&model, race));
        let cut = seen(&mut raced, total / 4 * 3);
        assert!(cut.report.unwrap().barrier_sub_ticks > 0, "{cut:?}");
        change(&mut raced);
        change(&mut alone);
        let (value, expected) = (optimum(&mut raced), optimum(&mut alone));

        assert_eq!(raced.race_report(), cut.report);
        assert!(raced.lanes.paused.is_none());
        assert!((value - expected).abs() <= 1e-6 * (1.0 + expected.abs()));
    }
}

fn analysed(model: &model::Model, clock: &mut clock::DetClock) -> stepper::Analysed {
    let policy = barrier::BarrierPolicy::default();
    let objective = model::objective::Id::new(0);
    let plan = stepper::Plan::pose(model, objective, &policy, clock).unwrap();
    match plan.analyse(u64::MAX, clock).unwrap() {
        stepper::Analysis::Counted(analysed) => analysed,
        stepper::Analysis::Expired(_) | stepper::Analysis::Heavy(_) => {
            panic!("nothing stops the analysis")
        }
    }
}

// An arm at its start and what one of its steps is expected to take.
fn arm(model: &Arc<model::Model>) -> (arm::Arm, u64) {
    let mut clock = fixture::clock();
    let analysed = analysed(model, &mut clock);
    let step = analysed.step_sub_ticks(clock.weights());
    let stepper::Allocation::Ready(stepper) = analysed.stepper(&mut clock).unwrap() else {
        panic!("no frame is active");
    };
    let settings = policy::SimplexPolicy::default();

    (
        arm::Arm::new(stepper, step, (Arc::clone(model), settings)),
        step,
    )
}

#[test]
fn stops_and_cancellations_never_retire_the_barrier() {
    let model = Arc::new(PLANTED.program().model);
    let (mut arm, step) = arm(&model);
    let mut clock = fixture::clock();
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    // None of these ceilings lets a step through.
    for _ in 0..8 {
        arm.advance(u64::MAX, step / 32, None, &mut clock).unwrap();
        arm.advance(u64::MAX, u64::MAX, Some(&cancel), &mut clock)
            .unwrap();
        assert!(!arm.retired());
    }
    arm.advance(u64::MAX, u64::MAX, None, &mut clock).unwrap();

    assert!(arm.take().unwrap().is_optimal());
}

// A race at the point where the simplex has worked `simplex` sub-ticks.
fn race_at(session: &mut session::Session, simplex: u64) -> Box<race::Race> {
    let mut race = race::Race::enter(session, &request()).unwrap();
    race.report.simplex_sub_ticks = simplex;
    race
}

// Prices a barrier under the caller's `stop`; the simplex worked `until` before.
fn price(
    race: &mut race::Race,
    session: &session::Session,
    (until, stop): (u64, u64),
    plan: Option<Box<stepper::Plan>>,
) -> (race::Stage, u64) {
    let mut clock = fixture::clock();
    let mut frame = clock.push_stop_frame_sub_ticks(stop);
    let stage = race.price(session, until, plan, &mut frame).unwrap();

    (stage, frame.finish())
}

#[test]
fn only_an_analysis_beyond_its_share_waits_for_the_simplex_to_double() {
    const ROOMY: u64 = 1 << 40;
    const TWICE: u64 = 2 * ROOMY;
    const FOURFOLD: u64 = 4 * ROOMY;
    let model = Arc::new(PLANTED.banded(12).model);
    let mut session = session(&model, racing(8));
    let mut race = race_at(&mut session, ROOMY);
    let (stage, cost) = price(&mut race, &session, (ROOMY, u64::MAX), None);
    assert!(matches!(stage, race::Stage::Priced { .. }));

    for stop in [1, cost / 2, cost - 1] {
        let mut race = race_at(&mut session, ROOMY);
        let (stage, _) = price(&mut race, &session, (ROOMY, stop), None);
        let race::Stage::Solo {
            until: ROOMY,
            plan: Some(plan),
        } = stage
        else {
            panic!("stopped at {stop} of {cost}: {stage:?}");
        };
        let (stage, _) = price(&mut race, &session, (ROOMY, u64::MAX), Some(plan));
        assert!(matches!(stage, race::Stage::Priced { .. }), "{stage:?}");
    }

    let mut race = race_at(&mut session, cost - 1);
    let (stage, _) = price(&mut race, &session, (ROOMY, u64::MAX), None);
    assert!(
        matches!(
            stage,
            race::Stage::Solo {
                until: TWICE,
                plan: Some(_)
            }
        ),
        "{stage:?}"
    );
    // Its share is used up, so nothing is posed or analysed.
    let (stage, spent) = price(&mut race, &session, (TWICE, u64::MAX), None);
    assert!(
        matches!(
            stage,
            race::Stage::Solo {
                until: FOURFOLD,
                plan: None
            }
        ),
        "{stage:?}"
    );
    assert_eq!(spent, 0);
}

// Steps this dear cannot start before the simplex has doubled its work, whatever the share. If
// passes over the matrix say so, nothing is posed; if only the fill does, its ordering is kept.
#[test]
fn a_barrier_too_heavy_for_the_simplex_work_waits_with_its_ordering() {
    let scattered = fixture::Planted {
        rows: 1_000,
        columns: 1_040,
        ..PLANTED
    };
    let model = Arc::new(scattered.program().model);
    let mut session = session(&model, racing(8));
    let mut race = race_at(&mut session, 1 << 40);
    let (_, whole) = price(&mut race, &session, (1 << 40, u64::MAX), None);
    // Twice this is worth eight steps of nothing but passes.
    let passes = 4 * stepper::passes_sub_ticks(&model, fixture::clock().weights());

    let mut race = race_at(&mut session, 1 << 40);
    let (stage, spent) = price(&mut race, &session, (passes - 1, u64::MAX), None);
    let race::Stage::Solo { until, plan: None } = stage else {
        panic!("{stage:?}");
    };
    assert_eq!((until, spent), (2 * (passes - 1), 0));

    let (stage, spent) = price(&mut race, &session, (passes, u64::MAX), None);
    let race::Stage::Solo {
        until,
        plan: Some(plan),
    } = stage
    else {
        panic!("{stage:?}");
    };
    assert_eq!(until, 2 * passes);
    assert_eq!(race.report.factor_operations, None);

    let (stage, rest) = price(&mut race, &session, (1 << 40, u64::MAX), Some(plan));
    assert!(matches!(stage, race::Stage::Priced { .. }), "{stage:?}");
    assert_eq!(spent + rest, whole, "nothing is done twice");
}

// Passes over a large matrix never put the barrier off for longer than a fixed amount of work.
#[test]
fn the_solo_work_grows_with_the_matrix_up_to_a_limit() {
    let budget = policy::RaceBudget::default();
    let units = |units: u32| clock::DetClock::work_units_to_sub_ticks(u64::from(units));
    let most = units(race::SOLO_MOST);

    assert_eq!(race::solo_sub_ticks(0, &budget), units(budget.solo_work));
    let [small, twice] = [1_000, 2_000].map(|pass| race::solo_sub_ticks(pass, &budget));
    assert!(small < twice && twice < most, "{small} {twice}");
    assert_eq!(small - units(budget.solo_work), twice - small);
    for pass in [1 << 30, u64::MAX] {
        assert_eq!(race::solo_sub_ticks(pass, &budget), most);
    }
    // Work asked for outright is not cut short.
    let patient = policy::RaceBudget {
        solo_work: u32::MAX,
        ..budget
    };
    assert_eq!(race::solo_sub_ticks(1 << 30, &patient), units(u32::MAX));
}

#[test]
fn a_start_the_caller_stops_keeps_its_analysis() {
    let model = Arc::new(PLANTED.banded(12).model);
    let mut session = session(&model, racing(8));
    let race = race_at(&mut session, 1_000);
    let analysed = analysed(&model, &mut fixture::clock());
    let operations = analysed.factor_operations();

    let mut clock = fixture::clock();
    let mut frame = clock.push_stop_frame_sub_ticks(1);
    let stage = race.start(&session, analysed, 3, &mut frame).unwrap();
    let lost = frame.finish();
    let race::Stage::Priced {
        analysed,
        until,
        lead: 3,
    } = stage
    else {
        panic!("{stage:?}");
    };
    assert_eq!(analysed.factor_operations(), operations);
    // The simplex works off what the attempt took, or stops this tight would go on forever.
    assert_eq!(until, 1_000 + lost);

    let mut frame = clock.push_stop_frame_sub_ticks(u64::MAX);
    let stage = race.start(&session, *analysed, 3, &mut frame).unwrap();
    assert!(matches!(stage, race::Stage::Racing(_)));
}

// Whatever does not fit is repeated at the cost of the arm or stage it belongs to, never for free.
#[test]
fn stops_too_tight_for_a_step_never_hold_up_a_race() {
    let program = PLANTED.program();
    let model = Arc::new(program.model);
    let (_, step) = arm(&model);
    let analysed = |session: &session::Session| {
        session
            .race_report()
            .is_some_and(|report| report.factor_operations.is_some())
    };
    // The first stops have no room to join the rows, the second ones only for the analysis in
    // pieces, and the others tighten once it is through.
    for (first, then, starts) in [
        (step / 30, step / 30, false),
        (step / 4, step / 4, true),
        (2 * step, step / 32, true),
        (2 * step, step / 2, true),
    ] {
        let mut session = session(&model, racing(1));
        let mut work = fixture::clock();
        let mut stops = 0;
        let value = loop {
            let stop = if analysed(&session) { then } else { first };
            match advance(&mut session, stop, &mut work) {
                Ok(value) => break value,
                Err(cause) => assert_eq!(cause, solve::Cause::Budget),
            }
            stops += 1;
            assert!(stops < 20_000, "stopped every {stop}");
        };

        let started = session.race_report().unwrap().barrier_sub_ticks > 0;
        assert_eq!(started, starts, "{first} then {then} of {step}");
        assert!(close(value, program.optimum), "{value}");
    }
}

// The executor hands neither arm to a worker once the token is set.
#[test]
fn an_epoch_cancelled_before_it_runs_hands_both_arms_back() {
    let model = Arc::new(PLANTED.banded(12).model);
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    for execution in executions() {
        let mut session = session(&model, racing(8));
        session.set_execution(execution);
        let (arm, step) = arm(&model);
        let heat = race::epoch::Heat::new(race::epoch::Course::new(0, 0), arm, step);
        let mut clock = fixture::clock();
        let mut frame = clock.push_stop_frame_sub_ticks(u64::MAX);
        let (heat, standing) = heat
            .advance(&mut session, request(), Some(&cancel), &mut frame)
            .unwrap();

        assert!(matches!(standing, race::epoch::Standing::Paused));
        assert_eq!(heat.spent(), (0, 0));
        assert_eq!(session.model().rows(), model.rows());
    }
}

#[test]
fn a_race_cancelled_from_another_thread_ends_cleanly() {
    let program = PLANTED.banded(12);
    let model = Arc::new(program.model);
    let start = std::time::Instant::now();
    seen(&mut session(&model, racing(8)), u64::MAX);
    let whole = start.elapsed();
    for execution in executions() {
        let mut cancelled = 0;
        for delay in (0..20).map(|part| whole * part / 20) {
            let mut session = session(&model, racing(8));
            session.set_execution(execution.clone());
            let cancel = clock::CancelToken::new();
            let token = cancel.clone();
            let timer = std::thread::spawn(move || {
                std::thread::sleep(delay);
                token.cancel();
            });
            match session.solve_with_cancel(request(), Some(&cancel)).unwrap() {
                solve::Outcome::Optimal(_) => {}
                solve::Outcome::Unsolved(unsolved) => {
                    assert_eq!(unsolved.cause, solve::Cause::Cancelled);
                    cancelled += 1;
                }
                other => panic!("{other:?}"),
            }
            timer.join().unwrap();

            assert!(session.lanes.paused.is_none());
            assert!(close(optimum(&mut session), program.optimum));
        }
        assert!(cancelled > 0);
    }
}

// Mean nonzeros per column of about 3, 5, 8 and 12.
fn ladder() -> [(Arc<model::Model>, i64); 4] {
    [2, 4, 8, 13].map(|further| {
        let program = PLANTED.braided(60, further);
        (Arc::new(program.model), program.optimum)
    })
}

fn early(column_nonzeros: u32, sample: u32) -> policy::EarlyStart {
    policy::EarlyStart {
        column_nonzeros,
        sample,
        ..policy::EarlyStart::default()
    }
}

// What a race grants the analysis under each of `forecasts` once the simplex has made some pivots:
// a share of the forecast.
fn granted<const N: usize>(
    model: &Arc<model::Model>,
    forecasts: [policy::EarlyStart; N],
) -> [f64; N] {
    let mut session = session(model, racing(8));
    let race = race_at(&mut session, 1 << 40);
    let request = solve::Request::new(solve::Budget::new(solve::Pivots::new(40)));
    let _ = driver::SolveDriver::drive(&mut session, request, None, &mut fixture::clock()).unwrap();
    assert!(session.counters().pivots >= 32);

    forecasts.map(|early| race.forecast(&session, early).analysis as f64)
}

// What the forecast grants grows with the square of the density up to the full one, where it
// neither jumps nor falls to nothing.
#[test]
fn a_forecast_grows_smoothly_with_the_density_of_the_columns() {
    const FULL: u32 = 8;
    let mut before = 0.0;
    for (model, _) in ladder() {
        let density = model.nonzeros() as f64 / f64::from(model.columns());
        assert!(density > before, "{density} after {before}");
        before = density;

        let grants: [f64; 32] = granted(&model, std::array::from_fn(|at| early(at as u32 + 1, 32)));
        let [whole, .., last] = grants;
        let [.., full, _] = granted(&model, [early(FULL, 32), early(1, 32)]);
        let expected = (density / f64::from(FULL)).min(1.0).powi(2);
        assert!((full / whole - expected).abs() < 1e-6, "{density}: {full}");
        assert!(last > 0.0);

        for (at, (own, next)) in (1..).zip(grants.iter().zip(grants.iter().skip(1))) {
            let fall = (f64::from(at) / f64::from(at + 1)).powi(2);
            assert!(next <= own, "{density}: a rise after {at}");
            assert!(*next >= fall * own - 2.0, "{density}: a cliff after {at}");
        }
    }
    assert!(before > f64::from(FULL));
}

#[test]
fn a_forecast_waits_for_a_sample_of_pivots() {
    let (model, _) = &ladder()[2];

    let [enough, short] = granted(model, [early(8, 32), early(8, 1 << 20)]);
    assert!(enough > 0.0);
    assert_eq!(short, 0.0);
}

#[test]
fn a_race_on_any_density_ends_the_same_inline_and_on_a_pool() {
    let workers = exec::WorkerCount::new(2).unwrap();
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers)).unwrap();
    let policy::RacePolicy::Auto(budget) = forecast(8) else {
        unreachable!();
    };
    let race = policy::RacePolicy::Auto(policy::RaceBudget {
        early: budget.early.map(|early| policy::EarlyStart {
            column_nonzeros: 8,
            ..early
        }),
        ..budget
    });
    for (model, optimum) in ladder() {
        let [inline, pooled] = [
            exec::Execution::Inline,
            exec::Execution::Pool {
                pool: pool.clone(),
                workers,
            },
        ]
        .map(|execution| {
            let mut session = session(&model, race);
            session.set_execution(execution);
            seen(&mut session, u64::MAX)
        });

        assert!(inline.report.unwrap().barrier_sub_ticks > 0, "{inline:?}");
        assert!(close(f64::from_bits(inline.optimum.unwrap()), optimum));
        assert_eq!(inline, pooled);
    }
}

// Reading the point leaves the race as it was, and it comes with neither a bound nor an optimum.
#[test]
fn a_paused_race_lends_its_interior_point_and_proves_nothing_by_it() {
    let model = Arc::new(PLANTED.banded(12).model);
    let whole = seen(&mut session(&model, forecast(1 << 20)), u64::MAX);
    let total = whole.work.sub_ticks();
    let mut lent = 0;
    for part in (1..40).step_by(3) {
        let [mut read, mut unread] = [(); 2].map(|()| session(&model, forecast(1 << 20)));
        assert_eq!(read.best_interior_primal(), None);
        let cut = seen(&mut read, total / 40 * part);
        assert_eq!(cut, seen(&mut unread, total / 40 * part));
        if let Some(point) = read.best_interior_primal() {
            lent += 1;
            assert_eq!(cut.optimum, None);
            assert_eq!(point.len(), model.columns() as usize);
            assert!(point.iter().all(|value| value.is_finite()));
            assert!(!read.is_optimal());
            assert!(read.bound_certificate().unwrap().is_none());
            assert!(read.cutoff_certificate().is_none());
        }
        assert_eq!(seen(&mut read, u64::MAX), seen(&mut unread, u64::MAX));
        assert_eq!(read.best_interior_primal(), None);
    }
    assert!(lent > 1, "{lent}");

    let mut moved = (1..40)
        .map(|part| {
            let mut session = session(&model, forecast(1 << 20));
            let _ = seen(&mut session, total / 40 * part);
            session
        })
        .find(|session| session.best_interior_primal().is_some())
        .unwrap();
    tighten(&mut moved);
    assert_eq!(moved.best_interior_primal(), None);
}

// The simplex may have waited for most of the race, but its caller gets the better bound of the two.
#[test]
fn a_paused_race_answers_with_the_bound_of_the_barrier() {
    let program = PLANTED.boxed(12);
    let model = Arc::new(program.model);
    let total = seen(&mut session(&model, forecast(1 << 20)), u64::MAX)
        .work
        .sub_ticks();
    let mut near = 0;
    for part in (1..40).step_by(3) {
        let stop = total / 40 * part;
        let runs = executions().map(|execution| {
            let mut raced = session(&model, forecast(1 << 20));
            raced.set_execution(execution);
            let cut = seen(&mut raced, stop);
            let bound = raced.bound().unwrap();
            // Asked again, or after going on for nothing, it stands by it.
            assert_eq!(raced.bound().unwrap(), bound);
            if cut.optimum.is_none() {
                let _ = seen(&mut raced, 0);
                assert_eq!(raced.bound().unwrap(), bound);
            }
            (cut.optimum, bound)
        });
        assert_eq!(runs[0], runs[1]);
        assert_eq!(runs[0], runs[2]);

        let (None, Some(bound)) = runs[0] else {
            continue;
        };
        assert!(!bound.exceeds(program.optimum), "{part}: {bound:?}");
        let mut alone = session(&model, policy::RacePolicy::Off);
        assert_eq!(seen(&mut alone, stop).optimum, None);
        let slack = 1 + program.optimum.abs() / 100;
        let within = |bound: bound::Safe| bound.exceeds(program.optimum - slack);
        near += usize::from(within(bound) && !alone.bound().unwrap().is_some_and(within));
    }
    assert!(near > 1, "{near}");
}

// A few columns with an open side do not keep the barrier from proving a bound early on, the same on
// any number of threads.
#[test]
fn a_paused_race_answers_with_a_bound_over_open_columns() {
    let program = PLANTED.mostly_boxed(12);
    let model = Arc::new(program.model);
    let mut whole = session(&model, forecast(1 << 20));
    let total = seen(&mut whole, u64::MAX).work.sub_ticks();
    // An optimum has a bound of its own.
    assert_eq!(whole.held_bound(), None);
    for part in (16..40).step_by(3) {
        let runs = executions().map(|execution| {
            let mut raced = session(&model, forecast(1 << 20));
            raced.set_execution(execution);
            let cut = seen(&mut raced, total / 40 * part);
            let held = raced.held_bound();
            let bound = raced.bound().unwrap();
            (cut, held, bound)
        });
        assert_eq!(runs[0], runs[1]);
        assert_eq!(runs[0], runs[2]);

        let (cut, held, bound) = &runs[0];
        assert_eq!(cut.optimum, None);
        let held = held.unwrap();
        assert!(!held.exceeds(program.optimum), "{part}: {held:?}");
        assert!(bound.is_some(), "{part}");
    }
}

// Callers asking only for steering may still read the exact barrier bound held by the session.
#[test]
fn a_paused_race_under_steering_only_keeps_its_held_bound() {
    let program = PLANTED.mostly_boxed(12);
    let model = Arc::new(program.model);
    let total = seen(&mut session(&model, forecast(1 << 20)), u64::MAX)
        .work
        .sub_ticks();
    let steering = request().with_bound(solve::Bound::SteeringOnly);
    for part in (16..40).step_by(3) {
        let mut raced = session(&model, forecast(1 << 20));
        let mut clock = fixture::clock();
        let mut frame = clock.push_stop_frame_sub_ticks(total / 40 * part);
        let outcome = raced
            .solve_with_clock(steering, None, frame.clock_mut())
            .unwrap();
        let solve::Outcome::Unsolved(unsolved) = outcome else {
            panic!("{part}: expected paused race, got {outcome:?}");
        };
        assert_eq!(unsolved.bound, None);
        let held = raced.held_bound().unwrap();
        assert!(!held.exceeds(program.optimum), "{part}: {held:?}");
    }
}

// The bound belongs to the boxes it was evaluated over.
#[test]
fn a_bound_of_the_barrier_goes_with_the_boxes_it_was_proved_over() {
    let program = PLANTED.boxed(12);
    let model = Arc::new(program.model);
    let total = seen(&mut session(&model, forecast(1 << 20)), u64::MAX)
        .work
        .sub_ticks();
    let mut held = 0;
    for part in 1..40 {
        let mut raced = session(&model, forecast(1 << 20));
        let _ = seen(&mut raced, total / 40 * part);
        let binding = raced.binding();
        if raced.last_held(binding).is_none() {
            continue;
        }
        held += 1;
        tighten(&mut raced);
        assert_eq!(raced.last_held(raced.binding()), None);
        assert!(raced.bound().unwrap().is_none());
    }
    assert!(held > 1, "{held}");
}

// Solves under `cutoff` for at most `stop` sub-ticks; the bound of a cutoff, or the optimum.
fn under(
    session: &mut session::Session,
    cutoff: Option<i64>,
    stop: u64,
) -> Option<Result<f64, bound::Safe>> {
    let mut clock = fixture::clock();
    let mut frame = clock.push_stop_frame_sub_ticks(stop);
    match session
        .solve_with_clock(request().with_cutoff(cutoff), None, frame.clock_mut())
        .unwrap()
    {
        solve::Outcome::Optimal(view) => Some(Ok(view.objective().unwrap())),
        solve::Outcome::Cutoff(bound) => Some(Err(bound)),
        solve::Outcome::Unsolved(_) => None,
        other @ solve::Outcome::Infeasible(_) => panic!("{other:?}"),
    }
}

#[test]
fn a_cutoff_leaves_the_race_alone_unless_the_simplex_proves_it() {
    let program = PLANTED.banded(12);
    let model = Arc::new(program.model);
    let mut plain = session(&model, racing(8));
    let without = seen(&mut plain, u64::MAX);
    let mut kept = session(&model, racing(8));
    let value = under(&mut kept, Some(i64::MAX / 4), u64::MAX)
        .unwrap()
        .unwrap();
    assert!(close(value, program.optimum));
    assert_eq!(kept.race_report(), without.report);
    assert!(matches!(
        kept.race_report().unwrap().finish,
        Some((race::Arm::Barrier, _))
    ));

    // Whichever arm ends first, a cutoff is reported only with an exact bound past it.
    let below = program.optimum - 1_000;
    let mut cut = session(&model, racing(1 << 20));
    let proof = under(&mut cut, Some(below), u64::MAX).unwrap().unwrap_err();
    assert!(proof.exceeds(below), "{proof:?}");
    let mut alone = session(&model, policy::RacePolicy::Off);
    let _ = under(&mut alone, Some(below), u64::MAX);
    assert_eq!(
        cut.cutoff_certificate().is_some(),
        alone.cutoff_certificate().is_some()
    );
}
