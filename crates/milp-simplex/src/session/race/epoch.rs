//! Epochs of a race: both arms advance to a shared horizon, in turn or side by side.
//!
//! Side by side, workers without an arm wait to share the factorizations of the barrier, and so
//! does the one that is done with the simplex.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use milp_core::{clock, exec, util};

use crate::barrier::{arm, hsd};
use crate::model::{self, builder, term};
use crate::session::{self, driver};
use crate::{policy, solve};

/// How a stretch of simplex work ended.
pub(super) enum End {
    Settled(driver::Ended),
    /// The stretch is over.
    Paused,
    /// The caller's own limit came first.
    Limited,
}

/// A stretch of simplex work and the sub-ticks it took.
pub(super) struct Slice {
    pub(super) end: End,
    pub(super) elapsed: u64,
}

/// Runs `session` for at most `stop` sub-ticks of `clock`.
pub(super) fn simplex(
    session: &mut session::Session,
    request: solve::Request,
    stop: u64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Slice, solve::Error> {
    let request = solve::Request {
        bound: solve::Bound::Asked,
        ..request
    };
    let mut frame = clock.push_stop_frame_sub_ticks(stop);
    let ended = match driver::SolveDriver::drive(session, request, cancel, frame.clock_mut())? {
        solve::Outcome::Optimal(_) => Some(driver::Ended::Optimal),
        solve::Outcome::Infeasible(ray) => Some(driver::Ended::Infeasible(ray)),
        solve::Outcome::Cutoff(bound) => Some(driver::Ended::Cutoff(bound)),
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        }) => None,
        solve::Outcome::Unsolved(unsolved) => Some(driver::Ended::Unsolved(unsolved)),
    };
    let elapsed = frame.finish();

    Ok(Slice {
        end: match ended {
            Some(ended) => End::Settled(ended),
            None if elapsed < stop => End::Limited,
            None => End::Paused,
        },
        elapsed,
    })
}

/// Where a race stands after an epoch.
pub(super) enum Standing {
    Open,
    /// The caller's limit or cancellation came before the horizon.
    Paused,
    /// Only the simplex is left.
    Alone,
    Simplex(driver::Ended, u64),
    Barrier(Box<session::Session>, u64),
}

// Work of the barrier for every unit of the simplex's while the barrier is catching up or getting
// ahead. A barrier that wins then takes a sixteenth longer, and one that comes to nothing has not
// held the simplex up altogether.
const PACE: u64 = 16;

/// How far the simplex goes for every horizon, which counts the work of the barrier: at a fraction
/// of its [`PACE`] until the barrier has caught up or is `lead` sub-ticks ahead, and as much behind
/// from there.
#[derive(Clone, Copy, Debug)]
pub(super) struct Course {
    // What the simplex had worked when the barrier started.
    start: u64,
    lead: u64,
}

impl Course {
    pub(super) fn new(start: u64, lead: u64) -> Course {
        Course { start, lead }
    }

    // The simplex count that goes with `horizon`.
    fn simplex(self, horizon: u64) -> u64 {
        self.start
            .saturating_add(horizon / PACE)
            .max(horizon.saturating_sub(self.lead))
    }

    // The first horizon the simplex count of which reaches `count`.
    fn horizon(self, count: u64) -> u64 {
        let beside = count.saturating_sub(self.start).saturating_mul(PACE);

        beside.min(count.saturating_add(self.lead))
    }
}

/// The two arms of a race, what each has worked from its start and the horizon both have reached.
/// The simplex arm works on the caller's session.
#[derive(Debug)]
pub(super) struct Heat {
    course: Course,
    simplex: u64,
    // How the simplex arm ended, possibly beyond the horizon.
    ended: Option<driver::Ended>,
    barrier: arm::Arm,
    horizon: u64,
    quantum: u64,
}

impl Heat {
    /// The simplex arm stands at the start of `course`; the barrier has yet to catch up.
    pub(super) fn new(course: Course, barrier: arm::Arm, quantum: u64) -> Heat {
        Heat {
            course,
            simplex: course.start,
            ended: None,
            barrier,
            horizon: 0,
            quantum,
        }
    }

    /// Sub-ticks each arm has worked, the simplex first.
    pub(super) fn spent(&self) -> (u64, u64) {
        (self.simplex, self.barrier.spent())
    }

    /// Whether the end of the simplex arm, if it has one, is also one under `cutoff`.
    pub(super) fn stands(&self, cutoff: Option<i64>) -> bool {
        match &self.ended {
            Some(driver::Ended::Cutoff(bound)) => {
                cutoff.is_some_and(|cutoff| bound.exceeds(cutoff))
            }
            _ => true,
        }
    }

    pub(super) fn best_interior_primal(&self) -> Option<&[f64]> {
        self.barrier.best_interior_primal()
    }

    pub(super) fn best_dual(&self) -> Option<&hsd::Dual> {
        self.barrier.best_dual()
    }

    /// Advances both arms to the next horizon and charges `frame` for them in arm order.
    pub(super) fn advance(
        mut self,
        session: &mut session::Session,
        request: solve::Request,
        cancel: Option<&clock::CancelToken>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<(Heat, Standing), solve::Error> {
        // With a finish waiting, the horizon need not go past it.
        let waiting = [
            self.finished(),
            self.barrier.settled().then(|| self.barrier.spent()),
        ];
        let target = waiting
            .into_iter()
            .flatten()
            .min()
            .unwrap_or_else(|| self.horizon.saturating_add(self.quantum));

        // The ceilings only pass the caller's stop on to the arms' own clocks.
        let remaining = frame.stop_remaining_sub_ticks();
        let share = match self.ended {
            Some(_) => 0,
            None => self.course.simplex(target).saturating_sub(self.simplex),
        };
        let order = Order {
            request,
            stop: share.min(remaining),
            target,
            ceiling: remaining.saturating_sub(share),
            cancel: cancel.cloned(),
            clock: {
                let clock = frame.clock_mut();
                clock::DetClock::new(clock.worker(), clock.weights())
            },
        };
        let execution = self.crew(&session.lanes.execution, share > 0, target)?;
        let (barrier, [simplex, interior]) = if execution.workers() > exec::WorkerCount::ONE {
            order.together(&execution, session, self.barrier)?
        } else {
            order.in_turn(session, self.barrier)?
        };
        self.barrier = barrier;
        charge(frame.clock_mut(), &simplex.delta);
        charge(frame.clock_mut(), &interior.delta);
        if let Some(slice) = simplex.result? {
            self.simplex = self.simplex.saturating_add(slice.elapsed);
            if let End::Settled(ended) = slice.end {
                self.ended = Some(ended);
            }
        }
        interior.result?;

        let standing = self.judge(target);
        // A race stopped short of the horizon goes on toward the same one.
        if !matches!(standing, Standing::Paused) {
            self.horizon = target;
        }
        Ok((self, standing))
    }

    // As many workers of `execution` as have something to do on the way to `target`, where the
    // simplex takes part if `simplex` is set.
    fn crew(
        &mut self,
        execution: &exec::Execution,
        simplex: bool,
        target: u64,
    ) -> Result<exec::Execution, solve::Error> {
        self.barrier
            .staff(execution.sub_executor(execution.workers()).workers())?;
        let runs = !self.barrier.settled() && self.barrier.spent() < target;
        let most = if runs && self.barrier.shares() {
            execution.workers()
        } else if runs && simplex {
            exec::WorkerCount::new(2).map_err(|_| super::invariant())?
        } else {
            exec::WorkerCount::ONE
        };

        Ok(execution.sub_executor(most))
    }

    // The horizon the simplex settled the solve at. Giving up is no finish: the barrier goes on.
    fn finished(&self) -> Option<u64> {
        match self.ended {
            None | Some(driver::Ended::Unsolved(_)) => None,
            Some(_) => Some(self.course.horizon(self.simplex)),
        }
    }

    fn judge(&mut self, target: u64) -> Standing {
        if !(self.ended.is_some() || self.simplex >= self.course.simplex(target))
            || !(self.barrier.settled() || self.barrier.retired() || self.barrier.spent() >= target)
        {
            return Standing::Paused;
        }

        let simplex = self.finished();
        let at = self.barrier.spent();
        if at <= target
            && simplex.is_none_or(|own| at < own)
            && let Some(settled) = self.barrier.take()
        {
            return Standing::Barrier(settled, at);
        }
        if !self.barrier.retired() && simplex.is_none_or(|own| own > target) {
            return Standing::Open;
        }
        match self.ended.take() {
            Some(ended) => Standing::Simplex(ended, self.simplex),
            None => Standing::Alone,
        }
    }
}

// What both arms are told to do in one epoch.
struct Order {
    request: solve::Request,
    // Sub-ticks the simplex may take.
    stop: u64,
    // The horizon of the barrier's own count, and what the caller leaves it to get there.
    target: u64,
    ceiling: u64,
    cancel: Option<clock::CancelToken>,
    // A clock at zero with the caller's prices.
    clock: clock::DetClock,
}

// What an arm did and what that cost.
struct Done<T> {
    result: Result<T, solve::Error>,
    delta: clock::ClockDelta,
}

type Both = (arm::Arm, [Done<Option<Slice>>; 2]);

impl Order {
    // `None` if there is nothing left for the simplex to do.
    fn simplex(&self, session: &mut session::Session) -> Done<Option<Slice>> {
        let mut clock = self.clock.clone();
        let result = if self.stop > 0 {
            let cancel = self.cancel.as_ref();
            simplex(session, self.request, self.stop, cancel, &mut clock).map(Some)
        } else {
            Ok(None)
        };

        Done {
            result,
            delta: clock.take_delta(),
        }
    }

    fn barrier(&self, arm: &mut arm::Arm) -> Done<Option<Slice>> {
        let mut clock = self.clock.clone();
        let cancel = self.cancel.as_ref();
        let result = arm.advance(self.target, self.ceiling, cancel, &mut clock);

        Done {
            result: result.map(|()| None).map_err(super::broken),
            delta: clock.take_delta(),
        }
    }

    fn in_turn(
        &self,
        session: &mut session::Session,
        mut arm: arm::Arm,
    ) -> Result<Both, solve::Error> {
        let done = [self.simplex(session), self.barrier(&mut arm)];

        Ok((arm, done))
    }

    // The session and the arm move into the epoch and out again, whatever happens in it. The epoch
    // knows nothing of the cancellation, which the arms look out for themselves: it would skip
    // workers one by one, and the others might wait for them.
    fn together(
        self,
        execution: &exec::Execution,
        session: &mut session::Session,
        arm: arm::Arm,
    ) -> Result<Both, solve::Error> {
        let own = std::mem::replace(session, placeholder()?);
        let board = Arc::clone(arm.board());
        board.open();
        let shared = Arc::new((Mutex::new((Some(own), None)), Mutex::new((Some(arm), None))));
        let solve = match execution {
            exec::Execution::Pool { pool, .. } => pool.next_solve_id(),
            _ => exec::SolveId::new(0),
        };
        let task = {
            let shared = Arc::clone(&shared);
            let taken = (AtomicBool::new(false), AtomicBool::new(false));
            let first = |taken: &AtomicBool| !taken.swap(true, Ordering::Relaxed);
            // Every worker first takes any arm still free; the main one prefers the simplex, the
            // others the barrier. So once one waits at the board, the barrier is already running
            // on some thread, and closes the board when it is done.
            move |worker: clock::WorkerId| {
                let simplex = || {
                    if first(&taken.0) {
                        let mut side = util::lock_unpoisoned(&shared.0);
                        let (own, done) = &mut *side;
                        *done = own.as_mut().map(|own| self.simplex(own));
                    }
                };
                if worker == clock::WorkerId::MAIN {
                    simplex();
                }
                if first(&taken.1) {
                    let _closing = board.closing();
                    let mut side = util::lock_unpoisoned(&shared.1);
                    let (arm, done) = &mut *side;
                    *done = arm.as_mut().map(|arm| self.barrier(arm));
                }
                simplex();
                board.help();
            }
        };
        let ran = execution.execute_epoch(solve, None, task);

        let (own, simplex) = {
            let mut side = util::lock_unpoisoned(&shared.0);
            (side.0.take(), side.1.take())
        };
        let (arm, barrier) = {
            let mut side = util::lock_unpoisoned(&shared.1);
            (side.0.take(), side.1.take())
        };
        *session = own.ok_or_else(super::invariant)?;
        let arm = arm.ok_or_else(super::invariant)?;
        match (ran, simplex, barrier) {
            (Ok(_), Some(simplex), Some(barrier)) => Ok((arm, [simplex, barrier])),
            _ => Err(super::invariant().into()),
        }
    }
}

// Stands in for a session while an epoch holds it.
fn placeholder() -> Result<session::Session, session::InvariantError> {
    let (model, _) = builder::Builder::new()
        .objective(term::Terms::default())
        .map_err(|_| super::invariant())?;
    let model: model::Model = model.build();

    Ok(session::Session::new(
        Arc::new(model),
        policy::SimplexPolicy::default(),
    ))
}

// Adds an arm's work to the caller's clock, by kind and in total.
fn charge(clock: &mut clock::DetClock, delta: &clock::ClockDelta) {
    let before = clock.spent_sub_ticks();
    for family in clock::CounterFamily::ALL {
        clock.record(family, delta.stats().get(family));
    }
    let recorded = clock.spent_sub_ticks().saturating_sub(before);
    clock.charge_sub_ticks(delta.sub_ticks().saturating_sub(recorded));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::barrier::{self, fixture, stepper};
    use crate::bound;
    use crate::session::{race, snapshot};

    // The barrier wins at `horizon` just when the simplex goes no further for it than it did.
    #[test]
    fn a_count_is_reached_at_its_horizon_and_not_before() {
        for start in [0, 1, 5, 40] {
            for lead in [0, 1, 30] {
                let course = Course::new(start, lead);
                assert_eq!(course.simplex(0), start);
                for count in 0..200 {
                    let due = course.horizon(count);

                    assert!(course.simplex(due) >= count, "{course:?} {count}");
                    assert!(
                        due == 0 || course.simplex(due - 1) < count,
                        "{course:?} {count}"
                    );
                }
                for horizon in 1..200 {
                    assert!(course.simplex(horizon) >= course.simplex(horizon - 1));
                    assert!(course.simplex(horizon) >= horizon.saturating_sub(lead));
                    assert!(course.simplex(horizon) >= start + horizon / PACE);
                    assert!(course.simplex(horizon) <= start + horizon);
                }
            }
        }
    }

    // The count the simplex gave up at must not hold the horizon back.
    #[test]
    fn the_barrier_finishes_after_the_simplex_gave_up() {
        let program = fixture::Planted {
            rows: 60,
            columns: 120,
            dense: 0,
            seed: 1,
        }
        .banded(6);
        let model = Arc::new(program.model);
        let settings = policy::SimplexPolicy::default();
        let mut clock = fixture::clock();
        let policy = barrier::BarrierPolicy::default();
        let plan = stepper::Plan::pose(&model, program.objective, &policy, &mut clock).unwrap();
        let stepper::Analysis::Counted(analysed) = plan.analyse(u64::MAX, &mut clock).unwrap()
        else {
            panic!("no frame is active");
        };
        let step = analysed.step_sub_ticks(clock.weights());
        let stepper::Allocation::Ready(stepper) = analysed.stepper(&mut clock).unwrap() else {
            panic!("no frame is active");
        };
        let barrier = arm::Arm::new(stepper, step, (Arc::clone(&model), settings));
        let mut heat = Heat::new(Course::new(1, 0), barrier, step);
        heat.ended = Some(driver::Ended::Unsolved(solve::Unsolved {
            cause: solve::Cause::Numerical(solve::Trouble::Vertex),
            bound: None,
        }));

        let mut session = session::Session::new(model, settings);
        let request = solve::Request::new(solve::Budget::new(solve::Pivots::new(u32::MAX)));
        let mut frame = clock.push_stop_frame_sub_ticks(u64::MAX);
        for _ in 0..1_000 {
            let (next, standing) = heat
                .advance(&mut session, request, None, &mut frame)
                .unwrap();
            heat = next;
            match standing {
                Standing::Open => {}
                Standing::Barrier(settled, at) => {
                    assert!(settled.is_optimal());
                    assert_eq!(at, heat.spent().1);
                    return;
                }
                _ => panic!("the barrier is the only arm left"),
            }
        }
        panic!("the horizon stood still");
    }

    // A race paused with the simplex arm stopped at a cutoff that `bound` exceeds, ahead of the
    // horizon.
    fn stopped(model: &Arc<model::Model>, bound: bound::Safe) -> session::Session {
        let mut settings = policy::SimplexPolicy {
            race: policy::RacePolicy::Auto(policy::RaceBudget {
                solo_work: 0,
                solo_passes: 32,
                analysis_share: 1.0,
                steps: 8,
                epochs: 16,
                early: None,
            }),
            ..policy::SimplexPolicy::default()
        };
        settings.dispatch.method = policy::Method::Auto;
        let mut own = session::Session::new(Arc::clone(model), settings);
        for _ in 0..1_000 {
            let mut clock = fixture::clock();
            let mut frame = clock.push_stop_frame_sub_ticks(1 << 16);
            let paused = own
                .solve_with_clock(request(None), None, frame.clock_mut())
                .unwrap();
            assert!(matches!(paused, solve::Outcome::Unsolved(_)), "{paused:?}");
            let race = own.lanes.paused.as_mut().unwrap();
            if let race::Stage::Racing(heat) = &mut race.stage
                && heat.ended.is_none()
            {
                heat.ended = Some(driver::Ended::Cutoff(bound));
                race.simplex = driver::Continuation::Fresh;
                return own;
            }
        }
        panic!("the race never started");
    }

    fn request(cutoff: Option<i64>) -> solve::Request {
        solve::Request::new(solve::Budget::new(solve::Pivots::new(u32::MAX)))
            .with_bound(solve::Bound::Asked)
            .with_cutoff(cutoff)
    }

    #[test]
    fn a_cutoff_behind_the_horizon_holds_for_no_looser_one() {
        let program = fixture::Planted {
            rows: 200,
            columns: 400,
            dense: 0,
            seed: 3,
        }
        .banded(12);
        let model = Arc::new(program.model);
        let below = program.optimum - 1_000;
        let mut alone = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let solve::Outcome::Cutoff(bound) = alone.solve(request(Some(below))).unwrap() else {
            panic!("the optimum is far above the cutoff");
        };
        assert!(bound.exceeds(below) && !bound.exceeds(program.optimum));

        for looser in [None, Some(program.optimum)] {
            let mut own = stopped(&model, bound);
            let outcome = own.solve(request(looser)).unwrap();
            let solve::Outcome::Optimal(view) = outcome else {
                panic!("{looser:?}: {outcome:?}");
            };
            let value = view.objective().unwrap();
            assert!((value - program.optimum as f64).abs() < 1e-3, "{value}");
        }
        for cutoff in [below, below - 1, below + 1] {
            let mut own = stopped(&model, bound);
            assert!(own.lanes.paused.as_ref().is_some_and(|race| {
                matches!(&race.stage, race::Stage::Racing(heat) if heat.stands(Some(cutoff)))
            }));
            match own.solve(request(Some(cutoff))).unwrap() {
                solve::Outcome::Cutoff(bound) => {
                    assert!(bound.exceeds(cutoff));
                    if let Some(cert) = own.cutoff_certificate() {
                        assert_eq!(cert.cutoff(), cutoff);
                    }
                }
                solve::Outcome::Optimal(_) => {}
                other => panic!("{other:?}"),
            }
        }
    }

    // The digits of every float in the field `name` of the barrier's factor, enough to tell any two
    // apart.
    fn digits<'a>(heat: &'a str, name: &str) -> &'a str {
        let (_, factor) = heat.split_once("factor: Factor {").unwrap();
        let (_, values) = factor.split_once(&format!(" {name}: [")).unwrap();

        values.split_once(']').unwrap().0
    }

    // All that a caller or the next stretch of the race could tell the number of workers by.
    #[derive(Debug, PartialEq)]
    struct Trace {
        value: String,
        pivot: String,
        interior: Option<Vec<u64>>,
        dual: String,
        basis: snapshot::Snapshot,
        report: race::Report,
        work: clock::ClockDelta,
    }

    // The rows are enough for the workers to pay.
    #[test]
    fn a_race_on_shared_factorizations_leaves_the_same_bits() {
        let program = fixture::Planted {
            rows: 30_000,
            columns: 60_000,
            dense: 0,
            seed: 4,
        }
        .banded(12);
        let model = Arc::new(program.model);
        let mut settings = policy::SimplexPolicy {
            race: policy::RacePolicy::Auto(policy::RaceBudget {
                solo_work: 0,
                solo_passes: 32,
                analysis_share: 1e6,
                steps: 1,
                epochs: 2,
                early: None,
            }),
            ..policy::SimplexPolicy::default()
        };
        settings.dispatch.method = policy::Method::Auto;
        let run = |execution: exec::Execution| {
            let mut own = session::Session::new(Arc::clone(&model), settings);
            let shared = execution.workers() > exec::WorkerCount::ONE;
            own.set_execution(execution);
            let mut clock = fixture::clock();
            let mut traces = Vec::new();
            while traces.len() < 3 {
                let mut frame = clock.push_stop_frame_sub_ticks(1 << 29);
                let outcome = own.solve_with_clock(request(None), None, frame.clock_mut());
                assert!(matches!(outcome, Ok(solve::Outcome::Unsolved(_))));
                frame.finish();
                let paused = own.lanes.paused.as_ref().unwrap();
                let race::Stage::Racing(heat) = &paused.stage else {
                    continue;
                };
                assert_eq!(heat.barrier.shares(), shared);
                let text = format!("{heat:?}");
                let interior = heat.best_interior_primal();

                traces.push(Trace {
                    value: digits(&text, "value").to_owned(),
                    pivot: digits(&text, "pivot").to_owned(),
                    interior: interior.map(|x| x.iter().map(|x| x.to_bits()).collect()),
                    dual: format!("{:?}", heat.best_dual()),
                    basis: own.basis(snapshot::Weights::Keep),
                    report: own.race_report().unwrap(),
                    work: clock.take_delta(),
                });
            }
            traces
        };
        let workers = |count| exec::WorkerCount::new(count).unwrap();
        let alone = run(exec::Execution::Dedicated(workers(1)));
        assert!(alone.iter().all(|trace| trace.value.len() > 1_000_000));
        assert!(alone.is_sorted_by(|a, b| a.value != b.value));

        // Fewer threads than workers, too.
        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers(3))).unwrap();
        for count in [2, 4, 8] {
            let pool = exec::Execution::Pool {
                pool: pool.clone(),
                workers: workers(count),
            };
            for execution in [exec::Execution::Dedicated(workers(count)), pool] {
                assert!(run(execution.clone()) == alone, "{execution:?}");
            }
        }
    }
}
