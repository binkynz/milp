//! Epochs of a race: both arms advance to a shared horizon, in turn or side by side.

use std::sync::{Arc, Mutex, PoisonError};

use milp_core::{clock, exec};

use crate::barrier::arm;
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

/// The two arms of a race and the horizon both have reached, counted from the start of each. The
/// simplex arm works on the caller's session.
#[derive(Debug)]
pub(super) struct Heat {
    simplex: u64,
    // How the simplex arm ended, possibly beyond the horizon.
    ended: Option<driver::Ended>,
    barrier: arm::Arm,
    horizon: u64,
    quantum: u64,
}

impl Heat {
    /// `simplex` is what the simplex arm has worked already; the barrier has yet to catch up.
    pub(super) fn new(simplex: u64, barrier: arm::Arm, quantum: u64) -> Heat {
        Heat {
            simplex,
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
            None => target.saturating_sub(self.simplex),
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
        let both = share > 0 && !self.barrier.settled() && self.barrier.spent() < target;
        let execution = session.lanes.execution.clone();
        let (barrier, [simplex, interior]) = if both && execution.workers() > exec::WorkerCount::ONE
        {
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

    // The count the simplex settled the solve at. Giving up is no finish: the barrier goes on.
    fn finished(&self) -> Option<u64> {
        match self.ended {
            None | Some(driver::Ended::Unsolved(_)) => None,
            Some(_) => Some(self.simplex),
        }
    }

    fn judge(&mut self, target: u64) -> Standing {
        let reached = |ended: bool, at: u64| ended || at >= target;
        if !reached(self.ended.is_some(), self.simplex)
            || !reached(
                self.barrier.settled() || self.barrier.retired(),
                self.barrier.spent(),
            )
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

impl Done<Option<Slice>> {
    // An arm that a cancelled epoch never got to.
    fn skipped(mut clock: clock::DetClock) -> Done<Option<Slice>> {
        Done {
            result: Ok(None),
            delta: clock.take_delta(),
        }
    }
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

    // The session and the arm move into the epoch and out again, whatever happens in it. One that
    // was cancelled keeps what the arms got done.
    fn together(
        self,
        execution: &exec::Execution,
        session: &mut session::Session,
        arm: arm::Arm,
    ) -> Result<Both, solve::Error> {
        let own = std::mem::replace(session, placeholder()?);
        let shared = Arc::new((Mutex::new((Some(own), None)), Mutex::new((Some(arm), None))));
        let solve = match execution {
            exec::Execution::Pool { pool, .. } => pool.next_solve_id(),
            _ => exec::SolveId::new(0),
        };
        let cancel = self.cancel.clone();
        let idle = self.clock.clone();
        let task = {
            let shared = Arc::clone(&shared);
            move |worker: clock::WorkerId| match worker.index() {
                0 => {
                    let mut side = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
                    let (own, done) = &mut *side;
                    *done = own.as_mut().map(|own| self.simplex(own));
                }
                1 => {
                    let mut side = shared.1.lock().unwrap_or_else(PoisonError::into_inner);
                    let (arm, done) = &mut *side;
                    *done = arm.as_mut().map(|arm| self.barrier(arm));
                }
                _ => {}
            }
        };
        let ran = execution.execute_epoch(solve, cancel.as_ref(), task);

        let (own, simplex) = {
            let mut side = shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            (side.0.take(), side.1.take())
        };
        let (arm, barrier) = {
            let mut side = shared.1.lock().unwrap_or_else(PoisonError::into_inner);
            (side.0.take(), side.1.take())
        };
        *session = own.ok_or_else(super::invariant)?;
        let arm = arm.ok_or_else(super::invariant)?;
        match (ran, simplex, barrier) {
            (Ok(_), Some(simplex), Some(barrier)) => Ok((arm, [simplex, barrier])),
            (Err(exec::ExecError::Cancelled { .. }), simplex, barrier) => {
                let done = [simplex, barrier]
                    .map(|done| done.unwrap_or_else(|| Done::skipped(idle.clone())));
                Ok((arm, done))
            }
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
        let mut heat = Heat::new(1, barrier, step);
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
}
