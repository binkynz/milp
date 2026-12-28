//! A resumable barrier solve carried through to a certified vertex.
//!
//! The interior-point steps, the recovery of a basis and the simplex polish all run on the arm's
//! own work count, so the arm is settled only once a session of its own stands at an optimum.

use std::sync::Arc;

use milp_core::{clock, exec};

use super::{basis_recovery, board, hsd, stepper};
use crate::model;
use crate::session::{self, snapshot};
use crate::solve;
use crate::{barrier, policy};

// Times a step may run out of the arm's own grant before the arm gives up. The caller's stops and
// cancellations do not count.
const STRIKES: u32 = 2;
// Steps' worth of work the arm may run past a horizon to finish what it began.
const OVERRUN: u64 = 4;

/// What the arm works on next.
#[derive(Debug)]
enum Stage {
    Interior(Box<stepper::Stepper>),
    Landing(Box<barrier::Point>),
    Polish(Box<Polish>),
    Settled(Box<session::Session>),
    Retired,
}

/// A simplex solve from the recovered basis.
#[derive(Debug)]
struct Polish {
    session: session::Session,
    // Where the primal method starts over if the dual one runs into numerical trouble or doubts
    // its optimum.
    landing: Option<snapshot::Snapshot>,
}

/// An interior-point solve, its basis recovery and its polish as one resumable computation.
#[derive(Debug)]
pub(crate) struct Arm {
    stage: Stage,
    model: Arc<model::Model>,
    settings: policy::SimplexPolicy,
    // What the interior-point solve left once it ended or gave up.
    dual: Option<hsd::Dual>,
    spent: u64,
    // Work a stage may take past the horizon.
    overrun: u64,
    strikes: u32,
    // Where the idle workers of an epoch wait, and how many workers the factorizations are
    // divided for.
    board: Arc<board::Board>,
    workers: exec::WorkerCount,
}

impl Arm {
    /// Starts from an allocated `stepper` whose steps are expected to take `step` sub-ticks.
    /// `settings` configure the session that certifies the vertex.
    pub(crate) fn new(
        stepper: Box<stepper::Stepper>,
        step: u64,
        (model, settings): (Arc<model::Model>, policy::SimplexPolicy),
    ) -> Arm {
        Arm {
            stage: Stage::Interior(stepper),
            model,
            settings,
            dual: None,
            spent: 0,
            overrun: step.saturating_mul(OVERRUN),
            strikes: 0,
            board: Arc::default(),
            workers: exec::WorkerCount::ONE,
        }
    }

    /// Divides the factorizations for up to `workers` workers, this one and those waiting at the
    /// [`board`](Arm::board). Nothing but the time they take depends on it.
    pub(crate) fn staff(
        &mut self,
        workers: exec::WorkerCount,
    ) -> Result<(), session::InvariantError> {
        if workers == self.workers {
            return Ok(());
        }
        if let Stage::Interior(stepper) = &mut self.stage {
            stepper.set_hands(&board::Hands::Waiting(Arc::clone(&self.board), workers))?;
        }
        self.workers = workers;
        Ok(())
    }

    /// Whether workers waiting at the [`board`](Arm::board) shorten what the arm works on next.
    pub(crate) fn shares(&self) -> bool {
        matches!(&self.stage, Stage::Interior(stepper) if stepper.shares())
    }

    pub(crate) fn board(&self) -> &Arc<board::Board> {
        &self.board
    }

    /// Sub-ticks the arm has worked.
    pub(crate) fn spent(&self) -> u64 {
        self.spent
    }

    /// The last nearly feasible iterate, until a basis has been recovered from the solve.
    pub(crate) fn best_interior_primal(&self) -> Option<&[f64]> {
        match &self.stage {
            Stage::Interior(stepper) => stepper.best_interior_primal(),
            Stage::Landing(point) => Some(&point.primal),
            Stage::Polish(_) | Stage::Settled(_) | Stage::Retired => None,
        }
    }

    /// The multipliers with the best bound the interior-point solve has met.
    pub(crate) fn best_dual(&self) -> Option<&hsd::Dual> {
        match &self.stage {
            Stage::Interior(stepper) => stepper.best_dual(),
            _ => self.dual.as_ref(),
        }
    }

    /// The session standing at the certified vertex, if the arm has settled. The arm is retired
    /// by it.
    pub(crate) fn take(&mut self) -> Option<Box<session::Session>> {
        match std::mem::replace(&mut self.stage, Stage::Retired) {
            Stage::Settled(session) => Some(session),
            stage => {
                self.stage = stage;
                None
            }
        }
    }

    pub(crate) fn settled(&self) -> bool {
        matches!(self.stage, Stage::Settled(_))
    }

    /// Whether the arm gave up; the other arm decides the solve.
    pub(crate) fn retired(&self) -> bool {
        matches!(self.stage, Stage::Retired)
    }

    /// Works until its own count reaches `horizon` or it ends, and never beyond `ceiling` further
    /// sub-ticks. What it began before the horizon it finishes past it.
    pub(crate) fn advance(
        &mut self,
        horizon: u64,
        ceiling: u64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<(), barrier::Error> {
        let mut outer = clock.push_stop_frame_sub_ticks(ceiling);
        while self.spent < horizon
            && !self.settled()
            && !self.retired()
            && !outer.is_expired()
            && !clock::CancelToken::any_cancelled(cancel)
        {
            let past = match self.stage {
                // A recovery is given as much work again as the steps before it.
                Stage::Landing(_) => self.overrun.max(self.spent),
                _ => self.overrun,
            };
            let grant = (horizon - self.spent).saturating_add(past);
            let mut frame = outer.push_stop_frame_sub_ticks(grant);
            let stage = std::mem::replace(&mut self.stage, Stage::Retired);
            let (stage, progressed) =
                self.work(stage, horizon - self.spent, cancel, frame.clock_mut())?;
            self.spent = self.spent.saturating_add(frame.finish());
            self.stage = stage;
            let cut = outer.is_expired() || clock::CancelToken::any_cancelled(cancel);
            if progressed {
                self.strikes = 0;
            } else if !cut {
                self.strikes += 1;
                if self.strikes >= STRIKES {
                    if let Stage::Interior(stepper) = &self.stage {
                        self.dual = stepper.best_dual().cloned();
                    }
                    self.stage = Stage::Retired;
                }
            }
        }
        Ok(())
    }

    // Advances one stage by about `share` sub-ticks; `false` if the frame ran out before anything
    // lasting came of it.
    fn work(
        &mut self,
        stage: Stage,
        share: u64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<(Stage, bool), barrier::Error> {
        let until = clock.spent_sub_ticks().saturating_add(share);
        match stage {
            Stage::Interior(mut stepper) => {
                let mut moved = false;
                while clock.spent_sub_ticks() < until {
                    let outcome = match stepper.step(cancel, clock)? {
                        stepper::Progress::Moved => {
                            moved = true;
                            continue;
                        }
                        stepper::Progress::Expired
                        | stepper::Progress::Ended(barrier::BarrierOutcome::Cancelled(_)) => {
                            return Ok((Stage::Interior(stepper), moved));
                        }
                        stepper::Progress::Ended(outcome) => outcome,
                    };
                    self.dual = stepper.best_dual().cloned();
                    let stage = match outcome {
                        barrier::BarrierOutcome::Optimal(point) => Stage::Landing(Box::new(point)),
                        _ => Stage::Retired,
                    };
                    return Ok((stage, true));
                }
                Ok((Stage::Interior(stepper), true))
            }
            Stage::Landing(point) => {
                let mut own = session::Session::new(Arc::clone(&self.model), self.settings);
                clock.record(
                    clock::CounterFamily::Scan,
                    self.model.pass().count().saturating_mul(2),
                );
                let mut stats = barrier::RecoveryStats::default();
                let landing = basis_recovery::land(&own, &point, cancel, clock, &mut stats)?;
                let Some(landing) = landing else {
                    return Ok((Stage::Landing(point), false));
                };
                own.load(&landing.basis)?;
                own.set_method(landing.method)?;
                let polish = Polish {
                    session: own,
                    landing: (landing.method == policy::Method::Dual).then_some(landing.basis),
                };
                Ok((Stage::Polish(Box::new(polish)), true))
            }
            Stage::Polish(polish) => polish.advance(cancel, clock),
            Stage::Settled(_) | Stage::Retired => Ok((stage, true)),
        }
    }
}

impl Polish {
    // Solves until the frame runs out or the solve ends; `false` if it ran out before a pivot.
    fn advance(
        mut self: Box<Self>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<(Stage, bool), barrier::Error> {
        let before = self.session.counters().pivots;
        let request = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(u32::MAX)),
            cutoff: None,
            bound: solve::Bound::SteeringOnly,
        };
        let cause = match self.session.solve_with_clock(request, cancel, clock)? {
            solve::Outcome::Optimal(view) => match view.vertex_confirmation() {
                solve::solution::VertexConfirmation::Confirmed => {
                    return Ok((Stage::Settled(Box::new(self.session)), true));
                }
                solve::solution::VertexConfirmation::Doubted => {
                    return self.retry_primal();
                }
                // An optimum on a stand-in for an open side is not a vertex yet.
                solve::solution::VertexConfirmation::SteeredSurrogate => {
                    return Ok((Stage::Retired, true));
                }
            },
            solve::Outcome::Unsolved(solve::Unsolved { cause, .. }) => cause,
            _ => return Ok((Stage::Retired, true)),
        };
        match cause {
            solve::Cause::Budget | solve::Cause::Cancelled => {
                let progressed = self.session.counters().pivots > before;
                Ok((Stage::Polish(self), progressed))
            }
            solve::Cause::Numerical(_) => self.retry_primal(),
        }
    }

    // Restarts once from the landing basis with primal simplex when dual polish fails or doubts.
    fn retry_primal(mut self: Box<Self>) -> Result<(Stage, bool), barrier::Error> {
        let Some(landing) = self.landing.take() else {
            return Ok((Stage::Retired, true));
        };
        self.session.load(&landing)?;
        self.session.set_method(policy::Method::Primal)?;
        Ok((Stage::Polish(self), true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::barrier::fixture;

    // The token is set once the arm is at work, where `advance` no longer looks at it.
    #[test]
    fn a_step_cancelled_on_the_way_can_be_taken_again() {
        let program = fixture::Planted {
            rows: 60,
            columns: 120,
            dense: 0,
            seed: 1,
        }
        .banded(6);
        let model = Arc::new(program.model);
        let mut clock = fixture::clock();
        let barrier = barrier::BarrierPolicy::default();
        let plan = stepper::Plan::pose(&model, program.objective, &barrier, &mut clock).unwrap();
        let stepper::Analysis::Counted(analysed) = plan.analyse(u64::MAX, &mut clock).unwrap()
        else {
            panic!("no frame is active");
        };
        let step = analysed.step_sub_ticks(clock.weights());
        let stepper::Allocation::Ready(stepper) = analysed.stepper(&mut clock).unwrap() else {
            panic!("no frame is active");
        };
        let settings = policy::SimplexPolicy::default();
        let mut arm = Arm::new(stepper, step, (model, settings));
        let cancel = clock::CancelToken::new();
        cancel.cancel();

        let stage = std::mem::replace(&mut arm.stage, Stage::Retired);
        let (stage, progressed) = arm.work(stage, step, Some(&cancel), &mut clock).unwrap();
        assert!(matches!(stage, Stage::Interior(_)));
        assert!(!progressed);

        arm.stage = stage;
        arm.advance(u64::MAX, u64::MAX, None, &mut clock).unwrap();
        assert!(arm.take().unwrap().is_optimal());
    }

    #[test]
    fn retry_primal_uses_landing_once_then_retires() {
        let program = fixture::Planted {
            rows: 12,
            columns: 24,
            dense: 0,
            seed: 2,
        }
        .program();
        let model = Arc::new(program.model);
        let mut session = session::Session::new(model, policy::SimplexPolicy::default());
        session.set_method(policy::Method::Dual).unwrap();
        let snapshot = session.basis(snapshot::Weights::Drop);
        let polish = Box::new(Polish {
            session,
            landing: Some(snapshot),
        });

        let (stage, progressed) = polish.retry_primal().unwrap();
        assert!(progressed);
        let Stage::Polish(next) = stage else {
            panic!("expected primal retry stage");
        };
        assert!(next.landing.is_none());

        let (stage, progressed) = next.retry_primal().unwrap();
        assert!(progressed);
        assert!(matches!(stage, Stage::Retired));
    }
}
