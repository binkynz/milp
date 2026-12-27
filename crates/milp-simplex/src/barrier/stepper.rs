//! An interior-point solve in resumable stages: pose, analyse, then one step at a time.
//!
//! Each stage prices the next before anything of its size exists, so a caller can stop, compare
//! or decline between them.

use milp_core::clock;

use super::{board, form, hsd, kernel, kkt, problem};
use crate::model::{self, objective};
use crate::{barrier, session};

/// Upper bound on the sub-ticks one step for `model` takes on passes over the matrix alone,
/// exact when posing keeps every column and row.
pub(crate) fn passes_sub_ticks(model: &model::Model, weights: clock::FamilyWeights) -> u64 {
    let count = kkt::passes(model.nonzeros());

    weights.charge_for(clock::CounterFamily::Factorisation, count)
}

/// A model posed for the normal equations.
#[derive(Clone, Debug)]
pub(crate) struct Plan {
    problem: problem::Problem,
    form: form::Form,
    pose: barrier::Pose,
    draft: kkt::Draft,
    policy: barrier::BarrierPolicy,
}

impl Plan {
    pub(crate) fn pose(
        model: &model::Model,
        objective: objective::Id,
        policy: &barrier::BarrierPolicy,
        clock: &mut clock::DetClock,
    ) -> Result<Plan, barrier::Error> {
        let problem = problem::Problem::read(model, objective)
            .ok_or(barrier::Error::UnknownObjective(objective))?;
        let pose = match policy.orientation {
            barrier::Orientation::Shorter => form::shorter(&problem),
            barrier::Orientation::Fixed(pose) => pose,
        };
        let form = form::Form::new(&problem, pose)?;
        kernel::Step::Setup.charge(clock, kernel::ops(32 * form.by_column.nonzeros()));
        let draft = match policy.dense_columns {
            barrier::DenseColumns::Split => kkt::Draft::default(),
            barrier::DenseColumns::Keep => kkt::Draft::keeping(vec![true; form.cost.len()]),
        };

        Ok(Plan {
            problem,
            form,
            pose,
            draft,
            policy: *policy,
        })
    }

    /// Figures of a solve that has not started.
    pub(super) fn stats(&self) -> barrier::BarrierStats {
        barrier::BarrierStats {
            iterations: 0,
            pose: self.pose,
            equations: self.form.equations(),
            factor_entries: 0,
            factor_operations: 0,
            dense_columns: 0,
            dependent_rows: 0,
        }
    }

    /// Orders and counts the normal equations. Gives the plan back to go on from later if the
    /// clock frame expires, or as soon as one step is known to take more than `most` sub-ticks.
    pub(crate) fn analyse(
        mut self,
        most: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Analysis, session::InvariantError> {
        let rate = clock
            .weights()
            .charge_for(clock::CounterFamily::Factorisation, 1);
        let most = most / rate.max(1);

        Ok(match self.draft.advance(&self.form, most, clock)? {
            kkt::Drafted::Counted(analysis) => Analysis::Counted(Analysed {
                problem: self.problem,
                form: self.form,
                analysis: *analysis,
                policy: self.policy,
            }),
            kkt::Drafted::Expired => Analysis::Expired(self),
            kkt::Drafted::Heavy => Analysis::Heavy(self),
        })
    }
}

/// How [`Plan::analyse`] went.
pub(crate) enum Analysis {
    Counted(Analysed),
    Expired(Plan),
    Heavy(Plan),
}

/// A [`Plan`] whose factor has been counted but not allocated.
#[derive(Clone, Debug)]
pub(crate) struct Analysed {
    problem: problem::Problem,
    form: form::Form,
    analysis: kkt::Analysis,
    policy: barrier::BarrierPolicy,
}

impl Analysed {
    /// Multiply-adds of one numeric factorization.
    pub(crate) fn factor_operations(&self) -> u64 {
        self.analysis.operations()
    }

    /// Estimated sub-ticks of one step.
    pub(crate) fn step_sub_ticks(&self, weights: clock::FamilyWeights) -> u64 {
        let count = self.analysis.step(&self.form);

        weights.charge_for(clock::CounterFamily::Factorisation, count)
    }

    /// Allocates the factor, or gives the analysis back if the clock frame expires first.
    pub(crate) fn stepper(
        self,
        clock: &mut clock::DetClock,
    ) -> Result<Allocation, session::InvariantError> {
        let Some(solver) = self.analysis.solver(&self.form, clock)? else {
            return Ok(Allocation::Expired(Box::new(self)));
        };

        Ok(Allocation::Ready(Box::new(Stepper {
            trajectory: hsd::Trajectory::start(&self.form)?,
            problem: self.problem,
            form: self.form,
            solver,
            policy: self.policy,
        })))
    }
}

/// How [`Analysed::stepper`] went.
pub(crate) enum Allocation {
    Ready(Box<Stepper>),
    Expired(Box<Analysed>),
}

/// How one [`Stepper::step`] went.
pub(crate) enum Progress {
    Moved,
    /// The clock frame ran out; any partly solved step is discarded with its work charged, and the
    /// same step can be taken again.
    Expired,
    /// The end of the solve, but for a cancelled one, whose step can be taken again.
    Ended(barrier::BarrierOutcome),
}

/// An interior-point solve that can stop between steps and go on later.
#[derive(Clone, Debug)]
pub(crate) struct Stepper {
    problem: problem::Problem,
    form: form::Form,
    solver: kkt::Solver,
    trajectory: hsd::Trajectory,
    policy: barrier::BarrierPolicy,
}

impl Stepper {
    /// Sets who shares the factorizations. Nothing but the time they take depends on it.
    pub(super) fn set_hands(
        &mut self,
        hands: &board::Hands,
    ) -> Result<(), session::InvariantError> {
        self.solver.set_hands(hands)
    }

    /// Whether sharing the factorizations shortens them.
    pub(super) fn shares(&self) -> bool {
        self.solver.shares()
    }

    pub(crate) fn step(
        &mut self,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Progress, session::InvariantError> {
        let limits = hsd::Limits {
            iterations: self.policy.max_iterations,
            tolerance: self.policy.tolerance,
            cancel,
        };
        let (problem, form) = (&self.problem, &self.form);
        let progress = self
            .trajectory
            .step(problem, form, &mut self.solver, limits, clock)?;

        Ok(match progress {
            hsd::Progress::Moved => Progress::Moved,
            hsd::Progress::Expired => Progress::Expired,
            hsd::Progress::Ended(finish) => Progress::Ended(self.outcome(finish, clock)?),
        })
    }

    /// The last iterate close enough to the rows to steer by, one value per column.
    pub(crate) fn best_interior_primal(&self) -> Option<&[f64]> {
        self.trajectory.steering()
    }

    /// The multipliers with the best bound met that lean on no open side.
    pub(crate) fn best_dual(&self) -> Option<&hsd::Dual> {
        self.trajectory.dual()
    }

    /// Ends the solve on the best pair met, for a caller that will not go on.
    pub(super) fn expire(
        &self,
        clock: &mut clock::DetClock,
    ) -> Result<barrier::BarrierOutcome, session::InvariantError> {
        let finish = self
            .trajectory
            .finish(hsd::End::WorkLimit, self.policy.tolerance);

        self.outcome(finish, clock)
    }

    /// `posed` with what the solve has done since.
    pub(super) fn stats(&self, posed: barrier::BarrierStats) -> barrier::BarrierStats {
        barrier::BarrierStats {
            iterations: self.trajectory.iterations(),
            factor_entries: self.solver.entries(),
            factor_operations: self.solver.operations(),
            dense_columns: self.solver.separated(&self.form),
            dependent_rows: self.solver.dependent(),
            ..posed
        }
    }

    fn outcome(
        &self,
        finish: hsd::Finish,
        clock: &mut clock::DetClock,
    ) -> Result<barrier::BarrierOutcome, session::InvariantError> {
        kernel::Step::Pass.charge(clock, kernel::ops(8 * self.form.by_column.nonzeros()));
        let (pair, earlier) = (finish.pair, &finish.earlier);
        let point = |pair| barrier::point(&self.problem, pair, earlier);

        Ok(match finish.end {
            hsd::End::Optimal => barrier::BarrierOutcome::Optimal(point(pair)?),
            hsd::End::Infeasible => barrier::BarrierOutcome::Infeasible(pair.y),
            hsd::End::Unbounded => barrier::BarrierOutcome::Unbounded(pair.x),
            hsd::End::IterationLimit => barrier::BarrierOutcome::IterationLimit(point(pair)?),
            hsd::End::WorkLimit => barrier::BarrierOutcome::WorkLimit(Some(point(pair)?)),
            hsd::End::Cancelled => barrier::BarrierOutcome::Cancelled(point(pair)?),
            hsd::End::Numerical => barrier::BarrierOutcome::Numerical(point(pair)?),
        })
    }
}
