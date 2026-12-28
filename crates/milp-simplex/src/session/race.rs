//! Race between the simplex engine of a cold solve and a barrier solve carried to a vertex.
//!
//! The simplex works alone until it has spent enough to pay for analysing the normal equations,
//! and on until it has spent what the analysis expects of the barrier. Then the barrier starts,
//! catches up, and both arms advance to a shared horizon, one epoch at a time, each on a clock of
//! its own. If the price of its pivots says that the simplex has much more than that ahead of it,
//! the barrier starts at once and gets as far ahead as it may take. While the barrier catches up or
//! gets ahead, the simplex goes on at a fraction of its pace.
//! The first arm to finish by the horizon wins, ties going to the simplex; a finish beyond the
//! horizon waits until the horizon passes it, so the winner does not depend on the order or the
//! threads the arms ran on.
//!
//! Nothing here reads what the caller has left to spend: a stop ends the race where it stands,
//! and the next solve goes on from there while the session is unchanged. Whichever arm wins, the
//! session itself certifies the outcome, and a race stopped before that answers with the better
//! of the exact bounds of both arms.
//!
//! # References
//!
//! - Robert E. Bixby (2002). Solving real-world linear programs: A decade and more of progress. Operations Research 50(1):3-15.

mod dual;
mod epoch;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use milp_core::{clock, exec};

use crate::barrier::{self, arm, stepper};
use crate::model::objective;
use crate::session::{self, driver};
use crate::{basis as shared_basis, policy, solve};

const SITE: &&str = &"session::race";
// Work units the simplex works alone at most: passes over a large matrix would otherwise put off a
// barrier that is far ahead by then.
const SOLO_MOST: u32 = 5_000_000;

/// One of the two arms of a race, in the order that breaks ties.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Arm {
    /// The simplex engine the session selected.
    Simplex,
    /// The interior-point method, its basis recovery and its simplex polish.
    Barrier,
}

/// Deterministic account of the last cold solve that reached the analysis for a race.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    /// Multiply-adds of one factorization of the normal equations, or `None` if counting them
    /// took more than its share or stopped at more than the simplex work could justify.
    pub factor_operations: Option<u64>,
    /// Sub-ticks the simplex arm had worked, the solo part included.
    pub simplex_sub_ticks: u64,
    /// Sub-ticks the barrier arm had worked; zero if it never started.
    pub barrier_sub_ticks: u64,
    /// The arm that won and its own count at the finish, or `None` if the simplex settled the
    /// solve without a race.
    pub finish: Option<(Arm, u64)>,
}

/// How a session runs races, the race it paused and the account of the last one.
#[derive(Debug)]
pub(super) struct Lanes {
    execution: exec::Execution,
    paused: Option<Box<Race>>,
    report: Option<Report>,
    // Whether the barrier reached where the last solve ended.
    landed: bool,
}

impl Default for Lanes {
    fn default() -> Lanes {
        Lanes {
            execution: exec::Execution::Inline,
            paused: None,
            report: None,
            landed: false,
        }
    }
}

impl Lanes {
    /// Whether the last solve ended at a vertex of the barrier's.
    pub(super) fn landed(&self) -> bool {
        self.landed
    }

    pub(super) fn set_landed(&mut self, landed: bool) {
        self.landed = landed;
    }

    /// Where the engines of a session whose own mark is `marked` go on from: a paused race keeps
    /// the session `Continuing` even if its simplex arm has ended or never started.
    pub(super) fn continuation(&self, marked: driver::Continuation) -> driver::Continuation {
        match (&self.paused, marked) {
            (Some(race), driver::Continuation::Continuing) => race.simplex,
            _ => marked,
        }
    }
}

impl session::Session {
    /// Sets how the arms of a race run: with two or more workers side by side, otherwise in turn.
    /// Workers with no arm to run share the factorizations of the barrier where that shortens them.
    /// Outcomes, work counts and bases are the same either way.
    ///
    /// A pool must not be the one this session's caller is running an epoch on.
    pub fn set_execution(&mut self, execution: exec::Execution) {
        self.lanes.execution = execution;
    }

    /// The account of the last cold solve that considered a race, if any did.
    pub fn race_report(&self) -> Option<Report> {
        self.lanes.report
    }

    /// Whether the last solve paused a race that the next solve can resume.
    pub fn has_paused_race(&self) -> bool {
        self.history.continuation == driver::Continuation::Continuing && self.lanes.paused.is_some()
    }

    /// The last nearly feasible point of the barrier in a race the last solve paused, one value
    /// per column, or `None` if there is none or its basis has been recovered since.
    ///
    /// It is no vertex and proves nothing: it only steers a search for feasible points.
    pub fn best_interior_primal(&self) -> Option<&[f64]> {
        if self.history.continuation != driver::Continuation::Continuing {
            return None;
        }
        match &self.lanes.paused.as_ref()?.stage {
            Stage::Racing(heat) => heat.best_interior_primal(),
            Stage::Solo { .. } | Stage::Priced { .. } => None,
        }
    }
}

// What a race does next.
#[derive(Debug)]
enum Stage {
    // The simplex works alone up to this count, when a posed plan is analysed again.
    Solo {
        until: u64,
        plan: Option<Box<stepper::Plan>>,
    },
    // The barrier is priced and starts once the simplex has worked this much, to be that far ahead
    // before the simplex keeps up with it.
    Priced {
        analysed: Box<stepper::Analysed>,
        until: u64,
        lead: u64,
    },
    Racing(Box<epoch::Heat>),
}

impl Stage {
    // Stands in for a stage that is being worked on.
    const DONE: Stage = Stage::Solo {
        until: 0,
        plan: None,
    };
}

// Where a race hands back to its caller.
enum Verdict {
    // The session stands at this end of its own solve.
    Settled(driver::Ended),
    // The barrier won, and this session stands at its vertex.
    Vertex(Box<session::Session>),
    // The caller's limit came first.
    Paused,
    // The simplex goes on without a race.
    Alone,
}

/// A race in progress, or what may become one.
#[derive(Debug)]
pub(super) struct Race {
    stage: Stage,
    budget: policy::RaceBudget,
    // Pivots the session had made before the race.
    pivots: u64,
    // Sub-ticks spent posing and analysing the normal equations.
    analysis: u64,
    // Where the simplex arm goes on from after a pause.
    simplex: driver::Continuation,
    // The best bound of the barrier so far.
    proved: Option<dual::Proved>,
    report: Report,
}

impl Race {
    /// The race the last solve paused, or a new one if `session` stands at a cold start and may
    /// race.
    pub(super) fn enter(
        session: &mut session::Session,
        request: &solve::Request,
    ) -> Option<Box<Race>> {
        let marked = session.history.continuation;
        let own = session.lanes.continuation(marked);
        let paused = session.lanes.paused.take();
        session.lanes.landed = false;
        if marked == driver::Continuation::Continuing {
            session.history.continuation = own;
            // What the simplex arm stopped at a cutoff with proves nothing about a looser one.
            return paused.filter(|race| match &race.stage {
                Stage::Racing(heat) => heat.stands(request.cutoff),
                Stage::Solo { .. } | Stage::Priced { .. } => true,
            });
        }
        let policy::RacePolicy::Auto(budget) = session.spec.settings.race else {
            return None;
        };
        // The barrier reads the model, so the session must not have moved away from it.
        let cold = session.stats.counters.solves == 0
            && !session.history.warm_loaded
            && session.history.trail.is_empty()
            && session.spec.settings.dispatch.method == policy::Method::Auto
            && session.model().rows() > 0
            && as_built(session);

        cold.then(|| {
            Box::new(Race {
                stage: Stage::Solo {
                    until: solo_sub_ticks(session.model().pass().count(), &budget),
                    plan: None,
                },
                budget,
                pivots: session.stats.counters.pivots,
                analysis: 0,
                simplex: driver::Continuation::Fresh,
                proved: None,
                report: Report {
                    factor_operations: None,
                    simplex_sub_ticks: 0,
                    barrier_sub_ticks: 0,
                    finish: None,
                },
            })
        })
    }

    /// Runs the race to an outcome of `session` or to the caller's limit.
    pub(super) fn drive<'s>(
        mut self: Box<Self>,
        session: &'s mut session::Session,
        request: solve::Request,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<solve::Outcome<'s>, solve::Error> {
        let mut frame = clock.push_frame(request.budget.work);
        let before = session.stats.counters.pivots;
        let verdict = self.run(session, request, cancel, &mut frame)?;
        session.lanes.report = Some(self.report);
        let rest = left(session, request, before);

        let ended = match verdict {
            Verdict::Settled(ended) => {
                // A pause may have held back an optimum the horizon had not passed.
                if matches!(ended, driver::Ended::Optimal) {
                    session.conclude(shared_basis::Optimum::Factored);
                }
                ended
            }
            Verdict::Alone => {
                if !clock::CancelToken::any_cancelled(cancel) {
                    self.vouch(session, frame.clock_mut())?;
                }
                return driver::SolveDriver::drive(session, rest, cancel, frame.clock_mut());
            }
            Verdict::Vertex(settled) => {
                adopt(session, *settled);
                driver::Ended::Optimal
            }
            Verdict::Paused => {
                self.vouch(session, frame.clock_mut())?;
                self.simplex = std::mem::replace(
                    &mut session.history.continuation,
                    driver::Continuation::Continuing,
                );
                session.lanes.paused = Some(self);
                // A finish the horizon has not passed is not one yet.
                if session.history.optimum == shared_basis::Optimum::Factored {
                    session.conclude(shared_basis::Optimum::Stopped);
                }
                driver::Ended::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    bound: None,
                })
            }
        };

        Ok(match ended {
            driver::Ended::Optimal => solve::Outcome::Optimal(solve::solution::View::new(session)),
            driver::Ended::Infeasible(ray) => solve::Outcome::Infeasible(ray),
            driver::Ended::Cutoff(bound) => solve::Outcome::Cutoff(bound),
            driver::Ended::Unsolved(unsolved) => {
                let clock = frame.clock_mut();
                let bound = match request.bound {
                    solve::Bound::Each => session.bound_with_clock(clock)?,
                    solve::Bound::Direct => session.bound_direct_with_clock(clock)?,
                    solve::Bound::Asked | solve::Bound::SteeringOnly => None,
                };
                solve::Outcome::Unsolved(solve::Unsolved { bound, ..unsolved })
            }
            driver::Ended::StartBudget => return Err(invariant().into()),
        })
    }

    fn run(
        &mut self,
        session: &mut session::Session,
        request: solve::Request,
        cancel: Option<&clock::CancelToken>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<Verdict, solve::Error> {
        let before = session.stats.counters.pivots;
        loop {
            if clock::CancelToken::any_cancelled(cancel) {
                return Ok(Verdict::Alone);
            }
            if frame.is_expired() {
                return Ok(Verdict::Paused);
            }
            let rest = left(session, request, before);
            // Every return but `Paused` ends the race, and those that pause put the stage back.
            self.stage = match std::mem::replace(&mut self.stage, Stage::DONE) {
                stage @ (Stage::Solo { until, .. } | Stage::Priced { until, .. })
                    if self.report.simplex_sub_ticks < until =>
                {
                    let stop = until - self.report.simplex_sub_ticks;
                    let slice = epoch::simplex(session, rest, stop, cancel, frame.clock_mut())?;
                    self.report.simplex_sub_ticks =
                        self.report.simplex_sub_ticks.saturating_add(slice.elapsed);
                    match slice.end {
                        epoch::End::Settled(ended) => return Ok(Verdict::Settled(ended)),
                        epoch::End::Limited => {
                            self.stage = stage;
                            return Ok(Verdict::Paused);
                        }
                        // A start that did not fit would only be repeated by another slice.
                        epoch::End::Paused
                            if session.history.continuation == driver::Continuation::Fresh =>
                        {
                            return Ok(Verdict::Alone);
                        }
                        epoch::End::Paused => stage,
                    }
                }
                Stage::Solo { until, plan } => self.price(session, until, plan, frame)?,
                Stage::Priced { analysed, lead, .. } => {
                    self.start(session, *analysed, lead, frame)?
                }
                Stage::Racing(heat) => {
                    let (before, _) = heat.spent();
                    let (heat, standing) = heat.advance(session, rest, cancel, frame)?;
                    let (simplex, barrier) = heat.spent();
                    self.report.simplex_sub_ticks = self
                        .report
                        .simplex_sub_ticks
                        .saturating_add(simplex.saturating_sub(before));
                    self.report.barrier_sub_ticks = barrier;
                    let heat = Stage::Racing(Box::new(heat));
                    match standing {
                        epoch::Standing::Open => heat,
                        // Not the caller's limit, so the next round ends the race.
                        epoch::Standing::Paused if clock::CancelToken::any_cancelled(cancel) => {
                            heat
                        }
                        epoch::Standing::Paused => {
                            self.stage = heat;
                            return Ok(Verdict::Paused);
                        }
                        epoch::Standing::Alone => {
                            self.stage = heat;
                            return Ok(Verdict::Alone);
                        }
                        epoch::Standing::Simplex(ended, at) => {
                            if matches!(ended, driver::Ended::Cutoff(_))
                                && let Some(cutoff) = rest.cutoff
                            {
                                session.proofs.proof.retarget_cutoff(cutoff);
                            }
                            self.report.finish = Some((Arm::Simplex, at));
                            return Ok(Verdict::Settled(ended));
                        }
                        epoch::Standing::Barrier(settled, at) => {
                            self.report.finish = Some((Arm::Barrier, at));
                            return Ok(Verdict::Vertex(settled));
                        }
                    }
                }
            };
        }
    }

    // Has the session answer for the best multipliers of the barrier too. A caller that wants no
    // bound of this solve may still ask the session for one.
    fn vouch(
        &mut self,
        session: &mut session::Session,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let Stage::Racing(heat) = &self.stage else {
            return Ok(());
        };
        let Some(best) = heat.best_dual() else {
            return Ok(());
        };
        let proved = match self.proved {
            Some(proved) if proved.covers(best) => proved,
            _ => dual::Proved::of(best, session, clock)?,
        };
        proved.hold(session);
        self.proved = Some(proved);
        Ok(())
    }

    // Allocates the factor and sets both arms off. If the caller's stop comes first, the simplex
    // works off what the attempt cost before the next one, so that stops too tight for it cannot
    // hold up the solve.
    fn start(
        &self,
        session: &session::Session,
        analysed: stepper::Analysed,
        lead: u64,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<Stage, solve::Error> {
        let clock = frame.clock_mut();
        let before = clock.spent_sub_ticks();
        let step = analysed.step_sub_ticks(clock.weights());
        let stepper = match analysed.stepper(clock)? {
            stepper::Allocation::Ready(stepper) => stepper,
            stepper::Allocation::Expired(analysed) => {
                let lost = clock.spent_sub_ticks().saturating_sub(before);
                return Ok(Stage::Priced {
                    analysed,
                    until: self.report.simplex_sub_ticks.saturating_add(lost),
                    lead,
                });
            }
        };
        let model = Arc::clone(&session.spec.problem.model);
        let barrier = arm::Arm::new(stepper, step, (model, session.spec.settings));
        let expected = step.saturating_mul(u64::from(self.budget.steps));
        let quantum = expected / u64::from(self.budget.epochs.max(1));
        let course = epoch::Course::new(self.report.simplex_sub_ticks, lead);

        Ok(Stage::Racing(Box::new(epoch::Heat::new(
            course,
            barrier,
            quantum.max(1),
        ))))
    }

    // What a start before its time is worth if the pivots of the simplex go on costing what they
    // have.
    fn forecast(&self, session: &session::Session, early: policy::EarlyStart) -> Grant {
        let model = session.model();
        let made = session.stats.counters.pivots.saturating_sub(self.pivots);
        if made < u64::from(early.sample) {
            return Grant::NONE;
        }
        let expected =
            u64::from(model.rows().min(model.columns())).saturating_mul(u64::from(early.pivots));
        let spent = self.report.simplex_sub_ticks;
        let whole = spent
            .checked_div(made)
            .map_or(0, |each| each.saturating_mul(expected));
        let full = f64::from(model.columns().max(1)) * f64::from(early.column_nonzeros.max(1));
        let trust = (model.nonzeros() as f64 / full).min(1.0);
        let whole = (trust * trust * whole as f64) as u64;

        Grant {
            step: whole.saturating_sub(spent) / u64::from(early.steps.max(1)),
            analysis: (early.analysis_share * whole as f64) as u64,
        }
    }

    // Prices a barrier solve within what the analysis may still take, or lets the simplex double
    // its work first and goes on from there. The analysis also waits as soon as the barrier could
    // neither start on the forecast nor before the simplex has doubled its work, which passes over
    // the matrix may tell before anything is posed. The caller's stop leaves `until` as it is, but
    // what an analysis it cut short took still counts toward the share.
    fn price(
        &mut self,
        session: &session::Session,
        until: u64,
        mut plan: Option<Box<stepper::Plan>>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<Stage, solve::Error> {
        let doubled = until.saturating_mul(2).max(1);
        let weights = frame.clock_mut().weights();
        let passes = stepper::passes_sub_ticks(session.model(), weights);
        let due = Grant {
            step: doubled / u64::from(self.budget.steps.max(1)),
            analysis: (self.budget.analysis_share * self.report.simplex_sub_ticks as f64) as u64,
        };
        let early = self.budget.early.map(|early| self.forecast(session, early));
        for grant in [Some(due), early].into_iter().flatten() {
            let allowance = grant.analysis.saturating_sub(self.analysis);
            if allowance == 0 || passes > grant.step {
                continue;
            }
            if frame.is_expired() {
                return Ok(Stage::Solo { until, plan });
            }
            let mut inner = frame.push_stop_frame_sub_ticks(allowance);
            let analysis = analyse(session, plan.take(), grant.step, inner.clock_mut())?;
            let spent = inner.finish();
            self.analysis = self.analysis.saturating_add(spent);

            match analysis {
                stepper::Analysis::Counted(analysed) => {
                    self.report.factor_operations = Some(analysed.factor_operations());
                    let step = analysed.step_sub_ticks(weights);
                    let due = step.saturating_mul(u64::from(self.budget.steps));
                    // Once the simplex has worked as long as the barrier may take, it owes no lead.
                    let leads = early.is_some_and(|early| step <= early.step)
                        && self.report.simplex_sub_ticks < due;

                    return Ok(Stage::Priced {
                        analysed: Box::new(analysed),
                        until: if leads { until } else { due },
                        lead: if leads {
                            due.saturating_sub(self.report.simplex_sub_ticks)
                        } else {
                            0
                        },
                    });
                }
                stepper::Analysis::Expired(rest) => {
                    plan = Some(Box::new(rest));
                    if spent < allowance {
                        return Ok(Stage::Solo { until, plan });
                    }
                }
                stepper::Analysis::Heavy(rest) => plan = Some(Box::new(rest)),
            }
        }

        Ok(Stage::Solo {
            until: doubled,
            plan,
        })
    }
}

// How long the simplex works alone on a model of `pass` scanned entries before anything is analysed.
fn solo_sub_ticks(pass: u64, budget: &policy::RaceBudget) -> u64 {
    let scan = clock::FamilyWeights::default().charge_for(clock::CounterFamily::Engine, pass);
    let base = clock::DetClock::work_units_to_sub_ticks(u64::from(budget.solo_work));
    let most = clock::DetClock::work_units_to_sub_ticks(u64::from(SOLO_MOST)).max(base);

    scan.saturating_mul(u64::from(budget.solo_passes))
        .saturating_add(base)
        .min(most)
}

// What justifies a start of the barrier: the sub-ticks one of its steps may take, and those that
// finding out may take in all.
#[derive(Clone, Copy, Debug)]
struct Grant {
    step: u64,
    analysis: u64,
}

impl Grant {
    const NONE: Grant = Grant {
        step: 0,
        analysis: 0,
    };
}

// Goes on with the analysis of `plan`, or poses the model first.
fn analyse(
    session: &session::Session,
    plan: Option<Box<stepper::Plan>>,
    most: u64,
    clock: &mut clock::DetClock,
) -> Result<stepper::Analysis, solve::Error> {
    let plan = match plan {
        Some(plan) => *plan,
        None => {
            let policy = barrier::BarrierPolicy::default();
            stepper::Plan::pose(session.model(), session.active_objective(), &policy, clock)
                .map_err(broken)?
        }
    };

    Ok(plan.analyse(most, clock)?)
}

// Whether `session` solves its model as built, which is all the barrier reads. The trail does not
// tell: deactivated rows are not on it, and a rebuilt session starts a new one.
fn as_built(session: &session::Session) -> bool {
    let (model, state) = (session.model(), session.state());

    !state.rows().any()
        && state.costs().objective() == objective::Id::new(0)
        && state
            .domain()
            .boxes()
            .iter()
            .all(|(var, &bounds)| model.bounds(var) == Some(bounds))
}

// Moves `session` to where `settled` solved the same model to a certified optimum. The caller's
// marks, row versions, settings and counts stay its own.
fn adopt(session: &mut session::Session, settled: session::Session) {
    session.tally();
    session.stats.counters.absorb(settled.stats.counters);
    session.preserve_trace_path(|session| {
        session.stats.diagnostics.absorb(&settled.stats.diagnostics);
    });
    session.body = settled.body;
    session.last_engine = settled.last_engine;
    session.proofs.proof = settled.proofs.proof;
    // What it was proved against is numbered by the other session.
    session.proofs.proof.unbind();
    session.history.hot.forget();
    session.history.continuation = driver::Continuation::Fresh;
    session.conclude(settled.history.optimum);
    session.lanes.landed = true;
}

// `request` with the pivots the session has made since `before` taken off, and no bound until the
// race hands back.
fn left(session: &session::Session, request: solve::Request, before: u64) -> solve::Request {
    let made = session.stats.counters.pivots.saturating_sub(before);
    let made = u32::try_from(made).unwrap_or(u32::MAX);
    let pivots = solve::Pivots::new(request.budget.pivots.get().saturating_sub(made));

    solve::Request {
        budget: solve::Budget {
            pivots,
            ..request.budget
        },
        ..request
    }
}

fn invariant() -> session::InvariantError {
    session::InvariantError { at: SITE }
}

// The arms work on the session's own model, so only an invariant can fail in them.
fn broken(error: barrier::Error) -> solve::Error {
    match error {
        barrier::Error::Invariant(error) => error.into(),
        barrier::Error::Simplex(error) => error,
        barrier::Error::UnknownObjective(_)
        | barrier::Error::ForeignPoint
        | barrier::Error::Basis(_) => invariant().into(),
    }
}
