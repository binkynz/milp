//! Turn every dual exit into an exact proof, a retry, or an unsolved stop with at most an exact bound, and continue a budget-cut solve only on an untouched engine, so float results are never reported as proven and chunked solves follow the one-call path.

use std::sync::atomic::AtomicBool;

use crate::bound::{self, certificate, proof, vertex};
use crate::dual::{
    self, {iteration, retry, unscaled},
};
use crate::{counter, solve, state};

// Whether the next solve picks up the iterations where the last one stopped. Only a solve that
// ran out of its budget leaves them to pick up, and only until a box, row, objective or basis
// changes. A continued solve renews only its pivot budget and its cutoff, and keeps everything
// else a fresh solve's prologue would reset, whatever is added to that prologue later: that is
// what makes a solve cut into chunks pivot as one solve does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Continuation {
    Fresh,
    Continuing,
}

// How a solve ended, before an optimum is given its view of the engine.
pub(super) enum Ended {
    Optimal,
    Infeasible(certificate::Farkas),
    Cutoff(bound::Safe),
    Unsolved(solve::Unsolved),
}

// One solve on the engine's parts: the dual simplex's exits, each turned into the next step
// until one ends the solve.
pub(super) struct Run<'e> {
    problem: &'e super::Problem,
    state: &'e mut state::State,
    dual: &'e mut dual::Dual,
    proof: &'e mut proof::Proof,
    counters: &'e mut counter::Counters,
    binding: certificate::Binding,
}

impl Continuation {
    pub(super) fn after(ended: &Ended) -> Continuation {
        match ended {
            Ended::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            }) => Continuation::Continuing,
            Ended::Unsolved(_) | Ended::Optimal | Ended::Infeasible(_) | Ended::Cutoff(_) => {
                Continuation::Fresh
            }
        }
    }
}

impl<'e> Run<'e> {
    pub(super) fn new(
        problem: &'e super::Problem,
        state: &'e mut state::State,
        dual: &'e mut dual::Dual,
        proof: &'e mut proof::Proof,
        counters: &'e mut counter::Counters,
        binding: certificate::Binding,
    ) -> Run<'e> {
        Run {
            problem,
            state,
            dual,
            proof,
            counters,
            binding,
        }
    }

    pub(super) fn solve(
        mut self,
        request: solve::Request,
        continuation: Continuation,
        cancel: Option<&AtomicBool>,
    ) -> Result<Ended, solve::Error> {
        let problem = self.problem;
        let (model, scaling) = (problem.model(), problem.scaling());

        self.counters.solved();
        self.proof.forget(self.counters);
        match continuation {
            Continuation::Continuing => {
                self.dual.proceed(
                    self.state,
                    self.counters,
                    request.budget.pivots,
                    request.cutoff,
                );
            }
            Continuation::Fresh => {
                let cutoff = retry::Retry::scaled_cutoff(self.state, request.cutoff);
                self.dual.begin(request.budget.pivots, cutoff);
                if self
                    .dual
                    .start(self.state, scaling, self.counters, cancel)?
                    == dual::StartOutcome::Cancelled
                {
                    self.dual.leave(self.state, self.counters, None);
                    self.proof.unbind();
                    return Ok(Ended::Unsolved(solve::Unsolved {
                        cause: solve::Cause::Cancelled,
                        bound: None,
                    }));
                }
            }
        }

        // Every return leaves the active objective at the model's exponent, before the proof
        // reads the iterate.
        let cause = loop {
            let exit = self
                .dual
                .iterate(self.state, scaling, self.counters, cancel)?;
            let step = self.step(exit, request.cutoff, cancel)?;
            let ending = match &step {
                Step::Continue => continue,
                Step::Stop(solve::Cause::Budget | solve::Cause::Cancelled) => None,
                Step::Stop(solve::Cause::Numerical(trouble)) => Some(match trouble {
                    solve::Trouble::Dual => counter::diagnostics::Ending::Exhausted,
                    solve::Trouble::Vertex => counter::diagnostics::Ending::Vertex,
                    _ => counter::diagnostics::Ending::Troubled,
                }),
                Step::Optimal => Some(counter::diagnostics::Ending::Optimal),
                Step::Infeasible(_) => Some(counter::diagnostics::Ending::Infeasible),
                Step::Cutoff(_) => Some(counter::diagnostics::Ending::Cutoff),
            };
            self.dual.leave(self.state, self.counters, ending);
            match step {
                Step::Continue => {}
                Step::Stop(cause) => break cause,
                Step::Optimal => {
                    self.proof.settle(self.counters);
                    return Ok(Ended::Optimal);
                }
                Step::Infeasible(farkas) => return Ok(Ended::Infeasible(farkas)),
                Step::Cutoff(bound) => return Ok(Ended::Cutoff(bound)),
            }
        };

        if cause == solve::Cause::Cancelled {
            self.proof.unbind();
            return Ok(Ended::Unsolved(solve::Unsolved { cause, bound: None }));
        }

        // A bound left to the caller's asking leaves no multipliers behind either, so none from an
        // earlier solve are handed out as this one's. The optimum a retry rejected may have
        // proved more than the iterate the solve stops at: the larger of the two is the bound,
        // and a held one leaves no multipliers behind, since the scratch holds the iterate's.
        let bound = match request.bound {
            solve::Bound::Each | solve::Bound::Direct => {
                let current = if request.bound == solve::Bound::Each {
                    self.proof
                        .current(model, scaling, self.state, self.binding, self.counters)?
                } else {
                    self.proof.current_direct(
                        model,
                        scaling,
                        self.state,
                        self.binding,
                        self.counters,
                    )?
                };
                let (value, held) = retry::Held::better(current, self.dual.held(self.binding));
                if held {
                    self.proof.unbind();
                }
                value.map(|value| bound::Safe::new(value, self.binding))
            }
            solve::Bound::Asked => {
                self.proof.unbind();
                None
            }
        };
        Ok(Ended::Unsolved(solve::Unsolved { cause, bound }))
    }

    // A candidate ray proves infeasibility only once certified exactly, and a cutoff only once
    // the exact bound exceeds it; the working objective only says when to look.
    fn step(
        &mut self,
        exit: iteration::Exit,
        cutoff: Option<i64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Step, solve::Error> {
        let (model, scaling) = (self.problem.model(), self.problem.scaling());

        Ok(match exit {
            // A vertex exact arithmetic places outside a box sends the solve back to pivoting
            // under the strict primal tolerance, once; then it is numerical trouble. A vertex
            // that passes has its reduced costs checked in model units: a failure the scaled
            // test could not see sends the solve on pivoting at a lower objective exponent,
            // until it passes, the allowance is spent or no exponent is left. An LP whose
            // checks pass keeps the path it always had.
            iteration::Exit::Optimal => {
                let scope = self.dual.scope();
                match self
                    .proof
                    .confirm(model, scaling, self.state, self.counters, scope)?
                {
                    vertex::Fit::Within => match self.dual.check(self.state, scaling)? {
                        unscaled::Ruling::Optimal => Step::Optimal,
                        unscaled::Ruling::Recheck => Step::Continue,
                        unscaled::Ruling::Retry(exponent) => {
                            // The first rejected optimum's bound is kept: weak duality makes it
                            // a bound whatever the retry's pivots reach.
                            if !self.dual.retrying() {
                                let value = self.proof.leaving(
                                    model,
                                    scaling,
                                    self.state,
                                    self.counters,
                                )?;
                                self.dual
                                    .hold(value.map(|value| retry::Held::new(value, self.binding)));
                            }
                            match self.dual.retry(
                                self.state,
                                scaling,
                                self.counters,
                                exponent,
                                cutoff,
                                cancel,
                            )? {
                                dual::StartOutcome::Started => Step::Continue,
                                dual::StartOutcome::Cancelled => {
                                    Step::Stop(solve::Cause::Cancelled)
                                }
                            }
                        }
                        // Stopped here rather than in the dual simplex, so distrusted here.
                        unscaled::Ruling::Exhausted => {
                            self.dual.distrust();
                            Step::Stop(solve::Cause::Numerical(solve::Trouble::Dual))
                        }
                    },
                    vertex::Fit::Outside => self
                        .dual
                        .unconfirmed(model, self.state, scaling, self.counters, cancel)?
                        .map_or(Step::Continue, Step::Stop),
                }
            }
            iteration::Exit::Budget => Step::Stop(solve::Cause::Budget),
            iteration::Exit::Cancelled => Step::Stop(solve::Cause::Cancelled),
            iteration::Exit::Trouble(trouble) => Step::Stop(solve::Cause::Numerical(trouble)),
            iteration::Exit::Cutoff => {
                let Some(cutoff) = cutoff else {
                    return Ok(Step::Continue);
                };
                match self
                    .proof
                    .current(model, scaling, self.state, self.binding, self.counters)?
                {
                    Some(value) if value.exceeds(cutoff) => {
                        Step::Cutoff(bound::Safe::new(value, self.binding))
                    }
                    _ => Step::Continue,
                }
            }
            iteration::Exit::Ray {
                position,
                direction,
            } => {
                let ray = proof::Ray {
                    rho: self.dual.rho(),
                    direction,
                    binding: self.binding,
                };
                let farkas = self
                    .proof
                    .certify(model, scaling, self.state, ray, self.counters)?;
                if let Some(farkas) = farkas {
                    return Ok(Step::Infeasible(farkas));
                }

                // A failed certificate sends the row back through the recovery ladder.
                let stop =
                    self.dual
                        .uncertified(position, self.state, scaling, self.counters, cancel)?;
                stop.map_or(Step::Continue, Step::Stop)
            }
        })
    }
}

// What the engine does after one exit of the dual simplex.
enum Step {
    Continue,
    Stop(solve::Cause),
    Optimal,
    Infeasible(certificate::Farkas),
    Cutoff(bound::Safe),
}
