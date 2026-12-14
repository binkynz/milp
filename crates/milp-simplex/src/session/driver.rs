//! Declarative solve-pipeline driver orchestrating multi-engine dispatch, crash recovery,
//! complementary fallback, chunked continuation, and exact certification exit.
//!
//! Isolating lifecycle transitions from individual LP engines (`dual`, `primal`, `sifting`) keeps
//! cross-engine basis trust, `DetClock` accounting, and safe-bound confirmation uniform across
//! cold and warm solves.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use milp_core::clock;

use crate::basis::{self as shared_basis, verification};
use crate::bound::{self, evaluation, kernel::vertex, proof};
use crate::dual::{self, iteration};
use crate::session::{self, auto};
use crate::{cert, counter, policy, primal, sifting, solve, state};

/// Whether the next solve resumes from the previous budget-stopped iterate or starts fresh.
///
/// Only a solve that stopped on its budget leaves an active continuation, and only until any box,
/// row, objective, or basis change occurs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::session) enum Continuation {
    Fresh,
    Continuing,
}

impl Continuation {
    pub(in crate::session) fn after(ended: &Ended) -> Continuation {
        match ended {
            Ended::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            }) => Continuation::Continuing,
            Ended::Unsolved(_)
            | Ended::Optimal
            | Ended::Infeasible(_)
            | Ended::Cutoff(_)
            | Ended::StartBudget => Continuation::Fresh,
        }
    }
}

/// Terminal exit of a single engine pass prior to session conclusion and outcome mapping.
pub(in crate::session) enum Ended {
    Optimal,
    Infeasible(cert::Farkas),
    Cutoff(bound::Safe),
    Unsolved(solve::Unsolved),
    StartBudget,
}

/// Unified multi-engine solve driver coordinating dispatch, retries, and clock/proof settlement.
pub(in crate::session) struct SolveDriver;

impl SolveDriver {
    /// Executes one full or budget-chunked LP solve on `session` under `request`, `cancel`, and
    /// `clock`.
    pub(in crate::session) fn drive<'s>(
        session: &'s mut session::Session,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<solve::Outcome<'s>, solve::Error> {
        let mut frame = clock.push_frame(request.budget.work);
        if cancel.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
            let _ = frame.finish();
            session.history.continuation = Continuation::Fresh;
            session.conclude(shared_basis::Optimum::Lost);
            session.proofs.proof.unbind();
            return Ok(solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                bound: None,
            }));
        }

        let warmth = if session.stats.counters.solves > 0 || session.history.warm_loaded {
            auto::BasisWarmth::Warm
        } else {
            auto::BasisWarmth::Cold
        };
        let continuation = session.history.continuation;
        let start_basis = session.basis.start_basis();
        let before_pivots = session.stats.counters.pivots;
        let active = Self::select_and_prepare(
            session,
            warmth,
            continuation,
            start_basis,
            frame.clock_mut(),
        )?;

        let mut ended = Self::run_once(session, active, request, cancel, frame.clock_mut());

        let cancelled_pre_pivot = session.stats.counters.pivots == before_pivots
            && matches!(
                ended,
                Ok(Ended::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Cancelled,
                    ..
                }))
            );
        if !cancelled_pre_pivot {
            session.basis.clear_start_basis();
        }

        if Self::needs_crash_fallback(
            start_basis,
            continuation,
            before_pivots,
            session.stats.counters.pivots,
            &ended,
        ) {
            ended =
                Self::handle_crash_fallback(session, active, request, cancel, frame.clock_mut());
        }

        if Self::needs_auto_fallback(session, active, warmth, &ended, frame.clock_mut()) {
            let first_bound = match &ended {
                Ok(Ended::Unsolved(unsolved)) => unsolved.bound,
                _ => None,
            };
            ended = Self::handle_auto_fallback(
                session,
                active,
                first_bound,
                request,
                cancel,
                frame.clock_mut(),
            );
        }

        Self::conclude_and_flush(session, ended, frame)
    }

    fn select_and_prepare(
        session: &mut session::Session,
        warmth: auto::BasisWarmth,
        continuation: Continuation,
        start_basis: shared_basis::StartBasis,
        clock: &mut clock::DetClock,
    ) -> Result<session::ActiveEngine, session::InvariantError> {
        let prev_engine = session.last_engine;
        let prev_effective = session.effective_last_engine();
        let active = session.select_engine(clock)?;
        let fresh = continuation == Continuation::Fresh;
        let switching_engine = fresh && active != prev_engine && active != prev_effective;
        if switching_engine {
            session.basis.distrust();
        }
        session.last_engine = active;

        if warmth == auto::BasisWarmth::Cold
            && active == session::ActiveEngine::Primal
            && session.spec.settings.method == policy::Method::Auto
            && fresh
            && session.basis.inverse().status() == shared_basis::inverse::Status::Unfactored
            && start_basis == shared_basis::StartBasis::Slack
        {
            session
                .state
                .reposition_for_primal_cold(session.spec.problem.model());
        }
        Ok(active)
    }

    fn needs_crash_fallback(
        start_basis: shared_basis::StartBasis,
        continuation: Continuation,
        before_pivots: u64,
        after_pivots: u64,
        ended: &Result<Ended, solve::Error>,
    ) -> bool {
        start_basis == shared_basis::StartBasis::Crashed
            && continuation == Continuation::Fresh
            && after_pivots == before_pivots
            && matches!(
                ended,
                Ok(Ended::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Numerical(
                        solve::Trouble::Singular | solve::Trouble::Residual
                    ),
                    ..
                }))
            )
    }

    fn handle_crash_fallback(
        session: &mut session::Session,
        active: session::ActiveEngine,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Ended, solve::Error> {
        session.flush_effective_touched(clock);
        session.tally();
        let (model, scaling) = (session.spec.problem.model(), session.spec.problem.scaling());
        let mut renewed = state::State::renewed(model, scaling, &session.state)?;
        if active == session::ActiveEngine::Primal {
            renewed.reposition_for_primal_cold(model);
        }
        session.proofs.proof.forget(&mut session.stats.counters);
        let path = session.stats.diagnostics.trace.path;
        session
            .stats
            .diagnostics
            .absorb(&session.proofs.proof.tallied());
        session.stats.diagnostics.trace.path = path;
        session.state = renewed;
        session.basis = shared_basis::Basis::new(scaling, session.spec.settings);
        session.dual = dual::Dual::new(scaling, session.spec.settings);
        session.primal = primal::Primal::new(scaling, session.spec.settings);
        session.sifting = sifting::Sifting::new(scaling, session.spec.settings);
        session.proofs.proof = proof::Proof::new(model.rows(), model.columns());
        session.history.hot.forget();
        session.history.continuation = Continuation::Fresh;
        Self::run_once(session, active, request, cancel, clock)
    }

    fn needs_auto_fallback(
        session: &session::Session,
        active: session::ActiveEngine,
        warmth: auto::BasisWarmth,
        ended: &Result<Ended, solve::Error>,
        clock: &clock::DetClock,
    ) -> bool {
        let skip_primal_complement = active == session::ActiveEngine::Dual
            && (auto::exceeds_sift_upper_bound(
                session.spec.problem.model(),
                &session.spec.settings.sifting,
            ) || (session.spec.settings.warm_method == policy::WarmMethod::PreferDualOnWarm
                && warmth == auto::BasisWarmth::Warm));
        session.spec.settings.method == policy::Method::Auto
            && !skip_primal_complement
            && matches!(
                ended,
                Ok(Ended::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Numerical(_),
                    ..
                }))
            )
            && !clock.is_frame_expired()
    }

    fn handle_auto_fallback(
        session: &mut session::Session,
        active: session::ActiveEngine,
        first_bound: Option<bound::Safe>,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Ended, solve::Error> {
        // Under `Method::Auto`, retry once with the complementary engine if numerical trouble stopped
        // the primary solve before exhausting budget/cancellation while preserving whichever exact
        // safe dual bound is tighter.
        session.flush_effective_touched(clock);
        let complement = active.other();
        session.sifting.invalidate_stage();
        session.last_engine = complement;
        session.history.continuation = Continuation::Fresh;
        session.basis.distrust();
        let mut ended = Self::run_once(session, complement, request, cancel, clock);
        if let Ok(Ended::Unsolved(ref mut second)) = ended {
            second.bound = merge_safe_bounds(first_bound, second.bound);
        }
        ended
    }

    fn conclude_and_flush<'s>(
        session: &'s mut session::Session,
        ended: Result<Ended, solve::Error>,
        mut frame: clock::ClockFrame<'_>,
    ) -> Result<solve::Outcome<'s>, solve::Error> {
        session.history.continuation = ended
            .as_ref()
            .map_or(Continuation::Fresh, Continuation::after);
        let optimum = match ended {
            Ok(Ended::Optimal) => shared_basis::Optimum::Factored,
            Ok(Ended::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            })) => shared_basis::Optimum::Stopped,
            Ok(Ended::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                ..
            })) => shared_basis::Optimum::Lost,
            Ok(Ended::Unsolved(_)) => shared_basis::Optimum::Troubled,
            Ok(Ended::StartBudget | Ended::Infeasible(_) | Ended::Cutoff(_)) | Err(_) => {
                shared_basis::Optimum::Lost
            }
        };
        session.conclude(optimum);
        session.flush_effective_touched(frame.clock_mut());
        let upkeep = session.state.take_upkeep();
        if upkeep > 0 {
            frame
                .clock_mut()
                .record(clock::CounterFamily::Engine, upkeep);
            session.stats.counters.touched.linear.price = session
                .stats
                .counters
                .touched
                .linear
                .price
                .saturating_add(upkeep);
        }
        let _ = frame.finish();
        let ended = ended?;
        session.tally();

        Ok(match ended {
            Ended::Optimal => solve::Outcome::Optimal(solve::solution::View::new(session)),
            Ended::Infeasible(farkas) => solve::Outcome::Infeasible(farkas),
            Ended::Cutoff(bound) => solve::Outcome::Cutoff(bound),
            Ended::Unsolved(unsolved) => solve::Outcome::Unsolved(unsolved),
            Ended::StartBudget => solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                bound: None,
            }),
        })
    }

    fn run_once(
        session: &mut session::Session,
        active: session::ActiveEngine,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Ended, solve::Error> {
        let run = Run {
            problem: &session.spec.problem,
            state: &mut session.state,
            basis: &mut session.basis,
            dual: &mut session.dual,
            primal: &mut session.primal,
            sifting: &mut session.sifting,
            active,
            proof: &mut session.proofs.proof,
            counters: &mut session.stats.counters,
            binding: cert::Binding::new(session.history.trail.mark(), session.history.version),
        };
        run.solve(request, session.history.continuation, cancel, clock)
    }
}

/// Captures the tighter of two exact safe dual bounds when an `Auto` retry runs after a primary
/// solve stopped with a partial safe bound.
pub(in crate::session) fn merge_safe_bounds(
    first: Option<bound::Safe>,
    second: Option<bound::Safe>,
) -> Option<bound::Safe> {
    match (first, second) {
        (Some(a), Some(b)) => {
            let cmp = a
                .value()
                .compare(&b.value())
                .unwrap_or_else(|| a.value().approximate().total_cmp(&b.value().approximate()));
            if cmp == Ordering::Less {
                Some(b)
            } else {
                Some(a)
            }
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

struct Run<'e> {
    problem: &'e session::Problem,
    state: &'e mut state::State,
    basis: &'e mut shared_basis::Basis,
    dual: &'e mut dual::Dual,
    primal: &'e mut primal::Primal,
    sifting: &'e mut sifting::Sifting,
    active: session::ActiveEngine,
    proof: &'e mut proof::Proof,
    counters: &'e mut counter::Counters,
    binding: cert::Binding,
}

enum Step {
    Continue,
    Stop(solve::Cause),
    Optimal,
    Infeasible(cert::Farkas),
    Cutoff(bound::Safe),
}

impl<'e> Run<'e> {
    fn effective_engine(&self) -> session::ActiveEngine {
        match self.active {
            session::ActiveEngine::Dual => session::ActiveEngine::Dual,
            session::ActiveEngine::Primal => session::ActiveEngine::Primal,
            session::ActiveEngine::Sifting => self.sifting.terminal_family(),
        }
    }

    fn solve(
        mut self,
        request: solve::Request,
        continuation: Continuation,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Ended, solve::Error> {
        let (model, scaling) = (self.problem.model(), self.problem.scaling());

        self.counters.solved();
        self.proof.forget(self.counters);
        match continuation {
            Continuation::Continuing => self.proceed_engine(request),
            Continuation::Fresh => match self.start_engine(request, cancel, clock)? {
                dual::StartOutcome::Started => {}
                dual::StartOutcome::Cancelled => {
                    self.leave_engine(None, clock);
                    self.proof.unbind();
                    return Ok(Ended::Unsolved(solve::Unsolved {
                        cause: solve::Cause::Cancelled,
                        bound: None,
                    }));
                }
                dual::StartOutcome::Budget => {
                    self.leave_engine(None, clock);
                    self.proof.unbind();
                    return Ok(Ended::StartBudget);
                }
            },
        }

        // Every return leaves the active objective at the model's exponent, before the proof reads
        // the iterate.
        let cause = loop {
            let scaled_cutoff = verification::Retry::scaled_cutoff(self.state, request.cutoff);
            let exit = self.iterate_engine(request.budget.pivots, scaled_cutoff, cancel, clock)?;
            let step = self.step(exit, request.cutoff, cancel, clock)?;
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
            self.leave_engine(ending, clock);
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

        let bound = self.resolve_stopped_bound((model, scaling), request.bound, clock)?;
        Ok(Ended::Unsolved(solve::Unsolved { cause, bound }))
    }

    fn proceed_engine(&mut self, request: solve::Request) {
        match self.active {
            session::ActiveEngine::Dual => self.dual.proceed(
                self.state,
                self.counters,
                request.budget.pivots,
                request.cutoff,
            ),
            session::ActiveEngine::Primal => {
                self.primal
                    .proceed(self.state, self.counters, request.budget.pivots);
            }
            session::ActiveEngine::Sifting => self.sifting.proceed(
                (&mut *self.dual, &mut *self.primal),
                self.state,
                self.counters,
                request.budget.pivots,
                request.cutoff,
            ),
        }
    }

    fn start_engine(
        &mut self,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        let (model, scaling) = (self.problem.model(), self.problem.scaling());
        match self.active {
            session::ActiveEngine::Dual => {
                let cutoff = verification::Retry::scaled_cutoff(self.state, request.cutoff);
                self.dual.begin(self.basis, request.budget.pivots, cutoff);
                self.dual.start(
                    self.basis,
                    self.state,
                    scaling,
                    self.counters,
                    cancel,
                    clock,
                )
            }
            session::ActiveEngine::Primal => {
                self.primal.begin(self.basis, request.budget.pivots);
                self.primal.start(
                    self.basis,
                    self.state,
                    primal::RunEnv {
                        model,
                        scaling,
                        counters: self.counters,
                        cancel,
                    },
                    clock,
                )
            }
            session::ActiveEngine::Sifting => {
                self.sifting.begin(
                    self.basis,
                    self.primal,
                    request.budget.pivots,
                    self.counters.pivots,
                );
                Ok(self.sifting.start(
                    model,
                    self.state,
                    self.basis,
                    (&mut *self.dual, &mut *self.primal),
                    cancel,
                    clock,
                ))
            }
        }
    }

    fn iterate_engine(
        &mut self,
        pivots: solve::Pivots,
        scaled_cutoff: Option<f64>,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<iteration::Exit, session::InvariantError> {
        let (model, scaling) = (self.problem.model(), self.problem.scaling());
        match self.active {
            session::ActiveEngine::Dual => self.dual.iterate(
                self.basis,
                self.state,
                scaling,
                self.counters,
                cancel,
                clock,
            ),
            session::ActiveEngine::Primal => self.primal.iterate(
                self.basis,
                self.state,
                primal::RunEnv {
                    model,
                    scaling,
                    counters: self.counters,
                    cancel,
                },
                clock,
            ),
            session::ActiveEngine::Sifting => self.sifting.iterate(
                self.basis,
                self.state,
                (self.dual, self.primal),
                sifting::SiftEnv {
                    model,
                    scaling,
                    counters: self.counters,
                    cutoff: scaled_cutoff,
                    cancel,
                },
                pivots,
                clock,
            ),
        }
    }

    fn resolve_stopped_bound(
        &mut self,
        (model, scaling): (&crate::model::Model, &crate::scale::Scaling),
        bound_mode: solve::Bound,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, solve::Error> {
        // A bound left to the caller's asking leaves no multipliers behind either, so none from an
        // earlier solve are handed out as this one's. The optimum a retry rejected may have
        // proved more than the iterate the solve stops at: the larger of the two is the bound,
        // and a held one leaves no multipliers behind, since the scratch holds the iterate's.
        match bound_mode {
            solve::Bound::Each | solve::Bound::Direct => {
                let policy = if bound_mode == solve::Bound::Each {
                    evaluation::CorrectionPolicy::Allow
                } else {
                    evaluation::CorrectionPolicy::Skip
                };
                let current = self.proof.current_with_clock(
                    (model, scaling),
                    self.state,
                    self.binding,
                    self.counters,
                    policy,
                    clock,
                )?;
                let engine_held = match self.effective_engine() {
                    session::ActiveEngine::Dual => self.dual.held(self.binding),
                    session::ActiveEngine::Primal | session::ActiveEngine::Sifting => {
                        self.primal.held(self.binding)
                    }
                };
                let (value, held) = verification::Held::better(current, engine_held);
                if held {
                    self.proof.unbind();
                }
                Ok(value.map(|value| bound::Safe::new(value, self.binding)))
            }
            solve::Bound::Asked | solve::Bound::SteeringOnly => {
                self.proof.unbind();
                Ok(None)
            }
        }
    }

    fn leave_engine(
        &mut self,
        ending: Option<counter::diagnostics::Ending>,
        clock: &mut clock::DetClock,
    ) {
        match self.effective_engine() {
            session::ActiveEngine::Dual => {
                self.dual
                    .leave(self.basis, self.state, self.counters, ending, clock);
            }
            session::ActiveEngine::Primal | session::ActiveEngine::Sifting => {
                self.primal
                    .leave(self.basis, self.state, self.counters, ending, clock);
            }
        }
    }

    // A candidate ray proves infeasibility only once certified exactly, and a cutoff only once
    // the exact bound exceeds it; the working objective only says when to look.
    fn step(
        &mut self,
        exit: iteration::Exit,
        cutoff: Option<i64>,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Step, solve::Error> {
        let (model, scaling) = (self.problem.model(), self.problem.scaling());

        Ok(match exit {
            iteration::Exit::Optimal => {
                let eff = self.effective_engine();
                let scope = match eff {
                    session::ActiveEngine::Dual => self.dual.scope(),
                    session::ActiveEngine::Primal | session::ActiveEngine::Sifting => {
                        self.primal.scope()
                    }
                };
                let fit = self
                    .proof
                    .confirm(model, scaling, self.state, self.counters, scope)?;
                let settled = match fit {
                    vertex::Fit::Within => dual::session::Settlement::Settled,
                    vertex::Fit::Outside => match eff {
                        session::ActiveEngine::Dual => self.dual.unconfirmed(
                            self.basis,
                            model,
                            self.state,
                            scaling,
                            self.counters,
                            cancel,
                        )?,
                        session::ActiveEngine::Primal | session::ActiveEngine::Sifting => {
                            self.primal.unconfirmed(
                                self.basis,
                                self.state,
                                primal::RunEnv {
                                    model,
                                    scaling,
                                    counters: self.counters,
                                    cancel,
                                },
                            )?
                        }
                    },
                };
                match settled {
                    dual::session::Settlement::Settled => {
                        let ruling = match eff {
                            session::ActiveEngine::Dual => {
                                self.dual.check(self.basis, self.state, scaling)?
                            }
                            session::ActiveEngine::Primal | session::ActiveEngine::Sifting => {
                                self.primal.check(self.basis, self.state, scaling)?
                            }
                        };
                        match ruling {
                            verification::Ruling::Optimal => Step::Optimal,
                            verification::Ruling::Recheck => Step::Continue,
                            verification::Ruling::Retry(exponent) => {
                                let already_retrying = match eff {
                                    session::ActiveEngine::Dual => self.dual.retrying(),
                                    session::ActiveEngine::Primal
                                    | session::ActiveEngine::Sifting => self.primal.retrying(),
                                };
                                if !already_retrying {
                                    let value = self.proof.leaving(
                                        model,
                                        scaling,
                                        self.state,
                                        self.counters,
                                    )?;
                                    let held = value
                                        .map(|value| verification::Held::new(value, self.binding));
                                    match eff {
                                        session::ActiveEngine::Dual => {
                                            self.dual.hold(held);
                                        }
                                        session::ActiveEngine::Primal
                                        | session::ActiveEngine::Sifting => {
                                            self.primal.hold(held);
                                        }
                                    }
                                }
                                let outcome = match eff {
                                    session::ActiveEngine::Dual => self.dual.retry(
                                        self.basis,
                                        (self.state, scaling, self.counters),
                                        exponent,
                                        cutoff,
                                        cancel,
                                    )?,
                                    session::ActiveEngine::Primal
                                    | session::ActiveEngine::Sifting => self.primal.retry(
                                        self.basis,
                                        self.state,
                                        primal::RunEnv {
                                            model,
                                            scaling,
                                            counters: self.counters,
                                            cancel,
                                        },
                                        exponent,
                                        clock,
                                    )?,
                                };
                                match outcome {
                                    dual::StartOutcome::Started => Step::Continue,
                                    dual::StartOutcome::Budget => Step::Stop(solve::Cause::Budget),
                                    dual::StartOutcome::Cancelled => {
                                        Step::Stop(solve::Cause::Cancelled)
                                    }
                                }
                            }
                            // Stopped here rather than in the solver loop, so distrusted here.
                            verification::Ruling::Exhausted => {
                                self.basis.distrust();
                                Step::Stop(solve::Cause::Numerical(solve::Trouble::Dual))
                            }
                        }
                    }
                    dual::session::Settlement::Continue => Step::Continue,
                    dual::session::Settlement::Stop(cause) => Step::Stop(cause),
                }
            }
            iteration::Exit::Budget => Step::Stop(solve::Cause::Budget),
            iteration::Exit::Cancelled => Step::Stop(solve::Cause::Cancelled),
            iteration::Exit::Trouble(trouble) => Step::Stop(solve::Cause::Numerical(trouble)),
            iteration::Exit::Cutoff => {
                let Some(cutoff) = cutoff else {
                    return Ok(Step::Continue);
                };
                match self.proof.current_with_clock(
                    (model, scaling),
                    self.state,
                    self.binding,
                    self.counters,
                    evaluation::CorrectionPolicy::Allow,
                    clock,
                )? {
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
                    rho: self.basis.workspace().rho(),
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
                let eff = self.effective_engine();
                let env = shared_basis::VerifyEnv {
                    state: self.state,
                    scaling,
                    counters: self.counters,
                    cancel,
                };
                let stop = match eff {
                    session::ActiveEngine::Dual => {
                        self.dual.uncertified(self.basis, position, env)?
                    }
                    session::ActiveEngine::Primal | session::ActiveEngine::Sifting => {
                        self.primal
                            .uncertified(self.basis, position, model, env, clock)?
                    }
                };
                stop.map_or(Step::Continue, Step::Stop)
            }
        })
    }
}
