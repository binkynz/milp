//! Declarative solve-pipeline driver orchestrating multi-engine dispatch, crash recovery,
//! complementary fallback, chunked continuation, warm-dual fast path, and exact certification.
//!
//! Isolating lifecycle transitions from individual LP engines (`dual`, `primal`, `sifting`) keeps
//! cross-engine basis trust, `DetClock` accounting, and safe-bound confirmation uniform across
//! cold and warm solves while allowing direct warm-dual node reoptimizations without cold
//! classification or multi-engine dispatch overhead.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use milp_core::clock;

use crate::basis::{self as shared_basis, verification};
use crate::bound::{self, evaluation, proof, vertex};
use crate::dual::{self, iteration};
use crate::session::{self, auto, engine};
use crate::{cert, counter, policy, solve, state};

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

/// Unified multi-engine solve driver coordinating dispatch, warm fast path, retries, and clock
/// settlement.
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

        let is_warm_dual_fast = continuation == Continuation::Fresh
            && session.last_engine == session::ActiveEngine::Dual
            && start_basis == shared_basis::StartBasis::Slack
            && (session.spec.settings.method == policy::Method::Dual
                || (session.spec.settings.method == policy::Method::Auto
                    && session.spec.settings.warm_method == policy::WarmMethod::PreferDualOnWarm
                    && warmth == auto::BasisWarmth::Warm));
        if is_warm_dual_fast {
            return Self::drive_warm_dual(session, request, cancel, frame);
        }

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

    fn drive_warm_dual<'s>(
        session: &'s mut session::Session,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
        mut frame: clock::ClockFrame<'_>,
    ) -> Result<solve::Outcome<'s>, solve::Error> {
        // Warm slack-originated dual solves with matching prior engine run Tier-1 fast probe
        // first without switching engines, repositioning cold slacks, or triggering crash fallback;
        // if Tier 1 stalls with numerical trouble, Tier 2 escalates under a 1.2x sub-frame.
        let dual_tol = session.spec.settings.numerical.feasibility.dual;
        let warm_dual_feasible = session.basis.inverse().status()
            == shared_basis::inverse::Status::Factored
            && session.basis.trust().trigger()
                == shared_basis::maintenance::CheckTrigger::FreshOrLoad
            && !session.state.costs().altered()
            && session.state.crossed(dual_tol) == Ok(false);
        if warm_dual_feasible {
            session.engines.dual_mut().arm_warm_probe();
        } else {
            session.engines.dual_mut().disarm_warm_probe();
        }

        let tier1_start = frame.clock_mut().spent_sub_ticks();
        let binding = cert::Binding::new(session.history.trail.mark(), session.history.version);
        let mut ended = {
            let mut ctx = engine::EngineCtx {
                model: session.spec.problem.model(),
                scaling: session.spec.problem.scaling(),
                state: &mut session.state,
                basis: &mut session.basis,
                counters: &mut session.stats.counters,
                cancel,
                clock: frame.clock_mut(),
            };
            execute_engine(
                session.engines.dual_mut(),
                &mut ctx,
                (&mut session.proofs.proof, binding),
                request,
                Continuation::Fresh,
            )
        };
        session.engines.dual_mut().disarm_warm_probe();

        if warm_dual_feasible
            && let Ok(Ended::Unsolved(solve::Unsolved {
                cause: solve::Cause::Numerical(trouble),
                bound: first_bound,
            })) = ended
            && !matches!(
                trouble,
                solve::Trouble::PivotInstability
                    | solve::Trouble::Singular
                    | solve::Trouble::Residual
            )
            && !frame.clock_mut().is_frame_expired()
        {
            let tier1_spent = frame
                .clock_mut()
                .spent_sub_ticks()
                .saturating_sub(tier1_start);
            let tier2_sub = tier1_spent
                .max(clock::DetClock::work_units_to_sub_ticks(4_096))
                .saturating_mul(6)
                / 5;
            let penalty = session.basis.footprint();
            if penalty > 0 {
                frame
                    .clock_mut()
                    .record(clock::CounterFamily::Engine, penalty);
            }
            session.flush_effective_touched(frame.clock_mut());
            session.basis.distrust_from_trouble();
            session.engines.invalidate_sifting_stage();
            session.history.continuation = Continuation::Fresh;

            let recovery_engine = if session.spec.settings.method == policy::Method::Auto
                && session.spec.settings.warm_method != policy::WarmMethod::PreferDualOnWarm
                && !auto::exceeds_sift_upper_bound(
                    session.spec.problem.model(),
                    &session.spec.settings.sifting,
                ) {
                session::ActiveEngine::Primal
            } else {
                session::ActiveEngine::Dual
            };
            let mut tier2_frame = frame.clock_mut().push_frame_sub_ticks(tier2_sub);
            session.last_engine = recovery_engine;
            let mut retry_ended = Self::run_once(
                session,
                recovery_engine,
                request,
                cancel,
                tier2_frame.clock_mut(),
            );
            let _ = tier2_frame.finish();
            if let Ok(Ended::Unsolved(ref mut second)) = retry_ended {
                second.bound = merge_safe_bounds(first_bound, second.bound);
            }
            ended = retry_ended;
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
        session.engines = engine::EngineBank::new(scaling, session.spec.settings);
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
        session.engines.invalidate_sifting_stage();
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
        let settings = session.spec.settings;
        let binding = cert::Binding::new(session.history.trail.mark(), session.history.version);
        let continuation = session.history.continuation;
        let mut ctx = engine::EngineCtx {
            model: session.spec.problem.model(),
            scaling: session.spec.problem.scaling(),
            state: &mut session.state,
            basis: &mut session.basis,
            counters: &mut session.stats.counters,
            cancel,
            clock,
        };
        let proof_pair = (&mut session.proofs.proof, binding);
        match active {
            session::ActiveEngine::Dual => execute_engine(
                session.engines.dual_mut(),
                &mut ctx,
                proof_pair,
                request,
                continuation,
            ),
            session::ActiveEngine::Primal => execute_engine(
                session.engines.primal_mut(ctx.scaling, settings),
                &mut ctx,
                proof_pair,
                request,
                continuation,
            ),
            session::ActiveEngine::Sifting => {
                let mut driver = session.engines.sifting_driver(ctx.scaling, settings);
                execute_engine(&mut driver, &mut ctx, proof_pair, request, continuation)
            }
        }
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

enum Step {
    Continue,
    Stop(solve::Cause),
    Optimal,
    Infeasible(cert::Farkas),
    Cutoff(bound::Safe),
}

fn execute_engine<E: engine::SimplexEngine>(
    engine: &mut E,
    ctx: &mut engine::EngineCtx<'_>,
    (proof, binding): (&mut proof::Proof, cert::Binding),
    request: solve::Request,
    continuation: Continuation,
) -> Result<Ended, solve::Error> {
    ctx.counters.solved();
    proof.forget(ctx.counters);
    let eng_req = engine::EngineRequest {
        pivots: request.budget.pivots,
        cutoff: request.cutoff,
    };
    match continuation {
        Continuation::Continuing => engine.proceed(ctx, eng_req),
        Continuation::Fresh => {
            engine.begin(ctx, eng_req);
            match engine.start(ctx)? {
                dual::StartOutcome::Started => {}
                dual::StartOutcome::Cancelled => {
                    engine.leave(ctx, None);
                    proof.unbind();
                    return Ok(Ended::Unsolved(solve::Unsolved {
                        cause: solve::Cause::Cancelled,
                        bound: None,
                    }));
                }
                dual::StartOutcome::Budget => {
                    engine.leave(ctx, None);
                    proof.unbind();
                    return Ok(Ended::StartBudget);
                }
            }
        }
    }

    // Every return leaves the active objective at the model's exponent, before the proof reads
    // the iterate.
    let cause = loop {
        let scaled_cutoff = verification::Retry::scaled_cutoff(ctx.state, request.cutoff);
        let exit = engine.iterate(ctx, request.budget.pivots, scaled_cutoff)?;
        let step = step_engine(engine, ctx, (proof, binding), exit, request.cutoff)?;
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
        engine.leave(ctx, ending);
        match step {
            Step::Continue => {}
            Step::Stop(cause) => break cause,
            Step::Optimal => {
                proof.settle(ctx.counters);
                return Ok(Ended::Optimal);
            }
            Step::Infeasible(farkas) => return Ok(Ended::Infeasible(farkas)),
            Step::Cutoff(bound) => return Ok(Ended::Cutoff(bound)),
        }
    };

    if cause == solve::Cause::Cancelled {
        proof.unbind();
        return Ok(Ended::Unsolved(solve::Unsolved { cause, bound: None }));
    }

    let bound = resolve_stopped_bound(engine, ctx, (proof, binding), request.bound)?;
    Ok(Ended::Unsolved(solve::Unsolved { cause, bound }))
}

fn resolve_stopped_bound<E: engine::SimplexEngine>(
    engine: &E,
    ctx: &mut engine::EngineCtx<'_>,
    (proof, binding): (&mut proof::Proof, cert::Binding),
    bound_mode: solve::Bound,
) -> Result<Option<bound::Safe>, solve::Error> {
    match bound_mode {
        solve::Bound::Each | solve::Bound::Direct => {
            let policy = if bound_mode == solve::Bound::Each {
                evaluation::CorrectionPolicy::Allow
            } else {
                evaluation::CorrectionPolicy::Skip
            };
            let current = proof.current_with_clock(
                (ctx.model, ctx.scaling),
                ctx.state,
                binding,
                ctx.counters,
                policy,
                ctx.clock,
            )?;
            let (value, held) = verification::Held::better(current, engine.held(binding));
            if held {
                proof.unbind();
            }
            Ok(value.map(|value| bound::Safe::new(value, binding)))
        }
        solve::Bound::Asked | solve::Bound::SteeringOnly => {
            proof.unbind();
            Ok(None)
        }
    }
}

fn step_engine<E: engine::SimplexEngine>(
    engine: &mut E,
    ctx: &mut engine::EngineCtx<'_>,
    (proof, binding): (&mut proof::Proof, cert::Binding),
    exit: iteration::Exit,
    cutoff: Option<i64>,
) -> Result<Step, solve::Error> {
    Ok(match exit {
        iteration::Exit::Optimal => {
            let fit = proof.confirm(
                ctx.model,
                ctx.scaling,
                ctx.state,
                ctx.counters,
                engine.scope(),
            )?;
            let settled = match fit {
                vertex::Fit::Within => dual::session::Settlement::Settled,
                vertex::Fit::Outside => engine.unconfirmed(ctx)?,
            };
            match settled {
                dual::session::Settlement::Settled => match engine.check(ctx)? {
                    verification::Ruling::Optimal => Step::Optimal,
                    verification::Ruling::Recheck => Step::Continue,
                    verification::Ruling::Retry(exponent) => {
                        if !engine.retrying() {
                            let value =
                                proof.leaving(ctx.model, ctx.scaling, ctx.state, ctx.counters)?;
                            let held = value.map(|value| verification::Held::new(value, binding));
                            engine.hold_bound(held);
                        }
                        match engine.retry(ctx, exponent, cutoff)? {
                            dual::StartOutcome::Started => Step::Continue,
                            dual::StartOutcome::Budget => Step::Stop(solve::Cause::Budget),
                            dual::StartOutcome::Cancelled => Step::Stop(solve::Cause::Cancelled),
                        }
                    }
                    // Stopped here rather than in the solver loop, so distrusted here.
                    verification::Ruling::Exhausted => {
                        ctx.basis.distrust();
                        Step::Stop(solve::Cause::Numerical(solve::Trouble::Dual))
                    }
                },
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
            match proof.current_with_clock(
                (ctx.model, ctx.scaling),
                ctx.state,
                binding,
                ctx.counters,
                evaluation::CorrectionPolicy::Allow,
                ctx.clock,
            )? {
                Some(value) if value.exceeds(cutoff) => {
                    Step::Cutoff(bound::Safe::new(value, binding))
                }
                _ => Step::Continue,
            }
        }
        iteration::Exit::Ray {
            position,
            direction,
        } => {
            let ray = proof::Ray {
                rho: ctx.basis.workspace().rho(),
                direction,
                binding,
            };
            if let Some(farkas) =
                proof.certify(ctx.model, ctx.scaling, ctx.state, ray, ctx.counters)?
            {
                return Ok(Step::Infeasible(farkas));
            }
            engine
                .uncertified(ctx, position)?
                .map_or(Step::Continue, Step::Stop)
        }
    })
}
