//! Declarative solve-pipeline driver orchestrating multi-engine dispatch, crash recovery,
//! complementary fallback, chunked continuation, warm-dual fast path, and exact certification.
//!
//! Isolating lifecycle transitions from individual LP engines (`dual`, `primal`, `sifting`) keeps
//! cross-engine basis trust, `DetClock` accounting, and safe-bound confirmation uniform across
//! cold and warm solves while allowing direct warm-dual node reoptimizations without cold
//! classification or multi-engine dispatch overhead.

use std::cmp::Ordering;

use milp_core::clock;

use crate::basis as shared_basis;
use crate::bound::{self, proof};
use crate::session::{self, auto, engine};
use crate::{cert, policy, solve, state};

pub(super) mod accepted;
mod runner;

/// Whether the next solve resumes from the previous budget-stopped iterate or starts fresh.
///
/// Only a solve that stopped on its budget leaves an active continuation, and only until any box,
/// row, objective, or basis change occurs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Continuation {
    Fresh,
    Continuing,
}

impl Continuation {
    pub(super) fn after(ended: &Ended) -> Continuation {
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
#[derive(Debug)]
pub(super) enum Ended {
    Optimal,
    Infeasible(cert::Farkas),
    Cutoff(bound::Safe),
    Unsolved(solve::Unsolved),
    StartBudget,
}

/// Unified multi-engine solve driver coordinating dispatch, warm fast path, retries, and clock
/// settlement.
pub(super) struct SolveDriver;

impl SolveDriver {
    /// Executes one full or budget-chunked LP solve on `session` under `request`, `cancel`, and
    /// `clock`.
    pub(super) fn drive<'s>(
        session: &'s mut session::Session,
        request: solve::Request,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<solve::Outcome<'s>, solve::Error> {
        let mut frame = clock.push_frame(request.budget.work);
        if clock::CancelToken::any_cancelled(cancel) {
            let _ = frame.finish();
            session.history.continuation = Continuation::Fresh;
            session.conclude(shared_basis::Optimum::Lost);
            session.proofs.proof.unbind();
            return Ok(solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                bound: None,
            }));
        }

        let warmth = session.warmth();
        let mut continuation = session.history.continuation;
        let start_basis = session.body.basis.start_basis();

        let is_warm_dual_fast = continuation == Continuation::Fresh
            && session.last_engine == session::ActiveEngine::Dual
            && start_basis == shared_basis::StartBasis::Slack
            && (session.spec.settings.dispatch.method == policy::Method::Dual
                || (session.spec.settings.dispatch.method == policy::Method::Auto
                    && session.spec.settings.dispatch.warm_method
                        == policy::WarmMethod::PreferDualOnWarm
                    && warmth == auto::BasisWarmth::Warm));
        if is_warm_dual_fast {
            return Self::drive_warm_dual(session, request, cancel, frame);
        }

        let before_pivots = session.stats.counters.pivots;
        let active = session.select_engine(frame.clock_mut())?;
        // Only the engine that stopped can go on from its own iterate; another one starts afresh.
        if active != session.last_engine {
            continuation = Continuation::Fresh;
            session.history.continuation = continuation;
        }
        if continuation == Continuation::Fresh {
            session.body.accepted = None;
        }
        Self::prepare(session, active, warmth, continuation, start_basis)?;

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
            session.body.basis.clear_start_basis();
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
        cancel: Option<&clock::CancelToken>,
        mut frame: clock::ClockFrame<'_>,
    ) -> Result<solve::Outcome<'s>, solve::Error> {
        session.body.accepted = None;
        // Warm slack-originated dual solves with matching prior engine probe first with deferred
        // perturbation setup when warm dual feasibility already holds, retrying directly with Dual
        // from a clean trust state if numerical trouble stops before certification.
        let dual_tol = session.spec.settings.numerical.feasibility.dual;
        let warm_dual_feasible = session.body.basis.inverse().status()
            == shared_basis::inverse::Status::Factored
            && session.body.basis.trust().trigger()
                == shared_basis::maintenance::CheckTrigger::FreshOrLoad
            && !session.body.state.costs().altered()
            && session.body.state.crossed(dual_tol) == Ok(false);
        if warm_dual_feasible {
            session.body.engines.dual_mut().arm_warm_probe();
        } else {
            session.body.engines.dual_mut().disarm_warm_probe();
        }

        let binding = cert::Binding::new(session.history.trail.mark(), session.history.version);
        session
            .body
            .engines
            .apply_change(engine::StateChange::PeerMoved {
                from: session::ActiveEngine::Dual,
            });
        let mut ended = {
            let body = &mut *session.body;
            let mut ctx = engine::EngineCtx {
                model: session.spec.problem.model(),
                scaling: &body.scaling,
                state: &mut body.state,
                basis: &mut body.basis,
                accepted: &mut body.accepted,
                counters: &mut session.stats.counters,
                cancel,
                clock: frame.clock_mut(),
            };
            runner::execute_engine(
                body.engines.dual_mut(),
                &mut ctx,
                (&mut session.proofs.proof, binding),
                request,
                Continuation::Fresh,
            )
        };
        session.body.engines.dual_mut().disarm_warm_probe();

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
            session.flush_effective_touched(frame.clock_mut());
            session.body.basis.distrust_from_trouble();
            session
                .body
                .engines
                .apply_change(engine::StateChange::SiftingStageEnded);
            session.history.continuation = Continuation::Fresh;

            session.last_engine = session::ActiveEngine::Dual;
            let retry_ended = Self::run_once(
                session,
                session::ActiveEngine::Dual,
                request,
                cancel,
                frame.clock_mut(),
            );
            ended = match retry_ended {
                Ok(Ended::StartBudget) => Ok(Ended::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    bound: first_bound,
                })),
                Ok(Ended::Unsolved(mut second)) => {
                    second.bound = merge_retry_bound(first_bound, &second);
                    Ok(Ended::Unsolved(second))
                }
                other => other,
            };
        }

        Self::conclude_and_flush(session, ended, frame)
    }

    fn prepare(
        session: &mut session::Session,
        active: session::ActiveEngine,
        warmth: auto::BasisWarmth,
        continuation: Continuation,
        start_basis: shared_basis::StartBasis,
    ) -> Result<(), session::InvariantError> {
        let prev_engine = session.last_engine;
        let prev_effective = session.effective_last_engine();
        let fresh = continuation == Continuation::Fresh;
        if fresh && active != session::ActiveEngine::Primal {
            session
                .body
                .engines
                .apply_change(engine::StateChange::PeerMoved { from: active });
        }
        let switching_engine = fresh && active != prev_engine && active != prev_effective;
        if switching_engine {
            session.body.basis.distrust();
        }
        session.last_engine = active;

        if warmth == auto::BasisWarmth::Cold
            && active == session::ActiveEngine::Primal
            && session.spec.settings.dispatch.method == policy::Method::Auto
            && fresh
            && session.body.basis.inverse().status() == shared_basis::inverse::Status::Unfactored
            && start_basis == shared_basis::StartBasis::Slack
        {
            session
                .body
                .state
                .reposition_for_primal_cold(session.spec.problem.model())?;
        }
        Ok(())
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
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Ended, solve::Error> {
        session.flush_effective_touched(clock);
        session.tally();
        let (model, scaling) = (session.spec.problem.model(), &session.body.scaling);
        let mut renewed = state::State::renewed(model, scaling, &session.body.state)?;
        if active == session::ActiveEngine::Primal {
            renewed.reposition_for_primal_cold(model)?;
        }
        session.proofs.proof.forget(&mut session.stats.counters);
        session.preserve_trace_path(|session| {
            session
                .stats
                .diagnostics
                .absorb(&session.proofs.proof.tallied());
        });
        session.body.state = renewed;
        session.body.refresh(session.spec.settings);
        *session.proofs.proof = proof::Proof::new();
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
            ) || (session.spec.settings.dispatch.warm_method
                == policy::WarmMethod::PreferDualOnWarm
                && warmth == auto::BasisWarmth::Warm));
        session.spec.settings.dispatch.method == policy::Method::Auto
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
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Ended, solve::Error> {
        // Under `Method::Auto`, retry once with the complementary engine if numerical trouble stopped
        // the primary solve before exhausting budget/cancellation while preserving whichever exact
        // safe dual bound is tighter.
        session.flush_effective_touched(clock);
        let complement = active.other();
        if complement != session::ActiveEngine::Primal {
            session
                .body
                .engines
                .apply_change(engine::StateChange::PeerMoved { from: complement });
        }
        session
            .body
            .engines
            .apply_change(engine::StateChange::SiftingStageEnded);
        session.last_engine = complement;
        session.history.continuation = Continuation::Fresh;
        session.body.basis.distrust();
        let mut ended = Self::run_once(session, complement, request, cancel, clock);
        if let Ok(Ended::Unsolved(ref mut second)) = ended {
            second.bound = merge_retry_bound(first_bound, second);
        }
        ended
    }

    // Numerical trouble met past an accepted optimum ends in that optimum. Only a stop on the budget
    // may still need it.
    fn fall_back(
        session: &mut session::Session,
        ended: Result<Ended, solve::Error>,
    ) -> Result<Ended, solve::Error> {
        match &ended {
            Ok(Ended::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            })) => return ended,
            Ok(Ended::Unsolved(solve::Unsolved {
                cause: solve::Cause::Numerical(_),
                ..
            })) => {}
            _ => {
                session.body.accepted = None;
                return ended;
            }
        }
        match session.body.accepted.take() {
            Some(accepted) => {
                accepted.restore(session)?;
                Ok(Ended::Optimal)
            }
            None => ended,
        }
    }

    fn conclude_and_flush<'s>(
        session: &'s mut session::Session,
        ended: Result<Ended, solve::Error>,
        mut frame: clock::ClockFrame<'_>,
    ) -> Result<solve::Outcome<'s>, solve::Error> {
        let ended = Self::fall_back(session, ended);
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
        let upkeep = session.body.state.take_upkeep();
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
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Ended, solve::Error> {
        let settings = session.spec.settings;
        let binding = cert::Binding::new(session.history.trail.mark(), session.history.version);
        let continuation = session.history.continuation;
        let body = &mut *session.body;
        if continuation == Continuation::Fresh && active != session::ActiveEngine::Dual {
            body.engines
                .apply_change(engine::StateChange::PeerMoved { from: active });
        }
        let mut ctx = engine::EngineCtx {
            model: session.spec.problem.model(),
            scaling: &body.scaling,
            state: &mut body.state,
            basis: &mut body.basis,
            accepted: &mut body.accepted,
            counters: &mut session.stats.counters,
            cancel,
            clock,
        };
        let proof_pair = (&mut *session.proofs.proof, binding);
        match active {
            session::ActiveEngine::Dual => runner::execute_engine(
                body.engines.dual_mut(),
                &mut ctx,
                proof_pair,
                request,
                continuation,
            ),
            session::ActiveEngine::Primal => runner::execute_engine(
                body.engines.primal_mut(ctx.scaling, settings),
                &mut ctx,
                proof_pair,
                request,
                continuation,
            ),
            session::ActiveEngine::Sifting => {
                let mut driver = body.engines.sifting_driver(ctx.scaling, settings);
                runner::execute_engine(&mut driver, &mut ctx, proof_pair, request, continuation)
            }
        }
    }
}

/// Merges exact safe dual bounds after a retry, preserving `bound: None` on cancellation.
pub(super) fn merge_retry_bound(
    first: Option<bound::Safe>,
    second: &solve::Unsolved,
) -> Option<bound::Safe> {
    if second.cause == solve::Cause::Cancelled {
        return None;
    }
    match (first, second.bound) {
        (Some(a), Some(b)) => {
            let cmp = a
                .value()
                .compare(&b.value())
                .unwrap_or_else(|| a.value().approximate().total_cmp(&b.value().approximate()));
            Some(if cmp == Ordering::Less { b } else { a })
        }
        (a, b) => a.or(b),
    }
}
