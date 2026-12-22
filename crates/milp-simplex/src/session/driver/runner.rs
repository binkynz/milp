//! Single-engine execution loop, exit stepping, and stopped-bound resolution.

use crate::basis::{unscaled, verification};
use crate::bound::{self, evaluation, proof, vertex};
use crate::dual::{self, iteration};
use crate::session::engine;
use crate::{cert, counter, solve};

enum Step {
    Continue,
    Stop(solve::Cause),
    Optimal,
    Infeasible(cert::Farkas),
    Cutoff(bound::Safe),
}

pub(super) fn execute_engine<E: engine::SimplexEngine>(
    engine: &mut E,
    ctx: &mut engine::EngineCtx<'_>,
    (proof, binding): (&mut proof::Proof, cert::Binding),
    request: solve::Request,
    continuation: super::Continuation,
) -> Result<super::Ended, solve::Error> {
    ctx.counters.solved();
    proof.forget(ctx.counters);
    let eng_req = engine::EngineRequest {
        pivots: request.budget.pivots,
        cutoff: request.cutoff,
    };
    match continuation {
        super::Continuation::Continuing => engine.proceed(ctx, eng_req),
        super::Continuation::Fresh => {
            engine.begin(ctx, eng_req);
            match engine.start(ctx)? {
                dual::StartOutcome::Started => {}
                dual::StartOutcome::Cancelled => {
                    engine.leave(ctx, None);
                    proof.unbind();
                    return Ok(super::Ended::Unsolved(solve::Unsolved {
                        cause: solve::Cause::Cancelled,
                        bound: None,
                    }));
                }
                dual::StartOutcome::Budget => {
                    engine.leave(ctx, None);
                    proof.unbind();
                    return Ok(super::Ended::StartBudget);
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
                return Ok(super::Ended::Optimal);
            }
            Step::Infeasible(farkas) => return Ok(super::Ended::Infeasible(farkas)),
            Step::Cutoff(bound) => return Ok(super::Ended::Cutoff(bound)),
        }
    };

    if cause == solve::Cause::Cancelled {
        proof.unbind();
        return Ok(super::Ended::Unsolved(solve::Unsolved {
            cause,
            bound: None,
        }));
    }

    let bound = resolve_stopped_bound(engine, ctx, (proof, binding), request.bound)?;
    Ok(super::Ended::Unsolved(solve::Unsolved { cause, bound }))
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
            let (value, held) = unscaled::Held::better(current, engine.held(binding));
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
                vertex::Fit::Within => verification::Settlement::Settled,
                vertex::Fit::Outside => engine.unconfirmed(ctx)?,
            };
            match settled {
                verification::Settlement::Settled => match engine.check(ctx)? {
                    unscaled::Ruling::Optimal => Step::Optimal,
                    unscaled::Ruling::Recheck => Step::Continue,
                    unscaled::Ruling::Retry(exponent) => {
                        if !engine.retrying() {
                            let value =
                                proof.leaving(ctx.model, ctx.scaling, ctx.state, ctx.counters)?;
                            let held = value.map(|value| unscaled::Held::new(value, binding));
                            engine.hold_bound(held);
                        }
                        match engine.retry(ctx, exponent, cutoff)? {
                            dual::StartOutcome::Started => Step::Continue,
                            dual::StartOutcome::Budget => Step::Stop(solve::Cause::Budget),
                            dual::StartOutcome::Cancelled => Step::Stop(solve::Cause::Cancelled),
                        }
                    }
                    // Stopped here rather than in the solver loop, so distrusted here.
                    unscaled::Ruling::Exhausted => {
                        ctx.basis.distrust();
                        Step::Stop(solve::Cause::Numerical(solve::Trouble::Dual))
                    }
                },
                verification::Settlement::Continue => Step::Continue,
                verification::Settlement::Stop(cause) => Step::Stop(cause),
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
