//! Continuous completion simplex solve orchestration and strict-tolerance fallback.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_exact::number;
use milp_simplex::engine::settings as simplex_settings;
use milp_simplex::model as simplex_model;
use milp_simplex::{
    column as simplex_column, engine as simplex_engine, outcome as simplex_outcome,
    row as simplex_row, solve as simplex_solve, tolerance as simplex_tolerance,
};

use crate::completion::{certify, reduce};
use crate::{completion, solver};

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetryPolicy {
    Done,
    RetryStrict,
}

struct AttemptResult {
    result: completion::CompletionResult,
    retry: RetryPolicy,
}

pub(crate) fn run_completion(
    req: &completion::CompletionRequest<'_>,
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> completion::CompletionResult {
    if clock::CancelToken::flag_cancelled(cancel) {
        return completion::CompletionResult::empty(completion::CompletionStatus::Aborted, 0, 0);
    }

    let reduced = match reduce::reduce_problem(req) {
        Ok(r) => r,
        Err(status) => return completion::CompletionResult::empty(status, 0, 0),
    };
    let pricing = if reduced.cont_costs.iter().any(|&c| c != 0) {
        reduce::CompletionPricing::Priced
    } else {
        reduce::CompletionPricing::FeasibilityOnly
    };

    if reduced.continuous.is_empty() {
        return reduce::finish_zero_continuous(req, &reduced);
    }

    if pricing == reduce::CompletionPricing::FeasibilityOnly {
        let zero_cand: Vec<number::Rational> = reduced
            .continuous
            .iter()
            .map(|c| {
                let lo = if c.free_lower.is_free() {
                    None
                } else {
                    Some(c.lower)
                };
                let hi = if c.free_upper.is_free() {
                    None
                } else {
                    Some(c.upper)
                };
                let val = match (lo, hi) {
                    (Some(l), Some(u)) => 0_i64.clamp(l, u),
                    (Some(l), None) => 0_i64.max(l),
                    (None, Some(u)) => 0_i64.min(u),
                    (None, None) => 0,
                };
                number::Rational::from(val)
            })
            .collect();
        if certify::verify_continuous_feasibility(&reduced, &zero_cand) {
            return reduce::finish_with_solution(
                req,
                &reduced,
                zero_cand,
                reduce::OptimalityProof::DualVerified,
                (0, 0),
            );
        }
    }

    let (model, sim_cols, sim_rows, sim_lines) = match reduce::build_completion_model(&reduced) {
        Ok(built) => built,
        Err(status) => return completion::CompletionResult::empty(status, 0, 0),
    };

    let primary = simplex_settings::Settings {
        dual: simplex_settings::DualRules {
            raise: simplex_settings::Raise::Steps,
            devex: simplex_settings::Devex::Account,
            refactor: simplex_settings::Trigger::Amortised,
            scaling: simplex_settings::Scaling::Equilibrated,
            ..simplex_settings::DualRules::default()
        },
        ..simplex_settings::Settings::default()
    };
    let model = Arc::new(model);
    let cap = req.pivot_limit.map_or_else(
        || {
            u32::try_from(
                sim_cols
                    .len()
                    .saturating_add(sim_rows.len())
                    .saturating_mul(20)
                    .saturating_add(1_000),
            )
            .unwrap_or(u32::MAX)
        },
        solver::PivotLimit::get,
    );

    let first = run_simplex_attempt(
        &model,
        primary,
        (&sim_cols, &sim_rows, &sim_lines),
        &reduced,
        (req, pricing, cap),
        clock,
        cancel,
    );
    if first.retry == RetryPolicy::RetryStrict
        && !clock::CancelToken::flag_cancelled(cancel)
        && !clock.is_frame_expired()
    {
        let mut strict = primary;
        strict.perturbation = simplex_settings::Perturbation::Off;
        strict.tolerances.feasibility = simplex_tolerance::Feasibility {
            primal: 1.0e-12,
            dual: 1.0e-12,
        };
        let second = run_simplex_attempt(
            &model,
            strict,
            (&sim_cols, &sim_rows, &sim_lines),
            &reduced,
            (req, pricing, cap),
            clock,
            cancel,
        );
        let mut res = second.result;
        res.pivots = res.pivots.saturating_add(first.result.pivots);
        res.markowitz_ops = res.markowitz_ops.saturating_add(first.result.markowitz_ops);
        return res;
    }

    first.result
}

const COMPLETION_CHUNK_PIVOTS: u32 = 256;

enum SimplexStop {
    Infeasible,
    Cancelled,
    Optimal {
        col_statuses: Vec<milp_simplex::basis::Status>,
        row_statuses: Vec<milp_simplex::basis::Status>,
    },
    Retry,
    Other,
}

fn run_simplex_attempt(
    model: &Arc<simplex_model::Model>,
    settings: simplex_settings::Settings,
    (sim_cols, sim_rows, sim_lines): (&[simplex_column::Id], &[simplex_row::Id], &[usize]),
    reduced: &reduce::ReducedProblem,
    (req, pricing, cap): (
        &completion::CompletionRequest<'_>,
        reduce::CompletionPricing,
        u32,
    ),
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> AttemptResult {
    let mut eng = simplex_engine::Engine::new(Arc::clone(model), settings);
    let initial = eng.counters();
    let mut pivots_rem = cap;

    let stop = loop {
        if clock::CancelToken::flag_cancelled(cancel) {
            break SimplexStop::Cancelled;
        }
        if clock.is_frame_expired() || pivots_rem == 0 {
            break SimplexStop::Other;
        }
        let ask = pivots_rem.min(COMPLETION_CHUNK_PIVOTS);
        let chunk_before = eng.counters();
        let req_solve = simplex_solve::Request {
            budget: simplex_solve::Budget {
                pivots: simplex_solve::Pivots::new(ask),
            },
            cutoff: None,
            bound: simplex_solve::Bound::Asked,
        };
        enum ChunkOutcome {
            Done(SimplexStop),
            BudgetMore,
        }
        let chunk_out = match eng.solve_with_cancel(req_solve, cancel) {
            Err(_) => ChunkOutcome::Done(SimplexStop::Other),
            Ok(simplex_outcome::Outcome::Infeasible(_)) => {
                ChunkOutcome::Done(SimplexStop::Infeasible)
            }
            Ok(simplex_outcome::Outcome::Unsolved(u))
                if u.cause == simplex_outcome::Cause::Cancelled =>
            {
                ChunkOutcome::Done(SimplexStop::Cancelled)
            }
            Ok(simplex_outcome::Outcome::Unsolved(u))
                if u.cause == simplex_outcome::Cause::Budget =>
            {
                ChunkOutcome::BudgetMore
            }
            Ok(simplex_outcome::Outcome::Optimal(view)) => {
                let cols_ok = sim_cols
                    .iter()
                    .map(|&id| view.status(id))
                    .collect::<Option<Vec<_>>>();
                let rows_ok = sim_rows
                    .iter()
                    .map(|&id| view.row_status(id))
                    .collect::<Option<Vec<_>>>();
                ChunkOutcome::Done(match (cols_ok, rows_ok) {
                    (Some(col_statuses), Some(row_statuses)) => SimplexStop::Optimal {
                        col_statuses,
                        row_statuses,
                    },
                    _ => SimplexStop::Retry,
                })
            }
            Ok(simplex_outcome::Outcome::Cutoff(_) | simplex_outcome::Outcome::Unsolved(_)) => {
                ChunkOutcome::Done(SimplexStop::Other)
            }
        };
        let chunk_after = eng.counters();
        solver::record_counters(clock, chunk_before, chunk_after);
        match chunk_out {
            ChunkOutcome::Done(stop) => break stop,
            ChunkOutcome::BudgetMore => {
                let took = u32::try_from(chunk_after.pivots.saturating_sub(chunk_before.pivots))
                    .unwrap_or(0);
                let deduct = if took == 0 { ask } else { took };
                pivots_rem = pivots_rem.saturating_sub(deduct);
            }
        }
    };
    let after = eng.counters();
    let pivots = after.pivots.saturating_sub(initial.pivots);

    match stop {
        SimplexStop::Infeasible => AttemptResult {
            result: completion::CompletionResult::empty(
                completion::CompletionStatus::Infeasible,
                pivots,
                0,
            ),
            retry: RetryPolicy::Done,
        },
        SimplexStop::Cancelled => AttemptResult {
            result: completion::CompletionResult::empty(
                completion::CompletionStatus::Aborted,
                pivots,
                0,
            ),
            retry: RetryPolicy::Done,
        },
        SimplexStop::Retry => AttemptResult {
            result: completion::CompletionResult::empty(
                completion::CompletionStatus::Undecided,
                pivots,
                0,
            ),
            retry: RetryPolicy::RetryStrict,
        },
        SimplexStop::Other => AttemptResult {
            result: completion::CompletionResult::empty(
                completion::CompletionStatus::Undecided,
                pivots,
                0,
            ),
            retry: RetryPolicy::Done,
        },
        SimplexStop::Optimal {
            col_statuses,
            row_statuses,
        } => {
            let Some((cont_vals, duals, ops)) = certify::reconstruct_exact_completion(
                reduced,
                (&col_statuses, &row_statuses, sim_lines),
                pricing,
                req.markowitz_limit,
                cancel,
            ) else {
                let status = if clock::CancelToken::flag_cancelled(cancel) {
                    completion::CompletionStatus::Aborted
                } else {
                    completion::CompletionStatus::Undecided
                };
                return AttemptResult {
                    result: completion::CompletionResult::empty(status, pivots, 0),
                    retry: if clock::CancelToken::flag_cancelled(cancel) {
                        RetryPolicy::Done
                    } else {
                        RetryPolicy::RetryStrict
                    },
                };
            };

            if !certify::verify_continuous_feasibility(reduced, &cont_vals) {
                return AttemptResult {
                    result: completion::CompletionResult::empty(
                        completion::CompletionStatus::Undecided,
                        pivots,
                        ops,
                    ),
                    retry: RetryPolicy::RetryStrict,
                };
            }

            let proof = if pricing == reduce::CompletionPricing::FeasibilityOnly
                || duals == reduce::DualCertification::Verified
            {
                reduce::OptimalityProof::DualVerified
            } else {
                reduce::OptimalityProof::FeasibleOnly
            };
            AttemptResult {
                result: reduce::finish_with_solution(req, reduced, cont_vals, proof, (pivots, ops)),
                retry: RetryPolicy::Done,
            }
        }
    }
}
