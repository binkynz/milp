//! Continuous completion simplex solve orchestration and strict-tolerance fallback.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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

struct AttemptResult {
    result: completion::CompletionResult,
    retry: bool,
}

pub(crate) fn run_completion(
    req: &completion::CompletionRequest<'_>,
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> completion::CompletionResult {
    if is_cancelled(cancel) {
        return completion::CompletionResult::empty(completion::CompletionStatus::Aborted, 0, 0);
    }

    let reduced = match reduce::reduce_problem(req) {
        Ok(r) => r,
        Err(status) => return completion::CompletionResult::empty(status, 0, 0),
    };
    let priced = reduced.cont_costs.iter().any(|&c| c != 0);

    if reduced.continuous.is_empty() {
        return reduce::finish_zero_continuous(req, &reduced);
    }

    if !priced {
        let zero_cand: Vec<number::Rational> = reduced
            .continuous
            .iter()
            .map(|c| {
                let lo = if c.free_lower { None } else { Some(c.lower) };
                let hi = if c.free_upper { None } else { Some(c.upper) };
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
            return reduce::finish_with_solution(req, &reduced, zero_cand, true, (0, 0));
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
        (req, priced, cap),
        clock,
        cancel,
    );
    if first.retry && !is_cancelled(cancel) && !clock.is_frame_expired() {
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
            (req, priced, cap),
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
    (req, priced, cap): (&completion::CompletionRequest<'_>, bool, u32),
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> AttemptResult {
    let mut eng = simplex_engine::Engine::new(Arc::clone(model), settings);
    let initial = eng.counters();
    let mut pivots_rem = cap;

    let stop = loop {
        if is_cancelled(cancel) {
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
            retry: false,
        },
        SimplexStop::Cancelled => AttemptResult {
            result: completion::CompletionResult::empty(
                completion::CompletionStatus::Aborted,
                pivots,
                0,
            ),
            retry: false,
        },
        SimplexStop::Retry => AttemptResult {
            result: completion::CompletionResult::empty(
                completion::CompletionStatus::Undecided,
                pivots,
                0,
            ),
            retry: true,
        },
        SimplexStop::Other => AttemptResult {
            result: completion::CompletionResult::empty(
                completion::CompletionStatus::Undecided,
                pivots,
                0,
            ),
            retry: false,
        },
        SimplexStop::Optimal {
            col_statuses,
            row_statuses,
        } => {
            let Some((cont_vals, duals_ok, ops)) = certify::reconstruct_exact_completion(
                reduced,
                (&col_statuses, &row_statuses, sim_lines),
                priced,
                req.markowitz_limit,
                cancel,
            ) else {
                let status = if is_cancelled(cancel) {
                    completion::CompletionStatus::Aborted
                } else {
                    completion::CompletionStatus::Undecided
                };
                return AttemptResult {
                    result: completion::CompletionResult::empty(status, pivots, 0),
                    retry: !is_cancelled(cancel),
                };
            };

            if !certify::verify_continuous_feasibility(reduced, &cont_vals) {
                return AttemptResult {
                    result: completion::CompletionResult::empty(
                        completion::CompletionStatus::Undecided,
                        pivots,
                        ops,
                    ),
                    retry: true,
                };
            }

            AttemptResult {
                result: reduce::finish_with_solution(
                    req,
                    reduced,
                    cont_vals,
                    !priced || duals_ok,
                    (pivots, ops),
                ),
                retry: false,
            }
        }
    }
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}
