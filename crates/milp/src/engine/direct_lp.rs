//! Direct pure-LP auto-dispatch bypassing branch-and-bound entirely.
//!
//! When a [`crate::model::Model`] has exclusively continuous variables, a single objective level,
//! no indicators, no lazy constraint families, and no warm starts, this module lowers the problem straight to `milp-simplex`, solves it under the caller's deterministic work
//! budget and optional wall-clock safety net, and reconstructs an exact [`crate::solve::Outcome`]
//! with `stats.nodes == 0`.

use std::sync::Arc;

use milp_core::control::{net, work};
use milp_core::lp::accounting;
use milp_core::model::{ids, problem};
use milp_search::settings as engine_settings_mod;
use milp_simplex::{
    bound as simplex_bound, coefficient as simplex_coeff, engine, outcome, presolve,
    solve as simplex_solve,
};

use crate::engine::settings as map_settings;
use crate::{exact, lp, model, options, solve};

pub(crate) enum DirectLpResult {
    Completed(Box<solve::Outcome>),
    Fallback { spent_work: u64 },
}

const PURE_LP_CHUNK_PIVOTS: u32 = 4_096;

pub(crate) fn try_solve_pure_lp(
    mdl: &model::Model,
    budget: options::Budget,
    safety_net: net::SafetyNet,
    mut observer: Option<&mut dyn solve::Observer>,
) -> DirectLpResult {
    let problem = mdl.base_problem();
    let sense = mdl
        .senses()
        .first()
        .copied()
        .unwrap_or(model::Sense::Minimize);
    let level0 = model::LevelId::from_slot(0);
    let Some(listed) = problem.objectives().level(level0.to_internal()) else {
        return DirectLpResult::Fallback { spent_work: 0 };
    };
    let Some(obj_terms) = problem
        .objectives()
        .objective(listed.objective())
        .map(|o| o.terms())
    else {
        return DirectLpResult::Fallback { spent_work: 0 };
    };
    let offset_min = listed.offset();

    let (built_lp, ids) = match problem.engine() {
        Ok(pair) => pair,
        Err(problem::Error::Unreachable) => {
            emit_terminal_events(
                &mut observer,
                level0,
                solve::Status::Infeasible,
                None,
                None,
                0,
            );
            return DirectLpResult::Completed(Box::new(assemble_simple_outcome(
                solve::Status::Infeasible,
                solve::StopReason::Completed,
                None,
                None,
                None,
                None,
                None,
                0,
            )));
        }
        Err(_) => return DirectLpResult::Fallback { spent_work: 0 },
    };

    let mut costs_min = vec![0_i64; problem.columns().len()];
    for &(col_id, coeff) in obj_terms {
        if let Some(slot) = costs_min.get_mut(col_id.slot()) {
            *slot = coeff;
        }
    }

    let weights = engine_settings_mod::Settings::default().weights;
    let tick_limit = match budget {
        options::Budget::Unlimited => u64::MAX,
        options::Budget::Ticks(ticks) => ticks.get(),
    };
    let max_total_pivots: u32 = u32::try_from(
        u64::try_from(problem.columns().len())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(problem.rows().len()).unwrap_or(u64::MAX))
            .saturating_mul(64)
            .clamp(100_000, u64::from(u32::MAX)),
    )
    .unwrap_or(u32::MAX);

    let (presolved_work, mut pivots_left) = if built_lp.rows() >= 128 && built_lp.columns() >= 128 {
        match try_solve_presolved(
            PresolvedSolveCtx {
                problem,
                ids: &ids,
                built_lp: &built_lp,
                costs_min: &costs_min,
                offset_min,
                sense,
                level0,
                weights,
                tick_limit,
                max_total_pivots,
                safety_net,
            },
            &mut observer,
        ) {
            PresolvedOutcome::Completed(outcome) => return DirectLpResult::Completed(outcome),
            PresolvedOutcome::Fallback {
                spent_work,
                pivots_left,
            } => (spent_work, pivots_left),
        }
    } else {
        (0, max_total_pivots)
    };

    let mut simplex_engine =
        engine::Engine::new(Arc::new(built_lp), lp::equilibrated_simplex_settings());
    if let Some(obj_id) = ids.objective(listed.objective())
        && simplex_engine.activate(obj_id).is_err()
    {
        return DirectLpResult::Fallback {
            spent_work: presolved_work,
        };
    }

    let Some(active_cols) = build_active_cols(problem, &ids, &simplex_engine) else {
        return DirectLpResult::Fallback {
            spent_work: presolved_work,
        };
    };

    let initial_counters = simplex_engine.counters();
    let mut work_units = presolved_work;

    loop {
        if safety_net.fired() {
            emit_terminal_events(
                &mut observer,
                level0,
                solve::Status::Unknown,
                None,
                None,
                work_units,
            );
            return DirectLpResult::Completed(Box::new(assemble_simple_outcome(
                solve::Status::Unknown,
                solve::StopReason::TimeLimit,
                None,
                None,
                None,
                None,
                None,
                work_units,
            )));
        }
        if work_units >= tick_limit || pivots_left == 0 {
            emit_terminal_events(
                &mut observer,
                level0,
                solve::Status::Unknown,
                None,
                None,
                work_units,
            );
            return DirectLpResult::Completed(Box::new(assemble_simple_outcome(
                solve::Status::Unknown,
                solve::StopReason::WorkLimit,
                None,
                None,
                None,
                None,
                None,
                work_units,
            )));
        }

        let before = simplex_engine.counters();
        let ask = PURE_LP_CHUNK_PIVOTS.min(pivots_left);
        let Ok(solved) = simplex_engine.solve(simplex_solve::Request {
            budget: simplex_solve::Budget {
                pivots: simplex_solve::Pivots::new(ask),
            },
            cutoff: None,
            bound: simplex_solve::Bound::Asked,
        }) else {
            return DirectLpResult::Fallback {
                spent_work: work_units,
            };
        };
        let step_result = match solved {
            outcome::Outcome::Infeasible(_) => StepResult::Infeasible,
            outcome::Outcome::Optimal(view) => {
                let approx_root = {
                    let raw = view.objective() + offset_min as f64;
                    match sense {
                        model::Sense::Minimize => raw,
                        model::Sense::Maximize => -raw,
                    }
                };
                match build_row_views(problem, &ids) {
                    Some(row_views) => {
                        let evaluated = lp::evaluate_optimal_exact(
                            &view,
                            &active_cols,
                            &row_views,
                            &costs_min,
                            offset_min,
                            sense,
                            lp::NeedDuals::No,
                        );
                        StepResult::Optimal(approx_root, Box::new(evaluated))
                    }
                    None => StepResult::Fallback,
                }
            }
            outcome::Outcome::Unsolved(unsolved) if unsolved.cause == outcome::Cause::Budget => {
                StepResult::Budget
            }
            outcome::Outcome::Cutoff(_) | outcome::Outcome::Unsolved(_) => StepResult::Fallback,
        };
        let after = simplex_engine.counters();
        work_units = presolved_work.saturating_add(lp_work_units(initial_counters, after, weights));
        let actual_pivots =
            u32::try_from(after.pivots.saturating_sub(before.pivots)).unwrap_or(u32::MAX);
        let deduct = if matches!(step_result, StepResult::Budget) && actual_pivots == 0 {
            ask.max(1)
        } else {
            actual_pivots
        };
        pivots_left = pivots_left.saturating_sub(deduct);

        match step_result {
            StepResult::Infeasible => {
                emit_terminal_events(
                    &mut observer,
                    level0,
                    solve::Status::Infeasible,
                    None,
                    None,
                    work_units,
                );
                return DirectLpResult::Completed(Box::new(assemble_simple_outcome(
                    solve::Status::Infeasible,
                    solve::StopReason::Completed,
                    None,
                    None,
                    None,
                    None,
                    None,
                    work_units,
                )));
            }
            StepResult::Optimal(approx_root, evaluated) => match *evaluated {
                lp::EvaluatedView::Optimal(opt) => {
                    emit_terminal_events(
                        &mut observer,
                        level0,
                        solve::Status::Optimal,
                        Some(&opt.objective),
                        Some(&opt.bound),
                        work_units,
                    );
                    return DirectLpResult::Completed(Box::new(assemble_simple_outcome(
                        solve::Status::Optimal,
                        solve::StopReason::Completed,
                        Some(opt.objective),
                        Some(opt.bound),
                        Some(approx_root),
                        Some(solve::Solution::new(opt.primals)),
                        None,
                        work_units,
                    )));
                }
                lp::EvaluatedView::Unbounded { ray, primals } => {
                    let status = match primals.is_some() {
                        true => solve::Status::Unbounded,
                        false => solve::Status::InfeasibleOrUnbounded,
                    };
                    let objective = primals.as_ref().map(|vals| {
                        let min_val = costs_min.iter().zip(vals).fold(
                            num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                                offset_min,
                            )),
                            |acc, (&c, v)| {
                                if c == 0 {
                                    acc
                                } else {
                                    acc + v.to_big()
                                        * num_rational::BigRational::from_integer(
                                            num_bigint::BigInt::from(c),
                                        )
                                }
                            },
                        );
                        map_settings::orient_value(exact::Rational::from_big(min_val), sense)
                    });
                    let solve_ray = solve::Ray::new(
                        level0,
                        ray.into_iter()
                            .map(|(slot, v)| (model::Var::from_slot(slot), v))
                            .collect(),
                    );
                    emit_terminal_events(
                        &mut observer,
                        level0,
                        status,
                        objective.as_ref(),
                        None,
                        work_units,
                    );
                    return DirectLpResult::Completed(Box::new(assemble_simple_outcome(
                        status,
                        solve::StopReason::Completed,
                        objective,
                        None,
                        Some(approx_root),
                        primals.map(solve::Solution::new),
                        Some(solve_ray),
                        work_units,
                    )));
                }
                lp::EvaluatedView::Infeasible(_) => {
                    emit_terminal_events(
                        &mut observer,
                        level0,
                        solve::Status::Infeasible,
                        None,
                        None,
                        work_units,
                    );
                    return DirectLpResult::Completed(Box::new(assemble_simple_outcome(
                        solve::Status::Infeasible,
                        solve::StopReason::Completed,
                        None,
                        None,
                        None,
                        None,
                        None,
                        work_units,
                    )));
                }
                lp::EvaluatedView::Unsolved => {
                    return DirectLpResult::Fallback {
                        spent_work: work_units,
                    };
                }
            },
            StepResult::Budget => {
                if pivots_left == 0 {
                    emit_terminal_events(
                        &mut observer,
                        level0,
                        solve::Status::Unknown,
                        None,
                        None,
                        work_units,
                    );
                    return DirectLpResult::Completed(Box::new(assemble_simple_outcome(
                        solve::Status::Unknown,
                        solve::StopReason::WorkLimit,
                        None,
                        None,
                        None,
                        None,
                        None,
                        work_units,
                    )));
                }
                continue;
            }
            StepResult::Fallback => {
                return DirectLpResult::Fallback {
                    spent_work: work_units,
                };
            }
        }
    }
}

fn emit_terminal_events(
    observer: &mut Option<&mut dyn solve::Observer>,
    level: model::LevelId,
    status: solve::Status,
    incumbent: Option<&exact::Rational>,
    bound: Option<&exact::Rational>,
    work_units: u64,
) {
    let Some(obs) = observer.as_deref_mut() else {
        return;
    };
    obs.on_event(&solve::ProgressEvent::LevelStarted { level });
    if let Some(objective) = incumbent {
        obs.on_event(&solve::ProgressEvent::Incumbent {
            level,
            objective: objective.clone(),
            work_units,
        });
    }
    if let Some(bnd) = bound {
        obs.on_event(&solve::ProgressEvent::Bound {
            level,
            bound: bnd.clone(),
            work_units,
        });
    }
    obs.on_event(&solve::ProgressEvent::LevelFinished {
        level,
        status,
        work_units,
    });
}

enum StepResult {
    Infeasible,
    Optimal(f64, Box<lp::EvaluatedView>),
    Budget,
    Fallback,
}

struct PresolvedSolveCtx<'a> {
    problem: &'a problem::MipProblem,
    ids: &'a ids::EngineIds,
    built_lp: &'a milp_simplex::model::Model,
    costs_min: &'a [i64],
    offset_min: i128,
    sense: model::Sense,
    level0: model::LevelId,
    weights: work::Weights,
    tick_limit: u64,
    max_total_pivots: u32,
    safety_net: net::SafetyNet,
}

enum PresolvedOutcome {
    Completed(Box<solve::Outcome>),
    Fallback { spent_work: u64, pivots_left: u32 },
}

fn approx_offset(offset_min: i128, presolve_offset: i128) -> f64 {
    offset_min.checked_add(presolve_offset).map_or_else(
        || (offset_min as f64) + (presolve_offset as f64),
        |sum| sum as f64,
    )
}

fn try_solve_presolved(
    ctx: PresolvedSolveCtx<'_>,
    observer: &mut Option<&mut dyn solve::Observer>,
) -> PresolvedOutcome {
    let fallback_unused = PresolvedOutcome::Fallback {
        spent_work: 0,
        pivots_left: ctx.max_total_pivots,
    };
    let presolved = match presolve::presolve(ctx.built_lp) {
        presolve::Outcome::Infeasible => {
            emit_terminal_events(
                observer,
                ctx.level0,
                solve::Status::Infeasible,
                None,
                None,
                0,
            );
            return PresolvedOutcome::Completed(Box::new(assemble_simple_outcome(
                solve::Status::Infeasible,
                solve::StopReason::Completed,
                None,
                None,
                None,
                None,
                None,
                0,
            )));
        }
        presolve::Outcome::Presolved(p) => p,
        _ => return fallback_unused,
    };

    if presolved.model().columns() >= ctx.built_lp.columns()
        && presolved.model().rows() >= ctx.built_lp.rows()
    {
        return fallback_unused;
    }

    let orig_cols: Vec<lp::ActiveCol> = ctx
        .problem
        .columns()
        .iter()
        .filter_map(|(col_id, listed)| {
            let eng_col = ctx.ids.column(col_id)?;
            Some(lp::ActiveCol {
                id: eng_col,
                lower: listed.lower().finite().unwrap_or(0),
                upper: listed.upper().finite().unwrap_or(0),
                free_lower: listed.lower().is_free(),
                free_upper: listed.upper().is_free(),
            })
        })
        .collect();
    if orig_cols.len() != ctx.problem.columns().len() {
        return fallback_unused;
    }
    let Some(orig_rows) = build_row_views(ctx.problem, ctx.ids) else {
        return fallback_unused;
    };

    if presolved.model().columns() == 0 && presolved.model().rows() == 0 {
        let Some(opt) = lp::postsolve_and_verify_presolved(
            presolved.stack(),
            &[],
            &exact::Rational::zero(),
            lp::OriginalLp {
                cols: &orig_cols,
                rows: &orig_rows,
                costs_min: ctx.costs_min,
                offset_min: ctx.offset_min,
                sense: ctx.sense,
            },
        ) else {
            return fallback_unused;
        };
        let approx_root = {
            let raw = approx_offset(ctx.offset_min, presolved.stack().objective_offset());
            match ctx.sense {
                model::Sense::Minimize => raw,
                model::Sense::Maximize => -raw,
            }
        };
        emit_terminal_events(
            observer,
            ctx.level0,
            solve::Status::Optimal,
            Some(&opt.objective),
            Some(&opt.bound),
            0,
        );
        return PresolvedOutcome::Completed(Box::new(assemble_simple_outcome(
            solve::Status::Optimal,
            solve::StopReason::Completed,
            Some(opt.objective),
            Some(opt.bound),
            Some(approx_root),
            Some(solve::Solution::new(opt.primals)),
            None,
            0,
        )));
    }

    let red_cols: Vec<lp::ActiveCol> = presolved
        .reduced_columns()
        .iter()
        .map(|c| lp::ActiveCol {
            id: c.id,
            lower: c.bounds.lower(),
            upper: c.bounds.upper(),
            free_lower: c.steering.lower,
            free_upper: c.steering.upper,
        })
        .collect();
    let red_rows: Vec<lp::RowView<'_>> = presolved
        .reduced_rows()
        .iter()
        .map(|r| lp::RowView {
            id: r.id,
            terms: lp::RowTerms::Simplex(&r.terms),
            range: r.range,
        })
        .collect();
    let red_costs: Vec<i64> = presolved
        .reduced_columns()
        .iter()
        .map(|c| c.cost.map_or(0, simplex_coeff::Coefficient::get))
        .collect();
    let mut red_engine = engine::Engine::new(
        Arc::new(presolved.model().clone()),
        lp::equilibrated_simplex_settings(),
    );
    let initial_counters = red_engine.counters();
    let mut work_units = 0_u64;
    let mut pivots_left = ctx.max_total_pivots;

    loop {
        if ctx.safety_net.fired() {
            emit_terminal_events(
                observer,
                ctx.level0,
                solve::Status::Unknown,
                None,
                None,
                work_units,
            );
            return PresolvedOutcome::Completed(Box::new(assemble_simple_outcome(
                solve::Status::Unknown,
                solve::StopReason::TimeLimit,
                None,
                None,
                None,
                None,
                None,
                work_units,
            )));
        }
        if work_units >= ctx.tick_limit || pivots_left == 0 {
            emit_terminal_events(
                observer,
                ctx.level0,
                solve::Status::Unknown,
                None,
                None,
                work_units,
            );
            return PresolvedOutcome::Completed(Box::new(assemble_simple_outcome(
                solve::Status::Unknown,
                solve::StopReason::WorkLimit,
                None,
                None,
                None,
                None,
                None,
                work_units,
            )));
        }

        let before = red_engine.counters();
        let ask = PURE_LP_CHUNK_PIVOTS.min(pivots_left);
        let Ok(solved) = red_engine.solve(simplex_solve::Request {
            budget: simplex_solve::Budget {
                pivots: simplex_solve::Pivots::new(ask),
            },
            cutoff: None,
            bound: simplex_solve::Bound::Asked,
        }) else {
            let after = red_engine.counters();
            let spent_work = lp_work_units(initial_counters, after, ctx.weights);
            let actual_pivots =
                u32::try_from(after.pivots.saturating_sub(before.pivots)).unwrap_or(u32::MAX);
            return PresolvedOutcome::Fallback {
                spent_work,
                pivots_left: pivots_left.saturating_sub(actual_pivots),
            };
        };
        enum RedStep {
            Infeasible,
            Optimal(f64, Box<lp::EvaluatedView>),
            Budget,
            Fallback,
        }
        let step = match solved {
            outcome::Outcome::Infeasible(_) => RedStep::Infeasible,
            outcome::Outcome::Optimal(view) => {
                let approx_root = {
                    let raw = (view.objective() * (presolved.stack().objective_gcd() as f64))
                        + approx_offset(ctx.offset_min, presolved.stack().objective_offset());
                    match ctx.sense {
                        model::Sense::Minimize => raw,
                        model::Sense::Maximize => -raw,
                    }
                };
                let evaluated = lp::evaluate_optimal_exact(
                    &view,
                    &red_cols,
                    &red_rows,
                    &red_costs,
                    0,
                    model::Sense::Minimize,
                    lp::NeedDuals::No,
                );
                RedStep::Optimal(approx_root, Box::new(evaluated))
            }
            outcome::Outcome::Unsolved(u) if u.cause == outcome::Cause::Budget => RedStep::Budget,
            outcome::Outcome::Cutoff(_) | outcome::Outcome::Unsolved(_) => RedStep::Fallback,
        };
        let after = red_engine.counters();
        work_units = lp_work_units(initial_counters, after, ctx.weights);
        let actual_pivots =
            u32::try_from(after.pivots.saturating_sub(before.pivots)).unwrap_or(u32::MAX);
        let deduct = if matches!(step, RedStep::Budget) && actual_pivots == 0 {
            ask.max(1)
        } else {
            actual_pivots
        };
        pivots_left = pivots_left.saturating_sub(deduct);

        match step {
            RedStep::Infeasible => {
                emit_terminal_events(
                    observer,
                    ctx.level0,
                    solve::Status::Infeasible,
                    None,
                    None,
                    work_units,
                );
                return PresolvedOutcome::Completed(Box::new(assemble_simple_outcome(
                    solve::Status::Infeasible,
                    solve::StopReason::Completed,
                    None,
                    None,
                    None,
                    None,
                    None,
                    work_units,
                )));
            }
            RedStep::Optimal(approx_root, evaluated) => match *evaluated {
                lp::EvaluatedView::Optimal(red_opt) => {
                    let Some(opt) = lp::postsolve_and_verify_presolved(
                        presolved.stack(),
                        &red_opt.primals,
                        &red_opt.objective,
                        lp::OriginalLp {
                            cols: &orig_cols,
                            rows: &orig_rows,
                            costs_min: ctx.costs_min,
                            offset_min: ctx.offset_min,
                            sense: ctx.sense,
                        },
                    ) else {
                        return PresolvedOutcome::Fallback {
                            spent_work: work_units,
                            pivots_left,
                        };
                    };
                    emit_terminal_events(
                        observer,
                        ctx.level0,
                        solve::Status::Optimal,
                        Some(&opt.objective),
                        Some(&opt.bound),
                        work_units,
                    );
                    return PresolvedOutcome::Completed(Box::new(assemble_simple_outcome(
                        solve::Status::Optimal,
                        solve::StopReason::Completed,
                        Some(opt.objective),
                        Some(opt.bound),
                        Some(approx_root),
                        Some(solve::Solution::new(opt.primals)),
                        None,
                        work_units,
                    )));
                }
                lp::EvaluatedView::Infeasible(_) => {
                    emit_terminal_events(
                        observer,
                        ctx.level0,
                        solve::Status::Infeasible,
                        None,
                        None,
                        work_units,
                    );
                    return PresolvedOutcome::Completed(Box::new(assemble_simple_outcome(
                        solve::Status::Infeasible,
                        solve::StopReason::Completed,
                        None,
                        None,
                        None,
                        None,
                        None,
                        work_units,
                    )));
                }
                lp::EvaluatedView::Unbounded { .. } | lp::EvaluatedView::Unsolved => {
                    return PresolvedOutcome::Fallback {
                        spent_work: work_units,
                        pivots_left,
                    };
                }
            },
            RedStep::Budget => {
                if pivots_left == 0 {
                    emit_terminal_events(
                        observer,
                        ctx.level0,
                        solve::Status::Unknown,
                        None,
                        None,
                        work_units,
                    );
                    return PresolvedOutcome::Completed(Box::new(assemble_simple_outcome(
                        solve::Status::Unknown,
                        solve::StopReason::WorkLimit,
                        None,
                        None,
                        None,
                        None,
                        None,
                        work_units,
                    )));
                }
            }
            RedStep::Fallback => {
                return PresolvedOutcome::Fallback {
                    spent_work: work_units,
                    pivots_left,
                };
            }
        }
    }
}

fn build_active_cols(
    problem: &problem::MipProblem,
    ids: &ids::EngineIds,
    eng: &engine::Engine,
) -> Option<Vec<lp::ActiveCol>> {
    let mut out = Vec::with_capacity(problem.columns().len());
    for (col_id, listed) in problem.columns().iter() {
        let eng_col = ids.column(col_id)?;
        let active = eng.bounds(simplex_bound::Target::Column(eng_col))?;
        out.push(lp::ActiveCol {
            id: eng_col,
            lower: active.lower(),
            upper: active.upper(),
            free_lower: listed.lower().is_free(),
            free_upper: listed.upper().is_free(),
        });
    }

    Some(out)
}

fn build_row_views<'a>(
    problem: &'a problem::MipProblem,
    ids: &ids::EngineIds,
) -> Option<Vec<lp::RowView<'a>>> {
    let mut out = Vec::with_capacity(problem.rows().len());
    for (row_id, listed) in problem.rows().iter() {
        let eng_row = ids.row(row_id)?;
        out.push(lp::RowView {
            id: eng_row,
            terms: lp::RowTerms::Core(listed.terms()),
            range: listed.range(),
        });
    }

    Some(out)
}

fn lp_work_units(
    before: milp_simplex::counter::Counters,
    after: milp_simplex::counter::Counters,
    weights: work::Weights,
) -> u64 {
    let diff = accounting::Counted::between(before, after);
    let units = weights
        .engine(diff.touched(), 0, 0)
        .add(weights.correction(diff.corrected()))
        .get();

    units.max(diff.pivots())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper constructing a single-level Outcome with zero B&B nodes"
)]
fn assemble_simple_outcome(
    status: solve::Status,
    stop_reason: solve::StopReason,
    objective: Option<exact::Rational>,
    bound: Option<exact::Rational>,
    root_bound: Option<f64>,
    solution: Option<solve::Solution>,
    ray: Option<solve::Ray>,
    work_units: u64,
) -> solve::Outcome {
    let level_outcome = solve::LevelOutcome {
        level: model::LevelId::from_slot(0),
        status,
        objective: objective.clone(),
        bound: bound.clone(),
    };

    solve::Outcome::from_parts(solve::OutcomeParts {
        status,
        stop_reason,
        objective,
        bound,
        root_bound,
        solution,
        ray,
        levels: vec![level_outcome],
        stats: solve::Stats {
            work_units,
            nodes: 0,
            undecided_points: 0,
        },
        certificate: None,
    })
}
