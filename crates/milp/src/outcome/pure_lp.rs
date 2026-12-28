//! Dispatch of pure linear programs solved through [`model::BuiltModel::solve`] onto the exact
//! [`lp::LpSolver`] path with [`lp::LpMethod::Auto`] method selection (presolve, simplex/barrier,
//! and exact reconstruction from the final basis), so a continuous single-level model uses the
//! shared LP engine (note that `LpSolver::solve()` itself defaults to `Dual`).
//!
//! The LP result maps onto the MIP [`outcome::Outcome`] vocabulary: an exactly verified optimum is
//! `Optimal`, a proven infeasible or unbounded LP keeps its status (with the recession ray), and
//! an unsettled solve is `Unknown` with the work-limit, cancellation, time-limit, or `Aborted`
//! (engine fault) reason.

use milp_core::scale;

use crate::{exact, exec, lp, model, options, outcome};

/// Caller options that apply to a pure-LP solve.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureLpRoute {
    work_limit: Option<options::WorkUnits>,
    presolve: lp::LpPresolve,
    seed: u64,
}

impl PureLpRoute {
    /// Returns the route for `built` when it is a pure LP (called only for uncertified solves),
    /// keeping the tighter of the global and level-0 work limits (node and solution limits do not
    /// bind an LP) and honoring `Presolve::Off` when requested.
    pub(crate) fn for_model(built: &model::BuiltModel, opts: &options::Options) -> Option<Self> {
        if !built.is_pure_lp() {
            return None;
        }
        let lvl0 = opts.level_overrides.get(&model::LevelId::from_slot(0));
        let level_work = lvl0
            .and_then(|lvl| lvl.limits.as_ref())
            .and_then(|l| l.work);
        let work_limit = match (opts.limits.work, level_work) {
            (Some(a), Some(b)) => Some(if b.get() < a.get() { b } else { a }),
            (a, b) => a.or(b),
        };
        let emphasis = lvl0.and_then(|lvl| lvl.emphasis).unwrap_or(opts.emphasis);
        let presolve = match emphasis {
            options::Emphasis::Minimal
            | options::Emphasis::Custom {
                presolve: options::Presolve::Off,
                ..
            } => lp::LpPresolve::Off,
            _ => lp::LpPresolve::Auto,
        };
        Some(Self {
            work_limit,
            presolve,
            seed: opts.seed.get(),
        })
    }
}

/// Solves pure-LP `built` under `route` on `execution`, observing `cancel`; `timed_out` reports
/// whether a cancellation came from the wall-clock limit.
pub(crate) fn solve(
    built: &model::BuiltModel,
    route: PureLpRoute,
    execution: &exec::Execution,
    cancel: &exec::CancelToken,
    timed_out: impl Fn() -> bool,
    observer: Option<&mut dyn outcome::Observer>,
) -> Result<outcome::Outcome, outcome::SolveError> {
    let lp_err = |e: lp::LpError| outcome::SolveError::InvalidOptions {
        detail: e.to_string(),
    };
    let mut solver = lp::LpSolver::from_built(built).map_err(lp_err)?;
    solver.set_execution(execution);
    let mut lp_opts = lp::LpOptions::new()
        .with_method(lp::LpMethod::Auto)
        .with_presolve(route.presolve)
        .with_duals(lp::LpDuals::Skip)
        .with_cancel(cancel.clone());
    lp_opts.work_limit = route.work_limit;
    lp_opts.seed = route.seed;
    let sol = solver.solve_with(&lp_opts).map_err(lp_err)?;
    let num_orig = built
        .core_problem()
        .rescale()
        .map_or(built.num_vars(), scale::Rescale::num_original_columns);
    let out = map_solution(num_orig, &sol, timed_out)?;

    if let Some(obs) = observer {
        let level = model::LevelId::from_slot(0);
        let work_units = sol.work_units();
        let stopped_by_work_limit = matches!(
            &out,
            outcome::Outcome::Unknown(u) if u.reason() == outcome::StopReason::WorkLimit
        );
        if !stopped_by_work_limit
            && let Some(bound) = out.levels().first().and_then(|lvl| lvl.dual_bound.as_ref())
        {
            obs.on_event(&outcome::ProgressEvent::DualBoundImproved {
                level,
                dual_bound: bound.clone(),
                work_units,
            });
        }
        if let Some(obj) = out.objective() {
            obs.on_event(&outcome::ProgressEvent::IncumbentAccepted {
                level,
                objective: obj.clone(),
                work_units,
            });
        }
        if let Some(lvl) = out.levels().first() {
            obs.on_event(&outcome::ProgressEvent::LevelSettled {
                outcome: lvl.clone(),
            });
        }
    }

    Ok(out)
}

fn lp_stats(sol: &lp::LpSolution) -> outcome::Stats {
    let work_units = sol.work_units();
    outcome::Stats {
        lp_solves: 1,
        simplex_pivots: sol.pivots(),
        work_units,
        phases: outcome::PhaseWork {
            root: outcome::RootPhaseWork {
                root_lp: work_units,
                ..outcome::RootPhaseWork::default()
            },
            lp: outcome::LpWorkBreakdown {
                node_lp_work_units: work_units,
                ..outcome::LpWorkBreakdown::default()
            },
            ..outcome::PhaseWork::default()
        },
        ..outcome::Stats::default()
    }
}

fn map_solution(
    num_vars: usize,
    sol: &lp::LpSolution,
    timed_out: impl Fn() -> bool,
) -> Result<outcome::Outcome, outcome::SolveError> {
    let level = model::LevelId::from_slot(0);
    let work_units = sol.work_units();
    let stats = lp_stats(sol);
    let level_outcome =
        |status, objective: Option<&exact::Rational>, dual_bound| outcome::LevelOutcome {
            level,
            status,
            objective: objective.cloned(),
            dual_bound,
            hold: outcome::LevelHold::None,
            nodes: 0,
            work_units,
        };

    match (sol.status(), sol.objective()) {
        (lp::Status::Optimal, Some(obj)) => {
            if sol.primals().len() < num_vars {
                return Err(outcome::SolveError::InvalidOptions {
                    detail: format!(
                        "pure-LP solution returned {} values for {num_vars} variables",
                        sol.primals().len()
                    ),
                });
            }
            let values = sol.primals().iter().take(num_vars).cloned().collect();
            Ok(outcome::Outcome::Optimal(outcome::Optimal {
                objectives: vec![obj.clone()],
                solution: outcome::Solution::new(values),
                levels: vec![level_outcome(
                    outcome::LevelStatus::Optimal,
                    Some(obj),
                    Some(obj.clone()),
                )],
                stats,
                certificate: None,
            }))
        }
        (lp::Status::Infeasible, _) => Ok(outcome::Outcome::Infeasible(outcome::Infeasible {
            level: Some(level),
            ray: None,
            levels: vec![level_outcome(outcome::LevelStatus::Infeasible, None, None)],
            stats,
            certificate: None,
        })),
        (lp::Status::Unbounded, _) => {
            let ray = match sol.ray() {
                Some(r) => convert_ray_entries(
                    level,
                    r.entries()
                        .iter()
                        .copied()
                        .filter(|&(var, _)| var.index() < num_vars)
                        .map(|(var, step)| (var.index(), step)),
                )?,
                None => None,
            };
            Ok(outcome::Outcome::Unbounded(outcome::Unbounded {
                level: Some(level),
                ray,
                base_solution: None,
                levels: vec![level_outcome(outcome::LevelStatus::Unbounded, None, None)],
                stats,
                certificate: None,
            }))
        }
        _ => {
            let reason = match sol.stop_reason() {
                Some(outcome::StopReason::Cancelled) if timed_out() => {
                    outcome::StopReason::TimeLimit
                }
                Some(
                    reason @ (outcome::StopReason::WorkLimit | outcome::StopReason::Cancelled),
                ) => reason,
                _ => outcome::StopReason::Aborted,
            };
            let dual_bound = sol.safe_dual_bound().cloned();
            Ok(outcome::Outcome::Unknown(outcome::Unknown {
                reason,
                dual_bound: dual_bound.clone(),
                ray: None,
                levels: vec![level_outcome(
                    outcome::LevelStatus::Unknown,
                    None,
                    dual_bound,
                )],
                stats,
                certificate: None,
            }))
        }
    }
}

fn convert_ray_entries(
    level: model::LevelId,
    entries: impl IntoIterator<Item = (usize, i128)>,
) -> Result<Option<outcome::Ray>, outcome::SolveError> {
    let mut out = Vec::new();
    for (idx, step) in entries {
        if step == 0 {
            continue;
        }
        let slot = u32::try_from(idx).map_err(|_| outcome::SolveError::InvalidOptions {
            detail: format!("pure-LP ray variable index {idx} exceeds u32::MAX"),
        })?;
        out.push((model::Var::from_slot(slot), step));
    }

    Ok((!out.is_empty()).then(|| outcome::Ray::new(level, out)))
}

#[cfg(test)]
mod tests {
    use milp_exact::number;

    use crate::{lp, model, outcome};

    #[test]
    fn short_primal_vector_on_optimal_returns_invalid_options() {
        let raw = milp_lp::LpSolution::optimal_primals_only(
            number::Rational::from(0),
            vec![number::Rational::from(1)],
            0,
            0,
        );
        let sol = lp::LpSolution::from_lp(raw);
        let err = super::map_solution(2, &sol, || false).expect_err("short primal rejected");
        assert!(matches!(err, outcome::SolveError::InvalidOptions { .. }));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn ray_index_exceeding_u32_returns_error_instead_of_truncating() {
        let level = model::LevelId::from_slot(0);
        let too_large = usize::try_from(u64::from(u32::MAX) + 1).expect("fits in 64-bit usize");
        let err = super::convert_ray_entries(level, [(0, 1), (too_large, 2)])
            .expect_err("overflowing ray index rejected");
        assert!(matches!(err, outcome::SolveError::InvalidOptions { .. }));
    }
}
