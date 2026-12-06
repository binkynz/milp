//! Internal solve driver lowering [`crate::model::Model`] solves onto
//! [`milp_mip::solve::LexOrchestrator`].

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use milp_core::certificate as core_certificate;
use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, invariant, raw, scale};
use milp_exact::number;
use milp_mip::config::types as config_types;
use milp_mip::node::{candidate, state};
use milp_mip::solve::{self as mip_solve, holds};
use milp_mip::{config, metrics};

use super::lazy as lazy_adapter;
use crate::{certificate, exact, exec, model, options, solve};

pub(crate) fn solve(
    mdl: &model::Model,
    opts: &options::Options,
    warm_starts: &[solve::WarmStart],
    cancel: Option<&exec::CancelToken>,
    observer: Option<&mut dyn solve::Observer>,
) -> Result<solve::Outcome, solve::SolveError> {
    run_standard(StandardRequest {
        mdl,
        opts,
        warm_starts,
        raw_pair: None,
        cancel,
        observer,
    })
}

#[cfg(feature = "mps")]
pub(crate) fn solve_with_raw(
    mdl: &model::Model,
    raw_model: Arc<raw::RawModel>,
    rescale: Arc<scale::Rescale>,
    opts: &options::Options,
    observer: Option<&mut dyn solve::Observer>,
) -> Result<solve::Outcome, solve::SolveError> {
    run_standard(StandardRequest {
        mdl,
        opts,
        warm_starts: &[],
        raw_pair: Some((raw_model, rescale)),
        cancel: None,
        observer,
    })
}

pub(crate) fn solve_certified(
    mdl: &model::Model,
    opts: &options::CertifiedOptions,
    cancel: Option<&exec::CancelToken>,
    observer: Option<&mut dyn solve::Observer>,
) -> Result<solve::Outcome, solve::SolveError> {
    if !mdl.lazy_specs().is_empty() {
        return Err(solve::SolveError::LazyUnsupportedInCertified);
    }

    let exec_core = opts.execution.to_core();
    let tree_mem =
        config_types::TreeMemoryLimit::new(opts.tree_memory.as_bytes()).map_err(|_| {
            solve::SolveError::IncompatibleOptions {
                reason: "tree_memory exceeds engine configuration bounds",
            }
        })?;
    let exec_mode = to_config_exec_mode(&opts.execution)?;
    let work_limit = match opts.budget {
        options::Budget::Unlimited => None,
        options::Budget::Ticks(ticks) => Some(ticks.get()),
    };

    let cfg = config::EngineConfig::certified_with_cap(opts.proof_memory.as_bytes())
        .with_seed(opts.seed)
        .with_execution(exec_mode)
        .with_tree_memory_limit(tree_mem)
        .with_work_limit(work_limit);

    let cancel_sources = CancelSources {
        param: cancel,
        option: opts.cancel.as_ref(),
        time_limit: opts.time_limit,
    };
    let internal_cancel = select_initial_cancel(&cancel_sources);
    let fault = Arc::new(Mutex::new(None));
    let problem = Arc::clone(mdl.base_problem());
    let solve_opts = mip_solve::SolveOptions::new()
        .with_execution(exec_core)
        .with_cancel(internal_cancel.clone());

    let (lex_out, time_fired) = execute_with_cancel(
        ExecuteEnv {
            problem: &problem,
            senses: mdl.senses(),
            rescale: None,
            cfg: &cfg,
            internal_cancel: &internal_cancel,
            fault: &fault,
        },
        &solve_opts,
        &cancel_sources,
        observer,
    )?;

    check_lazy_fault(&fault)?;
    let cert = build_certificate(mdl, &lex_out, opts.proof_memory.as_bytes());
    let outcome = translate_outcome(mdl, None, &lex_out, time_fired, Some(cert))?;

    Ok(outcome)
}

struct StandardRequest<'a, 'b> {
    mdl: &'a model::Model,
    opts: &'a options::Options,
    warm_starts: &'a [solve::WarmStart],
    raw_pair: Option<(Arc<raw::RawModel>, Arc<scale::Rescale>)>,
    cancel: Option<&'a exec::CancelToken>,
    observer: Option<&'b mut dyn solve::Observer>,
}

struct CancelSources<'a> {
    param: Option<&'a exec::CancelToken>,
    option: Option<&'a exec::CancelToken>,
    time_limit: Option<options::TimeLimit>,
}

struct ExecuteEnv<'a> {
    problem: &'a Arc<problem::MipProblem>,
    senses: &'a [model::Sense],
    rescale: Option<&'a scale::Rescale>,
    cfg: &'a config::EngineConfig,
    internal_cancel: &'a clock::CancelToken,
    fault: &'a Arc<Mutex<Option<&'static str>>>,
}

fn run_standard(request: StandardRequest<'_, '_>) -> Result<solve::Outcome, solve::SolveError> {
    let StandardRequest {
        mdl,
        opts,
        warm_starts,
        raw_pair,
        cancel,
        observer,
    } = request;

    for level_id in opts.level_overrides.keys() {
        if level_id.index() >= mdl.num_levels() {
            return Err(solve::SolveError::UnknownLevelOverride(*level_id));
        }
    }

    let exec_core = opts.runtime.execution.to_core();
    let base_cfg = build_standard_engine_config(opts)?;
    let overrides = build_level_overrides(&opts.level_overrides);

    let fault = Arc::new(Mutex::new(None));
    let cancel_sources = CancelSources {
        param: cancel,
        option: opts.runtime.cancel.as_ref(),
        time_limit: opts.limits.time_limit,
    };

    let internal_cancel = select_initial_cancel(&cancel_sources);
    let problem = if mdl.lazy_specs().is_empty() {
        Arc::clone(mdl.base_problem())
    } else {
        let families =
            lazy_adapter::FamilySpec::build_families(mdl.lazy_specs(), &fault, &internal_cancel);
        Arc::new(
            mdl.base_problem()
                .as_ref()
                .clone()
                .with_families(families)
                .map_err(|_| {
                    solve::SolveError::Invariant(solve::InvariantError::new(invariant::Error::new(
                        &"milp::solve::with_families",
                    )))
                })?,
        )
    };

    let initial_incumbent = evaluate_warm_starts(
        &problem,
        warm_starts,
        opts.strategy.warm_start_policy,
        internal_cancel.as_atomic(),
        &fault,
    )?;

    let rescale_ref = raw_pair.as_ref().map(|(_, r)| r.as_ref());
    let mut solve_opts = mip_solve::SolveOptions::new()
        .with_execution(exec_core)
        .with_cancel(internal_cancel.clone());
    if let Some((ref raw_model, ref rescale)) = raw_pair {
        solve_opts = solve_opts.with_raw(Arc::clone(raw_model), Arc::clone(rescale));
    }
    if let Some(inc) = initial_incumbent {
        solve_opts = solve_opts.with_initial_incumbent(inc);
    }
    for (lvl_id, lvl_cfg) in overrides {
        solve_opts = solve_opts.with_level_override(lvl_id, lvl_cfg);
    }

    let (lex_out, fired) = execute_with_cancel(
        ExecuteEnv {
            problem: &problem,
            senses: mdl.senses(),
            rescale: rescale_ref,
            cfg: &base_cfg,
            internal_cancel: &internal_cancel,
            fault: &fault,
        },
        &solve_opts,
        &cancel_sources,
        observer,
    )?;

    translate_outcome(mdl, rescale_ref, &lex_out, fired, None)
}

fn execute_with_cancel(
    env: ExecuteEnv<'_>,
    solve_opts: &mip_solve::SolveOptions,
    cancel_sources: &CancelSources<'_>,
    observer: Option<&mut dyn solve::Observer>,
) -> Result<(mip_solve::SolveOutcome, bool), solve::SolveError> {
    let time_fired = Arc::new(AtomicBool::new(false));
    let res = run_with_timer_and_observer(&env, solve_opts, cancel_sources, &time_fired, observer);

    check_lazy_fault(env.fault)?;
    let lex_out = res.map_err(map_lex_error)?;

    Ok((lex_out, time_fired.load(Ordering::Acquire)))
}

fn select_initial_cancel(sources: &CancelSources<'_>) -> clock::CancelToken {
    let token =
        if sources.time_limit.is_none() && !(sources.param.is_some() && sources.option.is_some()) {
            sources
                .param
                .or(sources.option)
                .map_or_else(clock::CancelToken::new, |c| c.as_core().clone())
        } else {
            clock::CancelToken::new()
        };

    if sources.param.is_some_and(exec::CancelToken::is_cancelled)
        || sources.option.is_some_and(exec::CancelToken::is_cancelled)
    {
        token.cancel();
    }

    token
}

fn run_with_timer_and_observer(
    env: &ExecuteEnv<'_>,
    solve_opts: &mip_solve::SolveOptions,
    cancel_sources: &CancelSources<'_>,
    time_fired: &Arc<AtomicBool>,
    observer: Option<&mut dyn solve::Observer>,
) -> Result<mip_solve::SolveOutcome, mip_solve::LexError> {
    let mut bridge = observer.map(|obs| ObserverBridge {
        inner: obs,
        senses: env.senses,
        rescale: env.rescale,
    });
    let dyn_obs: Option<&mut dyn mip_solve::ProgressObserver> = bridge
        .as_mut()
        .map(|b| b as &mut dyn mip_solve::ProgressObserver);

    let needs_watcher = cancel_sources.time_limit.is_some()
        || (cancel_sources.param.is_some() && cancel_sources.option.is_some());

    if !needs_watcher {
        return mip_solve::LexOrchestrator::new().solve_with_observer(
            Arc::clone(env.problem),
            env.cfg,
            solve_opts,
            dyn_obs,
        );
    }

    let state = Mutex::new(false);
    let cvar = Condvar::new();
    let deadline = cancel_sources
        .time_limit
        .map(|limit| Instant::now() + limit.as_duration());

    std::thread::scope(|scope| {
        let state_ref = &state;
        let cvar_ref = &cvar;
        let has_caller = cancel_sources.param.is_some() || cancel_sources.option.is_some();

        let _watcher = scope.spawn(move || {
            let Ok(mut done) = state_ref.lock() else {
                return;
            };
            while !*done {
                if cancel_sources
                    .param
                    .is_some_and(exec::CancelToken::is_cancelled)
                    || cancel_sources
                        .option
                        .is_some_and(exec::CancelToken::is_cancelled)
                {
                    env.internal_cancel.cancel();
                    break;
                }
                if let Some(end) = deadline {
                    let now = Instant::now();
                    if now >= end {
                        time_fired.store(true, Ordering::Release);
                        env.internal_cancel.cancel();
                        break;
                    }
                    let remaining = end.saturating_duration_since(now);
                    let wait_for = if has_caller {
                        remaining.min(Duration::from_millis(5))
                    } else {
                        remaining
                    };
                    let Ok((guard, _)) = cvar_ref.wait_timeout(done, wait_for) else {
                        return;
                    };
                    done = guard;
                } else {
                    let Ok((guard, _)) = cvar_ref.wait_timeout(done, Duration::from_millis(5))
                    else {
                        return;
                    };
                    done = guard;
                }
            }
        });

        let outcome = mip_solve::LexOrchestrator::new().solve_with_observer(
            Arc::clone(env.problem),
            env.cfg,
            solve_opts,
            dyn_obs,
        );
        if let Ok(mut done) = state.lock() {
            *done = true;
            cvar.notify_all();
        }

        outcome
    })
}

fn check_lazy_fault(fault: &Arc<Mutex<Option<&'static str>>>) -> Result<(), solve::SolveError> {
    if let Ok(mut guard) = fault.lock()
        && let Some(reason) = guard.take()
    {
        return Err(solve::SolveError::InvalidLazyCut { reason });
    }

    Ok(())
}

fn evaluate_warm_starts(
    problem: &problem::MipProblem,
    warm_starts: &[solve::WarmStart],
    policy: options::WarmStartPolicy,
    cancel: &AtomicBool,
    fault: &Arc<Mutex<Option<&'static str>>>,
) -> Result<Option<state::IncumbentState>, solve::SolveError> {
    if warm_starts.is_empty() {
        return Ok(None);
    }

    let evaluator = candidate::CandidateEvaluator::new();
    let mut clock = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let num_cols = problem.columns().len();
    let mut best: Option<state::IncumbentState> = None;

    for ws in warm_starts {
        let mut values = Vec::with_capacity(num_cols);
        for (_, col) in problem.columns().iter() {
            values.push(default_clamped_zero(col.lower(), col.upper()));
        }

        let mut bounds_ok = true;
        for &(var, val) in ws.entries() {
            let Some(col_model) = problem.columns().get(var.to_column()) else {
                return Err(solve::SolveError::InvalidWarmStart {
                    reason: "warm start references an unknown variable",
                });
            };
            if let column::Side::Finite(lo) = col_model.lower()
                && val < lo
            {
                bounds_ok = false;
            }
            if let column::Side::Finite(hi) = col_model.upper()
                && val > hi
            {
                bounds_ok = false;
            }
            if let Some(slot) = values.get_mut(var.index()) {
                *slot = val;
            }
        }

        if !bounds_ok {
            match policy {
                options::WarmStartPolicy::Strict => {
                    return Err(solve::SolveError::InvalidWarmStart {
                        reason: "warm start violates variable bounds",
                    });
                }
                options::WarmStartPolicy::IgnoreInvalid => continue,
            }
        }

        let res = evaluator.evaluate_original(
            problem,
            level::Id::new(0),
            candidate::CandidatePoint::OriginalIntegral(point::Point::new(values)),
            &mut clock,
            Some(cancel),
        );
        check_lazy_fault(fault)?;

        match res {
            candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
                let state = state::IncumbentState::from_accepted(problem, acc);
                let better = best.as_ref().is_none_or(|prev| state.rank < prev.rank);
                if better {
                    best = Some(state);
                }
            }
            candidate::EvaluationOutcome::Rejected { reason, .. } => match policy {
                options::WarmStartPolicy::Strict => {
                    return Err(solve::SolveError::InvalidWarmStart {
                        reason: describe_rejection(&reason),
                    });
                }
                options::WarmStartPolicy::IgnoreInvalid => {}
            },
            _ => match policy {
                options::WarmStartPolicy::Strict => {
                    return Err(solve::SolveError::InvalidWarmStart {
                        reason: "warm start failed verification",
                    });
                }
                options::WarmStartPolicy::IgnoreInvalid => {}
            },
        }
    }

    Ok(best)
}

fn default_clamped_zero(lower: column::Side, upper: column::Side) -> i64 {
    match (lower, upper) {
        (column::Side::Finite(lo), _) if 0 < lo => lo,
        (_, column::Side::Finite(hi)) if 0 > hi => hi,
        _ => 0,
    }
}

fn describe_rejection(reason: &candidate::RejectionReason) -> &'static str {
    match reason {
        candidate::RejectionReason::Completion(_) => {
            "warm start could not be completed to a feasible solution on continuous variables"
        }
        candidate::RejectionReason::ProblemViolation(_)
        | candidate::RejectionReason::RawViolation(_) => {
            "warm start violates model constraints or variable integrality"
        }
        candidate::RejectionReason::LazyViolated => {
            "warm start violates a registered lazy constraint family"
        }
        _ => "warm start failed exact feasibility verification",
    }
}

fn build_standard_engine_config(
    opts: &options::Options,
) -> Result<config::EngineConfig, solve::SolveError> {
    let mut cfg = match opts.strategy.heuristics {
        options::Heuristics::Off => config::EngineConfig::without_heuristics(),
        options::Heuristics::Standard => config::EngineConfig::default(),
    };
    cfg.presolve = match opts.strategy.presolve {
        options::Presolve::Enabled => config::PresolveConfig::default(),
        options::Presolve::Disabled => config::PresolveConfig::off(),
    };
    cfg.cuts = match opts.strategy.cuts {
        options::Cuts::Off => config::CutConfig::off(),
        options::Cuts::Standard => config::CutConfig::default(),
        options::Cuts::Aggressive => {
            let mut cuts = config::CutConfig::default();
            cuts.policy.family_bits = 0x1ff;
            cuts
        }
    };

    let mem_limit = config_types::TreeMemoryLimit::new(opts.limits.tree_memory.as_bytes())
        .map_err(|_| solve::SolveError::IncompatibleOptions {
            reason: "tree_memory exceeds engine configuration bounds",
        })?;
    let exec_mode = to_config_exec_mode(&opts.runtime.execution)?;
    let work_limit = match opts.limits.budget {
        options::Budget::Unlimited => None,
        options::Budget::Ticks(ticks) => Some(ticks.get()),
    };

    let pure_lp = match opts.strategy.pure_lp_dispatch {
        options::PureLpDispatch::Auto => config_types::FeatureSwitch::On,
        options::PureLpDispatch::Off => config_types::FeatureSwitch::Off,
    };

    Ok(cfg
        .with_tree_memory_limit(mem_limit)
        .with_execution(exec_mode)
        .with_work_limit(work_limit)
        .with_seed(opts.runtime.seed)
        .with_pure_lp(pure_lp))
}

fn build_level_overrides(
    overrides: &BTreeMap<model::LevelId, options::LevelOptions>,
) -> BTreeMap<level::Id, holds::LevelOptions> {
    let mut mapped = BTreeMap::new();
    for (lvl_id, lvl) in overrides {
        let mut out = holds::LevelOptions::new();
        out.resources.work_limit = lvl.budget.map(|b| match b {
            options::Budget::Unlimited => u64::MAX,
            options::Budget::Ticks(ticks) => ticks.get(),
        });
        out.resources.presolve = lvl.presolve.map(|p| match p {
            options::Presolve::Enabled => config::PresolveConfig::default(),
            options::Presolve::Disabled => config::PresolveConfig::off(),
        });
        out.resources.cuts = lvl.cuts.map(|c| match c {
            options::Cuts::Off => config::CutConfig::off(),
            options::Cuts::Standard => config::CutConfig::default(),
            options::Cuts::Aggressive => {
                let mut cuts = config::CutConfig::default();
                cuts.policy.family_bits = 0x1ff;
                cuts
            }
        });
        if let Some(h) = lvl.heuristics {
            match h {
                options::Heuristics::Off => {
                    out.search.heur = Some(config::HeurConfig::off());
                    out.search.dive = Some(config::DiveConfig::off());
                }
                options::Heuristics::Standard => {
                    out.search.heur = Some(config::HeurConfig::default());
                    out.search.dive = Some(config::DiveConfig::default());
                }
            }
        }
        mapped.insert(lvl_id.to_internal(), out);
    }

    mapped
}

fn to_config_exec_mode(
    execution: &exec::Execution,
) -> Result<config_types::ExecutionMode, solve::SolveError> {
    match execution {
        exec::Execution::Inline => Ok(config_types::ExecutionMode::Inline),
        exec::Execution::Dedicated(workers) => {
            let count = config_types::WorkerCount::new(workers.get()).map_err(|_| {
                solve::SolveError::IncompatibleOptions {
                    reason: "worker count exceeds engine bounds",
                }
            })?;
            Ok(config_types::ExecutionMode::Dedicated(count))
        }
        exec::Execution::Pool { workers, .. } => {
            let count = config_types::WorkerCount::new(workers.get()).map_err(|_| {
                solve::SolveError::IncompatibleOptions {
                    reason: "worker count exceeds engine bounds",
                }
            })?;
            Ok(config_types::ExecutionMode::Dedicated(count))
        }
    }
}

fn map_lex_error(err: mip_solve::LexError) -> solve::SolveError {
    match err {
        mip_solve::LexError::Solve(inner) => match *inner {
            mip_solve::SolveError::Exec(exec_err) => {
                solve::SolveError::Execution(exec::ExecError::from_core(exec_err))
            }
            mip_solve::SolveError::Config(_) => solve::SolveError::IncompatibleOptions {
                reason: "invalid engine configuration",
            },
            mip_solve::SolveError::Invariant(inv) => {
                solve::SolveError::Invariant(solve::InvariantError::new(inv))
            }
            _ => solve::SolveError::Invariant(solve::InvariantError::new(invariant::Error::new(
                &"milp::solve::single_level",
            ))),
        },
        _ => solve::SolveError::Invariant(solve::InvariantError::new(invariant::Error::new(
            &"milp::solve::lex",
        ))),
    }
}

fn orient_rational(
    val: &number::Rational,
    level_index: usize,
    senses: &[model::Sense],
    rescale: Option<&scale::Rescale>,
) -> exact::Rational {
    if let Some(scale_map) = rescale
        && let Ok(unscaled) = scale_map.unscale_objective(level_index, val)
    {
        return exact::Rational::from_number(unscaled);
    }
    let sense = senses
        .get(level_index)
        .copied()
        .unwrap_or(model::Sense::Minimize);
    match sense {
        model::Sense::Minimize => exact::Rational::from_number(val.clone()),
        model::Sense::Maximize => exact::Rational::from_number(val.negated()),
    }
}

fn translate_outcome(
    mdl: &model::Model,
    rescale: Option<&scale::Rescale>,
    lex_out: &mip_solve::SolveOutcome,
    time_fired: bool,
    cert: Option<certificate::Certificate>,
) -> Result<solve::Outcome, solve::SolveError> {
    let senses = mdl.senses();
    let status = map_status(lex_out.verdict());
    let stop_reason = match lex_out.stop_reason() {
        mip_solve::StopReason::Completed => solve::StopReason::Completed,
        mip_solve::StopReason::WorkLimit => solve::StopReason::WorkLimit,
        mip_solve::StopReason::MemoryLimit => solve::StopReason::MemoryLimit,
        mip_solve::StopReason::Cancelled if time_fired => solve::StopReason::TimeLimit,
        mip_solve::StopReason::Cancelled => solve::StopReason::Cancelled,
        _ => solve::StopReason::Completed,
    };

    let mut level_outcomes = Vec::with_capacity(mdl.num_levels());
    for (idx, rec) in lex_out.levels.records.iter().enumerate() {
        let final_or_level_obj = if matches!(
            rec.status.verdict,
            mip_solve::LevelVerdict::Optimal | mip_solve::LevelVerdict::Feasible
        ) {
            lex_out
                .levels
                .level_values
                .get(idx)
                .or(rec.bounds.objective_value.as_ref())
        } else {
            rec.bounds.objective_value.as_ref()
        };
        let obj = final_or_level_obj.map(|r| orient_rational(r, idx, senses, rescale));
        let bnd = rec
            .bounds
            .dual_bound
            .as_ref()
            .map(|r| orient_rational(r, idx, senses, rescale));
        let level_idx = rec.status.level.get();
        level_outcomes.push(solve::LevelOutcome {
            level: model::LevelId::from_slot(level_idx),
            status: map_status(rec.status.verdict),
            objective: obj,
            bound: bnd,
            stats: map_stats(&rec.metrics),
        });
    }
    for idx in lex_out.levels.records.len()..mdl.num_levels() {
        let slot = u32::try_from(idx).unwrap_or(u32::MAX);
        level_outcomes.push(solve::LevelOutcome {
            level: model::LevelId::from_slot(slot),
            status: solve::Status::Unknown,
            objective: None,
            bound: None,
            stats: solve::Stats::default(),
        });
    }

    let top_objective = lex_out
        .levels
        .level_values
        .first()
        .map(|r| orient_rational(r, 0, senses, rescale));
    let top_bound = lex_out
        .levels
        .dual_bounds
        .first()
        .and_then(Option::as_ref)
        .map(|r| orient_rational(r, 0, senses, rescale));
    let root_bound = lex_out
        .metrics
        .root_dual_bound()
        .map(|r| orient_rational(r, 0, senses, rescale).to_f64_lossy());

    let solution = if let Some(ref inc) = lex_out.witnesses.incumbent {
        let values: Vec<exact::Rational> = if let Some(scale_map) = rescale {
            let unscaled = scale_map
                .unscale_primal(&inc.candidate.values)
                .map_err(|_| {
                    solve::SolveError::Invariant(solve::InvariantError::new(invariant::Error::new(
                        &"milp::solve::unscale_primal",
                    )))
                })?;
            unscaled
                .into_iter()
                .map(exact::Rational::from_number)
                .collect()
        } else {
            inc.candidate
                .values
                .iter()
                .cloned()
                .map(exact::Rational::from_number)
                .collect()
        };
        Some(solve::Solution::new(values))
    } else {
        None
    };

    let ray = lex_out
        .witnesses
        .ray
        .as_ref()
        .map(|rw| translate_ray(&rw.ray, rw.level, rescale))
        .transpose()?;

    Ok(solve::Outcome {
        status,
        stop_reason,
        objective: top_objective,
        bound: top_bound,
        root_bound,
        solution,
        ray,
        levels: level_outcomes,
        stats: map_stats(&lex_out.metrics),
        certificate: cert,
    })
}

fn translate_ray(
    raw_ray: &core_certificate::Ray,
    ray_level: level::Id,
    rescale: Option<&scale::Rescale>,
) -> Result<solve::Ray, solve::SolveError> {
    let lvl = model::LevelId::from_slot(ray_level.get());
    let Some(scale_map) = rescale else {
        let entries = raw_ray
            .entries()
            .iter()
            .map(|&(col, val)| (model::Var::from_column(col), val))
            .collect();
        return Ok(solve::Ray::new(lvl, entries));
    };
    if scale_map.is_identity() {
        let entries = raw_ray
            .entries()
            .iter()
            .map(|&(col, val)| (model::Var::from_column(col), val))
            .collect();
        return Ok(solve::Ray::new(lvl, entries));
    }

    let col_count = scale_map.column_scales().len();
    let mut dense = vec![number::Rational::zero(); col_count];
    for &(col, step) in raw_ray.entries() {
        if let Some(slot) = dense.get_mut(col.slot()) {
            *slot = number::Rational::from(step);
        }
    }
    let unscaled = scale_map.unscale_integral_ray(&dense).map_err(|_| {
        solve::SolveError::Invariant(solve::InvariantError::new(invariant::Error::new(
            &"milp::solve::unscale_ray",
        )))
    })?;
    let mut entries = Vec::new();
    for (idx, entry) in unscaled.into_iter().enumerate() {
        if entry == 0 {
            continue;
        }
        let col_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
        let var = model::Var::from_slot(col_u32);
        entries.push((var, entry));
    }

    Ok(solve::Ray::new(lvl, entries))
}

fn map_status(v: mip_solve::LevelVerdict) -> solve::Status {
    match v {
        mip_solve::LevelVerdict::Optimal => solve::Status::Optimal,
        mip_solve::LevelVerdict::Infeasible => solve::Status::Infeasible,
        mip_solve::LevelVerdict::Unbounded => solve::Status::Unbounded,
        mip_solve::LevelVerdict::InfeasibleOrUnbounded => solve::Status::InfeasibleOrUnbounded,
        mip_solve::LevelVerdict::Feasible => solve::Status::Feasible,
        mip_solve::LevelVerdict::Unknown => solve::Status::Unknown,
        _ => solve::Status::Unknown,
    }
}

fn map_stats(m: &metrics::SearchMetrics) -> solve::Stats {
    solve::Stats {
        work: solve::WorkStats {
            work_units: m.total_raw(),
            epochs: m.epochs(),
        },
        tree: solve::TreeStats {
            nodes: m.nodes_processed(),
            nodes_pruned: m.nodes_pruned(),
            nodes_branched: m.nodes_branched(),
            strong_probes: m.strong_probes(),
            incumbents_found: m.incumbents_found(),
            undecided_points: 0,
        },
        cuts: solve::CutStats {
            cuts_generated: m.cuts_generated(),
            cuts_applied: m.cuts_applied(),
            conflicts_learned: m.conflicts_learned(),
        },
        gap: solve::GapStats {
            optimality_gap_ppm: m.optimality_gap_ppm(),
            root_gap_closure_ppm: m.root_gap_closure_ppm(),
        },
    }
}

fn build_certificate(
    mdl: &model::Model,
    lex_out: &mip_solve::SolveOutcome,
    cap_bytes: u64,
) -> certificate::Certificate {
    let mut cert_levels = Vec::with_capacity(mdl.num_levels());
    for idx in 0..mdl.num_levels() {
        let lvl_rec = lex_out.levels.records.get(idx);
        #[cfg(feature = "vipr")]
        let data = build_vipr_level_data(mdl.senses(), idx, lvl_rec, cap_bytes);
        #[cfg(not(feature = "vipr"))]
        let data = {
            let _ = (lvl_rec, cap_bytes);
            certificate::CertifiedLevelData {
                status: Err(certificate::UncertifiedReason::NotRequested),
            }
        };
        cert_levels.push(data);
    }

    #[cfg(feature = "vipr")]
    let ctx = Some(certificate::CertificateContext {
        problem: Arc::clone(mdl.base_problem()),
        senses: mdl.senses().to_vec(),
        names: mdl.names().to_vec(),
        cap_bytes,
    });

    certificate::Certificate::new(
        cert_levels,
        #[cfg(feature = "vipr")]
        ctx,
    )
}

#[cfg(feature = "vipr")]
fn build_vipr_level_data(
    senses: &[model::Sense],
    idx: usize,
    lvl_rec: Option<&mip_solve::LevelOutcomeRecord>,
    cap_bytes: u64,
) -> certificate::CertifiedLevelData {
    let Some(rec) = lvl_rec else {
        return certificate::CertifiedLevelData {
            status: Err(certificate::UncertifiedReason::NotProven),
            vipr_bytes: None,
            value: None,
            bound: None,
        };
    };

    let value = rec
        .bounds
        .objective_value
        .as_ref()
        .map(|r| orient_rational(r, idx, senses, None));
    let bound = rec
        .bounds
        .dual_bound
        .as_ref()
        .map(|r| orient_rational(r, idx, senses, None));

    let status = match rec.vipr_proof.as_ref() {
        Some(bytes) => {
            if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > cap_bytes {
                Err(certificate::UncertifiedReason::BudgetCapped)
            } else {
                Ok(())
            }
        }
        None => {
            if matches!(
                rec.status.verdict,
                mip_solve::LevelVerdict::Optimal | mip_solve::LevelVerdict::Infeasible
            ) {
                Err(certificate::UncertifiedReason::Internal)
            } else {
                Err(certificate::UncertifiedReason::NotProven)
            }
        }
    };

    certificate::CertifiedLevelData {
        status,
        vipr_bytes: rec.vipr_proof.clone(),
        value,
        bound,
    }
}

struct ObserverBridge<'a> {
    inner: &'a mut dyn solve::Observer,
    senses: &'a [model::Sense],
    rescale: Option<&'a scale::Rescale>,
}

impl mip_solve::ProgressObserver for ObserverBridge<'_> {
    fn on_event(&mut self, event: &mip_solve::ProgressEvent) {
        let translated = match event {
            mip_solve::ProgressEvent::LevelStarted { level } => {
                solve::ProgressEvent::LevelStarted {
                    level: model::LevelId::from_slot(level.get()),
                }
            }
            mip_solve::ProgressEvent::Incumbent {
                level,
                objective,
                work_units,
            } => solve::ProgressEvent::Incumbent {
                level: model::LevelId::from_slot(level.get()),
                objective: orient_rational(objective, level.slot(), self.senses, self.rescale),
                work_units: *work_units,
            },
            mip_solve::ProgressEvent::Bound {
                level,
                bound,
                work_units,
            } => solve::ProgressEvent::Bound {
                level: model::LevelId::from_slot(level.get()),
                bound: orient_rational(bound, level.slot(), self.senses, self.rescale),
                work_units: *work_units,
            },
            mip_solve::ProgressEvent::LevelFinished {
                level,
                verdict,
                work_units,
            } => solve::ProgressEvent::LevelFinished {
                level: model::LevelId::from_slot(level.get()),
                status: map_status(*verdict),
                work_units: *work_units,
            },
            _ => return,
        };
        self.inner.on_event(&translated);
    }
}
