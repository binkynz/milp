//! Internal solve driver lowering [`crate::model::Model`] solves onto
//! [`milp_mip::solve::LexOrchestrator`].

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, invariant, raw, scale};
use milp_mip::config;
use milp_mip::config::types as config_types;
use milp_mip::node::{candidate, state};
use milp_mip::solve::{self as mip_solve, holds};

use super::{lazy as lazy_adapter, translate};
use crate::{exec, model, options, solve};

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
    if let Some(rs) = mdl.rescale()
        && !rs.is_identity()
    {
        return Err(solve::SolveError::IncompatibleOptions {
            reason: "certified solving requires unscaled integer coordinates, objective coefficients, and offsets",
        });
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
        options::Budget::Units(units) => Some(units.get()),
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
    let rescale_ref = mdl.rescale().map(Arc::as_ref);
    let mut solve_opts = mip_solve::SolveOptions::new()
        .with_execution(exec_core)
        .with_cancel(internal_cancel.clone());
    if let Some(rs) = mdl.rescale() {
        solve_opts = solve_opts.with_rescale(Arc::clone(rs));
    }

    let (lex_out, timeout) = execute_with_cancel(
        ExecuteEnv {
            problem: &problem,
            senses: mdl.senses(),
            rescale: rescale_ref,
            cfg: &cfg,
            internal_cancel: &internal_cancel,
            fault: &fault,
        },
        &solve_opts,
        &cancel_sources,
        observer,
    )?;

    check_lazy_fault(&fault)?;
    let cert = translate::build_certificate(mdl, &lex_out, opts.proof_memory.as_bytes());
    let outcome = translate::translate_outcome(mdl, rescale_ref, &lex_out, timeout, Some(cert))?;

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
        let families = lazy_adapter::FamilySpec::build_families(
            mdl.lazy_specs(),
            mdl.rescale().cloned(),
            &fault,
            &internal_cancel,
        );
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
        mdl.rescale().map(Arc::as_ref),
        warm_starts,
        opts.strategy.warm_start_policy,
        internal_cancel.as_atomic(),
        &fault,
    )?;

    let effective_rescale = raw_pair.as_ref().map(|(_, r)| r).or_else(|| mdl.rescale());
    let rescale_ref = effective_rescale.map(Arc::as_ref);
    let mut solve_opts = mip_solve::SolveOptions::new()
        .with_execution(exec_core)
        .with_cancel(internal_cancel.clone());
    if let Some((ref raw_model, ref rescale)) = raw_pair {
        solve_opts = solve_opts.with_raw(Arc::clone(raw_model), Arc::clone(rescale));
    } else if let Some(rescale) = mdl.rescale() {
        solve_opts = solve_opts.with_rescale(Arc::clone(rescale));
    }
    if let Some(inc) = initial_incumbent {
        solve_opts = solve_opts.with_initial_incumbent(inc);
    }
    for (lvl_id, lvl_cfg) in overrides {
        solve_opts = solve_opts.with_level_override(lvl_id, lvl_cfg);
    }

    let (lex_out, timeout) = execute_with_cancel(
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

    translate::translate_outcome(mdl, rescale_ref, &lex_out, timeout, None)
}

fn execute_with_cancel(
    env: ExecuteEnv<'_>,
    solve_opts: &mip_solve::SolveOptions,
    cancel_sources: &CancelSources<'_>,
    observer: Option<&mut dyn solve::Observer>,
) -> Result<(mip_solve::SolveOutcome, translate::TimeoutState), solve::SolveError> {
    let time_fired = Arc::new(AtomicBool::new(false));
    let res = run_with_timer_and_observer(&env, solve_opts, cancel_sources, &time_fired, observer);

    check_lazy_fault(env.fault)?;
    let lex_out = res.map_err(translate::map_lex_error)?;
    let timeout = if time_fired.load(Ordering::Acquire) {
        translate::TimeoutState::Fired
    } else {
        translate::TimeoutState::NotFired
    };

    Ok((lex_out, timeout))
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
    let mut bridge = observer.map(|obs| translate::ObserverBridge {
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
    rescale: Option<&scale::Rescale>,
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
            let scaled_val = match rescale.and_then(|rs| rs.column_scales().get(var.index())) {
                Some(col_scale) if col_scale.as_ratio_i128() != Some((1, 1)) => {
                    let scale_i128 =
                        col_scale
                            .as_i128()
                            .ok_or(solve::SolveError::InvalidWarmStart {
                                reason: "warm start value overflowed scaled variable bounds",
                            })?;
                    let prod = i128::from(val).checked_mul(scale_i128).ok_or(
                        solve::SolveError::InvalidWarmStart {
                            reason: "warm start value overflowed scaled variable bounds",
                        },
                    )?;
                    i64::try_from(prod).map_err(|_| solve::SolveError::InvalidWarmStart {
                        reason: "warm start value overflowed scaled variable bounds",
                    })?
                }
                _ => val,
            };
            if let column::Side::Finite(lo) = col_model.lower()
                && scaled_val < lo
            {
                bounds_ok = false;
            }
            if let column::Side::Finite(hi) = col_model.upper()
                && scaled_val > hi
            {
                bounds_ok = false;
            }
            if let Some(slot) = values.get_mut(var.index()) {
                *slot = scaled_val;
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
                let better = best.as_ref().is_none_or(|prev| state.is_better_than(prev));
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
    cfg.relaxation.presolve = match opts.strategy.presolve {
        options::Presolve::Enabled => config::PresolveConfig::default(),
        options::Presolve::Disabled => config::PresolveConfig::off(),
    };
    cfg.relaxation.cuts = match opts.strategy.cuts {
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
        options::Budget::Units(units) => Some(units.get()),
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
            options::Budget::Units(units) => units.get(),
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
        out.unsettled_exact = match lvl.unsettled_exact {
            options::UnsettledExactPolicy::Stop => holds::UnsettledExactPolicy::Stop,
            options::UnsettledExactPolicy::DropHold => holds::UnsettledExactPolicy::DropHold,
        };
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
