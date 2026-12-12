//! Internal execution driver coordinating policies, time-limit watchdog, lazy adapters, warm
//! starts, and outcome translation.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use milp_core::clock;
use milp_exact::number;
use milp_mip::search as mip_search;
use milp_mip::search::SolveDriver as _;

use crate::outcome::{lazy as lazy_adapter, pure_lp, translate};
use crate::{exec, model, options, outcome};

pub(crate) fn solve(
    built: &model::BuiltModel,
    opts: &options::Options,
    warm_starts: &[outcome::WarmStart],
    cancel: Option<&exec::CancelToken>,
    observer: Option<&mut dyn outcome::Observer>,
) -> Result<outcome::Outcome, outcome::SolveError> {
    for &lvl in opts.level_overrides.keys() {
        if lvl.index() >= built.num_levels() {
            return Err(outcome::SolveError::UnknownLevel(lvl));
        }
    }

    let derived =
        options::derive_policies(opts, None).map_err(|e| outcome::SolveError::InvalidOptions {
            detail: e.to_string(),
        })?;
    let execution = opts.parallelism.to_execution();

    run_solve(
        SolveInput {
            built,
            mip_policy: &derived.mip,
            level_policies: derived.level_policies,
            execution,
            warm_starts,
            time_limit: opts.time_limit,
            cancel_param: cancel,
            cancel_opt: opts.cancel.as_ref(),
            cert_cap_bytes: None,
            pure_lp: pure_lp::PureLpRoute::for_model(built, opts),
        },
        observer,
    )
}

pub(crate) fn solve_certified(
    built: &model::BuiltModel,
    opts: &options::CertifiedOptions,
    cancel: Option<&exec::CancelToken>,
    observer: Option<&mut dyn outcome::Observer>,
) -> Result<outcome::Outcome, outcome::SolveError> {
    if !built.lazy_callbacks().is_empty() {
        return Err(outcome::SolveError::UnsupportedForCertification {
            reason: "certified solving does not support dynamic lazy callbacks",
        });
    }
    if let Some(rs) = built.core_problem().rescale()
        && !rs.is_identity()
    {
        return Err(outcome::SolveError::UnsupportedForCertification {
            reason: "certified solving requires unscaled integer coordinates, coefficients, and Minimize senses",
        });
    }

    let derived =
        options::derive_policies(&options::Options::default(), Some(opts)).map_err(|e| {
            outcome::SolveError::InvalidOptions {
                detail: e.to_string(),
            }
        })?;
    let execution = opts.parallelism.to_execution();

    run_solve(
        SolveInput {
            built,
            mip_policy: &derived.mip,
            level_policies: derived.level_policies,
            execution,
            warm_starts: &[],
            time_limit: opts.time_limit,
            cancel_param: cancel,
            cancel_opt: opts.cancel.as_ref(),
            cert_cap_bytes: Some(opts.proof_memory.as_bytes()),
            pure_lp: None,
        },
        observer,
    )
}

struct SolveInput<'a> {
    built: &'a model::BuiltModel,
    mip_policy: &'a milp_mip::policy::MipPolicy,
    level_policies: Vec<(
        milp_core::problem::objective::LevelId,
        milp_mip::policy::MipPolicy,
    )>,
    execution: exec::Execution,
    warm_starts: &'a [outcome::WarmStart],
    time_limit: Option<options::TimeLimit>,
    cancel_param: Option<&'a exec::CancelToken>,
    cancel_opt: Option<&'a exec::CancelToken>,
    cert_cap_bytes: Option<u64>,
    /// Set when the model is a pure LP solved on the exact LP path instead of the MIP search.
    pure_lp: Option<pure_lp::PureLpRoute>,
}

fn run_solve(
    input: SolveInput<'_>,
    observer: Option<&mut dyn outcome::Observer>,
) -> Result<outcome::Outcome, outcome::SolveError> {
    let prob_arc = input.built.core_problem();
    let num_vars = input.built.num_vars();

    let mut scaled_starts: Vec<Vec<number::Rational>> = Vec::with_capacity(input.warm_starts.len());
    for ws in input.warm_starts {
        let vals = ws.values();
        if vals.len() != num_vars {
            return Err(outcome::SolveError::InvalidWarmStart {
                expected: num_vars,
                actual: vals.len(),
            });
        }
        let raw_rats: Vec<number::Rational> = vals
            .iter()
            .cloned()
            .map(crate::exact::Rational::into_number)
            .collect();
        let start = match prob_arc.rescale() {
            Some(rs) => {
                let mut full = rs.scale_primal(&raw_rats).map_err(|_| {
                    outcome::SolveError::InvalidWarmStart {
                        expected: num_vars,
                        actual: vals.len(),
                    }
                })?;
                if prob_arc.columns().len() > full.len() {
                    full.resize(prob_arc.columns().len(), number::Rational::from(0_i128));
                }
                full
            }
            None => raw_rats,
        };
        scaled_starts.push(start);
    }

    let internal_cancel = exec::CancelToken::new();
    // Propagate pre-cancelled caller tokens synchronously before spawning WatchdogGuard
    // so the solver never executes pre-LP heuristics or LP work before the background poll wakes.
    if input
        .cancel_param
        .is_some_and(exec::CancelToken::is_cancelled)
        || input
            .cancel_opt
            .is_some_and(exec::CancelToken::is_cancelled)
    {
        internal_cancel.cancel();
    }
    let fault = Arc::new(Mutex::new(None::<String>));

    let problem_owned = if input.built.lazy_callbacks().is_empty() {
        None
    } else {
        let rescale_arc = prob_arc.rescale().cloned().map(Arc::new);
        let families = lazy_adapter::build_families(
            input.built.lazy_callbacks(),
            rescale_arc,
            &fault,
            internal_cancel.as_core().clone(),
        );
        let with_fam = (**prob_arc).clone().with_families(families).map_err(|_| {
            outcome::SolveError::InvalidOptions {
                detail: String::from("lazy callback column validation failed"),
            }
        })?;
        Some(with_fam)
    };
    let prob_ref = problem_owned.as_ref().unwrap_or(prob_arc.as_ref());

    let needs_watchdog =
        input.time_limit.is_some() || input.cancel_param.is_some() || input.cancel_opt.is_some();
    let timeout_flag = Arc::new(AtomicBool::new(false));
    let _watchdog = if needs_watchdog {
        Some(WatchdogGuard::spawn(
            internal_cancel.as_core().clone(),
            Arc::clone(&timeout_flag),
            input.time_limit.map(options::TimeLimit::as_duration),
            input.cancel_param.cloned(),
            input.cancel_opt.cloned(),
        ))
    } else {
        None
    };

    if let Some(route) = input.pure_lp {
        return pure_lp::solve(
            input.built,
            route,
            &internal_cancel,
            || timeout_flag.load(Ordering::Acquire),
            observer,
        );
    }

    let req = mip_search::SearchRequest::new(prob_ref, input.mip_policy, input.execution.to_core())
        .with_cancel(Some(internal_cancel.as_core()))
        .with_initial_starts(&scaled_starts)
        .with_level_overrides(input.level_policies);

    let rescale_opt = prob_ref.rescale();
    let senses = input.built.senses();
    let mut bridge = ObserverBridge {
        inner: observer,
        rescale: rescale_opt,
        senses,
    };

    let mut driver = mip_search::KernelSearchDriver::new();
    let raw_outcome = driver
        .solve(req, &mut bridge)
        .map_err(translate::map_search_error)?;

    if let Ok(mut guard) = fault.lock()
        && let Some(reason) = guard.take()
    {
        return Err(outcome::SolveError::InvalidLazyCut { reason });
    }

    let timeout_state = if timeout_flag.load(Ordering::Acquire) {
        translate::TimeoutState::Fired
    } else {
        translate::TimeoutState::NotFired
    };

    translate::translate_outcome(
        input.built,
        &raw_outcome,
        timeout_state,
        input.cert_cap_bytes,
    )
}

struct ObserverBridge<'obs, 'prob> {
    inner: Option<&'obs mut dyn outcome::Observer>,
    rescale: Option<&'prob milp_core::scale::Rescale>,
    senses: &'prob [model::Sense],
}

impl mip_search::SearchObserver for ObserverBridge<'_, '_> {
    fn on_event(&mut self, event: &mip_search::SearchEvent) {
        if let Some(obs) = self.inner.as_deref_mut()
            && let Some(public_ev) = translate::translate_event(event, self.rescale, self.senses)
        {
            obs.on_event(&public_ev);
        }
    }
}

struct WatchdogGuard {
    done: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<thread::JoinHandle<()>>,
}

impl WatchdogGuard {
    fn spawn(
        target: clock::CancelToken,
        timeout_fired: Arc<AtomicBool>,
        time_limit: Option<Duration>,
        cancel_a: Option<exec::CancelToken>,
        cancel_b: Option<exec::CancelToken>,
    ) -> Self {
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let done_bg = Arc::clone(&done);
        let handle = thread::Builder::new()
            .name(String::from("milp-watchdog"))
            .spawn(move || {
                let deadline = time_limit.map(|d| Instant::now() + d);
                let has_external = cancel_a.is_some() || cancel_b.is_some();
                let (lock, cvar) = &*done_bg;
                let Ok(mut guard) = lock.lock() else {
                    return;
                };
                while !*guard {
                    if cancel_a
                        .as_ref()
                        .is_some_and(exec::CancelToken::is_cancelled)
                        || cancel_b
                            .as_ref()
                            .is_some_and(exec::CancelToken::is_cancelled)
                    {
                        target.cancel();
                        break;
                    }
                    if let Some(dl) = deadline {
                        let now = Instant::now();
                        if now >= dl {
                            timeout_fired.store(true, Ordering::Release);
                            target.cancel();
                            break;
                        }
                        let rem = dl.saturating_duration_since(now);
                        let step = if has_external {
                            rem.min(Duration::from_millis(5))
                        } else {
                            rem
                        };
                        let Ok((next_guard, _)) = cvar.wait_timeout(guard, step) else {
                            break;
                        };
                        guard = next_guard;
                    } else {
                        let Ok((next_guard, _)) =
                            cvar.wait_timeout(guard, Duration::from_millis(5))
                        else {
                            break;
                        };
                        guard = next_guard;
                    }
                }
            })
            .ok();

        Self { done, handle }
    }
}

impl Drop for WatchdogGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.done;
        if let Ok(mut guard) = lock.lock() {
            *guard = true;
            cvar.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
