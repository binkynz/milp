//! Internal execution driver coordinating policies, time-limit watchdog, lazy adapters, warm
//! starts, and outcome translation.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use milp_core::{clock, util};
use milp_exact::number;
use milp_search as mip_search;
use milp_search::SolveDriver as _;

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

    if let Some(cert) = opts.certification {
        validate_certification_model(built)?;
        return dispatch(built, opts, Some(cert), warm_starts, cancel, observer, None);
    }

    dispatch(built, opts, None, warm_starts, cancel, observer, None)
}

pub(crate) fn solve_with_ablation(
    built: &model::BuiltModel,
    opts: &options::Options,
    ablation: &milp_model::ablation::AblationOverrides,
    cancel: Option<&exec::CancelToken>,
    observer: Option<&mut dyn outcome::Observer>,
) -> Result<outcome::Outcome, outcome::SolveError> {
    for &lvl in opts.level_overrides.keys() {
        if lvl.index() >= built.num_levels() {
            return Err(outcome::SolveError::UnknownLevel(lvl));
        }
    }

    if let Some(cert) = opts.certification {
        validate_certification_model(built)?;
        return dispatch(
            built,
            opts,
            Some(cert),
            &[],
            cancel,
            observer,
            Some(ablation),
        );
    }

    dispatch(built, opts, None, &[], cancel, observer, Some(ablation))
}

pub(crate) fn solve_certified(
    built: &model::BuiltModel,
    opts: &options::Options,
    cancel: Option<&exec::CancelToken>,
    observer: Option<&mut dyn outcome::Observer>,
) -> Result<outcome::Outcome, outcome::SolveError> {
    for &lvl in opts.level_overrides.keys() {
        if lvl.index() >= built.num_levels() {
            return Err(outcome::SolveError::UnknownLevel(lvl));
        }
    }
    validate_certification_model(built)?;

    let cert = opts.certification.unwrap_or_default();
    dispatch(built, opts, Some(cert), &[], cancel, observer, None)
}

fn validate_certification_model(built: &model::BuiltModel) -> Result<(), outcome::SolveError> {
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

    Ok(())
}

fn dispatch(
    built: &model::BuiltModel,
    opts: &options::Options,
    cert: Option<options::Certification>,
    warm_starts: &[outcome::WarmStart],
    cancel: Option<&exec::CancelToken>,
    observer: Option<&mut dyn outcome::Observer>,
    ablation: Option<&milp_model::ablation::AblationOverrides>,
) -> Result<outcome::Outcome, outcome::SolveError> {
    let derived = options::derive::derive_policies(opts, cert.as_ref()).map_err(|e| {
        outcome::SolveError::InvalidOptions {
            detail: e.to_string(),
        }
    })?;
    let pure_lp = if cert.is_some() {
        None
    } else {
        pure_lp::PureLpRoute::for_model(built, opts)
    };

    run_solve(
        SolveInput {
            built,
            mip_policy: &derived.mip,
            level_policies: derived.level_policies,
            execution: &opts.execution,
            warm_starts,
            time_limit: opts.limits.time,
            cancel_param: cancel,
            cancel_opt: opts.cancel.as_ref(),
            cert_cap_bytes: cert.map(|c| c.proof_memory.as_bytes()),
            pure_lp,
            ablation,
        },
        observer,
    )
}

struct SolveInput<'a> {
    built: &'a model::BuiltModel,
    mip_policy: &'a milp_model::policy::MipPolicy,
    level_policies: Vec<(
        milp_core::problem::objective::LevelId,
        milp_model::policy::MipPolicy,
    )>,
    execution: &'a exec::Execution,
    warm_starts: &'a [outcome::WarmStart],
    time_limit: Option<options::TimeLimit>,
    cancel_param: Option<&'a exec::CancelToken>,
    cancel_opt: Option<&'a exec::CancelToken>,
    cert_cap_bytes: Option<u64>,
    /// Set when the model is a pure LP solved on the exact LP path instead of the MIP search.
    pure_lp: Option<pure_lp::PureLpRoute>,
    ablation: Option<&'a milp_model::ablation::AblationOverrides>,
}

fn run_solve(
    input: SolveInput<'_>,
    observer: Option<&mut dyn outcome::Observer>,
) -> Result<outcome::Outcome, outcome::SolveError> {
    let prob_arc = input.built.core_problem();
    let scaled_starts = scale_warm_starts(prob_arc, input.built.num_vars(), input.warm_starts)?;

    let mut external_tokens = Vec::with_capacity(2);
    if let Some(tok) = input.cancel_param {
        external_tokens.push(tok.as_core().clone());
    }
    if let Some(tok) = input.cancel_opt {
        external_tokens.push(tok.as_core().clone());
    }
    let deadline = input
        .time_limit
        .and_then(|limit| Instant::now().checked_add(limit.as_duration()));
    let watchdog = util::TimeoutWatchdog::spawn(
        input.time_limit.map(options::TimeLimit::as_duration),
        &external_tokens,
    )
    .map_err(|err| {
        outcome::SolveError::Execution(exec::ExecError::SpawnFailed {
            index: 0,
            reason: err.to_string(),
        })
    })?;
    let internal_cancel = watchdog.token().clone();
    let fault = Arc::new(Mutex::new(None::<String>));

    let problem_owned = build_problem_with_lazy(
        prob_arc,
        input.built.lazy_callbacks(),
        &fault,
        internal_cancel.clone(),
    )?;
    let prob_ref = problem_owned.as_ref().unwrap_or(prob_arc.as_ref());

    if let Some(route) = input.pure_lp {
        let lp_cancel = exec::CancelToken::from_core(internal_cancel);
        return pure_lp::solve(
            input.built,
            route,
            input.execution,
            &lp_cancel,
            || {
                !external_tokens.iter().any(clock::CancelToken::is_cancelled)
                    && deadline.is_some_and(|dl| Instant::now() >= dl)
            },
            observer,
        );
    }

    let mut req =
        mip_search::SearchRequest::new(prob_ref, input.mip_policy, input.execution.to_core())
            .with_cancel(Some(&internal_cancel))
            .with_initial_starts(&scaled_starts)
            .with_level_overrides(input.level_policies);
    if let Some(ablation) = input.ablation {
        req = req.with_ablation(ablation.clone());
    }

    let level_to_objective: Vec<usize> = prob_ref
        .objectives()
        .levels()
        .map(|(_, lvl)| lvl.objective().slot())
        .collect();
    let mut bridge = ObserverBridge {
        inner: observer,
        rescale: prob_ref.rescale(),
        senses: input.built.senses(),
        level_to_objective: &level_to_objective,
        translation_error: None,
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
    if let Some(err) = bridge.translation_error {
        return Err(err);
    }

    let timeout_state = current_timeout_state(&external_tokens, deadline);
    translate::translate_outcome(
        input.built,
        &raw_outcome,
        timeout_state,
        input.cert_cap_bytes,
    )
}

fn scale_warm_starts(
    prob: &milp_core::problem::Problem,
    num_vars: usize,
    warm_starts: &[outcome::WarmStart],
) -> Result<Vec<Vec<number::Rational>>, outcome::SolveError> {
    let mut scaled_starts = Vec::with_capacity(warm_starts.len());
    for ws in warm_starts {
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
        let start = match prob.rescale() {
            Some(rs) => {
                let mut full = rs.scale_primal(&raw_rats).map_err(|_| {
                    outcome::SolveError::InvalidWarmStart {
                        expected: num_vars,
                        actual: vals.len(),
                    }
                })?;
                if prob.columns().len() > full.len() {
                    full.resize(prob.columns().len(), number::Rational::from(0_i128));
                }
                full
            }
            None => raw_rats,
        };
        scaled_starts.push(start);
    }

    Ok(scaled_starts)
}

fn build_problem_with_lazy(
    prob_arc: &Arc<milp_core::problem::Problem>,
    lazy_callbacks: &[model::RegisteredLazy],
    fault: &Arc<Mutex<Option<String>>>,
    cancel: clock::CancelToken,
) -> Result<Option<milp_core::problem::Problem>, outcome::SolveError> {
    if lazy_callbacks.is_empty() {
        return Ok(None);
    }
    let rescale_arc = prob_arc.rescale().cloned().map(Arc::new);
    let families = lazy_adapter::build_families(lazy_callbacks, rescale_arc, fault, cancel);
    let with_fam = (**prob_arc).clone().with_families(families).map_err(|_| {
        outcome::SolveError::InvalidOptions {
            detail: String::from("lazy callback column validation failed"),
        }
    })?;

    Ok(Some(with_fam))
}

fn current_timeout_state(
    external_tokens: &[clock::CancelToken],
    deadline: Option<Instant>,
) -> translate::TimeoutState {
    let external_cancelled = external_tokens.iter().any(clock::CancelToken::is_cancelled);
    if !external_cancelled && deadline.is_some_and(|dl| Instant::now() >= dl) {
        translate::TimeoutState::Fired
    } else {
        translate::TimeoutState::NotFired
    }
}

struct ObserverBridge<'obs, 'prob> {
    inner: Option<&'obs mut dyn outcome::Observer>,
    rescale: Option<&'prob milp_core::scale::Rescale>,
    senses: &'prob [model::Sense],
    level_to_objective: &'prob [usize],
    translation_error: Option<outcome::SolveError>,
}

impl mip_search::SearchObserver for ObserverBridge<'_, '_> {
    fn on_event(&mut self, event: &mip_search::SearchEvent) {
        if self.translation_error.is_some() {
            return;
        }
        if let Some(obs) = self.inner.as_deref_mut() {
            match translate::translate_event(
                event,
                self.rescale,
                self.senses,
                self.level_to_objective,
            ) {
                Ok(Some(public_ev)) => obs.on_event(&public_ev),
                Ok(None) => {}
                Err(err) => {
                    self.translation_error = Some(err);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::objective;
    use milp_core::{raw, scale};
    use milp_exact::number;
    use milp_search as mip_search;
    use milp_search::SearchObserver as _;

    use crate::{model, outcome};

    #[test]
    fn observer_bridge_latches_first_translation_error() {
        let bad_scale = scale::Rescale::new(
            vec![number::Rational::one()],
            vec![scale::ObjectiveRescale::new(
                raw::RawSense::Minimize,
                number::Rational::zero(),
                number::Rational::zero(),
            )],
        );
        let senses = [model::Sense::Minimize];
        let level_to_objective = [0_usize];
        let mut seen = 0_usize;
        let mut obs = outcome::FnObserver::new(|_| seen = seen.saturating_add(1));
        let mut bridge = super::ObserverBridge {
            inner: Some(&mut obs),
            rescale: Some(&bad_scale),
            senses: &senses,
            level_to_objective: &level_to_objective,
            translation_error: None,
        };

        let first_err = mip_search::SearchEvent::DualBoundImproved {
            level: objective::LevelId::new(0),
            bound: number::Rational::from(1),
            cumulative_sub_ticks: 0,
        };
        let second_err = mip_search::SearchEvent::DualBoundImproved {
            level: objective::LevelId::new(1),
            bound: number::Rational::from(2),
            cumulative_sub_ticks: 0,
        };
        let valid_ev = mip_search::SearchEvent::StageEntered {
            stage: mip_search::DriverStage::Presolve,
            level: objective::LevelId::new(0),
        };

        bridge.on_event(&first_err);
        let first_msg = match &bridge.translation_error {
            Some(outcome::SolveError::InvalidOptions { detail }) => detail.clone(),
            other => panic!("expected InvalidOptions, got {other:?}"),
        };

        // Subsequent failing or valid events must neither overwrite the error nor notify observer.
        bridge.on_event(&second_err);
        bridge.on_event(&valid_ev);
        let latched = bridge.translation_error;

        assert_eq!(seen, 0);
        assert!(matches!(
            latched,
            Some(outcome::SolveError::InvalidOptions { detail }) if detail == first_msg
        ));
    }
}
