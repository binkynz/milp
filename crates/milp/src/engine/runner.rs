//! End-to-end solve runner driving pure-LP auto-dispatch and `milp_search::lex::session::Session`
//! from validated facade options, warm starts, observers, lazy families, and VIPR certificate
//! extraction.

use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use milp_core::control::{self, budget as internal_budget, job, memory, net, work};
use milp_core::invariant;
use milp_core::model::{column, level, problem};
use milp_core::presolve::settings as presolve_settings;
use milp_core::space::{self, hold, lazy as core_lazy, point};
use milp_search::certificate::manifest::levelled;
use milp_search::formation::{self, pipeline};
use milp_search::heur::{candidate, evaluator};
use milp_search::ledger::kept;
use milp_search::lex::{self, component, session, split};
use milp_search::portfolio::method;
use milp_search::settings as engine_settings_mod;
use milp_search::state;

use crate::engine::{
    cert, direct_lp, lazy, observer, oracle, polish, settings as map_settings, unbounded,
};
use crate::{certificate, model, options, solve};

pub(crate) type FacadeComponent =
    component::Component<'static, formation::Layered<oracle::Accepting>, oracle::Ranker>;

pub(crate) struct Runner;

impl Runner {
    pub(crate) fn solve(
        mdl: &model::Model,
        opts: &options::Options,
        warm_starts: &[solve::WarmStart],
        mut caller_observer: Option<&mut dyn solve::Observer>,
    ) -> Result<solve::Outcome, solve::SolveError> {
        for &lvl in opts.level_overrides.keys() {
            if lvl.index() >= mdl.num_levels() {
                return Err(solve::SolveError::UnknownLevelOverride(lvl));
            }
        }
        if mdl.num_levels() > 1
            && opts.level_overrides.values().any(|ov| {
                ov.budget.is_some()
                    || ov.presolve.is_some()
                    || ov.cuts.is_some()
                    || ov.heuristics.is_some()
            })
        {
            return Err(solve::SolveError::IncompatibleOptions {
                reason: "per-level option overrides are not supported on multi-level models",
            });
        }
        let effective = map_settings::apply_overrides(mdl, opts);

        // Auto-dispatch pure linear programs directly to `milp-simplex` with zero B&B overhead.
        let mut prior_work = 0_u64;
        if mdl.is_pure_lp() && warm_starts.is_empty() {
            let safety_net = Self::safety_net(effective.time_limit);
            let direct_result = match caller_observer.as_mut() {
                Some(obs) => direct_lp::try_solve_pure_lp(
                    mdl,
                    effective.budget,
                    safety_net,
                    Some(&mut **obs),
                ),
                None => direct_lp::try_solve_pure_lp(mdl, effective.budget, safety_net, None),
            };
            match direct_result {
                direct_lp::DirectLpResult::Completed(lp_outcome) => return Ok(*lp_outcome),
                direct_lp::DirectLpResult::Fallback { spent_work } => {
                    prior_work = spent_work;
                }
            }
        }

        let engine_settings = map_settings::build_settings(&effective, None);
        let plan = SolvePlan {
            engine_settings,
            budget: effective.budget,
            time_limit: effective.time_limit,
            tree_memory: effective.tree_memory,
            heuristics: effective.heuristics,
            cert_cap: None,
            prior_work,
        };
        let warm = WarmStarts {
            entries: warm_starts,
            policy: effective.warm_start_policy,
        };

        Self::execute(mdl, plan, warm, caller_observer)
    }

    pub(crate) fn solve_certified(
        mdl: &model::Model,
        opts: &options::CertifiedOptions,
        caller_observer: Option<&mut dyn solve::Observer>,
    ) -> Result<solve::Outcome, solve::SolveError> {
        if !mdl.lazy_specs().is_empty() {
            return Err(solve::SolveError::LazyUnsupportedInCertified);
        }
        let cap = memory::Bytes::new(opts.proof_memory.as_bytes());
        let base_opts = options::Options {
            budget: opts.budget,
            time_limit: opts.time_limit,
            tree_memory: opts.tree_memory,
            presolve: options::Presolve::Disabled,
            cuts: options::Cuts::Off,
            heuristics: options::Heuristics::Off,
            warm_start_policy: options::WarmStartPolicy::Strict,
            ..options::Options::default()
        };
        let engine_settings = map_settings::build_settings(&base_opts, Some(cap));
        let plan = SolvePlan {
            engine_settings,
            budget: opts.budget,
            time_limit: opts.time_limit,
            tree_memory: opts.tree_memory,
            heuristics: options::Heuristics::Off,
            cert_cap: Some(cap),
            prior_work: 0,
        };
        let warm = WarmStarts {
            entries: &[],
            policy: options::WarmStartPolicy::Strict,
        };

        Self::execute(mdl, plan, warm, caller_observer)
    }

    fn execute(
        mdl: &model::Model,
        plan: SolvePlan,
        warm_starts: WarmStarts<'_>,
        caller_observer: Option<&mut dyn solve::Observer>,
    ) -> Result<solve::Outcome, solve::SolveError> {
        let fault = lazy::LazyFault::default();
        let problem = attach_families(mdl, &fault)?;
        let resolved_budget = map_settings::resolve_budget(plan.budget);
        let tree_bytes = memory::Bytes::new(plan.tree_memory.as_bytes());
        let job = job::Job::new(resolved_budget.limit, Some(tree_bytes));
        let prior_units = work::Units::new(plan.prior_work);
        if plan.prior_work > 0 {
            job.charge(prior_units);
        }
        let safety_net = Self::safety_net(plan.time_limit);

        let active_context = oracle::ActiveContext::new(level::Id::new(0));
        let undecided = oracle::Undecided::default();
        let level_count = mdl.num_levels();

        let (mut components, setup_work) = build_components(
            mdl,
            &problem,
            &plan,
            &resolved_budget,
            &warm_starts,
            &SessionCollaborators {
                job: &job,
                safety_net,
                context: &active_context,
                undecided: &undecided,
                fault: &fault,
            },
        )?;

        let level_plans = build_level_plans(level_count);
        let rules = oracle::Rules::new(Arc::clone(&problem));
        let mut bridge_observer = observer::SolveObserver::new(
            observer::SolveSpec {
                problem: Arc::clone(&problem),
                senses: mdl.senses(),
            },
            observer::SolveHooks {
                context: active_context,
                fault: fault.clone(),
                job: job.clone(),
                net: safety_net,
                observer: caller_observer,
            },
            level_count,
        );
        let session_end = session::Session::new(
            &rules,
            &level_plans,
            session::SessionConfig {
                budget: resolved_budget.planned,
                remaining: resolved_budget.planned.less(setup_work.add(prior_units)),
                slice: plan.engine_settings.slice,
                schedule: plan.engine_settings.schedule,
                ties: plan.engine_settings.ties.allowance(),
            },
            safety_net,
            &job,
        )
        .run(&mut components, Some(&mut bridge_observer))
        .map_err(|err| Self::map_session_error(&fault, err))?;

        if let Some(reason) = fault.reason() {
            return Err(solve::SolveError::InvalidLazyCut { reason });
        }

        let mut collected = bridge_observer.into_collected();
        let extracted = Self::extract_post_session(&components, mdl.senses());
        if let Some(w) = &extracted.final_witness {
            collected
                .witnesses
                .fill_last_if_missing(w.exact_point().clone());
        }

        let mut work_units = job.measured().get();
        let mut total_nodes = extracted.nodes;
        let mut total_undecided = undecided.get();
        let summary = map_settings::summarize_session(&session_end);
        let mut chosen_witness = extracted.final_witness;
        let mut ray: Option<solve::Ray> = None;
        let mut unbounded_level: Option<model::LevelId> = None;

        if summary.infeasible_at.is_none() && !problem.boxed() {
            let twin_limits = Self::twin_limits(
                &plan,
                &resolved_budget,
                &job,
                tree_bytes,
                safety_net,
                &fault,
            );
            let resolve_ctx = unbounded::ResolveContext {
                problem: &problem,
                held: &extracted.held,
                records: summary.records,
                level_count,
                undecided: total_undecided,
            };
            if let Some(confirmed) = unbounded::Checker::resolve(
                &resolve_ctx,
                collected.early_ray,
                chosen_witness.as_ref(),
                &twin_limits,
            )? {
                if let Some(reason) = fault.reason() {
                    return Err(solve::SolveError::InvalidLazyCut { reason });
                }
                work_units = work_units.saturating_add(confirmed.check.extra_work);
                total_nodes = total_nodes.saturating_add(confirmed.check.extra_nodes);
                total_undecided = total_undecided.saturating_add(confirmed.check.extra_undecided);
                if confirmed.check.witness.is_some() {
                    chosen_witness = confirmed.check.witness;
                }
                ray = Some(confirmed.check.ray);
                unbounded_level = Some(confirmed.level);
            }
        }

        let built_certificate = plan.cert_cap.map(|cap| {
            certificate::Certificate::new(cert::BuiltCertificate::build(
                Arc::clone(&problem),
                mdl,
                cert::CertificateTrace {
                    levelled: extracted.collected_cert.as_ref(),
                    held: &extracted.held,
                    witnesses: &collected.witnesses,
                    #[cfg(feature = "vipr")]
                    records: summary.records,
                    opened_levels: summary.opened_levels,
                },
                cap,
            ))
        });

        Ok(map_settings::assemble_outcome(
            mdl,
            &job,
            map_settings::OutcomeAssembly {
                summary: &summary,
                witness: chosen_witness.as_ref(),
                ray,
                unbounded_level,
                root_bound: extracted.root_bound,
                stats: solve::Stats {
                    work_units,
                    nodes: total_nodes,
                    undecided_points: total_undecided,
                },
                certificate: built_certificate,
            },
        ))
    }

    fn extract_post_session(
        components: &[FacadeComponent],
        senses: &[model::Sense],
    ) -> PostSessionMetrics {
        let first_id = level::Id::new(0);
        let final_witness = components
            .first()
            .and_then(component::Component::incumbent)
            .map(|inc| inc.witness().clone());
        let nodes = components.first().map_or(0, |c| {
            c.case().shared().domain().ledger().counters().nodes()
        });
        let raw_root_bound = components.first().and_then(|c| {
            c.case()
                .shared()
                .domain()
                .ledger()
                .roots()
                .iter()
                .find(|root| root.level() == first_id)
                .map(|root| root.before().approximate() + root.offset() as f64)
        });
        let root_bound = raw_root_bound.map(|raw| match senses.first().copied() {
            Some(model::Sense::Maximize) => -raw,
            _ => raw,
        });
        let held = components
            .first()
            .map_or(&[][..], |c| c.case().shared().held())
            .to_vec();
        let collected_cert = components
            .first()
            .and_then(|c| c.case().shared().domain().collected().cloned());

        PostSessionMetrics {
            final_witness,
            nodes,
            root_bound,
            held,
            collected_cert,
        }
    }

    fn twin_limits<'a>(
        plan: &SolvePlan,
        resolved_budget: &map_settings::ResolvedBudget,
        job: &job::Job,
        tree_memory: memory::Bytes,
        safety_net: net::SafetyNet,
        fault: &'a lazy::LazyFault,
    ) -> unbounded::TwinLimits<'a> {
        let twin_cap = work::Units::new(
            internal_budget::Budget::CALIBRATED
                .units()
                .get()
                .saturating_mul(4),
        );
        let rem_budget =
            resolved_budget
                .planned
                .less(job.clock())
                .min(twin_cap)
                .max(work::Units::new(
                    plan.engine_settings.slice.get().saturating_mul(4),
                ));
        let rem_limit = match plan.budget {
            options::Budget::Unlimited => work::Limit::At(work::Units::new(u64::MAX)),
            options::Budget::Ticks(_) => match job.left_measured() {
                Some(left) => work::Limit::At(left),
                None => resolved_budget.limit,
            },
        };

        unbounded::TwinLimits {
            budget: rem_budget,
            limit: rem_limit,
            tree_memory,
            net: safety_net,
            fault,
        }
    }

    fn safety_net(time_limit: Option<options::TimeLimit>) -> net::SafetyNet {
        match time_limit {
            Some(lim) => match Instant::now().checked_add(lim.as_duration()) {
                Some(deadline) => net::SafetyNet::Until(deadline),
                None => net::SafetyNet::Off,
            },
            None => net::SafetyNet::Off,
        }
    }

    fn map_session_error(fault: &lazy::LazyFault, err: invariant::Error) -> solve::SolveError {
        if let Some(reason) = fault.reason() {
            return solve::SolveError::InvalidLazyCut { reason };
        }

        solve::SolveError::Invariant(solve::InvariantError::new(err))
    }
}

struct SolvePlan {
    engine_settings: engine_settings_mod::Settings,
    budget: options::Budget,
    time_limit: Option<options::TimeLimit>,
    tree_memory: options::TreeMemoryLimit,
    heuristics: options::Heuristics,
    cert_cap: Option<memory::Bytes>,
    prior_work: u64,
}

struct WarmStarts<'a> {
    entries: &'a [solve::WarmStart],
    policy: options::WarmStartPolicy,
}

struct SessionCollaborators<'a> {
    job: &'a job::Job,
    safety_net: net::SafetyNet,
    context: &'a oracle::ActiveContext,
    undecided: &'a oracle::Undecided,
    fault: &'a lazy::LazyFault,
}

struct PostSessionMetrics {
    final_witness: Option<oracle::Witness>,
    nodes: u64,
    root_bound: Option<f64>,
    held: Vec<hold::Hold>,
    collected_cert: Option<levelled::Levelled>,
}

fn attach_families(
    mdl: &model::Model,
    fault: &lazy::LazyFault,
) -> Result<Arc<problem::MipProblem>, solve::SolveError> {
    let specs = mdl.lazy_specs();
    if specs.is_empty() {
        return Ok(Arc::clone(mdl.base_problem()));
    }
    let adapted: Vec<Arc<dyn core_lazy::LazyFamily + Send + Sync>> = specs
        .iter()
        .map(|spec| spec.to_adapter(fault.clone()))
        .collect();
    let with_fams = mdl
        .base_problem()
        .as_ref()
        .clone()
        .with_families(core_lazy::Families::new(adapted))
        .map_err(|_| solve::SolveError::IncompatibleOptions {
            reason: "failed to attach lazy families to model",
        })?;

    Ok(Arc::new(with_fams))
}

fn build_components(
    mdl: &model::Model,
    problem: &Arc<problem::MipProblem>,
    plan: &SolvePlan,
    resolved_budget: &map_settings::ResolvedBudget,
    warm_starts: &WarmStarts<'_>,
    collab: &SessionCollaborators<'_>,
) -> Result<(Vec<FacadeComponent>, work::Units), solve::SolveError> {
    let lowering_emitted = Arc::new(oracle::Lowered::new(Arc::clone(problem)));
    let built_ref = Arc::clone(&lowering_emitted);
    let lower_fn: formation::Lower<'static, oracle::Lowered> =
        Rc::new(move || Ok(Arc::clone(&built_ref)));
    let stage_acceptance = map_settings::stage_acceptance(problem);
    let paced = (resolved_budget.limit != work::Limit::Off).then(|| {
        (
            collab.job.clone(),
            work::Grain::new(plan.engine_settings.slice, plan.engine_settings.grain),
        )
    });
    let mut stage_pace = paced
        .as_ref()
        .map(|(j, g)| job::Pace::new(Some(j), control::Point::PresolveRule, *g));
    let staged = if plan.cert_cap.is_some()
        || plan.engine_settings.presolve.mode == presolve_settings::Mode::Off
    {
        formation::Stage::unstaged(lowering_emitted)
    } else {
        let dual_fix =
            match plan.engine_settings.presolve.strengthen == presolve_settings::Strengthen::On {
                true => presolve_settings::DualFix::On,
                false => presolve_settings::DualFix::Off,
            };
        formation::Stage::within_dual_fix(
            lowering_emitted,
            stage_acceptance,
            dual_fix,
            None,
            stage_pace.as_mut(),
        )
    };

    let (p_clone, ctx_clone, und_clone, fault_clone) = (
        Arc::clone(problem),
        collab.context.clone(),
        collab.undecided.clone(),
        collab.fault.clone(),
    );
    let factory_fn: formation::Factory<'static, oracle::Lowered, oracle::Accepting> =
        Rc::new(move |_, shared_holds| {
            Ok(oracle::Accepting::new(
                oracle::Oracle::new(
                    Arc::clone(&p_clone),
                    ctx_clone.clone(),
                    und_clone.clone(),
                    fault_clone.clone(),
                ),
                shared_holds,
            ))
        });
    let formations = pipeline::Pipeline::new(
        lower_fn,
        &staged,
        plan.engine_settings.presolve,
        factory_fn,
        (None, paced),
    );

    let first_id = level::Id::new(0);
    let first_pos = match mdl.num_levels() <= 1 {
        true => level::Position::Last,
        false => level::Position::Earlier,
    };
    let mut shared = state::MipState::new(
        kept::Kept::new(oracle::Ranker, first_id),
        level::View::new(first_id, first_pos),
        method::Kind::BranchAndBound,
    );
    shared.lend(collab.job.clone());

    if !warm_starts.entries.is_empty() {
        let warm_oracle = oracle::Oracle::new(
            Arc::clone(problem),
            collab.context.clone(),
            collab.undecided.clone(),
            collab.fault.clone(),
        );
        load_warm_starts(
            problem,
            &warm_oracle,
            &mut shared,
            warm_starts,
            collab.fault,
        )?;
        if let Some(reason) = collab.fault.reason() {
            return Err(solve::SolveError::InvalidLazyCut { reason });
        }
    }

    let mut portfolio = formations.portfolio(Vec::new());
    portfolio.post_polish = polish::LazyLnsPolish::build_optional(
        plan.cert_cap.is_some(),
        plan.heuristics,
        problem,
        collab.context,
    );
    let weight = u64::try_from(problem.columns().len())
        .unwrap_or(u64::MAX)
        .max(1);
    let case = portfolio.case(shared, weight, &plan.engine_settings, collab.safety_net);
    let stage_tally = staged.tally(plan.engine_settings.weights);
    let setup_work = stage_tally.setup();
    collab.job.charge(setup_work);
    collab.job.count(stage_tally);
    if staged.run() == formation::StageRun::Stopped {
        let _ = collab.job.at(control::Point::PresolveRule);
    }

    Ok((vec![component::Component::new(case)], setup_work))
}

fn build_level_plans(level_count: usize) -> Vec<lex::LevelPlan<oracle::LevelLabel>> {
    (0..level_count)
        .map(|idx| {
            let id_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
            let pos = match idx + 1 == level_count {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };
            let fixed: Vec<usize> = (0..idx).collect();
            lex::LevelPlan::new(
                split::Split::whole(),
                level::Id::new(id_u32),
                pos,
                fixed,
                oracle::LevelLabel(model::LevelId::from_slot(id_u32)),
            )
        })
        .collect()
}

fn load_warm_starts(
    problem: &problem::MipProblem,
    oracle: &oracle::Oracle,
    shared: &mut state::MipState<kept::Kept<oracle::Ranker>>,
    warm_starts: &WarmStarts<'_>,
    fault: &lazy::LazyFault,
) -> Result<(), solve::SolveError> {
    let n = problem.columns().len();
    let has_continuous = problem
        .columns()
        .iter()
        .any(|(_, col)| col.integrality() == column::Integrality::Continuous);
    for ws in warm_starts.entries {
        let mut vals: Vec<i64> = problem
            .columns()
            .iter()
            .map(
                |(_, col)| match (col.lower().finite(), col.upper().finite()) {
                    (Some(lo), _) if lo > 0 => lo,
                    (_, Some(hi)) if hi < 0 => hi,
                    (Some(lo), Some(hi)) => 0_i64.clamp(lo, hi),
                    _ => 0,
                },
            )
            .collect();
        for &(var, v) in ws.entries() {
            let Some(slot) = vals.get_mut(var.index()) else {
                return Err(solve::SolveError::InvalidWarmStart {
                    reason: "warm start references an unknown variable",
                });
            };
            *slot = v;
        }
        if vals.len() != n {
            return Err(solve::SolveError::InvalidWarmStart {
                reason: "warm start dimension mismatch",
            });
        }
        let pt = point::Point::new(vals);
        let cand = match has_continuous {
            true => candidate::Candidate::Integral(pt),
            false => candidate::Candidate::Complete(pt),
        };
        let mut m = work::Meter::default();
        let mut p = job::Pace::idle();
        match evaluator::Evaluator.evaluate_paced(
            cand,
            problem,
            (&space::Identity, oracle),
            None,
            (&mut m, &mut p),
        ) {
            Ok(solution) => {
                shared.offer(solution);
            }
            Err(_) => {
                if let Some(reason) = fault.reason() {
                    return Err(solve::SolveError::InvalidLazyCut { reason });
                }
                if warm_starts.policy == options::WarmStartPolicy::Strict {
                    return Err(solve::SolveError::InvalidWarmStart {
                        reason: "warm start failed exact bounds, row, or lazy feasibility check",
                    });
                }
            }
        }
    }

    Ok(())
}
