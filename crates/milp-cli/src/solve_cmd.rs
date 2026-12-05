//! Implementation of `milp solve <file>` and shared calibrated MILP/LP solving helpers.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, ToPrimitive as _, Zero as _};
use serde::{Deserialize, Serialize};

use milp::{mps as facade_mps, options, solve as facade_solve};
use milp_core::certificate::proof;
use milp_core::completion;
use milp_core::control::{self, budget as core_budget, job, memory, net, work};
use milp_core::invariant;
use milp_core::model::{builder, column, level, problem, row, value as core_value};
use milp_core::presolve::settings as presolve_settings;
use milp_core::space::{self, acceptor, hold, lazy, method as core_method, point, solution};
use milp_format::entry::{self, scaled};
use milp_format::{instance, mps};
use milp_search::formation::{self, pipeline};
use milp_search::ledger::{self, kept};
use milp_search::lex::{self, component, record, session, split, watch};
use milp_search::member;
use milp_search::portfolio::method;
use milp_search::settings::{self as search_settings, written as written_settings};
use milp_search::state::{self, Domain as _};
use milp_search::unbounded;
use milp_simplex::{counter, row as simplex_row};

use crate::check_cmd;
use crate::{SolveArgs, SolveMode};

/// Default tree memory cap (4 GiB) matching calibrated MILP runs.
pub const DEFAULT_TREE_MEMORY: memory::Bytes = memory::Bytes::new(4 << 30);

/// Structured result of solving an MPS file (used by both `milp solve` and `milp bench run`).
#[derive(Clone, Debug)]
pub struct SolveSummary {
    pub file: String,
    pub mode: &'static str,
    pub status: String,
    pub objective: Option<BigRational>,
    pub bound: Option<BigRational>,
    pub solution: Option<Vec<(String, BigRational)>>,
    pub work: u64,
    pub nodes: u64,
    pub pivots: u64,
    pub wall_ms: u128,
    pub vipr: Option<String>,
    pub detail: Option<String>,
}

#[derive(Serialize)]
struct SolveJson {
    file: String,
    mode: &'static str,
    status: String,
    objective: Option<String>,
    bound: Option<String>,
    work: u64,
    nodes: u64,
    pivots: u64,
    wall_ms: u128,
    solution_file: Option<String>,
    vipr_file: Option<String>,
    detail: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct BareCustom {}

/// Loads and validates a serialized `milp-search` JSON settings file.
pub fn load_settings_json(path: &Path) -> Result<search_settings::Settings, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("reading settings JSON {}: {e}", path.display()))?;
    let parsed: written_settings::Settings<BareCustom> = serde_json::from_str(&text)
        .map_err(|e| format!("parsing settings JSON {}: {e}", path.display()))?;
    parsed
        .rebuild()
        .map_err(|e| format!("rebuilding settings JSON {}: {e}", path.display()))
}

/// Converts a calibrated budget multiplier `N` into work ticks (`N * 441_706`).
pub fn calibrated_work_units(multiple: u32) -> work::Units {
    work::Units::new(
        core_budget::Budget::CALIBRATED
            .units()
            .get()
            .saturating_mul(u64::from(multiple.max(1))),
    )
}

/// Executes `milp solve <file>`.
pub fn run(args: SolveArgs) -> Result<ExitCode, String> {
    let started = Instant::now();
    if args.budget == Some(0) {
        return Err("budget multiplier must be at least 1".to_owned());
    }
    let parsed_timeout = match args.time_limit {
        Some(secs) => {
            if !secs.is_finite() || secs <= 0.0 {
                return Err("time limit must be a positive finite number of seconds".to_owned());
            }
            Some(Duration::from_secs_f64(secs))
        }
        None => None,
    };

    let parsed_mps = mps::Mps::read(&args.file)
        .map_err(|e| format!("reading MPS {}: {e}", args.file.display()))?;
    let has_integers = parsed_mps.kinds().contains(&instance::Kind::Integer);

    let effective_mode = match args.mode {
        SolveMode::Auto => {
            if has_integers {
                SolveMode::Milp
            } else {
                SolveMode::Lp
            }
        }
        other => other,
    };

    if args.vipr.is_some() && args.mode == SolveMode::Lp {
        return Err("--vipr is not supported with --mode lp".to_owned());
    }
    if args.vipr.is_some() && args.settings.is_some() {
        return Err(
            "--settings cannot be combined with --vipr (certified solves fix search settings)"
                .to_owned(),
        );
    }
    if effective_mode == SolveMode::Lp && args.settings.is_some() {
        return Err("--settings is only supported for MILP solves, not --mode lp".to_owned());
    }

    let custom_settings = args
        .settings
        .as_deref()
        .map(load_settings_json)
        .transpose()?;

    let mut summary = if let Some(vipr_path) = &args.vipr {
        solve_certified_mps(&args.file, &parsed_mps, &args, vipr_path, started)?
    } else if effective_mode == SolveMode::Lp {
        solve_lp_mode(&args.file, &parsed_mps, &args, started)?
    } else if custom_settings.is_some() || args.budget.is_some() {
        let budget_mult = args.budget.unwrap_or(16);
        let settings = custom_settings.unwrap_or_default();
        solve_calibrated_mps(
            &args.file.display().to_string(),
            &parsed_mps,
            budget_mult,
            settings,
            parsed_timeout,
            started,
        )?
    } else {
        solve_via_facade(&args.file, &args, started)?
    };

    let mut sol_file_out = None;
    if let Some(sol_path) = &args.solution {
        if let Some(assignments) = &summary.solution {
            check_cmd::write_solution_file(sol_path, summary.objective.as_ref(), assignments)?;
            sol_file_out = Some(sol_path.display().to_string());
        } else {
            let note = "no feasible solution available to write";
            summary.detail = Some(match summary.detail.take() {
                Some(prev) => format!("{prev}; {note}"),
                None => note.to_owned(),
            });
        }
    }

    if args.json {
        let doc = SolveJson {
            file: summary.file,
            mode: summary.mode,
            status: summary.status.clone(),
            objective: summary.objective.as_ref().map(ToString::to_string),
            bound: summary.bound.as_ref().map(ToString::to_string),
            work: summary.work,
            nodes: summary.nodes,
            pivots: summary.pivots,
            wall_ms: summary.wall_ms,
            solution_file: sol_file_out,
            vipr_file: summary.vipr,
            detail: summary.detail,
        };
        let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        println!("status {}", summary.status);
        println!("mode {}", summary.mode);
        println!(
            "objective {}",
            summary
                .objective
                .as_ref()
                .map_or_else(|| "none".to_owned(), ToString::to_string)
        );
        println!(
            "bound {}",
            summary
                .bound
                .as_ref()
                .map_or_else(|| "none".to_owned(), ToString::to_string)
        );
        println!("work {}", summary.work);
        println!("nodes {}", summary.nodes);
        println!("pivots {}", summary.pivots);
        println!("wall_ms {}", summary.wall_ms);
        if let Some(path) = sol_file_out {
            println!("solution {path}");
        }
        if let Some(path) = summary.vipr {
            println!("vipr {path}");
        }
        if let Some(detail) = summary.detail {
            println!("detail {detail}");
        }
    }

    let proven = matches!(
        summary.status.as_str(),
        "optimal" | "infeasible" | "unbounded"
    );
    Ok(if proven {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(3)
    })
}

fn build_facade_options(args: &SolveArgs) -> Result<options::Options, String> {
    let mut opts = options::Options::default();
    if let Some(mult) = args.budget {
        let ticks = calibrated_work_units(mult)
            .get()
            .clamp(options::WorkTicks::MIN.get(), options::WorkTicks::MAX.get());
        opts.budget = options::Budget::Ticks(
            options::WorkTicks::new(ticks).map_err(|e| format!("invalid budget: {e}"))?,
        );
    }
    if let Some(secs) = args.time_limit {
        if !secs.is_finite() || secs <= 0.0 {
            return Err("time limit must be a positive finite number of seconds".to_owned());
        }
        let ms = (secs * 1000.0).ceil().max(1.0) as u64;
        let limit =
            options::TimeLimit::from_millis(ms).map_err(|e| format!("invalid time limit: {e}"))?;
        opts.time_limit = Some(limit);
    }

    Ok(opts)
}

fn solve_via_facade(
    path: &Path,
    args: &SolveArgs,
    started: Instant,
) -> Result<SolveSummary, String> {
    let loaded = facade_mps::load_file(path).map_err(|e| e.to_string())?;
    let opts = build_facade_options(args)?;
    let outcome = loaded.solve(&opts).map_err(|e| e.to_string())?;

    let solution = outcome.solution().map(|sol| {
        loaded
            .vars()
            .map(|(name, var)| {
                let val = sol
                    .value(var)
                    .map(|v| BigRational::from(v.clone()))
                    .unwrap_or_else(BigRational::zero);
                (name.to_owned(), val)
            })
            .collect()
    });
    let stats = outcome.stats();

    Ok(SolveSummary {
        file: path.display().to_string(),
        mode: if loaded.model().is_some_and(milp::model::Model::is_pure_lp) {
            "lp"
        } else {
            "milp"
        },
        status: status_name(outcome.status()).to_owned(),
        objective: outcome.objective().map(|v| BigRational::from(v.clone())),
        bound: outcome.bound().map(|v| BigRational::from(v.clone())),
        solution,
        work: stats.work_units,
        nodes: stats.nodes,
        pivots: 0,
        wall_ms: started.elapsed().as_millis(),
        vipr: None,
        detail: None,
    })
}

fn solve_lp_mode(
    path: &Path,
    parsed: &mps::Mps,
    args: &SolveArgs,
    started: Instant,
) -> Result<SolveSummary, String> {
    let lowered = scaled::Scaled::of(parsed, entry::Integrality::Relaxed)
        .map_err(|e| format!("lowering LP {}: {e}", path.display()))?;
    if lowered.emptied().is_some() {
        return Ok(SolveSummary {
            file: path.display().to_string(),
            mode: "lp",
            status: "infeasible".to_owned(),
            objective: None,
            bound: None,
            solution: None,
            work: 0,
            nodes: 0,
            pivots: 0,
            wall_ms: started.elapsed().as_millis(),
            vipr: None,
            detail: Some("detected unreachable at load time".to_owned()),
        });
    }

    let inst = lowered.instance();
    let mut b = milp::model::Builder::new();
    let mut vars = Vec::with_capacity(inst.columns.len());
    for (col, &(lo_side, hi_side)) in inst.columns.iter().zip(lowered.sides()) {
        let bounds = milp::model::Bounds::new(lo_side.finite(), hi_side.finite())
            .map_err(|e| e.to_string())?;
        let var = match b.add_named_var(col.name.clone(), bounds, milp::model::VarKind::Continuous)
        {
            Ok(v) => v,
            Err(milp::model::BuildError::InvalidName { .. }) => b
                .add_var(bounds, milp::model::VarKind::Continuous)
                .map_err(|e| e.to_string())?,
            Err(e) => return Err(e.to_string()),
        };
        vars.push(var);
    }
    for r in &inst.rows {
        let range = match r.range {
            instance::Range::Equal(v) => milp::model::Range::equal(v),
            instance::Range::AtLeast(v) => milp::model::Range::at_least(v),
            instance::Range::AtMost(v) => milp::model::Range::at_most(v),
            instance::Range::Between { lower, upper } => {
                milp::model::Range::between(lower, upper).map_err(|e| e.to_string())?
            }
        };
        let terms = r
            .terms
            .iter()
            .filter_map(|t| vars.get(t.column as usize).map(|&v| (v, t.value)));
        b.add_row(terms, range).map_err(|e| e.to_string())?;
    }
    let file_sense = parsed.sense();
    let sense = match file_sense {
        mps::Sense::Minimise => milp::model::Sense::Minimize,
        mps::Sense::Maximise => milp::model::Sense::Maximize,
    };
    let obj_terms: Vec<(milp::model::Var, i64)> = inst
        .objectives
        .first()
        .map_or(&[][..], |o| o.terms.as_slice())
        .iter()
        .filter_map(|t| {
            let var = *vars.get(t.column as usize)?;
            let coeff = match file_sense {
                mps::Sense::Minimise => t.value,
                mps::Sense::Maximise => t.value.checked_neg()?,
            };
            Some((var, coeff))
        })
        .collect();
    let oriented_offset = match file_sense {
        mps::Sense::Minimise => lowered.rescale().offset(),
        mps::Sense::Maximise => -lowered.rescale().offset(),
    };
    let (model_offset, offset_in_model) = match i64::try_from(oriented_offset) {
        Ok(off) => (off, true),
        Err(_) => (0, false),
    };
    b.set_objective_with_offset(sense, obj_terms, model_offset)
        .map_err(|e| e.to_string())?;

    let mdl = match b.build() {
        Ok(m) => m,
        Err(milp::model::BuildError::UnreachableRow) => {
            return Ok(SolveSummary {
                file: path.display().to_string(),
                mode: "lp",
                status: "infeasible".to_owned(),
                objective: None,
                bound: None,
                solution: None,
                work: 0,
                nodes: 0,
                pivots: 0,
                wall_ms: started.elapsed().as_millis(),
                vipr: None,
                detail: Some("unreachable row".to_owned()),
            });
        }
        Err(e) => return Err(e.to_string()),
    };

    let opts = build_facade_options(args)?;
    let raw = mdl.solve(&opts).map_err(|e| e.to_string())?;
    let rescale = lowered.rescale();
    let rescale_val = |v: &milp::exact::Rational| -> BigRational {
        let r = BigRational::from(v.clone());
        let min_scaled = match file_sense {
            mps::Sense::Minimise => r,
            mps::Sense::Maximise => -r,
        };
        let with_offset = if offset_in_model {
            min_scaled
        } else {
            min_scaled + BigRational::from_integer(BigInt::from(rescale.offset()))
        };
        let unscaled = with_offset / rescale.sigma();
        match file_sense {
            mps::Sense::Minimise => unscaled,
            mps::Sense::Maximise => -unscaled,
        }
    };

    let solution = raw.solution().map(|sol| {
        let scaled_vec: Vec<BigRational> = sol
            .iter()
            .map(|(_, v)| BigRational::from(v.clone()))
            .collect();
        let unscaled = rescale.values(&scaled_vec);
        inst.columns
            .iter()
            .zip(unscaled)
            .map(|(c, v)| (c.name.clone(), v))
            .collect()
    });
    let stats = raw.stats();

    Ok(SolveSummary {
        file: path.display().to_string(),
        mode: "lp",
        status: status_name(raw.status()).to_owned(),
        objective: raw.objective().map(rescale_val),
        bound: raw.bound().map(rescale_val),
        solution,
        work: stats.work_units,
        nodes: stats.nodes,
        pivots: 0,
        wall_ms: started.elapsed().as_millis(),
        vipr: None,
        detail: None,
    })
}

fn solve_certified_mps(
    path: &Path,
    parsed: &mps::Mps,
    args: &SolveArgs,
    vipr_path: &Path,
    started: Instant,
) -> Result<SolveSummary, String> {
    let loaded = facade_mps::load_file(path).map_err(|e| e.to_string())?;
    let Some(mdl) = loaded.model() else {
        return Err(
            "instance is trivially infeasible at load time; standalone VIPR proof unavailable"
                .to_owned(),
        );
    };
    if loaded.is_scaled() {
        return Err(
            "VIPR export currently requires an unscaled integer/rational-free MPS formulation"
                .to_owned(),
        );
    }

    let base_opts = build_facade_options(args)?;
    let proof_mem =
        options::ProofMemoryLimit::from_mib(256).map_err(|e| format!("proof memory limit: {e}"))?;
    let mut cert_opts = options::CertifiedOptions::new(proof_mem);
    cert_opts.budget = base_opts.budget;
    cert_opts.time_limit = base_opts.time_limit;
    cert_opts.tree_memory = base_opts.tree_memory;
    let outcome = mdl.solve_certified(&cert_opts).map_err(|e| e.to_string())?;

    let mut written_vipr = None;
    if let Some(cert) = outcome.certificate()
        && cert.is_certified()
    {
        cert.write_vipr(vipr_path)
            .map_err(|e| format!("writing VIPR proof {}: {e}", vipr_path.display()))?;
        written_vipr = Some(vipr_path.display().to_string());
    }

    let solution = outcome.solution().map(|sol| {
        parsed
            .columns()
            .iter()
            .enumerate()
            .map(|(idx, col)| {
                let val = sol
                    .iter()
                    .nth(idx)
                    .map(|(_, v)| BigRational::from(v.clone()))
                    .unwrap_or_else(BigRational::zero);
                (col.name.clone(), val)
            })
            .collect()
    });
    let stats = outcome.stats();

    Ok(SolveSummary {
        file: path.display().to_string(),
        mode: "milp",
        status: status_name(outcome.status()).to_owned(),
        objective: outcome.objective().map(|v| BigRational::from(v.clone())),
        bound: outcome.bound().map(|v| BigRational::from(v.clone())),
        solution,
        work: stats.work_units,
        nodes: stats.nodes,
        pivots: 0,
        wall_ms: started.elapsed().as_millis(),
        vipr: written_vipr,
        detail: if outcome.certificate().is_some_and(|c| !c.is_certified()) {
            Some("solve did not produce a complete VIPR certificate within budget".to_owned())
        } else {
            None
        },
    })
}

fn status_name(status: facade_solve::Status) -> &'static str {
    match status {
        facade_solve::Status::Optimal => "optimal",
        facade_solve::Status::Infeasible => "infeasible",
        facade_solve::Status::Unbounded => "unbounded",
        facade_solve::Status::InfeasibleOrUnbounded => "infeasible-or-unbounded",
        facade_solve::Status::Feasible => "feasible",
        facade_solve::Status::Unknown => "unknown",
        _ => "unknown",
    }
}

/// Solves a parsed MPS file through the calibrated `milp-search` session path (matching
/// calibrated MIPLIB `--budget N` and custom `--settings <json>`).
pub fn solve_calibrated_mps(
    label: &str,
    parsed: &mps::Mps,
    budget_multiple: u32,
    settings: search_settings::Settings,
    timeout: Option<Duration>,
    started: Instant,
) -> Result<SolveSummary, String> {
    let lowered = scaled::Scaled::of(parsed, entry::Integrality::Kept)
        .map_err(|e| format!("entry refused: {e}"))?;
    if let Some(unreach) = lowered.emptied() {
        return Ok(SolveSummary {
            file: label.to_owned(),
            mode: "milp",
            status: "infeasible".to_owned(),
            objective: None,
            bound: None,
            solution: None,
            work: 0,
            nodes: 0,
            pivots: 0,
            wall_ms: started.elapsed().as_millis(),
            vipr: None,
            detail: Some(format!("entry unreachable: {unreach:?}")),
        });
    }

    let inst = lowered.instance();
    let problem = match build_core_problem(&lowered)? {
        Some(p) => Arc::new(p),
        None => {
            return Ok(SolveSummary {
                file: label.to_owned(),
                mode: "milp",
                status: "infeasible".to_owned(),
                objective: None,
                bound: None,
                solution: None,
                work: 0,
                nodes: 0,
                pivots: 0,
                wall_ms: started.elapsed().as_millis(),
                vipr: None,
                detail: Some("unreachable row during lowering".to_owned()),
            });
        }
    };
    let safety_net = match timeout {
        Some(dur) => net::SafetyNet::Until(started + dur),
        None => net::SafetyNet::Off,
    };

    let budget = calibrated_work_units(budget_multiple);
    let hard_memory = settings
        .search
        .frontier
        .memory
        .hard
        .unwrap_or(DEFAULT_TREE_MEMORY);
    let job = job::Job::new(work::Limit::At(budget), Some(hard_memory));

    let lowering = Arc::new(Lowered::new(Arc::clone(&problem)));
    let built = Arc::clone(&lowering);
    let lower: formation::Lower<'static, Lowered> = Rc::new(move || Ok(Arc::clone(&built)));
    let dual_fix = if settings.presolve.mode != presolve_settings::Mode::Off
        && settings.presolve.strengthen == presolve_settings::Strengthen::On
    {
        presolve_settings::DualFix::On
    } else {
        presolve_settings::DualFix::Off
    };
    let acceptance = if problem
        .columns()
        .iter()
        .any(|(_, c)| c.integrality() == column::Integrality::Continuous)
    {
        acceptor::Acceptance::Refusing
    } else {
        acceptor::Acceptance::Every
    };
    let paced = (job.limit() != work::Limit::Off).then(|| {
        (
            job.clone(),
            work::Grain::new(settings.slice, settings.grain),
        )
    });
    let mut stage_pace = paced
        .as_ref()
        .map(|(j, g)| job::Pace::new(Some(j), control::Point::PresolveRule, *g));
    let staged = formation::Stage::within_dual_fix(
        lowering,
        acceptance,
        dual_fix,
        None,
        stage_pace.as_mut(),
    );

    let undecided = Arc::new(Mutex::new(0_u64));
    let (formed, counted) = (Arc::clone(&problem), Arc::clone(&undecided));
    let factory: formation::Factory<'static, Lowered, Accepting> = Rc::new(move |_, holds| {
        Ok(Accepting {
            oracle: CompletionOracle::new(Arc::clone(&formed), Arc::clone(&counted)),
            holds,
        })
    });
    let formations =
        pipeline::Pipeline::new(lower, &staged, settings.presolve, factory, (None, paced));

    let first = level::Id::new(0);
    let mut shared = state::MipState::new(
        kept::Kept::new(Ranker, first),
        level::View::new(first, level::Position::Last),
        method::Kind::BranchAndBound,
    );
    shared.lend(job.clone());
    let weight = u64::try_from(problem.columns().len()).unwrap_or(u64::MAX);
    let case = formations
        .portfolio(Vec::new())
        .case(shared, weight, &settings, safety_net);
    let mut components: Vec<Watched> = vec![component::Component::new(case)];
    let levels = [lex::LevelPlan::new(
        split::Split::whole(),
        first,
        level::Position::Last,
        Vec::new(),
        LevelTag,
    )];
    let rules = Rules {
        problem: Arc::clone(&problem),
    };
    let tally = staged.tally(settings.weights);
    job.charge(tally.setup());
    job.count(tally);
    if staged.run() == formation::StageRun::Stopped {
        job.at(control::Point::PresolveRule);
    }

    let ended = session::Session::new(
        &rules,
        &levels,
        session::SessionConfig {
            budget,
            remaining: budget.less(tally.setup()),
            slice: settings.slice,
            schedule: settings.schedule,
            ties: settings.ties.allowance(),
        },
        safety_net,
        &job,
    )
    .run(&mut components, None::<&mut Quiet>)
    .map_err(|e| format!("session invariant error: {e}"))?;

    let spent = components
        .first()
        .map_or(work::Units::new(0), component::Component::spent)
        .add(tally.setup());
    let work_units = match job.limit() {
        work::Limit::Off => spent,
        work::Limit::At(_) => job.measured(),
    };
    let nodes = components
        .first()
        .map_or(0, |c| c.case().shared().domain().counters().nodes());
    let witness = components
        .first()
        .and_then(component::Component::incumbent)
        .map(|inc| inc.witness().clone());
    let raw_value = witness.as_ref().map(|w| w.value);
    let raw_bound = match &ended {
        lex::End::Infeasible { .. } => None,
        lex::End::Solved { records, .. }
        | lex::End::Unsolved { records, .. }
        | lex::End::Stopped { records, .. } => records.first().and_then(record::Record::bound),
    };
    let is_infeasible = matches!(&ended, lex::End::Infeasible { .. });
    let is_stopped = matches!(&ended, lex::End::Stopped { .. });
    let timed_out = timeout.is_some_and(|d| started.elapsed() >= d) && is_stopped;
    let undecided_count = undecided.lock().map_or(0, |g| *g);

    let mut status = if is_infeasible && raw_value.is_none() {
        if undecided_count > 0 {
            "unproven"
        } else {
            "infeasible"
        }
    } else if undecided_count == 0
        && !is_stopped
        && let (Some(v), Some(b)) = (raw_value, raw_bound)
        && b >= v
    {
        "optimal"
    } else if raw_value.is_some() {
        "feasible"
    } else if timed_out {
        "timeout"
    } else if undecided_count > 0 {
        "unproven"
    } else {
        "unknown"
    };

    // If free columns exist and no finite bound was proven (and the root LP did not exhaust the
    // budget), test for an exact primal recession ray.
    let has_root_bound = components.first().is_some_and(|c| {
        c.case()
            .shared()
            .domain()
            .ledger()
            .roots()
            .iter()
            .any(|r| r.level() == first)
    });
    let root_exhausted = nodes == 0
        && !has_root_bound
        && (spent >= budget || job.stopped() == Some(control::stop::Cause::Limit));
    if matches!(status, "feasible" | "unknown")
        && raw_bound.is_none()
        && !root_exhausted
        && !problem.boxed()
        && !safety_net.fired()
    {
        let ray_search = unbounded::Unbounded::new(&problem, settings.search);
        if let Ok(unbounded::Outcome::Ray(_ray)) = ray_search.run(first, &[], None, &[]) {
            status = if raw_value.is_some() {
                "unbounded"
            } else {
                "infeasible-or-unbounded"
            };
        }
    }

    let rescale = lowered.rescale();
    let sense = parsed.sense();
    let to_file_obj = |val: core_value::Value| -> BigRational {
        let r = core_value_to_rational(val);
        let unscaled = if rescale.sigma().is_one() {
            r
        } else {
            r / rescale.sigma()
        };
        match sense {
            mps::Sense::Minimise => unscaled,
            mps::Sense::Maximise => -unscaled,
        }
    };

    let objective = raw_value.map(to_file_obj);
    let bound = match status {
        "infeasible" | "unbounded" => None,
        _ => raw_bound.map(|b| {
            let clamped = raw_value.map_or(b, |v| b.min(v));
            to_file_obj(clamped)
        }),
    };
    let solution = witness.map(|w| {
        let unscaled = rescale.values(&w.values);
        inst.columns
            .iter()
            .zip(unscaled)
            .map(|(c, v)| (c.name.clone(), v))
            .collect()
    });

    Ok(SolveSummary {
        file: label.to_owned(),
        mode: "milp",
        status: status.to_owned(),
        objective,
        bound,
        solution,
        work: work_units.get(),
        nodes,
        pivots: 0,
        wall_ms: started.elapsed().as_millis(),
        vipr: None,
        detail: if undecided_count > 0 {
            Some(format!("undecided completions: {undecided_count}"))
        } else {
            None
        },
    })
}

fn core_value_to_rational(val: core_value::Value) -> BigRational {
    BigRational::new(
        BigInt::from(val.numerator()),
        BigInt::from(val.denominator()),
    )
}

fn build_core_problem(lowered: &scaled::Scaled) -> Result<Option<problem::MipProblem>, String> {
    let inst = lowered.instance();
    let mut b = builder::Builder::new();
    let mut cols = Vec::with_capacity(inst.columns.len());
    for (col, &(lo_side, hi_side)) in inst.columns.iter().zip(lowered.sides()) {
        let lo = match lo_side.finite() {
            Some(v) => column::Side::Finite(v),
            None => column::Side::Free,
        };
        let hi = match hi_side.finite() {
            Some(v) => column::Side::Finite(v),
            None => column::Side::Free,
        };
        let kind = match col.kind {
            instance::Kind::Integer => column::Integrality::Integer,
            instance::Kind::Continuous => column::Integrality::Continuous,
        };
        let c = column::Column::sided(lo, hi, kind).map_err(|e| e.to_string())?;
        cols.push(b.sided(c).map_err(|e| e.to_string())?);
    }

    for (idx, r) in inst.rows.iter().enumerate() {
        let terms: Vec<(column::Id, i64)> = r
            .terms
            .iter()
            .filter(|t| t.value != 0)
            .filter_map(|t| cols.get(t.column as usize).map(|&id| (id, t.value)))
            .collect();
        let range = match r.range {
            instance::Range::Equal(v) => simplex_row::Range::Equal(v),
            instance::Range::AtLeast(v) => simplex_row::Range::AtLeast(v),
            instance::Range::AtMost(v) => simplex_row::Range::AtMost(v),
            instance::Range::Between { lower, upper } => {
                simplex_row::Range::between(lower, upper).map_err(|e| e.to_string())?
            }
        };
        let tag = u32::try_from(idx).map_err(|_| "row count exceeds u32".to_owned())?;
        match b.row(terms, range, row::Origin::Model(row::Tag::new(tag))) {
            Ok(_) => {}
            Err(builder::Error::Unreachable) => return Ok(None),
            Err(e) => return Err(e.to_string()),
        }
    }

    let raw_obj = inst
        .objectives
        .first()
        .map_or(&[][..], |o| o.terms.as_slice());
    let obj_terms: Vec<(column::Id, i64)> = raw_obj
        .iter()
        .filter(|t| t.value != 0)
        .filter_map(|t| cols.get(t.column as usize).map(|&id| (id, t.value)))
        .collect();
    let offset = lowered.rescale().offset();
    let all_obj_integral = raw_obj.iter().filter(|t| t.value != 0).all(|t| {
        inst.columns
            .get(t.column as usize)
            .is_some_and(|c| c.kind == instance::Kind::Integer)
    });
    let has_integers = inst
        .columns
        .iter()
        .any(|c| c.kind == instance::Kind::Integer);
    let grid = if has_integers && all_obj_integral {
        let divisor = raw_obj
            .iter()
            .map(|t| i128::from(t.value).abs())
            .chain([offset.saturating_abs()])
            .fold(0_i128, |left, right| {
                let (mut a, mut b) = (left, right);
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                a
            });
        Some(divisor.max(1))
    } else {
        None
    };

    let obj_id = b.objective(obj_terms).map_err(|e| e.to_string())?;
    b.level(level::Level::new(
        obj_id,
        offset,
        grid,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .map_err(|e| e.to_string())?;

    Ok(Some(b.build()))
}

// --- Session support types for calibrated MILP runs ---

#[derive(Clone, Debug)]
struct Witness {
    values: Vec<BigRational>,
    value: core_value::Value,
}

#[derive(Clone, Debug)]
enum CachedVerdict {
    Refuted,
    Accepted {
        values: Vec<BigRational>,
        value: core_value::Value,
    },
}

#[derive(Default)]
struct CompletionCache {
    entries: BTreeMap<Vec<i64>, CachedVerdict>,
    order: VecDeque<Vec<i64>>,
}

impl CompletionCache {
    const CAP: usize = 32;
    const MIN_PIVOTS: u64 = 64;

    fn get(&self, key: &[i64]) -> Option<CachedVerdict> {
        self.entries.get(key).cloned()
    }

    fn insert(&mut self, key: Vec<i64>, verdict: CachedVerdict) {
        if self.entries.contains_key(&key) {
            return;
        }
        if self.order.len() >= Self::CAP
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, verdict);
    }
}

#[derive(Clone)]
struct CompletionOracle {
    problem: Arc<problem::MipProblem>,
    undecided: Arc<Mutex<u64>>,
    has_continuous: bool,
    cache: Arc<Mutex<CompletionCache>>,
}

impl CompletionOracle {
    fn new(problem: Arc<problem::MipProblem>, undecided: Arc<Mutex<u64>>) -> Self {
        let has_continuous = problem
            .columns()
            .iter()
            .any(|(_, c)| c.integrality() == column::Integrality::Continuous);
        Self {
            problem,
            undecided,
            has_continuous,
            cache: Arc::new(Mutex::new(CompletionCache::default())),
        }
    }

    fn bump_undecided(&self) {
        if let Ok(mut g) = self.undecided.lock() {
            *g = g.saturating_add(1);
        }
    }

    fn integer_key(&self, pt: &point::Point) -> Option<Vec<i64>> {
        if !self.has_continuous || pt.values().len() != self.problem.columns().len() {
            return None;
        }
        let mut key = Vec::new();
        for (id, col) in self.problem.columns().iter() {
            if col.integrality() == column::Integrality::Integer {
                key.push(pt.value(id)?);
            }
        }
        Some(key)
    }

    fn costs(&self) -> &[(column::Id, i64)] {
        self.problem
            .objectives()
            .objectives()
            .first()
            .map_or(&[], |o| o.terms())
    }

    fn eval_value(&self, values: &[BigRational]) -> Option<core_value::Value> {
        let offset = self
            .problem
            .objectives()
            .levels()
            .next()
            .map_or(0, |(_, l)| l.offset());
        let total = self.costs().iter().try_fold(
            BigRational::from_integer(BigInt::from(offset)),
            |sum, (id, c)| {
                let v = values.get(id.slot())?;
                Some(sum + v * BigRational::from_integer(BigInt::from(*c)))
            },
        )?;
        core_value::Value::ratio(total.numer().to_i128()?, total.denom().to_i128()?)
    }
}

#[derive(Clone)]
struct Accepting {
    oracle: CompletionOracle,
    holds: Rc<member::Holds>,
}

impl acceptor::Acceptor for Accepting {
    type Witness = Witness;

    fn accept(
        &self,
        pt: &point::Point,
        meter: &mut work::Meter,
    ) -> Result<proof::Accepted<Witness>, acceptor::Refusal> {
        self.accept_paced(pt, meter, &mut job::Pace::idle())
    }

    fn accept_paced(
        &self,
        pt: &point::Point,
        meter: &mut work::Meter,
        pace: &mut job::Pace,
    ) -> Result<proof::Accepted<Witness>, acceptor::Refusal> {
        self.accept_source(pt, lazy::Source::Node, meter, pace)
    }

    fn accept_source(
        &self,
        pt: &point::Point,
        source: lazy::Source,
        meter: &mut work::Meter,
        pace: &mut job::Pace,
    ) -> Result<proof::Accepted<Witness>, acceptor::Refusal> {
        let is_node = source == lazy::Source::Node;
        let key = if pace.stopped().is_none() {
            self.oracle.integer_key(pt)
        } else {
            None
        };
        if let Some(ref k) = key
            && let Ok(g) = self.oracle.cache.lock()
            && let Some(cached) = g.get(k)
        {
            return match cached {
                CachedVerdict::Refuted => Err(acceptor::Refusal::new()),
                CachedVerdict::Accepted { values, value } => {
                    let w = Witness { values, value };
                    let rank = self.rank(&w);
                    Ok(proof::Accepted::new(w, rank))
                }
            };
        }

        let completed = completion::Completion::new(&self.oracle.problem, self.oracle.costs())
            .complete_paced(pt, pace);
        let cacheable = completed.counters().pivots >= CompletionCache::MIN_PIVOTS;
        meter.charge(
            work::Units::new(0),
            completion::Completion::tally(counter::Counters::default(), completed.counters()),
        );
        let (values, least) = match completed.verdict() {
            completion::Verdict::Met(vals) => (vals, true),
            completion::Verdict::Feasible(vals) => (vals, false),
            completion::Verdict::Refuted => {
                if cacheable
                    && let Some(k) = key
                    && let Ok(mut g) = self.oracle.cache.lock()
                {
                    g.insert(k, CachedVerdict::Refuted);
                }
                return Err(acceptor::Refusal::new());
            }
            completion::Verdict::Stopped => return Err(acceptor::Refusal::unread()),
            completion::Verdict::Undecided => {
                if is_node {
                    self.oracle.bump_undecided();
                }
                return Err(acceptor::Refusal::undecided());
            }
        };

        let Some(value) = self.oracle.eval_value(&values) else {
            if is_node {
                self.oracle.bump_undecided();
            }
            return Err(acceptor::Refusal::undecided());
        };
        if least
            && cacheable
            && let Some(k) = key
            && let Ok(mut g) = self.oracle.cache.lock()
        {
            g.insert(
                k,
                CachedVerdict::Accepted {
                    values: values.clone(),
                    value,
                },
            );
        }
        let w = Witness { values, value };
        let rank = self.rank(&w);
        if least {
            Ok(proof::Accepted::new(w, rank))
        } else {
            if is_node {
                self.oracle.bump_undecided();
            }
            Ok(proof::Accepted::unproved(w, rank))
        }
    }

    fn rank(&self, witness: &Witness) -> solution::Rank {
        solution::Rank::new(vec![witness.value], Vec::new())
    }
}

impl hold::HoldLowering for Accepting {
    fn hold(&self, lvl: level::Id, val: i128) -> Result<hold::Effect, invariant::Error> {
        self.holds.hold(lvl, val)
    }

    fn cap(&self, lvl: level::Id, val: i128) -> Result<hold::Effect, invariant::Error> {
        self.holds.cap(lvl, val)
    }

    fn support(&self, lvl: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        self.holds.support(lvl)
    }
}

impl milp_core::cut::base::BaseSource for Accepting {}
impl space::Space for Accepting {}

struct Lowered {
    problem: Arc<problem::MipProblem>,
    read: u64,
}

impl Lowered {
    fn new(problem: Arc<problem::MipProblem>) -> Self {
        let read = problem
            .rows()
            .iter()
            .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(u64::MAX))
            .fold(0_u64, u64::saturating_add);
        Self { problem, read }
    }
}

impl core_method::Emitted for Lowered {
    fn problem(&self) -> &problem::MipProblem {
        &self.problem
    }

    fn read(&self) -> u64 {
        self.read
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Ranker;

impl ledger::Hook for Ranker {
    type Witness = Witness;
    type Rank = solution::Rank;

    fn rank(&self, witness: &Witness, _lvl: level::Id) -> Option<solution::Rank> {
        Some(solution::Rank::new(vec![witness.value], Vec::new()))
    }

    fn value(&self, rank: &solution::Rank) -> core_value::Value {
        rank.value().unwrap_or(core_value::Value::from(i128::MAX))
    }

    fn participation(&self, _witness: &Witness) -> lex::levels::Participation {
        lex::levels::Participation::Taking
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LevelTag;

impl ledger::trace::Label for LevelTag {
    const FIELD: &'static str = "level";
}

struct Rules {
    problem: Arc<problem::MipProblem>,
}

impl lex::Plan<LevelTag> for Rules {
    fn rule(&self, index: usize) -> Result<level::Rule, invariant::Error> {
        let id = level::Id::new(u32::try_from(index).unwrap_or(u32::MAX));
        self.problem
            .objectives()
            .level(id)
            .map(level::Level::rule)
            .ok_or_else(|| invariant::Error::new(&"milp_cli::rules::unknown_level"))
    }
}

type Watched = component::Component<'static, formation::Layered<Accepting>, Ranker>;

struct Quiet;

impl<C> watch::Watch<C> for Quiet {
    fn start(&mut self, _index: usize, _components: &[C]) {}
    fn running(&mut self, _index: usize) {}
    fn ran(&mut self, _index: usize, _component: &C) {}
    fn end(&mut self, _components: &[C]) {}
}

impl lex::Observer<Ranker> for Quiet {
    fn slice(
        &mut self,
        _state: &state::MipState<kept::Kept<Ranker>>,
        _given: milp_search::portfolio::Given<method::Kind>,
    ) {
    }

    fn given(&mut self, _given: milp_search::portfolio::Given<method::Kind>) {}
}
