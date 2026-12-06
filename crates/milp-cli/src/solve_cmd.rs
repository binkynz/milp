//! Implementation of `milp solve <file>` routed through `milp::mps` and `milp::solve`.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use milp::{exact, exec, model, mps as facade_mps, options, solve};
use milp_core::raw;
use milp_exact::{decimal, number};
use milp_format::{mps, sol};
/// Structured summary of solving an MPS file via `milp solve`.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SolveSummary {
    /// Input MPS file path.
    pub file: String,
    /// Effective solve mode (`"lp"` or `"milp"`).
    pub mode: &'static str,
    /// Terminal verdict name.
    pub status: String,
    /// Exact primal objective in original MPS sense and units.
    pub objective: Option<exact::Rational>,
    /// Exact proven dual bound in original MPS sense and units.
    pub bound: Option<exact::Rational>,
    /// Named primal assignments in canonical order, if a solution was found.
    pub solution: Option<BTreeMap<String, exact::Rational>>,
    /// Deterministic work units spent.
    pub work: u64,
    /// Branch-and-bound nodes processed (`0` for pure LPs).
    pub nodes: u64,
    /// Elapsed wall-clock milliseconds.
    pub wall_ms: u128,
    /// Path to the written VIPR proof certificate, if requested and certified.
    pub vipr: Option<String>,
    /// Optional diagnostic note.
    pub detail: Option<String>,
}

/// Executes `milp solve <file>`.
pub fn run(args: crate::SolveArgs) -> Result<ExitCode, crate::CliError> {
    let started = Instant::now();
    if args.vipr.is_some() && args.mode == crate::SolveMode::Lp {
        return Err(crate::CliError::InvalidArg(
            "--vipr is not supported with --mode lp".to_owned(),
        ));
    }

    let loaded = load_mps_for_mode(&args.file, args.mode)?;
    let is_pure_lp = loaded.model().is_some_and(model::Model::is_pure_lp);
    let effective_mode = match args.mode {
        crate::SolveMode::Lp => "lp",
        crate::SolveMode::Milp => "milp",
        crate::SolveMode::Auto => {
            if is_pure_lp {
                "lp"
            } else {
                "milp"
            }
        }
    };

    let mut summary = if let Some(vipr_path) = &args.vipr {
        solve_certified_mps(&args, &loaded, vipr_path, started)?
    } else {
        solve_standard_mps(&args, &loaded, effective_mode, started)?
    };

    let mut sol_file_out = None;
    if let Some(sol_path) = &args.solution {
        if let Some(assignments) = &summary.solution {
            write_solution_file(
                sol_path,
                &summary.status,
                summary.objective.as_ref(),
                assignments,
            )?;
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
        let doc = serde_json::json!({
            "file": summary.file,
            "mode": summary.mode,
            "status": summary.status,
            "objective": summary.objective.as_ref().map(ToString::to_string),
            "bound": summary.bound.as_ref().map(ToString::to_string),
            "work": summary.work,
            "nodes": summary.nodes,
            "wall_ms": summary.wall_ms,
            "solution_file": sol_file_out,
            "vipr_file": summary.vipr,
            "detail": summary.detail,
        });
        let text = serde_json::to_string_pretty(&doc)
            .map_err(|e| crate::CliError::Format(format!("serializing JSON output: {e}")))?;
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

fn load_mps_for_mode(
    path: &Path,
    mode: crate::SolveMode,
) -> Result<facade_mps::LoadedMps, crate::CliError> {
    if mode != crate::SolveMode::Lp {
        return facade_mps::load_file(path).map_err(|e| crate::CliError::Mps(e.to_string()));
    }

    let parsed = mps::Mps::read(path)
        .map_err(|e| crate::CliError::Mps(format!("reading MPS {}: {e}", path.display())))?;
    let has_integers = parsed.kinds().contains(&raw::RawVarKind::Integer);
    if !has_integers {
        return facade_mps::load_file(path).map_err(|e| crate::CliError::Mps(e.to_string()));
    }

    let relaxed = relax_mps_integrality(&parsed);
    let text = relaxed.text().map_err(|e| {
        crate::CliError::Mps(format!("formatting relaxed MPS {}: {e}", path.display()))
    })?;

    facade_mps::load_str(&text).map_err(|e| crate::CliError::Mps(e.to_string()))
}

fn relax_mps_integrality(parsed: &mps::Mps) -> mps::Mps {
    let columns: Vec<mps::Column> = parsed
        .columns()
        .iter()
        .map(|col| mps::Column {
            name: col.name.clone(),
            kind: raw::RawVarKind::Continuous,
            entries: col.entries.clone(),
        })
        .collect();

    let mut bounds = Vec::with_capacity(parsed.bounds().len());
    for b in parsed.bounds() {
        match b.kind {
            mps::Limit::IntegerLower => bounds.push(mps::Bound {
                column: b.column,
                kind: mps::Limit::Lower,
                value: b.value.clone(),
            }),
            mps::Limit::IntegerUpper => bounds.push(mps::Bound {
                column: b.column,
                kind: mps::Limit::Upper,
                value: b.value.clone(),
            }),
            mps::Limit::Binary => {
                bounds.push(mps::Bound {
                    column: b.column,
                    kind: mps::Limit::Lower,
                    value: Some(decimal::Decimal::integer(0)),
                });
                bounds.push(mps::Bound {
                    column: b.column,
                    kind: mps::Limit::Upper,
                    value: Some(decimal::Decimal::integer(1)),
                });
            }
            other => bounds.push(mps::Bound {
                column: b.column,
                kind: other,
                value: b.value.clone(),
            }),
        }
    }

    let sections = mps::Sections::new(
        parsed.rows().to_vec(),
        columns,
        parsed.rhs().to_vec(),
        parsed.ranges().to_vec(),
        bounds,
    );
    mps::Mps::new(parsed.name().to_owned(), parsed.sense(), sections)
        .with_objname(parsed.objname().map(ToOwned::to_owned))
        .with_infinity(parsed.infinity().clone())
}

fn build_execution(threads: u16) -> Result<exec::Execution, crate::CliError> {
    let workers = exec::WorkerCount::new(threads)
        .map_err(|e| crate::CliError::InvalidArg(format!("invalid thread count: {e}")))?;

    Ok(if workers.get() == 1 {
        exec::Execution::Inline
    } else {
        exec::Execution::Dedicated(workers)
    })
}

fn build_budget(budget: Option<u64>) -> Result<options::Budget, crate::CliError> {
    match budget {
        Some(ticks) => {
            let checked = options::WorkTicks::new(ticks)
                .map_err(|e| crate::CliError::InvalidArg(format!("invalid budget: {e}")))?;
            Ok(options::Budget::Ticks(checked))
        }
        None => Ok(options::Budget::Unlimited),
    }
}

fn build_time_limit(secs: Option<f64>) -> Result<Option<options::TimeLimit>, crate::CliError> {
    let Some(secs) = secs else {
        return Ok(None);
    };
    if !secs.is_finite() || secs <= 0.0 {
        return Err(crate::CliError::InvalidArg(
            "time limit must be a positive finite number of seconds".to_owned(),
        ));
    }
    let ms_f64 = (secs * 1000.0).ceil();
    if ms_f64 > 86_400_000.0 {
        return Err(crate::CliError::InvalidArg(
            "time limit exceeds 24 hour maximum".to_owned(),
        ));
    }
    let ms = ms_f64.max(1.0) as u64;
    let limit = options::TimeLimit::from_millis(ms)
        .map_err(|e| crate::CliError::InvalidArg(format!("invalid time limit: {e}")))?;

    Ok(Some(limit))
}

fn build_facade_options(args: &crate::SolveArgs) -> Result<options::Options, crate::CliError> {
    let mut opts = options::Options::default()
        .with_budget(build_budget(args.budget)?)
        .with_execution(build_execution(args.threads)?)
        .with_seed(args.seed);
    if let Some(limit) = build_time_limit(args.time_limit)? {
        opts = opts.with_time_limit(limit);
    }

    Ok(opts)
}

fn solve_standard_mps(
    args: &crate::SolveArgs,
    loaded: &facade_mps::LoadedMps,
    effective_mode: &'static str,
    started: Instant,
) -> Result<SolveSummary, crate::CliError> {
    let opts = build_facade_options(args)?;
    let outcome = loaded
        .solve(&opts)
        .map_err(|e| crate::CliError::Solve(e.to_string()))?;

    let solution = extract_named_solution(loaded, outcome.solution());
    let stats = outcome.stats();
    let detail = match outcome.stop_reason() {
        solve::StopReason::TimeLimit => Some("wall-clock time limit reached".to_owned()),
        solve::StopReason::WorkLimit => Some("work budget reached".to_owned()),
        solve::StopReason::MemoryLimit => Some("tree memory limit reached".to_owned()),
        _ => None,
    };

    Ok(SolveSummary {
        file: args.file.display().to_string(),
        mode: effective_mode,
        status: status_name(outcome.status()).to_owned(),
        objective: outcome.objective().cloned(),
        bound: outcome.bound().cloned(),
        solution,
        work: stats.work_units,
        nodes: stats.nodes,
        wall_ms: started.elapsed().as_millis(),
        vipr: None,
        detail,
    })
}

fn solve_certified_mps(
    args: &crate::SolveArgs,
    loaded: &facade_mps::LoadedMps,
    vipr_path: &Path,
    started: Instant,
) -> Result<SolveSummary, crate::CliError> {
    let Some(mdl) = loaded.model() else {
        return Err(crate::CliError::Solve(
            "instance is trivially infeasible at load time; standalone VIPR proof unavailable"
                .to_owned(),
        ));
    };
    if loaded.is_scaled() {
        return Err(crate::CliError::Solve(
            "VIPR export requires an unscaled integer/rational-free MPS formulation".to_owned(),
        ));
    }

    let proof_mem = options::ProofMemoryLimit::from_mib(256)
        .map_err(|e| crate::CliError::InvalidArg(format!("proof memory limit: {e}")))?;
    let mut cert_opts = options::CertifiedOptions::new(proof_mem)
        .with_budget(build_budget(args.budget)?)
        .with_execution(build_execution(args.threads)?)
        .with_seed(args.seed);
    if let Some(limit) = build_time_limit(args.time_limit)? {
        cert_opts = cert_opts.with_time_limit(limit);
    }

    let outcome = mdl
        .solve_certified(&cert_opts)
        .map_err(|e| crate::CliError::Solve(e.to_string()))?;

    let mut written_vipr = None;
    if let Some(cert) = outcome.certificate()
        && cert.is_certified()
    {
        cert.write_vipr(vipr_path).map_err(|e| {
            crate::CliError::Format(format!("writing VIPR proof {}: {e}", vipr_path.display()))
        })?;
        written_vipr = Some(vipr_path.display().to_string());
    }

    let solution = extract_named_solution(loaded, outcome.solution());
    let stats = outcome.stats();

    Ok(SolveSummary {
        file: args.file.display().to_string(),
        mode: "milp",
        status: status_name(outcome.status()).to_owned(),
        objective: outcome.objective().cloned(),
        bound: outcome.bound().cloned(),
        solution,
        work: stats.work_units,
        nodes: stats.nodes,
        wall_ms: started.elapsed().as_millis(),
        vipr: written_vipr,
        detail: if outcome.certificate().is_some_and(|c| !c.is_certified()) {
            Some("solve did not produce a complete VIPR certificate within budget".to_owned())
        } else {
            None
        },
    })
}

fn extract_named_solution(
    loaded: &facade_mps::LoadedMps,
    solution: Option<&solve::Solution>,
) -> Option<BTreeMap<String, exact::Rational>> {
    let sol = solution?;
    let mut map = BTreeMap::new();
    for (name, var) in loaded.vars() {
        let val = sol
            .value(var)
            .cloned()
            .unwrap_or_else(exact::Rational::zero);
        map.insert(name.to_owned(), val);
    }

    Some(map)
}

fn write_solution_file(
    path: &Path,
    status: &str,
    objective: Option<&exact::Rational>,
    assignments: &BTreeMap<String, exact::Rational>,
) -> Result<(), crate::CliError> {
    let obj = objective.map(facade_to_core_rational).transpose()?;
    let mut values = BTreeMap::new();
    for (name, val) in assignments {
        if !val.is_zero() {
            values.insert(name.clone(), facade_to_core_rational(val)?);
        }
    }
    let record = sol::SolutionRecord {
        status: Some(status.to_owned()),
        objective: obj,
        values,
    };

    sol::write_file(path, &record)
        .map_err(|e| crate::CliError::Solution(format!("writing solution {}: {e}", path.display())))
}

fn facade_to_core_rational(val: &exact::Rational) -> Result<number::Rational, crate::CliError> {
    if let Some((num, den)) = val.as_ratio() {
        return number::Rational::new(num, den)
            .map_err(|e| crate::CliError::Solution(format!("converting rational {val}: {e}")));
    }

    val.to_string()
        .parse::<number::Rational>()
        .map_err(|e| crate::CliError::Solution(format!("converting rational {val}: {e}")))
}

fn status_name(status: solve::Verdict) -> &'static str {
    match status {
        solve::Verdict::Optimal => "optimal",
        solve::Verdict::Infeasible => "infeasible",
        solve::Verdict::Unbounded => "unbounded",
        solve::Verdict::InfeasibleOrUnbounded => "infeasible-or-unbounded",
        solve::Verdict::Feasible => "feasible",
        solve::Verdict::Unknown => "unknown",
        solve::Verdict::Unproven => "unproven",
        _ => "unknown",
    }
}
