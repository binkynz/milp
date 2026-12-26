//! Implementation of `milp solve <file>` routed through `milp::mps` and `milp::model`.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use milp::{exact, exec, model, mps as facade_mps, options, outcome};
use milp_exact::number;
use milp_format::{mps, sol};

const MILLIS_PER_DAY: f64 = 86_400_000.0;

/// Input file and dispatch mode recorded on [`SolveSummary`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SolveTarget {
    /// Input MPS file path.
    pub file: String,
    /// Effective solve mode (`"lp"` or `"milp"`).
    pub mode: &'static str,
}

/// Terminal verdict and exact rational solution state recorded on [`SolveSummary`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SolveVerdict {
    /// Terminal verdict name.
    pub status: String,
    /// Exact primal objective in original MPS sense and units.
    pub objective: Option<exact::Rational>,
    /// Exact proven dual bound in original MPS sense and units.
    pub bound: Option<exact::Rational>,
    /// Named primal assignments in canonical order, if a solution was found.
    pub solution: Option<BTreeMap<String, exact::Rational>>,
}

/// Deterministic work, tree node, and elapsed wall-clock metrics recorded on [`SolveSummary`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct SolveMetrics {
    /// Deterministic work units spent.
    pub work: u64,
    /// Branch-and-bound nodes processed (`0` for pure LPs).
    pub nodes: u64,
    /// Elapsed wall-clock milliseconds.
    pub wall_ms: u128,
}

/// Optional proof output path and diagnostic detail recorded on [`SolveSummary`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SolveArtifacts {
    /// Path to the written VIPR proof certificate, if requested and certified.
    pub vipr: Option<String>,
    /// Optional diagnostic note.
    pub detail: Option<String>,
}

/// Structured summary of solving an MPS file via `milp solve`.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SolveSummary {
    /// Input problem target and effective solve mode.
    pub target: SolveTarget,
    /// Terminal verdict, exact bounds, and solution assignments.
    pub verdict: SolveVerdict,
    /// Deterministic work, node count, and wall time.
    pub metrics: SolveMetrics,
    /// Proof artifact path and optional diagnostic note.
    pub artifacts: SolveArtifacts,
}

/// Executes `milp solve <file>`.
pub fn run(args: crate::SolveArgs) -> Result<ExitCode, crate::CliError> {
    let started = Instant::now();
    if args.output.vipr.is_some() && args.mode == crate::SolveMode::Lp {
        return Err(crate::CliError::InvalidArg(
            "--vipr is not supported with --mode lp".to_owned(),
        ));
    }

    let parsed = mps::Mps::read(&args.file)
        .map_err(|e| crate::CliError::Mps(format!("reading MPS {}: {e}", args.file.display())))?;
    let opts = build_facade_options(&args)?;

    let mut summary = if let Some(vipr_path) = &args.output.vipr {
        solve_certified_mps(&args, parsed, &opts, vipr_path, started)?
    } else {
        let target = if args.mode == crate::SolveMode::Lp && parsed.has_integers() {
            parsed.relax_integrality()
        } else {
            parsed
        };
        let loaded =
            facade_mps::load_parsed(target).map_err(|e| crate::CliError::Mps(e.to_string()))?;
        let is_pure_lp = loaded.model().is_some_and(model::BuiltModel::is_pure_lp);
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
        solve_standard_mps(&args, &loaded, &opts, effective_mode, started)?
    };

    let sol_file_out = write_requested_solution(&args, &mut summary)?;
    emit_solve_output(&args, summary, sol_file_out)
}

fn write_requested_solution(
    args: &crate::SolveArgs,
    summary: &mut SolveSummary,
) -> Result<Option<String>, crate::CliError> {
    let Some(sol_path) = &args.output.solution else {
        return Ok(None);
    };
    if let Some(assignments) = &summary.verdict.solution {
        write_solution_file(
            sol_path,
            &summary.verdict.status,
            summary.verdict.objective.as_ref(),
            assignments,
        )?;
        return Ok(Some(sol_path.display().to_string()));
    }

    let note = "no feasible solution available to write";
    summary.artifacts.detail = Some(match summary.artifacts.detail.take() {
        Some(prev) => format!("{prev}; {note}"),
        None => note.to_owned(),
    });
    Ok(None)
}

fn emit_solve_output(
    args: &crate::SolveArgs,
    summary: SolveSummary,
    sol_file_out: Option<String>,
) -> Result<ExitCode, crate::CliError> {
    if args.output.json {
        let doc = serde_json::json!({
            "file": summary.target.file,
            "mode": summary.target.mode,
            "status": summary.verdict.status,
            "objective": summary.verdict.objective.as_ref().map(ToString::to_string),
            "bound": summary.verdict.bound.as_ref().map(ToString::to_string),
            "work": summary.metrics.work,
            "nodes": summary.metrics.nodes,
            "wall_ms": summary.metrics.wall_ms,
            "solution_file": sol_file_out,
            "vipr_file": summary.artifacts.vipr,
            "detail": summary.artifacts.detail,
        });
        let text = serde_json::to_string_pretty(&doc)
            .map_err(|e| crate::CliError::Format(format!("serializing JSON output: {e}")))?;
        println!("{text}");
    } else {
        println!("status {}", summary.verdict.status);
        println!("mode {}", summary.target.mode);
        println!(
            "objective {}",
            summary
                .verdict
                .objective
                .as_ref()
                .map_or_else(|| "none".to_owned(), ToString::to_string)
        );
        println!(
            "bound {}",
            summary
                .verdict
                .bound
                .as_ref()
                .map_or_else(|| "none".to_owned(), ToString::to_string)
        );
        println!("work {}", summary.metrics.work);
        println!("nodes {}", summary.metrics.nodes);
        println!("wall_ms {}", summary.metrics.wall_ms);
        if let Some(path) = sol_file_out {
            println!("solution {path}");
        }
        if let Some(path) = summary.artifacts.vipr {
            println!("vipr {path}");
        }
        if let Some(detail) = summary.artifacts.detail {
            println!("detail {detail}");
        }
    }

    let proven = matches!(
        summary.verdict.status.as_str(),
        "optimal" | "infeasible" | "unbounded"
    );
    Ok(if proven {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(3)
    })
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

fn build_limits(args: &crate::SolveArgs) -> Result<options::Limits, crate::CliError> {
    let mut limits = options::Limits::new();
    if let Some(units) = args.budget {
        let checked = options::WorkUnits::new(units)
            .map_err(|e| crate::CliError::InvalidArg(format!("invalid budget: {e}")))?;
        limits = limits.with_work(checked);
    }
    if let Some(time_limit) = build_time_limit(args.time_limit)? {
        limits = limits.with_time(time_limit);
    }

    Ok(limits)
}

fn build_proof_memory(mib: u64) -> Result<options::ByteLimit, crate::CliError> {
    options::ByteLimit::from_mib(mib)
        .map_err(|e| crate::CliError::InvalidArg(format!("invalid proof memory limit: {e}")))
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
    if ms_f64 > MILLIS_PER_DAY {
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
    let proof_mem = build_proof_memory(args.output.proof_memory_mib)?;
    let mut opts = options::Options::new()
        .with_limits(build_limits(args)?)
        .with_execution(build_execution(args.threads)?)
        .with_seed(args.seed);
    if args.output.vipr.is_some() {
        opts = opts.with_certification(options::Certification::new().with_proof_memory(proof_mem));
    }

    Ok(opts)
}

fn solve_standard_mps(
    args: &crate::SolveArgs,
    loaded: &facade_mps::LoadedMps,
    opts: &options::Options,
    effective_mode: &'static str,
    started: Instant,
) -> Result<SolveSummary, crate::CliError> {
    // Pure LPs automatically route through the exact LP solver inside `LoadedMps::solve`,
    // sharing its `milp_core::util::TimeoutWatchdog` and propagating spawn errors cleanly.
    let out = loaded
        .solve(opts)
        .map_err(|e| crate::CliError::Solve(e.to_string()))?;

    Ok(summarize_outcome(
        args,
        &out,
        SummaryContext {
            loaded,
            mode: effective_mode,
            polarity: ObjectivePolarity::Preserve,
            vipr_file: None,
            extra_detail: None,
            started,
        },
    ))
}

fn solve_certified_mps(
    args: &crate::SolveArgs,
    parsed: mps::Mps,
    opts: &options::Options,
    vipr_path: &Path,
    started: Instant,
) -> Result<SolveSummary, crate::CliError> {
    let has_nonzero_constant = !parsed.constant().is_zero();
    // Certified VIPR emission requires Minimize sense; orient Maximize MPS objectives via
    // `min (-c^T x)` so the emitted VIPR header matches `milp verify`'s negated-objective check.
    let (polarity, target_mps) = if parsed.sense() == mps::Sense::Maximise {
        (ObjectivePolarity::Negate, negate_mps_objective(&parsed))
    } else {
        (ObjectivePolarity::Preserve, parsed)
    };
    let target_loaded =
        facade_mps::load_parsed(target_mps).map_err(|e| crate::CliError::Mps(e.to_string()))?;

    let Some(mdl) = target_loaded.model() else {
        return Err(crate::CliError::Solve(
            "instance is trivially infeasible at load time; standalone VIPR proof unavailable"
                .to_owned(),
        ));
    };
    if target_loaded.is_scaled() {
        return Err(crate::CliError::Solve(
            "VIPR export requires an unscaled integer/rational-free MPS formulation".to_owned(),
        ));
    }
    if has_nonzero_constant {
        return Err(crate::CliError::Solve(
            "VIPR export requires an unscaled MPS formulation with zero objective constant offset"
                .to_owned(),
        ));
    }

    let out = mdl
        .solve_certified(opts)
        .map_err(|e| crate::CliError::Solve(e.to_string()))?;

    let mut written_vipr = None;
    let mut cert_detail = None;
    if let Some(cert) = out.certificate() {
        if cert.is_certified() {
            cert.write_vipr(vipr_path).map_err(|e| {
                crate::CliError::Format(format!("writing VIPR proof {}: {e}", vipr_path.display()))
            })?;
            written_vipr = Some(vipr_path.display().to_string());
        } else {
            cert_detail =
                Some("solve did not produce a complete VIPR certificate within budget".to_owned());
        }
    }

    Ok(summarize_outcome(
        args,
        &out,
        SummaryContext {
            loaded: &target_loaded,
            mode: "milp",
            polarity,
            vipr_file: written_vipr,
            extra_detail: cert_detail,
            started,
        },
    ))
}

fn negate_mps_objective(parsed: &mps::Mps) -> mps::Mps {
    let obj_row = parsed.objective();
    let columns: Vec<mps::Column> = parsed
        .columns()
        .iter()
        .map(|col| {
            let entries = col
                .entries
                .iter()
                .map(|entry| mps::Entry {
                    row: entry.row,
                    value: if Some(entry.row) == obj_row {
                        entry.value.negated()
                    } else {
                        entry.value.clone()
                    },
                })
                .collect();
            mps::Column {
                name: col.name.clone(),
                kind: col.kind,
                entries,
            }
        })
        .collect();

    let sections = mps::Sections::new(
        parsed.rows().to_vec(),
        columns,
        parsed.rhs().to_vec(),
        parsed.ranges().to_vec(),
        parsed.bounds().to_vec(),
    )
    .with_indicators(parsed.indicators().to_vec())
    .with_sos(parsed.sos().to_vec());

    mps::Mps::new(parsed.name().to_owned(), mps::Sense::Minimise, sections)
        .with_objname(parsed.objname().map(ToOwned::to_owned))
        .with_infinity(parsed.infinity().clone())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ObjectivePolarity {
    Preserve,
    Negate,
}

struct SummaryContext<'a> {
    loaded: &'a facade_mps::LoadedMps,
    mode: &'static str,
    polarity: ObjectivePolarity,
    vipr_file: Option<String>,
    extra_detail: Option<String>,
    started: Instant,
}

fn summarize_outcome(
    args: &crate::SolveArgs,
    out: &outcome::Outcome,
    ctx: SummaryContext<'_>,
) -> SolveSummary {
    let (status, stop_detail) = outcome_status_and_detail(out);
    let adjust = |val: &exact::Rational| match ctx.polarity {
        ObjectivePolarity::Preserve => val.clone(),
        ObjectivePolarity::Negate => val.negated(),
    };
    let objective = out.objective().map(adjust);
    let bound = out.dual_bound().map(adjust);
    let solution = extract_named_solution(ctx.loaded, out.solution());
    let stats = out.stats();
    let detail = match (stop_detail, ctx.extra_detail) {
        (Some(a), Some(b)) => Some(format!("{a}; {b}")),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    SolveSummary {
        target: SolveTarget {
            file: args.file.display().to_string(),
            mode: ctx.mode,
        },
        verdict: SolveVerdict {
            status: status.to_owned(),
            objective,
            bound,
            solution,
        },
        metrics: SolveMetrics {
            work: stats.work_units,
            nodes: stats.nodes,
            wall_ms: ctx.started.elapsed().as_millis(),
        },
        artifacts: SolveArtifacts {
            vipr: ctx.vipr_file,
            detail,
        },
    }
}

fn outcome_status_and_detail(out: &outcome::Outcome) -> (&'static str, Option<String>) {
    match out {
        outcome::Outcome::Optimal(_) => ("optimal", None),
        outcome::Outcome::Feasible(feas) => ("feasible", stop_reason_detail(feas.reason())),
        outcome::Outcome::Infeasible(_) => ("infeasible", None),
        outcome::Outcome::Unbounded(_) => ("unbounded", None),
        outcome::Outcome::Unknown(unk) => {
            if unk.is_infeasible_or_unbounded() {
                ("infeasible-or-unbounded", None)
            } else {
                ("unknown", stop_reason_detail(unk.reason()))
            }
        }
        _ => ("unknown", None),
    }
}

fn stop_reason_detail(reason: outcome::StopReason) -> Option<String> {
    match reason {
        outcome::StopReason::TimeLimit => Some("wall-clock time limit reached".to_owned()),
        outcome::StopReason::WorkLimit => Some("work budget reached".to_owned()),
        outcome::StopReason::NodeLimit => Some("node limit reached".to_owned()),
        outcome::StopReason::SolutionLimit => Some("solution limit reached".to_owned()),
        outcome::StopReason::MemoryLimit => Some("tree memory limit reached".to_owned()),
        outcome::StopReason::Cancelled => Some("solve cancelled".to_owned()),
        outcome::StopReason::Aborted => Some("solve aborted".to_owned()),
        _ => None,
    }
}

fn extract_named_solution(
    loaded: &facade_mps::LoadedMps,
    solution: Option<&outcome::Solution>,
) -> Option<BTreeMap<String, exact::Rational>> {
    let sol = solution?;
    let mut map = BTreeMap::new();
    for (name, var) in loaded.vars() {
        let val = sol.get(var).cloned().unwrap_or_else(exact::Rational::zero);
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
    if let Some((num, den)) = val.as_ratio_i128() {
        return number::Rational::new(num, den)
            .map_err(|e| crate::CliError::Solution(format!("converting rational {val}: {e}")));
    }

    Ok(number::Rational::from_big(val.to_big()))
}

#[cfg(test)]
mod tests {
    use milp::{exact, exec};
    use milp_format::mps;

    use crate::solve_cmd;

    #[test]
    fn execution_proof_memory_and_time_limit_validation_enforces_bounds() {
        assert!(solve_cmd::build_proof_memory(256).is_ok());
        assert!(solve_cmd::build_proof_memory(1).is_ok());
        assert!(solve_cmd::build_proof_memory(0).is_err());

        assert!(matches!(
            solve_cmd::build_execution(1),
            Ok(exec::Execution::Inline)
        ));
        assert!(matches!(
            solve_cmd::build_execution(4),
            Ok(exec::Execution::Dedicated(w)) if w.get() == 4
        ));
        assert!(solve_cmd::build_execution(0).is_err());

        assert!(solve_cmd::build_time_limit(None).is_ok());
        assert!(solve_cmd::build_time_limit(Some(0.25)).is_ok());
        assert!(solve_cmd::build_time_limit(Some(0.0)).is_err());
        assert!(solve_cmd::build_time_limit(Some(-1.0)).is_err());
        assert!(solve_cmd::build_time_limit(Some(f64::NAN)).is_err());
        assert!(solve_cmd::build_time_limit(Some(90_000.0)).is_err());
    }

    #[test]
    fn negate_mps_objective_preserves_constraints_and_flips_obj_coeffs() {
        let raw = "\
NAME          MAXTEST
OBJSENSE
 MAX
ROWS
 N  PROFIT
 L  CAP
COLUMNS
    A         PROFIT            5   CAP               2
    B         PROFIT           -3   CAP               1
RHS
    RHS1      CAP               4
BOUNDS
 UP BND       A                 2
 UP BND       B                 3
ENDATA
";
        let parsed = mps::Mps::parse(raw).expect("parses");
        let negated = solve_cmd::negate_mps_objective(&parsed);
        assert_eq!(negated.sense(), mps::Sense::Minimise);
        let a_obj = &negated
            .columns()
            .first()
            .expect("col A")
            .entries
            .first()
            .expect("entry A")
            .value;
        let b_obj = &negated
            .columns()
            .get(1)
            .expect("col B")
            .entries
            .first()
            .expect("entry B")
            .value;
        assert_eq!(a_obj.to_string(), "-5");
        assert_eq!(b_obj.to_string(), "3");

        let back = solve_cmd::facade_to_core_rational(&exact::Rational::new(7, 3).expect("7/3"))
            .expect("converts");
        assert_eq!(back.to_string(), "7/3");
    }
}
