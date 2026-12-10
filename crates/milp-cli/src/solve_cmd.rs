//! Implementation of `milp solve <file>` routed through `milp::mps`, `milp::model`, and `milp::lp`.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use milp::{exact, exec, lp, model, mps as facade_mps, options, outcome};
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

    let loaded = load_mps_for_mode(&args.file, args.mode)?;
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

    let mut summary = if let Some(vipr_path) = &args.output.vipr {
        solve_certified_mps(&args, &loaded, vipr_path, started)?
    } else if effective_mode == "lp" {
        solve_lp_mps(&args, &loaded, started)?
    } else {
        solve_standard_mps(&args, &loaded, effective_mode, started)?
    };

    let mut sol_file_out = None;
    if let Some(sol_path) = &args.output.solution {
        if let Some(assignments) = &summary.verdict.solution {
            write_solution_file(
                sol_path,
                &summary.verdict.status,
                summary.verdict.objective.as_ref(),
                assignments,
            )?;
            sol_file_out = Some(sol_path.display().to_string());
        } else {
            let note = "no feasible solution available to write";
            summary.artifacts.detail = Some(match summary.artifacts.detail.take() {
                Some(prev) => format!("{prev}; {note}"),
                None => note.to_owned(),
            });
        }
    }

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

fn load_mps_for_mode(
    path: &Path,
    mode: crate::SolveMode,
) -> Result<facade_mps::LoadedMps, crate::CliError> {
    if mode != crate::SolveMode::Lp {
        return facade_mps::load_file(path).map_err(|e| crate::CliError::Mps(e.to_string()));
    }

    let parsed = mps::Mps::read(path)
        .map_err(|e| crate::CliError::Mps(format!("reading MPS {}: {e}", path.display())))?;
    if !parsed.has_integers() {
        return facade_mps::load_file(path).map_err(|e| crate::CliError::Mps(e.to_string()));
    }

    let relaxed = parsed.relax_integrality();
    let text = relaxed.text().map_err(|e| {
        crate::CliError::Mps(format!("formatting relaxed MPS {}: {e}", path.display()))
    })?;

    facade_mps::load_str(&text).map_err(|e| crate::CliError::Mps(e.to_string()))
}

fn build_parallelism(threads: u16) -> Result<options::Parallelism, crate::CliError> {
    let workers = exec::WorkerCount::new(threads)
        .map_err(|e| crate::CliError::InvalidArg(format!("invalid thread count: {e}")))?;

    Ok(if workers.get() == 1 {
        options::Parallelism::sequential()
    } else {
        options::Parallelism::workers(workers)
    })
}

fn build_budget(budget: Option<u64>) -> Result<options::Budget, crate::CliError> {
    match budget {
        Some(units) => {
            let checked = options::WorkUnits::new(units)
                .map_err(|e| crate::CliError::InvalidArg(format!("invalid budget: {e}")))?;
            Ok(options::Budget::Work(checked))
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
    let mut opts = options::Options::new()
        .with_budget(build_budget(args.budget)?)
        .with_parallelism(build_parallelism(args.threads)?)
        .with_seed(args.seed);
    if let Some(limit) = build_time_limit(args.time_limit)? {
        opts = opts.with_time_limit(limit);
    }

    Ok(opts)
}

fn solve_lp_mps(
    args: &crate::SolveArgs,
    loaded: &facade_mps::LoadedMps,
    started: Instant,
) -> Result<SolveSummary, crate::CliError> {
    let facade_opts = build_facade_options(args)?;
    let Some(mdl) = loaded.model() else {
        return solve_standard_mps(args, loaded, "lp", started);
    };

    let mut lp_solver = match mdl.to_lp() {
        Ok(solver) => solver,
        Err(lp::LpError::NotPureLp { .. }) => {
            return solve_standard_mps(args, loaded, "lp", started);
        }
        Err(err) => return Err(crate::CliError::Solve(err.to_string())),
    };

    let mut lp_opts = lp::LpOptions::new();
    lp_opts.seed = args.seed;
    if let options::Budget::Work(units) = facade_opts.budget {
        let pivots = u32::try_from(units.get()).unwrap_or(u32::MAX);
        lp_opts = lp_opts.with_pivot_limit(pivots);
    }

    let cancel = exec::CancelToken::new();
    let _watchdog = facade_opts.time_limit.map(|limit| {
        lp_opts = lp_opts.clone().with_cancel(cancel.clone());
        LpWatchdog::spawn(cancel.clone(), limit.as_duration())
    });

    let lp_sol = lp_solver
        .solve_with(&lp_opts)
        .map_err(|e| crate::CliError::Solve(e.to_string()))?;

    let (status, objective, bound, detail) = match lp_sol.status() {
        lp::Status::Optimal => {
            let obj = lp_sol.objective().cloned();
            ("optimal", obj.clone(), obj, None)
        }
        lp::Status::Infeasible => ("infeasible", None, None, None),
        lp::Status::Unbounded => ("unbounded", None, None, None),
        lp::Status::Cutoff => (
            "unknown",
            None,
            lp_sol.safe_dual_bound().cloned(),
            Some("objective cutoff reached".to_owned()),
        ),
        lp::Status::Unsolved | _ => (
            "unknown",
            None,
            lp_sol.safe_dual_bound().cloned(),
            lp_sol.stop_reason().and_then(stop_reason_detail),
        ),
    };

    let solution = if lp_sol.status() == lp::Status::Optimal {
        let mut map = BTreeMap::new();
        for (name, var) in loaded.vars() {
            let val = lp_solver
                .var_for(var)
                .and_then(|lv| lp_sol.primal(lv))
                .cloned()
                .unwrap_or_else(exact::Rational::zero);
            map.insert(name.to_owned(), val);
        }
        Some(map)
    } else {
        None
    };

    Ok(SolveSummary {
        target: SolveTarget {
            file: args.file.display().to_string(),
            mode: "lp",
        },
        verdict: SolveVerdict {
            status: status.to_owned(),
            objective,
            bound,
            solution,
        },
        metrics: SolveMetrics {
            work: lp_sol.pivots(),
            nodes: 0,
            wall_ms: started.elapsed().as_millis(),
        },
        artifacts: SolveArtifacts { vipr: None, detail },
    })
}

fn solve_standard_mps(
    args: &crate::SolveArgs,
    loaded: &facade_mps::LoadedMps,
    effective_mode: &'static str,
    started: Instant,
) -> Result<SolveSummary, crate::CliError> {
    let opts = build_facade_options(args)?;
    let out = loaded
        .solve(&opts)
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
    loaded: &facade_mps::LoadedMps,
    vipr_path: &Path,
    started: Instant,
) -> Result<SolveSummary, crate::CliError> {
    if loaded.model().is_none() {
        return Err(crate::CliError::Solve(
            "instance is trivially infeasible at load time; standalone VIPR proof unavailable"
                .to_owned(),
        ));
    }
    if loaded.is_scaled() {
        return Err(crate::CliError::Solve(
            "VIPR export requires an unscaled integer/rational-free MPS formulation".to_owned(),
        ));
    }

    let parsed = mps::Mps::read(&args.file)
        .map_err(|e| crate::CliError::Mps(format!("reading MPS {}: {e}", args.file.display())))?;
    if !parsed.constant().is_zero() {
        return Err(crate::CliError::Solve(
            "VIPR export requires an unscaled MPS formulation with zero objective constant offset"
                .to_owned(),
        ));
    }

    let proof_mem = options::ProofMemoryLimit::from_mib(256)
        .map_err(|e| crate::CliError::InvalidArg(format!("proof memory limit: {e}")))?;
    let mut cert_opts = options::CertifiedOptions::new()
        .with_proof_memory(proof_mem)
        .with_budget(build_budget(args.budget)?)
        .with_parallelism(build_parallelism(args.threads)?)
        .with_seed(args.seed);
    if let Some(limit) = build_time_limit(args.time_limit)? {
        cert_opts = cert_opts.with_time_limit(limit);
    }

    // Certified VIPR emission requires Minimize sense; orient Maximize MPS objectives via
    // `min (-c^T x)` so the emitted VIPR header matches `milp verify`'s negated-objective check.
    let (polarity, cert_loaded_owned) = if parsed.sense() == mps::Sense::Maximise {
        let min_mps = negate_mps_objective(&parsed);
        let text = min_mps.text().map_err(|e| {
            crate::CliError::Mps(format!(
                "formatting minimized MPS {}: {e}",
                args.file.display()
            ))
        })?;
        let min_loaded =
            facade_mps::load_str(&text).map_err(|e| crate::CliError::Mps(e.to_string()))?;
        (ObjectivePolarity::Negate, Some(min_loaded))
    } else {
        (ObjectivePolarity::Preserve, None)
    };

    let target_loaded = cert_loaded_owned.as_ref().unwrap_or(loaded);
    let Some(mdl) = target_loaded.model() else {
        return Err(crate::CliError::Solve(
            "instance is trivially infeasible at load time; standalone VIPR proof unavailable"
                .to_owned(),
        ));
    };
    let out = mdl
        .solve_certified(&cert_opts)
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
            loaded: target_loaded,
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

struct LpWatchdog {
    done: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<thread::JoinHandle<()>>,
}

impl LpWatchdog {
    fn spawn(cancel: exec::CancelToken, duration: Duration) -> Self {
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let done_bg = Arc::clone(&done);
        let handle = thread::Builder::new()
            .name("milp-cli-lp-watchdog".to_owned())
            .spawn(move || {
                let deadline = Instant::now() + duration;
                let (lock, cvar) = &*done_bg;
                let Ok(mut guard) = lock.lock() else {
                    return;
                };
                while !*guard {
                    let now = Instant::now();
                    if now >= deadline {
                        cancel.cancel();
                        break;
                    }
                    let rem = deadline.saturating_duration_since(now);
                    let Ok((next_guard, _)) = cvar.wait_timeout(guard, rem) else {
                        break;
                    };
                    guard = next_guard;
                }
            })
            .ok();

        Self { done, handle }
    }
}

impl Drop for LpWatchdog {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.done;
        if let Ok(mut guard) = lock.lock() {
            *guard = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use milp::{exact, options};
    use milp_format::mps;

    use crate::solve_cmd;

    #[test]
    fn budget_parallelism_and_time_limit_validation_enforces_bounds() {
        assert!(solve_cmd::build_budget(None).is_ok());
        assert!(matches!(
            solve_cmd::build_budget(Some(42)),
            Ok(options::Budget::Work(w)) if w.get() == 42
        ));
        assert!(solve_cmd::build_budget(Some(0)).is_err());

        assert!(matches!(
            solve_cmd::build_parallelism(1),
            Ok(options::Parallelism::Sequential)
        ));
        assert!(matches!(
            solve_cmd::build_parallelism(4),
            Ok(options::Parallelism::Workers(w)) if w.get() == 4
        ));
        assert!(solve_cmd::build_parallelism(0).is_err());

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
