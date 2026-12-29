//! Internal deterministic LP benchmark and regression harness for `milp`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use milp_core::clock::{
    Deadline, DetClock, FamilyWeights, RunControl, RunLimits, Tallies, Work, WorkMark,
};
use milp_core::coord::{ObjectiveId, WorkerId};
use milp_core::exec::Execution;
use milp_core::raw::RawProblem;
use milp_core::scale::scale_problem;
use milp_format::mps::{ReadOptions, read_path};
use milp_simplex::{
    CertValue, EngineKind, LpOutcome, Model, Policy, PresolveMode, Session, SolveStrategy, solve,
};
use thiserror::Error;

/// Errors raised while loading, solving, or comparing benchmark instances.
#[derive(Debug, Error)]
enum BenchError {
    /// No matching `.mps` or `.mps.gz` files were discovered.
    #[error("no MPS files found in the provided paths")]
    NoInstances,
    /// Invalid CLI flag value.
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    /// Filesystem traversal failure.
    #[error("I/O error at `{path}`: {source}")]
    Io {
        /// Offending path.
        path: String,
        /// Underlying OS error.
        source: std::io::Error,
    },
    /// MPS parsing failure.
    #[error("failed to parse `{path}`: {source}")]
    Format {
        /// Source file path.
        path: String,
        /// Parser error.
        source: milp_format::Error,
    },
    /// Exact integer-grid scaling failure.
    #[error("failed to scale `{path}`: {source}")]
    Scale {
        /// Source file path.
        path: String,
        /// Scaling error.
        source: milp_core::scale::Error,
    },
    /// Simplex model conversion or solver error.
    #[error("solver error on `{path}`: {source}")]
    Solve {
        /// Source file path.
        path: String,
        /// Solver error.
        source: milp_simplex::Error,
    },
    /// Comparison configurations disagreed on outcome or exact objective.
    #[error("outcome mismatch on `{path}`: left={left}, right={right}")]
    Mismatch {
        /// Source file path.
        path: String,
        /// Left outcome summary.
        left: String,
        /// Right outcome summary.
        right: String,
    },
    /// Repeated runs diverged in outcome, work, or tallies.
    #[error("determinism violation on `{path}` at run {run}: {detail}")]
    NonDeterministic {
        /// Source file path.
        path: String,
        /// Zero-based run index that differed from run 0.
        run: usize,
        /// Human-readable mismatch summary.
        detail: String,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum StrategyArg {
    Simplex,
    Barrier,
    Auto,
}

impl From<StrategyArg> for SolveStrategy {
    fn from(value: StrategyArg) -> Self {
        match value {
            StrategyArg::Simplex => Self::Simplex,
            StrategyArg::Barrier => Self::Barrier,
            StrategyArg::Auto => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum EngineArg {
    Auto,
    Primal,
    Dual,
}

impl From<EngineArg> for EngineKind {
    fn from(value: EngineArg) -> Self {
        match value {
            EngineArg::Auto => Self::Auto,
            EngineArg::Primal => Self::Primal,
            EngineArg::Dual => Self::Dual,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PresolveArg {
    Standard,
    Off,
}

impl From<PresolveArg> for PresolveMode {
    fn from(value: PresolveArg) -> Self {
        match value {
            PresolveArg::Standard => Self::Standard,
            PresolveArg::Off => Self::Off,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CompareMode {
    Barrier,
    PrimalDual,
}

/// Command-line arguments for `milp-bench`.
#[derive(Debug, Parser)]
#[command(version = milp::version(), about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Solve one or more `.mps`/`.mps.gz` files (or directories) and print deterministic metrics.
    LpSweep {
        /// Files or directories containing `.mps` or `.mps.gz` problems.
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// High-level LP solution strategy.
        #[arg(long, value_enum, default_value_t = StrategyArg::Simplex)]
        strategy: StrategyArg,
        /// Simplex engine variant.
        #[arg(long, value_enum, default_value_t = EngineArg::Auto)]
        engine: EngineArg,
        /// Presolve reduction mode.
        #[arg(long, value_enum, default_value_t = PresolveArg::Standard)]
        presolve: PresolveArg,
        /// Optional iteration cap.
        #[arg(long)]
        iter_limit: Option<u64>,
        /// Optional deterministic work-unit cap.
        #[arg(long)]
        work_limit: Option<u64>,
    },
    /// Compare two solver configurations on one instance and verify exact agreement.
    Compare {
        /// Path to an `.mps` or `.mps.gz` file.
        file: PathBuf,
        /// Comparison pair to run.
        #[arg(long, value_enum, default_value_t = CompareMode::Barrier)]
        mode: CompareMode,
        /// Presolve reduction mode.
        #[arg(long, value_enum, default_value_t = PresolveArg::Standard)]
        presolve: PresolveArg,
    },
    /// Run repeated solves on one instance and assert bit-identical outcome, work, and tallies.
    Determinism {
        /// Path to an `.mps` or `.mps.gz` file.
        file: PathBuf,
        /// Number of repeated solves (must be >= 2).
        #[arg(long, default_value_t = 3)]
        runs: usize,
        /// High-level LP solution strategy.
        #[arg(long, value_enum, default_value_t = StrategyArg::Simplex)]
        strategy: StrategyArg,
    },
}

#[derive(Clone, Debug, PartialEq)]
struct RunReport {
    outcome: LpOutcome,
    tallies: Tallies,
}

fn outcome_status(outcome: &LpOutcome) -> &'static str {
    match outcome {
        LpOutcome::Optimal(_) => "optimal",
        LpOutcome::Infeasible(_) => "infeasible",
        LpOutcome::Unbounded(_) => "unbounded",
        LpOutcome::DualInfeasible => "dual_infeasible",
        LpOutcome::Stopped { .. } => "stopped",
    }
}

fn format_objective(obj: Option<&CertValue>) -> String {
    obj.map_or_else(|| "-".to_owned(), ToString::to_string)
}

fn format_outcome_summary(outcome: &LpOutcome) -> String {
    match outcome {
        LpOutcome::Optimal(cert) => format!("optimal({})", cert.objective()),
        LpOutcome::Infeasible(_) => "infeasible".to_owned(),
        LpOutcome::Unbounded(_) => "unbounded".to_owned(),
        LpOutcome::DualInfeasible => "dual_infeasible".to_owned(),
        LpOutcome::Stopped { kind, .. } => format!("stopped({kind:?})"),
    }
}

fn outcomes_agree(left: &LpOutcome, right: &LpOutcome) -> bool {
    match (left, right) {
        (LpOutcome::Optimal(a), LpOutcome::Optimal(b)) => a.objective() == b.objective(),
        (LpOutcome::Infeasible(_), LpOutcome::Infeasible(_))
        | (LpOutcome::Unbounded(_), LpOutcome::Unbounded(_))
        | (LpOutcome::DualInfeasible, LpOutcome::DualInfeasible) => true,
        (LpOutcome::Stopped { kind: a, .. }, LpOutcome::Stopped { kind: b, .. }) => a == b,
        (
            LpOutcome::Optimal(_)
            | LpOutcome::Infeasible(_)
            | LpOutcome::Unbounded(_)
            | LpOutcome::DualInfeasible
            | LpOutcome::Stopped { .. },
            _,
        ) => false,
    }
}

fn build_limits(iter_limit: Option<u64>, work_limit: Option<u64>) -> RunLimits {
    let mut limits = RunLimits::unbounded();
    if let Some(iters) = iter_limit {
        limits = limits.with_iter_limit(iters);
    }
    if let Some(units) = work_limit {
        let cap = Work::from_units(units);
        limits = limits.with_stop_deadline(Deadline::at(WorkMark::ZERO.saturating_add(cap)));
    }
    limits
}

fn is_mps_file(path: &Path) -> bool {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mps"))
    {
        return true;
    }
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
        && path
            .file_stem()
            .and_then(|stem| Path::new(stem).extension())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mps"))
}

fn collect_dir(dir: &Path, out: &mut BTreeSet<PathBuf>) -> Result<(), BenchError> {
    let entries = std::fs::read_dir(dir).map_err(|source| BenchError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| BenchError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let path = entry.path();
        if path.is_dir() {
            collect_dir(&path, out)?;
        } else if is_mps_file(&path) {
            let _ = out.insert(path);
        }
    }
    Ok(())
}

fn collect_instances(paths: &[PathBuf]) -> Result<Vec<PathBuf>, BenchError> {
    let mut unique = BTreeSet::new();
    for path in paths {
        if path.is_dir() {
            collect_dir(path, &mut unique)?;
        } else {
            let _ = unique.insert(path.clone());
        }
    }
    if unique.is_empty() {
        return Err(BenchError::NoInstances);
    }
    Ok(unique.into_iter().collect())
}

fn raw_to_model(raw: &RawProblem, label: &str) -> Result<Model, BenchError> {
    let scaled = scale_problem(raw).map_err(|source| BenchError::Scale {
        path: label.to_owned(),
        source,
    })?;
    Model::try_from_problem(&scaled.problem, ObjectiveId::new(0)).map_err(|source| {
        BenchError::Solve {
            path: label.to_owned(),
            source,
        }
    })
}

fn load_model(path: &Path) -> Result<Model, BenchError> {
    let label = path.display().to_string();
    let raw = read_path(path, ReadOptions::default()).map_err(|source| BenchError::Format {
        path: label.clone(),
        source,
    })?;
    raw_to_model(&raw, &label)
}

fn run_case(
    model: &Model,
    policy: Policy,
    limits: RunLimits,
    label: &str,
) -> Result<RunReport, BenchError> {
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut control = RunControl::new(&mut clock, limits);
    let exec = Execution::Inline;
    let outcome = match policy.presolve() {
        PresolveMode::Standard => solve(model, &policy, &exec, &mut control),
        PresolveMode::Off => {
            Session::new(model.clone(), policy).and_then(|mut s| s.solve(&exec, &mut control))
        }
    }
    .map_err(|source| BenchError::Solve {
        path: label.to_owned(),
        source,
    })?;
    let tallies = *control.tallies();
    Ok(RunReport { outcome, tallies })
}

fn cmd_lp_sweep(
    paths: &[PathBuf],
    strategy: StrategyArg,
    engine: EngineArg,
    presolve: PresolveArg,
    iter_limit: Option<u64>,
    work_limit: Option<u64>,
) -> Result<(), BenchError> {
    let files = collect_instances(paths)?;
    let policy = Policy::new()
        .with_strategy(strategy.into())
        .with_engine(engine.into())
        .with_presolve(presolve.into());
    let limits = build_limits(iter_limit, work_limit);
    println!(
        "{:<36} {:<16} {:<5} {:>12} {:>8} {:>9} {:>12} objective",
        "file", "status", "cert", "work", "iters", "refactors", "exact_solves"
    );
    for file in files {
        let label = file.display().to_string();
        let model = load_model(&file)?;
        let report = run_case(&model, policy, limits, &label)?;
        let cert = if report.outcome.is_certified_terminal() {
            "yes"
        } else {
            "no"
        };
        println!(
            "{:<36} {:<16} {:<5} {:>12} {:>8} {:>9} {:>12} {}",
            label,
            outcome_status(&report.outcome),
            cert,
            report.tallies.work.get(),
            report.tallies.iterations,
            report.tallies.refactorizations,
            report.tallies.exact_solves,
            format_objective(report.outcome.objective()),
        );
    }
    Ok(())
}

fn compare_models(
    model: &Model,
    left_label: &str,
    left_policy: Policy,
    right_label: &str,
    right_policy: Policy,
    path_label: &str,
) -> Result<(RunReport, RunReport), BenchError> {
    let left = run_case(model, left_policy, RunLimits::unbounded(), path_label)?;
    let right = run_case(model, right_policy, RunLimits::unbounded(), path_label)?;
    if !outcomes_agree(&left.outcome, &right.outcome) {
        return Err(BenchError::Mismatch {
            path: path_label.to_owned(),
            left: format!("{left_label}:{}", format_outcome_summary(&left.outcome)),
            right: format!("{right_label}:{}", format_outcome_summary(&right.outcome)),
        });
    }
    Ok((left, right))
}

fn cmd_compare(file: &Path, mode: CompareMode, presolve: PresolveArg) -> Result<(), BenchError> {
    let label = file.display().to_string();
    let model = load_model(file)?;
    let base = Policy::new().with_presolve(presolve.into());
    let (left_name, left_policy, right_name, right_policy) = match mode {
        CompareMode::Barrier => (
            "simplex",
            base.with_strategy(SolveStrategy::Simplex),
            "barrier",
            base.with_strategy(SolveStrategy::Barrier),
        ),
        CompareMode::PrimalDual => (
            "primal",
            base.with_engine(EngineKind::Primal),
            "dual",
            base.with_engine(EngineKind::Dual),
        ),
    };
    let (left, right) = compare_models(
        &model,
        left_name,
        left_policy,
        right_name,
        right_policy,
        &label,
    )?;
    let work_delta = i128::from(right.tallies.work.get()) - i128::from(left.tallies.work.get());
    let iter_delta = i128::from(right.tallies.iterations) - i128::from(left.tallies.iterations);
    println!(
        "{label}: {left_name}={} (work={}, iters={}) | {right_name}={} (work={}, iters={}) | delta(work={work_delta}, iters={iter_delta})",
        format_outcome_summary(&left.outcome),
        left.tallies.work.get(),
        left.tallies.iterations,
        format_outcome_summary(&right.outcome),
        right.tallies.work.get(),
        right.tallies.iterations,
    );
    Ok(())
}

fn check_determinism(
    model: &Model,
    policy: Policy,
    runs: usize,
    label: &str,
) -> Result<RunReport, BenchError> {
    if runs < 2 {
        return Err(BenchError::InvalidArg(
            "--runs must be at least 2".to_owned(),
        ));
    }
    let baseline = run_case(model, policy, RunLimits::unbounded(), label)?;
    for run in 1..runs {
        let current = run_case(model, policy, RunLimits::unbounded(), label)?;
        if current != baseline {
            return Err(BenchError::NonDeterministic {
                path: label.to_owned(),
                run,
                detail: format!(
                    "baseline=({}, {:?}), current=({}, {:?})",
                    format_outcome_summary(&baseline.outcome),
                    baseline.tallies,
                    format_outcome_summary(&current.outcome),
                    current.tallies,
                ),
            });
        }
    }
    Ok(baseline)
}

fn cmd_determinism(file: &Path, runs: usize, strategy: StrategyArg) -> Result<(), BenchError> {
    let label = file.display().to_string();
    let model = load_model(file)?;
    let policy = Policy::new().with_strategy(strategy.into());
    let report = check_determinism(&model, policy, runs, &label)?;
    println!(
        "{label}: deterministic across {runs} runs ({}, work={}, iters={}, exact_solves={})",
        format_outcome_summary(&report.outcome),
        report.tallies.work.get(),
        report.tallies.iterations,
        report.tallies.exact_solves,
    );
    Ok(())
}

fn run(cli: Cli) -> Result<(), BenchError> {
    match cli.command {
        Command::LpSweep {
            paths,
            strategy,
            engine,
            presolve,
            iter_limit,
            work_limit,
        } => cmd_lp_sweep(&paths, strategy, engine, presolve, iter_limit, work_limit),
        Command::Compare {
            file,
            mode,
            presolve,
        } => cmd_compare(&file, mode, presolve),
        Command::Determinism {
            file,
            runs,
            strategy,
        } => cmd_determinism(&file, runs, strategy),
    }
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_format::mps::read_str;

    use super::*;

    const SAMPLE_MPS: &str = "\
NAME          SAMPLE
ROWS
 N  OBJ
 L  R1
 L  R2
COLUMNS
    X1        OBJ       -1
    X1        R1         2
    X1        R2         1
    X2        OBJ       -1
    X2        R1         1
    X2        R2         2
RHS
    RHS1      R1         4
    RHS1      R2         4
ENDATA
";

    fn sample_model() -> Model {
        let raw = read_str(SAMPLE_MPS, ReadOptions::default()).expect("parse sample MPS");
        raw_to_model(&raw, "sample").expect("scale and convert sample")
    }

    #[test]
    fn sweep_compare_and_determinism_agree_on_synthetic_mps() {
        let model = sample_model();
        let base = Policy::new();
        let report = check_determinism(&model, base, 3, "sample").expect("deterministic");
        assert!(report.outcome.is_certified_terminal());
        assert_eq!(
            report.outcome.objective().map(ToString::to_string),
            Some("-8/3".to_owned())
        );

        let (primal, dual) = compare_models(
            &model,
            "primal",
            base.with_engine(EngineKind::Primal),
            "dual",
            base.with_engine(EngineKind::Dual),
            "sample",
        )
        .expect("primal and dual agree");
        assert_eq!(primal.outcome.objective(), dual.outcome.objective());

        let (simplex, barrier) = compare_models(
            &model,
            "simplex",
            base.with_strategy(SolveStrategy::Simplex),
            "barrier",
            base.with_strategy(SolveStrategy::Barrier),
            "sample",
        )
        .expect("simplex and barrier agree");
        assert_eq!(simplex.outcome.objective(), barrier.outcome.objective());
    }

    #[test]
    fn determinism_rejects_fewer_than_two_runs() {
        let model = sample_model();
        let err = check_determinism(&model, Policy::new(), 1, "sample").expect_err("runs < 2");
        assert!(matches!(err, BenchError::InvalidArg(_)));
    }
}
