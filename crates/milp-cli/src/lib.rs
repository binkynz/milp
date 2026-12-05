//! Clean `clap`-based command-line interface for `milp`.
//!
//! Provides four subcommands:
//! - `milp solve <file>`: solves `.mps` or `.mps.gz` LP/MILP instances with exact rescaling,
//!   optional VIPR proof export, exact solution writing, and JSON reporting.
//! - `milp check <file> <solution>`: independently verifies any solution in 100% exact arithmetic.
//! - `milp verify <file> <proof.vipr>`: independently verifies a VIPR 1.0 proof certificate.
//! - `milp bench <fetch|run|diff>`: fetches verified Netlib/MIPLIB benchmark suites via `curl`,
//!   runs a unified exact benchmark harness, and diffs paired TSV ledgers with regression gates.

pub mod bench_cmd;
pub mod check_cmd;
pub mod solve_cmd;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};

/// Exact, deterministic LP and MILP solver, verifier, and benchmark suite CLI.
#[derive(Debug, Parser)]
#[command(
    name = "milp",
    version,
    about = "Exact deterministic LP/MILP solver, checker, VIPR verifier, and benchmark runner"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

/// Top-level CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Solve an `.mps` or `.mps.gz` LP/MILP file.
    Solve(SolveArgs),
    /// Independently check a solution file against an MPS model in exact arithmetic.
    Check(CheckArgs),
    /// Independently verify a VIPR 1.0 proof certificate against an MPS model.
    Verify(VerifyArgs),
    /// Fetch, run, and diff Netlib and MIPLIB 2017 benchmark suites.
    #[command(subcommand)]
    Bench(BenchCommand),
}

/// Mode selection for `milp solve`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum SolveMode {
    /// Automatically solve as LP when no integer variables exist, otherwise as MILP.
    #[default]
    Auto,
    /// Relax integrality and solve as a pure linear program via `milp-simplex`.
    Lp,
    /// Solve as a mixed-integer linear program via calibrated branch-and-cut search.
    Milp,
}

/// Arguments for `milp solve`.
#[derive(Debug, Args)]
pub struct SolveArgs {
    /// Path to an `.mps` or `.mps.gz` problem file.
    pub file: PathBuf,
    /// Dispatch mode (`auto`, `lp`, or `milp`).
    #[arg(long, value_enum, default_value_t = SolveMode::Auto)]
    pub mode: SolveMode,
    /// Calibrated deterministic work budget multiplier (each unit = 441,706 work ticks; default: unlimited).
    #[arg(long)]
    pub budget: Option<u32>,
    /// Optional wall-clock safety net in seconds.
    #[arg(long)]
    pub time_limit: Option<f64>,
    /// Optional path to a JSON settings file overriding solver configuration.
    #[arg(long)]
    pub settings: Option<PathBuf>,
    /// Write the exact primal solution to `<path>` (`.sol` or `.json`).
    #[arg(long)]
    pub solution: Option<PathBuf>,
    /// Record and write an exact VIPR 1.0 proof certificate to `<path>`.
    #[arg(long)]
    pub vipr: Option<PathBuf>,
    /// Emit structured JSON output instead of human-readable text.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `milp check`.
#[derive(Debug, Args)]
pub struct CheckArgs {
    /// Path to the `.mps` or `.mps.gz` model file.
    pub file: PathBuf,
    /// Path to the solution file (`.sol`, `.sol.gz`, or `.json`).
    pub solution: PathBuf,
    /// Check as a linear relaxation (ignore integrality requirements).
    #[arg(long)]
    pub relaxed: bool,
    /// Emit structured JSON output.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `milp verify`.
#[derive(Debug, Args)]
pub struct VerifyArgs {
    /// Path to the `.mps` or `.mps.gz` model file.
    pub file: PathBuf,
    /// Path to the `.vipr` proof certificate file.
    pub proof: PathBuf,
    /// Emit structured JSON output.
    #[arg(long)]
    pub json: bool,
}

/// Benchmark suite selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SuiteKind {
    /// Netlib LP + Kennington suite (109 instances).
    Netlib,
    /// MIPLIB 2017 benchmark suite (185 instances).
    Miplib,
}

/// LP scaling mode for Netlib runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum ScaleMode {
    /// Four-pass alternating power-of-two row/column matrix equilibration.
    #[default]
    Equilibrated,
    /// Standard box/row power-of-two scaling without matrix equilibration.
    None,
}

/// Benchmark subcommands under `milp bench`.
#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Fetch and SHA-256-verify benchmark files into the local cache using `curl`.
    Fetch(FetchArgs),
    /// Run a unified exact benchmark sweep over Netlib or MIPLIB 2017.
    Run(RunArgs),
    /// Compare two benchmark TSV outputs and optionally enforce regression gates.
    Diff(DiffArgs),
}

/// Arguments for `milp bench fetch`.
#[derive(Debug, Args)]
pub struct FetchArgs {
    /// Benchmark suite to fetch (`netlib` or `miplib`).
    #[arg(long, value_enum)]
    pub suite: SuiteKind,
    /// Override benchmark cache directory (defaults to `$MILP_BENCH_CACHE` or `~/.cache/milp/benchmarks/`).
    #[arg(long)]
    pub cache: Option<PathBuf>,
    /// Override manifest TSV path (defaults to `bench/manifests/<suite>.tsv`).
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Comma-separated list of instance names (or MIPLIB panel tag like `tight-gap` / `no-inc`) to fetch.
    #[arg(long)]
    pub only: Option<String>,
}

/// Arguments for `milp bench run`.
#[derive(Debug, Args)]
pub struct RunArgs {
    /// Benchmark suite to execute (`netlib` or `miplib`).
    #[arg(long, value_enum)]
    pub suite: SuiteKind,
    /// Override manifest TSV path (defaults to `bench/manifests/<suite>.tsv`).
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Directory containing benchmark files (defaults to `<cache>/<suite>`).
    #[arg(long)]
    pub data: Option<PathBuf>,
    /// Number of parallel worker threads.
    #[arg(long, default_value_t = 1)]
    pub workers: usize,
    /// Calibrated work budget multiplier for MIPLIB (default: 16).
    #[arg(long, default_value_t = 16)]
    pub budget: u32,
    /// LP matrix scaling mode for Netlib (`equilibrated` or `none`).
    #[arg(long, value_enum, default_value_t = ScaleMode::Equilibrated)]
    pub scale: ScaleMode,
    /// Optional JSON settings file overriding solver configuration.
    #[arg(long)]
    pub settings: Option<PathBuf>,
    /// Comma-separated filter of instance names or MIPLIB panel tags (`tight-gap`, `no-inc`, `proven`).
    #[arg(long)]
    pub only: Option<String>,
    /// Optional per-instance wall-clock timeout in seconds.
    #[arg(long)]
    pub timeout: Option<f64>,
    /// Number of deterministic row/column permutations per instance (default: 1).
    #[arg(long, default_value_t = 1)]
    pub permutations: u32,
    /// Write results to `<path>` (`.tsv` or `.json`) in addition to printing to stdout.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// Arguments for `milp bench diff`.
#[derive(Debug, Args)]
pub struct DiffArgs {
    /// Baseline benchmark TSV ledger.
    pub base: PathBuf,
    /// Candidate benchmark TSV ledger.
    pub cand: PathBuf,
    /// Enforce Netlib regression gate (zero new wrong/unsolved, no loss in exact count).
    #[arg(long, conflicts_with = "gate_miplib")]
    pub gate_netlib: bool,
    /// Enforce MIPLIB regression gate (zero wrong, no loss in proven/incumbent/bounded counts).
    #[arg(long, conflicts_with = "gate_netlib")]
    pub gate_miplib: bool,
}

/// Parses command-line arguments from the environment and runs the selected subcommand.
pub fn run_from_env() -> ExitCode {
    let cli = Cli::parse();
    dispatch(cli)
}

/// Dispatches an already-parsed [`Cli`] command and returns its process [`ExitCode`].
pub fn dispatch(cli: Cli) -> ExitCode {
    let result = match cli.command {
        Command::Solve(args) => solve_cmd::run(args),
        Command::Check(args) => check_cmd::run_check(args),
        Command::Verify(args) => check_cmd::run_verify(args),
        Command::Bench(cmd) => bench_cmd::run(cmd),
    };

    match result {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
