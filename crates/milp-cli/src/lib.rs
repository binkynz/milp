//! Clean `clap`-based command-line interface for `milp`.
//!
//! Provides three subcommands:
//! - `milp solve <file>`: solves `.mps` or `.mps.gz` LP/MILP instances via `milp::mps` and
//!   `milp::model::BuiltModel` with optional VIPR proof export, exact solution writing, and JSON
//!   reporting.
//! - `milp check <file> <solution>`: independently verifies any solution in 100% exact arithmetic
//!   using `milp::check` and `milp_format::sol`.
//! - `milp verify <file> <proof.vipr>`: independently verifies a VIPR 1.0 proof certificate using
//!   `milp::certificate::verify_vipr_str` and `milp_format::vipr`.

pub mod check_cmd;
pub mod solve_cmd;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use thiserror::Error;

/// Errors returned by `milp` CLI command execution.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum CliError {
    /// Invalid CLI flag, argument, or option combination.
    #[error("{0}")]
    InvalidArg(String),
    /// Filesystem I/O failure.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Associated file path.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// MPS parsing or scaling failure.
    #[error("{0}")]
    Mps(String),
    /// Solver invocation failure.
    #[error("{0}")]
    Solve(String),
    /// Solution parsing, writing, or formatting failure.
    #[error("{0}")]
    Solution(String),
    /// Certificate export or JSON formatting failure.
    #[error("{0}")]
    Format(String),
}

/// Exact, deterministic LP and MILP solver and verifier CLI.
#[derive(Debug, Parser)]
#[command(
    name = "milp",
    version,
    about = "Exact deterministic LP/MILP solver, checker, and VIPR proof verifier"
)]
pub struct Cli {
    /// Selected subcommand.
    #[command(subcommand)]
    pub command: Command,
}

/// Top-level CLI subcommands.
#[non_exhaustive]
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Solve an `.mps` or `.mps.gz` LP/MILP file.
    Solve(SolveArgs),
    /// Independently check a solution file against an MPS model in exact arithmetic.
    Check(CheckArgs),
    /// Independently verify a VIPR 1.0 proof certificate against an MPS model.
    Verify(VerifyArgs),
}

/// Mode selection for `milp solve`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum SolveMode {
    /// Automatically solve as LP when no integer variables exist, otherwise as MILP.
    #[default]
    Auto,
    /// Relax integrality and solve as a pure linear program.
    Lp,
    /// Solve as a mixed-integer linear program.
    Milp,
}

/// Output serialization options for `milp solve`.
#[non_exhaustive]
#[derive(Debug, Args)]
pub struct SolveOutputArgs {
    /// Write the exact primal solution to `<path>` (`.sol`, `.sol.gz`, `.json`, or `.json.gz`).
    #[arg(long)]
    pub solution: Option<PathBuf>,
    /// Record and write an exact VIPR 1.0 proof certificate to `<path>`.
    #[arg(long)]
    pub vipr: Option<PathBuf>,
    /// Maximum per-level proof buffer size in MiB for `--vipr`.
    #[arg(long, default_value_t = 256)]
    pub proof_memory_mib: u64,
    /// Emit structured JSON output instead of human-readable text.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `milp solve`.
#[non_exhaustive]
#[derive(Debug, Args)]
pub struct SolveArgs {
    /// Path to an `.mps` or `.mps.gz` problem file.
    pub file: PathBuf,
    /// Dispatch mode (`auto`, `lp`, or `milp`).
    #[arg(long, value_enum, default_value_t = SolveMode::Auto)]
    pub mode: SolveMode,
    /// Deterministic work-unit budget (must be >= 1; default: unlimited).
    #[arg(long)]
    pub budget: Option<u64>,
    /// Optional wall-clock safety net in seconds.
    #[arg(long)]
    pub time_limit: Option<f64>,
    /// Number of parallel worker threads (`>= 1`).
    #[arg(long, default_value_t = 1)]
    pub threads: u16,
    /// Deterministic pseudo-random steering seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Solution, VIPR certificate, and JSON output flags.
    #[command(flatten)]
    pub output: SolveOutputArgs,
}

/// Arguments for `milp check`.
#[non_exhaustive]
#[derive(Debug, Args)]
pub struct CheckArgs {
    /// Path to the `.mps` or `.mps.gz` model file.
    pub file: PathBuf,
    /// Path to the solution file (`.sol`, `.sol.gz`, `.json`, or `.json.gz`).
    pub solution: PathBuf,
    /// Check as a linear relaxation (ignore integrality requirements).
    #[arg(long)]
    pub relaxed: bool,
    /// Emit structured JSON output.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `milp verify`.
#[non_exhaustive]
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
    };

    match result {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
