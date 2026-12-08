//! Unified benchmark fetcher, parallel exact runner, and paired TSV diff/gate driver for
//! Netlib+Kennington (109) and MIPLIB 2017 (185).

pub mod diff;
mod fetch;
pub mod miplib;
pub mod netlib;
mod runner;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use milp_mip::config;
use milp_testkit::manifest;

/// Deterministic work units per calibrated benchmark budget unit.
pub const WORK_UNITS_PER_BUDGET_UNIT: u64 = 441_706;

/// Errors returned by `milp-bench` CLI commands and ledger/manifest helpers.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum BenchError {
    /// Invalid CLI flag or argument combination.
    #[error("{0}")]
    InvalidArg(String),
    /// Manifest loading or SHA-256 verification failure.
    #[error(transparent)]
    Manifest(#[from] manifest::ManifestError),
    /// Filesystem I/O error.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// File or directory path.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// External download failure via `curl`.
    #[error("{0}")]
    Download(String),
    /// Configuration JSON parsing or validation failure.
    #[error("{0}")]
    Config(String),
    /// Ledger TSV parsing or diff failure.
    #[error("{0}")]
    Ledger(String),
}

/// Top-level CLI for `milp-bench`.
#[derive(Debug, Parser)]
#[command(
    name = "milp-bench",
    version,
    about = "Exact deterministic Netlib and MIPLIB 2017 benchmark fetcher, runner, and regression diff gate"
)]
pub struct BenchCli {
    /// Selected benchmark subcommand.
    #[command(subcommand)]
    pub command: BenchCommand,
}

/// Benchmark suite selector.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SuiteKind {
    /// Netlib LP + Kennington suite (109 instances).
    Netlib,
    /// MIPLIB 2017 benchmark suite (185 instances).
    Miplib,
}

/// LP scaling mode for Netlib runs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum ScaleMode {
    /// Geometric mean equilibration across rows and columns.
    #[default]
    Equilibrated,
    /// Standard box/row power-of-two scaling without matrix equilibration.
    None,
}

/// Benchmark subcommands under `milp-bench`.
#[non_exhaustive]
#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Fetch and SHA-256-verify benchmark files into the local cache using `curl`.
    Fetch(FetchArgs),
    /// Run a unified exact benchmark sweep over Netlib or MIPLIB 2017.
    Run(RunArgs),
    /// Compare two benchmark TSV outputs and optionally enforce regression gates.
    Diff(DiffArgs),
}

/// Arguments for `milp-bench fetch`.
#[non_exhaustive]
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
    /// Comma-separated list of instance names (or MIPLIB panel tag like `tight-gap`, `no-inc`, `proven`, `near-opt`) to fetch.
    #[arg(long)]
    pub only: Option<String>,
}

/// Suite selector, manifest/cache paths, and filter options for `milp-bench run`.
#[non_exhaustive]
#[derive(Debug, Args)]
pub struct RunTargetArgs {
    /// Benchmark suite to execute (`netlib` or `miplib`).
    #[arg(long, value_enum)]
    pub suite: SuiteKind,
    /// Override manifest TSV path (defaults to `bench/manifests/<suite>.tsv`).
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Directory containing benchmark files (defaults to `<cache>/<suite>`).
    #[arg(long)]
    pub data: Option<PathBuf>,
    /// Comma-separated filter of instance names or MIPLIB panel tags (`tight-gap`, `no-inc`, `proven`, `near-opt`).
    #[arg(long)]
    pub only: Option<String>,
}

/// Concurrency, budget, scaling, and permutation parameters for `milp-bench run`.
#[non_exhaustive]
#[derive(Debug, Args)]
pub struct RunExecArgs {
    /// Number of parallel outer benchmark worker threads (running distinct instances concurrently).
    #[arg(long, default_value_t = 1)]
    pub workers: usize,
    /// Number of parallel solver threads per MIPLIB instance.
    #[arg(long, default_value_t = 1)]
    pub threads: u16,
    /// Calibrated deterministic work budget multiplier for MIPLIB (default: 16).
    #[arg(long, default_value_t = 16)]
    pub budget: u32,
    /// LP matrix scaling mode for Netlib (`equilibrated` or `none`).
    #[arg(long, value_enum, default_value_t = ScaleMode::Equilibrated)]
    pub scale: ScaleMode,
    /// Optional JSON settings file overriding `milp-mip` `EngineConfig`.
    #[arg(long)]
    pub settings: Option<PathBuf>,
    /// Optional per-instance wall-clock timeout in seconds.
    #[arg(long)]
    pub timeout: Option<f64>,
    /// Number of deterministic row/column permutations per instance (default: 1).
    #[arg(long, default_value_t = 1)]
    pub permutations: u32,
}

/// Arguments for `milp-bench run`.
#[non_exhaustive]
#[derive(Debug, Args)]
pub struct RunArgs {
    /// Target suite, manifest/data paths, and instance filter.
    #[command(flatten)]
    pub target: RunTargetArgs,
    /// Worker concurrency, budget multiplier, scaling, and permutation settings.
    #[command(flatten)]
    pub exec: RunExecArgs,
    /// Write results to `<path>` (`.tsv` or `.json`) in addition to printing to stdout.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// Arguments for `milp-bench diff`.
#[non_exhaustive]
#[derive(Debug, Args)]
pub struct DiffArgs {
    /// Baseline benchmark TSV ledger.
    pub base: PathBuf,
    /// Candidate benchmark TSV ledger.
    pub cand: PathBuf,
    /// Enforce Netlib regression gate (zero new wrong/unsolved, no loss in exact count).
    #[arg(long, conflicts_with_all = ["gate_miplib", "gate_panel", "max_inc_drop"])]
    pub gate_netlib: bool,
    /// Enforce MIPLIB regression gate (zero wrong, no loss in proven/bounded counts, incumbent
    /// drop bounded by `--max-inc-drop`, default 0).
    #[arg(long, conflicts_with_all = ["gate_netlib", "gate_panel"])]
    pub gate_miplib: bool,
    /// Enforce panel regression gate (zero wrong, no loss in proven/bounded counts; allows up
    /// to `--max-inc-drop` lost incumbents, default 1, when `proven` strictly increases or
    /// `Dual W/L` wins > losses and `geomean_gap_ratio < 0.99`).
    #[arg(long, conflicts_with_all = ["gate_netlib", "gate_miplib"])]
    pub gate_panel: bool,
    /// Maximum allowed incumbent count drop for `--gate-miplib` (default 0) or `--gate-panel`
    /// (default 1).
    #[arg(long, conflicts_with = "gate_netlib")]
    pub max_inc_drop: Option<usize>,
}

/// Benchmark instance identity and dimensions recorded in [`BenchRow`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchIdentity {
    /// Suite identifier (`"netlib"` or `"miplib"`).
    pub suite: String,
    /// Instance name (plus optional `#p<k>` permutation suffix).
    pub instance: String,
    /// Suite group or structural class/panel label.
    pub group: String,
    /// Original MPS row count.
    pub rows: usize,
    /// Original MPS column count.
    pub cols: usize,
}

/// Verification verdict, status, objective/bound, and diagnostics recorded in [`BenchRow`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchOutcome {
    /// Terminal solver status (`optimal`, `infeasible`, `unbounded`, `feasible`, `unknown`, `timeout`, `refused`, etc.).
    pub status: String,
    /// Verification verdict (`exact`, `pass`, `open`, `unsolved`, `unproven`, `timeout`, `refused`, `wrong`, `error`).
    pub verdict: String,
    /// Formatted exact primal objective value or `"-"`.
    pub objective: String,
    /// Formatted exact proven dual bound or `"-"`.
    pub bound: String,
    /// Published reference value/status or `"-"`.
    pub published: String,
    /// Independent exact checker result (`exact`, `met`, `none`, `rejected: ...`).
    pub check: String,
    /// Additional diagnostic note or `"-"`.
    pub detail: String,
}

/// Deterministic work, tree/pivot counts, and elapsed wall-clock time recorded in [`BenchRow`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchStats {
    /// Deterministic work units spent.
    pub work: u64,
    /// Branch-and-bound nodes processed.
    pub nodes: u64,
    /// Dual simplex pivots executed.
    pub pivots: u64,
    /// Elapsed wall-clock milliseconds.
    pub wall_ms: u128,
}

/// Unified benchmark result row shared identically across Netlib and MIPLIB runs.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchRow {
    /// Suite, instance identifier, group, and matrix dimensions.
    #[serde(flatten)]
    pub id: BenchIdentity,
    /// Status, verification verdict, exact objective/bound, and diagnostic note.
    #[serde(flatten)]
    pub outcome: BenchOutcome,
    /// Work units, node/pivot counts, and wall-clock duration.
    #[serde(flatten)]
    pub stats: BenchStats,
}

impl BenchRow {
    /// Tab-separated header line for the unified benchmark schema.
    pub const HEADER: &'static str = "suite\tinstance\tgroup\trows\tcols\tstatus\tverdict\tobjective\tbound\tpublished\tcheck\twork\tnodes\tpivots\twall_ms\tdetail";

    /// Constructs a new empty [`BenchRow`] with default fields.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Formats this row as a single TSV line (sanitizing tabs/newlines in string fields).
    #[must_use]
    pub fn to_tsv_line(&self) -> String {
        let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            clean(&self.id.suite),
            clean(&self.id.instance),
            clean(&self.id.group),
            self.id.rows,
            self.id.cols,
            clean(&self.outcome.status),
            clean(&self.outcome.verdict),
            clean(&self.outcome.objective),
            clean(&self.outcome.bound),
            clean(&self.outcome.published),
            clean(&self.outcome.check),
            self.stats.work,
            self.stats.nodes,
            self.stats.pivots,
            self.stats.wall_ms,
            clean(&self.outcome.detail),
        )
    }

    /// Parses one TSV line conforming to [`BenchRow::HEADER`].
    pub fn parse_tsv_line(line: &str, line_num: usize) -> Result<Self, BenchError> {
        let parts: Vec<&str> = line.split('\t').collect();
        let [
            suite,
            instance,
            group,
            rows,
            cols,
            status,
            verdict,
            objective,
            bound,
            published,
            check,
            work,
            nodes,
            pivots,
            wall_ms,
            detail,
        ] = parts.as_slice()
        else {
            return Err(BenchError::Ledger(format!(
                "line {line_num}: expected 16 tab-separated fields, found {}",
                parts.len()
            )));
        };

        let parse_usize = |s: &str, f: &str| {
            s.parse::<usize>()
                .map_err(|_| BenchError::Ledger(format!("line {line_num}: invalid {f} '{s}'")))
        };
        let parse_u64 = |s: &str, f: &str| {
            s.parse::<u64>()
                .map_err(|_| BenchError::Ledger(format!("line {line_num}: invalid {f} '{s}'")))
        };
        let parse_u128 = |s: &str, f: &str| {
            s.parse::<u128>()
                .map_err(|_| BenchError::Ledger(format!("line {line_num}: invalid {f} '{s}'")))
        };

        Ok(Self {
            id: BenchIdentity {
                suite: (*suite).to_owned(),
                instance: (*instance).to_owned(),
                group: (*group).to_owned(),
                rows: parse_usize(rows, "rows")?,
                cols: parse_usize(cols, "cols")?,
            },
            outcome: BenchOutcome {
                status: (*status).to_owned(),
                verdict: (*verdict).to_owned(),
                objective: (*objective).to_owned(),
                bound: (*bound).to_owned(),
                published: (*published).to_owned(),
                check: (*check).to_owned(),
                detail: (*detail).to_owned(),
            },
            stats: BenchStats {
                work: parse_u64(work, "work")?,
                nodes: parse_u64(nodes, "nodes")?,
                pivots: parse_u64(pivots, "pivots")?,
                wall_ms: parse_u128(wall_ms, "wall_ms")?,
            },
        })
    }

    /// Returns `true` when this row indicates a soundness contradiction or internal error.
    #[must_use]
    pub fn is_wrong(&self) -> bool {
        matches!(self.outcome.verdict.as_str(), "wrong" | "error")
    }
}

/// Parses command-line arguments from the environment and executes `milp-bench`.
pub fn run_from_env() -> ExitCode {
    let cli = BenchCli::parse();
    dispatch(cli)
}

/// Dispatches an already-parsed [`BenchCli`] command and returns its [`ExitCode`].
pub fn dispatch(cli: BenchCli) -> ExitCode {
    let result = match cli.command {
        BenchCommand::Fetch(args) => fetch::run_fetch(args),
        BenchCommand::Run(args) => runner::run_bench(args),
        BenchCommand::Diff(args) => diff::run_diff(args),
    };

    match result {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Resolves the benchmark cache root (`--cache`, `$MILP_BENCH_CACHE`, or `$HOME/.cache/milp/benchmarks`).
pub fn resolve_cache_dir(override_dir: Option<&Path>) -> Result<PathBuf, BenchError> {
    if let Some(dir) = override_dir {
        return Ok(dir.to_path_buf());
    }
    if let Ok(env_dir) = std::env::var("MILP_BENCH_CACHE")
        && !env_dir.trim().is_empty()
    {
        return Ok(PathBuf::from(env_dir));
    }
    let home = std::env::var("HOME").map_err(|_| {
        BenchError::InvalidArg(
            "HOME environment variable is unset; pass --cache or set MILP_BENCH_CACHE".to_owned(),
        )
    })?;

    Ok(PathBuf::from(home).join(".cache/milp/benchmarks"))
}

/// Resolves the manifest path for `suite` (`--manifest` or `bench/manifests/<suite>.tsv`).
pub fn resolve_manifest_path(
    suite: SuiteKind,
    override_path: Option<&Path>,
) -> Result<PathBuf, BenchError> {
    if let Some(path) = override_path {
        return Ok(path.to_path_buf());
    }
    let rel = match suite {
        SuiteKind::Netlib => "bench/manifests/netlib.tsv",
        SuiteKind::Miplib => "bench/manifests/miplib.tsv",
    };
    let cwd_candidate = PathBuf::from(rel);
    if cwd_candidate.exists() {
        return Ok(cwd_candidate);
    }
    let repo_candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(|root| root.join(rel));
    if let Some(path) = repo_candidate
        && path.exists()
    {
        return Ok(path);
    }

    Err(BenchError::InvalidArg(format!(
        "could not locate {rel}; run from workspace root or pass --manifest <path>"
    )))
}

/// Loads and validates a serialized `milp-mip` [`config::EngineConfig`] JSON file.
pub fn load_engine_config_json(path: &Path) -> Result<config::EngineConfig, BenchError> {
    let text = fs::read_to_string(path).map_err(|source| BenchError::Io {
        path: path.display().to_string(),
        source,
    })?;

    serde_json::from_str(&text)
        .map_err(|e| BenchError::Config(format!("parsing settings JSON {}: {e}", path.display())))
}

/// Converts a calibrated budget multiplier `N` into deterministic work units (`N * 441_706`).
#[must_use]
pub fn work_unit_budget(multiple: u32) -> u64 {
    let mult = if multiple == 0 { 1 } else { multiple };
    WORK_UNITS_PER_BUDGET_UNIT.saturating_mul(u64::from(mult))
}
