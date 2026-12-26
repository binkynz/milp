//! Unified benchmark fetcher, parallel exact runner, and paired TSV diff/gate driver for
//! Netlib+Kennington (109), MIPLIB 2017 (185), Multilevel OR (22), and Canary (~25).

pub mod canary;
pub mod checker;
pub mod diff;
pub mod estimate;
pub mod fetch;
pub mod integral;
pub mod manifest;
pub mod miplib;
pub mod multilevel;
pub mod netlib;
pub mod runner;

use std::fs;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use num_traits::ToPrimitive as _;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use milp::options;

/// Deterministic work units per calibrated benchmark budget unit.
pub const WORK_UNITS_PER_BUDGET_UNIT: u64 = 441_706;

/// Formats an optional arbitrary-precision rational compactly, falling back to the exact
/// string representation whenever the `f64` approximation is non-finite.
pub(crate) fn fmt_big_rat(v: Option<&num_rational::BigRational>) -> String {
    match v {
        None => "-".to_owned(),
        Some(r) if r.is_integer() => r.numer().to_string(),
        Some(r) => {
            let s = r.to_string();
            if s.len() <= 32 {
                s
            } else {
                r.to_f64()
                    .filter(|f| f.is_finite())
                    .map_or(s, |f| format!("{f:.12e}"))
            }
        }
    }
}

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
    about = "Exact deterministic Netlib, MIPLIB 2017, Multilevel, and Canary benchmark runner and diff gate"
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
    /// Deterministic multi-objective OR benchmark suite (22 instances across 6 families).
    Multilevel,
    /// Deterministic curated canary suite across MIPLIB, Multilevel, and optional Netlib.
    Canary,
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

/// Simplex algorithm selector for Netlib runs (`--method`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum MethodMode {
    /// Dual simplex solver (default).
    #[default]
    Dual,
    /// Primal simplex solver.
    Primal,
    /// Column sifting engine.
    Sifting,
    /// Automatic Dual/Primal/Sifting selection.
    Auto,
}

/// Benchmark subcommands under `milp-bench`.
#[non_exhaustive]
#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Fetch and SHA-256-verify benchmark files into the local cache using `curl`.
    Fetch(FetchArgs),
    /// Run a unified exact benchmark sweep over Netlib, MIPLIB 2017, Multilevel, or Canary.
    Run(RunArgs),
    /// Compare two benchmark TSV outputs and optionally enforce regression gates.
    Diff(DiffArgs),
}

/// Arguments for `milp-bench fetch`.
#[non_exhaustive]
#[derive(Debug, Args)]
pub struct FetchArgs {
    /// Benchmark suite to fetch (`netlib`, `miplib`, `multilevel`, or `canary`).
    #[arg(long, value_enum)]
    pub suite: SuiteKind,
    /// Override benchmark cache directory (defaults to `$MILP_BENCH_CACHE` or `~/.cache/milp/benchmarks/`).
    #[arg(long)]
    pub cache: Option<PathBuf>,
    /// Override manifest TSV path (defaults to `bench/manifests/<suite>.tsv`).
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Comma-separated list of instance names or MIPLIB panel tags (`tight-gap`, `no-inc`,
    /// `proven`, `near-opt`, `dev-core`, `cut-dev`, `feas-dev`) to fetch.
    #[arg(long)]
    pub only: Option<String>,
}

/// Suite selector, manifest/cache paths, and filter options for `milp-bench run`.
#[non_exhaustive]
#[derive(Debug, Args)]
pub struct RunTargetArgs {
    /// Benchmark suite to execute (`netlib`, `miplib`, `multilevel`, or `canary`).
    #[arg(long, value_enum)]
    pub suite: SuiteKind,
    /// Override manifest TSV path (defaults to `bench/manifests/<suite>.tsv`).
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Directory containing benchmark files (defaults to `<cache>/<suite>`; MIPLIB dir on `canary`).
    #[arg(long)]
    pub data: Option<PathBuf>,
    /// Optional Netlib LP fixture directory used when running `--suite canary`.
    #[arg(long)]
    pub netlib_data: Option<PathBuf>,
    /// Comma-separated filter of instance names, multilevel families, or MIPLIB panel tags.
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
    /// Number of parallel solver threads per MIPLIB/multilevel instance.
    #[arg(long, default_value_t = 1)]
    pub threads: u16,
    /// Calibrated deterministic work budget multiplier for MIPLIB/multilevel/canary (default: 16).
    #[arg(long, default_value_t = 16)]
    pub budget: u32,
    /// Direct deterministic work-unit limit per instance (conflicts with `--budget` and
    /// `--node-limit`).
    #[arg(long, conflicts_with_all = ["budget", "node_limit"])]
    pub raw_work_limit: Option<u64>,
    /// Optional branch-and-bound node limit per instance (conflicts with `--budget` and
    /// `--raw-work-limit`; `--node-limit 1` stops after the root node).
    #[arg(long, conflicts_with_all = ["budget", "raw_work_limit"])]
    pub node_limit: Option<u64>,
    /// LP matrix scaling mode for Netlib (`equilibrated` or `none`).
    #[arg(long, value_enum, default_value_t = ScaleMode::Equilibrated)]
    pub scale: ScaleMode,
    /// LP simplex algorithm selector for Netlib (`dual`, `primal`, `sifting`, or `auto`).
    #[arg(long, value_enum, default_value_t = MethodMode::Dual)]
    pub method: MethodMode,
    /// Optional JSON settings file configuring solver options (not supported with
    /// `--suite netlib`).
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
    /// Optional path to write per-instance 12-phase deterministic work shares (`.tsv` or `.json`).
    #[arg(long)]
    pub phases_out: Option<PathBuf>,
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
    #[arg(long, conflicts_with_all = ["gate_miplib", "gate_panel", "gate_low_budget", "gate_dev", "max_inc_drop"])]
    pub gate_netlib: bool,
    /// Enforce MIPLIB regression gate (zero wrong, no loss in proven/bounded counts, incumbent
    /// drop bounded by `--max-inc-drop`, default 0).
    #[arg(long, conflicts_with_all = ["gate_netlib", "gate_panel", "gate_low_budget", "gate_dev"])]
    pub gate_miplib: bool,
    /// Enforce panel regression gate (zero wrong, no loss in proven/bounded counts; allows up
    /// to `--max-inc-drop` lost incumbents, default 1, when `proven` strictly increases or
    /// `Dual W/L` wins > losses and `geomean_gap_ratio < 0.99`).
    #[arg(long, conflicts_with_all = ["gate_netlib", "gate_miplib", "gate_low_budget", "gate_dev"])]
    pub gate_panel: bool,
    /// Enforce smooth aggregate low-budget gate (zero wrong/timeout, no aggregate drop in
    /// `has_incumbent` or `levels_done` across permutations, non-regressing aggregate gap/work).
    #[arg(long, conflicts_with_all = ["gate_netlib", "gate_miplib", "gate_panel", "gate_dev", "max_inc_drop"])]
    pub gate_low_budget: bool,
    /// Enforce statistical development gate for multi-permutation dev panels and root-only
    /// sweeps (zero wrong/flips/bounded drops, compensated incumbent drop bounded by
    /// `--max-inc-drop` or `max(1, base_inc / 100)`).
    #[arg(long, conflicts_with_all = ["gate_netlib", "gate_miplib", "gate_panel", "gate_low_budget"])]
    pub gate_dev: bool,
    /// Maximum allowed incumbent count drop for `--gate-miplib` (default 0), `--gate-panel`
    /// (default 1), or `--gate-dev` (default `max(1, base_inc / 100)`).
    #[arg(long, conflicts_with_all = ["gate_netlib", "gate_low_budget"])]
    pub max_inc_drop: Option<usize>,
    /// Optional calibrated work-budget multiplier used to flag work-budget overruns.
    #[arg(long, conflicts_with = "raw_work_limit")]
    pub budget: Option<u32>,
    /// Optional direct deterministic work-unit limit used to flag work-budget overruns.
    #[arg(long, conflicts_with = "budget")]
    pub raw_work_limit: Option<u64>,
}

/// Optional solver configuration parsed from `--settings <path>`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BenchSettings {
    /// Search emphasis regime (`"fast"`, `"balanced"`, `"standard"`, `"feasibility"`,
    /// `"optimality"`, `"best_bound"`, `"thorough"`, `"search_only"`, `"minimal"`).
    pub effort: Option<String>,
    /// Presolve regime (`"off"`, `"enabled"`).
    pub presolve: Option<String>,
    /// Cut intensity (`"off"`, `"conservative"`, `"standard"`, `"aggressive"`).
    pub cuts: Option<String>,
    /// Heuristic intensity (`"off"`, `"light"`, `"standard"`, `"aggressive"`).
    pub heuristics: Option<String>,
    /// Deterministic solver PRNG seed.
    pub seed: Option<u64>,
    /// Soft branch-and-bound tree memory cap in MiB (`16..=262_144`).
    pub tree_memory_mib: Option<u64>,
    /// Lexicographic unsettled policy (`"stop"`, `"drop_hold"`).
    pub unsettled: Option<String>,
    /// Optional per-component deterministic ablation overrides (not stored on `milp::Options`).
    pub ablation: Option<milp_model::ablation::AblationOverrides>,
}

impl BenchSettings {
    /// Applies non-null JSON settings fields onto `opts`.
    pub fn apply_to(&self, mut opts: options::Options) -> Result<options::Options, BenchError> {
        if let Some(effort_name) = self.effort.as_deref() {
            opts = opts.with_emphasis(parse_emphasis(effort_name)?);
        }
        if self.presolve.is_some() || self.cuts.is_some() || self.heuristics.is_some() {
            let (mut pre, mut cuts, mut heur) = match opts.emphasis {
                options::Emphasis::Custom {
                    presolve,
                    cuts,
                    heuristics,
                } => (presolve, cuts, heuristics),
                options::Emphasis::SearchOnly => (
                    options::Presolve::Enabled,
                    options::Cuts::Standard,
                    options::Heuristics::Off,
                ),
                options::Emphasis::Minimal => (
                    options::Presolve::Off,
                    options::Cuts::Off,
                    options::Heuristics::Off,
                ),
                _ => (
                    options::Presolve::Enabled,
                    options::Cuts::Standard,
                    options::Heuristics::Standard,
                ),
            };
            if let Some(p) = self.presolve.as_deref() {
                pre = parse_presolve(p)?;
            }
            if let Some(c) = self.cuts.as_deref() {
                cuts = parse_cuts(c)?;
            }
            if let Some(h) = self.heuristics.as_deref() {
                heur = parse_heuristics(h)?;
            }
            opts = opts.with_emphasis(options::Emphasis::custom(pre, cuts, heur));
        }
        if let Some(seed) = self.seed {
            opts = opts.with_seed(seed);
        }
        if let Some(mib) = self.tree_memory_mib {
            let limit = options::ByteLimit::from_mib(mib).map_err(|e| {
                BenchError::Config(format!("invalid settings tree_memory_mib {mib}: {e}"))
            })?;
            let limits = opts.limits.with_tree_memory(limit);
            opts = opts.with_limits(limits);
        }
        if let Some(unsettled) = self.unsettled.as_deref() {
            opts = opts.with_unsettled(parse_unsettled(unsettled)?);
        }

        Ok(opts)
    }
}

/// Benchmark instance identity and dimensions recorded in [`BenchRow`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchIdentity {
    /// Suite identifier (`"netlib"`, `"miplib"`, `"multilevel"`, or `"canary"`).
    pub suite: String,
    /// Instance name (plus optional `#p<k>` permutation suffix).
    pub instance: String,
    /// Suite group or structural class/panel label.
    pub group: String,
    /// Original MPS row count.
    pub rows: usize,
    /// Original MPS column count.
    pub cols: usize,
    /// Total non-zero coefficients in the unscaled constraint matrix (`None` when absent).
    pub nnz: Option<usize>,
    /// Maximum non-zero entries in any single column of the constraint matrix (`None` when absent).
    pub max_col_nnz: Option<usize>,
}

/// Computes `(nnz, max_col_nnz)` over non-zero constraint-matrix entries in `model`.
///
/// Pure telemetry helper: reads only the input matrix and charges no deterministic work.
pub(crate) fn raw_matrix_sparsity(model: &milp_core::raw::RawModel) -> (usize, usize) {
    let mut col_counts = vec![0_usize; model.columns.len()];
    let mut nnz = 0_usize;
    for row in &model.rows {
        for &(col_idx, ref coeff) in &row.terms {
            if coeff.is_zero() {
                continue;
            }
            nnz = nnz.saturating_add(1);
            if let Some(count) = col_counts.get_mut(col_idx) {
                *count = count.saturating_add(1);
            }
        }
    }
    let max_col_nnz = col_counts.into_iter().max().unwrap_or(0);
    (nnz, max_col_nnz)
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

/// First/final incumbent attribution recorded in [`BenchAnytime`] (`-` in TSV when absent).
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchIncumbentTrail {
    /// Producer of the first incumbent (`node_lp`, `start`, `caller`, or a heuristic rule name).
    pub first_inc_source: Option<String>,
    /// Search stage of the first incumbent (`pre_lp`, `root_lp`, `root_cuts`, `root_heuristics`,
    /// `tree`, or `sub_mip`).
    pub first_inc_stage: Option<String>,
    /// Cumulative deterministic work units at which the first incumbent was verified.
    pub first_inc_work: Option<u64>,
    /// Producer of the final reported incumbent.
    pub final_inc_source: Option<String>,
}

impl BenchIncumbentTrail {
    /// Extracts first/final incumbent attribution from [`milp::outcome::Stats`].
    #[must_use]
    pub fn from_stats(stats: &milp::outcome::Stats) -> Self {
        Self {
            first_inc_source: stats.incumbents.first.map(|a| a.source.to_owned()),
            first_inc_stage: stats.incumbents.first.map(|a| a.stage.to_owned()),
            first_inc_work: stats.incumbents.first.map(|a| a.work_units),
            final_inc_source: stats
                .incumbents
                .final_incumbent
                .map(|a| a.source.to_owned()),
        }
    }
}

/// Anytime progress and phase-share telemetry recorded in [`BenchRow`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BenchAnytime {
    /// Number of lexicographic levels settled (`Optimal`, `Infeasible`, or `Unbounded`).
    pub levels_done: usize,
    /// Whether a verified primal incumbent was found (`1` or `0` in TSV).
    pub has_incumbent: bool,
    /// Root heuristic phase share percentage (`0.0..=100.0`) of total deterministic work.
    pub root_heur_pct: Option<f64>,
    /// Root LP phase share percentage (`0.0..=100.0`) of total deterministic work.
    pub root_lp_pct: Option<f64>,
    /// Active-level relative optimality gap `|obj - bnd| / max(1, |obj|)` at stop.
    pub rel_gap: Option<f64>,
    /// First/final incumbent attribution (`first_inc_*`, `final_inc_source` TSV columns).
    #[serde(flatten)]
    pub incumbent_trail: BenchIncumbentTrail,
    /// Primal-dual gap integral over the work budget ([`integral::Integrals::gap`]).
    pub gap_integral: Option<f64>,
    /// Primal gap integral against the published value ([`integral::Integrals::primal`]).
    pub primal_integral: Option<f64>,
    /// Final estimated tree progress ([`estimate::TreeEstimate::progress_final`]).
    pub tree_progress_final: Option<f64>,
    /// Tree-size estimate error ([`estimate::TreeEstimate::error`]).
    pub tree_estimate_error: Option<f64>,
}

/// Optional 12-phase deterministic work-unit telemetry captured for `--phases-out`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BenchPhases {
    /// Raw deterministic work units per canonical phase matching [`runner::phases::PHASE_NAMES`].
    pub phases: [u64; 12],
    /// Deterministic work units spent in heuristic LP solves.
    pub heur_lp_raw: u64,
    /// Deterministic work units spent in root and node LP relaxation solves.
    pub node_lp_raw: u64,
}

impl BenchPhases {
    /// Extracts phase telemetry from [`milp::outcome::Stats`].
    #[must_use]
    pub const fn from_stats(stats: &milp::outcome::Stats) -> Self {
        let p = &stats.phases;
        Self {
            phases: [
                p.root.presolve,
                p.root.root_lp,
                p.root.root_cuts,
                p.root.root_heuristics,
                p.tree.node_lp,
                p.tree.strong_branching,
                p.tree.tree_cuts,
                p.tree.propagation_conflict,
                p.tree.tree_heuristics,
                p.tree.sub_mip,
                p.tree.restart_lex_handoff,
                p.tree.node_overhead,
            ],
            heur_lp_raw: p.lp.heur_lp_work_units,
            node_lp_raw: p.lp.node_lp_work_units,
        }
    }

    /// Computes `(root_heur_pct, root_lp_pct)` relative to `total_work`.
    #[must_use]
    pub fn root_shares_pct(&self, total_work: u64) -> (Option<f64>, Option<f64>) {
        if total_work == 0 {
            return (None, None);
        }
        let denom = total_work as f64;
        let root_heur = (100.0 * (self.phases[3] as f64) / denom).clamp(0.0, 100.0);
        let root_lp = (100.0 * (self.phases[1] as f64) / denom).clamp(0.0, 100.0);

        (Some(root_heur), Some(root_lp))
    }
}

/// Unified benchmark result row shared identically across Netlib, MIPLIB, Multilevel, and Canary runs.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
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
    /// Anytime level progress, incumbent flag, root phase percentages, and optimality gap.
    #[serde(flatten)]
    pub anytime: BenchAnytime,
    /// Optional per-phase work breakdown for `--phases-out` (omitted from 31-column TSV/JSON).
    #[serde(skip)]
    pub phases: Option<BenchPhases>,
}

impl BenchRow {
    /// Tab-separated header line for the unified benchmark schema.
    pub const HEADER: &'static str = "suite\tinstance\tgroup\trows\tcols\tstatus\tverdict\tobjective\tbound\tpublished\tcheck\twork\tnodes\tpivots\twall_ms\tdetail\tlevels_done\thas_incumbent\troot_heur_pct\troot_lp_pct\trel_gap\tfirst_inc_source\tfirst_inc_stage\tfirst_inc_work\tfinal_inc_source\tgap_integral\tprimal_integral\ttree_progress_final\ttree_estimate_error\tnnz\tmax_col_nnz";

    /// Constructs a new empty [`BenchRow`] with default fields.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns branch-and-bound nodes processed (`self.stats.nodes`).
    #[must_use]
    pub const fn nodes_processed(&self) -> u64 {
        self.stats.nodes
    }

    /// Formats this row as a single TSV line (sanitizing tabs/newlines in string fields).
    #[must_use]
    pub fn to_tsv_line(&self) -> String {
        let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
        let fmt_pct = |v: Option<f64>| match v {
            Some(p) => format!("{p:.2}"),
            None => "-".to_owned(),
        };
        let fmt_gap = |v: Option<f64>| match v {
            Some(g) if g == 0.0 || (1e-4..1e6).contains(&g) => format!("{g:.6}"),
            Some(g) => format!("{g:.6e}"),
            None => "-".to_owned(),
        };
        let fmt_label = |v: Option<&String>| v.map_or_else(|| "-".to_owned(), |l| clean(l));
        let fmt_integral = |v: Option<f64>| v.map_or_else(|| "-".to_owned(), |g| format!("{g:.9}"));
        let fmt_tree = |v: Option<f64>| v.map_or_else(|| "-".to_owned(), |t| format!("{t:.6}"));
        let fmt_opt_usize = |v: Option<usize>| v.map_or_else(|| "-".to_owned(), |n| n.to_string());
        let trail = &self.anytime.incumbent_trail;
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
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
            self.anytime.levels_done,
            u8::from(self.anytime.has_incumbent),
            fmt_pct(self.anytime.root_heur_pct),
            fmt_pct(self.anytime.root_lp_pct),
            fmt_gap(self.anytime.rel_gap),
            fmt_label(trail.first_inc_source.as_ref()),
            fmt_label(trail.first_inc_stage.as_ref()),
            trail
                .first_inc_work
                .map_or_else(|| "-".to_owned(), |w| w.to_string()),
            fmt_label(trail.final_inc_source.as_ref()),
            fmt_integral(self.anytime.gap_integral),
            fmt_integral(self.anytime.primal_integral),
            fmt_tree(self.anytime.tree_progress_final),
            fmt_tree(self.anytime.tree_estimate_error),
            fmt_opt_usize(self.id.nnz),
            fmt_opt_usize(self.id.max_col_nnz),
        )
    }

    /// Parses one TSV line conforming to [`BenchRow::HEADER`] (or legacy 16-, 21-, 25-, 27-, and
    /// 29-column rows).
    pub fn parse_tsv_line(line: &str, line_num: usize) -> Result<Self, BenchError> {
        let all: Vec<&str> = line.split('\t').collect();
        let (parts, tails) = split_tsv_tail(&all);
        let parsed = parse_tsv_parts(parts, all.len(), line_num)?;
        let fp = TsvFieldParser { line_num };

        let incumbent_trail = parse_incumbent_trail(parsed.trail_cols, &fp)?;
        let (gap_integral, primal_integral) = match tails.integral {
            Some((gap_s, primal_s)) => (
                fp.opt_f64(gap_s, "gap_integral")?,
                fp.opt_f64(primal_s, "primal_integral")?,
            ),
            None => (None, None),
        };
        let (tree_progress_final, tree_estimate_error) = match tails.tree {
            Some((progress_s, error_s)) => (
                fp.opt_f64(progress_s, "tree_progress_final")?,
                fp.opt_f64(error_s, "tree_estimate_error")?,
            ),
            None => (None, None),
        };
        let (nnz, max_col_nnz) = match tails.sparsity {
            Some((nnz_s, max_col_s)) => (
                fp.opt_usize(nnz_s, "nnz")?,
                fp.opt_usize(max_col_s, "max_col_nnz")?,
            ),
            None => (None, None),
        };
        let anytime = parse_anytime_fields(
            &parsed,
            &fp,
            incumbent_trail,
            (gap_integral, primal_integral),
            (tree_progress_final, tree_estimate_error),
        )?;

        Ok(Self {
            id: BenchIdentity {
                suite: parsed.suite.to_owned(),
                instance: parsed.instance.to_owned(),
                group: parsed.group.to_owned(),
                rows: fp.usize(parsed.rows, "rows")?,
                cols: fp.usize(parsed.cols, "cols")?,
                nnz,
                max_col_nnz,
            },
            outcome: BenchOutcome {
                status: parsed.status.to_owned(),
                verdict: parsed.verdict.to_owned(),
                objective: parsed.objective.to_owned(),
                bound: parsed.bound.to_owned(),
                published: parsed.published.to_owned(),
                check: parsed.check.to_owned(),
                detail: parsed.detail.to_owned(),
            },
            stats: BenchStats {
                work: fp.u64(parsed.work, "work")?,
                nodes: fp.u64(parsed.nodes, "nodes")?,
                pivots: fp.u64(parsed.pivots, "pivots")?,
                wall_ms: fp.u128(parsed.wall_ms, "wall_ms")?,
            },
            anytime,
            phases: None,
        })
    }

    /// Returns `true` when this row indicates a soundness contradiction or internal error.
    #[must_use]
    pub fn is_wrong(&self) -> bool {
        matches!(self.outcome.verdict.as_str(), "wrong" | "error")
    }
}

struct TsvTails<'a> {
    integral: Option<(&'a str, &'a str)>,
    tree: Option<(&'a str, &'a str)>,
    sparsity: Option<(&'a str, &'a str)>,
}

struct ParsedTsvParts<'a> {
    suite: &'a str,
    instance: &'a str,
    group: &'a str,
    rows: &'a str,
    cols: &'a str,
    status: &'a str,
    verdict: &'a str,
    objective: &'a str,
    bound: &'a str,
    published: &'a str,
    check: &'a str,
    work: &'a str,
    nodes: &'a str,
    pivots: &'a str,
    wall_ms: &'a str,
    detail: &'a str,
    extra: Option<(&'a str, &'a str, &'a str, &'a str, &'a str)>,
    trail_cols: Option<(&'a str, &'a str, &'a str, &'a str)>,
}

struct TsvFieldParser {
    line_num: usize,
}

impl TsvFieldParser {
    fn usize(&self, s: &str, f: &str) -> Result<usize, BenchError> {
        s.parse::<usize>()
            .map_err(|_| BenchError::Ledger(format!("line {}: invalid {f} '{s}'", self.line_num)))
    }

    fn u64(&self, s: &str, f: &str) -> Result<u64, BenchError> {
        s.parse::<u64>()
            .map_err(|_| BenchError::Ledger(format!("line {}: invalid {f} '{s}'", self.line_num)))
    }

    fn u128(&self, s: &str, f: &str) -> Result<u128, BenchError> {
        s.parse::<u128>()
            .map_err(|_| BenchError::Ledger(format!("line {}: invalid {f} '{s}'", self.line_num)))
    }

    fn opt_usize(&self, s: &str, f: &str) -> Result<Option<usize>, BenchError> {
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed == "-" {
            return Ok(None);
        }
        self.usize(trimmed, f).map(Some)
    }

    fn opt_f64(&self, s: &str, f: &str) -> Result<Option<f64>, BenchError> {
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed == "-" {
            return Ok(None);
        }
        let val = trimmed.parse::<f64>().map_err(|_| {
            BenchError::Ledger(format!("line {}: invalid {f} '{s}'", self.line_num))
        })?;
        if !val.is_finite() {
            return Err(BenchError::Ledger(format!(
                "line {}: non-finite {f} '{s}'",
                self.line_num
            )));
        }
        Ok(Some(val))
    }
}

fn split_tsv_tail<'a>(all: &'a [&'a str]) -> (&'a [&'a str], TsvTails<'a>) {
    match all.split_at_checked(25) {
        Some((head, [gap, primal])) => (
            head,
            TsvTails {
                integral: Some((*gap, *primal)),
                tree: None,
                sparsity: None,
            },
        ),
        Some((head, [gap, primal, weight, error])) => (
            head,
            TsvTails {
                integral: Some((*gap, *primal)),
                tree: Some((*weight, *error)),
                sparsity: None,
            },
        ),
        Some((head, [gap, primal, weight, error, nnz, max_col_nnz])) => (
            head,
            TsvTails {
                integral: Some((*gap, *primal)),
                tree: Some((*weight, *error)),
                sparsity: Some((*nnz, *max_col_nnz)),
            },
        ),
        _ => (
            all,
            TsvTails {
                integral: None,
                tree: None,
                sparsity: None,
            },
        ),
    }
}

fn parse_tsv_parts<'a>(
    parts: &[&'a str],
    total_fields: usize,
    line_num: usize,
) -> Result<ParsedTsvParts<'a>, BenchError> {
    let Some((core, rest)) = parts.split_at_checked(16) else {
        return Err(BenchError::Ledger(format!(
            "line {line_num}: expected 16, 21, 25, 27, 29, or 31 tab-separated fields, found {total_fields}"
        )));
    };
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
    ] = core
    else {
        return Err(BenchError::Ledger(format!(
            "line {line_num}: expected 16, 21, 25, 27, 29, or 31 tab-separated fields, found {total_fields}"
        )));
    };
    let (extra, trail_cols) = match rest {
        [] => (None, None),
        [
            levels_done,
            has_incumbent,
            root_heur_pct,
            root_lp_pct,
            rel_gap,
        ] => (
            Some((
                *levels_done,
                *has_incumbent,
                *root_heur_pct,
                *root_lp_pct,
                *rel_gap,
            )),
            None,
        ),
        [
            levels_done,
            has_incumbent,
            root_heur_pct,
            root_lp_pct,
            rel_gap,
            first_inc_source,
            first_inc_stage,
            first_inc_work,
            final_inc_source,
        ] => (
            Some((
                *levels_done,
                *has_incumbent,
                *root_heur_pct,
                *root_lp_pct,
                *rel_gap,
            )),
            Some((
                *first_inc_source,
                *first_inc_stage,
                *first_inc_work,
                *final_inc_source,
            )),
        ),
        _ => {
            return Err(BenchError::Ledger(format!(
                "line {line_num}: expected 16, 21, 25, 27, 29, or 31 tab-separated fields, found {total_fields}"
            )));
        }
    };

    Ok(ParsedTsvParts {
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
        extra,
        trail_cols,
    })
}

fn parse_incumbent_trail(
    trail_cols: Option<(&str, &str, &str, &str)>,
    fp: &TsvFieldParser,
) -> Result<BenchIncumbentTrail, BenchError> {
    let Some((src_s, stage_s, work_s, final_s)) = trail_cols else {
        return Ok(BenchIncumbentTrail::default());
    };
    let parse_label = |s: &str| {
        let trimmed = s.trim();
        (!trimmed.is_empty() && trimmed != "-").then(|| trimmed.to_owned())
    };
    Ok(BenchIncumbentTrail {
        first_inc_source: parse_label(src_s),
        first_inc_stage: parse_label(stage_s),
        first_inc_work: match work_s.trim() {
            "" | "-" => None,
            w => Some(fp.u64(w, "first_inc_work")?),
        },
        final_inc_source: parse_label(final_s),
    })
}

fn parse_anytime_fields(
    parsed: &ParsedTsvParts<'_>,
    fp: &TsvFieldParser,
    incumbent_trail: BenchIncumbentTrail,
    (gap_integral, primal_integral): (Option<f64>, Option<f64>),
    (tree_progress_final, tree_estimate_error): (Option<f64>, Option<f64>),
) -> Result<BenchAnytime, BenchError> {
    let Some((levels_s, inc_s, heur_s, lp_s, gap_s)) = parsed.extra else {
        return Ok(BenchAnytime {
            levels_done: usize::from(matches!(
                parsed.status,
                "optimal" | "infeasible" | "unbounded"
            )),
            has_incumbent: parsed.objective != "-" && !parsed.objective.is_empty(),
            root_heur_pct: None,
            root_lp_pct: None,
            rel_gap: diff::compute_relative_gap_str(parsed.objective, parsed.bound),
            incumbent_trail,
            gap_integral,
            primal_integral,
            tree_progress_final,
            tree_estimate_error,
        });
    };
    let has_incumbent = match inc_s.trim() {
        "1" | "true" => true,
        "0" | "false" => false,
        _ => {
            return Err(BenchError::Ledger(format!(
                "line {}: invalid has_incumbent '{inc_s}'",
                fp.line_num
            )));
        }
    };
    Ok(BenchAnytime {
        levels_done: fp.usize(levels_s, "levels_done")?,
        has_incumbent,
        root_heur_pct: fp.opt_f64(heur_s, "root_heur_pct")?,
        root_lp_pct: fp.opt_f64(lp_s, "root_lp_pct")?,
        rel_gap: fp.opt_f64(gap_s, "rel_gap")?,
        incumbent_trail,
        gap_integral,
        primal_integral,
        tree_progress_final,
        tree_estimate_error,
    })
}

/// Binary entrypoint called by `src/main.rs`.
#[must_use]
pub fn main_entry() -> ExitCode {
    run_from_env()
}

/// Parses command-line arguments from the environment and executes `milp-bench`.
#[must_use]
pub fn run_from_env() -> ExitCode {
    let cli = BenchCli::parse();
    dispatch(cli)
}

/// Dispatches an already-parsed [`BenchCli`] command and returns its [`ExitCode`].
#[must_use]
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
    let filename = match suite {
        SuiteKind::Netlib => "netlib.tsv",
        SuiteKind::Miplib => "miplib.tsv",
        SuiteKind::Multilevel => {
            return Err(BenchError::InvalidArg(
                "multilevel suite is generated in-memory and has no manifest file".to_owned(),
            ));
        }
        SuiteKind::Canary => {
            return Err(BenchError::InvalidArg(
                "canary suite uses both netlib.tsv and miplib.tsv manifests".to_owned(),
            ));
        }
    };
    let rel_repo = format!("bench/manifests/{filename}");
    let cwd_repo = PathBuf::from(&rel_repo);
    if cwd_repo.exists() {
        return Ok(cwd_repo);
    }
    let cwd_local = PathBuf::from(format!("manifests/{filename}"));
    if cwd_local.exists() {
        return Ok(cwd_local);
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let crate_candidate = manifest_dir.join("manifests").join(filename);
    if crate_candidate.exists() {
        return Ok(crate_candidate);
    }
    if let Some(root) = manifest_dir.parent() {
        let root_candidate = root.join(&rel_repo);
        if root_candidate.exists() {
            return Ok(root_candidate);
        }
    }

    Err(BenchError::InvalidArg(format!(
        "could not locate {rel_repo}; run from workspace root or pass --manifest <path>"
    )))
}

/// Loads and validates a serialized [`BenchSettings`] JSON file.
pub fn load_settings_json(path: &Path) -> Result<BenchSettings, BenchError> {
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

/// Resolves the deterministic work limit from `--raw-work-limit` or `--budget`.
pub fn resolve_work_limit(exec: &RunExecArgs) -> Result<u64, BenchError> {
    if let Some(raw_limit) = exec.raw_work_limit {
        if raw_limit == 0 {
            return Err(BenchError::InvalidArg(
                "--raw-work-limit must be at least 1".to_owned(),
            ));
        }
        return Ok(raw_limit);
    }

    Ok(work_unit_budget(exec.budget.max(1)))
}

/// Validates and resolves an optional `--node-limit` into a checked [`NonZeroU64`].
pub fn resolve_node_limit(exec: &RunExecArgs) -> Result<Option<NonZeroU64>, BenchError> {
    match exec.node_limit {
        None => Ok(None),
        Some(0) => Err(BenchError::InvalidArg(
            "--node-limit must be at least 1".to_owned(),
        )),
        Some(n) => Ok(NonZeroU64::new(n)),
    }
}

fn parse_emphasis(raw: &str) -> Result<options::Emphasis, BenchError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fast" => Ok(options::Emphasis::Fast),
        "standard" | "balanced" => Ok(options::Emphasis::Balanced),
        "feasibility" => Ok(options::Emphasis::Feasibility),
        "optimality" => Ok(options::Emphasis::Optimality),
        "best_bound" | "best-bound" => Ok(options::Emphasis::BestBound),
        "thorough" => Ok(options::Emphasis::Thorough),
        "search_only" | "search-only" => Ok(options::Emphasis::SearchOnly),
        "minimal" => Ok(options::Emphasis::Minimal),
        other => Err(BenchError::Config(format!(
            "unknown settings effort '{other}'"
        ))),
    }
}

fn parse_presolve(raw: &str) -> Result<options::Presolve, BenchError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "false" | "0" => Ok(options::Presolve::Off),
        "enabled" | "on" | "true" | "1" => Ok(options::Presolve::Enabled),
        other => Err(BenchError::Config(format!(
            "unknown settings presolve '{other}'"
        ))),
    }
}

fn parse_cuts(raw: &str) -> Result<options::Cuts, BenchError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "none" => Ok(options::Cuts::Off),
        "conservative" | "light" => Ok(options::Cuts::Conservative),
        "standard" => Ok(options::Cuts::Standard),
        "aggressive" => Ok(options::Cuts::Aggressive),
        other => Err(BenchError::Config(format!(
            "unknown settings cuts '{other}'"
        ))),
    }
}

fn parse_heuristics(raw: &str) -> Result<options::Heuristics, BenchError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "none" => Ok(options::Heuristics::Off),
        "light" => Ok(options::Heuristics::Light),
        "standard" => Ok(options::Heuristics::Standard),
        "aggressive" => Ok(options::Heuristics::Aggressive),
        other => Err(BenchError::Config(format!(
            "unknown settings heuristics '{other}'"
        ))),
    }
}

fn parse_unsettled(raw: &str) -> Result<options::UnsettledPolicy, BenchError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "stop" => Ok(options::UnsettledPolicy::Stop),
        "drop_hold" | "drop-hold" => Ok(options::UnsettledPolicy::DropHold),
        other => Err(BenchError::Config(format!(
            "unknown settings unsettled '{other}'"
        ))),
    }
}
