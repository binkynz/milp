//! Command-line argument definitions and typed lowering methods for `milp-bench`.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use milp_core::clock::{Deadline, RunLimits, Work, WorkMark};
use milp_core::exec::WorkerCount;
use milp_simplex::{EngineKind, Policy, PresolveMode, PricingMode, ScalingMode, SolveStrategy};

use crate::cache::Cache;
use crate::catalog;
use crate::diff::Gate;
use crate::lp::{Arm, Instance, SolveSpec};

/// Top-level command-line parser for `milp-bench`.
#[derive(Debug, Parser)]
#[command(
    name = "milp-bench",
    version = milp::version(),
    about = "Deterministic Netlib, MIPLIB 2017, and LP benchmark harness and regression gate"
)]
pub struct Cli {
    /// Selected benchmark subcommand.
    #[command(subcommand)]
    pub command: Command,
}

/// Subcommands exposed by `milp-bench`.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Fetch and SHA-256-verify Netlib or MIPLIB 2017 fixtures into the local cache.
    Fetch(FetchArgs),
    /// Run a deterministic benchmark sweep over Netlib, MIPLIB 2017, or local MPS files.
    Run(RunArgs),
    /// Compare two benchmark TSV ledgers and optionally enforce regression gates.
    Diff(DiffArgs),
    /// Compare two solver configurations on one instance and verify exact agreement.
    Compare(CompareArgs),
    /// Run repeated solves on one instance and assert identical outcome and tallies.
    Determinism(DeterminismArgs),
}

/// Suite selector for `milp-bench fetch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum FetchSuiteArg {
    /// Netlib LP + Kennington suite (109 instances).
    Netlib,
    /// MIPLIB 2017 benchmark suite (185 instances).
    Miplib,
}

/// Suite selector for `milp-bench run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SuiteArg {
    /// Netlib LP + Kennington suite (109 instances).
    Netlib,
    /// MIPLIB 2017 benchmark suite (185 instances; currently unavailable for solving).
    Miplib,
    /// Ad-hoc local `.mps` or `.mps.gz` files and directories.
    Files,
}

/// Instance source selector for `compare` and `determinism`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum InstanceSuiteArg {
    /// Interpret `target` as a filesystem path to an `.mps` or `.mps.gz` file.
    #[default]
    Files,
    /// Interpret `target` as an instance name in the Netlib catalog.
    Netlib,
}

/// High-level LP solution strategy argument.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum StrategyArg {
    /// Revised simplex method.
    #[default]
    Simplex,
    /// Interior-point barrier with crossover.
    Barrier,
    /// Automatic strategy selection.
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

/// Simplex engine variant argument.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum EngineArg {
    /// Automatic primal/dual selection.
    #[default]
    Auto,
    /// Primal simplex.
    Primal,
    /// Dual simplex.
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

/// Presolve mode argument.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum PresolveArg {
    /// Standard exact-recoverable presolve.
    #[default]
    Standard,
    /// Disable presolve.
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

/// Matrix equilibration scaling mode argument.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum ScalingArg {
    /// Bounded damped Ruiz/geometric dyadic equilibration.
    #[default]
    Equilibrate,
    /// Disable matrix equilibration.
    Off,
}

impl From<ScalingArg> for ScalingMode {
    fn from(value: ScalingArg) -> Self {
        match value {
            ScalingArg::Equilibrate => Self::Equilibrate,
            ScalingArg::Off => Self::Off,
        }
    }
}

/// Simplex pricing rule argument.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum PricingArg {
    /// Steepest-edge pricing.
    #[default]
    SteepestEdge,
    /// Approximate steepest-edge (Devex) pricing.
    Devex,
    /// Dantzig pricing.
    Dantzig,
}

impl From<PricingArg> for PricingMode {
    fn from(value: PricingArg) -> Self {
        match value {
            PricingArg::SteepestEdge => Self::SteepestEdge,
            PricingArg::Devex => Self::Devex,
            PricingArg::Dantzig => Self::Dantzig,
        }
    }
}

/// Configuration pair compared by `milp-bench compare`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum CompareMode {
    /// Simplex vs. barrier with crossover.
    #[default]
    Barrier,
    /// Primal vs. dual simplex.
    PrimalDual,
    /// Presolve standard vs. presolve off.
    Presolve,
    /// Matrix equilibration on vs. off.
    Scaling,
}

impl CompareMode {
    /// Builds the left and right named policy arms derived from `base`.
    #[must_use]
    pub const fn arms(self, base: Policy) -> (Arm<'static>, Arm<'static>) {
        match self {
            Self::Barrier => (
                Arm {
                    name: "simplex",
                    policy: base.with_strategy(SolveStrategy::Simplex),
                },
                Arm {
                    name: "barrier",
                    policy: base.with_strategy(SolveStrategy::Barrier),
                },
            ),
            Self::PrimalDual => (
                Arm {
                    name: "primal",
                    policy: base.with_engine(EngineKind::Primal),
                },
                Arm {
                    name: "dual",
                    policy: base.with_engine(EngineKind::Dual),
                },
            ),
            Self::Presolve => (
                Arm {
                    name: "presolve-on",
                    policy: base.with_presolve(PresolveMode::Standard),
                },
                Arm {
                    name: "presolve-off",
                    policy: base.with_presolve(PresolveMode::Off),
                },
            ),
            Self::Scaling => (
                Arm {
                    name: "equilibrate",
                    policy: base.with_scaling(ScalingMode::Equilibrate),
                },
                Arm {
                    name: "scaling-off",
                    policy: base.with_scaling(ScalingMode::Off),
                },
            ),
        }
    }
}

/// Arguments for `milp-bench fetch`.
#[derive(Debug, Args)]
pub struct FetchArgs {
    /// Benchmark suite to fetch (`netlib` or `miplib`).
    #[arg(long, value_enum)]
    pub suite: FetchSuiteArg,
    /// Override cache root (defaults to `$MILP_BENCH_CACHE` or `$HOME/.cache/milp/benchmarks`).
    #[arg(long)]
    pub cache: Option<PathBuf>,
    /// Override manifest TSV path.
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Comma-separated filter of instance names, Netlib groups (`netlib`, `kennington`),
    /// or MIPLIB classes/statuses (`core`, `mixed`, `large`, `scaling`, `free`, `boxing`, `opt`, `inf`).
    #[arg(long)]
    pub only: Option<String>,
}

/// Shared deterministic solver policy and budget arguments.
#[derive(Clone, Copy, Debug, Args)]
pub struct SolverArgs {
    /// High-level LP solution strategy.
    #[arg(long, value_enum, default_value_t = StrategyArg::Simplex)]
    pub strategy: StrategyArg,
    /// Simplex engine variant.
    #[arg(long, value_enum, default_value_t = EngineArg::Auto)]
    pub engine: EngineArg,
    /// Presolve reduction mode.
    #[arg(long, value_enum, default_value_t = PresolveArg::Standard)]
    pub presolve: PresolveArg,
    /// Matrix equilibration scaling mode.
    #[arg(long, value_enum, default_value_t = ScalingArg::Equilibrate)]
    pub scaling: ScalingArg,
    /// Simplex pricing rule.
    #[arg(long, value_enum, default_value_t = PricingArg::SteepestEdge)]
    pub pricing: PricingArg,
    /// Intra-solve deterministic worker count (`1` = inline).
    #[arg(long, default_value_t = 1)]
    pub threads: u16,
    /// Optional iteration limit.
    #[arg(long)]
    pub iter_limit: Option<u64>,
    /// Optional deterministic work-unit limit.
    #[arg(long)]
    pub work_limit: Option<u64>,
}

impl SolverArgs {
    /// Lowers CLI options into a validated [`SolveSpec`].
    ///
    /// # Panics
    ///
    /// Panics if `threads` is outside `WorkerCount::MIN..=MAX`.
    #[must_use]
    pub fn to_spec(&self) -> SolveSpec {
        let threads =
            WorkerCount::new(self.threads).unwrap_or_else(|err| panic!("invalid --threads: {err}"));
        let policy = Policy::new()
            .with_strategy(self.strategy.into())
            .with_engine(self.engine.into())
            .with_presolve(self.presolve.into())
            .with_scaling(self.scaling.into())
            .with_pricing(self.pricing.into());
        let mut limits = RunLimits::unbounded();
        if let Some(iters) = self.iter_limit {
            limits = limits.with_iter_limit(iters);
        }
        if let Some(units) = self.work_limit {
            let cap = Work::from_units(units);
            limits = limits.with_stop_deadline(Deadline::at(WorkMark::ZERO.saturating_add(cap)));
        }
        SolveSpec::new()
            .with_policy(policy)
            .with_limits(limits)
            .with_threads(threads)
    }
}

/// Instance target arguments shared by `compare` and `determinism`.
#[derive(Debug, Args)]
pub struct InstanceArgs {
    /// Instance name (when `--suite netlib`) or path to an `.mps`/`.mps.gz` file.
    pub target: String,
    /// Whether `target` refers to a file path or a Netlib catalog instance.
    #[arg(long, value_enum, default_value_t = InstanceSuiteArg::Files)]
    pub suite: InstanceSuiteArg,
    /// Override fixture directory for `--suite netlib`.
    #[arg(long)]
    pub data: Option<PathBuf>,
    /// Override manifest TSV path for `--suite netlib`.
    #[arg(long)]
    pub manifest: Option<PathBuf>,
}

impl InstanceArgs {
    /// Loads, scales, and compiles the target instance into an [`Instance`].
    ///
    /// # Panics
    ///
    /// Panics if the instance cannot be found, verified, parsed, or scaled.
    #[must_use]
    pub fn load(&self) -> (String, Instance) {
        match self.suite {
            InstanceSuiteArg::Files => {
                let path = PathBuf::from(&self.target);
                (self.target.clone(), Instance::from_path(&path))
            }
            InstanceSuiteArg::Netlib => {
                let catalog = catalog::Netlib::load_or_default(self.manifest.as_deref());
                let item = catalog.find(&self.target);
                let dir = self
                    .data
                    .clone()
                    .unwrap_or_else(|| Cache::resolve(None).netlib_dir());
                let text = Cache::load_netlib_from(&dir, item);
                (item.name.clone(), Instance::from_mps_str(&text))
            }
        }
    }
}

/// Arguments for `milp-bench run`.
#[derive(Debug, Args)]
pub struct RunArgs {
    /// Benchmark suite to execute (`netlib`, `miplib`, or `files`).
    #[arg(long, value_enum)]
    pub suite: SuiteArg,
    /// Files or directories containing `.mps`/`.mps.gz` problems (used with `--suite files`).
    pub paths: Vec<PathBuf>,
    /// Override manifest TSV path.
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Override fixture directory (defaults to `<cache>/<suite>`).
    #[arg(long)]
    pub data: Option<PathBuf>,
    /// Comma-separated filter of instance names or Netlib groups (`netlib`, `kennington`).
    #[arg(long)]
    pub only: Option<String>,
    /// Parallel outer benchmark worker count (runs distinct instances concurrently).
    #[arg(long, default_value_t = 1)]
    pub workers: u16,
    /// Shared solver policy and deterministic budget options.
    #[command(flatten)]
    pub solver: SolverArgs,
    /// Optional path to write the 19-column TSV ledger.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// Arguments for `milp-bench diff`.
#[derive(Debug, Args)]
pub struct DiffArgs {
    /// Baseline benchmark TSV ledger.
    pub base: PathBuf,
    /// Candidate benchmark TSV ledger.
    pub cand: PathBuf,
    /// Enforce Netlib regression gate.
    #[arg(long, conflicts_with_all = ["gate_miplib", "max_inc_drop"])]
    pub gate_netlib: bool,
    /// Enforce MIPLIB regression gate.
    #[arg(long, conflicts_with = "gate_netlib")]
    pub gate_miplib: bool,
    /// Maximum allowed drop in incumbent count for `--gate-miplib` (default 0).
    #[arg(long)]
    pub max_inc_drop: Option<usize>,
}

impl DiffArgs {
    /// Resolves the requested regression [`Gate`].
    #[must_use]
    pub fn gate(&self) -> Gate {
        if self.gate_netlib {
            Gate::Netlib
        } else if self.gate_miplib {
            Gate::Miplib {
                max_inc_drop: self.max_inc_drop.unwrap_or(0),
            }
        } else {
            Gate::None
        }
    }
}

/// Arguments for `milp-bench compare`.
#[derive(Debug, Args)]
pub struct CompareArgs {
    /// Instance file path or Netlib name.
    #[command(flatten)]
    pub instance: InstanceArgs,
    /// Configuration pair to compare.
    #[arg(long, value_enum, default_value_t = CompareMode::Barrier)]
    pub mode: CompareMode,
    /// Base solver policy and deterministic budget options.
    #[command(flatten)]
    pub solver: SolverArgs,
}

/// Arguments for `milp-bench determinism`.
#[derive(Debug, Args)]
pub struct DeterminismArgs {
    /// Instance file path or Netlib name.
    #[command(flatten)]
    pub instance: InstanceArgs,
    /// Number of repeated solves (must be at least 2).
    #[arg(long, default_value_t = 3)]
    pub runs: usize,
    /// Solver policy and deterministic budget options.
    #[command(flatten)]
    pub solver: SolverArgs,
}
