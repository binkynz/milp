//! Exhaustive simplex policy configuration and scaled-space numerical tolerances.
//!
//! All dual simplex rule switches, scaling policies, pricing regimes, refactorization triggers,
//! acceptance thresholds, and bound-evaluation settings live under [`SimplexPolicy`].
//! Numerical tolerances and heuristics steer floating-point pivot selection only; exact dual
//! bounds, optimality checks, and infeasibility certificates are verified in exact arithmetic.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable
//!   implementation. Dissertation, Universität Paderborn.

#![deny(dead_code)]

use std::num::NonZeroU32;

/// Exhaustive solver configuration passed when constructing a [`crate::session::Session`].
///
/// [`SimplexPolicy::default`] selects the standard deterministic configuration. Non-default policy
/// switches alter only which floating-point basis trajectory is followed, never the soundness of
/// exact bounds or certificates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SimplexPolicy {
    /// Matrix scaling mode and bounded equilibration parameters.
    pub scaling: ScalingPolicy,
    /// Dual pricing weights, ranker selection, and adaptive Devex switches.
    pub pricing: PricingPolicy,
    /// Simplex algorithm family selector (`Dual`, `Primal`, `Sifting`, or `Auto`).
    pub method: Method,
    /// Warm-start preference when both primal and dual bounds are violated under [`Method::Auto`].
    pub warm_method: WarmMethod,
    /// Primal simplex edge-weight maintenance strategy (`Auto` crossover, exact PSE, or Devex).
    pub primal_pricing: PrimalPricing,
    /// Column sifting working-set seeding, purging, strategy, and diversion settings.
    pub sifting: SiftingPolicy,
    /// Routine basis refactorization trigger, cycle-guard window, and dense-bump gate.
    pub refactor: RefactorPolicy,
    /// Scaled-space primal/dual feasibility, pivot tolerance, and mismatch thresholds.
    pub numerical: NumericalPolicy,
    /// Basis acceptance residual, solve-error, drift, and cleanup limits.
    pub acceptance: AcceptancePolicy,
    /// Anti-degeneracy cost perturbation switch, stall rules, and spread settings.
    pub perturbation: PerturbationPolicy,
    /// Initial basis crash selection strategy.
    pub crash: Crash,
    /// Hypersparse FTRAN/BTRAN reachability routing switch.
    pub hypersparsity: Hypersparsity,
    /// Policy governing automatic exact bound evaluation on stopped or completed solves.
    pub bound: BoundEvaluationPolicy,
    /// Diagnostic exact-weight sampling frequency.
    pub diagnostics: Sampling,
}

/// Simplex algorithm family selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Method {
    /// Dual simplex solver (default).
    #[default]
    Dual,
    /// Primal simplex solver (piecewise-linear Phase I and edge-weighted Phase II).
    Primal,
    /// Column sifting over an adaptively maintained active working set (`Bixby 2002`).
    Sifting,
    /// Continuous cost-ratio and feasibility-aware selector across `Dual`, `Primal`, and `Sifting`.
    Auto,
}

/// Working-set formulation strategy used during column sifting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SiftingStrategy {
    /// Prefer in-place Primal Sifting whenever nonbasics start dual-infeasible or open/free, and
    /// Dual subproblem sifting only when dual-feasible, all finite-boxed, and flip-free.
    #[default]
    Auto,
    /// Force in-place Primal Sifting directly over the shared parent basis and primal iterate.
    Primal,
    /// Use bounded Dual subproblem sifting when finite boxes permit (falling back smoothly to
    /// in-place Primal Sifting before bound-flip explosions occur).
    Dual,
}

/// Parameters controlling column sifting working-set size, purging tenure, diversion, and auto gates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SiftingPolicy {
    /// Working-set formulation strategy (`Auto`, `Primal`, or `Dual`).
    pub strategy: SiftingStrategy,
    /// Initial working-set column target multiplier relative to active row count `m`.
    pub seed_multiplier: u32,
    /// Consecutive inactive outer rounds a nonbasic remains unpivoted before purging.
    pub purge_tenure: u32,
    /// Active structural fraction (`|W_k| / n`) above which sifting diverts to direct simplex.
    pub rematerialize_fraction: f64,
    /// Minimum direct-vs-sifting work estimate ratio required for [`Method::Auto`] to sift.
    pub break_even_ratio: f64,
    /// Normalized sifting setup and outer-scan fixed cost overhead used by [`Method::Auto`].
    pub setup_overhead: f64,
}

impl Default for SiftingPolicy {
    fn default() -> SiftingPolicy {
        SiftingPolicy {
            strategy: SiftingStrategy::Auto,
            seed_multiplier: 3,
            purge_tenure: 2,
            rematerialize_fraction: 0.55,
            break_even_ratio: 1.35,
            setup_overhead: 2.0,
        }
    }
}

/// Warm-start resolution policy when both primal and dual violations exist under [`Method::Auto`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WarmMethod {
    /// Conservative MILP node default: prefer [`Method::Dual`] when warm start is both primal-
    /// and dual-infeasible.
    #[default]
    PreferDualOnWarm,
    /// Select strictly by normalized aspect-ratio and infeasibility score even when warm-started.
    Strict,
}

/// Primal simplex edge-weight maintenance strategy (`Goldfarb & Reid 1977`; `Harris 1973`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrimalPricing {
    /// Deterministic adaptive crossover between exact
    /// steepest edge and Harris Devex.
    #[default]
    Auto,
    /// Exact Forrest-Goldfarb Primal Steepest Edge (`gamma_j = 1 + ||B^{-1} a_j||^2`).
    SteepestEdge,
    /// Approximate Harris Primal Devex reference framework.
    Devex,
}

/// Matrix scaling strategy and bounded power-of-two equilibration parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScalingPolicy {
    /// Scaling pass mode (`BoxRow` or adaptive `Equilibrated`).
    pub mode: Scaling,
    /// Bounded Ruiz equilibration parameters applied when `mode` is [`Scaling::Equilibrated`].
    pub equilibration: Equilibration,
}

/// Matrix scaling strategy used when constructing the scaled LP model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Scaling {
    /// Wide-box column scaling followed by a single power-of-two row pass.
    #[default]
    BoxRow,
    /// Deterministic four-pass alternating power-of-two row and column matrix equilibration
    /// whenever the `BoxRow`-scaled matrix row spread exceeds four binary exponents.
    Equilibrated,
}

/// Parameters governing bounded power-of-two Ruiz equilibration passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Equilibration {
    /// Minimum alternating row/column equilibration passes when initial spread exceeds
    /// [`Equilibration::spread_threshold`].
    pub min_passes: usize,
    /// Maximum alternating row/column equilibration passes.
    pub max_passes: usize,
    /// Initial `BoxRow` row exponent spread at or below which equilibration is skipped.
    pub spread_threshold: i32,
    /// Target row exponent spread at or below which equilibration stops early after
    /// [`Equilibration::min_passes`].
    pub target_spread: i32,
    /// Maximum permitted difference `max(row_exp) - least` for exact `i128` shift safety.
    pub max_row_least_span: i32,
    /// Bit margin subtracted from finite column bound magnitude when setting column exponent
    /// floor.
    pub box_slack_bits: i32,
    /// Maximum downward shift from positive `BoxRow` column exponents.
    pub wide_box_margin: i32,
}

impl Default for Equilibration {
    fn default() -> Equilibration {
        Equilibration {
            min_passes: EQUILIBRATION_MIN_PASSES,
            max_passes: EQUILIBRATION_MAX_PASSES,
            spread_threshold: EQUILIBRATION_SPREAD_THRESHOLD,
            target_spread: EQUILIBRATION_TARGET_SPREAD,
            max_row_least_span: EQUILIBRATION_MAX_ROW_LEAST_SPAN,
            box_slack_bits: EQUILIBRATION_BOX_SLACK_BITS,
            wide_box_margin: EQUILIBRATION_WIDE_BOX_MARGIN,
        }
    }
}

/// Dual simplex leaving-row selection, steepest-edge weights, and adaptive Devex switches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PricingPolicy {
    /// Steepest-edge vs. Devex pricing weight strategy.
    pub devex: Devex,
    /// Leaving-row (CHUZR) selection data structure.
    pub chuzr: Chuzr,
    /// Minimum allowed steepest-edge or Devex pricing weight after clamping.
    pub dse_weight_floor: f64,
    /// Lower ratio threshold (`w_r / ||rho_r||^2`) for diagnosing underestimated leaving
    /// weights.
    pub weight_low: f64,
    /// Upper ratio threshold (`w_r / ||rho_r||^2`) for diagnosing overestimated leaving
    /// weights.
    pub weight_high: f64,
    /// Factor discrepancy between a Devex weight and its framework value that triggers a
    /// framework reset.
    pub devex_reset: f64,
}

impl Default for PricingPolicy {
    fn default() -> PricingPolicy {
        PricingPolicy {
            devex: Devex::default(),
            chuzr: Chuzr::default(),
            dse_weight_floor: DSE_WEIGHT_FLOOR,
            weight_low: WEIGHT_LOW,
            weight_high: WEIGHT_HIGH,
            devex_reset: DEVEX_RESET,
        }
    }
}

/// Controls whether leaving-row selection scans infeasible rows or ranks them in a heap.
///
/// Both variants select the exact same leaving row on every pivot; only
/// [`crate::counter::LinearTouched::chuzr`] differs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Chuzr {
    /// Adaptively switch between linear scan (with shortlist) and candidate heap using measured
    /// empirical work.
    #[default]
    Gauged,
    /// Always select leaving rows via the ranked heap regardless of basis size.
    Ranked,
}

/// Selects between dual steepest-edge weights and Devex reference weights.
///
/// Weights only steer leaving-row choice and never affect exact bounds or certificates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Devex {
    /// Use dual steepest-edge weights throughout.
    Off,
    /// Use Devex reference weights throughout (skipping the steepest-edge update FTRAN).
    Always,
    /// Adaptively switch between steepest edge and Devex based on pivot-work accounting,
    /// recalling steepest edge if Devex stalls or strict recovery runs.
    #[default]
    Account,
    /// Like [`Devex::Account`], also switching to Devex while pivot rows remain dense.
    Rows,
}

/// Routine basis refactorization schedule, cycle-guard window, and dense trailing-block gate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RefactorPolicy {
    /// Routine basis refactorization schedule.
    pub trigger: RefactorTrigger,
    /// Cycle-guard window behavior across basis refactorizations.
    pub cycle: Window,
    /// Thresholds governing when LU factorization switches to dense trailing-block elimination.
    pub dense_bump: DenseBump,
}

/// Selects when routine basis refactorizations occur.
///
/// Both variants read factor sizes only, preserving identical trajectories regardless of
/// [`Hypersparsity`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RefactorTrigger {
    /// Refactorize after a fixed update count.
    UpdateLimit,
    /// Scale the maximum update ceiling with row count and refactorize earlier once average
    /// work per update stops decreasing.
    #[default]
    Amortised,
}

impl RefactorTrigger {
    // Update ceiling for a fresh factorization of `rows` rows.
    pub(crate) fn limit(self, rows: u32) -> u32 {
        match self {
            RefactorTrigger::UpdateLimit => UPDATE_LIMIT,
            RefactorTrigger::Amortised => {
                (rows / UPDATE_LIMIT_ROWS).clamp(UPDATE_LIMIT, UPDATE_LIMIT_MAX)
            }
        }
    }
}

/// Controls whether the cycle guard retains recent basis fingerprints across routine
/// refactorizations of the same basis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Window {
    /// Keep the recent-basis window across refactorizations that leave the basis unchanged.
    #[default]
    Kept,
    /// Clear the recent-basis window on every refactorization.
    Reset,
}

/// Rational fill-density threshold (`numerator / denominator`) in `[0, 1]` used to gate dense
/// trailing-block LU elimination.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DensityRatio {
    numerator: u32,
    denominator: NonZeroU32,
}

impl DensityRatio {
    /// Default dense trailing-block fill threshold (`3 / 4`).
    pub const THREE_QUARTERS: DensityRatio = DensityRatio {
        numerator: DENSE_BUMP_DENSITY_NUMERATOR,
        denominator: match NonZeroU32::new(DENSE_BUMP_DENSITY_DENOMINATOR) {
            Some(den) => den,
            None => NonZeroU32::MIN,
        },
    };

    /// Constructs a density ratio `numerator / denominator` when `denominator > 0` and
    /// `numerator <= denominator`.
    pub const fn new(numerator: u32, denominator: u32) -> Option<DensityRatio> {
        let Some(den) = NonZeroU32::new(denominator) else {
            return None;
        };
        if numerator > denominator {
            return None;
        }
        Some(DensityRatio {
            numerator,
            denominator: den,
        })
    }

    /// Returns the numerator of the fill-density ratio.
    pub const fn numerator(self) -> u32 {
        self.numerator
    }

    /// Returns the positive denominator of the fill-density ratio.
    pub const fn denominator(self) -> u32 {
        self.denominator.get()
    }

    #[inline]
    pub(crate) fn meets(self, nonzeros: u64, remaining: u64) -> bool {
        let rem_sq = remaining.saturating_mul(remaining);
        nonzeros.saturating_mul(u64::from(self.denominator.get()))
            >= rem_sq.saturating_mul(u64::from(self.numerator))
    }
}

impl Default for DensityRatio {
    fn default() -> DensityRatio {
        DensityRatio::THREE_QUARTERS
    }
}

/// Thresholds governing when LU factorization switches from sparse Markowitz elimination
/// to contiguous dense trailing-block elimination.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DenseBump {
    /// Minimum remaining active rows required before switching to dense elimination.
    pub tile_cap: u32,
    /// Maximum remaining active rows permitted for dense elimination.
    pub max_rows: u32,
    /// Minimum active-submatrix fill density (`nnz / rem^2`) required to switch to dense
    /// elimination.
    pub density: DensityRatio,
}

impl Default for DenseBump {
    fn default() -> DenseBump {
        DenseBump {
            tile_cap: DENSE_BUMP_TILE_CAP,
            max_rows: DENSE_BUMP_MAX_ROWS,
            density: DensityRatio::THREE_QUARTERS,
        }
    }
}

/// Scaled-space primal/dual feasibility tolerances and pivoting thresholds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NumericalPolicy {
    /// Primal and dual feasibility tolerances in scaled space.
    pub feasibility: Feasibility,
    /// Pivot-element magnitude schedule, growth factor, and mismatch thresholds.
    pub pivoting: Pivoting,
}

/// Maximum allowed bound violations for primal values and reduced costs in scaled space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feasibility {
    /// Maximum allowed primal violation outside a variable's scaled box.
    pub primal: f64,
    /// Maximum allowed wrong-signed reduced cost for a nonbasic variable in scaled space.
    pub dual: f64,
}

impl Default for Feasibility {
    fn default() -> Feasibility {
        Feasibility {
            primal: PRIMAL_FEASIBILITY,
            dual: DUAL_FEASIBILITY,
        }
    }
}

/// Pivot-element magnitude schedule, growth multiplier, and row/column agreement thresholds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pivoting {
    /// Minimum pivot-element magnitude schedule indexed by eta update count.
    pub schedule: Schedule,
    /// Factor by which the pivot tolerance grows after numerical distrust.
    pub growth: f64,
    /// Agreement thresholds comparing row-priced and column-solved pivot elements.
    pub mismatch: Mismatch,
}

impl Default for Pivoting {
    fn default() -> Pivoting {
        Pivoting {
            schedule: PIVOT_TOLERANCE,
            growth: PIVOT_TOLERANCE_GROWTH,
            mismatch: Mismatch {
                refactor: PIVOT_MISMATCH_REFACTOR,
                reject: PIVOT_MISMATCH_REJECT,
            },
        }
    }
}

/// Relative mismatch thresholds between `alpha_rq` from the pivot row and `alpha_q[r]`
/// from FTRAN.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mismatch {
    /// Relative mismatch at or above which the factor is marked drifting for
    /// refactorization.
    pub refactor: f64,
    /// Relative mismatch at or above which the candidate pivot is rejected.
    pub reject: f64,
}

impl Mismatch {
    // Compares alpha_rq from the pivot row with alpha_q[r] from the column solve, relative to the
    // smaller magnitude.
    pub(crate) fn agreement(&self, priced: f64, solved: f64) -> Agreement {
        let smaller = priced.abs().min(solved.abs());
        let mismatch = (priced.abs() - solved.abs()).abs() / smaller;

        if priced.signum() != solved.signum()
            || smaller == 0.0
            || mismatch.is_nan()
            || mismatch >= self.reject
        {
            return Agreement::Reject;
        }
        if mismatch >= self.refactor {
            return Agreement::Drifting;
        }
        Agreement::Agree
    }
}

// How the pivot row's alpha_rq and the column solve's alpha_q[r] agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Agreement {
    Agree,
    // Accepted, but the factor has started to drift: refactorize right after.
    Drifting,
    Reject,
}

/// Three-step pivot tolerance schedule tightening as factor updates accumulate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Schedule {
    /// Ordered schedule steps checked against the current eta update count.
    pub steps: [Step; 3],
}

impl Schedule {
    pub(crate) fn tolerance(&self, updates: u32) -> f64 {
        self.steps
            .iter()
            .find(|step| updates < step.updates_below)
            .or(self.steps.last())
            .map_or(0.0, |step| step.tolerance)
    }
}

/// Pivot tolerance applied while the factor carries fewer than `updates_below` updates in a
/// [`Schedule`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    /// Exclusive upper bound on eta updates for this step.
    pub updates_below: u32,
    /// Minimum accepted pivot-element magnitude in scaled space.
    pub tolerance: f64,
}

/// Thresholds a factored basis must satisfy before its iterate is trusted, how many
/// incremental updates a verified iterate is carried across, and how many cleanup rounds are
/// allowed after restoring true costs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcceptancePolicy {
    /// Maximum allowed primal or dual residual after recomputation.
    pub residual: f64,
    /// Maximum allowed relative error on the factorization solve-error test.
    pub solve_error: f64,
    /// Maximum number of incremental updates before forcing a from-scratch acceptance check.
    pub drift: u32,
    /// Maximum cleanup rounds after removing cost perturbation.
    pub cleanup_rounds: u32,
}

impl Default for AcceptancePolicy {
    fn default() -> AcceptancePolicy {
        AcceptancePolicy {
            residual: RESIDUAL,
            solve_error: SOLVE_ERROR,
            drift: DRIFT_LIMIT,
            cleanup_rounds: CLEANUP_ROUNDS,
        }
    }
}

/// Configuration for anti-degeneracy cost perturbation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerturbationPolicy {
    /// Whether anti-degeneracy cost perturbation is enabled.
    pub mode: Perturbation,
    /// Stall rule governing when cost perturbation spread is raised.
    pub raise: Raise,
    /// Initial perturbation magnitude in scaled cost units.
    pub base: f64,
    /// Deterministic seed for per-variable perturbation keys.
    pub seed: u64,
    /// Consecutive stalled pivots before raising the perturbation spread.
    pub stall_pivots: u32,
    /// Consecutive degenerate pivots in an unperturbed warm solve before activating
    /// perturbation.
    pub deferred_stall_pivots: u32,
}

impl Default for PerturbationPolicy {
    fn default() -> PerturbationPolicy {
        PerturbationPolicy {
            mode: Perturbation::default(),
            raise: Raise::default(),
            base: PERTURBATION_BASE,
            seed: PERTURBATION_SEED,
            stall_pivots: STALL_PIVOTS,
            deferred_stall_pivots: DEFERRED_STALL_PIVOTS,
        }
    }
}

/// Controls whether anti-degeneracy cost perturbation is applied during dual simplex solves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Perturbation {
    /// Perturb working costs to break dual degeneracy (true costs are restored before acceptance).
    On,
    /// Start unperturbed and activate anti-degeneracy perturbation only after consecutive
    /// degenerate pivots (`deferred_stall_pivots`).
    #[default]
    Auto,
    /// Keep true working costs throughout the solve.
    Off,
}

/// Controls how a perturbed solve detects stalling before raising the perturbation spread.
///
/// [`Raise::default`] selects [`Raise::Steps`], avoiding per-pivot working-objective sweeps while
/// perturbation is active. Changes only working-cost scheduling; true costs are restored before
/// acceptance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Raise {
    /// Raise after `stall_pivots` consecutive pivots without working-objective increase.
    Objective,
    /// Raise after `stall_pivots` consecutive zero-step dual pivots (skipping per-pivot
    /// working-objective sweeps).
    #[default]
    Steps,
}

/// Starting basis of one [`Polish`] re-solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PolishStart {
    /// Resume from the basis the unverified solve ended on.
    Warm,
    /// Start from scratch.
    Cold,
}

/// One re-solve of an LP whose optimal basis did not verify exactly or whose solve stopped on a
/// numerical failure: tighter tolerances, a changed perturbation or scaling, and a start basis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Polish {
    perturbation: Perturbation,
    scaling: Option<Scaling>,
    feasibility: Feasibility,
    start: PolishStart,
}

impl Polish {
    /// Escalating re-solves, tried in order until one basis verifies: unperturbed with strict
    /// tolerances, perturbed with a strict primal tolerance, box-row scaled, and from scratch.
    pub const LADDER: [Polish; 4] = [
        Polish::new(Perturbation::Off, None, 1.0e-12, 1.0e-12, PolishStart::Warm),
        Polish::new(Perturbation::On, None, 1.0e-13, 1.0e-8, PolishStart::Warm),
        Polish::new(
            Perturbation::On,
            Some(Scaling::BoxRow),
            1.0e-12,
            1.0e-8,
            PolishStart::Warm,
        ),
        Polish::new(Perturbation::On, None, 1.0e-12, 1.0e-7, PolishStart::Cold),
    ];

    const fn new(
        perturbation: Perturbation,
        scaling: Option<Scaling>,
        primal: f64,
        dual: f64,
        start: PolishStart,
    ) -> Polish {
        Polish {
            perturbation,
            scaling,
            feasibility: Feasibility { primal, dual },
            start,
        }
    }

    /// `base` with this pass's perturbation, scaling, and feasibility tolerances.
    #[must_use]
    pub const fn apply(self, mut base: SimplexPolicy) -> SimplexPolicy {
        base.perturbation.mode = self.perturbation;
        if let Some(scaling) = self.scaling {
            base.scaling.mode = scaling;
        }
        base.numerical.feasibility = self.feasibility;
        base
    }

    /// Starting basis of this pass.
    #[must_use]
    pub const fn start(self) -> PolishStart {
        self.start
    }
}

/// Initial basis selection strategy when starting a solve from scratch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Crash {
    /// Start from the all-logical (slack) basis.
    #[default]
    Off,
    /// Build a deterministic lower-triangular structural basis before starting simplex, falling
    /// back once to the slack basis if initial factorization or residual verification fails at
    /// pivot zero.
    Triangular,
    /// Use [`Crash::Triangular`] when triangular singleton peeling places at least one quarter
    /// of the basis rows structurally, and [`Crash::Off`] otherwise.
    Auto,
}

/// Controls whether FTRAN and BTRAN use hypersparse reachability traversal.
///
/// Both modes produce bit-identical numerical results; only touched work counts differ.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Hypersparsity {
    /// Use reachability-guided hypersparse solves when density is low.
    #[default]
    On,
    /// Sweep the full factor on every FTRAN and BTRAN.
    Off,
}

/// Controls when exact safe dual bounds are evaluated automatically on a solve outcome.
///
/// None of these policies changes which pivots are taken; exact infeasibility certificates and
/// exact cutoff checks are always verified whenever an LP stops on a candidate ray or cutoff.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BoundEvaluationPolicy {
    /// Evaluate the full exact safe dual bound automatically before returning
    /// [`crate::solve::Outcome::Unsolved`], running 384-bit free-column correction and wide
    /// widening passes as needed.
    #[default]
    Each,
    /// Evaluate only the direct dyadic safe dual bound on [`crate::solve::Outcome::Unsolved`],
    /// skipping 384-bit free-column correction and wide widening passes unless explicitly queried.
    Direct,
    /// Leave [`crate::solve::Unsolved::bound`] as `None`; callers may evaluate an exact bound
    /// on demand via [`crate::session::Session::bound`] or [`crate::solve::solution::View::safe`].
    Asked,
    /// Skip automatic exact safe bound evaluation on [`crate::solve::Outcome::Unsolved`] for
    /// steering-only callers (such as primal diving) while keeping exact cutoff and infeasibility
    /// verification intact.
    SteeringOnly,
}

/// Controls diagnostic exact-weight sampling recorded into
/// [`crate::counter::diagnostics::TraceHistograms::sample_error`].
///
/// Pure measurement; changes no pivot, route, or work counter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Sampling {
    /// Do not sample exact weights.
    #[default]
    Off,
    /// Sample a fixed deterministic subset of positions every `64` pivots.
    On,
    /// Sample a fixed deterministic subset of positions after every pivot.
    EveryPivot,
}

impl Sampling {
    // Pivots between samples, `None` when sampling is off.
    pub(crate) fn interval(self) -> Option<u64> {
        match self {
            Sampling::Off => None,
            Sampling::On => Some(SAMPLE_INTERVAL),
            Sampling::EveryPivot => Some(1),
        }
    }
}

const PRIMAL_FEASIBILITY: f64 = 1e-7;
pub(crate) const DUAL_FEASIBILITY: f64 = 1e-7;

pub(crate) const PIVOT_TOLERANCE: Schedule = Schedule {
    steps: [
        Step {
            updates_below: 10,
            tolerance: 1e-9,
        },
        Step {
            updates_below: 20,
            tolerance: 3e-8,
        },
        Step {
            updates_below: u32::MAX,
            tolerance: 1e-6,
        },
    ],
};
const PIVOT_TOLERANCE_GROWTH: f64 = 10.0;

pub(crate) const ZERO: f64 = 1e-14;

pub(crate) const LU_THRESHOLDS: [f64; 3] = [0.1, 0.5, 0.9];
pub(crate) const LU_PIVOT_ABSOLUTE: f64 = 1e-10;
pub(crate) const MARKOWITZ_SEARCH: u32 = 4;

const DENSE_BUMP_MAX_ROWS: u32 = 256;
const DENSE_BUMP_TILE_CAP: u32 = 16;
const DENSE_BUMP_DENSITY_NUMERATOR: u32 = 3;
const DENSE_BUMP_DENSITY_DENOMINATOR: u32 = 4;
pub(crate) const DENSE_BUMP_GROWTH: f64 = 1.0e8;

pub(crate) const PRICE_DENSE_ROW: usize = 32;

const PIVOT_MISMATCH_REFACTOR: f64 = 1e-9;
const PIVOT_MISMATCH_REJECT: f64 = 1e-7;
pub(crate) const FT_DIAGONAL_MIN: f64 = 1e-9;

const RESIDUAL: f64 = 1e-9;
pub(crate) const TIGHT_DUAL_TOLERANCE: f64 = 1e-13;
pub(crate) const PRIMAL_RESIDUAL_SAFETY_CAP: f64 = 1e-5;
const SOLVE_ERROR: f64 = 1e-8;
pub(crate) const SOLVE_ERROR_COLUMNS: u32 = 50;
const DRIFT_LIMIT: u32 = 64;

pub(crate) const DSE_WEIGHT_FLOOR: f64 = 1e-4;
pub(crate) const WEIGHT_CEILING: f64 = f64::from_bits(0x7E70_0000_0000_0000);
const WEIGHT_LOW: f64 = 0.5;
const WEIGHT_HIGH: f64 = 17.0;
pub(crate) const WEIGHT_REPICK_RATIO: f64 = 0.25;
pub(crate) const DSE_MAX_REPICKS: u32 = 2;
const DEVEX_RESET: f64 = 16.0;
pub(crate) const DSE_INIT_WORK_BUDGET: u64 = 64_000;
const DSE_INIT_ROW_BASE_COST: u64 = 16;

// Continuous structural work estimate (`sum_r (base + 2 * deg)`) for computing exact DSE weights
// across `rows` rows of an LU factor with `factor_nonzeros` entries.
pub(crate) fn estimated_dse_init_work(rows: u32, factor_nonzeros: usize) -> u64 {
    let rows_u = u64::from(rows);
    let nnz_u = u64::try_from(factor_nonzeros).unwrap_or(u64::MAX);
    let avg_deg = nnz_u.div_ceil(rows_u.max(1));
    rows_u.saturating_mul(DSE_INIT_ROW_BASE_COST.saturating_add(avg_deg.saturating_mul(2)))
}

// Minimum per-BTRAN fixed setup charge accumulated alongside touched entries during bounded exact
// steepest-edge weight initialization.
pub(crate) const DSE_INIT_CALL_OVERHEAD: u64 = DSE_INIT_ROW_BASE_COST;

pub(crate) const SOLVE_ERROR_MIN_COUNT: u32 = 3;
pub(crate) const SOLVE_ERROR_RATE_NUM: u64 = 1;
pub(crate) const SOLVE_ERROR_RATE_DEN: u64 = 16;

const SAMPLE_INTERVAL: u64 = 64;
pub(crate) const SAMPLE_POSITIONS: u64 = 4;
pub(crate) const SAMPLE_SEED: u64 = 0x5A3D_1E00_7C0F_FEE5;

pub(crate) const DEGENERATE_GAIN: f64 = 1e-9;
const PERTURBATION_BASE: f64 = 5e-7;
const PERTURBATION_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

const UPDATE_LIMIT: u32 = 100;
pub(crate) const UPDATE_LIMIT_MIN: u32 = 10;
const UPDATE_LIMIT_ROWS: u32 = 24;
const UPDATE_LIMIT_MAX: u32 = 400;

pub(crate) const AMORTISED_COST: u64 = 8;
pub(crate) const CYCLE_WINDOW: usize = 64;
pub(crate) const FILL_GROWTH: f64 = 2.0;

pub(crate) const BFRT_PASSES_BEFORE_SORT: u32 = 8;

pub(crate) const DSE_RECOMPUTE_CHARGE: u32 = 64;
pub(crate) const APPEND_ENTRY_CHARGE: u32 = 1_024;
const STALL_PIVOTS: u32 = 50;
const DEFERRED_STALL_PIVOTS: u32 = 3;
const CLEANUP_ROUNDS: u32 = 3;

pub(crate) const OBJECTIVE_SCALE_EXPONENT: i32 = 10;
pub(crate) const COLUMN_SCALE_WIDE: i32 = 10;
pub(crate) const COLUMN_SCALE_BITS: i32 = 4;
pub(crate) const COLUMN_SCALE_LIMIT: i32 = 32;
pub(crate) const CHECKED_BOX_EXPONENT: u32 = 14;
pub(crate) const WIDE_BOX_EXPONENT: u32 = 46;
pub(crate) const WIDE_COLUMN_SCALE_LIMIT: i32 = 16;
pub(crate) const STRICT_COLUMN_LIMIT: i32 = 10;
pub(crate) const STRICT_SHIFT: i32 = 3;
pub(crate) const VERTEX_EXPONENT: i32 = -24;

pub(crate) const CUTOFF_CHECK_INTERVAL: u32 = 10;
pub(crate) const RETRY_FLOOR: u64 = 512;
pub(crate) const RETRY_SHARE: u64 = 8;

pub(crate) const SAFE_SHIFT: i32 = 52;
pub(crate) const SAFE_MULTIPLIER_LIMIT: f64 = 1024.0;

const EQUILIBRATION_MIN_PASSES: usize = 4;
const EQUILIBRATION_MAX_PASSES: usize = 8;
const EQUILIBRATION_SPREAD_THRESHOLD: i32 = 4;
const EQUILIBRATION_TARGET_SPREAD: i32 = 4;
const EQUILIBRATION_MAX_ROW_LEAST_SPAN: i32 = 72;
const EQUILIBRATION_BOX_SLACK_BITS: i32 = 20;
const EQUILIBRATION_WIDE_BOX_MARGIN: i32 = 12;

pub(crate) const REFACTOR_PIVOT_CHARGE: u32 = 64;

#[cfg(test)]
mod tests {
    use std::hash::{DefaultHasher, Hash, Hasher};

    use crate::policy;

    fn hash_of<T: Hash>(value: &T) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn policy_defaults_match_enum_defaults() {
        let defaults = policy::SimplexPolicy::default();
        assert_eq!(policy::Perturbation::default(), defaults.perturbation.mode);
        assert_eq!(policy::Method::default(), defaults.method);
        assert_eq!(policy::WarmMethod::default(), defaults.warm_method);
        assert_eq!(policy::PrimalPricing::default(), defaults.primal_pricing);
        assert_eq!(policy::Hypersparsity::default(), defaults.hypersparsity);
        assert_eq!(policy::Sampling::default(), defaults.diagnostics);
        assert_eq!(policy::Raise::default(), defaults.perturbation.raise);
        assert_eq!(policy::Devex::default(), defaults.pricing.devex);
        assert_eq!(policy::Chuzr::default(), defaults.pricing.chuzr);
        assert_eq!(policy::Scaling::default(), defaults.scaling.mode);
        assert_eq!(policy::Crash::default(), defaults.crash);
        assert_eq!(
            policy::RefactorTrigger::default(),
            defaults.refactor.trigger
        );
        assert_eq!(policy::Window::default(), defaults.refactor.cycle);
        assert_eq!(policy::BoundEvaluationPolicy::default(), defaults.bound);
    }

    #[test]
    fn policy_enums_implement_hash_consistently() {
        assert_ne!(
            hash_of(&policy::Chuzr::Gauged),
            hash_of(&policy::Chuzr::Ranked)
        );
        assert_ne!(
            hash_of(&policy::Window::Kept),
            hash_of(&policy::Window::Reset)
        );
        assert_ne!(
            hash_of(&policy::Raise::Objective),
            hash_of(&policy::Raise::Steps)
        );
        assert_ne!(
            hash_of(&policy::Crash::Off),
            hash_of(&policy::Crash::Triangular)
        );
        assert_ne!(hash_of(&policy::Crash::Off), hash_of(&policy::Crash::Auto));
        assert_ne!(
            hash_of(&policy::Crash::Triangular),
            hash_of(&policy::Crash::Auto)
        );
        assert_ne!(
            hash_of(&policy::Scaling::BoxRow),
            hash_of(&policy::Scaling::Equilibrated)
        );
        assert_ne!(
            hash_of(&policy::Perturbation::On),
            hash_of(&policy::Perturbation::Off)
        );
        assert_ne!(
            hash_of(&policy::Perturbation::On),
            hash_of(&policy::Perturbation::Auto)
        );
        assert_ne!(
            hash_of(&policy::Perturbation::Auto),
            hash_of(&policy::Perturbation::Off)
        );
        assert_ne!(
            hash_of(&policy::Hypersparsity::On),
            hash_of(&policy::Hypersparsity::Off)
        );
        assert_ne!(
            hash_of(&policy::Sampling::Off),
            hash_of(&policy::Sampling::On)
        );
        assert_ne!(
            hash_of(&policy::Sampling::Off),
            hash_of(&policy::Sampling::EveryPivot)
        );
        assert_ne!(
            hash_of(&policy::Sampling::On),
            hash_of(&policy::Sampling::EveryPivot)
        );
        assert_ne!(
            hash_of(&policy::BoundEvaluationPolicy::Asked),
            hash_of(&policy::BoundEvaluationPolicy::SteeringOnly)
        );
        assert_ne!(
            hash_of(&policy::Method::Dual),
            hash_of(&policy::Method::Primal)
        );
        assert_ne!(
            hash_of(&policy::Method::Dual),
            hash_of(&policy::Method::Sifting)
        );
        assert_ne!(
            hash_of(&policy::Method::Dual),
            hash_of(&policy::Method::Auto)
        );
        assert_ne!(
            hash_of(&policy::Method::Primal),
            hash_of(&policy::Method::Sifting)
        );
        assert_ne!(
            hash_of(&policy::Method::Primal),
            hash_of(&policy::Method::Auto)
        );
        assert_ne!(
            hash_of(&policy::Method::Sifting),
            hash_of(&policy::Method::Auto)
        );
        assert_ne!(
            hash_of(&policy::SiftingStrategy::Auto),
            hash_of(&policy::SiftingStrategy::Primal)
        );
        assert_ne!(
            hash_of(&policy::SiftingStrategy::Auto),
            hash_of(&policy::SiftingStrategy::Dual)
        );
        assert_ne!(
            hash_of(&policy::SiftingStrategy::Primal),
            hash_of(&policy::SiftingStrategy::Dual)
        );
        assert_eq!(policy::SiftingPolicy::default().seed_multiplier, 3);
        assert_eq!(policy::SiftingPolicy::default().purge_tenure, 2);
        assert_ne!(
            hash_of(&policy::WarmMethod::PreferDualOnWarm),
            hash_of(&policy::WarmMethod::Strict)
        );
        assert_ne!(
            hash_of(&policy::PrimalPricing::Auto),
            hash_of(&policy::PrimalPricing::SteepestEdge)
        );
        assert_ne!(
            hash_of(&policy::PrimalPricing::SteepestEdge),
            hash_of(&policy::PrimalPricing::Devex)
        );
        assert_eq!(
            hash_of(&policy::RefactorPolicy::default()),
            hash_of(&policy::RefactorPolicy {
                trigger: policy::RefactorTrigger::Amortised,
                cycle: policy::Window::Kept,
                dense_bump: policy::DenseBump::default(),
            })
        );
    }

    #[test]
    fn sampling_and_density_ratio_boundaries() {
        assert_eq!(policy::Sampling::Off.interval(), None);
        assert_eq!(policy::Sampling::On.interval(), Some(64));
        assert_eq!(policy::Sampling::EveryPivot.interval(), Some(1));

        assert!(policy::DensityRatio::new(1, 0).is_none());
        assert!(policy::DensityRatio::new(5, 4).is_none());
        let ratio = policy::DensityRatio::new(3, 4).unwrap();
        assert_eq!(ratio.numerator(), 3);
        assert_eq!(ratio.denominator(), 4);
        assert!(ratio.meets(12, 4));
        assert!(!ratio.meets(11, 4));
    }
}
