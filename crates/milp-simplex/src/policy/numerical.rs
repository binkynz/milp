//! Refactorization, scaled-space numerical, acceptance, and perturbation policy types.

use std::num::NonZeroU32;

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
/// [`crate::policy::Hypersparsity`].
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

/// Controls whether a solve goes on from an optimum whose feasibility tolerances could hide a
/// different objective, or an infeasible LP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Sharpness {
    /// Accept every optimum within the feasibility tolerances, as steering needs no more.
    #[default]
    Off,
    /// Refine an optimum in doubt and, if that does not settle it, pivot on under strict tolerances
    /// on the side in doubt, for callers that verify the final basis exactly. Where those pivots
    /// fail, the optimum is returned as
    /// [`VertexConfirmation::Doubted`](crate::solve::solution::VertexConfirmation::Doubted).
    On,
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
            schedule: super::PIVOT_TOLERANCE,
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

const PRIMAL_FEASIBILITY: f64 = 1e-7;
pub(crate) const DUAL_FEASIBILITY: f64 = 1e-7;
const PIVOT_TOLERANCE_GROWTH: f64 = 10.0;

const DENSE_BUMP_MAX_ROWS: u32 = 256;
const DENSE_BUMP_TILE_CAP: u32 = 16;
const DENSE_BUMP_DENSITY_NUMERATOR: u32 = 3;
const DENSE_BUMP_DENSITY_DENOMINATOR: u32 = 4;

const PIVOT_MISMATCH_REFACTOR: f64 = 1e-9;
const PIVOT_MISMATCH_REJECT: f64 = 1e-7;

const RESIDUAL: f64 = 1e-9;
const SOLVE_ERROR: f64 = 1e-8;
const DRIFT_LIMIT: u32 = 64;

const PERTURBATION_BASE: f64 = 5e-7;
const PERTURBATION_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

const UPDATE_LIMIT: u32 = 100;
const UPDATE_LIMIT_ROWS: u32 = 24;
const UPDATE_LIMIT_MAX: u32 = 400;

const STALL_PIVOTS: u32 = 50;
const DEFERRED_STALL_PIVOTS: u32 = 3;
const CLEANUP_ROUNDS: u32 = 3;
