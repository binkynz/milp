//! Numerical tolerances and thresholds governing dual simplex pivoting and acceptance.
//!
//! Three-way verdict (agree, drifting, reject); mismatches drive the LU-threshold and pivot-tolerance ladder with its own budget.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use std::num::NonZeroU32;

/// Grouped numerical tolerances in scaled space used to steer dual simplex solves.
///
/// [`Tolerances::default`] provides the standard measured defaults. Tolerances steer floating-point
/// decisions only; exact safe dual bounds and Farkas certificates are always verified in exact
/// arithmetic.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerances {
    /// Primal and dual feasibility tolerances.
    pub feasibility: Feasibility,
    /// Pivot-element magnitude schedule, growth factor, and mismatch thresholds.
    pub pivoting: Pivoting,
    /// Residual, solve-error, drift, and cleanup acceptance limits.
    pub acceptance: Acceptance,
    /// Steepest-edge and adaptive Devex pricing thresholds.
    pub pricing: Pricing,
    /// Cost-perturbation spread, seed, and stall thresholds.
    pub perturbation: Perturbation,
    /// Power-of-two Ruiz equilibration bounds and pass limits.
    pub equilibration: Equilibration,
}

impl Default for Tolerances {
    fn default() -> Tolerances {
        Tolerances {
            feasibility: Feasibility {
                primal: PRIMAL_FEASIBILITY,
                dual: DUAL_FEASIBILITY,
            },
            pivoting: Pivoting {
                schedule: PIVOT_TOLERANCE,
                growth: PIVOT_TOLERANCE_GROWTH,
                mismatch: Mismatch {
                    refactor: PIVOT_MISMATCH_REFACTOR,
                    reject: PIVOT_MISMATCH_REJECT,
                },
                dense_bump: DenseBump::default(),
            },
            acceptance: Acceptance {
                residual: RESIDUAL,
                solve_error: SOLVE_ERROR,
                drift: DRIFT_LIMIT,
                cleanup_rounds: CLEANUP_ROUNDS,
            },
            pricing: Pricing {
                dse_weight_floor: DSE_WEIGHT_FLOOR,
                weight_low: WEIGHT_LOW,
                weight_high: WEIGHT_HIGH,
                devex_reset: DEVEX_RESET,
                wide_aspect_ratio: WIDE_ASPECT_RATIO,
                cs_bound_scale: CS_BOUND_SCALE,
            },
            perturbation: Perturbation {
                base: PERTURBATION_BASE,
                seed: PERTURBATION_SEED,
                stall_pivots: STALL_PIVOTS,
                deferred_stall_pivots: DEFERRED_STALL_PIVOTS,
            },
            equilibration: Equilibration::default(),
        }
    }
}

/// Thresholds a factored basis must satisfy before its iterate is trusted, how many
/// incremental updates a verified iterate is carried across, and how many cleanup rounds are
/// allowed after restoring true costs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Acceptance {
    /// Maximum allowed primal or dual residual after recomputation.
    pub residual: f64,
    /// Maximum allowed relative error on the factorization solve-error test.
    pub solve_error: f64,
    /// Maximum number of incremental updates before forcing a from-scratch acceptance check.
    pub drift: u32,
    /// Maximum cleanup rounds after removing cost perturbation.
    pub cleanup_rounds: u32,
}

/// Maximum allowed bound violations for primal values and reduced costs in scaled space.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feasibility {
    /// Maximum allowed primal violation outside a variable's scaled box.
    pub primal: f64,
    /// Maximum allowed wrong-signed reduced cost for a nonbasic variable in scaled space.
    pub dual: f64,
}

/// Configuration for anti-degeneracy cost perturbation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Perturbation {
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

/// Pivot-element magnitude schedule, growth multiplier, and row/column agreement thresholds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pivoting {
    /// Minimum pivot-element magnitude schedule indexed by eta update count.
    pub schedule: Schedule,
    /// Factor by which the pivot tolerance grows after numerical distrust.
    pub growth: f64,
    /// Agreement thresholds comparing row-priced and column-solved pivot elements.
    pub mismatch: Mismatch,
    /// Thresholds governing when LU factorization switches to dense trailing-block elimination.
    pub dense_bump: DenseBump,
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
#[non_exhaustive]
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

/// Relative mismatch thresholds between `alpha_rq` from the pivot row and `alpha_q[r]`
/// from FTRAN.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mismatch {
    /// Relative mismatch at or above which the factor is marked drifting for
    /// refactorization.
    pub refactor: f64,
    /// Relative mismatch at or above which the candidate pivot is rejected.
    pub reject: f64,
}

impl Mismatch {
    // Compares α_rq from the pivot row with α_q[r] from the column solve, relative to the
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

/// Three-step pivot tolerance schedule tightening as factor updates accumulate.
#[non_exhaustive]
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
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    /// Exclusive upper bound on eta updates for this step.
    pub updates_below: u32,
    /// Minimum accepted pivot-element magnitude in scaled space.
    pub tolerance: f64,
}

/// Thresholds steering dual steepest-edge weights and Devex framework resets.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pricing {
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
    /// Structural-to-row aspect ratio above which adaptive Devex crossover locks exact DSE instead
    /// of switching to Devex on wide matrices.
    pub wide_aspect_ratio: u32,
    /// Damping factor applied to the Cauchy-Schwarz column-norm lower bound (`cs_bound_scale /
    /// ||a_v||_2^2`, capped at `1.0`) so floating-point rounding near exact norms does not perturb
    /// carried DSE updates.
    pub cs_bound_scale: f64,
}

// How the pivot row's α_rq and the column solve's α_q[r] agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Agreement {
    Agree,
    // Accepted, but the factor has started to drift: refactorise right after.
    Drifting,
    Reject,
}

/// Parameters governing bounded power-of-two Ruiz equilibration passes.
#[non_exhaustive]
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
    /// Bit margin subtracted from finite column bound magnitude when setting column exponent floor.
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

pub(crate) const PRIMAL_FEASIBILITY: f64 = 1e-7;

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

pub(crate) const PIVOT_TOLERANCE_GROWTH: f64 = 10.0;

pub(crate) const ZERO: f64 = 1e-14;

pub(crate) const LU_THRESHOLDS: [f64; 3] = [0.1, 0.5, 0.9];

pub(crate) const LU_PIVOT_ABSOLUTE: f64 = 1e-10;

pub(crate) const MARKOWITZ_SEARCH: u32 = 4;

// Dense trailing-block local active submatrix switch thresholds for LU factorization.
pub(crate) const DENSE_BUMP_MAX_ROWS: u32 = 256;

pub(crate) const DENSE_BUMP_TILE_CAP: u32 = 16;

pub(crate) const DENSE_BUMP_DENSITY_NUMERATOR: u32 = 3;

pub(crate) const DENSE_BUMP_DENSITY_DENOMINATOR: u32 = 4;

// Rows of at least this many entries are priced through their nonbasic entries alone.
pub(crate) const PRICE_DENSE_ROW: usize = 32;

pub(crate) const PIVOT_MISMATCH_REFACTOR: f64 = 1e-9;

pub(crate) const PIVOT_MISMATCH_REJECT: f64 = 1e-7;

pub(crate) const FT_DIAGONAL_MIN: f64 = 1e-9;

pub(crate) const RESIDUAL: f64 = 1e-9;

pub(crate) const SOLVE_ERROR: f64 = 1e-8;

// The solve-error test solves for the sum of at most this many basic columns.
pub(crate) const SOLVE_ERROR_COLUMNS: u32 = 50;

// Incremental updates an iterate checked from scratch is trusted across before an acceptance
// checks it again.
pub(crate) const DRIFT_LIMIT: u32 = 64;

pub(crate) const DSE_WEIGHT_FLOOR: f64 = 1e-4;

// 2^1000: a steepest-edge or Devex weight above it is counted and clamped to it.
pub(crate) const WEIGHT_CEILING: f64 = f64::from_bits(0x7E70_0000_0000_0000);

// A refreshed leaving row whose carried weight was at most WEIGHT_LOW times its exact one looked
// better than it is; one at least WEIGHT_HIGH times it was hidden. Both sit at the edges of the
// error histogram's buckets [1/2, 1) and [16, 32) that the measured errors crowd into.
pub(crate) const WEIGHT_LOW: f64 = 0.5;

pub(crate) const WEIGHT_HIGH: f64 = 17.0;

// Severe underestimation ratio (`carried < WEIGHT_REPICK_RATIO * exact`) under steepest edge that
// triggers re-selecting the leaving row after refreshing `w_r`, capped at `DSE_MAX_REPICKS`
// repicks per pivot.
pub(crate) const WEIGHT_REPICK_RATIO: f64 = 0.25;

pub(crate) const DSE_MAX_REPICKS: u32 = 2;

// Factor discrepancy between a Devex weight and its framework value that starts a new framework.
pub(crate) const DEVEX_RESET: f64 = 16.0;

// Structural-to-row aspect ratio above which wide matrices stay in exact DSE instead of
// switching to Devex.
pub(crate) const WIDE_ASPECT_RATIO: u32 = 4;

// Damping factor on the algebraic Cauchy-Schwarz lower bound (`0.5 / ||a_v||_2^2`, capped at 1.0)
// so exact weights near the boundary are not perturbed by floating-point rounding.
pub(crate) const CS_BOUND_SCALE: f64 = 0.5;

// Work budget (in total L + U factor nonzeros) below which a fresh or unweighed basis load computes
// exact initial steepest-edge weights immediately instead of deferring to drift-driven recompute.
pub(crate) const REWEIGH_FACTOR_NNZ_BUDGET: usize = 16_384;

// Solve-error rate hysteresis: escalate the solve-baseline LU threshold after at least
// `SOLVE_ERROR_MIN_COUNT` solve errors occurring at rate >= `SOLVE_ERROR_RATE_NUM / SOLVE_ERROR_RATE_DEN`
// per factorization.
pub(crate) const SOLVE_ERROR_MIN_COUNT: u32 = 3;

pub(crate) const SOLVE_ERROR_RATE_NUM: u64 = 1;

pub(crate) const SOLVE_ERROR_RATE_DEN: u64 = 16;

// With the sample on, every SAMPLE_INTERVAL pivots (every pivot with Sampling::EveryPivot) the
// exact weights of SAMPLE_POSITIONS positions chosen by SplitMix64 of SAMPLE_SEED, the pivot
// count and the draw are measured. The positions depend on the pivot count alone, so a chunked
// solve samples as one call does.
pub(crate) const SAMPLE_INTERVAL: u64 = 64;

pub(crate) const SAMPLE_POSITIONS: u64 = 4;

pub(crate) const SAMPLE_SEED: u64 = 0x5A3D_1E00_7C0F_FEE5;

// A pivot counts as degenerate when its dual objective gain is at most DEGENERATE_GAIN times
// 1 + |the working objective|: Harris steps are tiny but positive, so a zero test misses them.
pub(crate) const DEGENERATE_GAIN: f64 = 1e-9;

pub(crate) const PERTURBATION_BASE: f64 = 5e-7;

pub(crate) const PERTURBATION_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

pub(crate) const UPDATE_LIMIT: u32 = 100;

pub(crate) const UPDATE_LIMIT_MIN: u32 = 10;

// Under the amortised trigger a basis of m rows allows m / UPDATE_LIMIT_ROWS updates,
// no fewer than UPDATE_LIMIT and no more than UPDATE_LIMIT_MAX: the update count the halving
// ladder starts from after a singular refactorisation.
pub(crate) const UPDATE_LIMIT_ROWS: u32 = 24;

pub(crate) const UPDATE_LIMIT_MAX: u32 = 400;

// What the amortised trigger counts a factorisation as, in multiples of what it built and its
// pivot searches read: the rebuild after it recomputes the iterate and checks it, and the factor's
// growth overstates what a hypersparse solve reads.
pub(crate) const AMORTISED_COST: u64 = 8;

// How many recent bases the cycle guard remembers.
pub(crate) const CYCLE_WINDOW: usize = 64;

pub(crate) const FILL_GROWTH: f64 = 2.0;

// Below this density of ρ_r the pivot row is priced through ρ_r's rows, above it through the
// nonbasic columns.
pub(crate) const PRICE_ROW_DENSITY: f64 = 0.10;

// Breakpoint passes the ratio test makes before it sorts the candidates left instead.
pub(crate) const BFRT_PASSES_BEFORE_SORT: u32 = 8;

// That recomputation is charged one pivot per this many BTRANs.
pub(crate) const DSE_RECOMPUTE_CHARGE: u32 = 64;

// A batch of appended rows is charged one pivot per this many of its entries, beyond its
// refactorisation and its new positions' weights.
pub(crate) const APPEND_ENTRY_CHARGE: u32 = 1_024;

pub(crate) const STALL_PIVOTS: u32 = 50;

// A solve from a verified optimum starts unperturbed; this many degenerate pivots in a row, dual
// steps of length zero, apply the perturbation.
pub(crate) const DEFERRED_STALL_PIVOTS: u32 = 3;

pub(crate) const CLEANUP_ROUNDS: u32 = 3;

pub(crate) const OBJECTIVE_SCALE_EXPONENT: i32 = 10;

// A structural whose box reaches beyond 2^COLUMN_SCALE_WIDE is scaled until its largest bound
// is below 2^COLUMN_SCALE_BITS, by at most 2^COLUMN_SCALE_LIMIT, which keeps row exponents, and
// with them the exact bound's shifts, inside its integer range.
pub(crate) const COLUMN_SCALE_WIDE: i32 = 10;

pub(crate) const COLUMN_SCALE_BITS: i32 = 4;

pub(crate) const COLUMN_SCALE_LIMIT: i32 = 32;

// A structural whose box reaches 2^CHECKED_BOX_EXPONENT gets a column scale above
// 2^STRICT_COLUMN_LIMIT, and the loose primal tolerance the iterations apply to it and to the
// rows it is in grows with that scale: at 2^32 to hundreds of units, enough to call an infeasible
// LP optimal or to place a vertex outside a row. On such an LP every optimum's vertex is checked
// exactly before it is reported, and one that fails sends the solve back to pivoting under the
// strict tolerance once before it is numerical trouble; a solve whose vertices pass keeps its
// path.
pub(crate) const CHECKED_BOX_EXPONENT: u32 = 14;

// A structural whose box reaches 2^WIDE_BOX_EXPONENT makes the LP wide, and the column scales
// stop at 2^WIDE_COLUMN_SCALE_LIMIT: at 2^32 the solve of such an LP ends in pivot instability
// or a residual it cannot repair.
pub(crate) const WIDE_BOX_EXPONENT: u32 = 46;

pub(crate) const WIDE_COLUMN_SCALE_LIMIT: i32 = 16;

// Under the strict tolerance a column's scale loosens a variable's primal tolerance by at most
// 2^STRICT_COLUMN_LIMIT, and the tolerance is 2^STRICT_SHIFT below the loose one at that scale.
pub(crate) const STRICT_COLUMN_LIMIT: i32 = 10;

pub(crate) const STRICT_SHIFT: i32 = 3;

// The exact vertex check allows 2^VERTEX_EXPONENT at the same capped scale, in model units.
pub(crate) const VERTEX_EXPONENT: i32 = -24;

pub(crate) const CUTOFF_CHECK_INTERVAL: u32 = 10;

// The pivots a solve may spend at lowered objective exponents, together: RETRY_FLOOR plus one in
// RETRY_SHARE of the pivots it made before the first. Every recovery measured on the netlib,
// MIPLIB relaxation and lowered files fits, the largest 108 pivots after 260.
pub(crate) const RETRY_FLOOR: u64 = 512;

pub(crate) const RETRY_SHARE: u64 = 8;

pub(crate) const SAFE_SHIFT: i32 = 52;

pub(crate) const SAFE_MULTIPLIER_LIMIT: f64 = 1024.0;

// Bounded Ruiz equilibration pass bounds and exact-shift safety margins.
pub(crate) const EQUILIBRATION_MIN_PASSES: usize = 4;

pub(crate) const EQUILIBRATION_MAX_PASSES: usize = 8;

pub(crate) const EQUILIBRATION_SPREAD_THRESHOLD: i32 = 4;

pub(crate) const EQUILIBRATION_TARGET_SPREAD: i32 = 4;

pub(crate) const EQUILIBRATION_MAX_ROW_LEAST_SPAN: i32 = 72;

pub(crate) const EQUILIBRATION_BOX_SLACK_BITS: i32 = 20;

pub(crate) const EQUILIBRATION_WIDE_BOX_MARGIN: i32 = 12;

// A refactorisation is charged ⌈m / REFACTOR_PIVOT_CHARGE⌉ pivots.
pub(crate) const REFACTOR_PIVOT_CHARGE: u32 = 64;
