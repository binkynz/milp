//! Numerical tolerances and thresholds governing dual simplex pivoting and acceptance.
//!
//! Three-way verdict (agree, drifting, reject); mismatches drive the LU-threshold and pivot-tolerance ladder with its own budget.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

/// Grouped numerical tolerances in scaled space used to steer dual simplex solves.
///
/// [`Tolerances::default`] provides the standard measured defaults. Tolerances steer floating-point
/// decisions only; exact safe dual bounds and Farkas certificates are always verified in exact
/// arithmetic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerances {
    /// Primal and dual feasibility tolerances.
    pub feasibility: Feasibility,
    /// Pivot-element magnitude schedule, growth factor, and mismatch thresholds.
    pub pivoting: Pivoting,
    /// Residual, solve-error, drift, and cleanup acceptance limits.
    pub acceptance: Acceptance,
    /// Steepest-edge, CHUZR heap, and adaptive Devex pricing thresholds.
    pub pricing: Pricing,
    /// Cost-perturbation spread, seed, and stall thresholds.
    pub perturbation: Perturbation,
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
            },
            acceptance: Acceptance {
                residual: RESIDUAL,
                solve_error: SOLVE_ERROR,
                drift: DRIFT_LIMIT,
                cleanup_rounds: CLEANUP_ROUNDS,
            },
            pricing: Pricing {
                dse_weight_floor: DSE_WEIGHT_FLOOR,
                dse_recompute_rows: DSE_RECOMPUTE_ROWS,
                heap_rows: CHUZR_HEAP_ROWS,
                weight_low: WEIGHT_LOW,
                weight_high: WEIGHT_HIGH,
                devex_window: DEVEX_WINDOW,
                devex_windows: DEVEX_WINDOWS,
                devex_above: DEVEX_ABOVE,
                devex_below: DEVEX_BELOW,
                devex_reset: DEVEX_RESET,
                devex_row_above: DEVEX_ROW_ABOVE,
                devex_row_floor: DEVEX_ROW_FLOOR,
                devex_row_rows: DEVEX_ROW_ROWS,
                devex_stall: DEVEX_STALL,
                devex_stall_pivots: DEVEX_STALL_PIVOTS,
                devex_stall_multiple: DEVEX_STALL_MULTIPLE,
            },
            perturbation: Perturbation {
                base: PERTURBATION_BASE,
                seed: PERTURBATION_SEED,
                stall_pivots: STALL_PIVOTS,
                deferred_stall_pivots: DEFERRED_STALL_PIVOTS,
            },
        }
    }
}

/// Thresholds a factored basis must satisfy before its iterate is trusted, how many
/// incremental updates a verified iterate is carried across, and how many cleanup rounds are
/// allowed after restoring true costs.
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feasibility {
    /// Maximum allowed primal violation outside a variable's scaled box.
    pub primal: f64,
    /// Maximum allowed wrong-signed reduced cost for a nonbasic variable in scaled space.
    pub dual: f64,
}

/// Configuration for anti-degeneracy cost perturbation.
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pivoting {
    /// Minimum pivot-element magnitude schedule indexed by eta update count.
    pub schedule: Schedule,
    /// Factor by which the pivot tolerance grows after numerical distrust.
    pub growth: f64,
    /// Agreement thresholds comparing row-priced and column-solved pivot elements.
    pub mismatch: Mismatch,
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

/// Thresholds steering dual steepest-edge weights, CHUZR ranking, and adaptive Devex
/// switching.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pricing {
    /// Minimum allowed steepest-edge or Devex pricing weight after clamping.
    pub dse_weight_floor: f64,
    /// Maximum row count for computing exact steepest-edge weights on load when none are
    /// carried; larger bases initialize weights to `1.0`.
    pub dse_recompute_rows: u32,
    /// Minimum row count at which gauged CHUZR may rank infeasible rows in a heap.
    pub heap_rows: u32,
    /// Lower ratio threshold (`w_r / ||rho_r||^2`) for diagnosing underestimated leaving
    /// weights.
    pub weight_low: f64,
    /// Upper ratio threshold (`w_r / ||rho_r||^2`) for diagnosing overestimated leaving
    /// weights.
    pub weight_high: f64,
    /// Pivot window size used by the adaptive Devex work account.
    pub devex_window: u32,
    /// Number of consecutive qualifying windows needed to switch pricing mode.
    pub devex_windows: u32,
    /// Percentage threshold of DSE update work over other pivot work that triggers switching
    /// to Devex.
    pub devex_above: u32,
    /// Percentage threshold below which the work account switches back to steepest edge.
    pub devex_below: u32,
    /// Factor discrepancy between a Devex weight and its framework value that triggers a
    /// framework reset.
    pub devex_reset: f64,
    /// Minimum pivot-row share (in percent of `tau` + `alpha_q` nonzeros) for dense-row
    /// Devex switching under `Devex::Rows`.
    pub devex_row_above: u32,
    /// Minimum absolute pivot-row nonzero floor for dense-row Devex switching.
    pub devex_row_floor: u32,
    /// Minimum pivot-row nonzero share (in percent of basis rows) for dense-row Devex
    /// switching.
    pub devex_row_rows: u32,
    /// Relative dual-objective progress threshold below which Devex pivots count as stalled.
    pub devex_stall: f64,
    /// Minimum Devex pivots before the stall guard may recall steepest edge.
    pub devex_stall_pivots: u32,
    /// Multiple of total steepest-edge pivots required before the stall guard recalls
    /// steepest edge.
    pub devex_stall_multiple: u32,
}

// How the pivot row's α_rq and the column solve's α_q[r] agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Agreement {
    Agree,
    // Accepted, but the factor has started to drift: refactorise right after.
    Drifting,
    Reject,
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

// Dense trailing-block switch thresholds for LU factorization.
pub(crate) const DENSE_BUMP_MAX_ROWS: u32 = 128;

pub(crate) const DENSE_BUMP_MIN_ROWS: u32 = 16;

// Rows of at least this many entries are priced through their nonbasic entries alone.
pub(crate) const PRICE_DENSE_ROW: usize = 32;

// A walk through L reads in links at most 1/L_WALK_SHARE of what sweeping L reads before it
// sweeps the rest instead.
pub(crate) const L_WALK_SHARE: u64 = 8;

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

// The Devex work account's window in pivots, the windows in a row a switch needs, the shares
// of the rest of the pivot's results in percent above which it switches to Devex weights and
// below which it switches back, and the factor between a Devex weight and its framework's value
// that starts a new framework.
pub(crate) const DEVEX_WINDOW: u32 = 32;

pub(crate) const DEVEX_WINDOWS: u32 = 3;

pub(crate) const DEVEX_ABOVE: u32 = 100;

pub(crate) const DEVEX_BELOW: u32 = 50;

// Minimum average (τ + α_q) density and minimum average τ density (both in percent of basis
// rows) over a window required before adaptive Devex switches away from steepest edge, keeping
// hypersparse and network models in exact steepest edge where τ is cheap.
pub(crate) const DEVEX_EDGE_DENSITY: u32 = 10;

pub(crate) const DEVEX_MIN_ROW_NNZ: u64 = 20;

pub(crate) const DEVEX_MIN_COL_NNZ: u64 = 10;

// Initial and maximum DSE cooldown pivot windows after a Devex stall recall.
pub(crate) const DEVEX_COOLDOWN_PIVOTS: u32 = 512;

pub(crate) const DEVEX_COOLDOWN_MAX: u32 = 8_192;

pub(crate) const DEVEX_RESET: f64 = 16.0;

// Under `Devex::Rows`, the pivot row's share of τ's and α_q's nonzeros in percent, and the
// nonzeros a pivot it needs at least, absolutely and in percent of the basis's rows, from which a
// window counts as dense. The floor keeps the switch to LPs with thousands of columns; the share
// of the rows keeps it from long rows of tall LPs, where Devex weights took more pivots.
pub(crate) const DEVEX_ROW_ABOVE: u32 = 400;

pub(crate) const DEVEX_ROW_FLOOR: u32 = 4096;

pub(crate) const DEVEX_ROW_ROWS: u32 = 200;

// The rise of the summed dual objective gains, relative to 1 + the sum's size, below which
// Devex pivots count as stalled, and the stall, at least DEVEX_STALL_PIVOTS and
// DEVEX_STALL_MULTIPLE times every steepest-edge pivot the engine has made, that recalls
// steepest edge.
pub(crate) const DEVEX_STALL: f64 = 1e-3;

pub(crate) const DEVEX_STALL_PIVOTS: u32 = 256;

pub(crate) const DEVEX_STALL_MULTIPLE: u32 = 2;

// Upper cap on the stall-recall limit as a multiple of `devex_stall_pivots`, preventing unbounded
// patience after long steepest-edge phases.
pub(crate) const DEVEX_STALL_CAP_MULTIPLE: u64 = 4;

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

// Below REACH_DENSITY on very large bases a solve finds the pattern of its result first and
// works on that alone; below SPARSE_DENSITY it walks or sweeps every pivot while tracking the
// result's pattern.
pub(crate) const REACH_DENSITY: f64 = 0.04;

pub(crate) const SPARSE_DENSITY: f64 = 0.50;

// Below this density of ρ_r the pivot row is priced through ρ_r's rows, above it through the
// nonbasic columns.
pub(crate) const PRICE_ROW_DENSITY: f64 = 0.10;

// Breakpoint passes the ratio test makes before it sorts the candidates left instead.
pub(crate) const BFRT_PASSES_BEFORE_SORT: u32 = 8;

// Below this many rows a snapshot without weights has them recomputed exactly on load.
pub(crate) const DSE_RECOMPUTE_ROWS: u32 = 2_000;

// From this many rows on CHUZR may keep its rows in a heap: on a smaller basis a pivot's α_q
// covers so much of the list that keying again the rows it touches costs more than scanning the
// list, and the time spent ranking before the gauge gives up is not paid back.
pub(crate) const CHUZR_HEAP_ROWS: u32 = 5_000;

// The work a heap of CHUZR's rows does in the units `touched.chuzr` counts: about this much to
// key one row again (its evaluation and the levels it moves), and this much to read one choice
// off its top.
pub(crate) const CHUZR_KEY_WORK: u64 = 3;

pub(crate) const CHUZR_TOP_WORK: u64 = 4;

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

// A refactorisation is charged ⌈m / REFACTOR_PIVOT_CHARGE⌉ pivots.
pub(crate) const REFACTOR_PIVOT_CHARGE: u32 = 64;
