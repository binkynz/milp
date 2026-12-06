//! Deterministic work counters, refactorization tallies, diagnostics, and histograms.
//!
//! Count deterministic solver events, passes, solve-purpose splits, histograms and exponent buckets without reading a clock.

use std::fmt;

use crate::bound::{effort, evaluation, shift};
use crate::counter;
use crate::factor::{policy, route};

/// Deterministic work and event counters accumulated by an [`crate::engine::Engine`].
///
/// Every counter saturates on overflow and is independent of wall-clock time. Read via
/// [`crate::engine::Engine::counters`].
#[must_use]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Total calls to [`crate::engine::Engine::solve`] (including auxiliary LP solves absorbed
    /// from [`crate::engine::Engine::root_bound`]).
    pub solves: u64,
    /// Total dual simplex basis exchanges completed.
    pub pivots: u64,
    /// Candidate pivots rejected for numerical mismatch or instability.
    pub rejected_pivots: u64,
    /// Bound flips performed during bound-flipping ratio tests.
    pub flips: u64,
    /// Working-cost shifts applied to zero small wrong-signed reduced costs after Harris dual
    /// steps.
    pub shifts: u64,
    /// Deferred cost perturbations activated after a warm solve stalled.
    pub deferred_perturbations: u64,
    /// Cost perturbation spread raises triggered after stalling.
    pub perturbation_raises: u64,
    /// Post-perturbation cleanup rounds executed after restoring true costs.
    pub cleanup_rounds: u64,
    /// Optima accepted directly on the incrementally carried iterate without recomputing from
    /// scratch.
    pub carried_acceptances: u64,
    /// Dual infeasibility rays detected during dual simplex.
    pub rays: u64,
    /// Exact Farkas infeasibility certificates verified.
    pub certificates: u64,
    /// Dual rays that failed exact Farkas certificate verification.
    pub certificate_failures: u64,
    /// Exact cutoff bound evaluations triggered during solves.
    pub cutoff_checks: u64,
    /// Basis-cycle detections caught by the cycle guard.
    pub cycles: u64,
    /// Exact safe-bound and Farkas certificate evaluations that overflowed 384-bit arithmetic.
    pub safe_bound_overflows: u64,
    /// Exact safe-bound evaluations that remained `-∞` because a reduced cost picked a steering
    /// side and no valid correction held.
    pub unbounded_bounds: u64,
    /// Breakdown of basis refactorizations by triggering cause.
    pub rebuilds: Rebuilds,
    /// Deterministic entry and operation work counts across linear algebra, passes, and exact
    /// proofs.
    pub touched: Touched,
}

/// Breakdown of basis refactorizations by cause.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rebuilds {
    /// Total basis refactorizations performed.
    pub refactors: u64,
    /// Refactorizations triggered to verify a candidate optimum.
    pub acceptance_refactors: u64,
    /// Routine refactorizations triggered by reaching the Forrest–Tomlin update limit.
    pub update_limit: u64,
    /// Routine refactorizations triggered by eta fill growth.
    pub fill_growth: u64,
    /// Routine refactorizations triggered by the amortized work-per-update rule.
    pub amortised: u64,
    /// Refactorizations triggered by a drifting pivot-element mismatch.
    pub pivot_mismatch: u64,
    /// Refactorizations triggered by a small Forrest–Tomlin diagonal.
    pub small_diagonal: u64,
    /// Refactorizations triggered by loading a basis snapshot.
    pub load: u64,
    /// Refactorizations triggered by appending cut rows.
    pub cut: u64,
    /// Refactorizations triggered when a singular basis backtracks to the last cleanly factorized
    /// fallback basis.
    pub backtrack: u64,
    /// Singular basis factorizations repaired by replacing dependent columns with logicals.
    pub repaired: u64,
    /// Refactorizations triggered by solve-error or dual-infeasibility verification.
    pub solve_error: u64,
    /// Refactorizations triggered by a hidden dual slope during ratio testing.
    pub hidden_slope: u64,
    /// Verification rebuilds requested at a candidate optimum.
    pub possibly_optimal: u64,
    /// Verification rebuilds requested at a candidate dual ray.
    pub possibly_infeasible: u64,
}

impl Counters {
    pub(crate) fn solved(&mut self) {
        self.solves = self.solves.saturating_add(1);
    }

    pub(crate) fn pivoted(&mut self) {
        self.pivots = self.pivots.saturating_add(1);
    }

    pub(crate) fn rejected(&mut self) {
        self.rejected_pivots = self.rejected_pivots.saturating_add(1);
    }

    pub(crate) fn flipped(&mut self, flips: u32) {
        self.flips = self.flips.saturating_add(u64::from(flips));
    }

    pub(crate) fn shifted(&mut self) {
        self.shifts = self.shifts.saturating_add(1);
    }

    pub(crate) fn passed(&mut self, pass: Pass) {
        self.touched.recomputed = self.touched.recomputed.saturating_add(pass.count());
    }

    // A pass over the working objective, counted in the from-scratch passes and on its own.
    pub(crate) fn passed_objective(&mut self, pass: Pass) {
        self.passed(pass);
        self.touched.objective = self.touched.objective.saturating_add(pass.count());
    }

    // An exact bound's pass, counted in the from-scratch passes and on its own.
    pub(crate) fn passed_bound(&mut self, pass: Pass) {
        self.passed(pass);
        self.touched.bound = self.touched.bound.saturating_add(pass.count());
    }

    pub(crate) fn deferred_perturbation(&mut self) {
        self.deferred_perturbations = self.deferred_perturbations.saturating_add(1);
    }

    pub(crate) fn raised_perturbation(&mut self) {
        self.perturbation_raises = self.perturbation_raises.saturating_add(1);
    }

    pub(crate) fn cleaned_up(&mut self) {
        self.cleanup_rounds = self.cleanup_rounds.saturating_add(1);
    }

    pub(crate) fn carried(&mut self) {
        self.carried_acceptances = self.carried_acceptances.saturating_add(1);
    }

    pub(crate) fn found_ray(&mut self) {
        self.rays = self.rays.saturating_add(1);
    }

    pub(crate) fn certified(&mut self) {
        self.certificates = self.certificates.saturating_add(1);
    }

    pub(crate) fn uncertified(&mut self) {
        self.certificate_failures = self.certificate_failures.saturating_add(1);
    }

    pub(crate) fn checked_cutoff(&mut self) {
        self.cutoff_checks = self.cutoff_checks.saturating_add(1);
    }

    pub(crate) fn cycled(&mut self) {
        self.cycles = self.cycles.saturating_add(1);
    }

    pub(crate) fn overflowed(&mut self) {
        self.safe_bound_overflows = self.safe_bound_overflows.saturating_add(1);
    }

    // What an exact bound's correction did, held or refused: its passes recomputing reduced
    // costs as the bound's, its bookkeeping among the from-scratch passes, its exact work by kind
    // and width apart.
    pub(crate) fn corrected(&mut self, effort: effort::Effort) {
        self.passed_bound(effort.pass());
        self.passed(effort.scan());
        let (kernel, fraction, integer) = effort.narrow();
        let (wide_kernel, wide_fraction, wide_integer) = effort.wide();
        let touched = &mut self.touched;
        touched.corrected_kernel = touched.corrected_kernel.saturating_add(kernel);
        touched.corrected_fraction = touched.corrected_fraction.saturating_add(fraction);
        touched.corrected_integer = touched.corrected_integer.saturating_add(integer);
        touched.widened_kernel = touched.widened_kernel.saturating_add(wide_kernel);
        touched.widened_fraction = touched.widened_fraction.saturating_add(wide_fraction);
        touched.widened_integer = touched.widened_integer.saturating_add(wide_integer);
    }

    // What a root request's shift did: the interior point's check, the projections and the shift,
    // each stage's passes as the bound's, its bookkeeping among the from-scratch passes and its
    // exact operations, every kind and width together, in a count of its own.
    pub(crate) fn rooted(&mut self, [verified, projected, shifted]: [effort::Effort; 3]) {
        for stage in [verified, projected, shifted] {
            self.passed_bound(stage.pass());
            self.passed(stage.scan());
        }
        let touched = &mut self.touched;
        touched.verified = touched.verified.saturating_add(verified.operations());
        touched.projected = touched.projected.saturating_add(projected.operations());
        touched.shifted = touched.shifted.saturating_add(shifted.operations());
    }

    // Another engine's counts added to these, as if its work were this engine's own.
    pub(crate) fn absorb(&mut self, other: Counters) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut self.solves, other.solves);
        add(&mut self.pivots, other.pivots);
        add(&mut self.rejected_pivots, other.rejected_pivots);
        add(&mut self.flips, other.flips);
        add(&mut self.shifts, other.shifts);
        add(
            &mut self.deferred_perturbations,
            other.deferred_perturbations,
        );
        add(&mut self.perturbation_raises, other.perturbation_raises);
        add(&mut self.cleanup_rounds, other.cleanup_rounds);
        add(&mut self.carried_acceptances, other.carried_acceptances);
        add(&mut self.rays, other.rays);
        add(&mut self.certificates, other.certificates);
        add(&mut self.certificate_failures, other.certificate_failures);
        add(&mut self.cutoff_checks, other.cutoff_checks);
        add(&mut self.cycles, other.cycles);
        add(&mut self.safe_bound_overflows, other.safe_bound_overflows);
        add(&mut self.unbounded_bounds, other.unbounded_bounds);
        self.rebuilds.absorb(other.rebuilds);
        self.touched.absorb(other.touched);
    }

    // An exact bound's evaluation: an overflow or a steering side is counted, a value is not,
    // corrected or not; a correction refused leaves the steering side's −∞ and counts as one.
    pub(crate) fn read(&mut self, reading: evaluation::Reading) {
        match reading {
            evaluation::Reading::Value(_) | evaluation::Reading::Corrected(_) => {}
            evaluation::Reading::Overflow => self.overflowed(),
            evaluation::Reading::Unbounded | evaluation::Reading::Refused => {
                self.unbounded_bounds = self.unbounded_bounds.saturating_add(1);
            }
        }
    }
}

impl Rebuilds {
    pub(crate) fn rebuilt(&mut self, reason: policy::Reason) {
        let counter = match reason {
            policy::Reason::PossiblyOptimal => &mut self.possibly_optimal,
            policy::Reason::PossiblyInfeasible => &mut self.possibly_infeasible,
            _ => return,
        };

        *counter = counter.saturating_add(1);
    }

    pub(crate) fn refactored(&mut self, reason: Option<policy::Reason>) {
        self.refactors = self.refactors.saturating_add(1);

        let counter = match reason {
            Some(policy::Reason::UpdateLimit) => &mut self.update_limit,
            Some(policy::Reason::FillGrowth) => &mut self.fill_growth,
            Some(policy::Reason::Amortised) => &mut self.amortised,
            Some(policy::Reason::PivotMismatch) => &mut self.pivot_mismatch,
            Some(policy::Reason::SmallDiagonal) => &mut self.small_diagonal,
            Some(policy::Reason::Load) => &mut self.load,
            Some(policy::Reason::Cut) => &mut self.cut,
            Some(policy::Reason::Backtrack) => &mut self.backtrack,
            Some(policy::Reason::SolveError | policy::Reason::PossiblyInfeasible) => {
                &mut self.solve_error
            }
            Some(policy::Reason::HiddenSlope) => &mut self.hidden_slope,
            Some(policy::Reason::PossiblyOptimal) => &mut self.acceptance_refactors,
            None => return,
        };

        *counter = counter.saturating_add(1);
    }

    pub(crate) fn repaired(&mut self) {
        self.repaired = self.repaired.saturating_add(1);
    }

    fn absorb(&mut self, other: Rebuilds) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut self.refactors, other.refactors);
        add(&mut self.acceptance_refactors, other.acceptance_refactors);
        add(&mut self.update_limit, other.update_limit);
        add(&mut self.fill_growth, other.fill_growth);
        add(&mut self.amortised, other.amortised);
        add(&mut self.pivot_mismatch, other.pivot_mismatch);
        add(&mut self.small_diagonal, other.small_diagonal);
        add(&mut self.load, other.load);
        add(&mut self.cut, other.cut);
        add(&mut self.backtrack, other.backtrack);
        add(&mut self.repaired, other.repaired);
        add(&mut self.solve_error, other.solve_error);
        add(&mut self.hidden_slope, other.hidden_slope);
        add(&mut self.possibly_optimal, other.possibly_optimal);
        add(&mut self.possibly_infeasible, other.possibly_infeasible);
    }
}

/// BTRAN touched-entry counts split by solve purpose; parts sum to
/// [`Touched::btran`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Btran {
    /// Leaving-row solves (`B^{-T} e_r`) and exact steepest-edge reweighing solves.
    pub unit: u64,
    /// Rows computed through [`crate::tableau::Tableau`].
    pub tableau: u64,
    /// From-scratch dual vector `y` computations.
    pub dual: u64,
}

impl Btran {
    fn absorb(&mut self, other: Btran) {
        self.unit = self.unit.saturating_add(other.unit);
        self.tableau = self.tableau.saturating_add(other.tableau);
        self.dual = self.dual.saturating_add(other.dual);
    }
}

/// FTRAN touched-entry counts split by solve purpose; parts sum to
/// [`Touched::ftran`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ftran {
    /// Entering-column solves (`B^{-1} a_q`).
    pub entering: u64,
    /// Steepest-edge update solves (`B^{-1} rho_r`).
    pub edge: u64,
    /// Updates for bound flips and moved nonbasic bounds between solves.
    pub moved: u64,
    /// From-scratch primal vector `x_B` computations and solve-error checks.
    pub primal: u64,
}

impl Ftran {
    fn absorb(&mut self, other: Ftran) {
        self.entering = self.entering.saturating_add(other.entering);
        self.edge = self.edge.saturating_add(other.edge);
        self.moved = self.moved.saturating_add(other.moved);
        self.primal = self.primal.saturating_add(other.primal);
    }
}

/// Splits of [`Touched::ftran`] and [`Touched::btran`] by solve purpose.
///
/// Each component is already included in its parent total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Purposes {
    /// Breakdown of FTRAN solves by purpose.
    pub ftran: Ftran,
    /// Breakdown of BTRAN solves by purpose.
    pub btran: Btran,
}

impl Purposes {
    pub(crate) fn absorb(&mut self, other: Purposes) {
        self.ftran.absorb(other.ftran);
        self.btran.absorb(other.btran);
    }

    // A solve's work under the part its purpose names. A sampled measurement is no part of any
    // total and is never charged here.
    pub(crate) fn charge(&mut self, purpose: route::Purpose, work: u64) {
        let part = match purpose {
            route::Purpose::Entering => &mut self.ftran.entering,
            route::Purpose::Edge => &mut self.ftran.edge,
            route::Purpose::Moved => &mut self.ftran.moved,
            route::Purpose::Primal => &mut self.ftran.primal,
            route::Purpose::Unit => &mut self.btran.unit,
            route::Purpose::Tableau => &mut self.btran.tableau,
            route::Purpose::Dual => &mut self.btran.dual,
            route::Purpose::Sample => return,
        };
        *part = part.saturating_add(work);
    }
}

/// Counts of integer exponents in buckets `0..64` (values below `0` clamp to `0`, above `63`
/// to `63`).
///
/// Pure measurement; no solver decision reads these counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exponents {
    /// Per-exponent observation counts indexed by clamped exponent.
    pub counts: [u64; Exponents::BUCKETS],
}

impl Exponents {
    /// Number of exponent buckets (`0..=63`).
    pub const BUCKETS: usize = 64;

    pub(crate) fn record(&mut self, exponent: i32) {
        let last = i32::try_from(Exponents::BUCKETS - 1).unwrap_or(0);
        let bucket = usize::try_from(exponent.clamp(0, last)).unwrap_or(0);
        if let Some(count) = self.counts.get_mut(bucket) {
            *count = count.saturating_add(1);
        }
    }

    /// Adds `other`'s bucket counts into `self` using saturating arithmetic.
    pub fn absorb(&mut self, other: &Exponents) {
        for (count, added) in self.counts.iter_mut().zip(other.counts) {
            *count = count.saturating_add(added);
        }
    }

    /// Returns the saturating sum of observations across all buckets.
    pub fn total(&self) -> u64 {
        self.counts
            .iter()
            .fold(0_u64, |total, &count| total.saturating_add(count))
    }
}

impl Default for Exponents {
    fn default() -> Exponents {
        Exponents {
            counts: [0; Exponents::BUCKETS],
        }
    }
}

/// Counts of floating-point magnitudes grouped by binary exponent.
///
/// Bucket `k` holds magnitudes in `[2^(k - OFFSET), 2^(k - OFFSET + 1))`. Bucket `0` also
/// includes zero and smaller magnitudes; the last bucket includes larger finite values as well
/// as infinities and `NaN`. Pure measurement; no solver decision reads these counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Histogram {
    /// Observation count for each binary-exponent bucket.
    pub buckets: [u64; Histogram::BUCKETS],
}

impl Histogram {
    /// Total number of buckets in a [`Histogram`].
    pub const BUCKETS: usize = 64;
    /// Exponent bias such that bucket `0` starts at `2^-OFFSET`.
    pub const OFFSET: i32 = 32;

    pub(crate) fn record(&mut self, value: f64) {
        let bucket = Histogram::bucket(value);
        if let Some(count) = self.buckets.get_mut(bucket) {
            *count = count.saturating_add(1);
        }
    }

    /// Adds `other`'s bucket counts into `self` using saturating arithmetic.
    pub fn absorb(&mut self, other: &Histogram) {
        for (count, added) in self.buckets.iter_mut().zip(other.buckets) {
            *count = count.saturating_add(added);
        }
    }

    /// Returns the saturating sum of observations across all buckets.
    pub fn total(&self) -> u64 {
        self.buckets
            .iter()
            .fold(0_u64, |total, &count| total.saturating_add(count))
    }

    /// Maps a floating-point `value` to its bucket index in `0..BUCKETS` directly from its
    /// IEEE 754 exponent bits.
    pub fn bucket(value: f64) -> usize {
        let last = Histogram::BUCKETS - 1;
        if !value.is_finite() {
            return last;
        }
        let biased = (value.abs().to_bits() >> 52) & 0x7ff;
        if biased == 0 {
            return 0;
        }
        let exponent = i64::try_from(biased).unwrap_or(0) - 1023;
        let bucket = exponent + i64::from(Histogram::OFFSET);
        usize::try_from(bucket.clamp(0, i64::try_from(last).unwrap_or(0))).unwrap_or(0)
    }
}

impl Default for Histogram {
    fn default() -> Histogram {
        Histogram {
            buckets: [0; Histogram::BUCKETS],
        }
    }
}

// A from-scratch pass over this many variables or nonzeros, which a node pays whatever its
// pivots. Returned by whatever made the pass, so that only the work a solve really did is counted.
#[must_use]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pass(u64);

impl Pass {
    pub(crate) const NONE: Pass = Pass(0);

    pub(crate) fn over(count: u64) -> Pass {
        Pass(count)
    }

    pub(crate) fn plus(self, other: Pass) -> Pass {
        Pass(self.0.saturating_add(other.0))
    }

    pub(crate) fn count(self) -> u64 {
        self.0
    }
}

/// Detailed solver measurements recorded alongside [`Counters`].
///
/// Everything in [`Diagnostics`] is purely observational; no pivot, bound, or certificate
/// decision reads it. Read via [`crate::engine::Engine::diagnostics`].
#[must_use]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Diagnostics {
    /// Pivot-row entries read and breakpoint candidates retained by the ratio test (CHUZC).
    pub chuzc: u64,
    /// Steepest-edge weights rewritten during pivot updates.
    pub dse_update: u64,
    /// Rows plus nonzeros of `L` and `U` constructed across LU factorizations.
    pub factor: u64,
    /// Entries read or written by LU elimination steps beyond what was built into `L`/`U`.
    pub eliminated: u64,
    /// Entries read or written during Forrest–Tomlin row-eta replacements.
    pub replaced: u64,
    /// Entries of the entering column and bound-flip column applied to `x_B`.
    pub primal_update: u64,
    /// Entries of the pivot row and leaving-row inverse applied to `d` and `y`.
    pub dual_update: u64,
    /// Entries of `rho_r` summed while refreshing the leaving row's steepest-edge weight.
    pub refresh: u64,
    /// BTRAN work and entries summed for sampled exact-weight diagnostics.
    pub sample: u64,
    /// Variables swept to anchor the objective used for degenerate-pivot counting.
    pub anchor: u64,
    /// Pivots whose dual objective gain fell within the degeneracy tolerance of zero.
    pub degenerate_pivots: u64,
    /// Total dual ratio tests executed.
    pub ratio_tests: u64,
    /// Breakpoint groups stepped past and flipped during bound-flipping ratio tests.
    pub groups_passed: u64,
    /// Ratio-test walks terminated by a wide-box group absorbing the remaining slope.
    pub wide_box_walks: u64,
    /// Leaving-row (CHUZR) selections resolved by canonical tie-breaking.
    pub chuzr_ties: u64,
    /// Entering-column (CHUZC) selections resolved by canonical tie-breaking.
    pub chuzc_ties: u64,
    /// Pricing weight updates that fell below the weight floor before clamping.
    pub floor_binds: u64,
    /// Pricing weight updates that produced `NaN` before clamping.
    pub nan_weights: u64,
    /// Pricing weight updates that produced an infinity before clamping.
    pub infinite_weights: u64,
    /// Pricing weight updates that exceeded the weight ceiling (`2^1000`) before clamping.
    pub above_ceiling: u64,
    /// Finite pricing weights clamped to the floor or ceiling across all weight writes.
    pub clamped: u64,
    /// Non-finite (`NaN` or infinite) pricing weights reset to `1.0` across all weight writes.
    pub non_finite_reset: u64,
    /// Leaving rows whose carried weight was at most `weight_low * ||rho_r||^2`.
    pub leaving_low: u64,
    /// Leaving rows whose carried weight was at least `weight_high * ||rho_r||^2`.
    pub leaving_high: u64,
    /// Entries read or written for Devex framework checks and framework resets.
    pub devex: u64,
    /// Pivots that updated Devex reference weights instead of steepest-edge weights.
    pub devex_pivots: u64,
    /// New Devex reference frameworks initialized.
    pub framework_starts: u64,
    /// Adaptive work-account switches from steepest edge to Devex weights.
    pub devex_switches: u64,
    /// Switches from Devex back to steepest-edge weights (both work-account switches and
    /// stall-guard recalls).
    pub dse_switches: u64,
    /// Switches back to steepest edge triggered by the Devex stall guard.
    pub devex_recalls: u64,
    /// Basis positions whose exact weight was measured by unbiased sampling.
    pub sampled: u64,
    /// Running digest of every pivot's leaving position/variable, entering variable, and step bits.
    pub path: u64,
    /// Histogram of `|alpha_rq|` across pivots.
    pub alpha: counter::Histogram,
    /// Histogram of primal-infeasible row list lengths at each CHUZR.
    pub infeasible: counter::Histogram,
    /// Histogram of relative leaving-row weight error `|w_r - ||rho_r||^2| / ||rho_r||^2`.
    pub leaving_error: counter::Histogram,
    /// Histogram of relative weight error at deterministically sampled positions.
    pub sample_error: counter::Histogram,
    /// Variables swept to verify reduced-cost signs after mid-solve perturbation spread changes.
    pub perturbation_checks: u64,
    /// Exact safe-bound evaluations that attempted free-column multiplier correction.
    pub corrections_tried: u64,
    /// Free-column corrections that produced a valid exact bound.
    pub corrections_applied: u64,
    /// Free-column corrections that were refused (leaving the bound at `-∞`).
    pub corrections_refused: u64,
    /// Root-bound shift requests attempted via [`crate::engine::Engine::root_bound`].
    pub shifts_tried: u64,
    /// Root-bound shift requests that produced a valid exact bound.
    pub shifts_applied: u64,
    /// Root-bound shifts declined because the interior dual point failed exact verification.
    pub shifts_unverified: u64,
    /// Root-bound shifts declined because the dual contains implied equalities.
    pub shifts_implied: u64,
    /// Root-bound shifts declined because projection or shifting failed.
    pub shifts_refused: u64,
    /// Measurements of reduced costs hidden by objective scaling at candidate optima.
    pub hidden: Hidden,
    /// Measurements of lowered-exponent retry solves after model-unit reduced-cost failures.
    pub retried: Retried,
}

impl Diagnostics {
    /// Merges `other`'s measurements into `self`, summing counts and histograms saturatingly and
    /// taking `other.path` as the latest path digest.
    pub fn absorb(&mut self, other: &Diagnostics) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut self.chuzc, other.chuzc);
        add(&mut self.dse_update, other.dse_update);
        add(&mut self.factor, other.factor);
        add(&mut self.eliminated, other.eliminated);
        add(&mut self.replaced, other.replaced);
        add(&mut self.primal_update, other.primal_update);
        add(&mut self.dual_update, other.dual_update);
        add(&mut self.refresh, other.refresh);
        add(&mut self.sample, other.sample);
        add(&mut self.anchor, other.anchor);
        add(&mut self.degenerate_pivots, other.degenerate_pivots);
        add(&mut self.ratio_tests, other.ratio_tests);
        add(&mut self.groups_passed, other.groups_passed);
        add(&mut self.wide_box_walks, other.wide_box_walks);
        add(&mut self.chuzr_ties, other.chuzr_ties);
        add(&mut self.chuzc_ties, other.chuzc_ties);
        add(&mut self.floor_binds, other.floor_binds);
        add(&mut self.nan_weights, other.nan_weights);
        add(&mut self.infinite_weights, other.infinite_weights);
        add(&mut self.above_ceiling, other.above_ceiling);
        add(&mut self.clamped, other.clamped);
        add(&mut self.non_finite_reset, other.non_finite_reset);
        add(&mut self.leaving_low, other.leaving_low);
        add(&mut self.leaving_high, other.leaving_high);
        add(&mut self.devex, other.devex);
        add(&mut self.devex_pivots, other.devex_pivots);
        add(&mut self.framework_starts, other.framework_starts);
        add(&mut self.devex_switches, other.devex_switches);
        add(&mut self.dse_switches, other.dse_switches);
        add(&mut self.devex_recalls, other.devex_recalls);
        add(&mut self.sampled, other.sampled);
        add(&mut self.perturbation_checks, other.perturbation_checks);
        add(&mut self.corrections_tried, other.corrections_tried);
        add(&mut self.corrections_applied, other.corrections_applied);
        add(&mut self.corrections_refused, other.corrections_refused);
        add(&mut self.shifts_tried, other.shifts_tried);
        add(&mut self.shifts_applied, other.shifts_applied);
        add(&mut self.shifts_unverified, other.shifts_unverified);
        add(&mut self.shifts_implied, other.shifts_implied);
        add(&mut self.shifts_refused, other.shifts_refused);
        // The digest runs on across drains, so the latest is the whole path's.
        self.path = other.path;
        self.alpha.absorb(&other.alpha);
        self.infeasible.absorb(&other.infeasible);
        self.leaving_error.absorb(&other.leaving_error);
        self.sample_error.absorb(&other.sample_error);
        self.hidden.absorb(&other.hidden);
        self.retried.absorb(&other.retried);
    }

    // An exact bound's evaluation, as the counters read it: a correction tried is counted with
    // its outcome.
    pub(crate) fn read(&mut self, reading: evaluation::Reading) {
        let add = |total: &mut u64| *total = total.saturating_add(1);
        match reading {
            evaluation::Reading::Corrected(_) => {
                add(&mut self.corrections_tried);
                add(&mut self.corrections_applied);
            }
            evaluation::Reading::Refused => {
                add(&mut self.corrections_tried);
                add(&mut self.corrections_refused);
            }
            evaluation::Reading::Value(_)
            | evaluation::Reading::Overflow
            | evaluation::Reading::Unbounded => {}
        }
    }

    // A root request's shift, counted with its outcome.
    pub(crate) fn shifted(&mut self, outcome: Result<(), shift::Declined>) {
        let add = |total: &mut u64| *total = total.saturating_add(1);
        add(&mut self.shifts_tried);
        match outcome {
            Ok(()) => add(&mut self.shifts_applied),
            Err(shift::Declined::Unverified) => add(&mut self.shifts_unverified),
            Err(shift::Declined::Implied) => add(&mut self.shifts_implied),
            Err(shift::Declined::Unprojected | shift::Declined::Unshifted) => {
                add(&mut self.shifts_refused);
            }
        }
    }

    /// Returns the saturating sum of secondary work components (`chuzc + dse_update + devex +
    /// factor + primal_update + dual_update`).
    pub fn work(&self) -> u64 {
        self.chuzc
            .saturating_add(self.dse_update)
            .saturating_add(self.devex)
            .saturating_add(self.factor)
            .saturating_add(self.primal_update)
            .saturating_add(self.dual_update)
    }
}

/// Measurements recorded when checking non-fixed nonbasic reduced costs in model units at
/// candidate optima whose objective scaling exponent exceeds the model's least exponent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hidden {
    /// Candidate optima skipped because the objective exponent could not hide dual violations.
    pub skipped: u64,
    /// Candidate optima checked in model units.
    pub checked: u64,
    /// Variables swept and column entries inspected to bound reduced-cost rounding error.
    pub read: u64,
    /// Checked optima that were accepted on the carried iterate without recomputing `d`.
    pub carried: u64,
    /// Checked optima with at least one non-fixed nonbasic wrong-signed beyond dual tolerance in
    /// model units.
    pub failed: u64,
    /// Failed optima whose violating scaled reduced costs all lay within scaled dual tolerance.
    pub slack: u64,
    /// Failed optima with at least one violating scaled reduced cost also beyond scaled dual
    /// tolerance.
    pub beyond: u64,
    /// Failed optima that arrived from a carried acceptance.
    pub carried_failed: u64,
    /// Failed optima whose violating scaled reduced costs all fell within one ulp of the largest
    /// scaled cost.
    pub noise: u64,
    /// Failed optima where every violation was explained by rounding error, so the optimum stood.
    pub quiet: u64,
    /// Total failing non-fixed nonbasic variables observed across failed optima.
    pub failing: u64,
    /// Failing variables whose model-unit box width reached at least `2^WIDE_FLIP_EXPONENT`.
    pub wide: u64,
    /// IEEE 754 bit pattern of the largest failing `|d_j|` observed in model units.
    pub largest: u64,
    /// IEEE 754 bit pattern of the hiding factor associated with `largest`.
    pub largest_hiding: u64,
    /// Distribution of the active objective's scaling exponent across accepted optima.
    pub objective: counter::Exponents,
    /// Distribution of the model's least scaling exponent across accepted optima.
    pub least: counter::Exponents,
    /// Distribution of the largest failing variable's hiding-factor exponent per failed optimum.
    pub hiding: counter::Exponents,
    /// Distribution of the lowered objective exponent computed per failed optimum.
    pub lowered: counter::Exponents,
    /// Distribution of the dual-tolerance margin above cost-rounding ulp per checked optimum.
    pub margin: counter::Exponents,
    /// Distribution of the dual-tolerance margin at the lowered exponent per failed optimum.
    pub lowered_margin: counter::Exponents,
}

impl Hidden {
    /// Binary exponent (`33`) at which a variable box is classified as a wide flip in [`Hidden::wide`].
    pub const WIDE_FLIP_EXPONENT: i32 = 33;

    /// Merges `other`'s measurements into `self`, keeping the maximum `(largest, largest_hiding)`
    /// pair.
    pub fn absorb(&mut self, other: &Hidden) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut self.skipped, other.skipped);
        add(&mut self.checked, other.checked);
        add(&mut self.read, other.read);
        add(&mut self.carried, other.carried);
        add(&mut self.failed, other.failed);
        add(&mut self.slack, other.slack);
        add(&mut self.beyond, other.beyond);
        add(&mut self.carried_failed, other.carried_failed);
        add(&mut self.noise, other.noise);
        add(&mut self.quiet, other.quiet);
        add(&mut self.failing, other.failing);
        add(&mut self.wide, other.wide);
        // The pair stays the largest one's, whichever drain it came from.
        if other.largest > self.largest {
            self.largest = other.largest;
            self.largest_hiding = other.largest_hiding;
        }
        self.objective.absorb(&other.objective);
        self.least.absorb(&other.least);
        self.hiding.absorb(&other.hiding);
        self.lowered.absorb(&other.lowered);
        self.margin.absorb(&other.margin);
        self.lowered_margin.absorb(&other.lowered_margin);
    }
}

/// Measurements of solves that lowered the objective scaling exponent and pivoted on after a
/// candidate optimum failed the model-unit reduced-cost check.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Retried {
    /// Solves that entered at least one lowered-exponent retry round.
    pub solves: u64,
    /// Total lowered-exponent retry rounds started across solves.
    pub rounds: u64,
    /// Total pivots executed while at a lowered objective exponent.
    pub pivots: u64,
    /// Carried-iterate optima whose reduced costs were recomputed and rechecked after failing.
    pub rechecked: u64,
    /// Retried solves that finished [`crate::outcome::Outcome::Optimal`].
    pub optimal: u64,
    /// Retried solves that finished [`crate::outcome::Outcome::Infeasible`].
    pub infeasible: u64,
    /// Retried solves that finished [`crate::outcome::Outcome::Cutoff`].
    pub cutoff: u64,
    /// Retried solves that exhausted their retry pivot allowance.
    pub capped: u64,
    /// Retried solves that had no lower objective exponent left to try.
    pub exhausted: u64,
    /// Retried solves that ended in [`crate::outcome::Trouble::Vertex`].
    pub vertex: u64,
    /// Retried solves that ended in another numerical trouble.
    pub troubled: u64,
}

impl Retried {
    /// Adds `other`'s retry counters into `self` using saturating arithmetic.
    pub fn absorb(&mut self, other: &Retried) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut self.solves, other.solves);
        add(&mut self.rounds, other.rounds);
        add(&mut self.pivots, other.pivots);
        add(&mut self.rechecked, other.rechecked);
        add(&mut self.optimal, other.optimal);
        add(&mut self.infeasible, other.infeasible);
        add(&mut self.cutoff, other.cutoff);
        add(&mut self.capped, other.capped);
        add(&mut self.exhausted, other.exhausted);
        add(&mut self.vertex, other.vertex);
        add(&mut self.troubled, other.troubled);
    }

    pub(crate) fn round(&mut self, first: bool) {
        let add = |total: &mut u64| *total = total.saturating_add(1);
        if first {
            add(&mut self.solves);
        }
        add(&mut self.rounds);
    }

    pub(crate) fn rechecked(&mut self) {
        self.rechecked = self.rechecked.saturating_add(1);
    }

    pub(crate) fn ended(&mut self, ending: Ending, pivots: u64) {
        self.pivots = self.pivots.saturating_add(pivots);
        let count = match ending {
            Ending::Optimal => &mut self.optimal,
            Ending::Infeasible => &mut self.infeasible,
            Ending::Cutoff => &mut self.cutoff,
            Ending::Capped => &mut self.capped,
            Ending::Exhausted => &mut self.exhausted,
            Ending::Vertex => &mut self.vertex,
            Ending::Troubled => &mut self.troubled,
        };
        *count = count.saturating_add(1);
    }
}

// How a solve that lowered its objective's exponent ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ending {
    Optimal,
    Infeasible,
    Cutoff,
    Capped,
    Exhausted,
    Vertex,
    Troubled,
}

impl Ending {
    // A solve with no lower exponent left whose rounds had also spent their allowance ran out of
    // the allowance first.
    pub(crate) fn capped(self, capped: bool) -> Ending {
        match self {
            Ending::Exhausted if capped => Ending::Capped,
            ending => ending,
        }
    }
}

/// Deterministic work counters measuring entries, lines, and exact arithmetic operations touched
/// by solver operations without consulting a wall clock.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Touched {
    /// Total entries touched in FTRAN solves (`B^{-1} a`); broken down in `by_purpose.ftran`.
    pub ftran: u64,
    /// Total entries touched in BTRAN solves (`B^{-T} r`); broken down in `by_purpose.btran`.
    pub btran: u64,
    /// Total nonzeros touched while pricing pivot rows and tableau rows.
    pub price: u64,
    /// Total entries scanned or heap operations performed during leaving-row selection (CHUZR).
    pub chuzr: u64,
    /// Entries and lines inspected by Markowitz pivot searches during LU factorization.
    pub kernel: u64,
    /// Variables and nonzeros swept by from-scratch passes (primal/dual/reduced-cost
    /// recomputation, residual/solve-error checks, flips, feasibility, perturbation, exact bound
    /// passes, and correction bookkeeping).
    pub recomputed: u64,
    /// Subset of `recomputed` spent sweeping the working objective.
    pub objective: u64,
    /// Subset of `recomputed` spent sweeping rows, columns, and nonzeros for exact bound
    /// evaluation.
    pub bound: u64,
    /// Rows plus nonzeros of `L` and `U` built during LU factorizations.
    pub factor: u64,
    /// Entries read or written by per-pivot updates (ratio test, steepest-edge weights, primal
    /// and dual updates, leaving-row refresh, and Devex framework upkeep).
    pub update: u64,
    /// Entries read or written by LU Gaussian elimination steps beyond what was built into `L`/`U`.
    pub eliminated: u64,
    /// Entries read or written during Forrest–Tomlin row-eta replacements.
    pub replaced: u64,
    /// Dense kernel elimination steps executed in 384-bit free-column corrections.
    pub corrected_kernel: u64,
    /// Exact fraction reductions/divisions executed in 384-bit free-column corrections.
    pub corrected_fraction: u64,
    /// Exact 384-bit integer entry operations executed in free-column corrections.
    pub corrected_integer: u64,
    /// Dense kernel elimination steps executed in 3,584-bit widened free-column corrections.
    pub widened_kernel: u64,
    /// Exact fraction reductions/divisions executed in 3,584-bit widened free-column corrections.
    pub widened_fraction: u64,
    /// Exact 3,584-bit integer entry operations executed in widened free-column corrections.
    pub widened_integer: u64,
    /// Exact operations spent verifying an interior dual point for [`crate::engine::Engine::root_bound`].
    pub verified: u64,
    /// Exact operations spent projecting free columns during [`crate::engine::Engine::root_bound`].
    pub projected: u64,
    /// Exact operations spent shifting multipliers and summing the bound in
    /// [`crate::engine::Engine::root_bound`].
    pub shifted: u64,
    /// Breakdown of `ftran` and `btran` by solve purpose (already included in the totals above).
    pub by_purpose: counter::Purposes,
}

impl Touched {
    // The factorisations', the eliminations', the replacements' and the updates' entries among
    // what the solves measured of themselves, read from the same drain, so the counts are the
    // measurements' own.
    pub(crate) fn diagnosed(diagnostics: &Diagnostics) -> Touched {
        Touched {
            factor: diagnostics.factor,
            update: [
                diagnostics.chuzc,
                diagnostics.dse_update,
                diagnostics.primal_update,
                diagnostics.dual_update,
                diagnostics.refresh,
                diagnostics.devex,
            ]
            .into_iter()
            .fold(0, u64::saturating_add),
            eliminated: diagnostics.eliminated,
            replaced: diagnostics.replaced,
            ..Touched::default()
        }
    }

    pub(crate) fn absorb(&mut self, other: Touched) {
        self.ftran = self.ftran.saturating_add(other.ftran);
        self.btran = self.btran.saturating_add(other.btran);
        self.price = self.price.saturating_add(other.price);
        self.chuzr = self.chuzr.saturating_add(other.chuzr);
        self.kernel = self.kernel.saturating_add(other.kernel);
        self.recomputed = self.recomputed.saturating_add(other.recomputed);
        self.objective = self.objective.saturating_add(other.objective);
        self.bound = self.bound.saturating_add(other.bound);
        self.factor = self.factor.saturating_add(other.factor);
        self.update = self.update.saturating_add(other.update);
        self.eliminated = self.eliminated.saturating_add(other.eliminated);
        self.replaced = self.replaced.saturating_add(other.replaced);
        self.corrected_kernel = self.corrected_kernel.saturating_add(other.corrected_kernel);
        self.corrected_fraction = self
            .corrected_fraction
            .saturating_add(other.corrected_fraction);
        self.corrected_integer = self
            .corrected_integer
            .saturating_add(other.corrected_integer);
        self.widened_kernel = self.widened_kernel.saturating_add(other.widened_kernel);
        self.widened_fraction = self.widened_fraction.saturating_add(other.widened_fraction);
        self.widened_integer = self.widened_integer.saturating_add(other.widened_integer);
        self.verified = self.verified.saturating_add(other.verified);
        self.projected = self.projected.saturating_add(other.projected);
        self.shifted = self.shifted.saturating_add(other.shifted);
        self.by_purpose.absorb(other.by_purpose);
    }

    /// Returns the saturating sum `ftran + btran + price` covering linear-algebra solve work.
    pub fn solves(&self) -> u64 {
        self.ftran
            .saturating_add(self.btran)
            .saturating_add(self.price)
    }
}

// Destructured, so a field the counts gain later must be placed here too. The order and layout
// are the derived form's; the root request's three stand after the wide integer's when shown.
impl fmt::Debug for Touched {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Touched {
            ftran,
            btran,
            price,
            chuzr,
            kernel,
            recomputed,
            objective,
            bound,
            factor,
            update,
            eliminated,
            replaced,
            corrected_kernel,
            corrected_fraction,
            corrected_integer,
            widened_kernel,
            widened_fraction,
            widened_integer,
            verified,
            projected,
            shifted,
            by_purpose,
        } = self;

        let mut shown = formatter.debug_struct("Touched");
        shown
            .field("ftran", ftran)
            .field("btran", btran)
            .field("price", price)
            .field("chuzr", chuzr)
            .field("kernel", kernel)
            .field("recomputed", recomputed)
            .field("objective", objective)
            .field("bound", bound)
            .field("factor", factor)
            .field("update", update)
            .field("eliminated", eliminated)
            .field("replaced", replaced)
            .field("corrected_kernel", corrected_kernel)
            .field("corrected_fraction", corrected_fraction)
            .field("corrected_integer", corrected_integer)
            .field("widened_kernel", widened_kernel)
            .field("widened_fraction", widened_fraction)
            .field("widened_integer", widened_integer);
        if [verified, projected, shifted]
            .iter()
            .any(|&&count| count != 0)
        {
            shown
                .field("verified", verified)
                .field("projected", projected)
                .field("shifted", shifted);
        }
        shown.field("by_purpose", by_purpose).finish()
    }
}

#[cfg(test)]
mod tests {
    use crate::counter;

    #[test]
    fn an_exponent_outside_the_buckets_is_counted_at_the_nearer_end() {
        let mut exponents = counter::Exponents::default();
        for exponent in [-5, 0, 17, 62, 63, 99] {
            exponents.record(exponent);
        }

        assert_eq!(exponents.counts.first().copied(), Some(2));
        assert_eq!(exponents.counts.get(17).copied(), Some(1));
        assert_eq!(exponents.counts.get(62).copied(), Some(1));
        assert_eq!(exponents.counts.last().copied(), Some(2));
        assert_eq!(exponents.total(), 6);
    }

    // The largest failing reduced cost keeps its own hiding factor whichever drain it came from, and
    // absorbing in either grouping gives the same total.
    #[test]
    fn absorbing_hidden_counts_sums_them_and_keeps_the_largest_pair() {
        let part = |largest: f64, hiding: f64, failed: u64| counter::Hidden {
            failed,
            largest: largest.to_bits(),
            largest_hiding: hiding.to_bits(),
            ..counter::Hidden::default()
        };
        let (a, b, c) = (part(2.0, 8.0, 1), part(5.0, 4.0, 2), part(3.0, 16.0, 4));

        let mut left = a;
        left.absorb(&b);
        left.absorb(&c);
        let mut right = b;
        right.absorb(&c);
        let mut grouped = a;
        grouped.absorb(&right);

        assert_eq!(left, grouped);
        assert_eq!(left.failed, 7);
        assert_eq!(f64::from_bits(left.largest), 5.0);
        assert_eq!(f64::from_bits(left.largest_hiding), 4.0);
    }

    #[test]
    fn values_land_in_the_bucket_of_their_binary_exponent() {
        let offset = usize::try_from(counter::Histogram::OFFSET).unwrap();

        assert_eq!(counter::Histogram::bucket(1.0), offset);
        assert_eq!(counter::Histogram::bucket(1.999), offset);
        assert_eq!(counter::Histogram::bucket(-2.0), offset + 1);
        assert_eq!(counter::Histogram::bucket(0.5), offset - 1);
        assert_eq!(counter::Histogram::bucket(0.0), 0);
        assert_eq!(counter::Histogram::bucket(f64::MIN_POSITIVE / 2.0), 0);
        assert_eq!(counter::Histogram::bucket(1e-300), 0);
        assert_eq!(
            counter::Histogram::bucket(1e300),
            counter::Histogram::BUCKETS - 1
        );
        assert_eq!(
            counter::Histogram::bucket(f64::NAN),
            counter::Histogram::BUCKETS - 1
        );
        assert_eq!(
            counter::Histogram::bucket(f64::NEG_INFINITY),
            counter::Histogram::BUCKETS - 1
        );
    }

    #[test]
    fn histograms_count_and_absorb() {
        let mut first = counter::Histogram::default();
        first.record(3.0);
        first.record(3.5);
        let mut second = counter::Histogram::default();
        second.record(0.0);
        second.absorb(&first);

        assert_eq!(second.total(), 3);
        assert_eq!(
            second.buckets.get(counter::Histogram::bucket(3.0)).copied(),
            Some(2)
        );
    }
}
