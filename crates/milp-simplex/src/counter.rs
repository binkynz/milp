//! Deterministic work counters, refactorization tallies, touched-entry accounts, and histograms.
//!
//! Count deterministic solver events, passes, solve-purpose splits, histograms and exponent buckets
//! without reading a clock.

use std::fmt;

use crate::bound::{effort, evaluation};
use crate::counter::diagnostics as counter_diag;
use crate::factor::{policy as factor_policy, route};

/// Deterministic work and event counters accumulated by an [`crate::session::Session`].
///
/// Every counter saturates on overflow and is independent of wall-clock time. Read via
/// [`crate::session::Session::counters`].
#[must_use]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Total calls to [`crate::session::Session::solve`] (including auxiliary LP solves absorbed
    /// from [`crate::session::Session::root_bound`]).
    pub solves: u64,
    /// Total dual simplex basis exchanges completed.
    pub pivots: u64,
    /// Pivoting, perturbation, cycle, and carried-acceptance counters.
    pub search: SearchCounters,
    /// Dual ray, Farkas certificate, cutoff, and exact-bound outcome counters.
    pub proofs: ProofCounters,
    /// Breakdown of basis refactorizations by triggering cause.
    pub rebuilds: Rebuilds,
    /// Deterministic entry and operation work counts across linear algebra, passes, and exact
    /// proofs.
    pub touched: Touched,
}

/// Pivoting, bound-flip, cost-perturbation, cycle, and carried-acceptance counters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchCounters {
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
    /// Basis-cycle detections caught by the cycle guard.
    pub cycles: u64,
}

/// Dual ray, Farkas certificate, cutoff, and exact-bound outcome counters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProofCounters {
    /// Dual infeasibility rays detected during dual simplex.
    pub rays: u64,
    /// Exact Farkas infeasibility certificates verified.
    pub certificates: u64,
    /// Dual rays that failed exact Farkas certificate verification.
    pub certificate_failures: u64,
    /// Exact cutoff bound evaluations triggered during solves.
    pub cutoff_checks: u64,
    /// Exact safe-bound and Farkas certificate evaluations that overflowed 384-bit arithmetic.
    pub safe_bound_overflows: u64,
    /// Exact safe-bound evaluations that remained `-∞` because a reduced cost picked a steering
    /// side and no valid correction held.
    pub unbounded_bounds: u64,
}

/// Breakdown of basis refactorizations by cause.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rebuilds {
    /// Total basis refactorizations performed.
    pub refactors: u64,
    /// Routine refactorizations triggered by update counts, fill growth, loads, or cuts.
    pub routine: RoutineRebuilds,
    /// Refactorizations triggered by acceptance checks, drift, errors, or singularity repair.
    pub numerical: NumericalRebuilds,
    /// Verification rebuilds requested at candidate optima or dual rays.
    pub verification: VerificationRebuilds,
}

/// Routine basis refactorizations triggered by update policy, loads, or cuts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoutineRebuilds {
    /// Routine refactorizations triggered by reaching the Forrest–Tomlin update limit.
    pub update_limit: u64,
    /// Routine refactorizations triggered by eta fill growth.
    pub fill_growth: u64,
    /// Routine refactorizations triggered by the amortized work-per-update rule.
    pub amortised: u64,
    /// Refactorizations triggered by loading a basis snapshot.
    pub load: u64,
    /// Refactorizations triggered by appending cut rows.
    pub cut: u64,
}

/// Numerical and verification-triggered basis refactorizations and repairs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NumericalRebuilds {
    /// Refactorizations triggered to verify a candidate optimum.
    pub acceptance_refactors: u64,
    /// Refactorizations triggered by a drifting pivot-element mismatch.
    pub pivot_mismatch: u64,
    /// Refactorizations triggered by a small Forrest–Tomlin diagonal.
    pub small_diagonal: u64,
    /// Refactorizations triggered when a singular basis backtracks to the fallback basis.
    pub backtrack: u64,
    /// Singular basis factorizations repaired by replacing dependent columns with logicals.
    pub repaired: u64,
    /// Refactorizations triggered by solve-error or dual-infeasibility verification.
    pub solve_error: u64,
    /// Refactorizations triggered by a hidden dual slope during ratio testing.
    pub hidden_slope: u64,
}

/// Verification rebuild counts at candidate optima and dual rays.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VerificationRebuilds {
    /// Verification rebuilds requested at a candidate optimum.
    pub possibly_optimal: u64,
    /// Verification rebuilds requested at a candidate dual ray.
    pub possibly_infeasible: u64,
}

impl SearchCounters {
    fn absorb(&mut self, other: SearchCounters) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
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
        add(&mut self.cycles, other.cycles);
    }
}

impl ProofCounters {
    fn absorb(&mut self, other: ProofCounters) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut self.rays, other.rays);
        add(&mut self.certificates, other.certificates);
        add(&mut self.certificate_failures, other.certificate_failures);
        add(&mut self.cutoff_checks, other.cutoff_checks);
        add(&mut self.safe_bound_overflows, other.safe_bound_overflows);
        add(&mut self.unbounded_bounds, other.unbounded_bounds);
    }
}

impl Counters {
    pub(crate) fn solved(&mut self) {
        self.solves = self.solves.saturating_add(1);
    }

    pub(crate) fn pivoted(&mut self) {
        self.pivots = self.pivots.saturating_add(1);
    }

    pub(crate) fn rejected(&mut self) {
        self.search.rejected_pivots = self.search.rejected_pivots.saturating_add(1);
    }

    pub(crate) fn flipped(&mut self, flips: u32) {
        self.search.flips = self.search.flips.saturating_add(u64::from(flips));
    }

    pub(crate) fn shifted(&mut self) {
        self.search.shifts = self.search.shifts.saturating_add(1);
    }

    pub(crate) fn passed(&mut self, pass: Pass) {
        self.touched.passes.recomputed =
            self.touched.passes.recomputed.saturating_add(pass.count());
    }

    // A pass over the working objective, counted in the from-scratch passes and on its own.
    pub(crate) fn passed_objective(&mut self, pass: Pass) {
        self.passed(pass);
        self.touched.passes.objective = self.touched.passes.objective.saturating_add(pass.count());
    }

    // An exact bound's pass, counted in the from-scratch passes and on its own.
    pub(crate) fn passed_bound(&mut self, pass: Pass) {
        self.passed(pass);
        self.touched.passes.bound = self.touched.passes.bound.saturating_add(pass.count());
    }

    pub(crate) fn deferred_perturbation(&mut self) {
        self.search.deferred_perturbations = self.search.deferred_perturbations.saturating_add(1);
    }

    pub(crate) fn raised_perturbation(&mut self) {
        self.search.perturbation_raises = self.search.perturbation_raises.saturating_add(1);
    }

    pub(crate) fn cleaned_up(&mut self) {
        self.search.cleanup_rounds = self.search.cleanup_rounds.saturating_add(1);
    }

    pub(crate) fn carried(&mut self) {
        self.search.carried_acceptances = self.search.carried_acceptances.saturating_add(1);
    }

    pub(crate) fn found_ray(&mut self) {
        self.proofs.rays = self.proofs.rays.saturating_add(1);
    }

    pub(crate) fn certified(&mut self) {
        self.proofs.certificates = self.proofs.certificates.saturating_add(1);
    }

    pub(crate) fn uncertified(&mut self) {
        self.proofs.certificate_failures = self.proofs.certificate_failures.saturating_add(1);
    }

    pub(crate) fn checked_cutoff(&mut self) {
        self.proofs.cutoff_checks = self.proofs.cutoff_checks.saturating_add(1);
    }

    pub(crate) fn cycled(&mut self) {
        self.search.cycles = self.search.cycles.saturating_add(1);
    }

    pub(crate) fn overflowed(&mut self) {
        self.proofs.safe_bound_overflows = self.proofs.safe_bound_overflows.saturating_add(1);
    }

    // What an exact bound's correction did, held or refused: its passes recomputing reduced
    // costs as the bound's, its bookkeeping among the from-scratch passes, its exact work by kind
    // and width apart.
    pub(crate) fn corrected(&mut self, effort: effort::Effort) {
        self.passed_bound(effort.pass());
        self.passed(effort.scan());
        self.touched.correction.add(effort.narrow());
        self.touched.widened.add(effort.wide());
    }

    // What a root request's shift did: the interior point's check, the projections and the shift,
    // each stage's passes as the bound's, its bookkeeping among the from-scratch passes and its
    // exact operations, every kind and width together, in a count of its own.
    pub(crate) fn rooted(&mut self, [verified, projected, shifted]: [effort::Effort; 3]) {
        for stage in [verified, projected, shifted] {
            self.passed_bound(stage.pass());
            self.passed(stage.scan());
        }
        let root = &mut self.touched.root;
        root.verified = root.verified.saturating_add(verified.operations());
        root.projected = root.projected.saturating_add(projected.operations());
        root.shifted = root.shifted.saturating_add(shifted.operations());
    }

    // Another engine's counts added to these, as if its work were this engine's own.
    pub(crate) fn absorb(&mut self, other: Counters) {
        self.solves = self.solves.saturating_add(other.solves);
        self.pivots = self.pivots.saturating_add(other.pivots);
        self.search.absorb(other.search);
        self.proofs.absorb(other.proofs);
        self.rebuilds.absorb(other.rebuilds);
        self.touched.absorb(other.touched);
    }

    pub(crate) fn absorb_sub_progress(&mut self, prev: &Counters, next: &Counters) {
        self.pivots = self
            .pivots
            .saturating_add(next.pivots.saturating_sub(prev.pivots));
        self.search.flips = self
            .search
            .flips
            .saturating_add(next.search.flips.saturating_sub(prev.search.flips));
        self.search.rejected_pivots = self.search.rejected_pivots.saturating_add(
            next.search
                .rejected_pivots
                .saturating_sub(prev.search.rejected_pivots),
        );
        self.rebuilds.refactors = self.rebuilds.refactors.saturating_add(
            next.rebuilds
                .refactors
                .saturating_sub(prev.rebuilds.refactors),
        );
    }

    // An exact bound's evaluation: an overflow or a steering side is counted, a value is not,
    // corrected or not; a correction refused leaves the steering side's −∞ and counts as one.
    pub(crate) fn read(&mut self, reading: evaluation::Reading) {
        match reading {
            evaluation::Reading::Value(_) | evaluation::Reading::Corrected(_) => {}
            evaluation::Reading::Overflow => self.overflowed(),
            evaluation::Reading::Unbounded | evaluation::Reading::Refused => {
                self.proofs.unbounded_bounds = self.proofs.unbounded_bounds.saturating_add(1);
            }
        }
    }
}

impl Rebuilds {
    pub(crate) fn rebuilt(&mut self, reason: factor_policy::Reason) {
        let counter = match reason {
            factor_policy::Reason::PossiblyOptimal => &mut self.verification.possibly_optimal,
            factor_policy::Reason::PossiblyInfeasible => &mut self.verification.possibly_infeasible,
            _ => return,
        };

        *counter = counter.saturating_add(1);
    }

    pub(crate) fn refactored(&mut self, reason: Option<factor_policy::Reason>) {
        self.refactors = self.refactors.saturating_add(1);

        let counter = match reason {
            Some(factor_policy::Reason::UpdateLimit) => &mut self.routine.update_limit,
            Some(factor_policy::Reason::FillGrowth) => &mut self.routine.fill_growth,
            Some(factor_policy::Reason::Amortised) => &mut self.routine.amortised,
            Some(factor_policy::Reason::PivotMismatch) => &mut self.numerical.pivot_mismatch,
            Some(factor_policy::Reason::SmallDiagonal) => &mut self.numerical.small_diagonal,
            Some(factor_policy::Reason::Load) => &mut self.routine.load,
            Some(factor_policy::Reason::Cut) => &mut self.routine.cut,
            Some(factor_policy::Reason::Backtrack) => &mut self.numerical.backtrack,
            Some(factor_policy::Reason::SolveError | factor_policy::Reason::PossiblyInfeasible) => {
                &mut self.numerical.solve_error
            }
            Some(factor_policy::Reason::HiddenSlope) => &mut self.numerical.hidden_slope,
            Some(factor_policy::Reason::PossiblyOptimal) => {
                &mut self.numerical.acceptance_refactors
            }
            None => return,
        };

        *counter = counter.saturating_add(1);
    }

    pub(crate) fn repaired(&mut self) {
        self.numerical.repaired = self.numerical.repaired.saturating_add(1);
    }

    fn absorb(&mut self, other: Rebuilds) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut self.refactors, other.refactors);
        add(&mut self.routine.update_limit, other.routine.update_limit);
        add(&mut self.routine.fill_growth, other.routine.fill_growth);
        add(&mut self.routine.amortised, other.routine.amortised);
        add(&mut self.routine.load, other.routine.load);
        add(&mut self.routine.cut, other.routine.cut);
        add(
            &mut self.numerical.acceptance_refactors,
            other.numerical.acceptance_refactors,
        );
        add(
            &mut self.numerical.pivot_mismatch,
            other.numerical.pivot_mismatch,
        );
        add(
            &mut self.numerical.small_diagonal,
            other.numerical.small_diagonal,
        );
        add(&mut self.numerical.backtrack, other.numerical.backtrack);
        add(&mut self.numerical.repaired, other.numerical.repaired);
        add(&mut self.numerical.solve_error, other.numerical.solve_error);
        add(
            &mut self.numerical.hidden_slope,
            other.numerical.hidden_slope,
        );
        add(
            &mut self.verification.possibly_optimal,
            other.verification.possibly_optimal,
        );
        add(
            &mut self.verification.possibly_infeasible,
            other.verification.possibly_infeasible,
        );
    }
}

/// BTRAN touched-entry counts split by solve purpose; parts sum to
/// [`LinearTouched::btran`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Btran {
    /// Leaving-row solves (`B^{-T} e_r`) and exact steepest-edge reweighing solves.
    pub unit: u64,
    /// Rows computed through [`crate::solve::tableau::Tableau`].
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
/// [`LinearTouched::ftran`].
#[non_exhaustive]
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

/// Splits of [`LinearTouched::ftran`] and [`LinearTouched::btran`] by solve purpose.
///
/// Each component is already included in its parent total.
#[non_exhaustive]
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
#[non_exhaustive]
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
#[non_exhaustive]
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

// The entries a copy of arrays of these lengths writes, saturating: what a hold, a resume, a
// load or a renewal moves, counted from the lengths so no second pass is needed.
pub(crate) fn copied(lengths: impl IntoIterator<Item = usize>) -> u64 {
    lengths.into_iter().fold(0_u64, |total, length| {
        total.saturating_add(u64::try_from(length).unwrap_or(u64::MAX))
    })
}

/// Deterministic work counters measuring entries, lines, and exact arithmetic operations touched
/// by solver operations without consulting a wall clock.
#[non_exhaustive]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Touched {
    /// Linear-algebra solves, pricing, CHUZR, Markowitz search, LU builds, and updates.
    pub linear: LinearTouched,
    /// From-scratch passes and LU elimination/replacement entry counts.
    pub passes: PassTouched,
    /// Exact arithmetic operation counts in 384-bit free-column corrections.
    pub correction: WidthTouched,
    /// Exact arithmetic operation counts in 3,584-bit widened free-column corrections.
    pub widened: WidthTouched,
    /// Exact operation counts spent in [`crate::session::Session::root_bound`] shifts.
    pub root: RootTouched,
}

/// Linear-algebra, pricing, selection, factorization, and pivot-update entry counts in [`Touched`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinearTouched {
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
    /// Rows plus nonzeros of `L` and `U` built during LU factorizations.
    pub factor: u64,
    /// Entries read or written by per-pivot updates (ratio test, steepest-edge weights, primal
    /// and dual updates, leaving-row refresh, and Devex framework upkeep).
    pub update: u64,
    /// Breakdown of `ftran` and `btran` by solve purpose (already included in the totals above).
    pub by_purpose: Purposes,
}

/// From-scratch pass and LU elimination/replacement counts in [`Touched`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassTouched {
    /// Variables and nonzeros swept by from-scratch passes (recomputation, checks, flips,
    /// feasibility, perturbation, exact bound passes, and correction bookkeeping).
    pub recomputed: u64,
    /// Subset of `recomputed` spent sweeping the working objective.
    pub objective: u64,
    /// Subset of `recomputed` spent sweeping rows, columns, and nonzeros for exact bound
    /// evaluation.
    pub bound: u64,
    /// Entries read or written by LU Gaussian elimination steps beyond what was built into `L`/`U`.
    pub eliminated: u64,
    /// Entries read or written during Forrest–Tomlin row-eta replacements.
    pub replaced: u64,
}

/// Exact arithmetic operation counts for one integer width in free-column corrections.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WidthTouched {
    /// Dense kernel elimination steps executed in free-column corrections.
    pub kernel: u64,
    /// Exact fraction reductions/divisions executed in free-column corrections.
    pub fraction: u64,
    /// Exact integer entry operations executed in free-column corrections.
    pub integer: u64,
}

/// Root-bound interior-verification, projection, and shift operation counts in [`Touched`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RootTouched {
    /// Exact operations spent verifying an interior dual point for [`crate::session::Session::root_bound`].
    pub verified: u64,
    /// Exact operations spent projecting free columns during [`crate::session::Session::root_bound`].
    pub projected: u64,
    /// Exact operations spent shifting multipliers and summing the bound in
    /// [`crate::session::Session::root_bound`].
    pub shifted: u64,
}

impl WidthTouched {
    fn add(&mut self, ops: effort::WidthOps) {
        self.kernel = self.kernel.saturating_add(ops.kernel);
        self.fraction = self.fraction.saturating_add(ops.fraction);
        self.integer = self.integer.saturating_add(ops.integer);
    }

    fn absorb(&mut self, other: WidthTouched) {
        self.kernel = self.kernel.saturating_add(other.kernel);
        self.fraction = self.fraction.saturating_add(other.fraction);
        self.integer = self.integer.saturating_add(other.integer);
    }
}

impl LinearTouched {
    /// Returns the saturating sum `ftran + btran + price` covering linear-algebra solve work.
    pub fn solves(&self) -> u64 {
        self.ftran
            .saturating_add(self.btran)
            .saturating_add(self.price)
    }

    fn absorb(&mut self, other: LinearTouched) {
        self.ftran = self.ftran.saturating_add(other.ftran);
        self.btran = self.btran.saturating_add(other.btran);
        self.price = self.price.saturating_add(other.price);
        self.chuzr = self.chuzr.saturating_add(other.chuzr);
        self.kernel = self.kernel.saturating_add(other.kernel);
        self.factor = self.factor.saturating_add(other.factor);
        self.update = self.update.saturating_add(other.update);
        self.by_purpose.absorb(other.by_purpose);
    }
}

impl PassTouched {
    fn absorb(&mut self, other: PassTouched) {
        self.recomputed = self.recomputed.saturating_add(other.recomputed);
        self.objective = self.objective.saturating_add(other.objective);
        self.bound = self.bound.saturating_add(other.bound);
        self.eliminated = self.eliminated.saturating_add(other.eliminated);
        self.replaced = self.replaced.saturating_add(other.replaced);
    }
}

impl RootTouched {
    fn absorb(&mut self, other: RootTouched) {
        self.verified = self.verified.saturating_add(other.verified);
        self.projected = self.projected.saturating_add(other.projected);
        self.shifted = self.shifted.saturating_add(other.shifted);
    }
}

impl Touched {
    // The factorisations', the eliminations', the replacements' and the updates' entries among
    // what the solves measured of themselves, read from the same drain, so the counts are the
    // measurements' own.
    pub(crate) fn diagnosed(diagnostics: &counter_diag::Diagnostics) -> Touched {
        Touched {
            linear: LinearTouched {
                factor: diagnostics.algebra.factor,
                update: [
                    diagnostics.algebra.chuzc,
                    diagnostics.pricing.dse_update,
                    diagnostics.algebra.primal_update,
                    diagnostics.algebra.dual_update,
                    diagnostics.pricing.refresh,
                    diagnostics.devex.devex,
                ]
                .into_iter()
                .fold(0, u64::saturating_add),
                ..LinearTouched::default()
            },
            passes: PassTouched {
                eliminated: diagnostics.algebra.eliminated,
                replaced: diagnostics.algebra.replaced,
                ..PassTouched::default()
            },
            ..Touched::default()
        }
    }

    pub(crate) fn absorb(&mut self, other: Touched) {
        self.linear.absorb(other.linear);
        self.passes.absorb(other.passes);
        self.correction.absorb(other.correction);
        self.widened.absorb(other.widened);
        self.root.absorb(other.root);
    }

    /// Returns the saturating sum `ftran + btran + price` covering linear-algebra solve work.
    pub fn solves(&self) -> u64 {
        self.linear.solves()
    }
}

/// Scalar work deltas extracted per pivot for [`milp_core::clock::DetClock`] metering without
/// allocating or absorbing observational histograms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClockWorkDeltas {
    pub(crate) factor: u64,
    pub(crate) eliminated: u64,
    pub(crate) replaced: u64,
    pub(crate) chuzc: u64,
    pub(crate) dse_update: u64,
    pub(crate) primal_update: u64,
    pub(crate) dual_update: u64,
    pub(crate) refresh: u64,
    pub(crate) devex: u64,
}

impl ClockWorkDeltas {
    pub(crate) fn absorb(&mut self, other: ClockWorkDeltas) {
        self.factor = self.factor.saturating_add(other.factor);
        self.eliminated = self.eliminated.saturating_add(other.eliminated);
        self.replaced = self.replaced.saturating_add(other.replaced);
        self.chuzc = self.chuzc.saturating_add(other.chuzc);
        self.dse_update = self.dse_update.saturating_add(other.dse_update);
        self.primal_update = self.primal_update.saturating_add(other.primal_update);
        self.dual_update = self.dual_update.saturating_add(other.dual_update);
        self.refresh = self.refresh.saturating_add(other.refresh);
        self.devex = self.devex.saturating_add(other.devex);
    }

    pub(crate) fn factor_ops(&self) -> u64 {
        self.factor
            .saturating_add(self.eliminated)
            .saturating_add(self.replaced)
    }

    pub(crate) fn update_ops(&self) -> u64 {
        self.chuzc
            .saturating_add(self.dse_update)
            .saturating_add(self.primal_update)
            .saturating_add(self.dual_update)
            .saturating_add(self.refresh)
            .saturating_add(self.devex)
    }

    pub(crate) fn apply_to_diagnostics(&self, diagnostics: &mut counter_diag::Diagnostics) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut diagnostics.algebra.factor, self.factor);
        add(&mut diagnostics.algebra.eliminated, self.eliminated);
        add(&mut diagnostics.algebra.replaced, self.replaced);
        add(&mut diagnostics.algebra.chuzc, self.chuzc);
        add(&mut diagnostics.pricing.dse_update, self.dse_update);
        add(&mut diagnostics.algebra.primal_update, self.primal_update);
        add(&mut diagnostics.algebra.dual_update, self.dual_update);
        add(&mut diagnostics.pricing.refresh, self.refresh);
        add(&mut diagnostics.devex.devex, self.devex);
    }
}

// Preserves the canonical printed order and layout across root and snapshot digests.
impl fmt::Debug for Touched {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut shown = formatter.debug_struct("Touched");
        shown
            .field("ftran", &self.linear.ftran)
            .field("btran", &self.linear.btran)
            .field("price", &self.linear.price)
            .field("chuzr", &self.linear.chuzr)
            .field("kernel", &self.linear.kernel)
            .field("recomputed", &self.passes.recomputed)
            .field("objective", &self.passes.objective)
            .field("bound", &self.passes.bound)
            .field("factor", &self.linear.factor)
            .field("update", &self.linear.update)
            .field("eliminated", &self.passes.eliminated)
            .field("replaced", &self.passes.replaced)
            .field("corrected_kernel", &self.correction.kernel)
            .field("corrected_fraction", &self.correction.fraction)
            .field("corrected_integer", &self.correction.integer)
            .field("widened_kernel", &self.widened.kernel)
            .field("widened_fraction", &self.widened.fraction)
            .field("widened_integer", &self.widened.integer);
        if [self.root.verified, self.root.projected, self.root.shifted]
            .iter()
            .any(|&count| count != 0)
        {
            shown
                .field("verified", &self.root.verified)
                .field("projected", &self.root.projected)
                .field("shifted", &self.root.shifted);
        }
        shown.field("by_purpose", &self.linear.by_purpose).finish()
    }
}

/// Detailed observational diagnostics, hidden-violation statistics, and retry metrics.
///
/// Purely observational telemetry recorded alongside [`crate::counter::Counters`]; no solver
/// search decision reads these measurements.
pub mod diagnostics {
    use crate::bound::{evaluation, proof::shift};
    use crate::counter;

    /// Detailed solver measurements recorded alongside [`crate::counter::Counters`].
    ///
    /// Everything in [`Diagnostics`] is purely observational; no pivot, bound, or certificate
    /// decision reads it. Read via [`crate::session::Session::diagnostics`].
    #[must_use]
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Diagnostics {
        /// Matrix factorization, pivot update, and degeneracy measurements.
        pub algebra: AlgebraDiagnostics,
        /// Steepest-edge pricing update and weight clamping measurements.
        pub pricing: PricingDiagnostics,
        /// Leaving-row weight estimate quality and Devex pricing measurements.
        pub devex: DevexDiagnostics,
        /// Dual ratio test, CHUZR/CHUZC ties, sampling, and perturbation check counts.
        pub search: SearchDiagnostics,
        /// Exact free-column correction and root-bound shift outcome counts.
        pub exact: ExactDiagnostics,
        /// Pivot-path digest and distribution histograms.
        pub trace: TraceHistograms,
        /// Measurements of reduced costs hidden by objective scaling at candidate optima.
        pub hidden: Hidden,
        /// Measurements of lowered-exponent retry solves after model-unit reduced-cost failures.
        pub retried: Retried,
    }

    /// Matrix factorization, elimination, and pivot-update diagnostics.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct AlgebraDiagnostics {
        /// Pivot-row entries read and breakpoint candidates retained by the ratio test (CHUZC).
        pub chuzc: u64,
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
        /// Variables swept to anchor the objective used for degenerate-pivot counting.
        pub anchor: u64,
        /// Pivots whose dual objective gain fell within the degeneracy tolerance of zero.
        pub degenerate_pivots: u64,
    }

    /// Steepest-edge weight update and clamping diagnostics.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct PricingDiagnostics {
        /// Steepest-edge weights rewritten during pivot updates.
        pub dse_update: u64,
        /// Pricing weight updates that fell below the weight floor before clamping.
        pub floor_binds: u64,
        /// Pricing weight updates that produced `NaN` before clamping.
        pub nan_weights: u64,
        /// Pricing weight updates that produced an infinity before clamping.
        pub infinite_weights: u64,
        /// Pricing weight updates that exceeded the weight ceiling (`2^1000`) before clamping.
        pub above_ceiling: u64,
        /// Entries of `rho_r` summed while refreshing the leaving row's steepest-edge weight.
        pub refresh: u64,
        /// Finite pricing weights clamped to the floor or ceiling across all weight writes.
        pub clamped: u64,
        /// Non-finite (`NaN` or infinite) pricing weights reset to `1.0` across all weight writes.
        pub non_finite_reset: u64,
    }

    /// Leaving-row weight accuracy and Devex framework diagnostics.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DevexDiagnostics {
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
        /// Switches from Devex back to steepest-edge weights (work-account switches and recalls).
        pub dse_switches: u64,
        /// Switches back to steepest edge triggered by the Devex stall guard.
        pub devex_recalls: u64,
    }

    /// Ratio-test, selection-tie, weight-sampling, and perturbation-check diagnostics.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct SearchDiagnostics {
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
        /// Basis positions whose exact weight was measured by unbiased sampling.
        pub sampled: u64,
        /// BTRAN work and entries summed for sampled exact-weight diagnostics.
        pub sample: u64,
        /// Variables swept to verify reduced-cost signs after mid-solve perturbation spread changes.
        pub perturbation_checks: u64,
    }

    /// Exact free-column correction and root-bound shift outcome counts.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct ExactDiagnostics {
        /// Exact safe-bound evaluations that attempted free-column multiplier correction.
        pub corrections_tried: u64,
        /// Free-column corrections that produced a valid exact bound.
        pub corrections_applied: u64,
        /// Free-column corrections that were refused (leaving the bound at `-∞`).
        pub corrections_refused: u64,
        /// Root-bound shift requests attempted via [`crate::session::Session::root_bound`].
        pub shifts_tried: u64,
        /// Root-bound shift requests that produced a valid exact bound.
        pub shifts_applied: u64,
        /// Root-bound shifts declined because the interior dual point failed exact verification.
        pub shifts_unverified: u64,
        /// Root-bound shifts declined because the dual contains implied equalities.
        pub shifts_implied: u64,
        /// Root-bound shifts declined because projection or shifting failed.
        pub shifts_refused: u64,
    }

    /// Pivot-path digest and observational exponent/magnitude histograms.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct TraceHistograms {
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
    }

    impl AlgebraDiagnostics {
        fn absorb(&mut self, other: &AlgebraDiagnostics) {
            let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
            add(&mut self.chuzc, other.chuzc);
            add(&mut self.factor, other.factor);
            add(&mut self.eliminated, other.eliminated);
            add(&mut self.replaced, other.replaced);
            add(&mut self.primal_update, other.primal_update);
            add(&mut self.dual_update, other.dual_update);
            add(&mut self.anchor, other.anchor);
            add(&mut self.degenerate_pivots, other.degenerate_pivots);
        }
    }

    impl PricingDiagnostics {
        fn absorb(&mut self, other: &PricingDiagnostics) {
            let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
            add(&mut self.dse_update, other.dse_update);
            add(&mut self.floor_binds, other.floor_binds);
            add(&mut self.nan_weights, other.nan_weights);
            add(&mut self.infinite_weights, other.infinite_weights);
            add(&mut self.above_ceiling, other.above_ceiling);
            add(&mut self.refresh, other.refresh);
            add(&mut self.clamped, other.clamped);
            add(&mut self.non_finite_reset, other.non_finite_reset);
        }
    }

    impl DevexDiagnostics {
        fn absorb(&mut self, other: &DevexDiagnostics) {
            let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
            add(&mut self.leaving_low, other.leaving_low);
            add(&mut self.leaving_high, other.leaving_high);
            add(&mut self.devex, other.devex);
            add(&mut self.devex_pivots, other.devex_pivots);
            add(&mut self.framework_starts, other.framework_starts);
            add(&mut self.devex_switches, other.devex_switches);
            add(&mut self.dse_switches, other.dse_switches);
            add(&mut self.devex_recalls, other.devex_recalls);
        }
    }

    impl SearchDiagnostics {
        fn absorb(&mut self, other: &SearchDiagnostics) {
            let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
            add(&mut self.ratio_tests, other.ratio_tests);
            add(&mut self.groups_passed, other.groups_passed);
            add(&mut self.wide_box_walks, other.wide_box_walks);
            add(&mut self.chuzr_ties, other.chuzr_ties);
            add(&mut self.chuzc_ties, other.chuzc_ties);
            add(&mut self.sampled, other.sampled);
            add(&mut self.sample, other.sample);
            add(&mut self.perturbation_checks, other.perturbation_checks);
        }
    }

    impl ExactDiagnostics {
        fn absorb(&mut self, other: &ExactDiagnostics) {
            let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
            add(&mut self.corrections_tried, other.corrections_tried);
            add(&mut self.corrections_applied, other.corrections_applied);
            add(&mut self.corrections_refused, other.corrections_refused);
            add(&mut self.shifts_tried, other.shifts_tried);
            add(&mut self.shifts_applied, other.shifts_applied);
            add(&mut self.shifts_unverified, other.shifts_unverified);
            add(&mut self.shifts_implied, other.shifts_implied);
            add(&mut self.shifts_refused, other.shifts_refused);
        }
    }

    impl TraceHistograms {
        fn absorb(&mut self, other: &TraceHistograms) {
            // The digest runs on across drains, so the latest is the whole path's.
            self.path = other.path;
            self.alpha.absorb(&other.alpha);
            self.infeasible.absorb(&other.infeasible);
            self.leaving_error.absorb(&other.leaving_error);
            self.sample_error.absorb(&other.sample_error);
        }
    }

    impl Diagnostics {
        /// Merges `other`'s measurements into `self`, summing counts and histograms saturatingly and
        /// taking `other.trace.path` as the latest path digest.
        pub fn absorb(&mut self, other: &Diagnostics) {
            self.algebra.absorb(&other.algebra);
            self.pricing.absorb(&other.pricing);
            self.devex.absorb(&other.devex);
            self.search.absorb(&other.search);
            self.exact.absorb(&other.exact);
            self.trace.absorb(&other.trace);
            self.hidden.absorb(&other.hidden);
            self.retried.absorb(&other.retried);
        }

        // An exact bound's evaluation, as the counters read it: a correction tried is counted with
        // its outcome.
        pub(crate) fn read(&mut self, reading: evaluation::Reading) {
            let add = |total: &mut u64| *total = total.saturating_add(1);
            match reading {
                evaluation::Reading::Corrected(_) => {
                    add(&mut self.exact.corrections_tried);
                    add(&mut self.exact.corrections_applied);
                }
                evaluation::Reading::Refused => {
                    add(&mut self.exact.corrections_tried);
                    add(&mut self.exact.corrections_refused);
                }
                evaluation::Reading::Value(_)
                | evaluation::Reading::Overflow
                | evaluation::Reading::Unbounded => {}
            }
        }

        // A root request's shift, counted with its outcome.
        pub(crate) fn shifted(&mut self, outcome: Result<(), shift::Declined>) {
            let add = |total: &mut u64| *total = total.saturating_add(1);
            add(&mut self.exact.shifts_tried);
            match outcome {
                Ok(()) => add(&mut self.exact.shifts_applied),
                Err(shift::Declined::Unverified) => add(&mut self.exact.shifts_unverified),
                Err(shift::Declined::Implied) => add(&mut self.exact.shifts_implied),
                Err(shift::Declined::Unprojected | shift::Declined::Unshifted) => {
                    add(&mut self.exact.shifts_refused);
                }
            }
        }

        /// Returns the saturating sum of secondary work components (`chuzc + dse_update + devex +
        /// factor + primal_update + dual_update`).
        pub fn work(&self) -> u64 {
            self.algebra
                .chuzc
                .saturating_add(self.pricing.dse_update)
                .saturating_add(self.devex.devex)
                .saturating_add(self.algebra.factor)
                .saturating_add(self.algebra.primal_update)
                .saturating_add(self.algebra.dual_update)
        }
    }

    /// Measurements recorded when checking non-fixed nonbasic reduced costs in model units at
    /// candidate optima whose objective scaling exponent exceeds the model's least exponent.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Hidden {
        /// Counts of optima checked, skipped, read, and failed.
        pub counts: HiddenCounts,
        /// Classification of failed optima and failing variables.
        pub classification: HiddenClassification,
        /// Bit pattern of the largest failing `|d_j|` observed and its hiding factor.
        pub max_violation: HiddenMaxViolation,
        /// Exponent distributions of hidden-violation checks.
        pub exponents: HiddenExponents,
    }

    /// Candidate-optimum check counts in [`Hidden`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct HiddenCounts {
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
        /// Failed optima where every violation was explained by rounding error, so the optimum stood.
        pub quiet: u64,
    }

    /// Breakdown of failed reduced-cost checks and failing variables in [`Hidden`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct HiddenClassification {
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
        /// Total failing non-fixed nonbasic variables observed across failed optima.
        pub failing: u64,
        /// Failing variables whose model-unit box width reached at least `2^WIDE_FLIP_EXPONENT`.
        pub wide: u64,
    }

    /// Largest observed model-unit reduced-cost violation and its hiding factor in [`Hidden`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct HiddenMaxViolation {
        /// IEEE 754 bit pattern of the largest failing `|d_j|` observed in model units.
        pub largest: u64,
        /// IEEE 754 bit pattern of the hiding factor associated with `largest`.
        pub largest_hiding: u64,
    }

    /// Exponent distributions recorded by [`Hidden`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct HiddenExponents {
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
        /// Binary exponent (`33`) at which a variable box is classified as a wide flip in
        /// [`HiddenClassification::wide`].
        pub const WIDE_FLIP_EXPONENT: i32 = 33;

        /// Merges `other`'s measurements into `self`, keeping the maximum `(largest, largest_hiding)`
        /// pair.
        pub fn absorb(&mut self, other: &Hidden) {
            let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
            add(&mut self.counts.skipped, other.counts.skipped);
            add(&mut self.counts.checked, other.counts.checked);
            add(&mut self.counts.read, other.counts.read);
            add(&mut self.counts.carried, other.counts.carried);
            add(&mut self.counts.failed, other.counts.failed);
            add(&mut self.counts.quiet, other.counts.quiet);
            add(&mut self.classification.slack, other.classification.slack);
            add(&mut self.classification.beyond, other.classification.beyond);
            add(
                &mut self.classification.carried_failed,
                other.classification.carried_failed,
            );
            add(&mut self.classification.noise, other.classification.noise);
            add(
                &mut self.classification.failing,
                other.classification.failing,
            );
            add(&mut self.classification.wide, other.classification.wide);
            // The pair stays the largest one's, whichever drain it came from.
            if other.max_violation.largest > self.max_violation.largest {
                self.max_violation = other.max_violation;
            }
            self.exponents.objective.absorb(&other.exponents.objective);
            self.exponents.least.absorb(&other.exponents.least);
            self.exponents.hiding.absorb(&other.exponents.hiding);
            self.exponents.lowered.absorb(&other.exponents.lowered);
            self.exponents.margin.absorb(&other.exponents.margin);
            self.exponents
                .lowered_margin
                .absorb(&other.exponents.lowered_margin);
        }
    }

    /// Measurements of solves that lowered the objective scaling exponent and pivoted on after a
    /// candidate optimum failed the model-unit reduced-cost check.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Retried {
        /// Retry solve, round, pivot, and recheck totals.
        pub summary: RetrySummary,
        /// Retried solves that finished with an LP resolution.
        pub resolved: RetryResolved,
        /// Retried solves that stopped due to budget, exhaustion, or numerical trouble.
        pub stopped: RetryStopped,
    }

    /// Summary retry counts in [`Retried`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct RetrySummary {
        /// Solves that entered at least one lowered-exponent retry round.
        pub solves: u64,
        /// Total lowered-exponent retry rounds started across solves.
        pub rounds: u64,
        /// Total pivots executed while at a lowered objective exponent.
        pub pivots: u64,
        /// Carried-iterate optima whose reduced costs were recomputed and rechecked after failing.
        pub rechecked: u64,
    }

    /// Resolved retry outcomes in [`Retried`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct RetryResolved {
        /// Retried solves that finished [`crate::solve::Outcome::Optimal`].
        pub optimal: u64,
        /// Retried solves that finished [`crate::solve::Outcome::Infeasible`].
        pub infeasible: u64,
        /// Retried solves that finished [`crate::solve::Outcome::Cutoff`].
        pub cutoff: u64,
    }

    /// Unsolved retry termination counts in [`Retried`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct RetryStopped {
        /// Retried solves that exhausted their retry pivot allowance.
        pub capped: u64,
        /// Retried solves that had no lower objective exponent left to try.
        pub exhausted: u64,
        /// Retried solves that ended in [`crate::solve::Trouble::Vertex`].
        pub vertex: u64,
        /// Retried solves that ended in another numerical trouble.
        pub troubled: u64,
    }

    /// Whether a lowered-exponent retry round is the first in a solve or a continuation.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum RetryRound {
        First,
        Subsequent,
    }

    /// Whether a retry solve stopped inside its allowance or hit its cap.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum RetryBudget {
        WithinCap,
        Exhausted,
    }

    impl Retried {
        /// Adds `other`'s retry counters into `self` using saturating arithmetic.
        pub fn absorb(&mut self, other: &Retried) {
            let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
            add(&mut self.summary.solves, other.summary.solves);
            add(&mut self.summary.rounds, other.summary.rounds);
            add(&mut self.summary.pivots, other.summary.pivots);
            add(&mut self.summary.rechecked, other.summary.rechecked);
            add(&mut self.resolved.optimal, other.resolved.optimal);
            add(&mut self.resolved.infeasible, other.resolved.infeasible);
            add(&mut self.resolved.cutoff, other.resolved.cutoff);
            add(&mut self.stopped.capped, other.stopped.capped);
            add(&mut self.stopped.exhausted, other.stopped.exhausted);
            add(&mut self.stopped.vertex, other.stopped.vertex);
            add(&mut self.stopped.troubled, other.stopped.troubled);
        }

        pub(crate) fn round(&mut self, round: RetryRound) {
            let add = |total: &mut u64| *total = total.saturating_add(1);
            if round == RetryRound::First {
                add(&mut self.summary.solves);
            }
            add(&mut self.summary.rounds);
        }

        pub(crate) fn rechecked(&mut self) {
            self.summary.rechecked = self.summary.rechecked.saturating_add(1);
        }

        pub(crate) fn ended(&mut self, ending: Ending, pivots: u64) {
            self.summary.pivots = self.summary.pivots.saturating_add(pivots);
            let count = match ending {
                Ending::Optimal => &mut self.resolved.optimal,
                Ending::Infeasible => &mut self.resolved.infeasible,
                Ending::Cutoff => &mut self.resolved.cutoff,
                Ending::Capped => &mut self.stopped.capped,
                Ending::Exhausted => &mut self.stopped.exhausted,
                Ending::Vertex => &mut self.stopped.vertex,
                Ending::Troubled => &mut self.stopped.troubled,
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
        pub(crate) fn capped(self, budget: RetryBudget) -> Ending {
            match self {
                Ending::Exhausted if budget == RetryBudget::Exhausted => Ending::Capped,
                ending => ending,
            }
        }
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
        let part = |largest: f64, hiding: f64, failed: u64| counter::diagnostics::Hidden {
            counts: counter::diagnostics::HiddenCounts {
                failed,
                ..counter::diagnostics::HiddenCounts::default()
            },
            max_violation: counter::diagnostics::HiddenMaxViolation {
                largest: largest.to_bits(),
                largest_hiding: hiding.to_bits(),
            },
            ..counter::diagnostics::Hidden::default()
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
        assert_eq!(left.counts.failed, 7);
        assert_eq!(f64::from_bits(left.max_violation.largest), 5.0);
        assert_eq!(f64::from_bits(left.max_violation.largest_hiding), 4.0);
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
