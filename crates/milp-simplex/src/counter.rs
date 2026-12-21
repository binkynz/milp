//! Deterministic work counters, refactorization tallies, touched-entry accounts, and histograms.
//!
//! Count deterministic solver events, passes, solve-purpose splits, histograms and exponent buckets
//! without reading a clock.

pub mod diagnostics;
mod touched;

pub(crate) use self::touched::ClockWorkDeltas;
pub use self::touched::{
    Btran, Ftran, LinearTouched, PassTouched, Purposes, RootTouched, Touched, WidthTouched,
};
use crate::bound::{effort, evaluation};
use crate::factor::policy as factor_policy;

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
