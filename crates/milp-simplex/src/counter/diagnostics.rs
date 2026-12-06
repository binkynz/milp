//! Detailed observational diagnostics, hidden-violation statistics, and retry metrics.
//!
//! Purely observational telemetry recorded alongside [`crate::counter::Counters`]; no solver
//! search decision reads these measurements.

use crate::bound::{evaluation, shift};
use crate::counter;

/// Detailed solver measurements recorded alongside [`crate::counter::Counters`].
///
/// Everything in [`Diagnostics`] is purely observational; no pivot, bound, or certificate
/// decision reads it. Read via [`crate::engine::Engine::diagnostics`].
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
    /// Retried solves that finished [`crate::outcome::Outcome::Optimal`].
    pub optimal: u64,
    /// Retried solves that finished [`crate::outcome::Outcome::Infeasible`].
    pub infeasible: u64,
    /// Retried solves that finished [`crate::outcome::Outcome::Cutoff`].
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
    /// Retried solves that ended in [`crate::outcome::Trouble::Vertex`].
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
