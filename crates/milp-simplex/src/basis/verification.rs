//! Shared terminal certification helpers for dual and primal simplex solves.
//!
//! Houses model-unit unscaled optimality checks (`Unscaled`), lowered objective-exponent retry
//! accounting with weak-duality bound retention (`Retry`, `Held`), strict tolerance escalation
//! (`Strictness`), and finite-steering outward bound retreat and surrogate settlement
//! (`retreat_steering`, `settle_steered`) so both simplex engines certify vertices identically.
//!
//! # References
//!
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - Arnold Neumaier, Oleg Shcherbina (2004). Safe bounds in linear and mixed-integer linear programming. Mathematical Programming 99(2):283-296.

use std::cmp::Ordering;

use milp_exact::value;

use crate::cert as certificate;
use crate::counter::diagnostics as counter_diag;
use crate::index::Key as _;
use crate::state::{domain, partition};
use crate::{counter, model, policy, scale, session, slot, solve, state};

/// Origin of the iterate read by the unscaled model-unit reduced-cost check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CarryOrigin {
    Full,
    Carried,
}

/// Which primal/dual tolerance a solve applies. Starts `Loose`; an optimum whose vertex failed its
/// exact check escalates to `Strict`, and if nonbasics rest on single steering stand-in sides with
/// favorable opposite reduced costs, one `Retreated` pass moves them to their finite bounds before
/// concluding surrogate optimality or trouble.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Strictness {
    #[default]
    Loose,
    Strict,
    Retreated,
}

impl Strictness {
    pub(crate) fn allowance(self, tolerance: f64) -> domain::Allowance {
        match self {
            Strictness::Loose => domain::Allowance::Loose(tolerance),
            Strictness::Strict | Strictness::Retreated => domain::Allowance::Strict(tolerance),
        }
    }
}

/// Where an optimum's exact vertex check leads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Settlement {
    /// Pivot on from the recomputed iterate.
    Continue,
    /// Settle the optimum: its vertex passed, or rests on a stand-in pushed outward.
    Settled,
    Stop(solve::Cause),
}

/// Settles a failed vertex if some nonbasic rests on a stand-in side in force whose reduced cost
/// pushes it outward beyond `dual_tolerance`; otherwise returns numerical vertex trouble.
pub(crate) fn settle_steered(
    model: &model::Model,
    state: &state::State,
    dual_tolerance: f64,
) -> Result<Settlement, session::InvariantError> {
    if model.steered() {
        for slot in 0..state.partition().vars() {
            let var = slot::Var::from_slot(slot);
            let steering = match model.bounds(var) {
                Some(built) => model
                    .steering_of(var)
                    .in_force(built, state.domain().bounds(var)?),
                None => model.steering_of(var),
            };
            let reduced = state.price().reduced(var)?;
            let outward = match state.partition().status(var)? {
                partition::Status::Lower => {
                    steering.lower.is_steering() && reduced > dual_tolerance
                }
                partition::Status::Upper => {
                    steering.upper.is_steering() && reduced < -dual_tolerance
                }
                partition::Status::Basic(_) => false,
            };
            if outward {
                return Ok(Settlement::Settled);
            }
        }
    }
    Ok(Settlement::Stop(solve::Cause::Numerical(
        solve::Trouble::Vertex,
    )))
}

/// Retreats nonbasic variables resting on single steering stand-in bounds with reduced costs
/// permitting motion to their opposite finite owned bound so 53-bit stand-in cancellation does not
/// mask a valid vertex.
pub(crate) fn retreat_steering(
    model: &model::Model,
    state: &mut state::State,
    dual_tolerance: f64,
) -> Result<u32, session::InvariantError> {
    if !model.steered() {
        return Ok(0);
    }

    let mut retreated: u32 = 0;
    for slot in 0..state.partition().vars() {
        let var = slot::Var::from_slot(slot);
        if state.domain().fixed(var)? || state.rows().saved(var).is_some() {
            continue;
        }
        let status = state.partition().status(var)?;
        let Some(built) = model.bounds(var) else {
            continue;
        };
        let now = state.domain().bounds(var)?;
        let steering = model.steering_of(var).in_force(built, now);
        let reduced = state.price().reduced(var)?;
        let opposite = match (
            status,
            steering.lower.is_steering(),
            steering.upper.is_steering(),
        ) {
            (partition::Status::Lower, true, false) if reduced <= dual_tolerance => {
                Some(partition::Status::Upper)
            }
            (partition::Status::Upper, false, true) if reduced >= -dual_tolerance => {
                Some(partition::Status::Lower)
            }
            _ => None,
        };
        if let Some(side) = opposite {
            state.placement().rest(var, side)?;
            retreated = retreated.saturating_add(1);
        }
    }
    Ok(retreated)
}

/// Tracks objective-exponent retries when reduced costs fail in unscaled model units.
///
/// Every solve starts idle, counting its pivots across continuations; the first optimum whose
/// reduced costs fail in model units starts the retry, whose rounds together may spend
/// `RETRY_FLOOR` pivots plus one in `RETRY_SHARE` of the pivots made before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Retry {
    Idle {
        pivots: u64,
    },
    Active {
        exponent: i32,
        used: u64,
        allowance: u64,
    },
}

impl Default for Retry {
    fn default() -> Retry {
        Retry::Idle { pivots: 0 }
    }
}

impl Retry {
    /// The exponent in force while the retry is active.
    pub(crate) fn exponent(self) -> Option<i32> {
        match self {
            Retry::Idle { .. } => None,
            Retry::Active { exponent, .. } => Some(exponent),
        }
    }

    /// A round at `exponent`; the first one sets the allowance.
    pub(crate) fn round(self, exponent: i32) -> Retry {
        match self {
            Retry::Idle { pivots } => Retry::Active {
                exponent,
                used: 0,
                allowance: policy::RETRY_FLOOR.saturating_add(pivots / policy::RETRY_SHARE),
            },
            Retry::Active {
                used, allowance, ..
            } => Retry::Active {
                exponent,
                used,
                allowance,
            },
        }
    }

    /// `made` more pivots.
    pub(crate) fn pivoted(self, made: u64) -> Retry {
        match self {
            Retry::Idle { pivots } => Retry::Idle {
                pivots: pivots.saturating_add(made),
            },
            Retry::Active {
                exponent,
                used,
                allowance,
            } => Retry::Active {
                exponent,
                used: used.saturating_add(made),
                allowance,
            },
        }
    }

    /// The pivots the rounds made, `made` more included.
    pub(crate) fn used(self, made: u64) -> u64 {
        match self {
            Retry::Idle { .. } => 0,
            Retry::Active { used, .. } => used.saturating_add(made),
        }
    }

    /// Whether the rounds spent their allowance, `made` more pivots included.
    pub(crate) fn capped(self, made: u64) -> bool {
        match self {
            Retry::Idle { .. } => false,
            Retry::Active { allowance, .. } => self.used(made) >= allowance,
        }
    }

    /// An active retry with no pivots left, for a test that must reach the cap.
    #[cfg(test)]
    pub(crate) fn spent(self) -> Retry {
        match self {
            Retry::Idle { .. } => self,
            Retry::Active { exponent, used, .. } => Retry::Active {
                exponent,
                used,
                allowance: used,
            },
        }
    }

    /// A continued solve goes back to the lowered exponent its last chunk left at.
    pub(crate) fn resume(self, state: &mut state::State, counters: &mut counter::Counters) {
        if let Some(exponent) = self.exponent() {
            Retry::rescale(state, counters, exponent, Prices::Scaled);
        }
    }

    /// Leaving the solve: the active objective back at the exponent its activation chose, and `y`
    /// and `d` with it, so every reader after the solve sees the model's exponent.
    pub(crate) fn leave(self, state: &mut state::State, counters: &mut counter::Counters) {
        let activated = state.costs().activated();
        if self
            .exponent()
            .is_some_and(|exponent| exponent != activated)
        {
            Retry::rescale(state, counters, activated, Prices::Scaled);
        }
    }

    /// A cutoff in the model's units, in the scaled units of the active objective as it stands.
    pub(crate) fn scaled_cutoff(state: &state::State, cutoff: Option<i64>) -> Option<f64> {
        cutoff.map(|cutoff| cutoff as f64 * scale::Scaling::power(-state.costs().exponent()))
    }

    /// The active objective at `2^-exponent` from whichever exponent it is at, and `y` and `d`
    /// scaled with it unless they are about to be recomputed; every pass is counted.
    pub(crate) fn rescale(
        state: &mut state::State,
        counters: &mut counter::Counters,
        exponent: i32,
        prices: Prices,
    ) {
        let factor = scale::Scaling::power(state.costs().exponent().saturating_sub(exponent));
        counters.passed(state.rescale_costs(exponent));
        if prices == Prices::Scaled {
            counters.passed(state.scale_prices(factor));
        }
    }
}

/// The exact bound the first rejected optimum of a solve proved, with the boxes and rows it was
/// proved against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held {
    value: value::Value,
    binding: certificate::Binding,
}

impl Held {
    pub(crate) fn new(value: value::Value, binding: certificate::Binding) -> Held {
        Held { value, binding }
    }

    /// The held bound, when it was proved against `binding`.
    pub(crate) fn value(self, binding: certificate::Binding) -> Option<value::Value> {
        (self.binding == binding).then_some(self.value)
    }

    /// The larger of `current` and `held`, and whether the held one gave it: a current bound that
    /// ties it, or that cannot be compared exactly with it, is kept.
    pub(crate) fn better(
        current: Option<value::Value>,
        held: Option<value::Value>,
    ) -> (Option<value::Value>, bool) {
        match (current, held) {
            (_, None) => (current, false),
            (None, Some(held)) => (Some(held), true),
            (Some(current), Some(held)) => match held.compare(&current) {
                Some(Ordering::Greater) => (Some(held), true),
                _ => (Some(current), false),
            },
        }
    }
}

/// What a rescale of the active objective does with `y` and `d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prices {
    Scaled,
    Recomputed,
}

/// Check an accepted optimum's reduced costs in model units where the objective's exponent can hide
/// them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Unscaled {
    measured: counter_diag::Hidden,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetryPass {
    Initial,
    Retrying,
}

impl Unscaled {
    /// Checks non-fixed nonbasic reduced costs in model units `d_j = d̃_j · 2^(s - p)`.
    pub(crate) fn check(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
        tolerance: f64,
        origin: CarryOrigin,
        retry_pass: RetryPass,
    ) -> Result<Ruling, session::InvariantError> {
        let add = |total: &mut u64| *total = total.saturating_add(1);
        let (exponent, least) = (state.costs().exponent(), scaling.least());
        let measured = &mut self.measured;
        measured.exponents.objective.record(exponent);
        measured.exponents.least.record(least);
        if exponent <= least && retry_pass == RetryPass::Initial {
            add(&mut measured.counts.skipped);
            return Ok(Ruling::Optimal);
        }

        add(&mut measured.counts.checked);
        measured.counts.read = measured
            .counts
            .read
            .saturating_add(u64::from(state.partition().vars()));
        let carried = origin == CarryOrigin::Carried;
        if carried {
            add(&mut measured.counts.carried);
        }
        let largest_cost = state.costs().largest();
        let margin = Unscaled::margin(tolerance, largest_cost);
        measured.exponents.margin.record(margin);

        let wide = scale::Scaling::power(counter_diag::Hidden::WIDE_FLIP_EXPONENT);
        let floor = Unscaled::ulp(largest_cost);
        let found = Finding::of(state, scaling, exponent, tolerance, (wide, floor))?;
        measured.counts.read = measured.counts.read.saturating_add(found.read);
        if !found.failed() {
            return Ok(Ruling::Optimal);
        }
        add(&mut measured.counts.failed);
        if found.scaled.largest > tolerance {
            add(&mut measured.classification.beyond);
        } else {
            add(&mut measured.classification.slack);
        }
        if carried {
            add(&mut measured.classification.carried_failed);
        }
        if found.scaled.largest < Unscaled::ulp(largest_cost) {
            add(&mut measured.classification.noise);
        }
        if !found.acts() {
            add(&mut measured.counts.quiet);
        }
        measured.classification.failing = measured
            .classification
            .failing
            .saturating_add(found.counts.failing);
        measured.classification.wide = measured
            .classification
            .wide
            .saturating_add(found.counts.wide);
        if found.largest.value.to_bits() > measured.max_violation.largest {
            measured.max_violation.largest = found.largest.value.to_bits();
            measured.max_violation.largest_hiding = found.largest.hiding.to_bits();
        }
        measured
            .exponents
            .hiding
            .record(Finding::exponent_of(found.largest.hiding));
        let recorded = found.lowered_all(exponent, least, tolerance);
        measured.exponents.lowered.record(recorded);
        measured
            .exponents
            .lowered_margin
            .record(margin.saturating_sub(exponent.saturating_sub(recorded)));
        if !found.acts() {
            return Ok(Ruling::Optimal);
        }

        let lowered = found.lowered(exponent, least, tolerance);
        let safe_drop = margin.saturating_sub(4).max(1);
        let clamped = lowered.max(exponent.saturating_sub(safe_drop));
        Ok(if carried {
            Ruling::Recheck
        } else if clamped < exponent && margin > 2 {
            Ruling::Retry(clamped)
        } else {
            Ruling::Exhausted
        })
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        diagnostics.hidden.absorb(&self.measured);
        self.measured = counter_diag::Hidden::default();
    }

    /// The tolerance's binary exponent less that of `ulp(cost)`, `ulp(c) = 2^(floor(log2 c) - 52)`.
    fn margin(tolerance: f64, cost: f64) -> i32 {
        Finding::exponent_of(tolerance)
            .saturating_sub(Finding::exponent_of(cost))
            .saturating_add(52)
    }

    fn ulp(cost: f64) -> f64 {
        scale::Scaling::power(Finding::exponent_of(cost).saturating_sub(52))
    }
}

/// Per-variable threshold consistency helper during active model-unit retry rounds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RetryDualGuard<'a> {
    scaling: &'a scale::Scaling,
    power: f64,
    ulp_floor: f64,
}

impl<'a> RetryDualGuard<'a> {
    /// Captures active working-objective exponent, scaling factors, and largest-cost ULP floor.
    pub(crate) fn new(state: &state::State, scaling: &'a scale::Scaling) -> RetryDualGuard<'a> {
        let exponent = state.costs().exponent();
        let largest_cost = state.costs().largest();
        RetryDualGuard {
            scaling,
            power: scale::Scaling::power(exponent),
            ulp_floor: Unscaled::ulp(largest_cost),
        }
    }

    /// Scaled dual threshold below which `var` also satisfies unscaled model-unit `base_tol`.
    #[inline]
    pub(crate) fn effective_tolerance(self, var: slot::Var, base_tol: f64) -> f64 {
        let hiding = (self.power * self.scaling.box_factor(var)).max(1.0);
        (base_tol / hiding).max(self.ulp_floor).min(base_tol)
    }

    /// Confirms `scaled_viol` is genuine dual violation rather than IEEE-754 dot-product rounding.
    pub(crate) fn is_acting(
        self,
        state: &state::State,
        var: slot::Var,
        scaled_viol: f64,
    ) -> Result<bool, session::InvariantError> {
        if scaled_viol < self.ulp_floor {
            return Ok(false);
        }
        let rounding = Finding::rounding(state, self.scaling, var)?;
        Ok(scaled_viol >= Finding::ROUNDING_ALLOWANCE * rounding.0)
    }
}

/// What the model-unit dual check rules at an optimum whose vertex passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ruling {
    Optimal,
    Recheck,
    Retry(i32),
    Exhausted,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FailureCounts {
    failing: u64,
    wide: u64,
    acting: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct LargestFailure {
    value: f64,
    hiding: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct ScaledExtremes {
    least: f64,
    largest: f64,
    least_acting: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Finding {
    counts: FailureCounts,
    largest: LargestFailure,
    scaled: ScaledExtremes,
    read: u64,
}

impl Finding {
    const ROUNDING_ALLOWANCE: f64 = 1_048_576.0;

    fn of(
        state: &state::State,
        scaling: &scale::Scaling,
        exponent: i32,
        tolerance: f64,
        (wide, floor): (f64, f64),
    ) -> Result<Finding, session::InvariantError> {
        let (partition, domain, price) = (state.partition(), state.domain(), state.price());
        let power = scale::Scaling::power(exponent);
        let mut finding = Finding {
            scaled: ScaledExtremes {
                least: f64::INFINITY,
                largest: 0.0,
                least_acting: f64::INFINITY,
            },
            ..Finding::default()
        };

        for slot in 0..partition.vars() {
            let var = slot::Var::from_slot(slot);
            let status = partition.status(var)?;
            if matches!(status, partition::Status::Basic(_)) || domain.fixed(var)? {
                continue;
            }
            let scaled = price.reduced(var)?;
            let factor = scaling.box_factor(var);
            let hiding = power * factor;
            let d = scaled * hiding;
            let failing = match status {
                partition::Status::Lower => d < -tolerance,
                partition::Status::Upper => d > tolerance,
                partition::Status::Basic(_) => false,
            };
            if !failing {
                continue;
            }

            finding.counts.failing = finding.counts.failing.saturating_add(1);
            let (lower, upper) = domain.get(var)?;
            if (upper - lower) / factor >= wide {
                finding.counts.wide = finding.counts.wide.saturating_add(1);
            }
            if d.abs() > finding.largest.value {
                finding.largest = LargestFailure {
                    value: d.abs(),
                    hiding,
                };
            }
            finding.scaled.least = finding.scaled.least.min(scaled.abs());
            finding.scaled.largest = finding.scaled.largest.max(scaled.abs());
            let rounding = Finding::rounding(state, scaling, var)?;
            finding.read = finding.read.saturating_add(rounding.1);
            if scaled.abs() >= floor && scaled.abs() >= Finding::ROUNDING_ALLOWANCE * rounding.0 {
                finding.counts.acting = finding.counts.acting.saturating_add(1);
                finding.scaled.least_acting = finding.scaled.least_acting.min(scaled.abs());
            }
        }
        Ok(finding)
    }

    fn rounding(
        state: &state::State,
        scaling: &scale::Scaling,
        var: slot::Var,
    ) -> Result<(f64, u64), session::InvariantError> {
        let price = state.price();
        let mut magnitude = state.costs().working(var)?.abs();
        let mut read = 0_u64;
        for (row, value) in scaling.entries(var)? {
            let y = price.dual(row).ok_or(session::InvariantError {
                at: "finding::rounding",
            })?;
            magnitude += (value * y).abs();
            read = read.saturating_add(1);
        }
        Ok((f64::EPSILON * magnitude, read))
    }

    fn failed(&self) -> bool {
        self.counts.failing > 0
    }

    fn acts(&self) -> bool {
        self.counts.acting > 0
    }

    fn lowered(&self, exponent: i32, least: i32, tolerance: f64) -> i32 {
        Finding::lowering(self.scaled.least_acting, exponent, least, tolerance)
    }

    fn lowered_all(&self, exponent: i32, least: i32, tolerance: f64) -> i32 {
        Finding::lowering(self.scaled.least, exponent, least, tolerance)
    }

    fn lowering(least_value: f64, exponent: i32, least: i32, tolerance: f64) -> i32 {
        let ratio = least_value / (2.0 * tolerance);
        let needed = exponent.saturating_add(Finding::exponent_of(ratio));

        needed.min(exponent.saturating_sub(1)).max(least)
    }

    fn exponent_of(value: f64) -> i32 {
        let biased = (value.abs().to_bits() >> 52) & 0x7ff;
        match biased {
            0 => -1075,
            0x7ff => 1024,
            _ => i32::try_from(biased).unwrap_or(1023) - 1023,
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_exact::{value, wide};

    use super as verification;
    use crate::counter::diagnostics as counter_diag;
    use crate::index::Key as _;
    use crate::model::{builder, fixture};
    use crate::policy;
    use crate::{scale, slot, state};

    const TOLERANCE: f64 = 1e-7;

    #[test]
    fn an_idle_retry_lowers_nothing_and_is_never_capped() {
        let retry = verification::Retry::default().pivoted(10);

        assert_eq!(retry.exponent(), None);
        assert_eq!(retry.used(1_000_000), 0);
        assert!(!retry.capped(u64::MAX));
    }

    #[test]
    fn the_rounds_share_one_allowance_set_by_the_pivots_before_the_first() {
        let before = 64 * policy::RETRY_SHARE;
        let retry = verification::Retry::default()
            .pivoted(before - 1)
            .pivoted(1)
            .round(20);
        let allowance = policy::RETRY_FLOOR + 64;

        assert_eq!(retry.exponent(), Some(20));
        assert!(!retry.capped(allowance - 1));
        assert!(retry.capped(allowance));

        let again = retry.pivoted(5).round(17);
        assert_eq!(again.exponent(), Some(17));
        assert_eq!(again.used(0), 5);
        assert!(!again.capped(allowance - 6));
        assert!(again.capped(allowance - 5));
    }

    fn exact_val(numerator: i128, exponent: u16) -> value::Value {
        value::Value::new(wide::Wide::from_i128(numerator), exponent)
    }

    #[test]
    fn the_held_bound_wins_only_where_it_is_strictly_larger() {
        let (lower, higher) = (exact_val(-669, 0), exact_val(-1337, 1));

        assert_eq!(
            verification::Held::better(Some(lower), None),
            (Some(lower), false)
        );
        assert_eq!(verification::Held::better(None, None), (None, false));
        assert_eq!(
            verification::Held::better(None, Some(lower)),
            (Some(lower), true)
        );
        assert_eq!(
            verification::Held::better(Some(lower), Some(higher)),
            (Some(higher), true)
        );
        assert_eq!(
            verification::Held::better(Some(higher), Some(lower)),
            (Some(higher), false)
        );
        assert_eq!(
            verification::Held::better(Some(exact_val(-1338, 1)), Some(lower)),
            (Some(exact_val(-1338, 1)), false)
        );
    }

    fn priced(cost: i64) -> (state::State, scale::Scaling) {
        let mut builder = builder::Builder::new();
        let columns: Vec<_> = [
            fixture::bounds(0, 1),
            fixture::bounds(0, 1),
            fixture::bounds(0, 1),
            fixture::bounds(0, 0),
        ]
        .into_iter()
        .map(|bounds| builder.column(bounds).unwrap())
        .collect();
        builder
            .row(
                fixture::terms(columns.iter().map(|&column| (column, 1))),
                fixture::between(0, 3),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms(
                columns.iter().copied().zip([cost, -1, 1, 1]),
            ))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let state = state::State::slack(&model, &scaling);

        (state, scaling)
    }

    fn slack_prices(state: &mut state::State) {
        for slot in 0..4 {
            let var = slot::Var::from_slot(slot);
            let cost = state.costs().base(var).unwrap();
            state.set_reduced(var, cost).unwrap();
        }
    }

    fn observed(cost: i64, origin: verification::CarryOrigin) -> counter_diag::Hidden {
        let (mut state, scaling) = priced(cost);
        slack_prices(&mut state);
        let mut unscaled = verification::Unscaled::default();
        unscaled
            .check(
                &state,
                &scaling,
                TOLERANCE,
                origin,
                verification::RetryPass::Initial,
            )
            .unwrap();
        let mut diagnostics = counter_diag::Diagnostics::default();
        unscaled.drain_into(&mut diagnostics);
        diagnostics.hidden
    }

    #[test]
    fn an_objective_exponent_at_the_least_exponent_is_skipped() {
        let hidden = observed(1000, verification::CarryOrigin::Full);

        assert_eq!((hidden.counts.skipped, hidden.counts.checked), (1, 0));
        assert_eq!(hidden.exponents.objective.counts.first().copied(), Some(1));
        assert_eq!(hidden.exponents.least.total(), 1);
    }

    #[test]
    fn a_reduced_cost_the_objective_exponent_hides_fails_in_model_units() {
        let hidden = observed(1 << 40, verification::CarryOrigin::Carried);

        assert_eq!(
            (
                hidden.counts.skipped,
                hidden.counts.checked,
                hidden.counts.carried
            ),
            (0, 1, 1)
        );
        assert_eq!(
            (
                hidden.counts.failed,
                hidden.classification.slack,
                hidden.classification.beyond
            ),
            (1, 1, 0)
        );
        assert_eq!(
            (
                hidden.classification.carried_failed,
                hidden.classification.failing,
                hidden.classification.wide
            ),
            (1, 1, 0)
        );
        assert_eq!(f64::from_bits(hidden.max_violation.largest), 1.0);
        assert_eq!(
            f64::from_bits(hidden.max_violation.largest_hiding),
            (1_u64 << 30) as f64
        );
        assert_eq!(hidden.exponents.objective.counts.get(30).copied(), Some(1));
        assert_eq!(hidden.exponents.hiding.counts.get(30).copied(), Some(1));
        assert_eq!(hidden.exponents.lowered.counts.get(22).copied(), Some(1));
        assert_eq!((hidden.classification.noise, hidden.counts.quiet), (0, 0));
    }

    #[test]
    fn a_reduced_cost_on_the_right_side_passes_whatever_its_size() {
        let (mut state, scaling) = priced(1 << 40);
        slack_prices(&mut state);
        state.set_reduced(slot::Var::from_slot(1), 1e-12).unwrap();
        let mut unscaled = verification::Unscaled::default();
        assert_eq!(
            unscaled
                .check(
                    &state,
                    &scaling,
                    TOLERANCE,
                    verification::CarryOrigin::Full,
                    verification::RetryPass::Initial,
                )
                .unwrap(),
            verification::Ruling::Optimal
        );
        let mut diagnostics = counter_diag::Diagnostics::default();
        unscaled.drain_into(&mut diagnostics);

        assert_eq!(
            (
                diagnostics.hidden.counts.checked,
                diagnostics.hidden.counts.failed
            ),
            (1, 0)
        );
        assert_eq!(diagnostics.hidden.exponents.margin.total(), 1);
    }

    #[test]
    fn the_lowered_exponent_stays_below_s_and_at_or_above_the_least_one() {
        let found = |least_scaled: f64| verification::Finding {
            counts: verification::FailureCounts {
                failing: 1,
                acting: 1,
                ..verification::FailureCounts::default()
            },
            scaled: verification::ScaledExtremes {
                least: least_scaled,
                largest: least_scaled,
                least_acting: least_scaled,
            },
            ..verification::Finding::default()
        };

        assert_eq!(
            found(scale::Scaling::power(-30)).lowered(30, 0, TOLERANCE),
            22
        );
        assert_eq!(found(1e-6).lowered(30, 0, TOLERANCE), 29);
        assert_eq!(
            found(scale::Scaling::power(-60)).lowered(30, 0, TOLERANCE),
            0
        );
        assert_eq!(
            found(scale::Scaling::power(-60)).lowered(30, -3, TOLERANCE),
            -3
        );
    }

    #[test]
    fn the_exponent_of_a_value_is_read_from_its_bits() {
        assert_eq!(verification::Finding::exponent_of(1.0), 0);
        assert_eq!(verification::Finding::exponent_of(-3.5), 1);
        assert_eq!(verification::Finding::exponent_of(0.75), -1);
        assert_eq!(verification::Finding::exponent_of(0.0), -1075);
        assert_eq!(verification::Finding::exponent_of(f64::INFINITY), 1024);
    }

    #[test]
    fn a_least_exponent_below_zero_still_checks_and_flags_a_hidden_reduced_cost() {
        let (mut state, scaling) = priced(1000);
        let scaling = scaling.with_least(-3);
        slack_prices(&mut state);
        state.set_reduced(slot::Var::from_slot(1), -2e-7).unwrap();
        let mut unscaled = verification::Unscaled::default();
        let ruling = unscaled
            .check(
                &state,
                &scaling,
                TOLERANCE,
                verification::CarryOrigin::Full,
                verification::RetryPass::Initial,
            )
            .unwrap();
        let mut diagnostics = counter_diag::Diagnostics::default();
        unscaled.drain_into(&mut diagnostics);

        assert_eq!(state.costs().exponent(), 0);
        assert_eq!(
            (
                diagnostics.hidden.counts.skipped,
                diagnostics.hidden.counts.checked
            ),
            (0, 1)
        );
        assert_eq!(diagnostics.hidden.counts.failed, 1);
        assert_eq!(ruling, verification::Ruling::Retry(-1));
    }

    #[test]
    fn the_largest_hiding_factor_multiplies_exactly() {
        let (mut state, scaling) = priced(1 << 40);
        slack_prices(&mut state);
        let wide = (f64::INFINITY, 0.0);
        state
            .set_reduced(slot::Var::from_slot(1), -f64::MIN_POSITIVE)
            .unwrap();
        let found = verification::Finding::of(&state, &scaling, 62, TOLERANCE, wide).unwrap();
        assert!(!found.failed());

        state
            .set_reduced(slot::Var::from_slot(1), -scale::Scaling::power(-40))
            .unwrap();
        let found = verification::Finding::of(&state, &scaling, 62, TOLERANCE, wide).unwrap();
        assert_eq!(found.counts.failing, 1);
        assert_eq!(found.largest.value, scale::Scaling::power(22));
        assert_eq!(found.largest.hiding, scale::Scaling::power(62));
        assert!(found.acts());
    }

    #[test]
    fn a_failing_reduced_cost_within_its_rounding_does_not_act() {
        let (mut state, scaling) = priced(1 << 40);
        slack_prices(&mut state);
        let var = slot::Var::from_slot(0);
        let cost = state.costs().base(var).unwrap();
        assert_eq!(cost, scale::Scaling::power(10));
        for slot in 1..4 {
            state.set_reduced(slot::Var::from_slot(slot), 0.0).unwrap();
        }
        state.set_reduced(var, -scale::Scaling::power(-33)).unwrap();
        let wide = (f64::INFINITY, 0.0);
        let found = verification::Finding::of(&state, &scaling, 30, TOLERANCE, wide).unwrap();
        assert_eq!(found.counts.failing, 1);
        assert!(!found.acts());
    }

    #[test]
    fn a_failure_within_its_rounding_is_counted_quiet_and_keeps_its_lowered_exponent() {
        let (mut state, scaling) = priced(1 << 40);
        slack_prices(&mut state);
        for slot in 1..4 {
            state.set_reduced(slot::Var::from_slot(slot), 0.0).unwrap();
        }
        state
            .set_reduced(slot::Var::from_slot(0), -scale::Scaling::power(-33))
            .unwrap();
        let mut unscaled = verification::Unscaled::default();
        let ruling = unscaled
            .check(
                &state,
                &scaling,
                TOLERANCE,
                verification::CarryOrigin::Full,
                verification::RetryPass::Initial,
            )
            .unwrap();
        let mut diagnostics = counter_diag::Diagnostics::default();
        unscaled.drain_into(&mut diagnostics);
        let hidden = diagnostics.hidden;

        assert_eq!(ruling, verification::Ruling::Optimal);
        assert_eq!(
            (
                hidden.counts.failed,
                hidden.classification.noise,
                hidden.counts.quiet
            ),
            (1, 0, 1)
        );
        assert_eq!(hidden.exponents.lowered.total(), 1);
        assert_eq!(hidden.exponents.lowered_margin.total(), 1);
    }

    #[test]
    fn retry_clamps_lowered_exponent_within_margin() {
        let (mut state, scaling) = priced(1 << 40);
        slack_prices(&mut state);
        for slot in 2..4 {
            state.set_reduced(slot::Var::from_slot(slot), 0.0).unwrap();
        }
        state
            .set_reduced(slot::Var::from_slot(1), -scale::Scaling::power(-39))
            .unwrap();
        let mut unscaled = verification::Unscaled::default();
        let ruling = unscaled
            .check(
                &state,
                &scaling,
                TOLERANCE,
                verification::CarryOrigin::Full,
                verification::RetryPass::Initial,
            )
            .unwrap();
        let exponent = state.costs().exponent();
        let margin = verification::Unscaled::margin(TOLERANCE, state.costs().largest());
        let expected = exponent.saturating_sub(margin.saturating_sub(4).max(1));

        assert_eq!(ruling, verification::Ruling::Retry(expected));
        assert!(expected > 0);
    }

    #[test]
    fn retry_dual_guard_matches_unscaled_rounding_threshold() {
        let (mut state, scaling) = priced(1 << 40);
        slack_prices(&mut state);
        let v0 = slot::Var::from_slot(0);
        let guard = verification::RetryDualGuard::new(&state, &scaling);
        let eff = guard.effective_tolerance(v0, TOLERANCE);
        assert!(eff > 0.0 && eff <= TOLERANCE);
        // Sub-rounding noise (-2^-33) must be treated as non-acting (consistent with `Finding::acts()`).
        assert!(
            !guard
                .is_acting(&state, v0, scale::Scaling::power(-33))
                .unwrap()
        );
        // Genuine scaled violation must be flagged as acting.
        assert!(guard.is_acting(&state, v0, 1.0).unwrap());
    }
}
