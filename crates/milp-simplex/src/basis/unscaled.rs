//! Model-unit dual checks and exact bound selection for terminal simplex verification.
//!
//! When scaled costs hide dual violations under small objective exponents, [`Unscaled`] checks
//! non-fixed and doubly-steered free reduced costs in original model units and steers bounded
//! objective rescaling rounds before an optimum is trusted.

use std::cmp::Ordering;

use milp_core::index::Key as _;
use milp_exact::value;

use super::verification;
use crate::cert as certificate;
use crate::counter::diagnostics as counter_diag;
use crate::state::partition;
use crate::{scale, session, slot, state};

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
        origin: verification::CarryOrigin,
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
        let carried = origin == verification::CarryOrigin::Carried;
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
        let (partition, domain, price, primal) = (
            state.partition(),
            state.domain(),
            state.price(),
            state.primal(),
        );
        let power = scale::Scaling::power(exponent);
        let mut finding = Finding {
            scaled: ScaledExtremes {
                least: f64::INFINITY,
                largest: 0.0,
                least_acting: f64::INFINITY,
            },
            ..Finding::default()
        };

        let sides = partition.side_slice();
        let reduced = price.reduced_slice();
        let has_free = domain.has_free_steered();
        let total = usize::try_from(partition.vars()).unwrap_or(0);
        let missing = session::InvariantError { at: &"finding::of" };

        for slot_u in 0..total {
            let side = *sides.get(slot_u).ok_or(missing)?;
            if side == 0 {
                continue;
            }
            let scaled = *reduced.get(slot_u).ok_or(missing)?;
            if tolerance >= 0.0
                && ((!has_free && ((side > 0 && scaled >= 0.0) || (side < 0 && scaled <= 0.0)))
                    || (scaled.to_bits() << 1) == 0)
            {
                continue;
            }
            let slot = u32::try_from(slot_u).map_err(|_| missing)?;
            let var = slot::Var::from_slot(slot);
            if domain.fixed(var)? {
                continue;
            }
            let status = partition.status(var)?;
            let factor = scaling.box_factor(var);
            let hiding = power * factor;
            let d = scaled * hiding;
            let x = primal.value(var)?;
            let failing = if has_free && domain.is_free_interior(var, x) {
                d.abs() > tolerance
            } else {
                match status {
                    partition::Status::Lower => d < -tolerance,
                    partition::Status::Upper => d > tolerance,
                    partition::Status::Basic(_) => false,
                }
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
                at: &"finding::rounding",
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
    use milp_core::index::Key as _;
    use milp_exact::{value, wide};

    use super as verification;
    use super::super::verification as outer_verification;
    use crate::counter::diagnostics as counter_diag;
    use crate::model::{
        row, {builder, column, fixture},
    };
    use crate::{scale, slot, state};

    const TOLERANCE: f64 = 1e-7;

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

    fn observed(cost: i64, origin: outer_verification::CarryOrigin) -> counter_diag::Hidden {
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
        let hidden = observed(1000, outer_verification::CarryOrigin::Full);

        assert_eq!((hidden.counts.skipped, hidden.counts.checked), (1, 0));
        assert_eq!(hidden.exponents.objective.counts.first().copied(), Some(1));
        assert_eq!(hidden.exponents.least.total(), 1);
    }

    #[test]
    fn a_reduced_cost_the_objective_exponent_hides_fails_in_model_units() {
        let hidden = observed(1 << 40, outer_verification::CarryOrigin::Carried);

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
                    outer_verification::CarryOrigin::Full,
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
                outer_verification::CarryOrigin::Full,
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
                outer_verification::CarryOrigin::Full,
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
                outer_verification::CarryOrigin::Full,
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

    #[test]
    fn a_free_interior_steered_variable_fails_unscaled_on_either_sign() {
        // Construct a free variable x0 (doubly steered to [-2^53, +2^53]) resting at 0.0
        // (Status::Lower on steering bound). Under Status::Lower alone, positive reduced cost
        // d > 0 looked feasible even though a free interior variable requires d == 0.
        let mut build = builder::Builder::new();
        let x0 = build
            .steered(fixture::bounds(-10, 10), column::Steering::BOTH)
            .unwrap();
        let x1 = build.column(fixture::bounds(0, 1)).unwrap();
        build
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtLeast(1))
            .unwrap();
        let (build, _) = build
            .objective(fixture::terms([(x0, 1), (x1, 1_i64 << 40)]))
            .unwrap();
        let model = build.build();
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        st.reposition_for_primal_cold(&model).expect("reposition");
        for slot in 0..st.partition().vars() {
            let var = slot::Var::from_slot(slot);
            let cost = st.costs().base(var).unwrap();
            st.set_reduced(var, cost).unwrap();
        }
        let v0 = slot::Var::from_slot(0);
        assert!(
            st.domain()
                .is_free_interior(v0, st.primal().value(v0).unwrap())
        );

        // Both +2^-30 and -2^-30 in scaled units pass scaled tolerance yet yield ±1.0 in model
        // units, so a doubly-steered free interior column must fail unscaled verification either way.
        for sign in [1.0_f64, -1.0_f64] {
            st.set_reduced(v0, sign * scale::Scaling::power(-30))
                .unwrap();
            let mut unscaled = verification::Unscaled::default();
            let ruling = unscaled
                .check(
                    &st,
                    &scaling,
                    TOLERANCE,
                    outer_verification::CarryOrigin::Full,
                    verification::RetryPass::Initial,
                )
                .unwrap();
            assert!(
                matches!(
                    ruling,
                    verification::Ruling::Retry(_) | verification::Ruling::Exhausted
                ),
                "free interior variable with signed unscaled reduced cost ({sign}) must fail check: {ruling:?}"
            );
        }
    }
}
