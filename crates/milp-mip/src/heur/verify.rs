//! Shared exact incumbent verification, LP continuous completion, and
//! deterministic coordinate rounding helpers.
//!
//! Ensures every heuristic candidate satisfies exact column domains,
//! integrality, linear rows, indicators, and cardinalities in arbitrary-precision
//! exact arithmetic before entering the incumbent pool.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive as _, Zero as _};

use milp_core::{check, clock, domain, problem, space};
use milp_exact::number;

use crate::kernel::{model, structure, trail};
use crate::lp_bridge::{completion, session, verify as lp_verify};
use crate::{heur, policy};

/// Exact fallback finite clamp for unbounded integer seed construction (`-10^9`).
pub const FREE_SEED_LOWER: i64 = -1_000_000_000;
/// Exact fallback finite clamp for unbounded integer seed construction (`10^9`).
pub const FREE_SEED_UPPER: i64 = 1_000_000_000;

/// Returns `true` when `km` contains at least one continuous column.
#[must_use]
pub fn has_continuous_columns(km: &model::Model) -> bool {
    km.columns()
        .iter()
        .any(|col| col.integrality == problem::column::Integrality::Continuous)
}

/// Evaluates the exact [`number::Rational`] value of objective level `level_slot`
/// at `values`, using arbitrary-precision [`BigRational`] intermediates to prevent
/// `i128` overflow.
#[must_use]
pub fn evaluate_level_objective_exact(
    km: &model::Model,
    level_slot: usize,
    values: &[number::Rational],
) -> number::Rational {
    let Some(spec) = km.levels().get(level_slot) else {
        return number::Rational::zero();
    };

    let mut acc = BigRational::from_integer(BigInt::from(spec.offset));
    for term in km.level_terms(level_slot) {
        if let Some(val) = values.get(term.column.slot()) {
            let term_val = val.to_big_rational() * BigInt::from(term.coeff);
            acc += term_val;
        }
    }

    number::Rational::from_big(acc)
}

/// Evaluates exact objective values across all canonical lexicographic levels of `km`.
#[must_use]
pub fn evaluate_all_objectives(
    km: &model::Model,
    values: &[number::Rational],
) -> Vec<number::Rational> {
    (0..km.levels().len())
        .map(|slot| evaluate_level_objective_exact(km, slot, values))
        .collect()
}

/// Extracts dense primary-level (`level 0`) linear objective coefficients as `i64`.
#[must_use]
pub fn objective_coeffs_i64(km: &model::Model) -> Vec<i64> {
    let mut coeffs = vec![0_i64; km.num_cols()];
    if km.levels().is_empty() {
        return coeffs;
    }

    for term in km.level_terms(0) {
        if let Some(slot) = coeffs.get_mut(term.column.slot()) {
            *slot = slot.saturating_add(term.coeff);
        }
    }

    coeffs
}

/// Extracts dense primary-level (`level 0`) linear objective coefficients as `f64`.
#[must_use]
pub fn objective_coeffs_f64(km: &model::Model) -> Vec<f64> {
    let mut coeffs = vec![0.0_f64; km.num_cols()];
    if km.levels().is_empty() {
        return coeffs;
    }

    for term in km.level_terms(0) {
        if let Some(slot) = coeffs.get_mut(term.column.slot()) {
            *slot += term.coeff as f64;
        }
    }

    coeffs
}

/// Extracts dense relaxed iterate vector in canonical column order, falling
/// back to finite column midpoints/zeros when `relaxation` is `None`.
#[must_use]
pub fn relaxation_values(km: &model::Model, relaxation: Option<&space::Relaxed>) -> Vec<f64> {
    km.columns()
        .iter()
        .map(|spec| {
            if let Some(rel) = relaxation
                && let Some(val) = rel.value(spec.id)
                && val.is_finite()
            {
                return val;
            }

            seed_f64_in_box(spec.lower, spec.upper)
        })
        .collect()
}

fn seed_f64_in_box(lower: domain::Endpoint, upper: domain::Endpoint) -> f64 {
    match (lower.finite(), upper.finite()) {
        (Some(lo), Some(hi)) => {
            if lo <= 0 && hi >= 0 {
                0.0
            } else if lo > 0 {
                lo as f64
            } else {
                hi as f64
            }
        }
        (Some(lo), None) => {
            if lo <= 0 {
                0.0
            } else {
                lo as f64
            }
        }
        (None, Some(hi)) => {
            if hi >= 0 {
                0.0
            } else {
                hi as f64
            }
        }
        (None, None) => 0.0,
    }
}

/// Clamps `val` strictly into finite/unbounded `[lower, upper]` endpoints.
#[must_use]
pub fn clamp_i64_to_box(lower: domain::Endpoint, upper: domain::Endpoint, val: i64) -> i64 {
    let lo_clamped = match lower.finite() {
        Some(lo) => val.max(lo),
        None => val,
    };

    match upper.finite() {
        Some(hi) => lo_clamped.min(hi),
        None => lo_clamped,
    }
}

/// Returns `true` when integer `val` lies inside `[lower, upper]`.
#[must_use]
pub fn in_endpoint_box_i64(lower: domain::Endpoint, upper: domain::Endpoint, val: i64) -> bool {
    let ge_lo = match lower.finite() {
        Some(lo) => val >= lo,
        None => true,
    };
    let le_hi = match upper.finite() {
        Some(hi) => val <= hi,
        None => true,
    };

    ge_lo && le_hi
}

/// Converts a [`trail::ColBox`] into conservative integer search bounds `(lo, hi)`.
#[must_use]
pub fn box_bounds_i64(cbox: &trail::ColBox) -> (i64, i64) {
    let lo = cbox.lower.finite().unwrap_or(FREE_SEED_LOWER);
    let hi = cbox.upper.finite().unwrap_or(FREE_SEED_UPPER);

    (lo, hi.max(lo))
}

/// Converts a [`model::ColumnSpec`] into conservative integer search bounds `(lo, hi)`.
#[must_use]
pub fn col_bounds_i64(spec: &model::ColumnSpec) -> (i64, i64) {
    let lo = spec.lower.finite().unwrap_or(FREE_SEED_LOWER);
    let hi = spec.upper.finite().unwrap_or(FREE_SEED_UPPER);

    (lo, hi.max(lo))
}

/// Rounds floating-point `val` to the nearest integer inside `[lower, upper]`.
#[must_use]
pub fn round_f64_in_box(lower: domain::Endpoint, upper: domain::Endpoint, val: f64) -> i64 {
    let safe_f64 = if val.is_finite() { val } else { 0.0 };
    let rounded = safe_f64.round();
    let clamped_hi = match upper.finite() {
        Some(hi) => rounded.min(hi as f64),
        None => rounded,
    };
    let clamped = match lower.finite() {
        Some(lo) => clamped_hi.max(lo as f64),
        None => clamped_hi,
    };

    let as_i64 = if clamped >= (i64::MAX as f64) {
        i64::MAX
    } else if clamped <= (i64::MIN as f64) {
        i64::MIN
    } else {
        clamped as i64
    };

    clamp_i64_to_box(lower, upper, as_i64)
}

/// Picks an initial integral coordinate inside `[cbox.lower, cbox.upper]` preferring
/// zero, then lock-safer direction, then cost-improving finite bound.
#[must_use]
pub fn initial_integer_seed_in_box(
    cbox: &trail::ColBox,
    obj_coeff: i64,
    locks: structure::LockCounts,
) -> i64 {
    match (cbox.lower.finite(), cbox.upper.finite()) {
        (Some(lo), Some(hi)) => {
            if (locks.up < locks.down && obj_coeff <= 0) || obj_coeff < 0 {
                hi
            } else if (locks.down < locks.up && obj_coeff >= 0) || obj_coeff > 0 {
                lo
            } else if lo <= 0 && hi >= 0 {
                0
            } else if lo > 0 {
                lo
            } else {
                hi
            }
        }
        (Some(lo), None) => {
            if lo <= 0 && obj_coeff >= 0 {
                0
            } else {
                lo
            }
        }
        (None, Some(hi)) => {
            if hi >= 0 && obj_coeff <= 0 {
                0
            } else {
                hi
            }
        }
        (None, None) => 0,
    }
}

/// Incrementally applies newly recorded column tightenings from `trail` onto `lp`.
pub fn sync_trail_into_lp(
    trail_state: &trail::Trail,
    synced_len: &mut usize,
    lp: &mut session::LpSession,
) -> Result<(), heur::HeurError> {
    let entries = trail_state.entries();
    let start = (*synced_len).min(entries.len());
    for entry in entries.get(start..).unwrap_or(&[]) {
        let _ = lp.tighten_column(entry.column, entry.side, entry.applied)?;
    }
    *synced_len = entries.len();

    Ok(())
}

fn big_range_contains(range: domain::Range, value: &BigRational) -> bool {
    let (lo, hi) = range.bounds();
    if let Some(l) = lo
        && value < &BigRational::from_integer(BigInt::from(l))
    {
        return false;
    }
    if let Some(u) = hi
        && value > &BigRational::from_integer(BigInt::from(u))
    {
        return false;
    }

    true
}

fn verify_indicators_and_cardinalities_exact(
    km: &model::Model,
    values: &[number::Rational],
) -> bool {
    for (slot, ind) in km.indicators().iter().enumerate() {
        let Some(lit_val) = values.get(ind.literal.slot()) else {
            return false;
        };
        let active_target = ind.active_on.value();
        let lit_active = lit_val.as_i128() == Some(i128::from(active_target));
        let lit_inactive = lit_val.as_i128() == Some(i128::from(ind.active_on.other().value()));
        if !lit_active && !lit_inactive {
            return false;
        }

        let mut act = BigRational::zero();
        for term in km.indicator_terms(slot) {
            let Some(val) = values.get(term.column.slot()) else {
                return false;
            };
            act += val.to_big_rational() * BigInt::from(term.coeff);
        }
        let payload_holds = big_range_contains(ind.range, &act);

        let holds = match ind.mode {
            problem::constraint::IndicatorMode::If => !lit_active || payload_holds,
            problem::constraint::IndicatorMode::OnlyIf => !payload_holds || lit_active,
            problem::constraint::IndicatorMode::Iff => lit_active == payload_holds,
            _ => false,
        };
        if !holds {
            return false;
        }
    }

    for (slot, card) in km.cardinalities().iter().enumerate() {
        let mut ones: i128 = 0;
        for col in km.cardinality_columns(slot) {
            let Some(val) = values.get(col.slot()) else {
                return false;
            };
            let Some(int_v) = val.as_i128() else {
                return false;
            };
            if int_v != 0 && int_v != 1 {
                return false;
            }
            ones = ones.saturating_add(int_v);
        }
        let rhs = i128::from(card.rhs);
        let holds = match card.sense {
            problem::constraint::CardinalitySense::AtMost => ones <= rhs,
            problem::constraint::CardinalitySense::AtLeast => ones >= rhs,
            problem::constraint::CardinalitySense::Equal => ones == rhs,
        };
        if !holds {
            return false;
        }
    }

    true
}

/// Verifies `values` against every column bound, integrality rule, linear
/// constraint, indicator implication, cardinality limit, and optional canonical
/// [`problem::Problem`] via [`check::check_problem`] before constructing a
/// [`heur::PrimalCandidate`].
pub fn verify_rational_candidate(
    km: &model::Model,
    problem_ref: Option<&problem::Problem>,
    values: Vec<number::Rational>,
    source: heur::CandidateSource,
    slot: policy::HeuristicSlot,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if values.len() != km.num_cols() {
        return Ok(None);
    }

    for (col_slot, spec) in km.columns().iter().enumerate() {
        let Some(val) = values.get(col_slot) else {
            return Ok(None);
        };
        if spec.integrality == problem::column::Integrality::Integer && !val.is_integer() {
            return Ok(None);
        }
        let br = val.to_big_rational();
        if let Some(lo) = spec.lower.finite()
            && br < BigRational::from_integer(BigInt::from(lo))
        {
            return Ok(None);
        }
        if let Some(hi) = spec.upper.finite()
            && br > BigRational::from_integer(BigInt::from(hi))
        {
            return Ok(None);
        }
    }

    match lp_verify::verify_exact_rational_candidate(km, &values, clock) {
        Ok(()) => {}
        Err(lp_verify::VerifyError::RationalCandidateInvalid) => return Ok(None),
        Err(other) => return Err(heur::HeurError::from(other)),
    }

    if !verify_indicators_and_cardinalities_exact(km, &values) {
        return Ok(None);
    }

    if let Some(prob) = problem_ref
        && check::check_problem(prob, &values, check::CheckMode::Integral).is_err()
    {
        return Ok(None);
    }

    let objective = evaluate_level_objective_exact(km, 0, &values);

    Ok(Some(heur::PrimalCandidate {
        values,
        objective,
        source,
        slot,
    }))
}

/// Verifies an all-integer `i64` coordinate vector directly against `km`.
pub fn verify_integer_values(
    km: &model::Model,
    vals: &[i64],
    source: heur::CandidateSource,
    slot: policy::HeuristicSlot,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if vals.len() != km.num_cols() || has_continuous_columns(km) {
        return Ok(None);
    }

    let rationals: Vec<number::Rational> =
        vals.iter().copied().map(number::Rational::from).collect();

    verify_rational_candidate(km, None, rationals, source, slot, clock)
}

/// Fixes integer variables from `vals` and completes continuous variables via
/// exact LP completion (`solve_exact_completion`), verifying all constraints.
pub fn complete_and_verify_i64(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    source: heur::CandidateSource,
    slot: policy::HeuristicSlot,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if vals.len() != km.num_cols() {
        return Ok(None);
    }

    if !has_continuous_columns(km) {
        return verify_integer_values(km, vals, source, slot, clock);
    }

    let mut fixed = Vec::new();
    for (slot_idx, spec) in km.columns().iter().enumerate() {
        if spec.integrality == problem::column::Integrality::Integer
            && let Some(&val) = vals.get(slot_idx)
        {
            if !in_endpoint_box_i64(spec.lower, spec.upper, val) {
                return Ok(None);
            }
            fixed.push((spec.id, val));
        }
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(fixed.len().div_ceil(16).max(1)).unwrap_or(1),
    );

    let req = completion::CompletionRequest::new(km, &fixed, lp_policy).with_objective(0);
    match completion::solve_exact_completion(&req, cancel.map(clock::CancelToken::as_atomic), clock)
    {
        completion::CompletionStatus::OptimalExact { values } => {
            verify_rational_candidate(km, None, values, source, slot, clock)
        }
        completion::CompletionStatus::Infeasible | completion::CompletionStatus::Undecided => {
            Ok(None)
        }
    }
}

/// Completes fixed integer column assignments `(col, val)` against `km` and verifies.
pub fn complete_fixed_integers(
    km: &model::Model,
    fixed: &[(problem::column::Id, i64)],
    lp_policy: &policy::LpBridgePolicy,
    source: heur::CandidateSource,
    slot: policy::HeuristicSlot,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if fixed.len() == km.num_cols() && !has_continuous_columns(km) {
        let mut dense = vec![0_i64; km.num_cols()];
        for &(col, val) in fixed {
            if let Some(entry) = dense.get_mut(col.slot()) {
                *entry = val;
            }
        }

        return verify_integer_values(km, &dense, source, slot, clock);
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(fixed.len().div_ceil(16).max(1)).unwrap_or(1),
    );

    let req = completion::CompletionRequest::new(km, fixed, lp_policy).with_objective(0);
    match completion::solve_exact_completion(&req, cancel.map(clock::CancelToken::as_atomic), clock)
    {
        completion::CompletionStatus::OptimalExact { values } => {
            verify_rational_candidate(km, None, values, source, slot, clock)
        }
        completion::CompletionStatus::Infeasible | completion::CompletionStatus::Undecided => {
            Ok(None)
        }
    }
}

/// Converts a canonical [`number::Rational`] to `f64` for heuristic steering.
#[must_use]
pub fn rational_to_f64(value: &number::Rational) -> Option<f64> {
    if let Some((numer, denom)) = value.as_ratio_i128() {
        return Some((numer as f64) / (denom as f64));
    }
    let br = value.to_big_rational();

    br.numer()
        .to_f64()
        .zip(br.denom().to_f64())
        .map(|(n, d)| n / d)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_exact::number;

    use crate::heur::row_eval;
    use crate::kernel::model;
    use crate::{heur, policy};

    #[test]
    fn verify_checks_indicator_and_cardinality_on_mixed_milp() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");

        b.add_indicator(
            x,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(z, 1_i64)],
            problem::scalar::LinearRange::between(5_i64, 10_i64).expect("ind range"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("indicator");
        b.add_cardinality(
            [x, y],
            problem::constraint::CardinalitySense::AtMost,
            1,
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("cardinality");

        let prob = b.build().expect("problem");
        let km = model::Model::from_problem(&prob).expect("kernel model");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let lp_pol = policy::LpBridgePolicy::default();

        let bad_card = vec![
            number::Rational::from(1_i64),
            number::Rational::from(1_i64),
            number::Rational::from(6_i64),
        ];
        assert!(
            super::verify_rational_candidate(
                &km,
                Some(&prob),
                bad_card,
                heur::CandidateSource::Rounding,
                policy::HeuristicSlot::const_clamped(1),
                &mut clk,
            )
            .expect("verify ok")
            .is_none()
        );

        let bad_ind = vec![
            number::Rational::from(1_i64),
            number::Rational::from(0_i64),
            number::Rational::from(2_i64),
        ];
        assert!(
            super::verify_rational_candidate(
                &km,
                Some(&prob),
                bad_ind,
                heur::CandidateSource::Rounding,
                policy::HeuristicSlot::const_clamped(1),
                &mut clk,
            )
            .expect("verify ok")
            .is_none()
        );

        let good = super::complete_and_verify_i64(
            &km,
            &[0, 1, 0],
            &lp_pol,
            heur::CandidateSource::Rounding,
            policy::HeuristicSlot::const_clamped(1),
            None,
            &mut clk,
        )
        .expect("complete ok");
        assert!(good.is_some());

        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100));
        let mut inc =
            row_eval::IncrementalRows::from_model(&km, &[1, 1, 2], &mut frame).expect("rows");
        assert_eq!(inc.total_violated(), 2);
        inc.update_column(&km, 1, 1, 0, &[1, 0, 2], &mut frame);
        assert_eq!(inc.total_violated(), 1);
        inc.update_column(&km, 2, 2, 5, &[1, 0, 5], &mut frame);
        assert_eq!(inc.total_violated(), 0);
        let _ = frame.finish();
    }
}
