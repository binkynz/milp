//! Independent exact re-verification of Farkas, dual bound, cutoff and primal-dual certificates.

use std::cmp::Ordering;

use milp_core::clock;
use milp_exact::value;

use crate::bound::{self, evaluation, multiplier};
use crate::cert as certificate;
use crate::model::{self, row};
use crate::{scale, session, slot, state};

impl super::Verification {
    // Whether Σ_i min(V_i L_i, V_i U_i) − Σ_j max(g_j l_j, g_j u_j) > 0 with g = Aᵀ V exactly.
    pub(crate) fn farkas_guarded(
        model: &model::Model,
        state: &state::State,
        multipliers: &[(row::Id, bound::Multiplier)],
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        let _guard = clock.enter_dummy();
        super::Verification::farkas(model, state, multipliers)
    }

    pub(crate) fn farkas(
        model: &model::Model,
        state: &state::State,
        multipliers: &[(row::Id, bound::Multiplier)],
    ) -> Result<bool, session::InvariantError> {
        let margin = super::Verification::weak_duality(model, state, multipliers, &[])?;
        Ok(margin.is_some_and(|margin| margin.sign() == Ordering::Greater))
    }

    // Whether the multipliers of `cert` prove exactly the bound it states over the active
    // objective.
    pub(crate) fn dual_bound(
        model: &model::Model,
        state: &state::State,
        cert: &certificate::DualBound,
    ) -> Result<bool, session::InvariantError> {
        if cert.objective() != state.costs().objective() {
            return Ok(false);
        }
        let objective = crate::bound::active_objective(model, state)?;
        let proved =
            super::Verification::weak_duality(model, state, cert.multipliers(), objective)?;
        Ok(proved.is_some_and(|proved| same_exact_value(proved, cert.safe_bound().value())))
    }

    // Whether `cert` proves the bound it states and that bound exceeds its cutoff.
    pub(crate) fn cutoff(
        model: &model::Model,
        state: &state::State,
        cert: &certificate::Cutoff,
    ) -> Result<bool, session::InvariantError> {
        Ok(cert.safe_bound().exceeds(cert.cutoff())
            && super::Verification::dual_bound(model, state, cert.dual_bound())?)
    }

    // The multipliers a certificate lists, or none where the list as written proves nothing about
    // the active rows: it names a row twice, out of order, deactivated or outside the model, gives
    // a zero multiplier, or picks a steering side of a row. `Multipliers::from_listed` keeps the
    // last entry of a repeated row, so without this check a list whose sum proves something else
    // would pass.
    fn listed(
        model: &model::Model,
        state: &state::State,
        multipliers: &[(row::Id, bound::Multiplier)],
    ) -> Result<Option<multiplier::Multipliers>, session::InvariantError> {
        let standing = multipliers.iter().all(|&(row, mult)| {
            row.get() < model.rows()
                && mult.numerator() != 0
                && !state.rows().deactivated(slot::Row::from(row))
        });
        if !standing || !multipliers.is_sorted_by(|(row, _), (next, _)| row < next) {
            return Ok(None);
        }

        let listed = multiplier::Multipliers::from_listed(model.rows(), multipliers)?;
        if model.steered() && listed.lean_on_steering(model) {
            return Ok(None);
        }
        Ok(Some(listed))
    }

    // Σ_i min(y_i L_i, y_i U_i) + Σ_j min(r_j l_j, r_j u_j) with r = c − Aᵀ y exactly, for a list
    // that `listed` takes. Where r_j ≠ 0 picks a side of its column that steers in force over these
    // boxes the multipliers prove nothing: that side is −∞.
    fn weak_duality(
        model: &model::Model,
        state: &state::State,
        multipliers: &[(row::Id, bound::Multiplier)],
        objective: &[(slot::Var, i64)],
    ) -> Result<Option<value::Value>, session::InvariantError> {
        let Some(listed) = super::Verification::listed(model, state, multipliers)? else {
            return Ok(None);
        };
        let reading = evaluation::Evaluation::new(model.rows(), model.columns()).evaluate(
            &listed,
            model,
            state.domain().boxes(),
            objective,
        );
        Ok(reading.value())
    }

    // Re-verifies exact weak duality from `cert`'s dyadic row multipliers against `model`,
    // `state`'s active boxes, and the active objective, checks that every column's exact reduced
    // cost matches `cert.reduced_costs()`, and checks that `cert.primal_values()` matches the
    // verified active iterate in ascending column order. Rejects deactivated, out-of-range,
    // duplicate, out-of-order, or zero-numerator rows, or multipliers/reduced costs leaning on
    // steering sides.
    pub(crate) fn primal_dual(
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        cert: &certificate::PrimalDual,
    ) -> Result<bool, session::InvariantError> {
        let Some(safe_bound) = cert.safe_bound() else {
            return Ok(false);
        };
        let Some(listed) = super::Verification::listed(model, state, cert.multipliers())? else {
            return Ok(false);
        };
        let objective = crate::bound::active_objective(model, state)?;
        let mut eval = evaluation::Evaluation::new(model.rows(), model.columns());
        let reading = eval.evaluate(&listed, model, state.domain().boxes(), objective);
        let Some(recomputed) = reading.value() else {
            return Ok(false);
        };
        if !same_exact_value(recomputed, safe_bound.value()) {
            return Ok(false);
        }
        let reduced = cert.reduced_costs();
        let expected_cols =
            usize::try_from(model.columns()).map_err(|_| session::InvariantError {
                at: &"verification::primal_dual",
            })?;
        if reduced.len() != expected_cols {
            return Ok(false);
        }
        for (idx, &(col, rc)) in reduced.iter().enumerate() {
            if usize::try_from(col.get()).ok() != Some(idx) {
                return Ok(false);
            }
            let Some(expected_rc) = eval.reduced(slot::Var::from(col)) else {
                return Ok(false);
            };
            if !same_exact_value(expected_rc, rc.value()) {
                return Ok(false);
            }
        }
        let primal = cert.primal_values();
        if primal.len() != expected_cols {
            return Ok(false);
        }
        for (idx, &(col, val)) in primal.iter().enumerate() {
            if usize::try_from(col.get()).ok() != Some(idx) || !val.is_finite() {
                return Ok(false);
            }
            let var = slot::Var::from(col);
            let expected = state.primal().value(var)? * scaling.column_factor(var);
            if !expected.is_finite() || val.to_bits() != expected.to_bits() {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

// Compares two reduced `value::Value`s mathematically by stripping redundant binary factors from
// dyadic or reduced rational numerators up to `exponent`, so `Evaluation` outputs with different
// common binary shifts (e.g. from zero-multiplier rows) still compare equal.
fn same_exact_value(lhs: value::Value, rhs: value::Value) -> bool {
    canonical_value(lhs) == canonical_value(rhs)
}

fn canonical_value(val: value::Value) -> (Ordering, [u64; 6], u16, [u64; 6]) {
    let sign = val.sign();
    if sign == Ordering::Equal {
        return (Ordering::Equal, [0; 6], 0, [1, 0, 0, 0, 0, 0]);
    }
    let mut mag = val.magnitude();
    let exp = val.exponent();
    let den = val.denominator();
    let mut tz = 0_u16;
    for &limb in &mag {
        if limb == 0 {
            tz = tz.saturating_add(64);
        } else {
            tz = tz.saturating_add(u16::try_from(limb.trailing_zeros()).unwrap_or(64));
            break;
        }
    }
    let strip = tz.min(exp);
    let reduced_exp = exp.saturating_sub(strip);
    if strip > 0 {
        let word_shift = usize::from(strip / 64);
        let bit_shift = u32::from(strip % 64);
        let mut next = [0_u64; 6];
        for (i, dst) in next.iter_mut().enumerate() {
            let src = i.saturating_add(word_shift);
            if let Some(&lo) = mag.get(src) {
                let mut v = lo >> bit_shift;
                if bit_shift > 0
                    && let Some(&hi) = mag.get(src.saturating_add(1))
                {
                    v |= hi << (64 - bit_shift);
                }
                *dst = v;
            }
        }
        mag = next;
    }
    (sign, mag, reduced_exp, den)
}

#[cfg(test)]
mod tests {
    use milp_exact::{value, wide};

    #[test]
    fn same_exact_value_normalizes_dyadic_exponents_and_distinguishes_values() {
        let one_a = value::Value::new(wide::Wide::from_i128(1), 0);
        let one_b = value::Value::new(wide::Wide::from_i128(1 << 5), 5);
        assert!(super::same_exact_value(one_a, one_b));

        let zero_a = value::Value::new(wide::Wide::ZERO, 0);
        let zero_b = value::Value::new(wide::Wide::ZERO, 55);
        assert!(super::same_exact_value(zero_a, zero_b));

        let neg_shifted = value::Value::new(wide::Wide::from_i128(-3 << 65), 67);
        let neg_base = value::Value::new(wide::Wide::from_i128(-3), 2);
        assert!(super::same_exact_value(neg_shifted, neg_base));

        let other = value::Value::new(wide::Wide::from_i128(5), 2);
        assert!(!super::same_exact_value(one_a, other));
        assert!(!super::same_exact_value(neg_base, other));
    }
}
