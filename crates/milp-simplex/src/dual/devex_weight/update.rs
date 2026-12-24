//! Steepest-edge and Devex pivot weight update kernels.

use milp_core::index::{self, Key as _};

use crate::dual::tally;
use crate::session;
use crate::slot;
use crate::sparse::scattered;

impl super::Update {
    pub(crate) fn new(leaving: slot::Position, pivot: f64) -> super::Update {
        super::Update { leaving, pivot }
    }

    // w_i + κ_i(κ_i·w_r − 2τ_i) and (w_r/α_rq)/α_rq, dividing before squaring so extreme
    // magnitudes do not overflow or underflow spuriously and cancelling the two update terms
    // before adding w_i. Each write goes through the clamp so every weight stays finite and in
    // range and a NaN never reaches the floor.
    fn use_dense_path(column: &scattered::Scattered<slot::Position>, rows: usize) -> bool {
        column.pattern() == scattered::Pattern::Tidy
            && (column.tracking() == scattered::Index::Lost
                || column.count().saturating_mul(2) > rows)
    }

    #[inline]
    fn carried_entry(&self, row: f64, weight: f64, alpha: f64, tau: f64) -> f64 {
        let kappa = alpha / self.pivot;
        weight + kappa * (kappa * row - 2.0 * tau)
    }

    #[inline]
    fn devex_entry(&self, row: f64, weight: f64, alpha: f64) -> f64 {
        let kappa = alpha / self.pivot;
        let candidate = kappa * (kappa * row);
        if candidate.is_finite() {
            weight.max(candidate)
        } else {
            candidate
        }
    }

    pub(super) fn carried(
        &self,
        weights: &mut index::Vec<slot::Position, f64>,
        column: &scattered::Scattered<slot::Position>,
        tau: &scattered::Scattered<slot::Position>,
        clamp: tally::Clamp,
        tally: &mut tally::Tally,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"update::carried",
        };
        let row = *weights.get(self.leaving).ok_or(missing)?;
        let rows = weights.values().len();

        if Self::use_dense_path(column, rows) {
            let leaving_slot = self.leaving.slot();
            let col_values = column.values().get(..rows).ok_or(missing)?;
            let tau_values = tau.values().get(..rows).ok_or(missing)?;
            let weight_values = weights.values_mut();
            let (w_pre, w_rest) = weight_values.split_at_mut(leaving_slot);
            let (_, w_post) = w_rest.split_first_mut().ok_or(missing)?;
            let (c_pre, c_rest) = col_values.split_at(leaving_slot);
            let (_, c_post) = c_rest.split_first().ok_or(missing)?;
            let (t_pre, t_rest) = tau_values.split_at(leaving_slot);
            let (_, t_post) = t_rest.split_first().ok_or(missing)?;
            for (ws, cs, ts) in [(w_pre, c_pre, t_pre), (w_post, c_post, t_post)] {
                for ((weight, &alpha), &tau_value) in ws.iter_mut().zip(cs).zip(ts) {
                    if alpha != 0.0 {
                        let updated = self.carried_entry(row, *weight, alpha, tau_value);
                        *weight = clamp.apply(updated, tally);
                    }
                }
            }
        } else {
            let leaving_slot = self.leaving.slot();
            let col_values = column.values();
            let tau_values = tau.values();
            let weight_values = weights.values_mut();
            for &position in column.keys_slice() {
                let slot = position.slot();
                if slot == leaving_slot {
                    continue;
                }
                let alpha = col_values.get(slot).copied().unwrap_or(0.0);
                let tau_value = *tau_values.get(slot).ok_or(missing)?;
                let weight = weight_values.get_mut(slot).ok_or(missing)?;
                let updated = self.carried_entry(row, *weight, alpha, tau_value);
                *weight = clamp.apply(updated, tally);
            }
        }

        let updated = (row / self.pivot) / self.pivot;
        *weights.get_mut(self.leaving).ok_or(missing)? = clamp.apply(updated, tally);
        Ok(())
    }

    // The Devex reference weights: max(w_i, κ_i(κ_i·w_r)) and max((w_r/α_rq)/α_rq, 1), the bound
    // the carried form's last term sets with the weight in place of the norm, so no τ is read.
    // Each goes through the clamp, so a weight stays finite and a NaN cannot reach the floor.
    pub(super) fn devex(
        &self,
        weights: &mut index::Vec<slot::Position, f64>,
        column: &scattered::Scattered<slot::Position>,
        clamp: tally::Clamp,
        tally: &mut tally::Tally,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"update::devex",
        };
        let row = *weights.get(self.leaving).ok_or(missing)?;
        let rows = weights.values().len();

        if Self::use_dense_path(column, rows) {
            let leaving_slot = self.leaving.slot();
            let col_values = column.values().get(..rows).ok_or(missing)?;
            let weight_values = weights.values_mut();
            let (w_pre, w_rest) = weight_values.split_at_mut(leaving_slot);
            let (_, w_post) = w_rest.split_first_mut().ok_or(missing)?;
            let (c_pre, c_rest) = col_values.split_at(leaving_slot);
            let (_, c_post) = c_rest.split_first().ok_or(missing)?;
            for (ws, cs) in [(w_pre, c_pre), (w_post, c_post)] {
                for (weight, &alpha) in ws.iter_mut().zip(cs) {
                    if alpha != 0.0 {
                        let updated = self.devex_entry(row, *weight, alpha);
                        *weight = clamp.apply(updated, tally);
                    }
                }
            }
        } else {
            let leaving_slot = self.leaving.slot();
            let col_values = column.values();
            let weight_values = weights.values_mut();
            for &position in column.keys_slice() {
                let slot = position.slot();
                if slot == leaving_slot {
                    continue;
                }
                let alpha = col_values.get(slot).copied().unwrap_or(0.0);
                let weight = weight_values.get_mut(slot).ok_or(missing)?;
                let updated = self.devex_entry(row, *weight, alpha);
                *weight = clamp.apply(updated, tally);
            }
        }

        let leaving = (row / self.pivot) / self.pivot;
        let updated = if leaving.is_finite() {
            leaving.max(1.0)
        } else {
            leaving
        };
        *weights.get_mut(self.leaving).ok_or(missing)? = clamp.apply(updated, tally);
        Ok(())
    }
}
