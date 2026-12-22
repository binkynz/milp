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

    #[inline]
    fn write_entry(weight: &mut f64, updated: f64, clamp: tally::Clamp, tally: &mut tally::Tally) {
        tally.updated(updated, clamp.floor());
        *weight = clamp.weight(updated, tally);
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
            at: "update::carried",
        };
        let row = *weights.get(self.leaving).ok_or(missing)?;
        let rows = weights.values().len();

        if Self::use_dense_path(column, rows) {
            let leaving_slot = self.leaving.slot();
            let col_values = column.values().get(..rows).ok_or(missing)?;
            let tau_values = tau.values().get(..rows).ok_or(missing)?;
            let weight_values = weights.values_mut();
            for (slot, ((weight, &alpha), &tau_value)) in weight_values
                .iter_mut()
                .zip(col_values)
                .zip(tau_values)
                .enumerate()
            {
                if alpha != 0.0 && slot != leaving_slot {
                    let updated = self.carried_entry(row, *weight, alpha, tau_value);
                    Self::write_entry(weight, updated, clamp, tally);
                }
            }
        } else {
            for (position, alpha) in column.entries() {
                if position == self.leaving {
                    continue;
                }

                let tau_value = tau.value(position).ok_or(missing)?;
                let weight = weights.get_mut(position).ok_or(missing)?;
                let updated = self.carried_entry(row, *weight, alpha, tau_value);
                Self::write_entry(weight, updated, clamp, tally);
            }
        }

        let updated = (row / self.pivot) / self.pivot;
        Self::write_entry(
            weights.get_mut(self.leaving).ok_or(missing)?,
            updated,
            clamp,
            tally,
        );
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
            at: "update::devex",
        };
        let row = *weights.get(self.leaving).ok_or(missing)?;
        let rows = weights.values().len();

        if Self::use_dense_path(column, rows) {
            let leaving_slot = self.leaving.slot();
            let col_values = column.values().get(..rows).ok_or(missing)?;
            let weight_values = weights.values_mut();
            for (slot, (weight, &alpha)) in weight_values.iter_mut().zip(col_values).enumerate() {
                if alpha != 0.0 && slot != leaving_slot {
                    let updated = self.devex_entry(row, *weight, alpha);
                    Self::write_entry(weight, updated, clamp, tally);
                }
            }
        } else {
            for (position, alpha) in column.entries() {
                if position == self.leaving {
                    continue;
                }

                let weight = weights.get_mut(position).ok_or(missing)?;
                let updated = self.devex_entry(row, *weight, alpha);
                Self::write_entry(weight, updated, clamp, tally);
            }
        }

        let leaving = (row / self.pivot) / self.pivot;
        let updated = if leaving.is_finite() {
            leaving.max(1.0)
        } else {
            leaving
        };
        Self::write_entry(
            weights.get_mut(self.leaving).ok_or(missing)?,
            updated,
            clamp,
            tally,
        );
        Ok(())
    }
}
