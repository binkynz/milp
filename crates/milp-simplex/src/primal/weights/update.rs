//! Steepest-edge and Devex weight update and rectification kernels for [`super::EdgeWeights`].

use milp_core::index::Key as _;

use super::state;
use crate::basis;
use crate::state::{self as solver_state, partition};
use crate::{scale, session, slot};

/// Dimensionless Harris Devex weight discrepancy threshold triggering framework rectification.
const DEVEX_RECTIFY_RATIO: f64 = 16.0;

/// Dimensionless PSE drift ratio (`gamma_exact` vs `gamma_stored`) triggering conservative reset.
const PSE_DRIFT_RESET_RATIO: f64 = 64.0;

impl super::EdgeWeights {
    pub(super) fn update_pse(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &solver_state::State,
        entering: slot::Var,
        (_, leaving_var, alpha_p): (slot::Position, slot::Var, f64),
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<(u64, u64), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"primal_weights::update_pse",
        };
        let (gamma_e_exact, col_scans) = {
            let col = basis.workspace().column();
            let norm_sq: f64 = col.entries().map(|(_, a)| a * a).sum();
            ((1.0 + norm_sq).max(super::WEIGHT_FLOOR), col.count() as u64)
        };
        let gamma_e_stored = self
            .norms
            .weights
            .get(entering)
            .copied()
            .unwrap_or(super::WEIGHT_FLOOR);
        if !gamma_e_exact.is_finite()
            || !gamma_e_stored.is_finite()
            || (gamma_e_exact / gamma_e_stored > PSE_DRIFT_RESET_RATIO && gamma_e_stored > 2.0)
        {
            self.norms.pending_reset = state::WeightReset::Pending;
        }

        basis
            .workspace()
            .row()
            .copy_entries_into(&mut self.norms.scratch_v)?;
        let priced_before = basis.workspace().priced_total();
        basis.btran_tau_for_pse()?;
        let tau_count = basis.workspace().column().count() as u64;
        basis.price_tau_for_pse_scoped(scaling, state, scope)?;
        let priced_ops = basis
            .workspace()
            .priced_total()
            .saturating_sub(priced_before)
            .saturating_add(tau_count);

        let inv_p = 1.0 / alpha_p;
        let inv_p_sq = inv_p * inv_p;
        if let Some(dst) = self.norms.weights.get_mut(leaving_var) {
            let next = (gamma_e_exact * inv_p_sq)
                .max(1.0 + inv_p_sq)
                .max(super::WEIGHT_FLOOR);
            *dst = if next.is_finite() {
                next
            } else {
                super::WEIGHT_FLOOR
            };
        }

        let u_row = basis.workspace().row();
        for &(var, v_j) in &self.norms.scratch_v {
            if var == entering || var == leaving_var {
                continue;
            }
            let r_j = v_j * inv_p;
            let t_j = u_row.value(var).unwrap_or(0.0);
            let slot_w = self.norms.weights.get_mut(var).ok_or(missing)?;
            let updated = (*slot_w - 2.0 * r_j * t_j + r_j * r_j * gamma_e_exact)
                .max(1.0 + r_j * r_j)
                .max(super::WEIGHT_FLOOR);
            *slot_w = if updated.is_finite() {
                updated
            } else {
                super::WEIGHT_FLOOR
            };
        }
        self.stats.update_ops = self
            .stats
            .update_ops
            .saturating_add(self.norms.scratch_v.len() as u64 + 1);
        Ok((priced_ops, col_scans))
    }

    pub(super) fn update_devex(
        &mut self,
        basis: &basis::Basis,
        state: &solver_state::State,
        entering: slot::Var,
        (leaving_pos, leaving_var, alpha_p): (slot::Position, slot::Var, f64),
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"primal_weights::update_devex",
        };
        let partition = state.partition();
        let col = basis.workspace().column();
        let mut s_ref = if self
            .norms
            .ref_set
            .contains(u32::try_from(entering.slot()).unwrap_or(u32::MAX))
        {
            1.0
        } else {
            0.0
        };
        for (pos, alpha) in col.entries() {
            let basic = if pos == leaving_pos {
                leaving_var
            } else {
                partition.basic_at(pos)?
            };
            if self
                .norms
                .ref_set
                .contains(u32::try_from(basic.slot()).unwrap_or(u32::MAX))
            {
                s_ref += alpha * alpha;
            }
        }
        let col_scans = col.count() as u64;

        let w_e = self
            .norms
            .weights
            .get(entering)
            .copied()
            .unwrap_or(super::WEIGHT_FLOOR);
        if !s_ref.is_finite()
            || !w_e.is_finite()
            || s_ref <= 0.0
            || s_ref > DEVEX_RECTIFY_RATIO * w_e
            || w_e > DEVEX_RECTIFY_RATIO * s_ref
        {
            return Ok(col_scans.saturating_add(self.rectify_devex_scoped(state, scope)));
        }

        let inv_p = 1.0 / alpha_p;
        if let Some(dst) = self.norms.weights.get_mut(leaving_var) {
            let next = (s_ref * inv_p * inv_p).max(super::WEIGHT_FLOOR);
            *dst = if next.is_finite() {
                next
            } else {
                super::WEIGHT_FLOOR
            };
        }

        let row = basis.workspace().row();
        for (var, v_j) in row.entries() {
            if var == entering || var == leaving_var {
                continue;
            }
            let r_j = v_j * inv_p;
            let bound = (r_j * r_j * s_ref).max(super::WEIGHT_FLOOR);
            let dst = self.norms.weights.get_mut(var).ok_or(missing)?;
            if bound.is_finite() && bound > *dst {
                *dst = bound;
            }
        }
        self.stats.update_ops = self.stats.update_ops.saturating_add(row.count() as u64 + 1);
        Ok(col_scans)
    }

    pub(crate) fn rectify_devex_scoped(
        &mut self,
        state: &solver_state::State,
        scope: partition::scope::ColumnScope<'_>,
    ) -> u64 {
        self.norms.ref_set.clear();
        let sides = state.partition().side_slice();
        let vars = state.partition().vars();
        let structurals = state.partition().structurals();
        let touched = match scope {
            partition::scope::ColumnScope::WorkingSet {
                structurals: active_struct,
                ..
            } => {
                for &var in active_struct {
                    let slot = var.slot();
                    if sides.get(slot).copied().unwrap_or(0) != 0
                        && let Ok(bit) = u32::try_from(slot)
                    {
                        self.norms.ref_set.insert(bit);
                    }
                    if let Some(w) = self.norms.weights.get_mut(var) {
                        *w = super::WEIGHT_FLOOR;
                    }
                }
                for slot in structurals..vars {
                    let var = slot::Var::from_slot(slot);
                    if sides.get(slot as usize).copied().unwrap_or(0) != 0 {
                        self.norms.ref_set.insert(slot);
                    }
                    if let Some(w) = self.norms.weights.get_mut(var) {
                        *w = super::WEIGHT_FLOOR;
                    }
                }
                u64::try_from(active_struct.len())
                    .unwrap_or(u64::MAX)
                    .saturating_add(u64::from(vars.saturating_sub(structurals)))
            }
            partition::scope::ColumnScope::All | partition::scope::ColumnScope::Mask(_) => {
                for (slot, &side) in sides.iter().take(vars as usize).enumerate() {
                    if side != 0 {
                        self.norms
                            .ref_set
                            .insert(u32::try_from(slot).unwrap_or(u32::MAX));
                    }
                }
                self.norms.weights.values_mut().fill(super::WEIGHT_FLOOR);
                u64::from(vars)
            }
        };
        self.stats.update_ops = self.stats.update_ops.saturating_add(touched);
        self.stats.devex_resets = self.stats.devex_resets.saturating_add(1);
        touched
    }
}
