//! Algebraic pricing edge-weight state for Dantzig, steepest-edge, and Devex rules.
//!
//! Uses a single tagged-union enum so inactive fields never exist:
//!
//! - [`PricingWeights::Dantzig`]: unit weights (`1.0`).
//! - [`PricingWeights::SteepestEdge`]: exact row-norm weights updated via the
//!   Forrest-Goldfarb recurrence.
//! - [`PricingWeights::Devex`]: approximate reference-framework weights with explicit
//!   reset counter.

use milp_core::index::{BitSet, IndexVec};
use milp_core::sparse::Scattered;
use milp_core::units::FiniteF64;
use milp_core::util::{f64_max, u32_to_usize};

use crate::error::Error;
use crate::policy::PricingMode;
use crate::slot::Position;
use crate::vector::Table;

/// Default maximum Devex updates executed before resetting the reference framework.
pub const DEFAULT_DEVEX_RESET_PERIOD: u32 = 25;

/// Pricing edge weights matching the active [`PricingMode`].
#[derive(Clone, Debug)]
pub enum PricingWeights {
    /// Unit weights for Dantzig pricing.
    Dantzig,
    /// Exact dual steepest-edge weights (`gamma[pos] = ||B^-T e_pos||^2`).
    SteepestEdge {
        /// Dense edge weight table keyed by basis [`Position`].
        weights: IndexVec<Position, f64>,
        /// Strict positive floor applied after every update.
        min_weight: FiniteF64,
    },
    /// Approximate Devex weights with reference framework bitmap.
    Devex {
        /// Dense approximate weight table keyed by basis [`Position`].
        weights: IndexVec<Position, f64>,
        /// Reference framework indicating basis slots included in the norm.
        framework: BitSet<Position>,
        /// Strict positive floor applied after every update.
        min_weight: FiniteF64,
        /// Number of pivot updates applied since the last framework reset.
        updates_since_reset: u32,
    },
}

impl PricingWeights {
    /// Allocates initialized pricing weights for `mode` over `row_count` basis slots.
    #[must_use]
    pub fn new(mode: PricingMode, row_count: u32, min_weight: FiniteF64) -> PricingWeights {
        let len = u32_to_usize(row_count);
        match mode {
            PricingMode::Dantzig => PricingWeights::Dantzig,
            PricingMode::SteepestEdge => {
                let mut weights = IndexVec::with_capacity(len);
                weights.fill(len, 1.0);
                PricingWeights::SteepestEdge {
                    weights,
                    min_weight,
                }
            }
            PricingMode::Devex => {
                let mut weights = IndexVec::with_capacity(len);
                weights.fill(len, 1.0);
                let mut framework = BitSet::new(row_count);
                framework.fill_all();
                PricingWeights::Devex {
                    weights,
                    framework,
                    min_weight,
                    updates_since_reset: 0,
                }
            }
        }
    }

    /// Returns the active [`PricingMode`] corresponding to this variant.
    #[must_use]
    pub const fn mode(&self) -> PricingMode {
        match self {
            PricingWeights::Dantzig => PricingMode::Dantzig,
            PricingWeights::SteepestEdge { .. } => PricingMode::SteepestEdge,
            PricingWeights::Devex { .. } => PricingMode::Devex,
        }
    }

    /// Returns the pricing weight for basis slot `position` (`1.0` for Dantzig).
    #[must_use]
    pub fn weight(&self, position: Position) -> f64 {
        match self {
            PricingWeights::Dantzig => 1.0,
            PricingWeights::SteepestEdge {
                weights,
                min_weight,
            }
            | PricingWeights::Devex {
                weights,
                min_weight,
                ..
            } => {
                let floor = min_weight.get();
                let raw = weights.get(position).copied().unwrap_or(1.0);
                if raw.total_cmp(&floor).is_lt() || !raw.is_finite() {
                    floor
                } else {
                    raw
                }
            }
        }
    }

    /// Resets all stored edge weights to `1.0` and re-initializes the Devex framework.
    pub fn reset(&mut self, row_count: u32) {
        let len = u32_to_usize(row_count);
        match self {
            PricingWeights::Dantzig => {}
            PricingWeights::SteepestEdge { weights, .. } => {
                weights.fill(len, 1.0);
            }
            PricingWeights::Devex {
                weights,
                framework,
                updates_since_reset,
                ..
            } => {
                weights.fill(len, 1.0);
                framework.resize(row_count);
                framework.fill_all();
                *updates_since_reset = 0;
            }
        }
    }

    /// Sets the exact weight for a single basis slot, clamped below by `min_weight`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `position` is out of range for a
    /// weighted pricing mode.
    pub fn set_weight(&mut self, position: Position, value: f64) -> Result<(), Error> {
        match self {
            PricingWeights::Dantzig => Ok(()),
            PricingWeights::SteepestEdge {
                weights,
                min_weight,
            }
            | PricingWeights::Devex {
                weights,
                min_weight,
                ..
            } => {
                let slot = weights.get_mut(position).ok_or(Error::DimensionMismatch)?;
                *slot = PricingWeights::clamp_weight(value, min_weight.get());
                Ok(())
            }
        }
    }

    /// Applies the exact Forrest-Goldfarb dual steepest-edge update across all basis slots.
    ///
    /// Given pivot slot `leaving`, transformed entering column `pivot_col = B^-1 a_q`,
    /// auxiliary vector `tau = B^-1 (B^-T e_leaving)`, and exact norm `pivot_row_norm_sq`
    /// of `B^-T e_leaving`:
    ///
    /// ```text
    /// gamma'[leaving] = gamma_p / alpha_p^2
    /// gamma'[i]       = gamma[i] - 2 (alpha_i / alpha_p) tau[i] + (alpha_i / alpha_p)^2 gamma_p
    /// ```
    ///
    /// No-op for [`PricingWeights::Dantzig`] and [`PricingWeights::Devex`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on mismatched table sizes, or
    /// [`Error::NumericalFailure`] when `pivot_col[leaving]` is zero or non-finite.
    pub fn update_steepest_edge(
        &mut self,
        leaving: Position,
        pivot_col: &IndexVec<Position, f64>,
        tau: &IndexVec<Position, f64>,
        pivot_row_norm_sq: f64,
    ) -> Result<(), Error> {
        let PricingWeights::SteepestEdge {
            weights,
            min_weight,
        } = self
        else {
            return Ok(());
        };
        let dim = weights.len();
        if pivot_col.len() != dim || tau.len() != dim || leaving.index() >= dim {
            return Err(Error::DimensionMismatch);
        }
        let alpha_p = pivot_col.at(leaving)?;
        if !alpha_p.is_finite() || alpha_p.total_cmp(&0.0).is_eq() {
            return Err(Error::NumericalFailure {
                stage: "steepest_edge_pivot",
            });
        }

        let floor = min_weight.get();
        let gamma_p =
            if pivot_row_norm_sq.is_finite() && pivot_row_norm_sq.total_cmp(&floor).is_gt() {
                pivot_row_norm_sq
            } else {
                f64_max(weights.at(leaving)?, floor)
            };
        let inv_alpha_p = 1.0 / alpha_p;

        for (pos, weight_slot) in weights.iter_mut() {
            if pos == leaving {
                let next = gamma_p * inv_alpha_p * inv_alpha_p;
                *weight_slot = PricingWeights::clamp_weight(next, floor);
                continue;
            }
            let alpha_i = pivot_col.at(pos)?;
            if alpha_i == 0.0 {
                continue;
            }
            let ratio = alpha_i * inv_alpha_p;
            let tau_i = tau.at(pos)?;
            let next = *weight_slot - 2.0 * ratio * tau_i + ratio * ratio * gamma_p;
            *weight_slot = PricingWeights::clamp_weight(next, floor);
        }
        Ok(())
    }

    /// Applies the exact Forrest-Goldfarb dual steepest-edge update across the sparse
    /// support of `pivot_col` (`O(nnz(pivot_col))`).
    pub(crate) fn update_steepest_edge_sparse(
        &mut self,
        leaving: Position,
        pivot_col: &Scattered<Position>,
        tau: &Scattered<Position>,
        pivot_row_norm_sq: f64,
    ) -> Result<(), Error> {
        let PricingWeights::SteepestEdge {
            weights,
            min_weight,
        } = self
        else {
            return Ok(());
        };
        let dim = weights.len();
        if u32_to_usize(pivot_col.len()) != dim
            || u32_to_usize(tau.len()) != dim
            || leaving.index() >= dim
        {
            return Err(Error::DimensionMismatch);
        }
        let alpha_p = pivot_col.get(leaving).ok_or(Error::NumericalFailure {
            stage: "steepest_edge_pivot",
        })?;
        if !alpha_p.is_finite() || alpha_p.total_cmp(&0.0).is_eq() {
            return Err(Error::NumericalFailure {
                stage: "steepest_edge_pivot",
            });
        }

        let floor = min_weight.get();
        let gamma_p =
            if pivot_row_norm_sq.is_finite() && pivot_row_norm_sq.total_cmp(&floor).is_gt() {
                pivot_row_norm_sq
            } else {
                f64_max(weights.at(leaving)?, floor)
            };
        let inv_alpha_p = 1.0 / alpha_p;

        for &pos in pivot_col.touched() {
            if pos == leaving {
                continue;
            }
            let alpha_i = pivot_col.get(pos).ok_or(Error::DimensionMismatch)?;
            if alpha_i == 0.0 {
                continue;
            }
            let ratio = alpha_i * inv_alpha_p;
            let tau_i = if tau.is_marked(pos) {
                tau.get(pos).ok_or(Error::DimensionMismatch)?
            } else {
                0.0
            };
            let weight_slot = weights.at_mut(pos)?;
            let next = *weight_slot - 2.0 * ratio * tau_i + ratio * ratio * gamma_p;
            *weight_slot = PricingWeights::clamp_weight(next, floor);
        }
        let next_leaving = gamma_p * inv_alpha_p * inv_alpha_p;
        *weights.at_mut(leaving)? = PricingWeights::clamp_weight(next_leaving, floor);
        Ok(())
    }

    /// Applies an approximate Devex update and returns `true` if a framework reset is due.
    ///
    /// No-op returning `Ok(false)` for [`PricingWeights::Dantzig`] and
    /// [`PricingWeights::SteepestEdge`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on mismatched table sizes, or
    /// [`Error::NumericalFailure`] when `pivot_col[leaving]` is zero or non-finite.
    pub fn update_devex(
        &mut self,
        leaving: Position,
        pivot_col: &IndexVec<Position, f64>,
        ref_norm_sq: f64,
        reset_period: u32,
    ) -> Result<bool, Error> {
        let PricingWeights::Devex {
            weights,
            framework,
            min_weight,
            updates_since_reset,
        } = self
        else {
            return Ok(false);
        };
        let dim = weights.len();
        if pivot_col.len() != dim || leaving.index() >= dim {
            return Err(Error::DimensionMismatch);
        }
        let alpha_p = pivot_col.at(leaving)?;
        if !alpha_p.is_finite() || alpha_p.total_cmp(&0.0).is_eq() {
            return Err(Error::NumericalFailure {
                stage: "devex_pivot",
            });
        }

        let floor = min_weight.get();
        let ref_sq = if ref_norm_sq.is_finite() && ref_norm_sq.total_cmp(&floor).is_gt() {
            ref_norm_sq
        } else {
            f64_max(weights.at(leaving)?, floor)
        };
        let inv_alpha_p = 1.0 / alpha_p;

        for (pos, weight_slot) in weights.iter_mut() {
            if pos == leaving {
                let next = ref_sq * inv_alpha_p * inv_alpha_p;
                *weight_slot = PricingWeights::clamp_weight(next, floor);
                continue;
            }
            let alpha_i = pivot_col.at(pos)?;
            if alpha_i == 0.0 {
                continue;
            }
            let ratio = alpha_i * inv_alpha_p;
            let estimate = ratio * ratio * ref_sq;
            if estimate.is_finite() && estimate.total_cmp(weight_slot).is_gt() {
                *weight_slot = PricingWeights::clamp_weight(estimate, floor);
            }
        }
        let _ = framework.insert(leaving);
        *updates_since_reset = updates_since_reset.saturating_add(1);
        Ok(*updates_since_reset >= reset_period.max(1))
    }

    /// Applies an approximate Devex update across the sparse support of `pivot_col`
    /// (`O(nnz(pivot_col))`) and returns `true` if a framework reset is due.
    pub(crate) fn update_devex_sparse(
        &mut self,
        leaving: Position,
        pivot_col: &Scattered<Position>,
        ref_norm_sq: f64,
        reset_period: u32,
    ) -> Result<bool, Error> {
        let PricingWeights::Devex {
            weights,
            framework,
            min_weight,
            updates_since_reset,
        } = self
        else {
            return Ok(false);
        };
        let dim = weights.len();
        if u32_to_usize(pivot_col.len()) != dim || leaving.index() >= dim {
            return Err(Error::DimensionMismatch);
        }
        let alpha_p = pivot_col.get(leaving).ok_or(Error::NumericalFailure {
            stage: "devex_pivot",
        })?;
        if !alpha_p.is_finite() || alpha_p.total_cmp(&0.0).is_eq() {
            return Err(Error::NumericalFailure {
                stage: "devex_pivot",
            });
        }

        let floor = min_weight.get();
        let ref_sq = if ref_norm_sq.is_finite() && ref_norm_sq.total_cmp(&floor).is_gt() {
            ref_norm_sq
        } else {
            f64_max(weights.at(leaving)?, floor)
        };
        let inv_alpha_p = 1.0 / alpha_p;

        for &pos in pivot_col.touched() {
            if pos == leaving {
                continue;
            }
            let alpha_i = pivot_col.get(pos).ok_or(Error::DimensionMismatch)?;
            if alpha_i == 0.0 {
                continue;
            }
            let ratio = alpha_i * inv_alpha_p;
            let estimate = ratio * ratio * ref_sq;
            let weight_slot = weights.at_mut(pos)?;
            if estimate.is_finite() && estimate.total_cmp(weight_slot).is_gt() {
                *weight_slot = PricingWeights::clamp_weight(estimate, floor);
            }
        }
        let next_leaving = ref_sq * inv_alpha_p * inv_alpha_p;
        *weights.at_mut(leaving)? = PricingWeights::clamp_weight(next_leaving, floor);
        let _ = framework.insert(leaving);
        *updates_since_reset = updates_since_reset.saturating_add(1);
        Ok(*updates_since_reset >= reset_period.max(1))
    }

    /// Returns the number of Devex updates performed since the last reset (`0` otherwise).
    #[must_use]
    pub const fn devex_updates(&self) -> u32 {
        match self {
            PricingWeights::Devex {
                updates_since_reset,
                ..
            } => *updates_since_reset,
            PricingWeights::Dantzig | PricingWeights::SteepestEdge { .. } => 0,
        }
    }

    /// Clamps a pricing edge weight to at least `floor`, falling back to `floor` when non-finite.
    #[inline]
    pub(crate) fn clamp_weight(value: f64, floor: f64) -> f64 {
        if value.is_finite() && value.total_cmp(&floor).is_gt() {
            value
        } else {
            floor
        }
    }
}
