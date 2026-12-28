//! Primal pricing weights keyed by extended column.

use milp_core::index::{BitSet, IndexVec};
use milp_core::sparse::Scattered;
use milp_core::util::{i64_to_f64, u32_to_usize};

use crate::basis::{DEFAULT_DEVEX_RESET_PERIOD, PricingWeights, SimplexCore};
use crate::error::Error;
use crate::model::Model;
use crate::policy::PricingMode;
use crate::slot::{Col, Position};
use crate::state::{ColumnKind, Partition, classify_col, structural_col};

/// Devex weight above which the reference framework no longer approximates edge norms.
const DEVEX_GROWTH_LIMIT: f64 = 1e6;

/// Basis exchange with its pivot element `alpha_pq`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Exchange {
    pub(super) entering: Col,
    pub(super) leaving: Col,
    pub(super) alpha: f64,
}

/// Squared edge-norm estimates dividing squared reduced costs.
#[derive(Clone, Debug)]
pub(super) enum ColWeights {
    /// Unit weights.
    Dantzig,
    /// Norms restricted to a reference framework of columns.
    Devex {
        weights: IndexVec<Col, f64>,
        framework: BitSet<Col>,
        updates: u32,
    },
    /// Norms `1 + ||B^-1 a_j||^2`.
    SteepestEdge { weights: IndexVec<Col, f64> },
}

impl ColWeights {
    /// Creates unit weights for `mode`.
    pub(super) fn new(mode: PricingMode, col_count: u32) -> ColWeights {
        let mut weights = IndexVec::new();
        match mode {
            PricingMode::Dantzig => ColWeights::Dantzig,
            PricingMode::Devex => {
                weights.fill(u32_to_usize(col_count), 1.0);
                ColWeights::Devex {
                    weights,
                    framework: BitSet::new(col_count),
                    updates: 0,
                }
            }
            PricingMode::SteepestEdge => {
                weights.fill(u32_to_usize(col_count), 1.0);
                ColWeights::SteepestEdge { weights }
            }
        }
    }

    /// Re-initializes the weights for the current basis of `core`.
    ///
    /// Steepest-edge norms are exact for an all-logical basis, where `B^-1 a_j` is a
    /// signed permutation of `a_j`. Any other basis starts from unit weights, since exact
    /// norms would need one FTRAN per column.
    pub(super) fn reset(&mut self, model: &Model, core: &SimplexCore) -> Result<(), Error> {
        let partition = core.state().partition();
        match self {
            ColWeights::Dantzig => Ok(()),
            ColWeights::Devex { .. } => {
                self.reset_framework(partition);
                Ok(())
            }
            ColWeights::SteepestEdge { weights } => {
                weights.fill(partition.col_count(), 1.0);
                for (_, &col) in partition.basic_cols().iter() {
                    let kind = classify_col(model.var_count(), model.row_count(), col)?;
                    if matches!(kind, ColumnKind::Structural(_)) {
                        return Ok(());
                    }
                }
                for var in model.bounds().keys() {
                    let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
                    let weight = weights
                        .get_mut(structural_col(var))
                        .ok_or(Error::DimensionMismatch)?;
                    for (&row, &coeff) in rows.iter().zip(coeffs) {
                        let a = core.scaling().scale_coeff(row, var, i64_to_f64(coeff));
                        *weight += a * a;
                    }
                }
                Ok(())
            }
        }
    }

    /// Makes the nonbasic columns of `partition` the Devex reference framework.
    pub(super) fn reset_framework(&mut self, partition: &Partition) {
        if let ColWeights::Devex {
            weights,
            framework,
            updates,
        } = self
        {
            weights.fill(partition.col_count(), 1.0);
            framework.clear();
            for (col, status) in partition.col_status().iter() {
                if status.is_nonbasic() {
                    let _ = framework.insert(col);
                }
            }
            *updates = 0;
        }
    }

    /// Returns the weight of `col`.
    pub(super) fn weight(&self, col: Col) -> Result<f64, Error> {
        match self {
            ColWeights::Dantzig => Ok(1.0),
            ColWeights::Devex { weights, .. } | ColWeights::SteepestEdge { weights } => {
                weights.get(col).copied().ok_or(Error::DimensionMismatch)
            }
        }
    }

    /// Computes the exact weight of `entering` from its transformed column.
    pub(super) fn entering_weight(
        &self,
        entering: Col,
        alpha_col: &Scattered<Position>,
        partition: &Partition,
    ) -> Result<f64, Error> {
        let mut norm = match self {
            ColWeights::Dantzig => return Ok(1.0),
            ColWeights::Devex { framework, .. } if !framework.contains(entering) => 0.0,
            ColWeights::Devex { .. } | ColWeights::SteepestEdge { .. } => 1.0,
        };
        for &pos in alpha_col.touched() {
            let col = partition.basic_col(pos).ok_or(Error::DimensionMismatch)?;
            if let ColWeights::Devex { framework, .. } = self
                && !framework.contains(col)
            {
                continue;
            }
            let alpha = alpha_col.get(pos).ok_or(Error::DimensionMismatch)?;
            norm += alpha * alpha;
        }
        Ok(norm)
    }

    /// Updates Devex weights over the pivot row, returning `true` when a framework reset
    /// is due, as it always is after an overflow. No-op for other rules.
    pub(super) fn update_devex(
        &mut self,
        exchange: Exchange,
        entering_weight: f64,
        alpha_row: &Scattered<Col>,
        floor: f64,
    ) -> Result<bool, Error> {
        let ColWeights::Devex {
            weights, updates, ..
        } = self
        else {
            return Ok(false);
        };
        let reference = milp_core::util::f64_max(entering_weight, floor);
        let mut largest = milp_core::units::Peak::ZERO;
        let mut overflowed = false;
        for &col in alpha_row.touched() {
            if col == exchange.entering {
                continue;
            }
            let alpha = alpha_row.get(col).ok_or(Error::DimensionMismatch)?;
            let ratio = alpha / exchange.alpha;
            let estimate = ratio * ratio * reference;
            if !estimate.is_finite() {
                overflowed = true;
                continue;
            }
            let weight = weights.get_mut(col).ok_or(Error::DimensionMismatch)?;
            *weight = PricingWeights::clamp_weight(estimate, *weight);
            largest.raise(*weight);
        }
        let leaving = weights
            .get_mut(exchange.leaving)
            .ok_or(Error::DimensionMismatch)?;
        let next = reference / (exchange.alpha * exchange.alpha);
        overflowed |= !ColWeights::store_finite(leaving, milp_core::util::f64_max(next, 1.0));
        largest.raise(*leaving);
        *updates = updates.saturating_add(1);
        Ok(overflowed
            || *updates >= DEFAULT_DEVEX_RESET_PERIOD
            || largest.get().total_cmp(&DEVEX_GROWTH_LIMIT).is_gt())
    }

    /// Applies the Forrest-Goldfarb recurrence over the pivot row, with
    /// `edge_dots[j] = a_j^T B^-T B^-1 a_q`. A weight whose update overflows keeps its
    /// previous value. No-op for other rules.
    ///
    /// ```text
    /// r_j       = alpha_pj / alpha_pq
    /// gamma_j'  = max(gamma_j - 2 r_j edge_dots[j] + r_j^2 gamma_q, 1 + r_j^2)
    /// gamma_p'  = gamma_q / alpha_pq^2
    /// ```
    pub(super) fn update_steepest_edge(
        &mut self,
        exchange: Exchange,
        entering_weight: f64,
        alpha_row: &Scattered<Col>,
        edge_dots: &Scattered<Col>,
        floor: f64,
    ) -> Result<(), Error> {
        let ColWeights::SteepestEdge { weights } = self else {
            return Ok(());
        };
        for &col in alpha_row.touched() {
            if col == exchange.entering {
                continue;
            }
            let alpha = alpha_row.get(col).ok_or(Error::DimensionMismatch)?;
            let dot = edge_dots.get(col).ok_or(Error::DimensionMismatch)?;
            let ratio = alpha / exchange.alpha;
            let square = ratio * ratio;
            let weight = weights.get_mut(col).ok_or(Error::DimensionMismatch)?;
            let next = *weight - 2.0 * ratio * dot + square * entering_weight;
            let _ = ColWeights::store_finite(weight, milp_core::util::f64_max(next, 1.0 + square));
        }
        let leaving = weights
            .get_mut(exchange.leaving)
            .ok_or(Error::DimensionMismatch)?;
        let next = entering_weight / (exchange.alpha * exchange.alpha);
        let _ = ColWeights::store_finite(leaving, milp_core::util::f64_max(next, floor));
        Ok(())
    }

    /// Stores `next` in `weight` when finite, returning whether it was stored.
    fn store_finite(weight: &mut f64, next: f64) -> bool {
        let is_finite = next.is_finite();
        if is_finite {
            *weight = next;
        }
        is_finite
    }
}
