//! Primal pricing weights keyed by extended column, owning the Devex framework and
//! embedded steepest-edge scratch buffers.

use milp_core::index::BitSet;
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, u32_to_usize};

use crate::engine::kernel::{DEFAULT_DEVEX_RESET_PERIOD, EdgeWeights, scaled_col_norm_sq};
use crate::engine::scale::Scaling;
use crate::engine::state::Partition;
use crate::error::Error;
use crate::model::Model;
use crate::policy::PricingMode;
use crate::slot::{Col, LpRow, Position, structural_col};

/// Devex weight above which the reference framework no longer approximates edge norms.
const DEVEX_GROWTH_LIMIT: f64 = 1e6;

/// Basis exchange with its pivot element `alpha_pq`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Exchange {
    pub(super) leaving: Col,
    pub(super) alpha: f64,
}

/// Squared edge-norm estimates dividing squared reduced costs.
#[derive(Clone, Debug)]
pub(super) enum ColWeights {
    /// Unit weights.
    Dantzig,
    /// Norms restricted to a reference framework of nonbasic columns.
    Devex {
        weights: EdgeWeights<Col>,
        framework: BitSet<Col>,
        updates: u32,
    },
    /// Norms `1 + ||B^-1 a_j||^2` with embedded steepest-edge BTRAN buffers.
    SteepestEdge {
        weights: EdgeWeights<Col>,
        edge_rho: Scattered<LpRow>,
        edge_dots: Scattered<Col>,
    },
}

impl ColWeights {
    /// Creates unit weights for `mode`.
    pub(super) fn new(mode: PricingMode, row_count: u32, col_count: u32, floor: f64) -> ColWeights {
        let len = u32_to_usize(col_count);
        match mode {
            PricingMode::Dantzig => ColWeights::Dantzig,
            PricingMode::Devex => ColWeights::Devex {
                weights: EdgeWeights::unit(len, floor),
                framework: BitSet::new(col_count),
                updates: 0,
            },
            PricingMode::SteepestEdge => ColWeights::SteepestEdge {
                weights: EdgeWeights::unit(len, floor),
                edge_rho: Scattered::new(row_count),
                edge_dots: Scattered::new(col_count),
            },
        }
    }

    /// Re-initializes the weights for the current basis. Exact for an all-logical basis.
    pub(super) fn reset(
        &mut self,
        model: &Model,
        scaling: &Scaling,
        partition: &Partition,
    ) -> Result<(), Error> {
        match self {
            ColWeights::Dantzig => Ok(()),
            ColWeights::Devex { .. } => self.reset_framework(partition),
            ColWeights::SteepestEdge {
                weights,
                edge_rho,
                edge_dots,
            } => {
                weights.reset(partition.col_count());
                edge_rho.clear();
                edge_dots.clear();
                if !partition.is_all_logical() {
                    return Ok(());
                }
                for lp_col in model.bounds().keys() {
                    let norm = 1.0 + scaled_col_norm_sq(model, scaling, lp_col)?;
                    weights.set(structural_col(lp_col), norm)?;
                }
                Ok(())
            }
        }
    }

    /// Preserves untouched weights across singular-slot repair, resetting only repaired columns.
    pub(super) fn repair_slots(
        &mut self,
        partition: &Partition,
        repaired: &[(Position, Col, crate::engine::state::Status)],
    ) -> Result<(), Error> {
        if repaired.is_empty() {
            return Ok(());
        }
        match self {
            ColWeights::Dantzig => {}
            ColWeights::SteepestEdge { weights, .. } => {
                for &(_, leaving_col, _) in repaired {
                    weights.set_if_present(leaving_col, 1.0);
                }
            }
            ColWeights::Devex {
                weights,
                framework,
                updates,
            } => {
                for &(_, leaving_col, _) in repaired {
                    weights.set_if_present(leaving_col, 1.0);
                }
                partition.reset_devex_framework(framework, false)?;
                *updates = 0;
            }
        }
        Ok(())
    }

    /// Makes the nonbasic columns of `partition` the Devex reference framework.
    pub(super) fn reset_framework(&mut self, partition: &Partition) -> Result<(), Error> {
        if let ColWeights::Devex {
            weights,
            framework,
            updates,
        } = self
        {
            weights.reset(partition.col_count());
            partition.reset_devex_framework(framework, false)?;
            *updates = 0;
        }
        Ok(())
    }

    /// Returns the weight of `col`.
    pub(super) fn weight(&self, col: Col) -> f64 {
        match self {
            ColWeights::Dantzig => 1.0,
            ColWeights::Devex { weights, .. } | ColWeights::SteepestEdge { weights, .. } => {
                weights.get(col)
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

    /// Updates Devex weights over the pivot row, returning `true` when a framework reset is due.
    pub(super) fn update_devex(
        &mut self,
        exchange: Exchange,
        entering_weight: f64,
        alpha_row: &Scattered<Col>,
    ) -> Result<bool, Error> {
        let ColWeights::Devex {
            weights, updates, ..
        } = self
        else {
            return Ok(false);
        };
        let reference = f64_max(entering_weight, weights.floor());
        let reset = weights.update_devex_on(
            crate::engine::kernel::PivotWeightStep {
                leaving: exchange.leaving,
                alpha_p: exchange.alpha,
                ref_norm_sq: reference,
            },
            DEVEX_GROWTH_LIMIT,
            alpha_row,
            |col| col,
        )?;
        if weights.get(exchange.leaving).total_cmp(&1.0).is_lt() {
            weights.set(exchange.leaving, 1.0)?;
        }
        *updates = updates.saturating_add(1);
        Ok(reset || *updates >= DEFAULT_DEVEX_RESET_PERIOD)
    }

    /// Applies the Forrest-Goldfarb recurrence over the pivot row using embedded `edge_dots`.
    pub(super) fn update_steepest_edge(
        &mut self,
        exchange: Exchange,
        entering_weight: f64,
        alpha_row: &Scattered<Col>,
    ) -> Result<(), Error> {
        let ColWeights::SteepestEdge {
            weights, edge_dots, ..
        } = self
        else {
            return Ok(());
        };
        weights.update_steepest_on(
            crate::engine::kernel::PivotWeightStep {
                leaving: exchange.leaving,
                alpha_p: exchange.alpha,
                ref_norm_sq: entering_weight,
            },
            |ratio| 1.0 + ratio * ratio,
            alpha_row,
            |col| col,
            |col| edge_dots.get(col).ok_or(Error::DimensionMismatch),
        )
    }
}
