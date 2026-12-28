//! Primal pricing weights keyed by extended column, owning the Devex framework and
//! embedded steepest-edge scratch buffers.

use milp_core::index::BitSet;
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, u32_to_usize};

use crate::engine::bound::ScaledLp;
use crate::engine::kernel::{
    DEFAULT_DEVEX_RESET_PERIOD, EdgeWeights, PivotWeightStep, WeightUpdate, extract_col_scaled,
};
use crate::engine::state::{Basis, Partition, SimplexWorkspace, Status};
use crate::error::{Error, TableKind};
use crate::policy::PricingMode;
use crate::slot::{Col, LpCol, LpRow, Position, structural_col};

/// Devex weight above which the reference framework no longer approximates edge norms.
const DEVEX_GROWTH_LIMIT: f64 = 1e6;
/// Maximum nonbasic count for exact `1 + ||B^-1 a_j||^2` init on non-logical crash bases.
const EXACT_INIT_MAX_NONBASIC: usize = 256;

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

    /// Re-initializes the weights for the current basis. Exact for all-logical bases and
    /// small non-logical crash bases (using `1 + ||a_j||^2` above the FTRAN cap).
    pub(super) fn reset(
        &mut self,
        lp: &ScaledLp,
        basis: &Basis,
        ws: &mut SimplexWorkspace,
        zero_tol: f64,
    ) -> Result<(), Error> {
        let partition = basis.partition();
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
                if partition.is_all_logical() {
                    for col_idx in 0..lp.var_count() {
                        let lp_col = TableKind::PrimalCols.key_from_usize::<LpCol>(col_idx)?;
                        let norm = 1.0 + lp.col_norm_sq(lp_col)?;
                        weights.set(structural_col(lp_col), norm)?;
                    }
                    return Ok(());
                }
                let nonbasic_count = partition.col_count().saturating_sub(partition.row_count());
                let use_exact = basis.has_factor() && nonbasic_count <= EXACT_INIT_MAX_NONBASIC;
                for col_idx in 0..partition.col_count() {
                    let col = TableKind::PrimalCols.key_from_usize::<Col>(col_idx)?;
                    if partition.is_basic(col) {
                        continue;
                    }
                    let norm = if use_exact {
                        extract_col_scaled(lp, col, &mut ws.tableau.spike)?;
                        basis.ftran_sparse_with(
                            &ws.tableau.spike,
                            &mut ws.tableau.alpha,
                            &mut ws.tableau.work,
                            zero_tol,
                            &mut ws.factor.dfs,
                        )?;
                        let mut sum = 1.0;
                        for &pos in ws.tableau.alpha.touched() {
                            let val = ws.tableau.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
                            sum += val * val;
                        }
                        if sum.is_finite() { sum } else { 1.0 }
                    } else if col.index() < lp.var_count() {
                        1.0 + lp.col_norm_sq(LpCol::new(col.get()))?
                    } else {
                        1.0
                    };
                    weights.set(col, norm)?;
                }
                Ok(())
            }
        }
    }

    /// Preserves untouched weights across singular-slot repair, resetting only repaired columns.
    pub(super) fn repair_slots(
        &mut self,
        partition: &Partition,
        repaired: &[(Position, Col, Status)],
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

    /// Updates Devex weights over the pivot row, returning [`WeightUpdate::ResetRequired`]
    /// when a framework reset is due.
    pub(super) fn update_devex(
        &mut self,
        exchange: Exchange,
        entering_weight: f64,
        alpha_row: &Scattered<Col>,
    ) -> Result<WeightUpdate, Error> {
        let ColWeights::Devex {
            weights, updates, ..
        } = self
        else {
            return Ok(WeightUpdate::Ok);
        };
        let reference = f64_max(entering_weight, weights.floor());
        let outcome = weights.update_devex_on(
            PivotWeightStep {
                leaving: exchange.leaving,
                alpha_p: exchange.alpha,
                ref_norm_sq: reference,
            },
            DEVEX_GROWTH_LIMIT,
            alpha_row,
            |col| col,
        )?;
        if matches!(outcome, WeightUpdate::Ok)
            && weights.get(exchange.leaving).total_cmp(&1.0).is_lt()
        {
            weights.set(exchange.leaving, 1.0)?;
        }
        *updates = updates.saturating_add(1);
        Ok(
            if matches!(outcome, WeightUpdate::ResetRequired)
                || *updates >= DEFAULT_DEVEX_RESET_PERIOD
            {
                WeightUpdate::ResetRequired
            } else {
                WeightUpdate::Ok
            },
        )
    }

    /// Applies the Forrest-Goldfarb recurrence over the pivot row using embedded `edge_dots`.
    pub(super) fn update_steepest_edge(
        &mut self,
        exchange: Exchange,
        entering_weight: f64,
        alpha_row: &Scattered<Col>,
    ) -> Result<WeightUpdate, Error> {
        let ColWeights::SteepestEdge {
            weights, edge_dots, ..
        } = self
        else {
            return Ok(WeightUpdate::Ok);
        };
        weights.update_steepest_on(
            PivotWeightStep {
                leaving: exchange.leaving,
                alpha_p: exchange.alpha,
                ref_norm_sq: entering_weight,
            },
            |_col, ratio| 1.0 + ratio * ratio,
            alpha_row,
            |col| col,
            |col| edge_dots.get(col).ok_or(Error::DimensionMismatch),
        )
    }
}
