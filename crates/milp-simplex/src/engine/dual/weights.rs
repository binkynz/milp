//! Dual simplex edge weights owning the Devex column framework and embedded `tau`.

use milp_core::index::BitSet;
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, u32_to_usize};

use crate::engine::bound::ScaledLp;
use crate::engine::kernel::{
    DEFAULT_DEVEX_RESET_PERIOD, EdgeWeights, PivotWeightStep, WeightUpdate,
};
use crate::engine::state::{Partition, Status};
use crate::error::Error;
use crate::policy::PricingMode;
use crate::slot::{Col, LpCol, LpRow, Position};

/// Devex growth limit triggering a framework restart.
const DEVEX_GROWTH_LIMIT: f64 = 1e6;

/// Borrowed pivot vectors passed to [`DualWeights::update`].
#[derive(Clone, Copy)]
pub(crate) struct DualPivot<'a> {
    pub(crate) leaving: Position,
    pub(crate) leaving_col: Col,
    pub(crate) alpha: &'a Scattered<Position>,
    pub(crate) rho: &'a Scattered<LpRow>,
    pub(crate) row_vals: &'a Scattered<Col>,
}

/// Dual pricing edge-weight state keyed by basis [`Position`].
#[derive(Clone, Debug)]
pub(crate) enum DualWeights {
    /// Unit weights for Dantzig pricing.
    Dantzig,
    /// Exact dual steepest-edge weights (`gamma[pos] = ||B^-T e_pos||^2`) with embedded `tau`.
    SteepestEdge {
        weights: EdgeWeights<Position>,
        tau: Scattered<Position>,
    },
    /// Approximate Devex weights with column-indexed reference framework.
    Devex {
        weights: EdgeWeights<Position>,
        framework: BitSet<Col>,
        updates: u32,
    },
}

impl DualWeights {
    /// Allocates initialized dual weights for `mode` over `(row_count, col_count)`.
    #[must_use]
    pub(crate) fn new(
        mode: PricingMode,
        row_count: u32,
        col_count: u32,
        floor: f64,
    ) -> DualWeights {
        let len = u32_to_usize(row_count);
        match mode {
            PricingMode::Dantzig => DualWeights::Dantzig,
            PricingMode::SteepestEdge => DualWeights::SteepestEdge {
                weights: EdgeWeights::unit(len, floor),
                tau: Scattered::new(row_count),
            },
            PricingMode::Devex => {
                let mut framework = BitSet::new(col_count);
                framework.fill_all();
                DualWeights::Devex {
                    weights: EdgeWeights::unit(len, floor),
                    framework,
                    updates: 0,
                }
            }
        }
    }

    /// Returns the weight of basis slot `position` (`1.0` for Dantzig).
    #[must_use]
    pub(crate) fn weight(&self, position: Position) -> f64 {
        match self {
            DualWeights::Dantzig => 1.0,
            DualWeights::SteepestEdge { weights, .. } | DualWeights::Devex { weights, .. } => {
                weights.get(position)
            }
        }
    }

    /// Resets weights in O(nnz) using exact `1.0` initialization for all-logical bases,
    /// `max(1.0, 1 / ||a_{B_pos}||^2)` for non-logical bases, and active basic columns
    /// for the Devex framework.
    pub(crate) fn reset(&mut self, lp: &ScaledLp, partition: &Partition) -> Result<(), Error> {
        let row_count = partition.row_count();
        match self {
            DualWeights::Dantzig => {}
            DualWeights::SteepestEdge { weights, tau } => {
                weights.reset(row_count);
                tau.clear();
                if partition.is_all_logical() {
                    return Ok(());
                }
                let floor = weights.floor();
                for pos in partition.basic_cols().keys() {
                    let init = f64_max(1.0, basic_inv_norm_sq(lp, partition, pos, floor));
                    weights.set_if_present(pos, init);
                }
            }
            DualWeights::Devex {
                weights,
                framework,
                updates,
            } => {
                weights.reset(row_count);
                partition.reset_devex_framework(framework, true)?;
                *updates = 0;
            }
        }
        Ok(())
    }

    /// Preserves untouched steepest-edge slots after singular-slot repair, initializing
    /// repaired logical slots using their exact Cauchy-Schwarz lower bound. For Devex,
    /// refreshes only the framework membership.
    pub(crate) fn repair_slots(
        &mut self,
        lp: &ScaledLp,
        partition: &Partition,
        repaired: &[(Position, Col, Status)],
    ) -> Result<(), Error> {
        if repaired.is_empty() {
            return Ok(());
        }
        match self {
            DualWeights::Dantzig => {}
            DualWeights::SteepestEdge { weights, .. } => {
                let floor = weights.floor();
                for &(pos, _, _) in repaired {
                    let norm = partition
                        .singleton_row_norm_sq(lp.var_count(), lp.row_count(), pos)
                        .unwrap_or_else(|| basic_inv_norm_sq(lp, partition, pos, floor));
                    weights.set_if_present(pos, norm);
                }
            }
            DualWeights::Devex {
                weights,
                framework,
                updates,
            } => {
                for &(pos, _, _) in repaired {
                    weights.set_if_present(pos, 1.0);
                }
                partition.reset_devex_framework(framework, true)?;
                *updates = 0;
            }
        }
        Ok(())
    }

    /// Updates steepest-edge or Devex weights after a dual pivot. Returns
    /// [`WeightUpdate::ResetRequired`] when drift, overflow, cancellation, or framework
    /// aging requires rebuilding weights.
    pub(crate) fn update(
        &mut self,
        lp: &ScaledLp,
        partition: &Partition,
        pivot: DualPivot<'_>,
    ) -> Result<WeightUpdate, Error> {
        let Some(alpha_p) = pivot.alpha.get(pivot.leaving) else {
            return Ok(WeightUpdate::ResetRequired);
        };
        match self {
            DualWeights::Dantzig => Ok(WeightUpdate::Ok),
            DualWeights::SteepestEdge { weights, tau } => {
                let mut norm_sq = 0.0;
                for &row in pivot.rho.touched() {
                    let entry = pivot.rho.get(row).ok_or(Error::DimensionMismatch)?;
                    norm_sq += entry * entry;
                }
                let floor = weights.floor();
                if !norm_sq.is_finite() || norm_sq.total_cmp(&floor).is_lt() {
                    return Ok(WeightUpdate::ResetRequired);
                }
                weights.update_steepest_on(
                    PivotWeightStep {
                        leaving: pivot.leaving,
                        alpha_p,
                        ref_norm_sq: norm_sq,
                    },
                    |pos, _ratio| basic_inv_norm_sq(lp, partition, pos, floor),
                    pivot.alpha,
                    |pos| pos,
                    |pos| {
                        Ok(if tau.is_marked(pos) {
                            tau.get(pos).ok_or(Error::DimensionMismatch)?
                        } else {
                            0.0
                        })
                    },
                )
            }
            DualWeights::Devex {
                weights,
                framework,
                updates,
            } => {
                let norm_sq = Partition::framework_norm_sq(
                    framework,
                    Some(pivot.leaving_col),
                    pivot.row_vals,
                )?;
                let outcome = weights.update_devex_on(
                    PivotWeightStep {
                        leaving: pivot.leaving,
                        alpha_p,
                        ref_norm_sq: norm_sq,
                    },
                    DEVEX_GROWTH_LIMIT,
                    pivot.alpha,
                    |pos| pos,
                )?;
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
        }
    }

    /// Updates `framework` with `entering` (replacing `leaving_col`) after a pivot.
    pub(crate) fn note_devex_entering(&mut self, entering: Col) {
        if let DualWeights::Devex { framework, .. } = self {
            let _ = framework.insert(entering);
        }
    }
}

/// Exact Cauchy-Schwarz lower bound `||B^-T e_pos||^2 >= 1 / ||a_{B_pos}||^2`.
fn basic_inv_norm_sq(lp: &ScaledLp, partition: &Partition, pos: Position, floor: f64) -> f64 {
    let Some(col) = partition.basic_col(pos) else {
        return floor;
    };
    if col.index() >= lp.var_count() {
        return 1.0;
    }
    let Some((_, vals)) = lp.col_entries(LpCol::new(col.get())) else {
        return floor;
    };
    let mut norm_sq = 0.0;
    for &val in vals {
        norm_sq += val * val;
    }
    if norm_sq.is_finite() && norm_sq.total_cmp(&0.0).is_gt() {
        let inv = 1.0 / norm_sq;
        if inv.is_finite() {
            f64_max(inv, floor)
        } else {
            floor
        }
    } else {
        floor
    }
}
