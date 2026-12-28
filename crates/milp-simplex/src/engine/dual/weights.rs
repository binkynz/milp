//! Dual simplex edge weights owning the Devex column framework and embedded `tau`.

use milp_core::index::BitSet;
use milp_core::sparse::Scattered;
use milp_core::util::u32_to_usize;

use crate::engine::kernel::{DEFAULT_DEVEX_RESET_PERIOD, EdgeWeights};
use crate::engine::state::Partition;
use crate::error::Error;
use crate::model::Model;
use crate::policy::PricingMode;
use crate::slot::{Col, LpRow, Position};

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

    /// Resets weights using O(1) exact `1.0` initialization for logical basis slots and
    /// sets the Devex framework to the active basic columns.
    pub(crate) fn reset(&mut self, model: &Model, partition: &Partition) -> Result<(), Error> {
        let row_count = partition.row_count();
        match self {
            DualWeights::Dantzig => {}
            DualWeights::SteepestEdge { weights, tau } => {
                weights.reset(row_count);
                tau.clear();
                for pos in partition.basic_cols().keys() {
                    if let Some(norm) =
                        partition.singleton_row_norm_sq(model.var_count(), model.row_count(), pos)
                    {
                        weights.set_if_present(pos, norm);
                    }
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
    /// repaired logical slots in O(1). For Devex, refreshes only the framework membership.
    pub(crate) fn repair_slots(
        &mut self,
        model: &Model,
        partition: &Partition,
        repaired: &[(Position, Col, crate::engine::state::Status)],
    ) -> Result<(), Error> {
        if repaired.is_empty() {
            return Ok(());
        }
        match self {
            DualWeights::Dantzig => {}
            DualWeights::SteepestEdge { weights, .. } => {
                for &(pos, _, _) in repaired {
                    let norm = partition
                        .singleton_row_norm_sq(model.var_count(), model.row_count(), pos)
                        .unwrap_or(1.0);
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

    /// Updates steepest-edge or Devex weights after a dual pivot. Returns `true` when
    /// the caller should restart weights.
    pub(crate) fn update(&mut self, pivot: DualPivot<'_>) -> Result<bool, Error> {
        let Some(alpha_p) = pivot.alpha.get(pivot.leaving) else {
            return Ok(true);
        };
        match self {
            DualWeights::Dantzig => Ok(false),
            DualWeights::SteepestEdge { weights, tau } => {
                let mut norm_sq = 0.0;
                for &row in pivot.rho.touched() {
                    let entry = pivot.rho.get(row).ok_or(Error::DimensionMismatch)?;
                    norm_sq += entry * entry;
                }
                weights.update_steepest_on(
                    crate::engine::kernel::PivotWeightStep {
                        leaving: pivot.leaving,
                        alpha_p,
                        ref_norm_sq: norm_sq,
                    },
                    |_| 0.0,
                    pivot.alpha,
                    |pos| pos,
                    |pos| {
                        Ok(if tau.is_marked(pos) {
                            tau.get(pos).ok_or(Error::DimensionMismatch)?
                        } else {
                            0.0
                        })
                    },
                )?;
                Ok(false)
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
                let reset = weights.update_devex_on(
                    crate::engine::kernel::PivotWeightStep {
                        leaving: pivot.leaving,
                        alpha_p,
                        ref_norm_sq: norm_sq,
                    },
                    DEVEX_GROWTH_LIMIT,
                    pivot.alpha,
                    |pos| pos,
                )?;
                *updates = updates.saturating_add(1);
                Ok(reset || *updates >= DEFAULT_DEVEX_RESET_PERIOD)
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
