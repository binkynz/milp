//! O(nnz) initialization and partial-repair preservation for [`EdgeWeightEngine`].

use milp_core::index::BitSet;
use milp_core::util::f64_max;

use super::weights::{EdgeWeightEngine, WeightState, clamp_weight};
use crate::basis::{Basis, Partition, Status};
use crate::lp::ScaledLp;
use crate::simplex::SimplexWorkspace;
use crate::types::{
    Col, ColumnKind, Error, LpCol, Policy, Position, RunControl, classify_col, structural_col,
};

/// Maximum number of nonbasic columns initialized via exact `FTRAN` in primal steepest-edge.
const EXACT_PRIMAL_INIT_CAP: usize = 64;
/// Finite fallback weight cap when a column's squared Euclidean norm overflows `f64`.
const OVERFLOW_WEIGHT_CAP: f64 = 1e12;

/// Closed selector specifying which side of the partition populates the Devex framework.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DevexRefSet {
    Basic,
    Nonbasic,
}

/// Explicit outcome of summing squared column entries so overflow is never collapsed to `0.0`.
#[derive(Clone, Copy, Debug)]
enum NormSq {
    Finite(f64),
    Overflow,
}

impl EdgeWeightEngine<Position> {
    /// Initializes dual weights in O(nnz): exact `1.0` for all-logical bases,
    /// `max(1.0, 1 / ||a_{B_pos}||^2)` for non-logical bases, and basic membership for Devex.
    pub(super) fn reset_dual(&mut self, lp: &ScaledLp, partition: &Partition) -> Result<(), Error> {
        let row_count = partition.row_count();
        self.col_cap = partition.col_count_u32();
        let all_logical = partition.is_all_logical();
        let res = match &mut self.state {
            WeightState::Dantzig => Ok(()),
            WeightState::SteepestEdge { weights } => {
                weights.try_fill(row_count, 1.0)?;
                if all_logical {
                    Ok(())
                } else {
                    for pos in partition.basic_cols().keys() {
                        let lb = basic_inv_norm_sq(lp, partition, pos, self.floor)?;
                        *weights.get_mut(pos).ok_or(Error::DimensionMismatch)? = f64_max(1.0, lb);
                    }
                    Ok(())
                }
            }
            WeightState::Devex {
                weights,
                framework,
                updates,
            } => {
                weights.try_fill(row_count, 1.0)?;
                reset_devex_framework(partition, framework, DevexRefSet::Basic);
                *updates = 0;
                Ok(())
            }
        };
        if res.is_ok() {
            self.initialized = true;
        }
        res
    }

    /// Preserves untouched dual steepest-edge slots after singular-slot repair, reinitializing
    /// only repaired positions with their exact Cauchy-Schwarz lower bound.
    pub(super) fn repair_dual(
        &mut self,
        lp: &ScaledLp,
        partition: &Partition,
        repaired: &[(Position, Col, Status)],
    ) -> Result<(), Error> {
        if repaired.is_empty() {
            return Ok(());
        }
        match &mut self.state {
            WeightState::Dantzig => Ok(()),
            WeightState::SteepestEdge { weights } => {
                for &(pos, _, _) in repaired {
                    let lb = basic_inv_norm_sq(lp, partition, pos, self.floor)?;
                    *weights.get_mut(pos).ok_or(Error::DimensionMismatch)? = f64_max(1.0, lb);
                }
                Ok(())
            }
            WeightState::Devex {
                framework, updates, ..
            } => {
                reset_devex_framework(partition, framework, DevexRefSet::Basic);
                *updates = 0;
                Ok(())
            }
        }
    }
}

impl EdgeWeightEngine<Col> {
    /// Initializes primal column weights in O(nnz): exact `1 + ||a_j||^2` for all-logical bases,
    /// exact `FTRAN` for small non-logical bases, and nonbasic membership for Devex.
    pub(super) fn reset_primal(
        &mut self,
        lp: &ScaledLp,
        basis: &Basis,
        ws: &mut SimplexWorkspace,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.initialized = false;
        let partition = basis.partition();
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        self.col_cap = partition.col_count_u32();
        let all_logical = partition.is_all_logical();
        let res = match &mut self.state {
            WeightState::Dantzig => Ok(()),
            WeightState::Devex {
                weights,
                framework,
                updates,
            } => {
                weights.try_fill(partition.col_count(), 1.0)?;
                reset_devex_framework(partition, framework, DevexRefSet::Nonbasic);
                *updates = 0;
                Ok(())
            }
            WeightState::SteepestEdge { weights } => {
                weights.try_fill(partition.col_count(), 1.0)?;
                if all_logical {
                    for col_idx in 0..var_count {
                        let lp_col = LpCol::new(crate::types::checked_u32(
                            col_idx,
                            milp_core::index::TableKind::Columns,
                        )?);
                        let norm = match col_norm_sq(lp, lp_col)? {
                            NormSq::Finite(ns) if (1.0 + ns).is_finite() => 1.0 + ns,
                            NormSq::Finite(_) | NormSq::Overflow => OVERFLOW_WEIGHT_CAP,
                        };
                        *weights
                            .get_mut(structural_col(lp_col))
                            .ok_or(Error::DimensionMismatch)? = clamp_weight(norm, 1.0);
                    }
                    Ok(())
                } else {
                    let nonbasic_count =
                        partition.col_count().saturating_sub(partition.row_count());
                    let use_exact =
                        !basis.need_refactor() && nonbasic_count <= EXACT_PRIMAL_INIT_CAP;
                    for (col, &status) in partition.col_status().iter() {
                        if status.is_basic() {
                            continue;
                        }
                        let norm = if use_exact {
                            Basis::extract_col_scaled(lp, col, &mut ws.work_col)?;
                            basis.ftran_with(
                                &ws.work_col,
                                &mut ws.alpha,
                                policy,
                                &mut ws.solve,
                                control,
                            )?;
                            let mut sum = 1.0_f64;
                            let mut overflowed = false;
                            for &pos in ws.alpha.touched() {
                                let val = ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
                                sum += val * val;
                                if !sum.is_finite() {
                                    overflowed = true;
                                    break;
                                }
                            }
                            if overflowed { OVERFLOW_WEIGHT_CAP } else { sum }
                        } else {
                            match classify_col(var_count, row_count, col)
                                .ok_or(Error::DimensionMismatch)?
                            {
                                ColumnKind::Structural(lp_col) => match col_norm_sq(lp, lp_col)? {
                                    NormSq::Finite(ns) if (1.0 + ns).is_finite() => 1.0 + ns,
                                    NormSq::Finite(_) | NormSq::Overflow => OVERFLOW_WEIGHT_CAP,
                                },
                                ColumnKind::Logical(_) => 1.0,
                            }
                        };
                        *weights.get_mut(col).ok_or(Error::DimensionMismatch)? =
                            clamp_weight(norm, 1.0);
                    }
                    Ok(())
                }
            }
        };
        if res.is_ok() {
            self.initialized = true;
        }
        res
    }

    /// Preserves untouched primal weights after singular-slot repair.
    pub(super) fn repair_primal(
        &mut self,
        partition: &Partition,
        repaired: &[(Position, Col, Status)],
    ) -> Result<(), Error> {
        if repaired.is_empty() {
            return Ok(());
        }
        match &mut self.state {
            WeightState::Dantzig => Ok(()),
            WeightState::SteepestEdge { weights } => {
                for &(_, leaving_col, _) in repaired {
                    *weights
                        .get_mut(leaving_col)
                        .ok_or(Error::DimensionMismatch)? = 1.0;
                }
                Ok(())
            }
            WeightState::Devex {
                weights,
                framework,
                updates,
            } => {
                for &(_, leaving_col, _) in repaired {
                    *weights
                        .get_mut(leaving_col)
                        .ok_or(Error::DimensionMismatch)? = 1.0;
                }
                reset_devex_framework(partition, framework, DevexRefSet::Nonbasic);
                *updates = 0;
                Ok(())
            }
        }
    }
}

fn col_norm_sq(lp: &ScaledLp, col: LpCol) -> Result<NormSq, Error> {
    let (_, vals) = lp.col(col).ok_or(Error::DimensionMismatch)?;
    let mut sum = 0.0_f64;
    for &v in vals {
        sum += v * v;
        if !sum.is_finite() {
            return Ok(NormSq::Overflow);
        }
    }
    Ok(NormSq::Finite(sum))
}

fn basic_inv_norm_sq(
    lp: &ScaledLp,
    partition: &Partition,
    pos: Position,
    floor: f64,
) -> Result<f64, Error> {
    let col = partition.basic_col(pos).ok_or(Error::DimensionMismatch)?;
    match classify_col(lp.var_count(), lp.row_count(), col).ok_or(Error::DimensionMismatch)? {
        ColumnKind::Logical(_) => Ok(1.0),
        ColumnKind::Structural(lp_col) => match col_norm_sq(lp, lp_col)? {
            NormSq::Finite(norm_sq) if norm_sq.total_cmp(&0.0).is_gt() => {
                let inv = 1.0 / norm_sq;
                Ok(if inv.is_finite() {
                    f64_max(inv, floor)
                } else {
                    floor
                })
            }
            NormSq::Overflow | NormSq::Finite(_) => Ok(floor),
        },
    }
}

fn reset_devex_framework(partition: &Partition, framework: &mut BitSet<Col>, ref_set: DevexRefSet) {
    framework.resize(partition.col_count_u32());
    framework.clear();
    for (col, &status) in partition.col_status().iter() {
        let include = match ref_set {
            DevexRefSet::Basic => status.is_basic(),
            DevexRefSet::Nonbasic => status.is_nonbasic(),
        };
        if include {
            let _ = framework.insert(col);
        }
    }
}
