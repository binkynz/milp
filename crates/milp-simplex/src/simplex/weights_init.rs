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
/// Number of iterations per work-ratio observation window for exact-DSE <-> approx switching.
const DSE_WINDOW_ITERS: u32 = 128;
/// Number of consecutive windows tracked in the moving work-ratio switch.
const DSE_WINDOWS: usize = 3;
const DSE_WINDOWS_U8: u8 = 3;

/// `DetClock`-metered 3-window hysteresis controller switching between exact dual steepest-edge
/// (`tau = B^{-1} rho`) and approx Devex-style off-diagonal updates (while retaining exact
/// `||rho||^2 / alpha_p^2` leaving-row refresh).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DseSwitch {
    approx: bool,
    window_idx: usize,
    iters_in_window: u32,
    filled_windows: u8,
    approx_updates: u32,
    tau_work: [u64; DSE_WINDOWS],
    iter_work: [u64; DSE_WINDOWS],
    btran_work: [u64; DSE_WINDOWS],
    entry_btran_per_iter: u64,
}

impl DseSwitch {
    pub(super) const fn is_approx(&self) -> bool {
        self.approx
    }
    pub(super) const fn reset(&mut self) {
        self.approx = false;
        self.window_idx = 0;
        self.iters_in_window = 0;
        self.filled_windows = 0;
        self.approx_updates = 0;
        self.tau_work = [0; DSE_WINDOWS];
        self.iter_work = [0; DSE_WINDOWS];
        self.btran_work = [0; DSE_WINDOWS];
        self.entry_btran_per_iter = 0;
    }

    pub(super) const fn note_approx_update(&mut self, limit: u32) -> bool {
        self.approx_updates = self.approx_updates.saturating_add(1);
        self.approx_updates >= limit
    }

    pub(super) const fn clear_approx_updates(&mut self) {
        self.approx_updates = 0;
    }

    pub(super) fn record_iter(&mut self, tau_w: u64, btran_w: u64, iter_w: u64) {
        if let Some(slot) = self.tau_work.get_mut(self.window_idx) {
            *slot = slot.saturating_add(tau_w);
        }
        if let Some(slot) = self.btran_work.get_mut(self.window_idx) {
            *slot = slot.saturating_add(btran_w);
        }
        if let Some(slot) = self.iter_work.get_mut(self.window_idx) {
            *slot = slot.saturating_add(iter_w);
        }
        self.iters_in_window = self.iters_in_window.saturating_add(1);
        if self.iters_in_window < DSE_WINDOW_ITERS {
            return;
        }
        self.iters_in_window = 0;
        self.filled_windows = self.filled_windows.saturating_add(1).min(DSE_WINDOWS_U8);
        let tau_sum: u64 = self.tau_work.iter().fold(0, |a, &b| a.saturating_add(b));
        let btran_sum: u64 = self.btran_work.iter().fold(0, |a, &b| a.saturating_add(b));
        let iter_sum: u64 = self.iter_work.iter().fold(0, |a, &b| a.saturating_add(b));
        let win_total = u64::from(DSE_WINDOW_ITERS).saturating_mul(u64::from(self.filled_windows));
        if self.approx {
            let cur_btran_per_iter = btran_sum / win_total;
            if self.entry_btran_per_iter > 0
                && cur_btran_per_iter.saturating_mul(2) < self.entry_btran_per_iter
            {
                self.approx = false;
                self.entry_btran_per_iter = 0;
            }
        } else if iter_sum > 0 && tau_sum.saturating_mul(2) >= iter_sum {
            self.approx = true;
            self.entry_btran_per_iter = (btran_sum / win_total).max(1);
        }
        self.window_idx = (self.window_idx + 1) % DSE_WINDOWS;
        if let Some(slot) = self.tau_work.get_mut(self.window_idx) {
            *slot = 0;
        }
        if let Some(slot) = self.btran_work.get_mut(self.window_idx) {
            *slot = 0;
        }
        if let Some(slot) = self.iter_work.get_mut(self.window_idx) {
            *slot = 0;
        }
    }
}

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
        self.dse_switch.clear_approx_updates();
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
        self.dse_switch.clear_approx_updates();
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
