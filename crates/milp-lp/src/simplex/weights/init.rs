//! O(nnz) initialization, partial-repair preservation, and dual steepest-edge hysteresis control
//! for [`EdgeWeightEngine`].

use std::num::NonZeroU64;

use milp_core::clock::RunControl;
use milp_core::coord::LpCol;
use milp_core::index::{BitSet, TableKind};
use milp_core::util::f64_max;

use super::{EdgeWeightEngine, WeightState, clamp_weight};
use crate::basis::{Basis, Partition, RepairedSlot};
use crate::error::Error;
use crate::lp::{Col, ColumnKind, Position, ScaledLp};
use crate::policy::Policy;
use crate::simplex::SimplexWorkspace;

/// Maximum number of nonbasic columns initialized via exact `FTRAN` in primal steepest-edge.
const EXACT_PRIMAL_INIT_CAP: usize = 64;
/// Finite fallback weight cap when a column's squared Euclidean norm overflows `f64`.
const OVERFLOW_WEIGHT_CAP: f64 = 1e12;
/// Number of iterations per work-ratio observation window for exact-DSE <-> approx switching.
const DSE_WINDOW_ITERS: u32 = 128;
/// Number of consecutive windows tracked in the moving work-ratio switch.
const DSE_WINDOWS: usize = 3;
const DSE_WINDOWS_U8: u8 = 3;

/// Active dual steepest-edge update mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DseMode {
    /// Exact `tau = B^{-1} rho` off-diagonal updates.
    Exact,
    /// Approximate Devex-style off-diagonal updates (with exact leaving-row refresh).
    Approx {
        /// Baseline `BTRAN` work per iteration when approx mode was entered.
        entry_btran_per_iter: NonZeroU64,
        /// Number of approx updates accumulated since the latest weight refresh.
        updates: u32,
    },
}

/// Per-window `DetClock` work accumulator for dual steepest-edge hysteresis switching.
#[derive(Clone, Copy, Debug, Default)]
struct WindowWork {
    tau: u64,
    iter: u64,
    btran: u64,
}

/// `DetClock`-metered 3-window hysteresis controller switching between exact dual steepest-edge
/// (`tau = B^{-1} rho`) and approx Devex-style off-diagonal updates (while retaining exact
/// `||rho||^2 / alpha_p^2` leaving-row refresh).
#[derive(Clone, Copy, Debug)]
pub(crate) struct DseSwitch {
    mode: DseMode,
    window_idx: usize,
    iters_in_window: u32,
    filled_windows: u8,
    windows: [WindowWork; DSE_WINDOWS],
}

impl Default for DseSwitch {
    fn default() -> Self {
        Self {
            mode: DseMode::Exact,
            window_idx: 0,
            iters_in_window: 0,
            filled_windows: 0,
            windows: [WindowWork::default(); DSE_WINDOWS],
        }
    }
}

impl DseSwitch {
    pub(super) const fn is_approx(&self) -> bool {
        matches!(self.mode, DseMode::Approx { .. })
    }

    pub(super) const fn reset(&mut self) {
        self.mode = DseMode::Exact;
        self.window_idx = 0;
        self.iters_in_window = 0;
        self.filled_windows = 0;
        self.windows = [WindowWork {
            tau: 0,
            iter: 0,
            btran: 0,
        }; DSE_WINDOWS];
    }

    pub(super) const fn note_approx_update(&mut self, limit: u32) -> bool {
        if let DseMode::Approx { updates, .. } = &mut self.mode {
            *updates = updates.saturating_add(1);
            *updates >= limit
        } else {
            false
        }
    }

    pub(super) const fn clear_approx_updates(&mut self) {
        if let DseMode::Approx { updates, .. } = &mut self.mode {
            *updates = 0;
        }
    }

    pub(crate) fn record_iter(&mut self, tau_w: u64, btran_w: u64, iter_w: u64) {
        if let Some(slot) = self.windows.get_mut(self.window_idx) {
            slot.tau = slot.tau.saturating_add(tau_w);
            slot.btran = slot.btran.saturating_add(btran_w);
            slot.iter = slot.iter.saturating_add(iter_w);
        }
        self.iters_in_window = self.iters_in_window.saturating_add(1);
        if self.iters_in_window < DSE_WINDOW_ITERS {
            return;
        }
        self.iters_in_window = 0;
        self.filled_windows = self.filled_windows.saturating_add(1).min(DSE_WINDOWS_U8);
        let (tau_sum, btran_sum, iter_sum) =
            self.windows
                .iter()
                .fold((0_u64, 0_u64, 0_u64), |(t, b, i), w| {
                    (
                        t.saturating_add(w.tau),
                        b.saturating_add(w.btran),
                        i.saturating_add(w.iter),
                    )
                });
        let win_total = u64::from(DSE_WINDOW_ITERS).saturating_mul(u64::from(self.filled_windows));
        match self.mode {
            DseMode::Approx {
                entry_btran_per_iter,
                ..
            } => {
                let cur_btran_per_iter = btran_sum / win_total;
                if cur_btran_per_iter.saturating_mul(2) < entry_btran_per_iter.get() {
                    self.mode = DseMode::Exact;
                }
            }
            DseMode::Exact if iter_sum > 0 && tau_sum.saturating_mul(2) >= iter_sum => {
                let baseline =
                    NonZeroU64::new((btran_sum / win_total).max(1)).unwrap_or(NonZeroU64::MIN);
                self.mode = DseMode::Approx {
                    entry_btran_per_iter: baseline,
                    updates: 0,
                };
            }
            DseMode::Exact => {}
        }
        self.window_idx = (self.window_idx + 1) % DSE_WINDOWS;
        if let Some(slot) = self.windows.get_mut(self.window_idx) {
            *slot = WindowWork::default();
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

impl EdgeWeightEngine<Position, DseSwitch> {
    /// Initializes dual weights in O(nnz): exact `1.0` for all-logical bases,
    /// `max(1.0, 1 / ||a_{B_pos}||^2)` for non-logical bases, and basic membership for Devex.
    pub(crate) fn reset_dual(&mut self, lp: &ScaledLp, partition: &Partition) -> Result<(), Error> {
        let row_count = partition.row_count();
        self.col_cap = partition.col_count_u32();
        let all_logical = partition.is_all_logical();
        let floor = self.floor.get();
        let res = match &mut self.state {
            WeightState::Dantzig => Ok(()),
            WeightState::SteepestEdge { weights, dse } => {
                dse.clear_approx_updates();
                weights.try_fill(row_count, 1.0)?;
                if all_logical {
                    Ok(())
                } else {
                    for pos in partition.basic_cols().keys() {
                        let lb = DseMode::basic_inv_norm_sq(lp, partition, pos, floor)?;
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
                DseMode::reset_devex_framework(partition, framework, DevexRefSet::Basic);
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
    pub(crate) fn repair_dual(
        &mut self,
        lp: &ScaledLp,
        partition: &Partition,
        repaired: &[RepairedSlot],
    ) -> Result<(), Error> {
        if repaired.is_empty() {
            return Ok(());
        }
        let floor = self.floor.get();
        match &mut self.state {
            WeightState::Dantzig => Ok(()),
            WeightState::SteepestEdge { weights, .. } => {
                for slot in repaired {
                    let lb = DseMode::basic_inv_norm_sq(lp, partition, slot.slot, floor)?;
                    *weights.get_mut(slot.slot).ok_or(Error::DimensionMismatch)? = f64_max(1.0, lb);
                }
                Ok(())
            }
            WeightState::Devex {
                framework, updates, ..
            } => {
                DseMode::reset_devex_framework(partition, framework, DevexRefSet::Basic);
                *updates = 0;
                Ok(())
            }
        }
    }
}

impl EdgeWeightEngine<Col> {
    /// Initializes primal column weights in O(nnz): exact `1 + ||a_j||^2` for all-logical bases,
    /// exact `FTRAN` for small non-logical bases, and nonbasic membership for Devex.
    pub(crate) fn reset_primal(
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
                DseMode::reset_devex_framework(partition, framework, DevexRefSet::Nonbasic);
                *updates = 0;
                Ok(())
            }
            WeightState::SteepestEdge { weights, .. } => {
                weights.try_fill(partition.col_count(), 1.0)?;
                if all_logical {
                    for col_idx in 0..var_count {
                        let lp_col = LpCol::new(TableKind::Columns.check_u32(col_idx)?);
                        let norm = match DseMode::col_norm_sq(lp, lp_col)? {
                            NormSq::Finite(ns) if (1.0 + ns).is_finite() => 1.0 + ns,
                            NormSq::Finite(_) | NormSq::Overflow => OVERFLOW_WEIGHT_CAP,
                        };
                        *weights
                            .get_mut(Col::structural(lp_col))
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
                            match col
                                .classify(var_count, row_count)
                                .ok_or(Error::DimensionMismatch)?
                            {
                                ColumnKind::Structural(lp_col) => {
                                    match DseMode::col_norm_sq(lp, lp_col)? {
                                        NormSq::Finite(ns) if (1.0 + ns).is_finite() => 1.0 + ns,
                                        NormSq::Finite(_) | NormSq::Overflow => OVERFLOW_WEIGHT_CAP,
                                    }
                                }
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
    pub(crate) fn repair_primal(
        &mut self,
        partition: &Partition,
        repaired: &[RepairedSlot],
    ) -> Result<(), Error> {
        if repaired.is_empty() {
            return Ok(());
        }
        match &mut self.state {
            WeightState::Dantzig => Ok(()),
            WeightState::SteepestEdge { weights, .. } => {
                for slot in repaired {
                    *weights
                        .get_mut(slot.ejected)
                        .ok_or(Error::DimensionMismatch)? = 1.0;
                }
                Ok(())
            }
            WeightState::Devex {
                weights,
                framework,
                updates,
            } => {
                for slot in repaired {
                    *weights
                        .get_mut(slot.ejected)
                        .ok_or(Error::DimensionMismatch)? = 1.0;
                }
                DseMode::reset_devex_framework(partition, framework, DevexRefSet::Nonbasic);
                *updates = 0;
                Ok(())
            }
        }
    }
}

impl DseMode {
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
        match col
            .classify(lp.var_count(), lp.row_count())
            .ok_or(Error::DimensionMismatch)?
        {
            ColumnKind::Logical(_) => Ok(1.0),
            ColumnKind::Structural(lp_col) => match Self::col_norm_sq(lp, lp_col)? {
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

    fn reset_devex_framework(
        partition: &Partition,
        framework: &mut BitSet<Col>,
        ref_set: DevexRefSet,
    ) {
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
}
