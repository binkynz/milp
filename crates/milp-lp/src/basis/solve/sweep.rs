//! Adaptive DFS reachability state, transpose sweeps, and tableau-row projection helpers.

use milp_core::index::{CapacityError, IndexVec, Key, TableKind};
use milp_core::kernel::KernelDispatch;
use milp_core::sparse::Scattered;

use super::super::lu::{Factorization, UpperRows, sparse_axpy_steps};
use super::super::partition::Partition;
use super::super::types::LuStep;
use super::SolveScratch;
use crate::error::{Error, Stage};
use crate::lp::{Col, Position, ScaledLp};

const DENSE_EMA_THRESHOLD: f64 = 0.15;
const EMA_PROBE_INTERVAL: u32 = 16;

/// Reusable DFS reachability state and adaptive sparsity EMA.
#[derive(Clone, Debug, Default)]
pub(crate) struct DfsScratch {
    pub(crate) seeds: Vec<(LuStep, f64)>,
    pub(crate) order: Vec<LuStep>,
    pub(crate) stack: Vec<(LuStep, usize)>,
    pub(crate) idx_buf: Vec<usize>,
    pub(crate) reach_ema: f64,
    pub(crate) dense_streak: u32,
}

impl DfsScratch {
    pub(crate) fn load<K: Key>(
        &mut self,
        rhs: &Scattered<K, f64>,
        perm: &IndexVec<K, LuStep>,
    ) -> Result<(), Error> {
        self.seeds.clear();
        for &key in rhs.touched() {
            let val = rhs.get(key).ok_or(Error::DimensionMismatch)?;
            if val == 0.0 {
                continue;
            }
            if !val.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            self.seeds
                .push((perm.get(key).copied().ok_or(Error::DimensionMismatch)?, val));
        }
        Ok(())
    }

    pub(crate) fn should_skip_dfs(&mut self) -> bool {
        if self.reach_ema.total_cmp(&DENSE_EMA_THRESHOLD).is_gt() {
            if self.dense_streak < EMA_PROBE_INTERVAL {
                self.dense_streak = self.dense_streak.saturating_add(1);
                return true;
            }
            self.dense_streak = 0;
        }
        false
    }

    pub(crate) fn observe_reach(&mut self, reach_ratio: f64) {
        self.reach_ema = 0.125 * reach_ratio + 0.875 * self.reach_ema;
        if self.reach_ema.total_cmp(&DENSE_EMA_THRESHOLD).is_le() {
            self.dense_streak = 0;
        }
    }
}

impl Factorization {
    pub(crate) fn sweep_upper_transpose(
        &self,
        work: &mut IndexVec<LuStep, f64>,
        idx_buf: &mut Vec<usize>,
    ) -> Result<(), Error> {
        let kd = KernelDispatch::new();
        let u_rows = UpperRows(&self.upper.mat);
        for &entry in &self.upper.order {
            if let Some(step) = entry.get() {
                self.sweep_pivot(kd, step, &u_rows, work, idx_buf)?;
            }
        }
        Ok(())
    }

    pub(crate) fn sweep_lower_transpose(
        &self,
        work: &mut IndexVec<LuStep, f64>,
        idx_buf: &mut Vec<usize>,
    ) -> Result<(), Error> {
        let kd = KernelDispatch::new();
        let dim = self.dim();
        for idx in (0..dim).rev() {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            let step = LuStep::new(raw);
            let val = work.get(step).copied().ok_or(Error::DimensionMismatch)?;
            if val == 0.0 {
                continue;
            }
            let (cols, mults) = self
                .core
                .lower
                .by_row()
                .line(raw)
                .ok_or(Error::DimensionMismatch)?;
            sparse_axpy_steps(kd, work, cols, mults, val, idx_buf)?;
        }
        Ok(())
    }
}

impl SolveScratch {
    /// Projects dual multipliers `pi` into nonbasic tableau row `(pi^T A_N)` and snaps
    /// cancellations.
    pub(crate) fn project_tableau_row(
        &mut self,
        lp: &ScaledLp,
        partition: &Partition,
        pi: &Scattered<milp_core::coord::LpRow, f64>,
        zero_tol: f64,
        out: &mut Scattered<Col, f64>,
    ) -> Result<(), Error> {
        let col_count = lp
            .var_count()
            .checked_add(lp.row_count())
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, usize::MAX))?;
        let col_u32 = u32::try_from(col_count)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, col_count))?;
        out.ensure_len(col_u32);
        let _ = lp.accumulate_row_transpose(pi, out, |ext| partition.is_basic(ext))?;
        // Validate finiteness before the zero-tolerance filter so NaN/Inf cannot survive.
        let mut has_cancelled = false;
        for &col in out.touched() {
            let val = out.get(col).ok_or(Error::DimensionMismatch)?;
            if !val.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Factorization,
                });
            }
            if val.abs().total_cmp(&zero_tol).is_le() {
                has_cancelled = true;
            }
        }
        if has_cancelled {
            self.tab_keep.clear();
            for &col in out.touched() {
                let val = out.get(col).ok_or(Error::DimensionMismatch)?;
                if val.abs().total_cmp(&zero_tol).is_gt() {
                    self.tab_keep.push((col, val));
                }
            }
            out.clear();
            for &(col, val) in &self.tab_keep {
                out.set(col, val)?;
            }
        }
        Ok(())
    }

    /// Validates and initializes the unit RHS `e_pos` for tableau-row extraction.
    pub(crate) fn prepare_unit_rhs(
        dim: usize,
        partition: &Partition,
        pos: Position,
        unit_rhs: &mut Scattered<Position, f64>,
    ) -> Result<(), Error> {
        if pos.index() >= dim || partition.row_count() != dim {
            return Err(Error::DimensionMismatch);
        }
        let dim_u32 =
            u32::try_from(dim).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, dim))?;
        unit_rhs.ensure_len(dim_u32);
        unit_rhs.clear();
        unit_rhs.set(pos, 1.0)?;
        Ok(())
    }
}
