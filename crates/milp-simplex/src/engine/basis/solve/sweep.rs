//! Dense triangular sweeps and reusable Forrest-Tomlin elimination scratch buffers.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::index::{CapacityError, IndexVec, Key, TableKind, define_index_id};
use milp_core::sparse::{Lines, Scattered};
use milp_core::util::{f64_max, usize_to_u64};

use super::super::lu::{Factorization, ORDER_TOMBSTONE, RawLines};
use super::super::partition::Partition;
use super::super::peer::PeerMatrix;
use super::super::pivot::FactorPrecision;
use super::SolveScratch;
use crate::engine::lp::ScaledLp;
use crate::engine::types::{
    Col, Error, LpRow, Position, RunControl, Stage, charge_factor_flops, logical_col,
    structural_col,
};

pub(crate) trait Adjacency {
    fn slot(&self, step: Position) -> Option<(&[Position], &[f64])>;
}

impl Adjacency for Lines<Position, f64> {
    fn slot(&self, step: Position) -> Option<(&[Position], &[f64])> {
        self.line(step.get())
    }
}

pub(crate) struct UpperCols<'a>(pub(crate) &'a PeerMatrix<Position, Position>);
pub(crate) struct UpperRows<'a>(pub(crate) &'a PeerMatrix<Position, Position>);

impl Adjacency for UpperCols<'_> {
    fn slot(&self, step: Position) -> Option<(&[Position], &[f64])> {
        self.0.col_entries(step)
    }
}

impl Adjacency for UpperRows<'_> {
    fn slot(&self, step: Position) -> Option<(&[Position], &[f64])> {
        self.0.row_entries(step)
    }
}

const DENSE_EMA_THRESHOLD: f64 = 0.15;
const EMA_PROBE_INTERVAL: u32 = 16;

/// Reusable DFS reachability state and adaptive sparsity EMA.
#[derive(Clone, Debug, Default)]
pub(crate) struct DfsScratch {
    pub(crate) seeds: Vec<(Position, f64)>,
    pub(crate) order: Vec<Position>,
    pub(crate) stack: Vec<(Position, usize)>,
    pub(crate) reach_ema: f64,
    pub(crate) dense_streak: u32,
}

impl DfsScratch {
    pub(crate) fn load<K: Key>(
        &mut self,
        rhs: &Scattered<K, f64>,
        perm: &IndexVec<K, Position>,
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

/// Reusable probe buffers for [`Factorization::check_probe_residual`].
pub(crate) struct ProbeBufs<'a> {
    pub(crate) probe: &'a mut IndexVec<Position, f64>,
    pub(crate) resid: &'a mut Vec<f64>,
}

impl Factorization {
    /// Checks whether a factorization's residual on a deterministic probe vector stays within
    /// tolerance, avoiding unnecessary Markowitz re-factorizations on well-behaved ill-conditioned
    /// bases.
    pub(crate) fn check_probe_residual(
        &self,
        dim: usize,
        basis_cols: &RawLines<LpRow>,
        max_initial: f64,
        bufs: ProbeBufs<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<bool, Error> {
        let ProbeBufs { probe, resid } = bufs;
        if dim == 0 {
            return Ok(true);
        }
        if probe.len() == dim {
            probe.fill(dim, 0.0);
        } else {
            probe.try_fill(dim, 0.0)?;
        }
        resid.clear();
        resid.resize(dim, 0.0);
        for r in 0..dim {
            let sign = if (r & 1) == 0 { 1.0 } else { -1.0 };
            if let Some(slot) = resid.get_mut(r) {
                *slot = -sign;
            }
            let inv_raw = self
                .core
                .row_perm
                .inv
                .get(LpRow::new(u32::try_from(r).map_err(|_| {
                    CapacityError::u32_overflow(TableKind::Rows, r)
                })?))
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            *probe.get_mut(inv_raw).ok_or(Error::DimensionMismatch)? = sign;
        }
        self.sweep_lower(probe)?;
        for eta in self.etas.iter() {
            eta.apply_forward(probe);
        }
        self.sweep_upper(probe)?;
        let mut probe_flops = usize_to_u64(self.current_nnz().saturating_mul(2).max(dim));
        let mut x_norm = 0.0_f64;
        for col_u in 0..basis_cols.line_count() {
            let pos = Position::new(col_u);
            let step = self
                .core
                .col_perm
                .inv
                .get(pos)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let xv = probe.get(step).copied().ok_or(Error::DimensionMismatch)?;
            if !xv.is_finite() {
                charge_factor_flops(probe_flops, control)?;
                return Ok(false);
            }
            x_norm = f64_max(x_norm, xv.abs());
            if let Some((rows, vals)) = basis_cols.line(col_u) {
                probe_flops =
                    probe_flops.saturating_add(usize_to_u64(rows.len().saturating_mul(2)));
                for (&row, &val) in rows.iter().zip(vals) {
                    if let Some(slot) = resid.get_mut(row.index()) {
                        *slot += val * xv;
                    }
                }
            }
        }
        let mut r_norm = 0.0_f64;
        for &rv in resid.iter() {
            if !rv.is_finite() {
                charge_factor_flops(probe_flops, control)?;
                return Ok(false);
            }
            r_norm = f64_max(r_norm, rv.abs());
        }
        charge_factor_flops(probe_flops, control)?;
        let tol = 1e-7 * f64_max(1.0, max_initial * x_norm);
        Ok(r_norm.total_cmp(&tol).is_le())
    }
}

define_index_id! {
    /// Typed rank position in `upper.order` during Forrest-Tomlin row elimination.
    pub(super) struct ElimRank;
}

/// Reusable Forrest-Tomlin leaving-row elimination buffers.
#[derive(Clone, Debug)]
pub(crate) struct EtaElimScratch {
    work: Scattered<ElimRank, f64>,
    heap: BinaryHeap<Reverse<ElimRank>>,
    entries: Vec<(Position, f64)>,
}

impl Default for EtaElimScratch {
    fn default() -> Self {
        Self {
            work: Scattered::new(0),
            heap: BinaryHeap::new(),
            entries: Vec::new(),
        }
    }
}

impl EtaElimScratch {
    pub(crate) fn begin(&mut self, rank_cap: usize) -> Result<(), Error> {
        let cap_u32 = u32::try_from(rank_cap)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, rank_cap))?;
        self.work.ensure_len(cap_u32);
        self.work.clear();
        self.heap.clear();
        Ok(())
    }

    pub(crate) fn add(&mut self, rank: usize, delta: f64) -> Result<(), Error> {
        let raw =
            u32::try_from(rank).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, rank))?;
        let key = ElimRank::new(raw);
        let was_marked = self.work.is_marked(key);
        self.work.accumulate(key, delta, |acc, d| acc + d)?;
        if !was_marked {
            self.heap.push(Reverse(key));
        }
        Ok(())
    }

    pub(crate) fn pop_next(&mut self) -> Result<Option<(usize, f64)>, Error> {
        let Some(Reverse(key)) = self.heap.pop() else {
            return Ok(None);
        };
        let val = self.work.get(key).ok_or(Error::DimensionMismatch)?;
        Ok(Some((key.index(), val)))
    }

    pub(crate) fn reserve_heap(&mut self, additional: usize) {
        self.heap.reserve(additional);
    }

    pub(crate) fn clear(&mut self) {
        self.work.clear();
        self.heap.clear();
    }

    pub(crate) fn entries(&self) -> &[(Position, f64)] {
        &self.entries
    }

    pub(crate) fn clear_entries(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn push_entry(&mut self, slot: Position, mult: f64) {
        self.entries.push((slot, mult));
    }
}

impl Factorization {
    pub(crate) fn sweep_lower(&self, work: &mut IndexVec<Position, f64>) -> Result<(), Error> {
        let dim = self.dim();
        for idx in 0..dim {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            let step = Position::new(raw);
            let val = work.get(step).copied().ok_or(Error::DimensionMismatch)?;
            if val == 0.0 {
                continue;
            }
            let (rows, mults) = self
                .core
                .lower
                .by_col()
                .line(raw)
                .ok_or(Error::DimensionMismatch)?;
            for (&row, &mult) in rows.iter().zip(mults) {
                *work.get_mut(row).ok_or(Error::DimensionMismatch)? -= mult * val;
            }
        }
        Ok(())
    }

    pub(crate) fn sweep_upper(&self, work: &mut IndexVec<Position, f64>) -> Result<(), Error> {
        let u_cols = UpperCols(&self.upper.mat);
        for &step in self.upper.order.iter().rev() {
            if step != ORDER_TOMBSTONE {
                self.sweep_pivot(step, &u_cols, work)?;
            }
        }
        Ok(())
    }

    pub(crate) fn sweep_upper_transpose(
        &self,
        work: &mut IndexVec<Position, f64>,
    ) -> Result<(), Error> {
        let u_rows = UpperRows(&self.upper.mat);
        for &step in &self.upper.order {
            if step != ORDER_TOMBSTONE {
                self.sweep_pivot(step, &u_rows, work)?;
            }
        }
        Ok(())
    }

    fn sweep_pivot(
        &self,
        step: Position,
        edges: &impl Adjacency,
        work: &mut IndexVec<Position, f64>,
    ) -> Result<(), Error> {
        let slot_val = work.get_mut(step).ok_or(Error::DimensionMismatch)?;
        if *slot_val == 0.0 {
            return Ok(());
        }
        *slot_val *= self
            .upper
            .diag_inv
            .get(step)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let val = *slot_val;
        let (others, mults) = edges.slot(step).ok_or(Error::DimensionMismatch)?;
        for (&other, &mult) in others.iter().zip(mults) {
            *work.get_mut(other).ok_or(Error::DimensionMismatch)? -= mult * val;
        }
        Ok(())
    }

    pub(crate) fn sweep_lower_transpose(
        &self,
        work: &mut IndexVec<Position, f64>,
    ) -> Result<(), Error> {
        let dim = self.dim();
        for idx in (0..dim).rev() {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            let step = Position::new(raw);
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
            for (&col, &mult) in cols.iter().zip(mults) {
                *work.get_mut(col).ok_or(Error::DimensionMismatch)? -= mult * val;
            }
        }
        Ok(())
    }

    /// Computes `(B^{-1} A_N)[pos, :]` via unit `e_pos` `BTRAN` and sparse row-transpose pass.
    pub(crate) fn extract_tableau_row(
        &self,
        ctx: TableauRowCtx<'_>,
        pos: Position,
        out: &mut Scattered<Col, f64>,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let TableauRowCtx {
            lp,
            partition,
            precision,
            zero_tol,
        } = ctx;
        let dim = self.dim();
        let var_count = lp.var_count();
        let col_count = var_count
            .checked_add(lp.row_count())
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, usize::MAX))?;
        let col_u32 = u32::try_from(col_count)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, col_count))?;
        if pos.index() >= dim || partition.row_count() != dim {
            return Err(Error::DimensionMismatch);
        }
        let dim_u32 =
            u32::try_from(dim).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, dim))?;
        let mut unit_rhs = std::mem::replace(&mut scratch.unit_rhs, Scattered::new(0));
        let mut pi = std::mem::replace(&mut scratch.marks_row, Scattered::new(0));
        let res = (|| {
            unit_rhs.ensure_len(dim_u32);
            unit_rhs.clear();
            unit_rhs.set(pos, 1.0)?;
            pi.ensure_len(dim_u32);
            pi.clear();
            if scratch.work.len() != dim {
                scratch.work.try_fill(dim, 0.0)?;
            }
            self.btran_core(
                &unit_rhs,
                &mut pi,
                zero_tol,
                &mut scratch.work,
                &mut scratch.dfs_btran,
            )?;
            if precision == FactorPrecision::Dd {
                self.refine_btran(&unit_rhs, &mut pi, zero_tol, scratch, control)?;
            }
            out.ensure_len(col_u32);
            out.clear();
            for &row in pi.touched() {
                let weight = pi.get(row).ok_or(Error::DimensionMismatch)?;
                if weight == 0.0 {
                    continue;
                }
                let (cols, vals) = lp.row(row).ok_or(Error::DimensionMismatch)?;
                for (&lp_col, &val) in cols.iter().zip(vals) {
                    let ext = structural_col(lp_col);
                    if !partition.is_basic(ext) {
                        out.accumulate(ext, weight * val, |acc, d| acc + d)?;
                    }
                }
                let log_col = logical_col(var_count, row)?;
                if !partition.is_basic(log_col) {
                    out.accumulate(log_col, -weight, |acc, d| acc + d)?;
                }
            }
            let has_cancelled = out.touched().iter().any(|&col| {
                out.get(col)
                    .is_some_and(|v| v.abs().total_cmp(&zero_tol).is_le())
            });
            if has_cancelled {
                scratch.tab_keep.clear();
                for &col in out.touched() {
                    let val = out.get(col).ok_or(Error::DimensionMismatch)?;
                    if val.abs().total_cmp(&zero_tol).is_gt() {
                        scratch.tab_keep.push((col, val));
                    }
                }
                out.clear();
                for &(col, val) in &scratch.tab_keep {
                    out.set(col, val)?;
                }
            }
            Ok(())
        })();
        unit_rhs.clear();
        pi.clear();
        scratch.unit_rhs = unit_rhs;
        scratch.marks_row = pi;
        res
    }
}

/// Immutable borrowed inputs for [`Factorization::extract_tableau_row`].
#[derive(Clone, Copy)]
pub(crate) struct TableauRowCtx<'a> {
    pub(crate) lp: &'a ScaledLp,
    pub(crate) partition: &'a Partition,
    pub(crate) precision: FactorPrecision,
    pub(crate) zero_tol: f64,
}
