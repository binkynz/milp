//! Dense triangular sweeps and reusable Forrest-Tomlin elimination scratch buffers.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::index::{CapacityError, IndexVec, TableKind, define_index_id};
use milp_core::sparse::Scattered;

use super::api::FactorPrecision;
use super::dd_refine::refine_btran;
use super::lu::{Factorization, ORDER_TOMBSTONE};
use super::partition::Partition;
use super::solve::{Adjacency, SolveScratch, UpperCols, UpperRows, btran_core};
use crate::lp::ScaledLp;
use crate::types::{Col, Error, Position, RunControl, logical_col, structural_col};

define_index_id! {
    /// Typed rank position in `upper.order` during Forrest-Tomlin row elimination.
    pub(super) struct ElimRank;
}

/// Reusable Forrest-Tomlin leaving-row elimination buffers.
#[derive(Clone, Debug)]
pub(super) struct EtaElimScratch {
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
    pub(super) fn begin(&mut self, rank_cap: usize) -> Result<(), Error> {
        let cap_u32 = u32::try_from(rank_cap)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, rank_cap))?;
        self.work.ensure_len(cap_u32);
        self.work.clear();
        self.heap.clear();
        Ok(())
    }

    pub(super) fn add(&mut self, rank: usize, delta: f64) -> Result<(), Error> {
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

    pub(super) fn pop_next(&mut self) -> Result<Option<(usize, f64)>, Error> {
        let Some(Reverse(key)) = self.heap.pop() else {
            return Ok(None);
        };
        let val = self.work.get(key).ok_or(Error::DimensionMismatch)?;
        Ok(Some((key.index(), val)))
    }

    pub(super) fn reserve_heap(&mut self, additional: usize) {
        self.heap.reserve(additional);
    }

    pub(super) fn clear(&mut self) {
        self.work.clear();
        self.heap.clear();
    }

    pub(super) fn entries(&self) -> &[(Position, f64)] {
        &self.entries
    }

    pub(super) fn clear_entries(&mut self) {
        self.entries.clear();
    }

    pub(super) fn push_entry(&mut self, slot: Position, mult: f64) {
        self.entries.push((slot, mult));
    }
}

pub(super) fn sweep_lower(
    factor: &Factorization,
    work: &mut IndexVec<Position, f64>,
) -> Result<(), Error> {
    let dim = factor.dim();
    for idx in 0..dim {
        let raw =
            u32::try_from(idx).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
        let step = Position::new(raw);
        let val = work.get(step).copied().ok_or(Error::DimensionMismatch)?;
        if val == 0.0 {
            continue;
        }
        let (rows, mults) = factor
            .lower
            .cols
            .line(raw)
            .ok_or(Error::DimensionMismatch)?;
        for (&row, &mult) in rows.iter().zip(mults) {
            *work.get_mut(row).ok_or(Error::DimensionMismatch)? -= mult * val;
        }
    }
    Ok(())
}

pub(super) fn sweep_upper(
    factor: &Factorization,
    work: &mut IndexVec<Position, f64>,
) -> Result<(), Error> {
    let u_cols = UpperCols(&factor.upper.mat);
    for &step in factor.upper.order.iter().rev() {
        if step != ORDER_TOMBSTONE {
            sweep_pivot(factor, step, &u_cols, work)?;
        }
    }
    Ok(())
}

pub(super) fn sweep_upper_transpose(
    factor: &Factorization,
    work: &mut IndexVec<Position, f64>,
) -> Result<(), Error> {
    let u_rows = UpperRows(&factor.upper.mat);
    for &step in &factor.upper.order {
        if step != ORDER_TOMBSTONE {
            sweep_pivot(factor, step, &u_rows, work)?;
        }
    }
    Ok(())
}

fn sweep_pivot(
    factor: &Factorization,
    step: Position,
    edges: &impl Adjacency,
    work: &mut IndexVec<Position, f64>,
) -> Result<(), Error> {
    let slot_val = work.get_mut(step).ok_or(Error::DimensionMismatch)?;
    if *slot_val == 0.0 {
        return Ok(());
    }
    *slot_val *= factor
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

pub(super) fn sweep_lower_transpose(
    factor: &Factorization,
    work: &mut IndexVec<Position, f64>,
) -> Result<(), Error> {
    let dim = factor.dim();
    for idx in (0..dim).rev() {
        let raw =
            u32::try_from(idx).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
        let step = Position::new(raw);
        let (rows, mults) = factor
            .lower
            .cols
            .line(raw)
            .ok_or(Error::DimensionMismatch)?;
        let mut delta = 0.0_f64;
        for (&row, &mult) in rows.iter().zip(mults) {
            let val = work.get(row).copied().ok_or(Error::DimensionMismatch)?;
            if val != 0.0 {
                delta += mult * val;
            }
        }
        if delta != 0.0 {
            *work.get_mut(step).ok_or(Error::DimensionMismatch)? -= delta;
        }
    }
    Ok(())
}

/// Immutable borrowed inputs for [`extract_tableau_row_impl`].
#[derive(Clone, Copy)]
pub(super) struct TableauRowCtx<'a> {
    pub(super) factor: &'a Factorization,
    pub(super) lp: &'a ScaledLp,
    pub(super) partition: &'a Partition,
    pub(super) precision: FactorPrecision,
    pub(super) zero_tol: f64,
}

/// Computes `(B^{-1} A_N)[pos, :]` via unit `e_pos` `BTRAN` and sparse row-transpose pass.
pub(super) fn extract_tableau_row_impl(
    ctx: TableauRowCtx<'_>,
    pos: Position,
    out: &mut Scattered<Col, f64>,
    scratch: &mut SolveScratch,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    let TableauRowCtx {
        factor,
        lp,
        partition,
        precision,
        zero_tol,
    } = ctx;
    let dim = factor.dim();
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
        btran_core(
            factor,
            &unit_rhs,
            &mut pi,
            zero_tol,
            &mut scratch.work,
            &mut scratch.dfs,
        )?;
        if precision == FactorPrecision::Dd {
            refine_btran(factor, &unit_rhs, &mut pi, zero_tol, scratch, control)?;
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
