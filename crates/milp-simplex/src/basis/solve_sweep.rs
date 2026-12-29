//! Dense triangular sweeps and reusable Forrest-Tomlin elimination scratch buffers.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::index::{CapacityError, IndexVec, TableKind};
use milp_core::sparse::Scattered;
use milp_core::util::u32_to_usize;

use super::lu::{Factorization, ORDER_TOMBSTONE};
use super::partition::Partition;
use super::solve::{Adjacency, SolveScratch, UpperCols, UpperRows, btran_core};
use crate::lp::ScaledLp;
use crate::types::{Col, Error, Position, logical_col, structural_col};

/// Reusable Forrest-Tomlin leaving-row elimination buffers.
#[derive(Clone, Debug, Default)]
pub(super) struct EtaElimScratch {
    pub(super) work: Vec<f64>,
    pub(super) stamp: Vec<u32>,
    pub(super) generation: u32,
    pub(super) heap: BinaryHeap<Reverse<usize>>,
    pub(super) entries: Vec<(Position, f64)>,
}

impl EtaElimScratch {
    pub(super) fn begin(&mut self, rank_cap: usize) -> u32 {
        if self.work.len() < rank_cap {
            self.work.resize(rank_cap, 0.0);
        }
        if self.stamp.len() < rank_cap {
            self.stamp.resize(rank_cap, 0);
        }
        self.heap.clear();
        if self.generation == u32::MAX {
            self.stamp.fill(0);
            self.generation = 1;
        } else {
            self.generation += 1;
        }
        self.generation
    }

    pub(super) fn clear_heap(&mut self) {
        while let Some(Reverse(rank)) = self.heap.pop() {
            if let Some(acc) = self.work.get_mut(rank) {
                *acc = 0.0;
            }
        }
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

/// Computes `(B^{-1} A_N)[pos, :]` via unit `e_pos` `BTRAN` and sparse row-transpose pass.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit reusable workspace avoids hidden heap allocation"
)]
pub(super) fn extract_tableau_row_impl(
    factor: &Factorization,
    lp: &ScaledLp,
    partition: &Partition,
    pos: Position,
    zero_tol: f64,
    out: &mut Scattered<Col, f64>,
    scratch: &mut SolveScratch,
) -> Result<(), Error> {
    let dim = factor.dim();
    let var_count = u32_to_usize(lp.by_col().line_count());
    let col_count = var_count
        .checked_add(u32_to_usize(lp.by_row().line_count()))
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
