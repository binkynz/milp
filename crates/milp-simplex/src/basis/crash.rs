//! Deterministic two-phase block-triangular crash basis construction.
//!
//! Phase 1 eliminates column and row singletons using priority-bucketed FIFO queues (no tree
//! sets). Phase 2 selects a lower-triangular core over remaining non-free rows, excluding
//! competing active columns in each pivoted row so future pivot columns stay zero there.
//! Remaining uncovered rows retain their logical slack variables.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::index::{BitSet, IndexVec};
use milp_core::units::Peak;
use milp_core::util::u32_to_usize;

pub use super::crash_classify::CrashMode;
use super::crash_classify::{
    CandidateKey, LineClass, SingletonQueues, is_good_pivot, is_nonzero, nonbasic_status,
};
use super::partition::Partition;
use crate::lp::ScaledLp;
use crate::types::{Error, LpCol, LpRow, Position, logical_col, structural_col};

type CoreHeap = BinaryHeap<(u8, Reverse<u32>, Reverse<LpRow>)>;

struct ActiveSubmatrix {
    rows: BitSet<LpRow>,
    cols: BitSet<LpCol>,
    row_deg: IndexVec<LpRow, u32>,
    col_deg: IndexVec<LpCol, u32>,
}

struct CrashState<'a> {
    lp: &'a ScaledLp,
    var_count: usize,
    mode: CrashMode,
    row_class: IndexVec<LpRow, LineClass>,
    col_class: IndexVec<LpCol, LineClass>,
    col_max: IndexVec<LpCol, f64>,
}

/// Builds a deterministic block-triangular initial basis from `lp` using `mode`.
///
/// # Errors
///
/// Returns [`Error::Capacity`] on `u32` overflow or [`Error::DimensionMismatch`] if `lp`
/// metadata is inconsistent.
pub fn build_crash_basis(lp: &ScaledLp, mode: CrashMode) -> Result<Partition, Error> {
    let var_u32 = lp.by_col().line_count();
    let row_u32 = lp.by_row().line_count();
    let var_count = u32_to_usize(var_u32);
    let row_count = u32_to_usize(row_u32);

    let mut statuses = Vec::with_capacity(var_count);
    for col_u32 in 0..var_u32 {
        let col = structural_col(LpCol::new(col_u32));
        let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
        statuses.push(nonbasic_status(range, cost, mode));
    }
    let mut partition = Partition::from_nonbasic(statuses.into_iter(), var_count, row_count)?;
    if row_count == 0 || var_count == 0 || lp.by_col().nnz() == 0 {
        return Ok(partition);
    }

    let (state, mut active) = CrashState::new(lp, var_u32, row_u32, mode)?;
    let (mut row_q, mut col_q) = state.seed_singletons(&active);
    state.eliminate_singletons(&mut active, &mut partition, &mut row_q, &mut col_q)?;
    state.eliminate_core(&mut active, &mut partition)?;
    Ok(partition)
}

impl<'a> CrashState<'a> {
    fn new(
        lp: &'a ScaledLp,
        var_u32: u32,
        row_u32: u32,
        mode: CrashMode,
    ) -> Result<(Self, ActiveSubmatrix), Error> {
        let var_count = u32_to_usize(var_u32);
        let row_count = u32_to_usize(row_u32);
        let mut row_class = IndexVec::with_capacity(row_count);
        let mut active_rows = BitSet::new(row_u32);
        for row_u in 0..row_u32 {
            let row = LpRow::new(row_u);
            let range = lp
                .col_bounds(logical_col(var_count, row)?)
                .ok_or(Error::DimensionMismatch)?;
            let _ = row_class.push(LineClass::classify_row(range))?;
            let _ = active_rows.insert(row);
        }

        let mut col_class = IndexVec::with_capacity(var_count);
        let mut col_max = IndexVec::with_capacity(var_count);
        let mut active_cols = BitSet::new(var_u32);
        let mut row_deg = IndexVec::try_constant(row_count, 0_u32)?;
        let mut col_deg = IndexVec::try_constant(var_count, 0_u32)?;

        for col_u in 0..var_u32 {
            let col = LpCol::new(col_u);
            let range = lp
                .col_bounds(structural_col(col))
                .ok_or(Error::DimensionMismatch)?;
            let class = LineClass::classify_col(range);
            let _ = col_class.push(class)?;
            let (rows, vals) = lp.col(col).ok_or(Error::DimensionMismatch)?;
            let mut peak = Peak::ZERO;
            let mut deg = 0_u32;
            let is_candidate = !class.is_excluded();
            for (&row, &val) in rows.iter().zip(vals) {
                if !is_nonzero(val) {
                    continue;
                }
                peak.raise_abs(val);
                if is_candidate {
                    deg = deg.saturating_add(1);
                    if let Some(r_deg) = row_deg.get_mut(row) {
                        *r_deg = r_deg.saturating_add(1);
                    }
                }
            }
            let _ = col_max.push(peak.get())?;
            if is_candidate {
                let _ = active_cols.insert(col);
                if let Some(c_deg) = col_deg.get_mut(col) {
                    *c_deg = deg;
                }
            }
        }

        Ok((
            Self {
                lp,
                var_count,
                mode,
                row_class,
                col_class,
                col_max,
            },
            ActiveSubmatrix {
                rows: active_rows,
                cols: active_cols,
                row_deg,
                col_deg,
            },
        ))
    }

    fn seed_singletons(
        &self,
        active: &ActiveSubmatrix,
    ) -> (SingletonQueues<LpRow>, SingletonQueues<LpCol>) {
        let mut row_q = SingletonQueues::new(self.lp.by_row().line_count());
        for (row, &deg) in active.row_deg.iter() {
            if deg == 1
                && let Some(&class) = self.row_class.get(row)
                && !class.is_excluded()
            {
                row_q.push(class.priority(), row);
            }
        }
        let mut col_q = SingletonQueues::new(self.lp.by_col().line_count());
        for (col, &deg) in active.col_deg.iter() {
            if deg == 1
                && active.cols.contains(col)
                && let Some(&class) = self.col_class.get(col)
            {
                col_q.push(class.priority(), col);
            }
        }
        (row_q, col_q)
    }

    fn eliminate_singletons(
        &self,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
        row_q: &mut SingletonQueues<LpRow>,
        col_q: &mut SingletonQueues<LpCol>,
    ) -> Result<(), Error> {
        loop {
            let pick_col = match (col_q.top_priority(), row_q.top_priority()) {
                (Some(cp), Some(rp)) => cp > rp,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if pick_col {
                if let Some(col) = col_q.pop() {
                    self.try_col_singleton(col, active, partition, row_q, col_q)?;
                }
            } else if let Some(row) = row_q.pop() {
                self.try_row_singleton(row, active, partition, row_q, col_q)?;
            }
        }
        Ok(())
    }

    fn try_col_singleton(
        &self,
        col: LpCol,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
        row_q: &mut SingletonQueues<LpRow>,
        col_q: &mut SingletonQueues<LpCol>,
    ) -> Result<(), Error> {
        if !active.cols.contains(col) || active.col_deg.get(col).copied() != Some(1) {
            return Ok(());
        }
        let Some((row, abs_a)) = self.unique_active_row(col, active)? else {
            return Ok(());
        };
        let r_class = self
            .row_class
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let max_a = self
            .col_max
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if r_class.is_excluded() || !is_good_pivot(abs_a, max_a) {
            return Ok(());
        }
        self.apply_pivot(row, col, partition)?;
        self.deactivate_pair(row, col, active, Some((row_q, col_q)), None)
    }

    fn try_row_singleton(
        &self,
        row: LpRow,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
        row_q: &mut SingletonQueues<LpRow>,
        col_q: &mut SingletonQueues<LpCol>,
    ) -> Result<(), Error> {
        if !active.rows.contains(row) || active.row_deg.get(row).copied() != Some(1) {
            return Ok(());
        }
        let r_class = self
            .row_class
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if r_class.is_excluded() {
            return Ok(());
        }
        let Some((col, abs_a)) = self.unique_active_col(row, active)? else {
            return Ok(());
        };
        let max_a = self
            .col_max
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if !is_good_pivot(abs_a, max_a) {
            return Ok(());
        }
        self.apply_pivot(row, col, partition)?;
        self.deactivate_pair(row, col, active, Some((row_q, col_q)), None)
    }

    fn eliminate_core(
        &self,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
    ) -> Result<(), Error> {
        let mut heap: CoreHeap = BinaryHeap::new();
        for (row, &deg) in active.row_deg.iter() {
            if deg > 0
                && active.rows.contains(row)
                && let Some(&class) = self.row_class.get(row)
                && !class.is_excluded()
            {
                heap.push((class.priority(), Reverse(deg), Reverse(row)));
            }
        }
        let mut exclude_buf = Vec::new();
        while let Some((_, Reverse(queued_deg), Reverse(row))) = heap.pop() {
            if !active.rows.contains(row) || active.row_deg.get(row).copied() != Some(queued_deg) {
                continue;
            }
            let Some(col) = self.best_row_pivot(row, active)? else {
                continue;
            };
            self.apply_pivot(row, col, partition)?;
            exclude_buf.clear();
            let (cols, vals) = self.lp.row(row).ok_or(Error::DimensionMismatch)?;
            for (&other, &val) in cols.iter().zip(vals) {
                if other != col && is_nonzero(val) && active.cols.contains(other) {
                    exclude_buf.push(other);
                }
            }
            self.deactivate_pair(row, col, active, None, Some(&mut heap))?;
            for &other in &exclude_buf {
                if active.cols.remove(other) {
                    if let Some(d) = active.col_deg.get_mut(other) {
                        *d = 0;
                    }
                    self.decrement_rows_in_col(other, active, None, Some(&mut heap))?;
                }
            }
        }
        Ok(())
    }

    fn best_row_pivot(&self, row: LpRow, active: &ActiveSubmatrix) -> Result<Option<LpCol>, Error> {
        let (cols, vals) = self.lp.row(row).ok_or(Error::DimensionMismatch)?;
        let mut best: Option<CandidateKey> = None;
        for (&col, &val) in cols.iter().zip(vals) {
            if !is_nonzero(val) || !active.cols.contains(col) {
                continue;
            }
            let max_a = self
                .col_max
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let abs_a = val.abs();
            if !is_good_pivot(abs_a, max_a) {
                continue;
            }
            let cand = CandidateKey {
                priority: self
                    .col_class
                    .get(col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?
                    .priority(),
                col_deg: active
                    .col_deg
                    .get(col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?,
                ratio: abs_a / max_a,
                col,
            };
            if best.as_ref().is_none_or(|cur| cand.is_better_than(cur)) {
                best = Some(cand);
            }
        }
        Ok(best.map(|c| c.col))
    }

    fn apply_pivot(&self, row: LpRow, col: LpCol, partition: &mut Partition) -> Result<(), Error> {
        let range = self
            .lp
            .col_bounds(logical_col(self.var_count, row)?)
            .ok_or(Error::DimensionMismatch)?;
        let leaving_status = nonbasic_status(range, 0.0, self.mode);
        let _ = partition.swap(
            Position::new(row.get()),
            structural_col(col),
            leaving_status,
        )?;
        Ok(())
    }

    fn deactivate_pair(
        &self,
        row: LpRow,
        col: LpCol,
        active: &mut ActiveSubmatrix,
        singletons: Option<(&mut SingletonQueues<LpRow>, &mut SingletonQueues<LpCol>)>,
        heap: Option<&mut CoreHeap>,
    ) -> Result<(), Error> {
        let _ = active.rows.remove(row);
        let _ = active.cols.remove(col);
        if let Some(d) = active.row_deg.get_mut(row) {
            *d = 0;
        }
        if let Some(d) = active.col_deg.get_mut(col) {
            *d = 0;
        }
        let (row_q, mut col_q) = match singletons {
            Some((rq, cq)) => (Some(rq), Some(cq)),
            None => (None, None),
        };
        let (cols, vals) = self.lp.row(row).ok_or(Error::DimensionMismatch)?;
        for (&other, &val) in cols.iter().zip(vals) {
            if !is_nonzero(val) || !active.cols.contains(other) {
                continue;
            }
            if let Some(deg) = active.col_deg.get_mut(other) {
                *deg = deg.saturating_sub(1);
                if *deg == 1
                    && let Some(cq) = col_q.as_deref_mut()
                    && let Some(&class) = self.col_class.get(other)
                {
                    cq.push(class.priority(), other);
                }
            }
        }
        self.decrement_rows_in_col(col, active, row_q, heap)
    }

    fn decrement_rows_in_col(
        &self,
        col: LpCol,
        active: &mut ActiveSubmatrix,
        mut row_q: Option<&mut SingletonQueues<LpRow>>,
        mut heap: Option<&mut CoreHeap>,
    ) -> Result<(), Error> {
        let (rows, vals) = self.lp.col(col).ok_or(Error::DimensionMismatch)?;
        for (&other, &val) in rows.iter().zip(vals) {
            if !is_nonzero(val) || !active.rows.contains(other) {
                continue;
            }
            let class = self
                .row_class
                .get(other)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let Some(deg) = active.row_deg.get_mut(other) else {
                continue;
            };
            let next = deg.saturating_sub(1);
            *deg = next;
            if class.is_excluded() {
                continue;
            }
            if let Some(rq) = row_q.as_deref_mut() {
                if next == 1 {
                    rq.push(class.priority(), other);
                }
            } else if next > 0
                && let Some(h) = heap.as_deref_mut()
            {
                h.push((class.priority(), Reverse(next), Reverse(other)));
            }
        }
        Ok(())
    }

    fn unique_active_row(
        &self,
        col: LpCol,
        active: &ActiveSubmatrix,
    ) -> Result<Option<(LpRow, f64)>, Error> {
        let (rows, vals) = self.lp.col(col).ok_or(Error::DimensionMismatch)?;
        for (&row, &val) in rows.iter().zip(vals) {
            if is_nonzero(val) && active.rows.contains(row) {
                return Ok(Some((row, val.abs())));
            }
        }
        Ok(None)
    }

    fn unique_active_col(
        &self,
        row: LpRow,
        active: &ActiveSubmatrix,
    ) -> Result<Option<(LpCol, f64)>, Error> {
        let (cols, vals) = self.lp.row(row).ok_or(Error::DimensionMismatch)?;
        for (&col, &val) in cols.iter().zip(vals) {
            if is_nonzero(val) && active.cols.contains(col) {
                return Ok(Some((col, val.abs())));
            }
        }
        Ok(None)
    }
}
