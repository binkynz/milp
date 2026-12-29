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
use milp_core::util::{u32_to_usize, usize_to_u64};

pub use super::crash_classify::CrashMode;
use super::crash_classify::{
    ActiveSubmatrix, CandidateKey, LineClass, SingletonQueues, is_good_pivot, is_nonzero,
    meter_crash, nonbasic_status, seed_singletons, unique_active_col, unique_active_row,
};
use super::partition::Partition;
use crate::lp::ScaledLp;
use crate::types::{Error, LpCol, LpRow, Position, RunControl, logical_col, structural_col};

type CoreHeap = BinaryHeap<(u8, Reverse<u32>, Reverse<LpRow>)>;

struct SingletonTarget<'a> {
    active: &'a mut ActiveSubmatrix,
    partition: &'a mut Partition,
    singletons: (
        &'a mut SingletonQueues<LpRow>,
        &'a mut SingletonQueues<LpCol>,
    ),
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
/// # Errors
/// Returns [`Error::Capacity`] on overflow or [`Error::DimensionMismatch`] on invalid metadata.
pub fn build_crash_basis(lp: &ScaledLp, mode: CrashMode) -> Result<Partition, Error> {
    build_crash_basis_inner(lp, mode, None)
}

/// Builds a deterministic crash basis while charging setup work to `control`.
/// # Errors
/// Returns [`Error::LimitReached`] on stop, [`Error::Capacity`], or [`Error::DimensionMismatch`].
#[expect(
    clippy::redundant_pub_crate,
    reason = "re-exported as pub(crate) from crate::basis"
)]
pub(crate) fn build_crash_basis_metered(
    lp: &ScaledLp,
    mode: CrashMode,
    control: &mut RunControl<'_>,
) -> Result<Partition, Error> {
    build_crash_basis_inner(lp, mode, Some(control))
}

fn build_crash_basis_inner(
    lp: &ScaledLp,
    mode: CrashMode,
    mut control: Option<&mut RunControl<'_>>,
) -> Result<Partition, Error> {
    let var_u32 = lp.var_count_u32();
    let row_u32 = lp.row_count_u32();
    let var_count = u32_to_usize(var_u32);
    let row_count = u32_to_usize(row_u32);
    let init_ops = usize_to_u64(var_count.saturating_add(row_count));
    meter_crash(&mut control, init_ops)?;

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
    meter_crash(&mut control, usize_to_u64(lp.by_col().nnz()))?;

    let (state, mut active) = CrashState::new(lp, var_u32, row_u32, mode)?;
    let (mut row_q, mut col_q) = seed_singletons(
        lp.row_count_u32(),
        lp.var_count_u32(),
        &state.row_class,
        &state.col_class,
        &active,
    );
    state.eliminate_singletons(
        &mut active,
        &mut partition,
        &mut row_q,
        &mut col_q,
        &mut control,
    )?;
    state.eliminate_core(&mut active, &mut partition, &mut control)?;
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

    fn eliminate_singletons(
        &self,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
        row_q: &mut SingletonQueues<LpRow>,
        col_q: &mut SingletonQueues<LpCol>,
        control: &mut Option<&mut RunControl<'_>>,
    ) -> Result<(), Error> {
        let mut pending_ops = 0_u64;
        loop {
            let pick_col = match (col_q.top_priority(), row_q.top_priority()) {
                (Some(cp), Some(rp)) => cp > rp,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            pending_ops = pending_ops.saturating_add(1);
            if pick_col {
                if let Some(col) = col_q.pop() {
                    pending_ops = pending_ops.saturating_add(
                        self.try_col_singleton(col, active, partition, row_q, col_q)?,
                    );
                }
            } else if let Some(row) = row_q.pop() {
                pending_ops = pending_ops
                    .saturating_add(self.try_row_singleton(row, active, partition, row_q, col_q)?);
            }
            if pending_ops >= 256 {
                meter_crash(control, pending_ops)?;
                pending_ops = 0;
            }
        }
        if pending_ops > 0 {
            meter_crash(control, pending_ops)?;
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
    ) -> Result<u64, Error> {
        if !active.cols.contains(col) || active.col_deg.get(col).copied() != Some(1) {
            return Ok(0);
        }
        let Some((row, abs_a)) = unique_active_row(self.lp, col, active)? else {
            return Ok(0);
        };
        let r_class = self
            .row_class
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if r_class.is_excluded() {
            return Ok(0);
        }
        let mut target = SingletonTarget {
            active,
            partition,
            singletons: (row_q, col_q),
        };
        self.try_singleton_pivot(row, col, abs_a, &mut target)
    }

    fn try_row_singleton(
        &self,
        row: LpRow,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
        row_q: &mut SingletonQueues<LpRow>,
        col_q: &mut SingletonQueues<LpCol>,
    ) -> Result<u64, Error> {
        let row_excluded = self
            .row_class
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)?
            .is_excluded();
        if !active.rows.contains(row) || active.row_deg.get(row).copied() != Some(1) || row_excluded
        {
            return Ok(0);
        }
        let Some((col, abs_a)) = unique_active_col(self.lp, row, active)? else {
            return Ok(0);
        };
        let mut target = SingletonTarget {
            active,
            partition,
            singletons: (row_q, col_q),
        };
        self.try_singleton_pivot(row, col, abs_a, &mut target)
    }

    fn try_singleton_pivot(
        &self,
        row: LpRow,
        col: LpCol,
        abs_a: f64,
        target: &mut SingletonTarget<'_>,
    ) -> Result<u64, Error> {
        let max_a = self
            .col_max
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if !is_good_pivot(abs_a, max_a) {
            return Ok(0);
        }
        self.apply_pivot(row, col, target.partition)?;
        self.deactivate_pair(
            row,
            col,
            target.active,
            Some((target.singletons.0, target.singletons.1)),
            None,
        )
    }

    fn eliminate_core(
        &self,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
        control: &mut Option<&mut RunControl<'_>>,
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
        let mut pending_ops = 0_u64;
        let bump = |pending: &mut u64, delta: u64, ctrl: &mut Option<&mut RunControl<'_>>| {
            *pending = pending.saturating_add(delta);
            if *pending >= 256 {
                let charge = *pending;
                *pending = 0;
                return meter_crash(ctrl, charge);
            }
            Ok(())
        };
        while let Some((_, Reverse(queued_deg), Reverse(row))) = heap.pop() {
            if !active.rows.contains(row) || active.row_deg.get(row).copied() != Some(queued_deg) {
                bump(&mut pending_ops, 1, control)?;
                continue;
            }
            let Some(col) = self.best_row_pivot(row, active)? else {
                bump(&mut pending_ops, 1, control)?;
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
            let mut delta = self.deactivate_pair(row, col, active, None, Some(&mut heap))?;
            for &other in &exclude_buf {
                if active.cols.remove(other) {
                    if let Some(d) = active.col_deg.get_mut(other) {
                        *d = 0;
                    }
                    delta = delta.saturating_add(self.decrement_rows_in_col(
                        other,
                        active,
                        None,
                        Some(&mut heap),
                    )?);
                }
            }
            bump(&mut pending_ops, delta, control)?;
        }
        if pending_ops > 0 {
            meter_crash(control, pending_ops)?;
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
        let leaving = nonbasic_status(range, 0.0, self.mode);
        let _ = partition.swap(Position::new(row.get()), structural_col(col), leaving)?;
        Ok(())
    }

    fn deactivate_pair(
        &self,
        row: LpRow,
        col: LpCol,
        active: &mut ActiveSubmatrix,
        singletons: Option<(&mut SingletonQueues<LpRow>, &mut SingletonQueues<LpCol>)>,
        heap: Option<&mut CoreHeap>,
    ) -> Result<u64, Error> {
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
        let mut touched = usize_to_u64(cols.len());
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
        touched = touched.saturating_add(self.decrement_rows_in_col(col, active, row_q, heap)?);
        Ok(touched)
    }

    fn decrement_rows_in_col(
        &self,
        col: LpCol,
        active: &mut ActiveSubmatrix,
        mut row_q: Option<&mut SingletonQueues<LpRow>>,
        mut heap: Option<&mut CoreHeap>,
    ) -> Result<u64, Error> {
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
        Ok(usize_to_u64(rows.len()))
    }
}
