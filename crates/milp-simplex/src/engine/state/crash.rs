//! Deterministic triangular and dual-friendly initial basis construction.
//!
//! Classifies rows (`Equality`, `Inequality`, `Ranged`, `Free`) and columns (`Free`,
//! `OneSided`, `TwoSided`, `Fixed`), then builds a provably nonsingular block-triangular
//! basis in two phases:
//!
//! 1. Exact singleton elimination (`front` column singletons form an upper-triangular
//!    block; `back` row singletons form a lower-triangular block).
//! 2. Greedy lower-triangular core selection over remaining non-free rows, excluding
//!    other active columns in each pivoted row so future pivot columns remain zero there.
//!
//! Every accepted pivot satisfies `|a| >= 1e-3 * col_max`. Remaining uncovered rows retain
//! their logical slack variables, falling back cleanly to an all-logical [`Partition`] when
//! no useful pivots exist or when [`RunControl`] requests an early stop.

use core::cmp::{Ordering, Reverse};
use std::collections::BTreeSet;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::{BitSet, IndexVec};
use milp_core::units::Peak;
use milp_core::util::usize_to_u64;

use super::partition::{Partition, Status, structural_col};
use crate::counter::RunControl;
use crate::engine::bound::{ScaledLp, ScaledRange};
use crate::error::{Error, TableKind};
use crate::slot::{LpCol, LpRow, Position};

const DIAG_RATIO: f64 = 1e-3;
const MIN_PIVOT_ABS: f64 = 1e-12;

/// Objective- and bound-status orientation for crash basis construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CrashMode {
    /// Orient two-sided nonbasic variables to favor dual feasibility against `y = 0`.
    Dual,
    /// Orient two-sided nonbasic variables to the finite bound nearest zero.
    Primal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RowClass {
    Equality,
    Inequality,
    Ranged,
    Free,
}

impl RowClass {
    fn classify(range: &ScaledRange) -> RowClass {
        if range.is_fixed() {
            RowClass::Equality
        } else if range.is_free() {
            RowClass::Free
        } else if range.has_lower() && range.has_upper() {
            RowClass::Ranged
        } else {
            RowClass::Inequality
        }
    }

    const fn priority(self) -> u8 {
        match self {
            RowClass::Equality => 3,
            RowClass::Inequality => 2,
            RowClass::Ranged => 1,
            RowClass::Free => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ColClass {
    Free,
    OneSided,
    TwoSided,
    Fixed,
}

impl ColClass {
    fn classify(range: &ScaledRange) -> ColClass {
        if range.is_fixed() {
            ColClass::Fixed
        } else if range.is_free() {
            ColClass::Free
        } else if range.has_lower() && range.has_upper() {
            ColClass::TwoSided
        } else {
            ColClass::OneSided
        }
    }

    const fn priority(self) -> u8 {
        match self {
            ColClass::Free => 3,
            ColClass::OneSided => 2,
            ColClass::TwoSided => 1,
            ColClass::Fixed => 0,
        }
    }
}

struct ActiveSubmatrix {
    rows: BitSet<LpRow>,
    cols: BitSet<LpCol>,
    row_deg: IndexVec<LpRow, u32>,
    col_deg: IndexVec<LpCol, u32>,
}

struct CrashQueues {
    row_singletons: BTreeSet<(Reverse<u8>, LpRow)>,
    col_singletons: BTreeSet<(Reverse<u8>, LpCol)>,
    row_general: BTreeSet<(Reverse<u8>, u32, LpRow)>,
}

struct CandidateKey {
    priority: u8,
    col_deg: u32,
    ratio: f64,
    col: LpCol,
}

impl CandidateKey {
    fn is_better_than(&self, best: &CandidateKey) -> bool {
        match self.priority.cmp(&best.priority) {
            Ordering::Greater => return true,
            Ordering::Less => return false,
            Ordering::Equal => {}
        }
        match self.col_deg.cmp(&best.col_deg) {
            Ordering::Less => return true,
            Ordering::Greater => return false,
            Ordering::Equal => {}
        }
        match self.ratio.total_cmp(&best.ratio) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => self.col < best.col,
        }
    }
}

struct CrashState<'a> {
    lp: &'a ScaledLp,
    mode: CrashMode,
    row_class: IndexVec<LpRow, RowClass>,
    col_class: IndexVec<LpCol, ColClass>,
    col_max: IndexVec<LpCol, f64>,
}

/// Builds a deterministic triangular initial basis from `lp` using `mode`.
///
/// Falls back cleanly to an all-logical basis with `mode`-consistent nonbasic statuses
/// whenever no structural pivot passes classification and diagonal-ratio checks or when
/// `control` indicates an early stop.
pub(crate) fn build_basis(
    lp: &ScaledLp,
    mode: CrashMode,
    control: &mut RunControl<'_>,
) -> Result<Partition, Error> {
    let var_count = lp.var_count();
    let row_count = lp.row_count();
    let _ = TableKind::StateCols.checked_len(var_count)?;
    let _ = TableKind::StateRows.checked_len(row_count)?;

    let mut statuses: Vec<Status> = Vec::with_capacity(var_count);
    for col_idx in 0..var_count {
        let lp_col = TableKind::StateCols.key_from_usize::<LpCol>(col_idx)?;
        let col = structural_col(lp_col);
        let range = lp.range(col).ok_or(Error::DimensionMismatch)?;
        let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
        statuses.push(CrashState::nonbasic_status(range, cost, mode));
    }
    let mut partition = Partition::from_nonbasic(statuses.into_iter(), var_count, row_count)?;

    let scan_ops = Ops::new(usize_to_u64(lp.nnz().max(row_count).max(var_count)));
    let _ = control.record(CounterFamily::Setup, scan_ops);
    if row_count == 0 || var_count == 0 || lp.nnz() == 0 || control.is_stopped() {
        return Ok(partition);
    }

    let (state, mut active) = CrashState::new(lp, mode)?;
    let mut queues = state.seed_singletons(&active);
    state.eliminate_singletons(&mut active, &mut partition, &mut queues, control)?;
    if !control.is_stopped() {
        state.seed_general_rows(&active, &mut queues);
        state.eliminate_core(&mut active, &mut partition, &mut queues, control)?;
    }
    Ok(partition)
}

impl<'a> CrashState<'a> {
    fn new(lp: &'a ScaledLp, mode: CrashMode) -> Result<(CrashState<'a>, ActiveSubmatrix), Error> {
        let row_count = lp.row_count();
        let var_count = lp.var_count();
        let rows_u32 = TableKind::StateRows.checked_len(row_count)?;
        let cols_u32 = TableKind::StateCols.checked_len(var_count)?;

        let mut row_class: IndexVec<LpRow, RowClass> = IndexVec::with_capacity(row_count);
        let mut active_rows: BitSet<LpRow> = BitSet::new(rows_u32);
        for row_idx in 0..row_count {
            let row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let range = lp.row_range(row).ok_or(Error::DimensionMismatch)?;
            let _ = row_class.push(RowClass::classify(range))?;
            let _ = active_rows.insert(row);
        }

        let mut col_class: IndexVec<LpCol, ColClass> = IndexVec::with_capacity(var_count);
        let mut col_max: IndexVec<LpCol, f64> = IndexVec::with_capacity(var_count);
        let mut active_cols: BitSet<LpCol> = BitSet::new(cols_u32);
        let mut row_deg: IndexVec<LpRow, u32> = IndexVec::constant(row_count, 0);
        let mut col_deg: IndexVec<LpCol, u32> = IndexVec::constant(var_count, 0);

        for col_idx in 0..var_count {
            let col = TableKind::StateCols.key_from_usize::<LpCol>(col_idx)?;
            let range = lp.col_range(col).ok_or(Error::DimensionMismatch)?;
            let class = ColClass::classify(range);
            let _ = col_class.push(class)?;
            let (rows, vals) = lp.col_entries(col).ok_or(Error::DimensionMismatch)?;
            let mut peak = Peak::ZERO;
            let mut deg = 0_u32;
            let is_candidate = !matches!(class, ColClass::Fixed);
            for (&row, &val) in rows.iter().zip(vals) {
                if !Self::is_nonzero(val) {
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
            CrashState {
                lp,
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

    fn seed_singletons(&self, active: &ActiveSubmatrix) -> CrashQueues {
        let mut row_singletons = BTreeSet::new();
        for (row, &deg) in active.row_deg.iter() {
            if deg == 1
                && let Some(&class) = self.row_class.get(row)
                && !matches!(class, RowClass::Free)
            {
                let _ = row_singletons.insert((Reverse(class.priority()), row));
            }
        }
        let mut col_singletons = BTreeSet::new();
        for (col, &deg) in active.col_deg.iter() {
            if deg == 1
                && active.cols.contains(col)
                && let Some(&class) = self.col_class.get(col)
            {
                let _ = col_singletons.insert((Reverse(class.priority()), col));
            }
        }
        CrashQueues {
            row_singletons,
            col_singletons,
            row_general: BTreeSet::new(),
        }
    }

    fn seed_general_rows(&self, active: &ActiveSubmatrix, queues: &mut CrashQueues) {
        queues.row_general.clear();
        for (row, &deg) in active.row_deg.iter() {
            if deg > 0
                && active.rows.contains(row)
                && let Some(&class) = self.row_class.get(row)
                && !matches!(class, RowClass::Free)
            {
                let _ = queues
                    .row_general
                    .insert((Reverse(class.priority()), deg, row));
            }
        }
    }

    fn eliminate_singletons(
        &self,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
        queues: &mut CrashQueues,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        while !control.is_stopped() {
            let pick_col = match (
                queues.col_singletons.first().copied(),
                queues.row_singletons.first().copied(),
            ) {
                (Some((Reverse(c_prio), _)), Some((Reverse(r_prio), _))) => c_prio > r_prio,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if pick_col {
                if let Some((_, col)) = queues.col_singletons.pop_first() {
                    self.try_col_singleton(col, active, partition, queues, control)?;
                }
            } else if let Some((_, row)) = queues.row_singletons.pop_first() {
                self.try_row_singleton(row, active, partition, queues, control)?;
            }
        }
        Ok(())
    }

    fn try_col_singleton(
        &self,
        col: LpCol,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
        queues: &mut CrashQueues,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if !active.cols.contains(col) || active.col_deg.get(col).copied() != Some(1) {
            return Ok(());
        }
        let Some((row, abs_a)) = self.find_unique_active_row(col, active)? else {
            return Ok(());
        };
        let row_class = self
            .row_class
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let max_a = self
            .col_max
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if matches!(row_class, RowClass::Free) || !Self::is_good_pivot(abs_a, max_a) {
            return Ok(());
        }
        self.apply_pivot(row, col, partition)?;
        let ops = self.deactivate_pair(row, col, active, queues, false)?;
        let _ = control.record(CounterFamily::Setup, Ops::new(ops));
        Ok(())
    }

    fn try_row_singleton(
        &self,
        row: LpRow,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
        queues: &mut CrashQueues,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if !active.rows.contains(row) || active.row_deg.get(row).copied() != Some(1) {
            return Ok(());
        }
        let row_class = self
            .row_class
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if matches!(row_class, RowClass::Free) {
            return Ok(());
        }
        let Some((col, abs_a)) = self.find_unique_active_col(row, active)? else {
            return Ok(());
        };
        let max_a = self
            .col_max
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if !Self::is_good_pivot(abs_a, max_a) {
            return Ok(());
        }
        self.apply_pivot(row, col, partition)?;
        let ops = self.deactivate_pair(row, col, active, queues, false)?;
        let _ = control.record(CounterFamily::Setup, Ops::new(ops));
        Ok(())
    }

    fn eliminate_core(
        &self,
        active: &mut ActiveSubmatrix,
        partition: &mut Partition,
        queues: &mut CrashQueues,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let mut exclude_buf: Vec<LpCol> = Vec::new();
        while !control.is_stopped() {
            let Some((_, _, row)) = queues.row_general.pop_first() else {
                break;
            };
            if !active.rows.contains(row) {
                continue;
            }
            let Some(col) = self.best_row_pivot(row, active)? else {
                continue;
            };
            self.apply_pivot(row, col, partition)?;
            exclude_buf.clear();
            let (cols, vals) = self.lp.row_entries(row).ok_or(Error::DimensionMismatch)?;
            for (&other, &val) in cols.iter().zip(vals) {
                if other != col && Self::is_nonzero(val) && active.cols.contains(other) {
                    exclude_buf.push(other);
                }
            }
            let mut ops = self.deactivate_pair(row, col, active, queues, true)?;
            for &other in &exclude_buf {
                ops = ops.saturating_add(self.exclude_col(other, active, queues)?);
            }
            let _ = control.record(CounterFamily::Setup, Ops::new(ops));
        }
        Ok(())
    }

    fn best_row_pivot(&self, row: LpRow, active: &ActiveSubmatrix) -> Result<Option<LpCol>, Error> {
        let (cols, vals) = self.lp.row_entries(row).ok_or(Error::DimensionMismatch)?;
        let mut best: Option<CandidateKey> = None;
        for (&col, &val) in cols.iter().zip(vals) {
            if !Self::is_nonzero(val) || !active.cols.contains(col) {
                continue;
            }
            let max_a = self
                .col_max
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let abs_a = val.abs();
            if !Self::is_good_pivot(abs_a, max_a) {
                continue;
            }
            let priority = self
                .col_class
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?
                .priority();
            let col_deg = active
                .col_deg
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let cand = CandidateKey {
                priority,
                col_deg,
                ratio: abs_a / max_a,
                col,
            };
            if best.as_ref().is_none_or(|cur| cand.is_better_than(cur)) {
                best = Some(cand);
            }
        }
        Ok(best.map(|cand| cand.col))
    }

    fn apply_pivot(&self, row: LpRow, col: LpCol, partition: &mut Partition) -> Result<(), Error> {
        let row_range = self.lp.row_range(row).ok_or(Error::DimensionMismatch)?;
        let leaving_status = Self::nonbasic_status(row_range, 0.0, self.mode);
        let _ = partition.pivot(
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
        queues: &mut CrashQueues,
        track_general: bool,
    ) -> Result<u64, Error> {
        let mut touched = 1_u64;
        let _ = active.rows.remove(row);
        let _ = active.cols.remove(col);
        if let Some(r_deg) = active.row_deg.get_mut(row) {
            *r_deg = 0;
        }
        if let Some(c_deg) = active.col_deg.get_mut(col) {
            *c_deg = 0;
        }

        let (cols, col_vals) = self.lp.row_entries(row).ok_or(Error::DimensionMismatch)?;
        for (&other, &val) in cols.iter().zip(col_vals) {
            if !Self::is_nonzero(val) || !active.cols.contains(other) {
                continue;
            }
            touched = touched.saturating_add(1);
            if let Some(deg) = active.col_deg.get_mut(other) {
                let next = deg.saturating_sub(1);
                *deg = next;
                if !track_general && next == 1 {
                    let prio = self
                        .col_class
                        .get(other)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?
                        .priority();
                    let _ = queues.col_singletons.insert((Reverse(prio), other));
                }
            }
        }

        touched = touched.saturating_add(self.decrement_rows_in_col(
            col,
            active,
            queues,
            track_general,
        )?);
        Ok(touched)
    }

    fn exclude_col(
        &self,
        col: LpCol,
        active: &mut ActiveSubmatrix,
        queues: &mut CrashQueues,
    ) -> Result<u64, Error> {
        if !active.cols.remove(col) {
            return Ok(0);
        }
        if let Some(c_deg) = active.col_deg.get_mut(col) {
            *c_deg = 0;
        }
        self.decrement_rows_in_col(col, active, queues, true)
    }

    fn decrement_rows_in_col(
        &self,
        col: LpCol,
        active: &mut ActiveSubmatrix,
        queues: &mut CrashQueues,
        track_general: bool,
    ) -> Result<u64, Error> {
        let mut touched = 0_u64;
        let (rows, vals) = self.lp.col_entries(col).ok_or(Error::DimensionMismatch)?;
        for (&other, &val) in rows.iter().zip(vals) {
            if !Self::is_nonzero(val) || !active.rows.contains(other) {
                continue;
            }
            touched = touched.saturating_add(1);
            let class = self
                .row_class
                .get(other)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let Some(deg) = active.row_deg.get_mut(other) else {
                continue;
            };
            let prev = *deg;
            let next = prev.saturating_sub(1);
            *deg = next;
            if matches!(class, RowClass::Free) {
                continue;
            }
            let prio = class.priority();
            if track_general {
                let _ = queues.row_general.remove(&(Reverse(prio), prev, other));
                if next > 0 {
                    let _ = queues.row_general.insert((Reverse(prio), next, other));
                }
            } else if next == 1 {
                let _ = queues.row_singletons.insert((Reverse(prio), other));
            }
        }
        Ok(touched)
    }

    fn find_unique_active_row(
        &self,
        col: LpCol,
        active: &ActiveSubmatrix,
    ) -> Result<Option<(LpRow, f64)>, Error> {
        let (rows, vals) = self.lp.col_entries(col).ok_or(Error::DimensionMismatch)?;
        for (&row, &val) in rows.iter().zip(vals) {
            if Self::is_nonzero(val) && active.rows.contains(row) {
                return Ok(Some((row, val.abs())));
            }
        }
        Ok(None)
    }

    fn find_unique_active_col(
        &self,
        row: LpRow,
        active: &ActiveSubmatrix,
    ) -> Result<Option<(LpCol, f64)>, Error> {
        let (cols, vals) = self.lp.row_entries(row).ok_or(Error::DimensionMismatch)?;
        for (&col, &val) in cols.iter().zip(vals) {
            if Self::is_nonzero(val) && active.cols.contains(col) {
                return Ok(Some((col, val.abs())));
            }
        }
        Ok(None)
    }

    fn nonbasic_status(range: &ScaledRange, min_cost: f64, mode: CrashMode) -> Status {
        if range.is_fixed() {
            return Status::Fixed;
        }
        match (range.has_lower(), range.has_upper()) {
            (false, false) => Status::SuperBasic,
            (true, false) => Status::AtLower,
            (false, true) => Status::AtUpper,
            (true, true) => match mode {
                CrashMode::Dual => {
                    if min_cost.total_cmp(&0.0).is_lt() {
                        Status::AtUpper
                    } else {
                        Status::AtLower
                    }
                }
                CrashMode::Primal => {
                    if range.upper.abs().total_cmp(&range.lower.abs()).is_lt() {
                        Status::AtUpper
                    } else {
                        Status::AtLower
                    }
                }
            },
        }
    }

    fn is_nonzero(val: f64) -> bool {
        val.is_finite() && val.abs().total_cmp(&0.0).is_gt()
    }

    fn is_good_pivot(abs_a: f64, col_max: f64) -> bool {
        abs_a.is_finite()
            && col_max.is_finite()
            && col_max.total_cmp(&0.0).is_gt()
            && abs_a.total_cmp(&MIN_PIVOT_ABS).is_ge()
            && abs_a.total_cmp(&(DIAG_RATIO * col_max)).is_ge()
    }
}
