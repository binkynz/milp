//! Row/column classification, priority-bucketed FIFO singleton queues, and pivot tie-breaking
//! for crash basis construction.

use std::cmp::Ordering;
use std::collections::VecDeque;

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow};
use milp_core::index::{BitSet, IndexVec, Key};

use super::super::partition::NonbasicStatus;
use crate::error::Error;
use crate::lp::{ScaledLp, ScaledRange};

pub(super) const DIAG_RATIO: f64 = 1e-3;
pub(super) const MIN_PIVOT_ABS: f64 = 1e-12;
const PRIORITY_LEVELS: usize = 3;

/// Nonbasic bound orientation for crash basis construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CrashMode {
    /// Orient two-sided nonbasic variables to favor dual feasibility against `y = 0`.
    Dual,
    /// Orient two-sided nonbasic variables to the finite bound nearest zero.
    Primal,
}

/// Priority class for active (non-excluded) crash rows and columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ActiveClass {
    /// Ranged row or two-sided column.
    Low = 0,
    /// Inequality row or one-sided column.
    Mid = 1,
    /// Equality row or free column.
    Top = 2,
}

impl ActiveClass {
    pub(super) fn classify_row(range: ScaledRange) -> Option<Self> {
        if range.is_fixed() {
            Some(Self::Top)
        } else if range.is_free() {
            None
        } else if range.is_lower_finite() && range.is_upper_finite() {
            Some(Self::Low)
        } else {
            Some(Self::Mid)
        }
    }

    pub(super) fn classify_col(range: ScaledRange) -> Option<Self> {
        if range.is_fixed() {
            None
        } else if range.is_free() {
            Some(Self::Top)
        } else if range.is_lower_finite() && range.is_upper_finite() {
            Some(Self::Low)
        } else {
            Some(Self::Mid)
        }
    }

    const fn bucket_idx(self) -> usize {
        self as usize
    }
}

/// Priority-bucketed FIFO singleton queues (higher [`ActiveClass`] popped first, FIFO within tier).
pub(super) struct SingletonQueues<K: Key> {
    buckets: [VecDeque<K>; PRIORITY_LEVELS],
    queued: BitSet<K>,
}

impl<K: Key> SingletonQueues<K> {
    pub(super) fn new(len: u32) -> Self {
        Self {
            buckets: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            queued: BitSet::new(len),
        }
    }

    pub(super) fn push(&mut self, class: ActiveClass, key: K) {
        if let Some(bucket) = self.buckets.get_mut(class.bucket_idx())
            && self.queued.insert(key)
        {
            bucket.push_back(key);
        }
    }

    pub(super) fn top_priority(&self) -> Option<ActiveClass> {
        [ActiveClass::Top, ActiveClass::Mid, ActiveClass::Low]
            .into_iter()
            .find(|&class| {
                self.buckets
                    .get(class.bucket_idx())
                    .is_some_and(|q| !q.is_empty())
            })
    }

    pub(super) fn pop(&mut self) -> Option<K> {
        for class in [ActiveClass::Top, ActiveClass::Mid, ActiveClass::Low] {
            if let Some(bucket) = self.buckets.get_mut(class.bucket_idx())
                && let Some(key) = bucket.pop_front()
            {
                self.queued.remove(key);
                return Some(key);
            }
        }
        None
    }
}

pub(super) struct CandidateKey {
    pub(super) class: ActiveClass,
    pub(super) col_deg: u32,
    pub(super) ratio: f64,
    pub(super) col: LpCol,
}

impl CandidateKey {
    pub(super) fn is_better_than(&self, best: &Self) -> bool {
        match self.class.cmp(&best.class) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => match self.col_deg.cmp(&best.col_deg) {
                Ordering::Less => true,
                Ordering::Greater => false,
                Ordering::Equal => match self.ratio.total_cmp(&best.ratio) {
                    Ordering::Greater => true,
                    Ordering::Less => false,
                    Ordering::Equal => self.col < best.col,
                },
            },
        }
    }
}

/// Active row/column mask and remaining nonzero degree counts during crash construction.
pub(super) struct ActiveSubmatrix {
    pub(super) rows: BitSet<LpRow>,
    pub(super) cols: BitSet<LpCol>,
    pub(super) row_deg: IndexVec<LpRow, u32>,
    pub(super) col_deg: IndexVec<LpCol, u32>,
}

impl ActiveSubmatrix {
    pub(super) fn nonbasic_status(
        range: ScaledRange,
        min_cost: f64,
        mode: CrashMode,
    ) -> NonbasicStatus {
        if range.is_fixed() {
            return NonbasicStatus::Fixed;
        }
        match (range.is_lower_finite(), range.is_upper_finite()) {
            (false, false) => NonbasicStatus::Free,
            (true, false) => NonbasicStatus::AtLower,
            (false, true) => NonbasicStatus::AtUpper,
            (true, true) => match mode {
                CrashMode::Dual => {
                    if min_cost.total_cmp(&0.0).is_lt() {
                        NonbasicStatus::AtUpper
                    } else {
                        NonbasicStatus::AtLower
                    }
                }
                CrashMode::Primal => {
                    if range.upper().abs().total_cmp(&range.lower().abs()).is_lt() {
                        NonbasicStatus::AtUpper
                    } else {
                        NonbasicStatus::AtLower
                    }
                }
            },
        }
    }

    pub(super) fn meter_crash(
        control: &mut Option<&mut RunControl<'_>>,
        ops: u64,
    ) -> Result<(), Error> {
        if let Some(ctrl) = control.as_deref_mut() {
            ctrl.charge_ops_or_stop(CounterFamily::Setup, Ops::new(ops.div_ceil(32).max(1)))?;
        }
        Ok(())
    }

    pub(super) fn seed_singletons(
        &self,
        row_count_u32: u32,
        var_count_u32: u32,
        row_class: &IndexVec<LpRow, Option<ActiveClass>>,
        col_class: &IndexVec<LpCol, Option<ActiveClass>>,
    ) -> (SingletonQueues<LpRow>, SingletonQueues<LpCol>) {
        let mut row_q = SingletonQueues::new(row_count_u32);
        for (row, &deg) in self.row_deg.iter() {
            if deg == 1
                && let Some(&Some(class)) = row_class.get(row)
            {
                row_q.push(class, row);
            }
        }
        let mut col_q = SingletonQueues::new(var_count_u32);
        for (col, &deg) in self.col_deg.iter() {
            if deg == 1
                && self.cols.contains(col)
                && let Some(&Some(class)) = col_class.get(col)
            {
                col_q.push(class, col);
            }
        }
        (row_q, col_q)
    }

    pub(super) fn unique_active_row(
        &self,
        lp: &ScaledLp,
        col: LpCol,
    ) -> Result<Option<(LpRow, f64)>, Error> {
        let (rows, vals) = lp.col(col).ok_or(Error::DimensionMismatch)?;
        for (&row, &val) in rows.iter().zip(vals) {
            if Self::is_nonzero(val) && self.rows.contains(row) {
                return Ok(Some((row, val.abs())));
            }
        }
        Ok(None)
    }

    pub(super) fn unique_active_col(
        &self,
        lp: &ScaledLp,
        row: LpRow,
    ) -> Result<Option<(LpCol, f64)>, Error> {
        let (cols, vals) = lp.row(row).ok_or(Error::DimensionMismatch)?;
        for (&col, &val) in cols.iter().zip(vals) {
            if Self::is_nonzero(val) && self.cols.contains(col) {
                return Ok(Some((col, val.abs())));
            }
        }
        Ok(None)
    }

    /// Returns `true` for nonzero entries (`ScaledLp` guarantees all stored values are finite).
    pub(super) fn is_nonzero(val: f64) -> bool {
        val.abs().total_cmp(&0.0).is_gt()
    }

    /// Returns `true` when `abs_a` satisfies minimum magnitude and relative column-max thresholds.
    pub(super) fn is_good_pivot(abs_a: f64, col_max: f64) -> bool {
        col_max.total_cmp(&0.0).is_gt()
            && abs_a.total_cmp(&MIN_PIVOT_ABS).is_ge()
            && abs_a.total_cmp(&(DIAG_RATIO * col_max)).is_ge()
    }
}
