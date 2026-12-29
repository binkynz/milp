//! Row/column classification, priority-bucketed FIFO singleton queues, and pivot tie-breaking
//! for crash basis construction.

use std::cmp::Ordering;
use std::collections::VecDeque;

use milp_core::index::{BitSet, Key};

use super::partition::Status;
use crate::lp::ScaledRange;
use crate::types::LpCol;

pub(super) const DIAG_RATIO: f64 = 1e-3;
pub(super) const MIN_PIVOT_ABS: f64 = 1e-12;
const PRIORITY_LEVELS: usize = 4;

/// Nonbasic bound orientation for crash basis construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CrashMode {
    /// Orient two-sided nonbasic variables to favor dual feasibility against `y = 0`.
    Dual,
    /// Orient two-sided nonbasic variables to the finite bound nearest zero.
    Primal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LineClass {
    /// Priority 3: equality row or free column.
    Top,
    /// Priority 2: inequality row or one-sided column.
    Mid,
    /// Priority 1: ranged row or two-sided column.
    Low,
    /// Priority 0: free row or fixed column (excluded from pivoting).
    Excluded,
}

impl LineClass {
    pub(super) fn classify_row(range: ScaledRange) -> Self {
        if range.is_fixed() {
            Self::Top
        } else if range.is_free() {
            Self::Excluded
        } else if range.is_lower_finite() && range.is_upper_finite() {
            Self::Low
        } else {
            Self::Mid
        }
    }

    pub(super) fn classify_col(range: ScaledRange) -> Self {
        if range.is_fixed() {
            Self::Excluded
        } else if range.is_free() {
            Self::Top
        } else if range.is_lower_finite() && range.is_upper_finite() {
            Self::Low
        } else {
            Self::Mid
        }
    }

    pub(super) const fn priority(self) -> u8 {
        match self {
            Self::Top => 3,
            Self::Mid => 2,
            Self::Low => 1,
            Self::Excluded => 0,
        }
    }

    pub(super) const fn is_excluded(self) -> bool {
        matches!(self, Self::Excluded)
    }
}

/// Priority-bucketed FIFO singleton queues (higher priority popped first, FIFO within tier).
pub(super) struct SingletonQueues<K: Key> {
    buckets: [VecDeque<K>; PRIORITY_LEVELS],
    queued: BitSet<K>,
}

impl<K: Key> SingletonQueues<K> {
    pub(super) fn new(len: u32) -> Self {
        Self {
            buckets: [
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
            ],
            queued: BitSet::new(len),
        }
    }

    pub(super) fn push(&mut self, prio: u8, key: K) {
        if let Some(bucket) = self.buckets.get_mut(usize::from(prio))
            && self.queued.insert(key)
        {
            bucket.push_back(key);
        }
    }

    pub(super) fn top_priority(&self) -> Option<u8> {
        for prio in (0..PRIORITY_LEVELS).rev() {
            if self.buckets.get(prio).is_some_and(|q| !q.is_empty()) {
                return u8::try_from(prio).ok();
            }
        }
        None
    }

    pub(super) fn pop(&mut self) -> Option<K> {
        for prio in (0..PRIORITY_LEVELS).rev() {
            if let Some(bucket) = self.buckets.get_mut(prio)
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
    pub(super) priority: u8,
    pub(super) col_deg: u32,
    pub(super) ratio: f64,
    pub(super) col: LpCol,
}

impl CandidateKey {
    pub(super) fn is_better_than(&self, best: &Self) -> bool {
        match self.priority.cmp(&best.priority) {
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

pub(super) fn nonbasic_status(range: ScaledRange, min_cost: f64, mode: CrashMode) -> Status {
    if range.is_fixed() {
        return Status::Fixed;
    }
    match (range.is_lower_finite(), range.is_upper_finite()) {
        (false, false) => Status::Free,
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
                if range.upper().abs().total_cmp(&range.lower().abs()).is_lt() {
                    Status::AtUpper
                } else {
                    Status::AtLower
                }
            }
        },
    }
}

pub(super) fn is_nonzero(val: f64) -> bool {
    val.is_finite() && val.abs().total_cmp(&0.0).is_gt()
}

pub(super) fn is_good_pivot(abs_a: f64, col_max: f64) -> bool {
    abs_a.is_finite()
        && col_max.is_finite()
        && col_max.total_cmp(&0.0).is_gt()
        && abs_a.total_cmp(&MIN_PIVOT_ABS).is_ge()
        && abs_a.total_cmp(&(DIAG_RATIO * col_max)).is_ge()
}
