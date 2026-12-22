//! Working-set maintenance, scaled column-norm caching, and tenure purging for column sifting.
//!
//! Tracks the active structural column mask and ascending column index list `W_k` beside
//! precomputed scaled Euclidean column norms and per-column aging counters, enabling incremental
//! seed selection (`O(nnz)` metered in fixed batches) and stale-nonbasic purging with hysteresis
//! while never evicting basic variables or modified iterates.

mod purge;
mod seed;

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use milp_core::index::Key as _;

use crate::session::snapshot;
use crate::slot;
use crate::state::partition;

/// Deterministic column batch size for incremental L2 norm initialization.
pub(crate) const NORM_BATCH: u32 = 256;

/// Deterministic column batch size for incremental seed scoring.
pub(crate) const SEED_BATCH: u32 = 512;

#[derive(Clone, Debug, PartialEq)]
struct SeedCandidate {
    score: f64,
    var: slot::Var,
}

impl Eq for SeedCandidate {}

impl Ord for SeedCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.var.cmp(&self.var))
    }
}

impl PartialOrd for SeedCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Incremental state for selecting the initial working set `W_0` deterministically across chunks.
#[derive(Clone, Debug)]
pub(crate) struct SeedBuilder {
    next_col: u32,
    target: usize,
    best_row_col: Vec<Option<(f64, slot::Var)>>,
    heap: BinaryHeap<Reverse<SeedCandidate>>,
}

impl SeedBuilder {
    pub(crate) fn new(rows: u32, structurals: u32, multiplier: u32) -> SeedBuilder {
        let m = rows as usize;
        let n = structurals as usize;
        let scaled_target = m.saturating_mul(multiplier.max(1) as usize);
        let target = scaled_target.max(m.min(n)).min(n);

        SeedBuilder {
            next_col: 0,
            target,
            best_row_col: vec![None; m],
            heap: BinaryHeap::with_capacity(target.saturating_add(1)),
        }
    }

    pub(crate) fn target(&self) -> usize {
        self.target
    }

    pub(crate) fn is_finished(&self, structurals: u32) -> bool {
        self.next_col >= structurals
    }
}

/// Active column working set `W_k`, precomputed scaled norms, and aging state.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WorkingSet {
    structurals: u32,
    rows: u32,
    vars: u32,
    mask: Vec<bool>,
    active_struct: Vec<slot::Var>,
    col_norms: Vec<f64>,
    col_nnz: Vec<u32>,
    active_nnz: u64,
    stale_rounds: Vec<u16>,
    admitted_round: Vec<u32>,
    round_snapshot: Vec<(slot::Var, snapshot::Status)>,
}

impl WorkingSet {
    pub(crate) fn new(structurals: u32, rows: u32) -> WorkingSet {
        let vars = structurals.saturating_add(rows);
        let mut mask = vec![false; vars as usize];
        if let Some(logicals) = mask.get_mut(structurals as usize..) {
            logicals.fill(true);
        }
        WorkingSet {
            structurals,
            rows,
            vars,
            mask,
            active_struct: Vec::new(),
            col_norms: vec![1.0; structurals as usize],
            col_nnz: vec![0; structurals as usize],
            active_nnz: 0,
            stale_rounds: vec![0; structurals as usize],
            admitted_round: vec![0; structurals as usize],
            round_snapshot: Vec::new(),
        }
    }

    /// Resizes tables in place only when model dimensions changed, returning exact entry count
    /// touched when resizing (0 when already sized).
    pub(crate) fn ensure_dimensions(&mut self, structurals: u32, rows: u32) -> u64 {
        let vars = structurals.saturating_add(rows);
        if self.structurals == structurals && self.rows == rows && self.vars == vars {
            self.active_struct.clear();
            self.round_snapshot.clear();
            self.active_nnz = 0;
            return 0;
        }
        self.structurals = structurals;
        self.rows = rows;
        self.vars = vars;
        self.mask.resize(vars as usize, false);
        if let Some(logicals) = self.mask.get_mut(structurals as usize..) {
            logicals.fill(true);
        }
        self.active_struct.clear();
        self.col_norms.resize(structurals as usize, 1.0);
        self.col_nnz.resize(structurals as usize, 0);
        self.active_nnz = 0;
        self.stale_rounds.resize(structurals as usize, 0);
        self.admitted_round.resize(structurals as usize, 0);
        self.round_snapshot.clear();
        u64::from(structurals).saturating_add(u64::from(rows))
    }

    #[inline]
    pub(crate) fn structurals(&self) -> u32 {
        self.structurals
    }

    #[inline]
    pub(crate) fn active_len(&self) -> usize {
        self.active_struct.len()
    }

    #[inline]
    pub(crate) fn active_structurals(&self) -> &[slot::Var] {
        &self.active_struct
    }

    #[inline]
    pub(crate) fn is_active(&self, var: slot::Var) -> bool {
        self.mask.get(var.slot()).copied().unwrap_or(false)
    }

    #[inline]
    pub(crate) fn norm_of(&self, var: slot::Var) -> f64 {
        self.col_norms.get(var.slot()).copied().unwrap_or(1.0)
    }

    #[inline]
    pub(crate) fn scope(&self) -> partition::scope::ColumnScope<'_> {
        partition::scope::ColumnScope::WorkingSet {
            mask: &self.mask,
            structurals: &self.active_struct,
            nonzeros: self.active_nnz,
        }
    }

    /// Synchronizes all currently basic structural columns into `W_k` cleanly (`O(|B| + |W_k|)`),
    /// returning work units consumed.
    pub(crate) fn sync_basics(&mut self, partition: &partition::Partition, round: u32) -> u64 {
        let struct_usize = self.structurals as usize;
        let basic_slice = partition.basic_slice();
        let mut ops = u64::try_from(basic_slice.len()).unwrap_or(u64::MAX);
        let mut added = false;
        for &basic in basic_slice {
            if basic.slot() < struct_usize && self.mark_active(basic, round) {
                added = true;
            }
        }
        if added {
            ops = ops.saturating_add(
                u64::try_from(self.active_struct.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(2),
            );
            self.active_struct.sort_unstable();
            self.active_struct.dedup();
        }
        ops
    }

    /// Admits `vars` into `W_k`, recording `round` hysteresis and maintaining ascending `active_struct`,
    /// returning `(admitted_count, scan_ops)`.
    pub(crate) fn admit(&mut self, vars: &[slot::Var], round: u32) -> (u32, u64) {
        let struct_usize = self.structurals as usize;
        let mut admitted = 0_u32;
        let mut ops = u64::try_from(vars.len()).unwrap_or(u64::MAX);
        for &var in vars {
            if var.slot() < struct_usize && self.mark_active(var, round) {
                admitted = admitted.saturating_add(1);
            }
        }
        if admitted > 0 {
            ops = ops.saturating_add(
                u64::try_from(self.active_struct.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(2),
            );
            self.active_struct.sort_unstable();
            self.active_struct.dedup();
        }
        (admitted, ops)
    }

    #[inline]
    fn mark_active(&mut self, var: slot::Var, round: u32) -> bool {
        let slot = var.slot();
        let Some(bit) = self.mask.get_mut(slot) else {
            return false;
        };
        if *bit {
            return false;
        }
        *bit = true;
        self.active_struct.push(var);
        let nnz = u64::from(self.col_nnz.get(slot).copied().unwrap_or(0));
        self.active_nnz = self.active_nnz.saturating_add(nnz);
        if let Some(age) = self.stale_rounds.get_mut(slot) {
            *age = 0;
        }
        if let Some(r) = self.admitted_round.get_mut(slot) {
            *r = round;
        }
        true
    }

    #[inline]
    fn mark_seed_active(&mut self, var: slot::Var) {
        if !self.mark_active(var, 0) {
            let slot = var.slot();
            if let Some(age) = self.stale_rounds.get_mut(slot) {
                *age = 0;
            }
            if let Some(r) = self.admitted_round.get_mut(slot) {
                *r = 0;
            }
        }
    }
}
