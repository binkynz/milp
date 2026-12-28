//! Hyper-sparse FTRAN (`B x = b`) and BTRAN (`B^T y = c`) triangular solves.
//!
//! Every triangular stage follows Gilbert and Peierls: an iterative depth-first search
//! finds the steps the solve can reach from its nonzeros, and arithmetic then runs over
//! those steps in topological order. A 64-bit modulo support mask skips untouched row
//! etas in O(1), and an adaptive exponential moving average (`reach_ema`) switches
//! cleanly to direct dense sweeps when sustained reach exceeds the sparsity threshold.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::index::{IndexVec, Key};
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, u32_to_usize, u64_to_f64, usize_to_u64};

use super::arena::{EtaArena, PeerSlots, RowEta, SparseSlots};
use super::{Factorization, ORDER_TOMBSTONE};
use crate::error::{Error, Stage, TableKind};
use crate::slot::{LpRow, Position};

/// Sparse solves fall back to dense sweeps once `reach * DENSE_REACH_DIVISOR > dim`.
const DENSE_REACH_DIVISOR: usize = 10;

/// Adaptive `reach_ema` threshold above which DFS is skipped in favor of direct dense sweeps.
const DENSE_EMA_THRESHOLD: f64 = 0.15;

/// Synthetic reach fraction fed into `reach_ema` when a stage exceeds the sparse reach cap.
const DENSE_OVERFLOW_RATIO: f64 = 0.30;

/// Number of consecutive direct dense solves before probing with DFS again.
const EMA_PROBE_INTERVAL: u32 = 16;

/// Uniform read-only adjacency view shared by packed `L` and peer-linked `U` arenas.
trait Adjacency {
    fn slot(&self, step: Position) -> Option<(&[Position], &[f64])>;
    fn slot_indices(&self, step: Position) -> Option<&[Position]>;
}

impl Adjacency for SparseSlots {
    #[inline]
    fn slot(&self, step: Position) -> Option<(&[Position], &[f64])> {
        SparseSlots::slot(self, step)
    }

    #[inline]
    fn slot_indices(&self, step: Position) -> Option<&[Position]> {
        SparseSlots::slot_indices(self, step)
    }
}

impl Adjacency for PeerSlots<Position, Position> {
    #[inline]
    fn slot(&self, step: Position) -> Option<(&[Position], &[f64])> {
        PeerSlots::slot(self, step)
    }

    #[inline]
    fn slot_indices(&self, step: Position) -> Option<&[Position]> {
        PeerSlots::slot(self, step).map(|(indices, _)| indices)
    }
}

/// Reusable DFS reachability buffers and adaptive sparsity EMA avoiding per-solve allocations.
#[derive(Clone, Debug, Default)]
pub(crate) struct DfsScratch {
    /// Nonzero right-hand side entries of the current stage.
    seeds: Vec<(Position, f64)>,
    /// Reached steps, in topological order once a search completes.
    order: Vec<Position>,
    /// Open steps with the index of their next unvisited child.
    stack: Vec<(Position, usize)>,
    /// Exponential moving average of `reach / dim` (`0.125 * reach + 0.875 * prev`).
    reach_ema: f64,
    /// Consecutive direct dense solves executed while `reach_ema` exceeds the threshold.
    dense_streak: u32,
}

impl DfsScratch {
    /// Loads the nonzero entries of `rhs` as seeds, mapping keys to steps through `perm`.
    fn load<K: Key>(
        &mut self,
        rhs: &Scattered<K>,
        perm: &IndexVec<K, Position>,
        stage: Stage,
    ) -> Result<(), Error> {
        self.seeds.clear();
        for &key in rhs.touched() {
            let val = rhs.get(key).ok_or(Error::DimensionMismatch)?;
            if val == 0.0 {
                continue;
            }
            if !val.is_finite() {
                return Err(Error::NumericalFailure { stage });
            }
            let step = perm.get(key).copied().ok_or(Error::DimensionMismatch)?;
            self.seeds.push((step, val));
        }
        Ok(())
    }

    /// Returns `true` when sustained dense reach should skip DFS and run dense sweeps directly.
    fn should_skip_dfs(&mut self) -> bool {
        if self.reach_ema.total_cmp(&DENSE_EMA_THRESHOLD).is_gt() {
            if self.dense_streak < EMA_PROBE_INTERVAL {
                self.dense_streak = self.dense_streak.saturating_add(1);
                return true;
            }
            self.dense_streak = 0;
        }
        false
    }

    /// Updates `reach_ema` via `0.125 * reach_ratio + 0.875 * prev`.
    fn observe_reach(&mut self, reach_ratio: f64) {
        self.reach_ema = 0.125 * reach_ratio + 0.875 * self.reach_ema;
        if self.reach_ema.total_cmp(&DENSE_EMA_THRESHOLD).is_le() {
            self.dense_streak = 0;
        }
    }

    /// Returns the current normalized reach EMA (`0.0..=1.0`).
    #[cfg(test)]
    pub(super) const fn reach_ema(&self) -> f64 {
        self.reach_ema
    }
}

/// Reusable Forrest-Tomlin leaving-row elimination buffers avoiding per-pivot allocations.
#[derive(Clone, Debug, Default)]
pub(crate) struct EtaElimScratch {
    /// Dense rank-indexed accumulator for leaving-row elimination.
    pub(super) work: Vec<f64>,
    /// Generation stamps marking ranks currently queued in `heap`.
    pub(super) stamp: Vec<u32>,
    /// Current generation stamp (wrapping to `1` on overflow triggers a one-time clear).
    pub(super) generation: u32,
    /// Min-heap of active ranks for ascending Forrest-Tomlin row elimination.
    pub(super) heap: BinaryHeap<Reverse<usize>>,
    /// Reusable multiplier output buffer committed into [`EtaArena`] on success.
    pub(super) entries: Vec<(Position, f64)>,
}

impl EtaElimScratch {
    /// Prepares reusable eta-elimination buffers sized for `rank_cap` and returns the active stamp.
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

    /// Zeroes any remaining nonzero rank accumulators after an early error exit.
    pub(super) fn clear_heap(&mut self) {
        while let Some(Reverse(rank)) = self.heap.pop() {
            if let Some(acc) = self.work.get_mut(rank) {
                *acc = 0.0;
            }
        }
    }
}

/// Steps touched by a sparse solve, with their values held in `work`.
struct Reach<'a, K> {
    marks: &'a mut Scattered<K>,
    work: &'a mut IndexVec<Position, f64>,
    limit: usize,
    touched_mask: u64,
}

impl<'a, K: Key> Reach<'a, K> {
    fn new(marks: &'a mut Scattered<K>, work: &'a mut IndexVec<Position, f64>) -> Reach<'a, K> {
        let limit = work.len() / DENSE_REACH_DIVISOR;
        Reach {
            marks,
            work,
            limit,
            touched_mask: 0,
        }
    }

    /// Marks `step` with value zero, returning `false` if it was already marked.
    #[inline]
    fn enter(&mut self, step: Position) -> Result<bool, Error> {
        let key = K::from_index(step.get());
        if self.marks.is_marked(key) {
            return Ok(false);
        }
        self.marks.set(key, 0.0)?;
        self.touched_mask |= EtaArena::slot_bit(step);
        *self.work.get_mut(step).ok_or(Error::DimensionMismatch)? = 0.0;
        Ok(true)
    }

    /// Returns the value at `step`, which is zero unless marked.
    #[inline]
    fn value(&self, step: Position) -> Result<f64, Error> {
        if self.marks.is_marked(K::from_index(step.get())) {
            self.work.get(step).copied().ok_or(Error::DimensionMismatch)
        } else {
            Ok(0.0)
        }
    }

    /// Marks every step reachable from the seeds along `edges` and loads the seed values.
    fn search(&mut self, edges: &impl Adjacency, dfs: &mut DfsScratch) -> Result<bool, Error> {
        let dim = self.work.len();
        dfs.order.clear();
        dfs.stack.clear();
        self.marks.clear();
        self.touched_mask = 0;
        if dfs.seeds.len() > self.limit {
            if dim > 0 {
                let ratio =
                    u64_to_f64(usize_to_u64(dfs.seeds.len())) / u64_to_f64(usize_to_u64(dim));
                dfs.observe_reach(f64_max(ratio, DENSE_OVERFLOW_RATIO));
            }
            return Ok(false);
        }
        for &(seed, _) in &dfs.seeds {
            if !self.enter(seed)? {
                continue;
            }
            dfs.stack.push((seed, 0));
            while let Some((step, next_idx)) = dfs.stack.last_mut() {
                let children = edges.slot_indices(*step).ok_or(Error::DimensionMismatch)?;
                let Some(&child) = children.get(*next_idx) else {
                    dfs.order.push(*step);
                    let _ = dfs.stack.pop();
                    continue;
                };
                *next_idx = next_idx.saturating_add(1);
                if self.enter(child)? {
                    if self.marks.touched_count() > self.limit {
                        dfs.observe_reach(DENSE_OVERFLOW_RATIO);
                        return Ok(false);
                    }
                    dfs.stack.push((child, 0));
                }
            }
        }
        dfs.order.reverse();
        for &(seed, val) in &dfs.seeds {
            *self.work.get_mut(seed).ok_or(Error::DimensionMismatch)? = val;
        }
        if dim > 0 {
            let ratio = u64_to_f64(usize_to_u64(dfs.order.len())) / u64_to_f64(usize_to_u64(dim));
            dfs.observe_reach(ratio);
        }
        Ok(true)
    }

    /// Substitutes along `order`, scaling by `diag_inv` unless the diagonal is unit.
    fn eliminate(
        &mut self,
        order: &[Position],
        edges: &impl Adjacency,
        diag_inv: Option<&IndexVec<Position, f64>>,
    ) -> Result<(), Error> {
        for &step in order {
            let slot_val = self.work.get_mut(step).ok_or(Error::DimensionMismatch)?;
            if *slot_val == 0.0 {
                continue;
            }
            if let Some(table) = diag_inv {
                *slot_val *= table.get(step).copied().ok_or(Error::DimensionMismatch)?;
            }
            let val = *slot_val;
            let (children, mults) = edges.slot(step).ok_or(Error::DimensionMismatch)?;
            for (&child, &mult) in children.iter().zip(mults) {
                *self.work.get_mut(child).ok_or(Error::DimensionMismatch)? -= mult * val;
            }
        }
        Ok(())
    }

    /// Applies `E * w`, skipping untouched etas in O(1) via their support bitmask.
    #[inline]
    fn eta_forward(&mut self, eta: RowEta<'_>) -> Result<(), Error> {
        if (self.touched_mask & eta.src_mask()) == 0 {
            return Ok(());
        }
        let mut delta = 0.0_f64;
        for (&source, &mult) in eta.indices().iter().zip(eta.values()) {
            let val = self.value(source)?;
            if val != 0.0 {
                delta += mult * val;
            }
        }
        self.subtract(eta.target(), delta)
    }

    /// Applies `E^T * w`, skipping untouched etas in O(1) when `target` is unmarked.
    #[inline]
    fn eta_transpose(&mut self, eta: RowEta<'_>) -> Result<(), Error> {
        if !self.marks.is_marked(K::from_index(eta.target().get())) {
            return Ok(());
        }
        let val = self.value(eta.target())?;
        if val == 0.0 {
            return Ok(());
        }
        for (&source, &mult) in eta.indices().iter().zip(eta.values()) {
            self.subtract(source, mult * val)?;
        }
        Ok(())
    }

    #[inline]
    fn subtract(&mut self, step: Position, delta: f64) -> Result<(), Error> {
        if delta != 0.0 {
            let _ = self.enter(step)?;
            *self.work.get_mut(step).ok_or(Error::DimensionMismatch)? -= delta;
        }
        Ok(())
    }

    /// Replaces the seeds of `dfs` with the marked steps holding nonzero values.
    fn reseed(&self, dfs: &mut DfsScratch) -> Result<(), Error> {
        dfs.seeds.clear();
        for key in self.marks.touched() {
            let step = Position::new(key.get());
            let val = self
                .work
                .get(step)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if val != 0.0 {
                dfs.seeds.push((step, val));
            }
        }
        Ok(())
    }

    /// Resets `work` to exactly `seeds` so dense sweeps can take over.
    fn densify(&mut self, seeds: &[(Position, f64)]) -> Result<(), Error> {
        self.marks.clear();
        self.touched_mask = 0;
        self.work.fill(self.work.len(), 0.0);
        for &(step, val) in seeds {
            *self.work.get_mut(step).ok_or(Error::DimensionMismatch)? = val;
        }
        Ok(())
    }

    /// Moves values at `steps` through `perm` into the output buffer, zeroing `work`.
    fn emit(
        self,
        steps: impl Iterator<Item = Position>,
        perm: &IndexVec<Position, K>,
        zero_tol: f64,
        stage: Stage,
    ) -> Result<(), Error> {
        self.marks.clear();
        for step in steps {
            let slot_val = self.work.get_mut(step).ok_or(Error::DimensionMismatch)?;
            let val = std::mem::take(slot_val);
            if !val.is_finite() {
                return Err(Error::NumericalFailure { stage });
            }
            if val.abs().total_cmp(&zero_tol).is_le() {
                continue;
            }
            let key = perm.get(step).copied().ok_or(Error::DimensionMismatch)?;
            self.marks.set(key, val)?;
        }
        Ok(())
    }
}

impl Reach<'_, Position> {
    /// Solves `B x = rhs`, leaving `x` in the output buffer.
    fn ftran(
        mut self,
        factor: &Factorization,
        rhs: &Scattered<LpRow>,
        zero_tol: f64,
        dfs: &mut DfsScratch,
    ) -> Result<(), Error> {
        let stage = Stage::FtranOutput;
        dfs.load(rhs, &factor.row_perm.inv, Stage::FtranInput)?;
        if dfs.should_skip_dfs() || !self.search(&factor.lower.cols, dfs)? {
            self.densify(&dfs.seeds)?;
            factor.sweep_lower(self.work)?;
            for eta in factor.etas.iter() {
                eta.apply_forward(self.work);
            }
            factor.sweep_upper(self.work)?;
            return self.emit(
                factor.col_perm.fwd.keys(),
                &factor.col_perm.fwd,
                zero_tol,
                stage,
            );
        }
        self.eliminate(&dfs.order, &factor.lower.cols, None)?;
        for eta in factor.etas.iter() {
            self.eta_forward(eta)?;
        }

        self.reseed(dfs)?;
        if !self.search(&factor.upper.cols, dfs)? {
            self.densify(&dfs.seeds)?;
            factor.sweep_upper(self.work)?;
            return self.emit(
                factor.col_perm.fwd.keys(),
                &factor.col_perm.fwd,
                zero_tol,
                stage,
            );
        }
        let diag_inv = Some(&factor.upper.diag_inv);
        self.eliminate(&dfs.order, &factor.upper.cols, diag_inv)?;
        self.emit(
            dfs.order.iter().copied(),
            &factor.col_perm.fwd,
            zero_tol,
            stage,
        )
    }

    /// Computes `f = E_t ... E_1 L^-1 P * rhs` into `work` and records touched slots in `marks`.
    fn ftran_lower_and_etas(
        &mut self,
        factor: &Factorization,
        rhs: &Scattered<LpRow>,
        dfs: &mut DfsScratch,
    ) -> Result<bool, Error> {
        dfs.load(rhs, &factor.row_perm.inv, Stage::ForrestTomlinSpike)?;
        if dfs.should_skip_dfs() || !self.search(&factor.lower.cols, dfs)? {
            self.densify(&dfs.seeds)?;
            factor.sweep_lower(self.work)?;
            for eta in factor.etas.iter() {
                eta.apply_forward(self.work);
            }
            return Ok(false);
        }
        self.eliminate(&dfs.order, &factor.lower.cols, None)?;
        for eta in factor.etas.iter() {
            self.eta_forward(eta)?;
        }
        Ok(true)
    }
}

impl Reach<'_, LpRow> {
    /// Solves `B^T y = rhs`, leaving `y` in the output buffer.
    fn btran(
        mut self,
        factor: &Factorization,
        rhs: &Scattered<Position>,
        zero_tol: f64,
        dfs: &mut DfsScratch,
    ) -> Result<(), Error> {
        let stage = Stage::BtranOutput;
        dfs.load(rhs, &factor.col_perm.inv, Stage::BtranInput)?;
        if dfs.should_skip_dfs() || !self.search(&factor.upper.rows, dfs)? {
            self.densify(&dfs.seeds)?;
            factor.sweep_upper_transpose(self.work)?;
            for eta in factor.etas.iter().rev() {
                eta.apply_transpose(self.work);
            }
            factor.sweep_lower_transpose(self.work)?;
            return self.emit(
                factor.row_perm.fwd.keys(),
                &factor.row_perm.fwd,
                zero_tol,
                stage,
            );
        }
        let diag_inv = Some(&factor.upper.diag_inv);
        self.eliminate(&dfs.order, &factor.upper.rows, diag_inv)?;
        for eta in factor.etas.iter().rev() {
            self.eta_transpose(eta)?;
        }

        self.reseed(dfs)?;
        if !self.search(factor.lower_rows(), dfs)? {
            self.densify(&dfs.seeds)?;
            factor.sweep_lower_transpose(self.work)?;
            return self.emit(
                factor.row_perm.fwd.keys(),
                &factor.row_perm.fwd,
                zero_tol,
                stage,
            );
        }
        self.eliminate(&dfs.order, factor.lower_rows(), None)?;
        self.emit(
            dfs.order.iter().copied(),
            &factor.row_perm.fwd,
            zero_tol,
            stage,
        )
    }
}

/// Dense triangular sweeps used when the reach exceeds the hyper-sparse threshold.
impl Factorization {
    fn sweep_lower(&self, work: &mut IndexVec<Position, f64>) -> Result<(), Error> {
        let dim = self.dim();
        for idx in 0..dim {
            let step = TableKind::FactorSteps.key_from_usize::<Position>(idx)?;
            let val = work.get(step).copied().ok_or(Error::DimensionMismatch)?;
            if val == 0.0 {
                continue;
            }
            let (rows, mults) = self.lower.cols.slot(step).ok_or(Error::DimensionMismatch)?;
            for (&row, &mult) in rows.iter().zip(mults) {
                *work.get_mut(row).ok_or(Error::DimensionMismatch)? -= mult * val;
            }
        }
        Ok(())
    }

    fn sweep_upper(&self, work: &mut IndexVec<Position, f64>) -> Result<(), Error> {
        for &step in self.upper.order.iter().rev() {
            if step == ORDER_TOMBSTONE {
                continue;
            }
            self.sweep_pivot(step, &self.upper.cols, work)?;
        }
        Ok(())
    }

    fn sweep_upper_transpose(&self, work: &mut IndexVec<Position, f64>) -> Result<(), Error> {
        for &step in &self.upper.order {
            if step == ORDER_TOMBSTONE {
                continue;
            }
            self.sweep_pivot(step, &self.upper.rows, work)?;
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

    fn sweep_lower_transpose(&self, work: &mut IndexVec<Position, f64>) -> Result<(), Error> {
        let dim = self.dim();
        for idx in (0..dim).rev() {
            let step = TableKind::FactorSteps.key_from_usize::<Position>(idx)?;
            let (rows, mults) = self.lower.cols.slot(step).ok_or(Error::DimensionMismatch)?;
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
}

/// Reach-based `E_t ... E_1 L^-1 P * rhs` into `work`, returning `true` when sparse.
pub(super) fn ftran_lower_and_etas_sparse(
    factor: &Factorization,
    rhs: &Scattered<LpRow>,
    marks: &mut Scattered<Position>,
    work: &mut IndexVec<Position, f64>,
    dfs: &mut DfsScratch,
) -> Result<bool, Error> {
    let dim = factor.dim();
    if u32_to_usize(rhs.len()) != dim || u32_to_usize(marks.len()) != dim || work.len() != dim {
        return Err(Error::DimensionMismatch);
    }
    let result = Reach::new(marks, work).ftran_lower_and_etas(factor, rhs, dfs);
    if result.is_err() {
        marks.clear();
        work.fill(dim, 0.0);
    }
    result
}

/// Sparse FTRAN into `out`, using `work` and `dfs` as reusable workspace.
pub(super) fn ftran_sparse_with(
    factor: &Factorization,
    rhs: &Scattered<LpRow>,
    out: &mut Scattered<Position>,
    work: &mut IndexVec<Position, f64>,
    zero_tol: f64,
    dfs: &mut DfsScratch,
) -> Result<(), Error> {
    let dim = factor.dim();
    if u32_to_usize(rhs.len()) != dim || u32_to_usize(out.len()) != dim || work.len() != dim {
        return Err(Error::DimensionMismatch);
    }
    let result = Reach::new(out, work).ftran(factor, rhs, zero_tol, dfs);
    if result.is_err() {
        out.clear();
        work.fill(dim, 0.0);
    }
    result
}

/// Sparse BTRAN into `out`, using `work` and `dfs` as reusable workspace.
pub(super) fn btran_sparse_with(
    factor: &Factorization,
    rhs: &Scattered<Position>,
    out: &mut Scattered<LpRow>,
    work: &mut IndexVec<Position, f64>,
    zero_tol: f64,
    dfs: &mut DfsScratch,
) -> Result<(), Error> {
    let dim = factor.dim();
    if u32_to_usize(rhs.len()) != dim || u32_to_usize(out.len()) != dim || work.len() != dim {
        return Err(Error::DimensionMismatch);
    }
    let result = Reach::new(out, work).btran(factor, rhs, zero_tol, dfs);
    if result.is_err() {
        out.clear();
        work.fill(dim, 0.0);
    }
    result
}
