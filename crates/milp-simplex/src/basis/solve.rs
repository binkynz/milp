//! Hyper-sparse reach-based DFS `FTRAN` / `BTRAN` triangular solves, adaptive `reach_ema`
//! dense switching, and tableau-row extraction.

use milp_core::index::{CapacityError, IndexVec, Key, TableKind};
use milp_core::sparse::{Lines, Scattered};
use milp_core::util::{f64_max, u32_to_usize, u64_to_f64, usize_to_u64};

use super::eta::{EtaArena, RowEta};
use super::lu::Factorization;
use super::peer::PeerMatrix;
use super::solve_sweep::{
    EtaElimScratch, sweep_lower, sweep_lower_transpose, sweep_upper, sweep_upper_transpose,
};
use crate::types::{Col, Error, LpRow, Position, Stage};

const DENSE_REACH_DIVISOR: usize = 10;
const DENSE_EMA_THRESHOLD: f64 = 0.15;
const DENSE_OVERFLOW_RATIO: f64 = 0.30;
const EMA_PROBE_INTERVAL: u32 = 16;

pub(super) trait Adjacency {
    fn slot(&self, step: Position) -> Option<(&[Position], &[f64])>;
}

impl Adjacency for Lines<Position, f64> {
    fn slot(&self, step: Position) -> Option<(&[Position], &[f64])> {
        self.line(step.get())
    }
}

pub(super) struct UpperCols<'a>(pub(super) &'a PeerMatrix<Position, Position>);
pub(super) struct UpperRows<'a>(pub(super) &'a PeerMatrix<Position, Position>);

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

/// Reusable DFS reachability state and adaptive sparsity EMA.
#[derive(Clone, Debug, Default)]
pub(super) struct DfsScratch {
    seeds: Vec<(Position, f64)>,
    order: Vec<Position>,
    stack: Vec<(Position, usize)>,
    reach_ema: f64,
    dense_streak: u32,
}

impl DfsScratch {
    fn load<K: Key>(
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

    pub(super) fn should_skip_dfs(&mut self) -> bool {
        if self.reach_ema.total_cmp(&DENSE_EMA_THRESHOLD).is_gt() {
            if self.dense_streak < EMA_PROBE_INTERVAL {
                self.dense_streak = self.dense_streak.saturating_add(1);
                return true;
            }
            self.dense_streak = 0;
        }
        false
    }

    pub(super) fn observe_reach(&mut self, reach_ratio: f64) {
        self.reach_ema = 0.125 * reach_ratio + 0.875 * self.reach_ema;
        if self.reach_ema.total_cmp(&DENSE_EMA_THRESHOLD).is_le() {
            self.dense_streak = 0;
        }
    }

    #[cfg(test)]
    pub(super) const fn reach_ema(&self) -> f64 {
        self.reach_ema
    }
}

/// Unified reusable scratch workspace for `FTRAN`, `BTRAN`, tableau rows, and FT updates.
#[derive(Clone, Debug)]
pub struct SolveScratch {
    pub(super) dfs: DfsScratch,
    pub(super) eta_elim: EtaElimScratch,
    pub(super) work: IndexVec<Position, f64>,
    pub(super) marks_pos: Scattered<Position, f64>,
    pub(super) marks_row: Scattered<LpRow, f64>,
    pub(super) unit_rhs: Scattered<Position, f64>,
    pub(super) tab_keep: Vec<(Col, f64)>,
}

impl Default for SolveScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl SolveScratch {
    /// Creates an empty scratch workspace sized lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self {
            dfs: DfsScratch::default(),
            eta_elim: EtaElimScratch::default(),
            work: IndexVec::new(),
            marks_pos: Scattered::new(0),
            marks_row: Scattered::new(0),
            unit_rhs: Scattered::new(0),
            tab_keep: Vec::new(),
        }
    }

    /// Ensures internal buffers cover `dim` basis rows without reallocating when already sized.
    pub(super) fn ensure_dim(&mut self, dim: usize) -> Result<(), Error> {
        let dim_u32 =
            u32::try_from(dim).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, dim))?;
        if self.work.len() != dim {
            self.work.try_fill(dim, 0.0)?;
        }
        self.marks_pos.ensure_len(dim_u32);
        self.marks_row.ensure_len(dim_u32);
        self.unit_rhs.ensure_len(dim_u32);
        Ok(())
    }

    #[cfg(test)]
    pub(super) const fn reach_ema(&self) -> f64 {
        self.dfs.reach_ema()
    }
}

struct Reach<'a, K> {
    marks: &'a mut Scattered<K, f64>,
    work: &'a mut IndexVec<Position, f64>,
    limit: usize,
    touched_mask: u64,
}

impl<'a, K: Key> Reach<'a, K> {
    fn new(marks: &'a mut Scattered<K, f64>, work: &'a mut IndexVec<Position, f64>) -> Self {
        Self {
            // Integer division forces dense sweeps for all bases with dim < DENSE_REACH_DIVISOR.
            limit: work.len() / DENSE_REACH_DIVISOR,
            marks,
            work,
            touched_mask: 0,
        }
    }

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

    fn value(&self, step: Position) -> Result<f64, Error> {
        if self.marks.is_marked(K::from_index(step.get())) {
            self.work.get(step).copied().ok_or(Error::DimensionMismatch)
        } else {
            Ok(0.0)
        }
    }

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
                let (children, _) = edges.slot(*step).ok_or(Error::DimensionMismatch)?;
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
            dfs.observe_reach(
                u64_to_f64(usize_to_u64(dfs.order.len())) / u64_to_f64(usize_to_u64(dim)),
            );
        }
        Ok(true)
    }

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
        if delta != 0.0 {
            let _ = self.enter(eta.target())?;
            *self
                .work
                .get_mut(eta.target())
                .ok_or(Error::DimensionMismatch)? -= delta;
        }
        Ok(())
    }

    fn eta_transpose(&mut self, eta: RowEta<'_>) -> Result<(), Error> {
        if !self.marks.is_marked(K::from_index(eta.target().get())) {
            return Ok(());
        }
        let val = self.value(eta.target())?;
        if val == 0.0 {
            return Ok(());
        }
        for (&source, &mult) in eta.indices().iter().zip(eta.values()) {
            let delta = mult * val;
            if delta != 0.0 {
                let _ = self.enter(source)?;
                *self.work.get_mut(source).ok_or(Error::DimensionMismatch)? -= delta;
            }
        }
        Ok(())
    }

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

    fn densify(&mut self, seeds: &[(Position, f64)]) -> Result<(), Error> {
        self.marks.clear();
        self.touched_mask = 0;
        self.work.fill(self.work.len(), 0.0);
        for &(step, val) in seeds {
            *self.work.get_mut(step).ok_or(Error::DimensionMismatch)? = val;
        }
        Ok(())
    }

    fn emit(
        self,
        steps: impl Iterator<Item = Position>,
        perm: &IndexVec<Position, K>,
        zero_tol: f64,
    ) -> Result<(), Error> {
        self.marks.clear();
        for step in steps {
            let slot_val = self.work.get_mut(step).ok_or(Error::DimensionMismatch)?;
            let val = std::mem::take(slot_val);
            if !val.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            if val.abs().total_cmp(&zero_tol).is_le() {
                continue;
            }
            self.marks.set(
                perm.get(step).copied().ok_or(Error::DimensionMismatch)?,
                val,
            )?;
        }
        Ok(())
    }
}

pub(super) fn ftran_lower_and_etas(
    factor: &Factorization,
    rhs: &Scattered<LpRow, f64>,
    marks: &mut Scattered<Position, f64>,
    work: &mut IndexVec<Position, f64>,
    dfs: &mut DfsScratch,
) -> Result<bool, Error> {
    let dim = factor.dim();
    if u32_to_usize(rhs.len()) != dim || u32_to_usize(marks.len()) != dim || work.len() != dim {
        return Err(Error::DimensionMismatch);
    }
    let mut reach = Reach::new(marks, work);
    dfs.load(rhs, &factor.row_perm.inv)?;
    if dfs.should_skip_dfs() || !reach.search(&factor.lower.cols, dfs)? {
        reach.densify(&dfs.seeds)?;
        sweep_lower(factor, reach.work)?;
        for eta in factor.etas.iter() {
            eta.apply_forward(reach.work);
        }
        return Ok(false);
    }
    reach.eliminate(&dfs.order, &factor.lower.cols, None)?;
    for eta in factor.etas.iter() {
        reach.eta_forward(eta)?;
    }
    Ok(true)
}

pub(super) fn ftran_sparse(
    factor: &Factorization,
    rhs: &Scattered<LpRow, f64>,
    out: &mut Scattered<Position, f64>,
    zero_tol: f64,
    scratch: &mut SolveScratch,
) -> Result<(), Error> {
    let dim = factor.dim();
    scratch.ensure_dim(dim)?;
    if u32_to_usize(rhs.len()) != dim || u32_to_usize(out.len()) != dim {
        return Err(Error::DimensionMismatch);
    }
    let res = (|| {
        let mut reach = Reach::new(out, &mut scratch.work);
        scratch.dfs.load(rhs, &factor.row_perm.inv)?;
        if scratch.dfs.should_skip_dfs() || !reach.search(&factor.lower.cols, &mut scratch.dfs)? {
            reach.densify(&scratch.dfs.seeds)?;
            sweep_lower(factor, reach.work)?;
            for eta in factor.etas.iter() {
                eta.apply_forward(reach.work);
            }
            sweep_upper(factor, reach.work)?;
            return reach.emit(factor.col_perm.fwd.keys(), &factor.col_perm.fwd, zero_tol);
        }
        reach.eliminate(&scratch.dfs.order, &factor.lower.cols, None)?;
        for eta in factor.etas.iter() {
            reach.eta_forward(eta)?;
        }
        reach.reseed(&mut scratch.dfs)?;
        let u_cols = UpperCols(&factor.upper.mat);
        if !reach.search(&u_cols, &mut scratch.dfs)? {
            reach.densify(&scratch.dfs.seeds)?;
            sweep_upper(factor, reach.work)?;
            return reach.emit(factor.col_perm.fwd.keys(), &factor.col_perm.fwd, zero_tol);
        }
        reach.eliminate(&scratch.dfs.order, &u_cols, Some(&factor.upper.diag_inv))?;
        reach.emit(
            scratch.dfs.order.iter().copied(),
            &factor.col_perm.fwd,
            zero_tol,
        )
    })();
    if res.is_err() {
        out.clear();
        scratch.work.fill(dim, 0.0);
    }
    res
}

pub(super) fn btran_sparse(
    factor: &Factorization,
    rhs: &Scattered<Position, f64>,
    out: &mut Scattered<LpRow, f64>,
    zero_tol: f64,
    scratch: &mut SolveScratch,
) -> Result<(), Error> {
    let dim = factor.dim();
    scratch.ensure_dim(dim)?;
    btran_core(
        factor,
        rhs,
        out,
        zero_tol,
        &mut scratch.work,
        &mut scratch.dfs,
    )
}

pub(super) fn btran_core(
    factor: &Factorization,
    rhs: &Scattered<Position, f64>,
    out: &mut Scattered<LpRow, f64>,
    zero_tol: f64,
    work: &mut IndexVec<Position, f64>,
    dfs: &mut DfsScratch,
) -> Result<(), Error> {
    let dim = factor.dim();
    if u32_to_usize(rhs.len()) != dim || u32_to_usize(out.len()) != dim || work.len() != dim {
        return Err(Error::DimensionMismatch);
    }
    let res = (|| {
        let mut reach = Reach::new(out, work);
        dfs.load(rhs, &factor.col_perm.inv)?;
        let u_rows = UpperRows(&factor.upper.mat);
        if dfs.should_skip_dfs() || !reach.search(&u_rows, dfs)? {
            reach.densify(&dfs.seeds)?;
            sweep_upper_transpose(factor, reach.work)?;
            for eta in factor.etas.iter().rev() {
                eta.apply_transpose(reach.work);
            }
            sweep_lower_transpose(factor, reach.work)?;
            return reach.emit(factor.row_perm.fwd.keys(), &factor.row_perm.fwd, zero_tol);
        }
        reach.eliminate(&dfs.order, &u_rows, Some(&factor.upper.diag_inv))?;
        for eta in factor.etas.iter().rev() {
            reach.eta_transpose(eta)?;
        }
        reach.reseed(dfs)?;
        if !reach.search(&factor.lower.rows, dfs)? {
            reach.densify(&dfs.seeds)?;
            sweep_lower_transpose(factor, reach.work)?;
            return reach.emit(factor.row_perm.fwd.keys(), &factor.row_perm.fwd, zero_tol);
        }
        reach.eliminate(&dfs.order, &factor.lower.rows, None)?;
        reach.emit(dfs.order.iter().copied(), &factor.row_perm.fwd, zero_tol)
    })();
    if res.is_err() {
        out.clear();
        work.fill(dim, 0.0);
    }
    res
}
