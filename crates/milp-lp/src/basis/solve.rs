//! Hyper-sparse reach-based DFS `FTRAN` / `BTRAN` triangular solves, adaptive `reach_ema`
//! dense switching, and tableau-row extraction.

mod sweep;

use milp_core::coord::LpRow;
use milp_core::index::{CapacityError, IndexVec, Key, TableKind};
use milp_core::kernel::KernelDispatch;
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, u32_to_usize, u64_to_f64, usize_to_u64};

use self::sweep::sparse_axpy_steps;
pub(super) use self::sweep::{
    Adjacency, DfsScratch, EtaElimScratch, ProbeBufs, TableauRowCtx, UpperCols, UpperRows,
};
use super::dd::DdRefineScratch;
use super::eta::{CachedSpike, EtaArena, RowEta};
use super::lu::{Factorization, LuStep, PivotDiag};
use super::{FactorGen, SpikeSparsity};
use crate::error::{Error, Stage};
use crate::lp::{Col, Position};

const DENSE_REACH_DIVISOR: usize = 10;
const DENSE_OVERFLOW_RATIO: f64 = 0.30;

/// Unified reusable scratch workspace for `FTRAN`, `BTRAN`, tableau rows, and FT updates.
///
/// Maintains separate `reach_ema` trackers for `FTRAN`, `BTRAN`, and dual steepest-edge `tau`
/// solves so dense `FTRAN(rho)` calls never poison hyper-sparse unit `BTRAN(e_p)` solves.
#[derive(Clone, Debug)]
pub(crate) struct SolveScratch {
    pub(super) dfs: DfsScratch,
    pub(super) dfs_btran: DfsScratch,
    pub(super) dfs_tau: DfsScratch,
    pub(super) cached_spike: CachedSpike,
    pub(super) eta_elim: EtaElimScratch,
    pub(super) work: IndexVec<LuStep, f64>,
    pub(super) marks_pos: Scattered<LuStep, f64>,
    pub(super) marks_row: Scattered<LpRow, f64>,
    pub(super) unit_rhs: Scattered<Position, f64>,
    pub(super) tab_keep: Vec<(Col, f64)>,
    pub(super) dd_refine: DdRefineScratch,
}

impl Default for SolveScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl SolveScratch {
    /// Creates an empty scratch workspace sized lazily on first use.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            dfs: DfsScratch::default(),
            dfs_btran: DfsScratch::default(),
            dfs_tau: DfsScratch::default(),
            cached_spike: CachedSpike::default(),
            eta_elim: EtaElimScratch::default(),
            work: IndexVec::new(),
            marks_pos: Scattered::new(0),
            marks_row: Scattered::new(0),
            unit_rhs: Scattered::new(0),
            tab_keep: Vec::new(),
            dd_refine: DdRefineScratch::default(),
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

    /// Discards any cached post-`L`/eta spike vector (called when a pivot is aborted).
    pub(crate) const fn invalidate_spike(&mut self) {
        self.cached_spike.invalidate();
    }
}

struct Reach<'a, K> {
    marks: &'a mut Scattered<K, f64>,
    work: &'a mut IndexVec<LuStep, f64>,
    limit: usize,
    touched_mask: u64,
}

impl<'a, K: Key> Reach<'a, K> {
    fn new(marks: &'a mut Scattered<K, f64>, work: &'a mut IndexVec<LuStep, f64>) -> Self {
        Self {
            // Integer division forces dense sweeps for all bases with dim < DENSE_REACH_DIVISOR.
            limit: work.len() / DENSE_REACH_DIVISOR,
            marks,
            work,
            touched_mask: 0,
        }
    }

    fn enter(&mut self, step: LuStep) -> Result<bool, Error> {
        let key = K::from_index(step.get());
        if self.marks.is_marked(key) {
            return Ok(false);
        }
        self.marks.set(key, 0.0)?;
        self.touched_mask |= EtaArena::slot_bit(step);
        *self.work.get_mut(step).ok_or(Error::DimensionMismatch)? = 0.0;
        Ok(true)
    }

    fn value(&self, step: LuStep) -> Result<f64, Error> {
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
        order: &[LuStep],
        edges: &impl Adjacency,
        diag: Option<&IndexVec<LuStep, PivotDiag>>,
        idx_buf: &mut Vec<usize>,
    ) -> Result<(), Error> {
        let kd = KernelDispatch::new();
        for &step in order {
            let slot_val = self.work.get_mut(step).ok_or(Error::DimensionMismatch)?;
            if *slot_val == 0.0 {
                continue;
            }
            if let Some(table) = diag {
                *slot_val *= table
                    .get(step)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?
                    .inv();
            }
            let val = *slot_val;
            let (children, mults) = edges.slot(step).ok_or(Error::DimensionMismatch)?;
            sparse_axpy_steps(kd, self.work, children, mults, val, idx_buf)?;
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
            let step = LuStep::new(key.get());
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

    fn densify(&mut self, seeds: &[(LuStep, f64)]) -> Result<(), Error> {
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
        steps: impl Iterator<Item = LuStep>,
        perm: &IndexVec<LuStep, K>,
        zero_tol: f64,
    ) -> Result<(), Error> {
        self.marks.clear();
        for step in steps {
            let val = std::mem::take(self.work.get_mut(step).ok_or(Error::DimensionMismatch)?);
            if !val.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            if val.abs().total_cmp(&zero_tol).is_gt() {
                self.marks.set(
                    perm.get(step).copied().ok_or(Error::DimensionMismatch)?,
                    val,
                )?;
            }
        }
        Ok(())
    }
}

struct FtranAux<'a> {
    dfs: &'a mut DfsScratch,
    cache: Option<(&'a mut CachedSpike, Col, FactorGen)>,
}

impl Factorization {
    pub(crate) fn ftran_lower_and_etas(
        &self,
        rhs: &Scattered<LpRow, f64>,
        marks: &mut Scattered<LuStep, f64>,
        work: &mut IndexVec<LuStep, f64>,
        dfs: &mut DfsScratch,
    ) -> Result<SpikeSparsity, Error> {
        let dim = self.dim();
        if u32_to_usize(rhs.len()) != dim || u32_to_usize(marks.len()) != dim || work.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        let mut reach = Reach::new(marks, work);
        dfs.load(rhs, &self.core.row_perm.inv)?;
        if dfs.should_skip_dfs() || !reach.search(self.core.lower.by_col(), dfs)? {
            reach.densify(&dfs.seeds)?;
            self.sweep_lower(reach.work, &mut dfs.idx_buf)?;
            for eta in self.etas.iter() {
                eta.apply_forward(reach.work);
            }
            return Ok(SpikeSparsity::Dense);
        }
        reach.eliminate(&dfs.order, self.core.lower.by_col(), None, &mut dfs.idx_buf)?;
        for eta in self.etas.iter() {
            reach.eta_forward(eta)?;
        }
        Ok(SpikeSparsity::Sparse)
    }

    pub(crate) fn ftran_sparse(
        &self,
        rhs: &Scattered<LpRow, f64>,
        out: &mut Scattered<Position, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        scratch.ensure_dim(self.dim())?;
        self.ftran_core(
            rhs,
            out,
            zero_tol,
            &mut scratch.work,
            FtranAux {
                dfs: &mut scratch.dfs,
                cache: None,
            },
        )
    }

    pub(crate) fn ftran_tau_sparse(
        &self,
        rhs: &Scattered<LpRow, f64>,
        out: &mut Scattered<Position, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        scratch.ensure_dim(self.dim())?;
        self.ftran_core(
            rhs,
            out,
            zero_tol,
            &mut scratch.work,
            FtranAux {
                dfs: &mut scratch.dfs_tau,
                cache: None,
            },
        )
    }

    pub(crate) fn ftran_for_pivot_sparse(
        &self,
        rhs: &Scattered<LpRow, f64>,
        out: &mut Scattered<Position, f64>,
        zero_tol: f64,
        cache_tag: (Col, FactorGen),
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        scratch.ensure_dim(self.dim())?;
        self.ftran_core(
            rhs,
            out,
            zero_tol,
            &mut scratch.work,
            FtranAux {
                dfs: &mut scratch.dfs,
                cache: Some((&mut scratch.cached_spike, cache_tag.0, cache_tag.1)),
            },
        )
    }

    fn ftran_core(
        &self,
        rhs: &Scattered<LpRow, f64>,
        out: &mut Scattered<Position, f64>,
        zero_tol: f64,
        work: &mut IndexVec<LuStep, f64>,
        aux: FtranAux<'_>,
    ) -> Result<(), Error> {
        let FtranAux { dfs, mut cache } = aux;
        let dim = self.dim();
        if u32_to_usize(rhs.len()) != dim || u32_to_usize(out.len()) != dim || work.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        let res = (|| {
            let mut reach = Reach::new(out, work);
            dfs.load(rhs, &self.core.row_perm.inv)?;
            if dfs.should_skip_dfs() || !reach.search(self.core.lower.by_col(), dfs)? {
                reach.densify(&dfs.seeds)?;
                self.sweep_lower(reach.work, &mut dfs.idx_buf)?;
                for eta in self.etas.iter() {
                    eta.apply_forward(reach.work);
                }
                if let Some((spike_cache, col, factor_gen)) = cache.as_mut() {
                    spike_cache.capture_from(
                        *col,
                        *factor_gen,
                        SpikeSparsity::Dense,
                        reach.marks,
                        reach.work,
                    )?;
                }
                self.sweep_upper(reach.work, &mut dfs.idx_buf)?;
                return reach.emit(
                    self.core.col_perm.fwd.keys(),
                    &self.core.col_perm.fwd,
                    zero_tol,
                );
            }
            reach.eliminate(&dfs.order, self.core.lower.by_col(), None, &mut dfs.idx_buf)?;
            for eta in self.etas.iter() {
                reach.eta_forward(eta)?;
            }
            if let Some((spike_cache, col, factor_gen)) = cache.as_mut() {
                spike_cache.capture_from(
                    *col,
                    *factor_gen,
                    SpikeSparsity::Sparse,
                    reach.marks,
                    reach.work,
                )?;
            }
            reach.reseed(dfs)?;
            let u_cols = UpperCols(&self.upper.mat);
            if !reach.search(&u_cols, dfs)? {
                reach.densify(&dfs.seeds)?;
                self.sweep_upper(reach.work, &mut dfs.idx_buf)?;
                return reach.emit(
                    self.core.col_perm.fwd.keys(),
                    &self.core.col_perm.fwd,
                    zero_tol,
                );
            }
            reach.eliminate(
                &dfs.order,
                &u_cols,
                Some(&self.upper.diag),
                &mut dfs.idx_buf,
            )?;
            reach.emit(dfs.order.iter().copied(), &self.core.col_perm.fwd, zero_tol)
        })();
        if res.is_err() {
            if let Some((spike_cache, _, _)) = cache {
                spike_cache.invalidate();
            }
            out.clear();
            work.fill(dim, 0.0);
        }
        res
    }

    pub(crate) fn btran_sparse(
        &self,
        rhs: &Scattered<Position, f64>,
        out: &mut Scattered<LpRow, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        let dim = self.dim();
        scratch.ensure_dim(dim)?;
        self.btran_core(
            rhs,
            out,
            zero_tol,
            &mut scratch.work,
            &mut scratch.dfs_btran,
        )
    }

    pub(crate) fn btran_core(
        &self,
        rhs: &Scattered<Position, f64>,
        out: &mut Scattered<LpRow, f64>,
        zero_tol: f64,
        work: &mut IndexVec<LuStep, f64>,
        dfs: &mut DfsScratch,
    ) -> Result<(), Error> {
        let dim = self.dim();
        if u32_to_usize(rhs.len()) != dim || u32_to_usize(out.len()) != dim || work.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        let res = (|| {
            let mut reach = Reach::new(out, work);
            dfs.load(rhs, &self.core.col_perm.inv)?;
            let u_rows = UpperRows(&self.upper.mat);
            if dfs.should_skip_dfs() || !reach.search(&u_rows, dfs)? {
                reach.densify(&dfs.seeds)?;
                self.sweep_upper_transpose(reach.work, &mut dfs.idx_buf)?;
                for eta in self.etas.iter().rev() {
                    eta.apply_transpose(reach.work);
                }
                self.sweep_lower_transpose(reach.work, &mut dfs.idx_buf)?;
                return reach.emit(
                    self.core.row_perm.fwd.keys(),
                    &self.core.row_perm.fwd,
                    zero_tol,
                );
            }
            reach.eliminate(
                &dfs.order,
                &u_rows,
                Some(&self.upper.diag),
                &mut dfs.idx_buf,
            )?;
            for eta in self.etas.iter().rev() {
                reach.eta_transpose(eta)?;
            }
            reach.reseed(dfs)?;
            if !reach.search(self.core.lower.by_row(), dfs)? {
                reach.densify(&dfs.seeds)?;
                self.sweep_lower_transpose(reach.work, &mut dfs.idx_buf)?;
                return reach.emit(
                    self.core.row_perm.fwd.keys(),
                    &self.core.row_perm.fwd,
                    zero_tol,
                );
            }
            reach.eliminate(&dfs.order, self.core.lower.by_row(), None, &mut dfs.idx_buf)?;
            reach.emit(dfs.order.iter().copied(), &self.core.row_perm.fwd, zero_tol)
        })();
        if res.is_err() {
            out.clear();
            work.fill(dim, 0.0);
        }
        res
    }
}
