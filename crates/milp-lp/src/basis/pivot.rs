//! Public basis policy/outcome types and basis-column extraction helper.

use milp_core::coord::LpRow;
use milp_core::index::{CapacityError, IndexVec, PackedOpt, TableKind};
use milp_core::invariant::{self, Origin};
use milp_core::sparse::Scattered;
use milp_core::units::PositiveFiniteF64;
use milp_core::util::{f64_max, u32_to_usize, u64_to_f64, usize_to_u64};

use super::dd::DdBasis;
use super::eta::CachedSpike;
use super::lu::{Factorization, SingularInfo};
use super::partition::{NonbasicStatus, Partition};
use super::solve::SolveScratch;
use super::types::{
    ElimRank, EtaElimScratch, LuStep, PivotDiag, RawLines, RefactorReason, RepairMode, SpikeSource,
    SpikeSparsity,
};
use crate::error::{Error, Stage};
use crate::lp::{Col, ColumnKind, Position, ScaledLp, WorkingView};
use crate::policy::Policy;

/// Coupled factorization state making "unfactored without reason" unrepresentable.
#[derive(Clone, Debug)]
pub(super) enum FactorSlot {
    Unfactored(RefactorReason),
    Factored {
        factor: Box<Factorization>,
        dd: Option<DdBasis>,
        stale: Option<RefactorReason>,
    },
}

impl FactorSlot {
    pub(super) const fn factor(&self) -> Option<&Factorization> {
        match self {
            Self::Unfactored(_) => None,
            Self::Factored { factor, .. } => Some(factor),
        }
    }

    pub(super) const fn parts(&self) -> Option<(&Factorization, Option<&DdBasis>)> {
        match self {
            Self::Unfactored(_) => None,
            Self::Factored { factor, dd, .. } => Some((factor, dd.as_ref())),
        }
    }

    pub(super) fn parts_mut(&mut self) -> Option<(&mut Factorization, Option<&mut DdBasis>)> {
        match self {
            Self::Unfactored(_) => None,
            Self::Factored { factor, dd, .. } => Some((factor, dd.as_mut())),
        }
    }

    pub(super) const fn refactor_reason(&self) -> Option<RefactorReason> {
        match self {
            Self::Unfactored(reason) => Some(*reason),
            Self::Factored { stale, .. } => *stale,
        }
    }

    pub(super) fn mark_stale(&mut self, reason: RefactorReason) {
        match self {
            Self::Unfactored(cur) => *cur = reason,
            Self::Factored { stale, .. } => *stale = Some(reason),
        }
    }
}

/// Specification of one basis exchange passed to `Basis::pivot_with_floor`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PivotSpec {
    /// Basis slot being vacated.
    pub leaving: Position,
    /// Nonbasic extended column entering the basis at `leaving`.
    pub entering: Col,
    /// Nonbasic status assigned to the leaving column.
    pub leaving_status: NonbasicStatus,
    /// Observed absolute residual drift from the pivot step.
    pub residual: f64,
}

/// Outcome returned by `Basis::pivot_with_floor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PivotOutcome {
    /// Eta update and partition exchange succeeded without triggering refactorization.
    Applied,
    /// Eta update and partition exchange succeeded; caller should refactorize soon.
    NeedsRefactor(RefactorReason),
    /// Eta update was singular or numerically unstable; partition and factor were unchanged.
    SingularUpdate,
}

/// Single slot replacement recorded during [`super::Basis::refactorize_or_repair`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RepairedSlot {
    /// Basis slot replaced with an uncovered row logical.
    pub slot: Position,
    /// Column ejected from `slot`.
    pub ejected: Col,
    /// Assigned nonbasic status for `ejected`.
    pub status: NonbasicStatus,
}

/// Summary of one [`super::Basis::refactorize_or_repair`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RepairReport {
    /// Chronological slot replacements with uncovered row logicals. A slot may appear more than
    /// once across bounded nested repair rounds.
    pub repaired_slots: Vec<RepairedSlot>,
}

impl RepairReport {
    /// Returns `true` when the basis factored at full rank with zero replacements.
    #[must_use]
    pub(crate) fn is_intact(&self) -> bool {
        self.repaired_slots.is_empty()
    }
}

/// Pivot specification paired with a validated positive pivot magnitude floor and spike source.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FloorPivot {
    /// Basis exchange specification.
    pub(crate) spec: PivotSpec,
    /// Strict positive finite lower bound on `|pivot|` required for this exchange.
    pub(crate) floor: PositiveFiniteF64,
    /// Authorization to consume `scratch.cached_spike` when matching this basis generation.
    pub(crate) spike_source: SpikeSource,
}

/// Output and scratch workspace for [`super::Basis::ftran_for_pivot`].
pub(crate) struct PivotFtranIo<'a> {
    /// Output solution vector.
    pub(crate) out: &'a mut Scattered<Position, f64>,
    /// Reusable solve scratch carrying the one-shot spike cache.
    pub(crate) scratch: &'a mut SolveScratch,
}

#[derive(Clone, Copy)]
pub(super) struct RepairCtx<'a> {
    pub(super) var_count: usize,
    pub(super) view: WorkingView<'a>,
    pub(super) mode: RepairMode,
}

impl PivotSpec {
    pub(super) fn validate(self, partition: &Partition) -> Result<(), Error> {
        let entering = partition
            .status(self.entering)
            .ok_or(Error::DimensionMismatch)?;
        if entering.is_basic() {
            return Err(invariant::Error::new(Origin::Simplex, "column is already basic").into());
        }
        if partition.basic_col(self.leaving).is_none() {
            return Err(Error::DimensionMismatch);
        }
        Ok(())
    }
}

impl Partition {
    pub(super) fn build_basis_columns(
        &self,
        lp: &ScaledLp,
        columns: &mut RawLines<LpRow>,
        buf: &mut Vec<(LpRow, f64)>,
    ) -> Result<(), Error> {
        let var_count = lp.var_count();
        let dim = lp.row_count();
        columns.reset(dim, dim);
        for (_, &col) in self.basic_cols().iter() {
            buf.clear();
            match col
                .classify(var_count, dim)
                .ok_or(Error::DimensionMismatch)?
            {
                ColumnKind::Structural(lp_col) => {
                    let (rows, vals) = lp.col(lp_col).ok_or(Error::DimensionMismatch)?;
                    buf.reserve(rows.len());
                    for (&row, &val) in rows.iter().zip(vals) {
                        if val != 0.0 {
                            buf.push((row, val));
                        }
                    }
                }
                ColumnKind::Logical(row) => buf.push((row, -1.0)),
            }
            columns.push_line(buf)?;
        }
        Ok(())
    }
}

impl RepairCtx<'_> {
    pub(super) fn repair_singular_slots(
        self,
        partition: &mut Partition,
        singular_slots: &mut milp_core::index::BitSet<Position>,
        info: &SingularInfo,
        repaired_slots: &mut Vec<RepairedSlot>,
    ) -> Result<(), Error> {
        if info.missing_rows.is_empty() || info.missing_rows.len() != info.singular_cols.len() {
            return Err(Error::SingularBasis);
        }
        for &row in &info.missing_rows {
            if partition.is_basic(Col::logical(self.var_count, row)?) {
                return Err(Error::SingularBasis);
            }
        }
        for (&slot, &row) in info.singular_cols.iter().zip(&info.missing_rows) {
            let log = Col::logical(self.var_count, row)?;
            let ejected = partition.basic_col(slot).ok_or(Error::DimensionMismatch)?;
            let status = match self.mode {
                RepairMode::EjectToSuperBasic => NonbasicStatus::SuperBasic,
                RepairMode::RestingBound => NonbasicStatus::default_for_bounds(
                    self.view
                        .col_bounds(ejected)
                        .ok_or(Error::DimensionMismatch)?,
                ),
            };
            let _ = partition.swap(slot, log, status)?;
            let _ = singular_slots.insert(slot);
            repaired_slots.push(RepairedSlot {
                slot,
                ejected,
                status,
            });
        }
        Ok(())
    }
}

enum SpikeSrc<'a> {
    Live {
        marks: &'a Scattered<LuStep, f64>,
        work: &'a IndexVec<LuStep, f64>,
        sparsity: SpikeSparsity,
    },
    Cached(&'a CachedSpike),
}

struct SpikeView<'a>(SpikeSrc<'a>);

impl SpikeView<'_> {
    fn is_sparse(&self) -> bool {
        match self.0 {
            SpikeSrc::Live { sparsity, .. } => sparsity == SpikeSparsity::Sparse,
            SpikeSrc::Cached(c) => c.is_sparse(),
        }
    }

    fn work(&self) -> &IndexVec<LuStep, f64> {
        match self.0 {
            SpikeSrc::Live { work, .. } => work,
            SpikeSrc::Cached(c) => c.work(),
        }
    }

    fn touched(&self) -> &[LuStep] {
        match self.0 {
            SpikeSrc::Live { marks, .. } => marks.touched(),
            SpikeSrc::Cached(c) => c.touched(),
        }
    }

    fn get(&self, slot: LuStep) -> Result<f64, Error> {
        match self.0 {
            SpikeSrc::Live {
                marks,
                work,
                sparsity,
            } => {
                if sparsity == SpikeSparsity::Dense || marks.is_marked(slot) {
                    work.get(slot).copied().ok_or(Error::DimensionMismatch)
                } else {
                    Ok(0.0)
                }
            }
            SpikeSrc::Cached(c) => c.get(slot),
        }
    }

    fn validate_off_diag(&self, skip: LuStep) -> Result<f64, Error> {
        let mut max_mag = 0.0_f64;
        if self.is_sparse() {
            let work = self.work();
            for &slot in self.touched() {
                if slot == skip {
                    continue;
                }
                let val = work.get(slot).copied().ok_or(Error::DimensionMismatch)?;
                if !val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                max_mag = f64_max(max_mag, val.abs());
            }
        } else {
            for (slot, &val) in self.work().iter() {
                if slot == skip {
                    continue;
                }
                if !val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                max_mag = f64_max(max_mag, val.abs());
            }
        }
        Ok(max_mag)
    }

    fn for_each_nonzero(
        &self,
        skip: LuStep,
        zero_tol: f64,
        mut f: impl FnMut(LuStep, f64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if self.is_sparse() {
            let work = self.work();
            for &slot in self.touched() {
                if slot == skip {
                    continue;
                }
                let val = work.get(slot).copied().ok_or(Error::DimensionMismatch)?;
                if val.abs().total_cmp(&zero_tol).is_gt() {
                    f(slot, val)?;
                }
            }
        } else {
            for (slot, &val) in self.work().iter() {
                if slot != skip && val.abs().total_cmp(&zero_tol).is_gt() {
                    f(slot, val)?;
                }
            }
        }
        Ok(())
    }
}

impl Factorization {
    /// Performs an O(1) monotonic-rank Forrest-Tomlin update using a cached post-`L`/eta spike
    /// vector captured during `ftran_for_pivot`, skipping duplicate extraction and solves.
    pub(crate) fn push_update_cached(
        &mut self,
        leaving: Position,
        cached: &CachedSpike,
        pivot_tol: f64,
        zero_tol: f64,
        eta_elim: &mut EtaElimScratch,
    ) -> Result<(), Error> {
        let dim = self.dim();
        if leaving.index() >= dim || cached.work().len() != dim {
            return Err(Error::DimensionMismatch);
        }
        let view = SpikeView(SpikeSrc::Cached(cached));
        self.apply_transformed_update(leaving, &view, pivot_tol, zero_tol, eta_elim)
    }

    /// Performs an O(1) monotonic-rank Forrest-Tomlin update replacing basis column `leaving` with
    /// `spike`, mutating `self` only once the new diagonal pivot passes numerical checks.
    pub(crate) fn push_update(
        &mut self,
        leaving: Position,
        spike: &Scattered<LpRow, f64>,
        pivot_tol: f64,
        zero_tol: f64,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        let dim = self.dim();
        if u32_to_usize(spike.len()) != dim || leaving.index() >= dim {
            return Err(Error::DimensionMismatch);
        }
        scratch.ensure_dim(dim)?;
        let sparsity = self.ftran_lower_and_etas(
            spike,
            &mut scratch.marks_pos,
            &mut scratch.work,
            &mut scratch.dfs,
        )?;
        let view = SpikeView(SpikeSrc::Live {
            marks: &scratch.marks_pos,
            work: &scratch.work,
            sparsity,
        });
        let res = self.apply_transformed_update(
            leaving,
            &view,
            pivot_tol,
            zero_tol,
            &mut scratch.eta_elim,
        );
        if sparsity == SpikeSparsity::Sparse {
            for &slot in scratch.marks_pos.touched() {
                if let Some(cell) = scratch.work.get_mut(slot) {
                    *cell = 0.0;
                }
            }
        } else {
            scratch.work.fill(dim, 0.0);
        }
        scratch.marks_pos.clear();
        res
    }

    fn apply_transformed_update(
        &mut self,
        leaving: Position,
        f_vec: &SpikeView<'_>,
        pivot_tol: f64,
        zero_tol: f64,
        eta_elim: &mut EtaElimScratch,
    ) -> Result<(), Error> {
        let slot = self
            .core
            .col_perm
            .inv
            .get(leaving)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let old_rank = self
            .upper
            .rank
            .get(slot)
            .copied()
            .ok_or(Error::DimensionMismatch)?;

        self.eliminate_leaving_row(slot, zero_tol, eta_elim)?;

        let mut new_diag = f_vec.get(slot)?;
        for &(source, mult) in eta_elim.entries() {
            new_diag -= mult * f_vec.get(source)?;
        }
        if !new_diag.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Factorization,
            });
        }
        if new_diag.abs().total_cmp(&pivot_tol).is_lt() {
            return Err(Error::SingularBasis);
        }
        let diag = PivotDiag::new(new_diag)?;
        let off_diag_max = f_vec.validate_off_diag(slot)?;
        self.etas.ensure_can_push()?;

        self.replace_upper_slot(slot, old_rank, f_vec, zero_tol)?;
        *self
            .upper
            .diag
            .get_mut(slot)
            .ok_or(Error::DimensionMismatch)? = diag;
        let mag = f64_max(new_diag.abs(), off_diag_max);
        if mag.total_cmp(&self.max_pivot_entry).is_gt() {
            self.max_pivot_entry = mag;
        }
        self.etas.push_slice(slot, eta_elim.entries())
    }

    fn eliminate_leaving_row(
        &self,
        slot: LuStep,
        zero_tol: f64,
        eta_elim: &mut EtaElimScratch,
    ) -> Result<(), Error> {
        eta_elim.clear_entries();
        let (row_cols, row_vals) = self
            .upper
            .mat
            .row_entries(slot)
            .ok_or(Error::DimensionMismatch)?;
        if row_cols.is_empty() {
            return Ok(());
        }

        eta_elim.begin(self.upper.order.len())?;
        eta_elim.reserve_heap(row_cols.len());

        let res = (|| -> Result<(), Error> {
            for (&col, &val) in row_cols.iter().zip(row_vals) {
                let r = self
                    .upper
                    .rank
                    .get(col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                eta_elim.add(r, val)?;
            }
            while let Some((rank_j, val)) = eta_elim.pop_next()? {
                if val == 0.0 {
                    continue;
                }
                let entry = self
                    .upper
                    .order
                    .get(rank_j.index())
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                let Some(j) = entry.get() else {
                    continue;
                };
                let mult = val
                    * self
                        .upper
                        .diag
                        .get(j)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?
                        .inv();
                if !mult.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                let row_entries = self.upper.mat.row_entries(j);
                let row_scale = row_entries.map_or(1.0_f64, |(_, j_vals)| {
                    j_vals.iter().fold(1.0_f64, |acc, &v| f64_max(acc, v.abs()))
                });
                if (mult.abs() * row_scale).total_cmp(&zero_tol).is_le() {
                    continue;
                }
                eta_elim.push_entry(j, mult);
                if let Some((j_cols, j_vals)) = row_entries {
                    for (&k, &u_jk) in j_cols.iter().zip(j_vals) {
                        let rank_k = self
                            .upper
                            .rank
                            .get(k)
                            .copied()
                            .ok_or(Error::DimensionMismatch)?;
                        eta_elim.add(rank_k, -mult * u_jk)?;
                    }
                }
            }
            Ok(())
        })();
        eta_elim.clear();
        if res.is_err() {
            eta_elim.clear_entries();
        }
        res
    }

    fn replace_upper_slot(
        &mut self,
        slot: LuStep,
        old_rank: ElimRank,
        f_vec: &SpikeView<'_>,
        zero_tol: f64,
    ) -> Result<(), Error> {
        let dim = self.dim();
        while self.upper.mat.pop_row_entry(slot)?.is_some() {}
        while self.upper.mat.pop_col_entry(slot)?.is_some() {}

        let order_len = self.upper.order.len();
        if old_rank.index() < order_len.saturating_sub(1) {
            let new_rank_raw = u32::try_from(order_len)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, order_len))?;
            let packed_slot = PackedOpt::some(slot)
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Rows, slot.index()))?;
            *self
                .upper
                .order
                .get_mut(old_rank.index())
                .ok_or(Error::DimensionMismatch)? = PackedOpt::NONE;
            self.upper.order.push(packed_slot);
            *self
                .upper
                .rank
                .get_mut(slot)
                .ok_or(Error::DimensionMismatch)? = ElimRank::new(new_rank_raw);
            if self.upper.order.len() > dim.saturating_mul(2).max(64) {
                self.upper.compact_order()?;
            }
        }

        f_vec.for_each_nonzero(slot, zero_tol, |row, val| {
            let _ = self.upper.mat.insert(row, slot, val)?;
            Ok(())
        })?;
        self.upper.mat.compact_if_fragmented().map_err(Into::into)
    }

    pub(crate) fn check_refactor_trigger(
        &self,
        policy: &Policy,
        residual: f64,
    ) -> Option<RefactorReason> {
        if self.eta_count() >= u32_to_usize(policy.refactor_max_updates().get()) {
            return Some(RefactorReason::UpdateLimit);
        }
        let drift_tol = f64_max(1e-7, 100.0 * policy.zero_tol());
        if !residual.is_finite() || residual.abs().total_cmp(&drift_tol).is_gt() {
            return Some(RefactorReason::ResidualDrift);
        }
        if self.initial_nnz > 0 {
            let ratio = u64_to_f64(usize_to_u64(self.current_nnz()))
                / u64_to_f64(usize_to_u64(self.initial_nnz));
            if ratio.total_cmp(&policy.refactor_growth_trigger()).is_gt() {
                return Some(RefactorReason::Growth);
            }
        }
        if self.initial_max_pivot.total_cmp(&0.0).is_gt()
            && (self.max_pivot_entry / self.initial_max_pivot)
                .total_cmp(&policy.growth_limit())
                .is_gt()
        {
            return Some(RefactorReason::Growth);
        }
        None
    }
}
