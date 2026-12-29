//! Rank-3 basis management: [`Partition`], deterministic crash basis, sparse Markowitz LU with
//! dense trailing fallback, Forrest-Tomlin row-eta updates, and hyper-sparse `FTRAN`/`BTRAN`.

mod crash;
mod dd;
mod eta;
mod lu;
mod partition;
mod pivot;
mod solve;
#[cfg(test)]
mod tests;
mod types;

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::LpRow;
use milp_core::index::{BitSet, CapacityError, TableKind};
use milp_core::sparse::Scattered;
use milp_core::units::OpenUnitF64;
#[cfg(test)]
use milp_core::units::PositiveFiniteF64;
use milp_core::util::usize_to_u64;

pub(crate) use self::crash::{CrashMode, build_crash_basis_metered};
use self::dd::{DdBasis, DdSystem};
pub(crate) use self::lu::LuWork;
use self::lu::{FactorResult, Factorization, MarkowitzTier};
pub(crate) use self::partition::{BasisProjector, Partition};
pub use self::partition::{BasisSnapshot, NonbasicStatus, Status};
use self::pivot::{FactorSlot, RepairCtx};
pub(crate) use self::pivot::{
    FloorPivot, PivotFtranIo, PivotOutcome, PivotSpec, RepairReport, RepairedSlot,
};
pub(crate) use self::solve::SolveScratch;
use self::types::FactorGen;
pub(crate) use self::types::{FactorPrecision, RefactorReason, RepairMode, SpikeSource};
use crate::error::{Error, PolicyError, Stage};
use crate::lp::{
    Col, ColumnKind, Position, ScaledLp, ScaledRange, WorkingView, charge_factor_flops,
};
use crate::policy::Policy;

const MAX_REPAIR_ROUNDS: usize = 4;
const CLEAN_REFACTOR_DECAY: u32 = 8;

/// Single-owner basis pairing a [`Partition`] with its sparse LU factor, Forrest-Tomlin etas,
/// and refactor diagnostics. Heavy refactorization scratch lives in [`LuWork`].
#[derive(Clone, Debug)]
pub(crate) struct Basis {
    partition: Partition,
    factor_slot: FactorSlot,
    singular_slots: BitSet<Position>,
    precision: FactorPrecision,
    markowitz_tier: MarkowitzTier,
    clean_refactors: u32,
    factor_gen: FactorGen,
}

impl Basis {
    /// Creates an all-logical basis with structural columns at [`Status::Nonbasic(NonbasicStatus::AtLower)`].
    /// # Errors
    /// Returns [`Error::Capacity`] if `var_count + row_count` exceeds `u32::MAX`.
    #[cfg(test)]
    pub(crate) fn logical(
        var_count: usize,
        row_count: usize,
        _policy: &Policy,
    ) -> Result<Self, Error> {
        Ok(Self::from_partition(Partition::logical(
            var_count, row_count,
        )?))
    }

    /// Creates an all-logical basis using canonical nonbasic statuses derived from `view`.
    /// # Errors
    /// Returns [`Error::Capacity`] if extended column count exceeds `u32::MAX`.
    pub(crate) fn logical_with_bounds(
        view: WorkingView<'_>,
        _policy: &Policy,
    ) -> Result<Self, Error> {
        let model = view.model();
        let bounds = model
            .all_var_bounds()
            .keys()
            .map(|c| view.var_bounds(c).ok_or(Error::DimensionMismatch))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::from_partition(Partition::logical_with_bounds(
            bounds.into_iter(),
            model.var_count(),
            model.row_count(),
        )?))
    }

    /// Wraps an existing validated `partition` without factoring yet.
    #[must_use]
    pub(crate) fn from_partition(partition: Partition) -> Self {
        let row_u32 = partition.row_count_u32();
        Self {
            partition,
            factor_slot: FactorSlot::Unfactored(RefactorReason::Initial),
            singular_slots: BitSet::new(row_u32),
            precision: FactorPrecision::default(),
            markowitz_tier: MarkowitzTier::BASE,
            clean_refactors: 0,
            factor_gen: FactorGen::default(),
        }
    }

    /// Shared view of the active [`Partition`].
    #[must_use]
    pub(crate) const fn partition(&self) -> &Partition {
        &self.partition
    }

    /// Mutable view of the active [`Partition`]; invalidates cached factors.
    #[cfg(test)]
    pub(crate) fn partition_mut(&mut self) -> &mut Partition {
        self.clear_factor(RefactorReason::BasisReset);
        self.singular_slots.clear();
        &mut self.partition
    }

    /// Updates the status of a nonbasic column without invalidating cached LU factors.
    /// # Errors
    /// Propagates errors from [`Partition::set_nonbasic_status`].
    pub(crate) fn set_nonbasic_status(
        &mut self,
        col: Col,
        status: NonbasicStatus,
    ) -> Result<(), Error> {
        self.partition.set_nonbasic_status(col, status)
    }

    /// Clamps a single nonbasic column's status to one valid for `range` in `O(1)` without
    /// invalidating cached LU factors.
    /// # Errors
    /// Propagates errors from [`Partition::sanitize_col_status`].
    pub(crate) fn sanitize_col_status(
        &mut self,
        col: Col,
        range: ScaledRange,
    ) -> Result<(), Error> {
        self.partition.sanitize_col_status(col, range)
    }

    /// Clamps every nonbasic status in the partition to a valid status for `lp` without
    /// invalidating cached LU factors.
    /// # Errors
    /// Propagates capacity or partition errors.
    pub(crate) fn sanitize_nonbasic_statuses(&mut self, lp: &ScaledLp) -> Result<(), Error> {
        self.partition.sanitize_nonbasic_statuses(lp)
    }

    /// Returns `true` when `pos` was flagged singular or repaired on the latest refactor.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_singular_slot(&self, pos: Position) -> bool {
        self.singular_slots.contains(pos)
    }

    /// Returns `true` when a full refactorization is recommended or required.
    #[must_use]
    pub(crate) const fn need_refactor(&self) -> bool {
        self.factor_slot.refactor_reason().is_some()
    }

    /// Active [`RefactorReason`], if any.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn refactor_reason(&self) -> Option<RefactorReason> {
        self.factor_slot.refactor_reason()
    }

    /// Number of Forrest-Tomlin row etas applied since the last refactorization.
    #[must_use]
    pub(crate) fn eta_count(&self) -> usize {
        self.factor_slot
            .factor()
            .map_or(0, Factorization::eta_count)
    }

    /// Active Markowitz threshold used by the current factorization, if loaded.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn factor_markowitz_tol(&self) -> Option<f64> {
        self.factor_slot.factor().map(|f| f.active_markowitz_tol)
    }

    /// Configured factorization precision tier.
    #[must_use]
    pub(crate) const fn precision(&self) -> FactorPrecision {
        self.precision
    }

    /// Configures the factorization precision tier. Switching to [`FactorPrecision::Dd`] clears
    /// any cached factor that lacks a basis-column snapshot while preserving the active partition.
    pub(crate) fn set_precision(&mut self, precision: FactorPrecision) {
        self.precision = precision;
        if precision == FactorPrecision::Dd
            && self.factor_slot.parts().is_some_and(|(_, dd)| dd.is_none())
        {
            self.clear_factor(RefactorReason::BasisReset);
        }
    }

    /// Returns `true` when an active LU factorization is loaded.
    #[must_use]
    pub(crate) const fn has_factor(&self) -> bool {
        self.factor_slot.factor().is_some()
    }

    /// Captures a cloneable [`BasisSnapshot`] of the current partition.
    #[must_use]
    pub(crate) fn snapshot(&self) -> BasisSnapshot {
        self.partition.snapshot()
    }

    /// Restores `snapshot`, invalidating cached factors and marking refactor required.
    pub(crate) fn restore_snapshot(&mut self, snapshot: &BasisSnapshot) {
        let restored = Partition::from_snapshot(snapshot);
        let row_u32 = restored.row_count_u32();
        self.partition = restored;
        self.clear_factor(RefactorReason::BasisReset);
        self.singular_slots.resize(row_u32);
        self.singular_slots.clear();
    }

    /// Extracts the pre-scaled column vector of extended column `col` (`-e_r` for logical `r`).
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::Capacity`].
    pub(crate) fn extract_col_scaled(
        lp: &ScaledLp,
        col: Col,
        out: &mut Scattered<LpRow, f64>,
    ) -> Result<(), Error> {
        let var_count = lp.var_count();
        let dim = lp.row_count();
        let dim_u32 = lp.row_count_u32();
        out.ensure_len(dim_u32);
        out.clear();
        match col
            .classify(var_count, dim)
            .ok_or(Error::DimensionMismatch)?
        {
            ColumnKind::Structural(lp_col) => {
                let (rows, vals) = lp.col(lp_col).ok_or(Error::DimensionMismatch)?;
                for (&row, &val) in rows.iter().zip(vals) {
                    if val != 0.0 {
                        out.accumulate(row, val, |acc, d| acc + d)?;
                    }
                }
            }
            ColumnKind::Logical(row) => out.set(row, -1.0)?,
        }
        Ok(())
    }

    /// Factorizes the active basis from `lp` using 5-tier Markowitz escalation.
    /// # Errors
    /// Returns [`Error::SingularBasis`], [`Error::NumericalFailure`], [`Error::Capacity`],
    /// [`Error::DimensionMismatch`], or [`Error::LimitReached`].
    pub(crate) fn refactorize_with(
        &mut self,
        lp: &ScaledLp,
        policy: &Policy,
        lu_work: &mut LuWork,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let dim_u32 = lp.row_count_u32();
        match self.run_factor_attempt(lp, policy, lu_work, control)? {
            (FactorResult::Factored(factor), dd) => self.install_factor(factor, dd, false),
            (FactorResult::Singular(info), _) => {
                self.singular_slots.resize(dim_u32);
                self.singular_slots.clear();
                for &slot in &info.singular_cols {
                    let _ = self.singular_slots.insert(slot);
                }
                self.clear_factor(RefactorReason::Repair);
                Err(Error::SingularBasis)
            }
        }
    }

    /// Refactorizes the basis, repairing rank-deficient slots with uncovered row logicals across
    /// bounded retries when nested singularity occurs.
    /// # Errors
    /// Returns [`Error::SingularBasis`] when rank deficiency cannot be repaired, or propagates
    /// numerical, capacity, dimension, and limit errors.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit workspace and RunControl threading matches public API"
    )]
    pub(crate) fn refactorize_or_repair(
        &mut self,
        lp: &ScaledLp,
        view: WorkingView<'_>,
        policy: &Policy,
        mode: RepairMode,
        lu_work: &mut LuWork,
        control: &mut RunControl<'_>,
    ) -> Result<RepairReport, Error> {
        let var_count = lp.var_count();
        let dim_u32 = lp.row_count_u32();
        let mut repaired_slots = Vec::new();
        self.singular_slots.resize(dim_u32);
        self.singular_slots.clear();

        for _ in 0..MAX_REPAIR_ROUNDS {
            match self.run_factor_attempt(lp, policy, lu_work, control)? {
                (FactorResult::Factored(factor), dd) => {
                    self.install_factor(factor, dd, !repaired_slots.is_empty())?;
                    return Ok(RepairReport { repaired_slots });
                }
                (FactorResult::Singular(info), _) => {
                    self.clear_factor(RefactorReason::Repair);
                    let ctx = RepairCtx {
                        var_count,
                        view,
                        mode,
                    };
                    ctx.repair_singular_slots(
                        &mut self.partition,
                        &mut self.singular_slots,
                        &info,
                        &mut repaired_slots,
                    )?;
                }
            }
        }
        self.clear_factor(RefactorReason::Repair);
        Err(Error::SingularBasis)
    }

    /// Solves `B x = rhs` via hyper-sparse DFS `FTRAN` with adaptive dense switching.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Capacity`], or
    /// [`Error::LimitReached`].
    pub(crate) fn ftran_with(
        &self,
        rhs: &Scattered<LpRow, f64>,
        out: &mut Scattered<Position, f64>,
        policy: &Policy,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let (factor, dd) = self.require_factor_parts()?;
        factor.ftran_sparse(rhs, out, policy.zero_tol(), scratch)?;
        let sys = dd.map(|dd| DdSystem { factor, dd });
        DdBasis::refine_ftran_opt(sys, rhs, out, policy.zero_tol(), scratch, control)?;
        Self::charge_solve(control, out.touched_count())
    }

    /// Solves `B x = rhs` for dual steepest-edge `tau` using its dedicated `reach_ema` tracker.
    pub(crate) fn ftran_tau(
        &self,
        rhs: &Scattered<LpRow, f64>,
        out: &mut Scattered<Position, f64>,
        policy: &Policy,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let (factor, dd) = self.require_factor_parts()?;
        factor.ftran_tau_sparse(rhs, out, policy.zero_tol(), scratch)?;
        let sys = dd.map(|dd| DdSystem { factor, dd });
        DdBasis::refine_ftran_opt(sys, rhs, out, policy.zero_tol(), scratch, control)?;
        Self::charge_solve(control, out.touched_count())
    }

    /// Extracts `entering` and solves `B x = a_entering`, caching the post-`L`/eta spike vector
    /// in `io.scratch` so a subsequent `pivot_with_floor` skips duplicate extraction and solves.
    pub(crate) fn ftran_for_pivot(
        &self,
        lp: &ScaledLp,
        entering: Col,
        policy: &Policy,
        io: PivotFtranIo<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let PivotFtranIo { out, scratch } = io;
        let (factor, dd) = self.require_factor_parts()?;
        scratch.cached_spike.invalidate();
        let mut spike = std::mem::replace(&mut scratch.marks_row, Scattered::new(0));
        let res = Self::extract_col_scaled(lp, entering, &mut spike).and_then(|()| {
            if let Some(dd) = dd {
                factor.ftran_sparse(&spike, out, policy.zero_tol(), scratch)?;
                DdBasis::refine_ftran(
                    DdSystem { factor, dd },
                    &spike,
                    out,
                    policy.zero_tol(),
                    scratch,
                    control,
                )
            } else {
                factor.ftran_for_pivot_sparse(
                    &spike,
                    out,
                    policy.zero_tol(),
                    (entering, self.factor_gen),
                    scratch,
                )
            }
        });
        spike.clear();
        scratch.marks_row = spike;
        if let Err(err) = res {
            scratch.cached_spike.invalidate();
            return Err(err);
        }
        Self::charge_solve(control, out.touched_count())
    }

    /// Solves `B^T y = rhs` via hyper-sparse DFS `BTRAN` with adaptive dense switching.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Capacity`], or
    /// [`Error::LimitReached`].
    pub(crate) fn btran_with(
        &self,
        rhs: &Scattered<Position, f64>,
        out: &mut Scattered<LpRow, f64>,
        policy: &Policy,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let (factor, dd) = self.require_factor_parts()?;
        factor.btran_sparse(rhs, out, policy.zero_tol(), scratch)?;
        let sys = dd.map(|dd| DdSystem { factor, dd });
        DdBasis::refine_btran_opt(sys, rhs, out, policy.zero_tol(), scratch, control)?;
        Self::charge_solve(control, out.touched_count())
    }

    /// Extracts the scaled nonbasic tableau row `(B^{-1} A_N)[pos, :]` into `out`.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Capacity`], or
    /// [`Error::LimitReached`].
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit workspace and RunControl threading matches public API"
    )]
    pub(crate) fn extract_tableau_row(
        &self,
        lp: &ScaledLp,
        pos: Position,
        policy: &Policy,
        out: &mut Scattered<Col, f64>,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let (factor, dd) = self.require_factor_parts()?;
        let dim = factor.dim();
        let mut unit_rhs = std::mem::replace(&mut scratch.unit_rhs, Scattered::new(0));
        let mut pi = std::mem::replace(&mut scratch.marks_row, Scattered::new(0));
        let res = (|| {
            SolveScratch::prepare_unit_rhs(dim, &self.partition, pos, &mut unit_rhs)?;
            pi.ensure_len(unit_rhs.len());
            pi.clear();
            if scratch.work.len() != dim {
                scratch.work.try_fill(dim, 0.0)?;
            }
            factor.btran_core(
                &unit_rhs,
                &mut pi,
                policy.zero_tol(),
                &mut scratch.work,
                &mut scratch.dfs_btran,
            )?;
            let sys = dd.map(|dd| DdSystem { factor, dd });
            DdBasis::refine_btran_opt(
                sys,
                &unit_rhs,
                &mut pi,
                policy.zero_tol(),
                scratch,
                control,
            )?;
            scratch.project_tableau_row(lp, &self.partition, &pi, policy.zero_tol(), out)
        })();
        unit_rhs.clear();
        pi.clear();
        scratch.unit_rhs = unit_rhs;
        scratch.marks_row = pi;
        res?;
        Self::charge_solve(control, out.touched_count())
    }

    /// Applies one basis exchange using an explicit validated pivot floor for the eta update.
    ///
    /// Strictly non-stopping on deterministic limits during mutation (`control.record`); callers
    /// should invoke `control.check_stop()` after completing atomic iterate and weight commits.
    pub(crate) fn pivot_with_floor(
        &mut self,
        lp: &ScaledLp,
        req: FloorPivot,
        policy: &Policy,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<PivotOutcome, Error> {
        let FloorPivot {
            spec,
            floor,
            spike_source,
        } = req;
        let pivot_floor = floor.get();
        let _ = self.require_factor_parts()?;
        spec.validate(&self.partition)?;
        let use_cached = spike_source == SpikeSource::CachedIfMatching
            && self.precision == FactorPrecision::F64
            && scratch.cached_spike.matches(spec.entering, self.factor_gen);
        let (update_res, spike_nnz) = if use_cached {
            let (factor, _) = self
                .factor_slot
                .parts_mut()
                .ok_or(Error::NumericalFailure {
                    stage: Stage::Factorization,
                })?;
            let nnz = scratch.cached_spike.touched().len();
            let res = factor.push_update_cached(
                spec.leaving,
                &scratch.cached_spike,
                pivot_floor,
                policy.zero_tol(),
                &mut scratch.eta_elim,
            );
            (res, nnz)
        } else {
            let mut spike = std::mem::replace(&mut scratch.marks_row, Scattered::new(0));
            let res = Self::extract_col_scaled(lp, spec.entering, &mut spike).and_then(|()| {
                let (factor, _) = self
                    .factor_slot
                    .parts_mut()
                    .ok_or(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    })?;
                factor.push_update(
                    spec.leaving,
                    &spike,
                    pivot_floor,
                    policy.zero_tol(),
                    scratch,
                )
            });
            let nnz = spike.touched_count();
            let dd_res = if res.is_ok()
                && let Some((_, Some(dd_basis))) = self.factor_slot.parts_mut()
            {
                dd_basis.replace_col(spec.leaving, &spike)
            } else {
                Ok(())
            };
            spike.clear();
            scratch.marks_row = spike;
            if let Err(err) = dd_res {
                scratch.cached_spike.invalidate();
                self.clear_factor(RefactorReason::BasisReset);
                return Err(err);
            }
            (res, nnz)
        };
        scratch.cached_spike.invalidate();

        match update_res {
            Ok(()) => {
                if let Err(err) =
                    self.partition
                        .swap(spec.leaving, spec.entering, spec.leaving_status)
                {
                    // Factor was already updated for the exchange; discard it so state cannot diverge.
                    self.clear_factor(RefactorReason::BasisReset);
                    return Err(err);
                }
                self.singular_slots.remove(spec.leaving);
                self.factor_gen = self.factor_gen.next();
                let _ = control.record(
                    CounterFamily::Update,
                    Ops::new(usize_to_u64(spike_nnz.max(1))),
                );
                let outcome = match self
                    .factor_slot
                    .factor()
                    .and_then(|f| f.check_refactor_trigger(policy, spec.residual))
                {
                    Some(reason) => {
                        self.factor_slot.mark_stale(reason);
                        PivotOutcome::NeedsRefactor(reason)
                    }
                    None => PivotOutcome::Applied,
                };
                Ok(outcome)
            }
            Err(Error::SingularBasis | Error::NumericalFailure { .. }) => {
                self.factor_slot.mark_stale(RefactorReason::SingularUpdate);
                Ok(PivotOutcome::SingularUpdate)
            }
            Err(other) => Err(other),
        }
    }

    /// Applies one basis exchange using an O(1) Forrest-Tomlin eta update.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Invariant`],
    /// [`Error::Capacity`], or [`Error::LimitReached`].
    #[cfg(test)]
    pub(crate) fn pivot_with(
        &mut self,
        lp: &ScaledLp,
        spec: PivotSpec,
        policy: &Policy,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<PivotOutcome, Error> {
        let floor = PositiveFiniteF64::new(policy.pivot_tol())
            .map_err(|_| Error::InvalidPolicy(PolicyError::InvalidPivotTol))?;
        self.pivot_with_floor(
            lp,
            FloorPivot {
                spec,
                floor,
                spike_source: SpikeSource::Fresh,
            },
            policy,
            scratch,
            control,
        )
    }

    /// Resets the basis to all-logical and immediately factorizes it.
    /// # Errors
    /// Returns [`Error::Capacity`], [`Error::NumericalFailure`], or [`Error::LimitReached`].
    pub(crate) fn reset_to_logical(
        &mut self,
        lp: &ScaledLp,
        policy: &Policy,
        lu_work: &mut LuWork,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.partition = Partition::logical(lp.var_count(), lp.row_count())?;
        self.singular_slots.resize(lp.row_count_u32());
        self.singular_slots.clear();
        self.markowitz_tier = MarkowitzTier::BASE;
        self.clean_refactors = 0;
        self.clear_factor(RefactorReason::BasisReset);
        self.refactorize_with(lp, policy, lu_work, control)
    }

    fn run_factor_attempt(
        &mut self,
        lp: &ScaledLp,
        policy: &Policy,
        lu_work: &mut LuWork,
        control: &mut RunControl<'_>,
    ) -> Result<(FactorResult, Option<DdBasis>), Error> {
        let dim = lp.row_count();
        let (cols, buf) = lu_work.build_buffers_mut();
        self.partition.build_basis_columns(lp, cols, buf)?;
        control.tallies_mut().refactorizations =
            control.tallies().refactorizations.saturating_add(1);
        let base_flops = usize_to_u64(lu_work.basis_nnz().max(dim));
        charge_factor_flops(base_flops, control)?;
        let requested_tol = OpenUnitF64::new(policy.markowitz_tol())
            .map_err(|_| Error::InvalidPolicy(PolicyError::InvalidMarkowitzTol))?;
        let meta = Factorization::factorize_tiered(
            dim,
            policy,
            requested_tol,
            self.markowitz_tier,
            lu_work,
            control,
        )?;
        if matches!(meta.result, FactorResult::Factored(_)) {
            if meta.tier_used > self.markowitz_tier {
                self.markowitz_tier = meta.tier_used;
                self.clean_refactors = 0;
            } else if self.markowitz_tier.is_escalated() {
                self.clean_refactors = self.clean_refactors.saturating_add(1);
                if self.clean_refactors >= CLEAN_REFACTOR_DECAY {
                    self.markowitz_tier = self.markowitz_tier.decay();
                    self.clean_refactors = 0;
                }
            }
        }
        let dd = if self.precision == FactorPrecision::Dd
            && matches!(meta.result, FactorResult::Factored(_))
        {
            Some(DdBasis::from_raw_lines(lu_work.basis_cols())?)
        } else {
            None
        };
        Ok((meta.result, dd))
    }

    fn clear_factor(&mut self, reason: RefactorReason) {
        self.factor_slot = FactorSlot::Unfactored(reason);
        self.factor_gen = self.factor_gen.next();
    }

    fn require_factor_parts(&self) -> Result<(&Factorization, Option<&DdBasis>), Error> {
        self.factor_slot.parts().ok_or(Error::NumericalFailure {
            stage: Stage::Factorization,
        })
    }

    #[cfg(test)]
    fn require_factor(&self) -> Result<&Factorization, Error> {
        self.factor_slot.factor().ok_or(Error::NumericalFailure {
            stage: Stage::Factorization,
        })
    }

    fn charge_solve(control: &mut RunControl<'_>, touched: usize) -> Result<(), Error> {
        control
            .charge_ops_or_stop(
                CounterFamily::Engine,
                Ops::new(usize_to_u64(touched.max(1))),
            )
            .map_err(Into::into)
    }

    fn install_factor(
        &mut self,
        factor: Box<Factorization>,
        dd: Option<DdBasis>,
        keep_singular_marks: bool,
    ) -> Result<(), Error> {
        let dim_u32 = u32::try_from(factor.dim())
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, factor.dim()))?;
        debug_assert_eq!(dd.is_some(), self.precision == FactorPrecision::Dd);
        self.factor_slot = FactorSlot::Factored {
            factor,
            dd,
            stale: None,
        };
        self.factor_gen = self.factor_gen.next();
        self.singular_slots.resize(dim_u32);
        if !keep_singular_marks {
            self.singular_slots.clear();
        }
        Ok(())
    }
}
