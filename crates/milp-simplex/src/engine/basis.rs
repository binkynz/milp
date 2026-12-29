//! Rank-2 basis management: [`Partition`], deterministic crash basis, sparse Markowitz LU with
//! dense trailing fallback, Forrest-Tomlin row-eta updates, and hyper-sparse `FTRAN`/`BTRAN`.

mod api;
mod crash;
mod crash_classify;
mod dd;
mod dd_refine;
mod degree;
mod dense;
mod eta;
mod eta_arena;
mod lu;
mod lu_active;
mod lu_build;
mod lu_select;
mod partition;
mod peer;
mod solve;
mod solve_sweep;
#[cfg(test)]
mod tests;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::{BitSet, CapacityError, TableKind};
use milp_core::sparse::Scattered;
use milp_core::util::usize_to_u64;

pub(crate) use self::api::{
    FactorPrecision, FloorPivot, PivotFtranIo, PivotOutcome, PivotSpec, RefactorReason, RepairMode,
    RepairReport,
};
use self::api::{RepairCtx, build_basis_columns, repair_singular_slots};
pub(crate) use self::crash::{CrashMode, build_crash_basis_metered};
pub(crate) use self::lu::LuWork;
use self::lu::{FactorResult, Factorization, factorize_basis_tiered};
pub(crate) use self::partition::{BasisProjector, Partition};
pub use self::partition::{BasisSnapshot, NonbasicStatus, Status};
pub use self::solve::SolveScratch;
use self::solve_sweep::extract_tableau_row_impl;
use crate::engine::lp::{ScaledLp, WorkingView};
use crate::engine::types::{
    Col, ColumnKind, Error, LpRow, Policy, Position, RunControl, Stage, charge_factor_flops,
    classify_col,
};

const MAX_REPAIR_ROUNDS: usize = 4;
const CLEAN_REFACTOR_DECAY: u32 = 8;

/// Single-owner basis pairing a [`Partition`] with its sparse LU factor, Forrest-Tomlin etas,
/// and refactor diagnostics. Heavy refactorization scratch lives in [`LuWork`].
#[derive(Clone, Debug)]
pub(crate) struct Basis {
    partition: Partition,
    factor: Option<Factorization>,
    singular_slots: BitSet<Position>,
    need_refactor: Option<RefactorReason>,
    precision: FactorPrecision,
    markowitz_tier: usize,
    clean_refactors: u32,
    factor_gen: u64,
}

impl Basis {
    /// Creates an all-logical basis with structural columns at [`Status::Nonbasic(NonbasicStatus::AtLower)`].
    /// # Errors
    /// Returns [`Error::Capacity`] if `var_count + row_count` exceeds `u32::MAX`.
    #[cfg(test)]
    pub(crate) fn logical(
        var_count: usize,
        row_count: usize,
        policy: &Policy,
    ) -> Result<Self, Error> {
        Ok(Self::from_partition(
            Partition::logical(var_count, row_count)?,
            policy,
        ))
    }

    /// Creates an all-logical basis using canonical nonbasic statuses derived from `view`.
    /// # Errors
    /// Returns [`Error::Capacity`] if extended column count exceeds `u32::MAX`.
    pub(crate) fn logical_with_bounds(
        view: WorkingView<'_>,
        policy: &Policy,
    ) -> Result<Self, Error> {
        let model = view.model();
        let bounds = model
            .all_var_bounds()
            .keys()
            .map(|c| view.var_bounds(c).ok_or(Error::DimensionMismatch))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::from_partition(
            Partition::logical_with_bounds(
                bounds.into_iter(),
                model.var_count(),
                model.row_count(),
            )?,
            policy,
        ))
    }

    /// Wraps an existing validated `partition` without factoring yet.
    #[must_use]
    pub(crate) fn from_partition(partition: Partition, _policy: &Policy) -> Self {
        let row_u32 = partition.row_count_u32();
        Self {
            partition,
            factor: None,
            singular_slots: BitSet::new(row_u32),
            need_refactor: Some(RefactorReason::Initial),
            precision: FactorPrecision::default(),
            markowitz_tier: 0,
            clean_refactors: 0,
            factor_gen: 0,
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

    /// Clamps every nonbasic status in the partition to a valid status for `lp` without
    /// invalidating cached LU factors.
    /// # Errors
    /// Propagates capacity or partition errors.
    pub(crate) fn sanitize_nonbasic_statuses(&mut self, lp: &ScaledLp) -> Result<(), Error> {
        self.partition.sanitize_nonbasic_statuses(lp)
    }

    /// Returns `true` when an active LU factorization is loaded.
    #[must_use]
    pub(crate) const fn has_factor(&self) -> bool {
        self.factor.is_some()
    }

    /// Captures a cloneable [`BasisSnapshot`] of the current partition.
    #[must_use]
    pub(crate) fn snapshot(&self) -> BasisSnapshot {
        self.partition.snapshot()
    }

    /// Restores `snapshot`, invalidating cached factors and marking refactor required.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `snapshot` is invalid.
    pub(crate) fn restore_snapshot(&mut self, snapshot: &BasisSnapshot) -> Result<(), Error> {
        let restored = Partition::from_snapshot(snapshot)?;
        let row_u32 = restored.row_count_u32();
        self.partition = restored;
        self.clear_factor(RefactorReason::BasisReset);
        self.singular_slots.resize(row_u32);
        self.singular_slots.clear();
        Ok(())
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
        match classify_col(var_count, dim, col).ok_or(Error::DimensionMismatch)? {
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
            FactorResult::Factored(factor) => self.install_factor(*factor, false),
            FactorResult::Singular(info) => {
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
                FactorResult::Factored(factor) => {
                    self.install_factor(*factor, !repaired_slots.is_empty())?;
                    return Ok(RepairReport { repaired_slots });
                }
                FactorResult::Singular(info) => {
                    self.clear_factor(RefactorReason::Repair);
                    let ctx = RepairCtx {
                        var_count,
                        view,
                        mode,
                    };
                    repair_singular_slots(
                        &info,
                        ctx,
                        &mut self.partition,
                        &mut self.singular_slots,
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
        let factor = self.require_factor()?;
        self::solve::ftran_sparse(factor, rhs, out, policy.zero_tol(), scratch)?;
        if self.precision == FactorPrecision::Dd {
            self::dd_refine::refine_ftran(factor, rhs, out, policy.zero_tol(), scratch, control)?;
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
        let factor = self.require_factor()?;
        self::solve::btran_sparse(factor, rhs, out, policy.zero_tol(), scratch)?;
        if self.precision == FactorPrecision::Dd {
            self::dd_refine::refine_btran(factor, rhs, out, policy.zero_tol(), scratch, control)?;
        }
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
        let factor = self.require_factor()?;
        extract_tableau_row_impl(
            self::solve_sweep::TableauRowCtx {
                factor,
                lp,
                partition: &self.partition,
                precision: self.precision,
                zero_tol: policy.zero_tol(),
            },
            pos,
            out,
            scratch,
            control,
        )?;
        Self::charge_solve(control, out.touched_count())
    }

    /// Applies one basis exchange using an O(1) Forrest-Tomlin eta update.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::InvalidModel`],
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
        self.pivot_with_floor(
            lp,
            self::api::FloorPivot {
                spec,
                floor: policy.pivot_tol(),
                use_cached_spike: false,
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
        self.markowitz_tier = 0;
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
    ) -> Result<FactorResult, Error> {
        let dim = lp.row_count();
        let (cols, buf) = lu_work.build_buffers_mut();
        build_basis_columns(lp, &self.partition, cols, buf)?;
        control.tallies_mut().refactorizations =
            control.tallies().refactorizations.saturating_add(1);
        let base_flops = usize_to_u64(lu_work.basis_nnz().max(dim));
        charge_factor_flops(base_flops, control)?;
        let mut meta = factorize_basis_tiered(
            dim,
            policy,
            policy.markowitz_tol(),
            self.markowitz_tier,
            lu_work,
            control,
        )?;
        if matches!(meta.result, FactorResult::Factored(_)) {
            if meta.tier_used > self.markowitz_tier {
                self.markowitz_tier = meta.tier_used;
                self.clean_refactors = 0;
            } else if self.markowitz_tier > 0 {
                self.clean_refactors = self.clean_refactors.saturating_add(1);
                if self.clean_refactors >= CLEAN_REFACTOR_DECAY {
                    self.markowitz_tier = self.markowitz_tier.saturating_sub(1);
                    self.clean_refactors = 0;
                }
            }
        }
        if self.precision == FactorPrecision::Dd
            && let FactorResult::Factored(factor) = &mut meta.result
        {
            factor.dd_basis = Some(self::dd_refine::DdBasis::from_raw_lines(
                lu_work.basis_cols(),
            )?);
        }
        Ok(meta.result)
    }

    fn clear_factor(&mut self, reason: RefactorReason) {
        self.factor = None;
        self.need_refactor = Some(reason);
        self.factor_gen = self.factor_gen.wrapping_add(1);
    }

    fn require_factor(&self) -> Result<&Factorization, Error> {
        self.factor.as_ref().ok_or(Error::NumericalFailure {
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
        factor: Factorization,
        keep_singular_marks: bool,
    ) -> Result<(), Error> {
        let dim_u32 = u32::try_from(factor.dim())
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, factor.dim()))?;
        self.factor = Some(factor);
        self.need_refactor = None;
        self.factor_gen = self.factor_gen.wrapping_add(1);
        self.singular_slots.resize(dim_u32);
        if !keep_singular_marks {
            self.singular_slots.clear();
        }
        Ok(())
    }
}
