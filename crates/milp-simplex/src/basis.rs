//! Rank-2 basis management: [`Partition`], deterministic crash basis, sparse Markowitz LU with
//! dense trailing fallback, Forrest-Tomlin row-eta updates, and hyper-sparse `FTRAN`/`BTRAN`.

mod api;
mod crash;
mod crash_classify;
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

pub use self::api::{
    FactorPrecision, PivotOutcome, PivotSpec, RefactorReason, RepairMode, RepairReport,
};
use self::api::{RepairCtx, build_basis_columns, repair_singular_slots, validate_pivot_spec};
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public function name at module root"
)]
pub use self::crash::{CrashMode, build_crash_basis};
pub use self::lu::LuWork;
use self::lu::{FactorResult, Factorization, factorize_basis};
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public snapshot type name at module root"
)]
pub use self::partition::{BasisSnapshot, Partition, Status};
pub use self::solve::SolveScratch;
use self::solve_sweep::extract_tableau_row_impl;
use crate::lp::{ScaledLp, WorkingView};
use crate::types::{
    Col, ColumnKind, Error, LpRow, Policy, Position, RunControl, Stage, classify_col,
};

const MAX_REPAIR_ROUNDS: usize = 4;

/// Single-owner basis pairing a [`Partition`] with its sparse LU factor, Forrest-Tomlin etas,
/// and refactor diagnostics. Heavy refactorization scratch lives in [`LuWork`].
#[derive(Clone, Debug)]
pub struct Basis {
    partition: Partition,
    factor: Option<Factorization>,
    singular_slots: BitSet<Position>,
    need_refactor: Option<RefactorReason>,
    precision: FactorPrecision,
}

impl Basis {
    /// Creates an all-logical basis with structural columns at [`Status::AtLower`].
    /// # Errors
    /// Returns [`Error::Capacity`] if `var_count + row_count` exceeds `u32::MAX`.
    pub fn logical(var_count: usize, row_count: usize, policy: &Policy) -> Result<Self, Error> {
        Ok(Self::from_partition(
            Partition::logical(var_count, row_count)?,
            policy,
        ))
    }

    /// Creates an all-logical basis using canonical nonbasic statuses derived from `view`.
    /// # Errors
    /// Returns [`Error::Capacity`] if extended column count exceeds `u32::MAX`.
    pub fn logical_with_bounds(view: WorkingView<'_>, policy: &Policy) -> Result<Self, Error> {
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
    pub fn from_partition(partition: Partition, _policy: &Policy) -> Self {
        let row_u32 = partition.row_count_u32();
        Self {
            partition,
            factor: None,
            singular_slots: BitSet::new(row_u32),
            need_refactor: Some(RefactorReason::Initial),
            precision: FactorPrecision::default(),
        }
    }

    /// Shared view of the active [`Partition`].
    #[must_use]
    pub const fn partition(&self) -> &Partition {
        &self.partition
    }

    /// Mutable view of the active [`Partition`]; invalidates cached factors.
    pub fn partition_mut(&mut self) -> &mut Partition {
        self.clear_factor(RefactorReason::BasisReset);
        self.singular_slots.clear();
        &mut self.partition
    }

    /// Updates the status of a nonbasic column without invalidating cached LU factors.
    /// # Errors
    /// Propagates errors from [`Partition::set_nonbasic_status`].
    pub fn set_nonbasic_status(&mut self, col: Col, status: Status) -> Result<(), Error> {
        self.partition.set_nonbasic_status(col, status)
    }

    /// Returns `true` when an active LU factorization is loaded.
    #[must_use]
    pub const fn has_factor(&self) -> bool {
        self.factor.is_some()
    }

    /// Captures a cloneable [`BasisSnapshot`] of the current partition.
    #[must_use]
    pub fn snapshot(&self) -> BasisSnapshot {
        self.partition.snapshot()
    }

    /// Restores `snapshot`, invalidating cached factors and marking refactor required.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `snapshot` is invalid.
    pub fn restore_snapshot(&mut self, snapshot: &BasisSnapshot) -> Result<(), Error> {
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
    pub fn extract_col_scaled(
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
    pub fn refactorize_with(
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
    pub fn refactorize_or_repair(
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
    pub fn ftran_with(
        &self,
        rhs: &Scattered<LpRow, f64>,
        out: &mut Scattered<Position, f64>,
        policy: &Policy,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let factor = self.require_factor()?;
        self::solve::ftran_sparse(factor, rhs, out, policy.zero_tol(), scratch)?;
        Self::charge_solve(control, out.touched_count())
    }

    /// Solves `B^T y = rhs` via hyper-sparse DFS `BTRAN` with adaptive dense switching.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Capacity`], or
    /// [`Error::LimitReached`].
    pub fn btran_with(
        &self,
        rhs: &Scattered<Position, f64>,
        out: &mut Scattered<LpRow, f64>,
        policy: &Policy,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let factor = self.require_factor()?;
        self::solve::btran_sparse(factor, rhs, out, policy.zero_tol(), scratch)?;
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
    pub fn extract_tableau_row(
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
            factor,
            lp,
            &self.partition,
            pos,
            policy.zero_tol(),
            out,
            scratch,
        )?;
        Self::charge_solve(control, out.touched_count())
    }

    /// Applies one basis exchange using an O(1) Forrest-Tomlin eta update.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::InvalidModel`],
    /// [`Error::Capacity`], or [`Error::LimitReached`].
    pub fn pivot_with(
        &mut self,
        lp: &ScaledLp,
        spec: PivotSpec,
        policy: &Policy,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<PivotOutcome, Error> {
        let _ = self.require_factor()?;
        validate_pivot_spec(&self.partition, spec)?;
        let mut spike = std::mem::replace(&mut scratch.marks_row, Scattered::new(0));
        let update_res = Self::extract_col_scaled(lp, spec.entering, &mut spike).and_then(|()| {
            let factor = self.factor.as_mut().ok_or(Error::NumericalFailure {
                stage: Stage::Factorization,
            })?;
            self::eta::push_update(
                factor,
                spec.leaving,
                &spike,
                policy.pivot_tol(),
                policy.zero_tol(),
                scratch,
            )
        });
        let spike_nnz = spike.touched_count();
        spike.clear();
        scratch.marks_row = spike;

        match update_res {
            Ok(()) => {
                let _ = self
                    .partition
                    .swap(spec.leaving, spec.entering, spec.leaving_status)?;
                self.singular_slots.remove(spec.leaving);
                if !control.charge_ops(
                    CounterFamily::Update,
                    Ops::new(usize_to_u64(spike_nnz.max(1))),
                ) {
                    return Err(Error::LimitReached);
                }
                Ok(
                    match self::api::check_refactor_trigger(
                        self.factor.as_ref(),
                        policy,
                        spec.residual,
                    ) {
                        Some(reason) => {
                            self.need_refactor = Some(reason);
                            PivotOutcome::NeedsRefactor(reason)
                        }
                        None => PivotOutcome::Applied,
                    },
                )
            }
            Err(Error::SingularBasis | Error::NumericalFailure { .. }) => {
                self.need_refactor = Some(RefactorReason::SingularUpdate);
                Ok(PivotOutcome::SingularUpdate)
            }
            Err(other) => Err(other),
        }
    }

    /// Resets the basis to all-logical and immediately factorizes it.
    /// # Errors
    /// Returns [`Error::Capacity`], [`Error::NumericalFailure`], or [`Error::LimitReached`].
    pub fn reset_to_logical(
        &mut self,
        lp: &ScaledLp,
        policy: &Policy,
        lu_work: &mut LuWork,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.partition = Partition::logical(lp.var_count(), lp.row_count())?;
        self.singular_slots.resize(lp.row_count_u32());
        self.singular_slots.clear();
        self.clear_factor(RefactorReason::BasisReset);
        self.refactorize_with(lp, policy, lu_work, control)
    }

    /// Returns `true` when `pos` was flagged singular or repaired on the latest refactor.
    #[must_use]
    pub fn is_singular_slot(&self, pos: Position) -> bool {
        self.singular_slots.contains(pos)
    }
    /// Returns `true` when a full refactorization is recommended or required.
    #[must_use]
    pub const fn need_refactor(&self) -> bool {
        self.need_refactor.is_some()
    }
    /// Active [`RefactorReason`], if any.
    #[must_use]
    pub const fn refactor_reason(&self) -> Option<RefactorReason> {
        self.need_refactor
    }
    /// Number of Forrest-Tomlin row etas applied since the last refactorization.
    #[must_use]
    pub fn eta_count(&self) -> usize {
        self.factor.as_ref().map_or(0, Factorization::eta_count)
    }
    /// Combined nonzero count of `L` and `U` core factors (excluding row etas).
    #[must_use]
    pub fn lu_nnz(&self) -> usize {
        self.factor.as_ref().map_or(0, Factorization::lu_nnz)
    }
    /// Active Markowitz threshold used by the current factorization, if loaded.
    #[must_use]
    pub fn factor_markowitz_tol(&self) -> Option<f64> {
        self.factor.as_ref().map(|f| f.active_markowitz_tol)
    }
    /// Configured factorization precision tier.
    #[must_use]
    pub const fn precision(&self) -> FactorPrecision {
        self.precision
    }

    fn run_factor_attempt(
        &self,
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
        let ops = Ops::new(usize_to_u64(lu_work.basis_nnz().max(dim)));
        if !control.charge_ops(CounterFamily::Factorisation, ops) {
            return Err(Error::LimitReached);
        }
        factorize_basis(dim, policy, policy.markowitz_tol(), lu_work)
    }

    fn clear_factor(&mut self, reason: RefactorReason) {
        self.factor = None;
        self.need_refactor = Some(reason);
    }

    fn require_factor(&self) -> Result<&Factorization, Error> {
        self.factor.as_ref().ok_or(Error::NumericalFailure {
            stage: Stage::Factorization,
        })
    }

    fn charge_solve(control: &mut RunControl<'_>, touched: usize) -> Result<(), Error> {
        if control.charge_ops(
            CounterFamily::Engine,
            Ops::new(usize_to_u64(touched.max(1))),
        ) {
            Ok(())
        } else {
            Err(Error::LimitReached)
        }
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
        self.singular_slots.resize(dim_u32);
        if !keep_singular_marks {
            self.singular_slots.clear();
        }
        Ok(())
    }
}
