//! Public basis policy/outcome types and basis-column extraction helper.

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::LpRow;
use milp_core::invariant::{self, Origin};
use milp_core::sparse::Scattered;
use milp_core::units::PositiveFiniteF64;
use milp_core::util::{f64_max, u32_to_usize, u64_to_f64, usize_to_u64};

use super::Basis;
use super::lu::{Factorization, RawLines, SingularInfo};
use super::partition::NonbasicStatus;
use super::solve::SolveScratch;
use crate::error::{Error, Stage};
use crate::lp::{Col, ColumnKind, Position, ScaledLp, WorkingView};
use crate::policy::Policy;

/// Floating-point precision tier used by basis factorization.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum FactorPrecision {
    /// Standard IEEE-754 double-precision LU factorization.
    #[default]
    F64,
    /// Double-precision LU factorization paired with portable double-double iterative refinement.
    Dd,
}

/// Disposition of structural columns ejected during [`super::Basis::refactorize_or_repair`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RepairMode {
    /// Place each ejected column at its canonical resting bound status.
    RestingBound,
    /// Mark each ejected column [`NonbasicStatus::SuperBasic`] (used by crossover).
    EjectToSuperBasic,
}

/// Reason a basis refactorization is requested or recommended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RefactorReason {
    /// No factorization has been computed yet.
    Initial,
    /// Eta update count reached [`crate::policy::Policy::refactor_max_updates`].
    UpdateLimit,
    /// Factor fill or pivot magnitude exceeded the configured growth threshold.
    Growth,
    /// Observed pivot residual drifted beyond tolerance.
    ResidualDrift,
    /// An eta update encountered a singular or unstable pivot.
    SingularUpdate,
    /// Basis partition was replaced or reset.
    BasisReset,
    /// Singular basis slots were repaired and must be kept fresh.
    Repair,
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

/// Source policy for the post-`L`/eta spike vector consumed by `Basis::pivot_with_floor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SpikeSource {
    /// Always extract the entering column and recompute `L^-1`/eta updates.
    Fresh,
    /// Reuse `scratch.cached_spike` when its column and factor generation match.
    CachedIfMatching,
}

impl Basis {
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

/// Output and scratch workspace for [`Basis::ftran_for_pivot`].
pub(crate) struct PivotFtranIo<'a> {
    /// Output solution vector.
    pub(crate) out: &'a mut Scattered<Position, f64>,
    /// Reusable solve scratch carrying the one-shot spike cache.
    pub(crate) scratch: &'a mut SolveScratch,
}

impl Basis {
    /// Solves `B x = rhs` for dual steepest-edge `tau` using its dedicated `reach_ema` tracker.
    pub(crate) fn ftran_tau(
        &self,
        rhs: &Scattered<LpRow, f64>,
        out: &mut Scattered<Position, f64>,
        policy: &Policy,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let factor = self.require_factor()?;
        factor.ftran_tau_sparse(rhs, out, policy.zero_tol(), scratch)?;
        if factor.is_dd() {
            factor.refine_ftran(rhs, out, policy.zero_tol(), scratch, control)?;
        }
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
        let factor = self.require_factor()?;
        scratch.cached_spike.invalidate();
        let mut spike = std::mem::replace(&mut scratch.marks_row, Scattered::new(0));
        let res = Self::extract_col_scaled(lp, entering, &mut spike).and_then(|()| {
            if factor.is_dd() {
                factor.ftran_sparse(&spike, out, policy.zero_tol(), scratch)?;
                factor.refine_ftran(&spike, out, policy.zero_tol(), scratch, control)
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

    /// Configures the factorization precision tier. Switching to [`FactorPrecision::Dd`] clears
    /// any cached factor that lacks a basis-column snapshot while preserving the active partition.
    pub(crate) fn set_precision(&mut self, precision: FactorPrecision) {
        self.precision = precision;
        if precision == FactorPrecision::Dd && self.factor_slot.factor().is_some_and(|f| !f.is_dd())
        {
            self.clear_factor(RefactorReason::BasisReset);
        }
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
        let _ = self.require_factor()?;
        self.validate_pivot_spec(spec)?;
        let use_cached = spike_source == SpikeSource::CachedIfMatching
            && self.precision == FactorPrecision::F64
            && scratch.cached_spike.matches(spec.entering, self.factor_gen);
        let (update_res, spike_nnz) = if use_cached {
            let factor = self
                .factor_slot
                .factor_mut()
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
                let factor = self
                    .factor_slot
                    .factor_mut()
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
                && let Some(dd_basis) = self
                    .factor_slot
                    .factor_mut()
                    .and_then(Factorization::dd_basis_mut)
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
}

#[derive(Clone, Copy)]
pub(super) struct RepairCtx<'a> {
    pub(super) var_count: usize,
    pub(super) view: WorkingView<'a>,
    pub(super) mode: RepairMode,
}

impl Basis {
    pub(super) fn build_basis_columns(
        &self,
        lp: &ScaledLp,
        columns: &mut RawLines<LpRow>,
        buf: &mut Vec<(LpRow, f64)>,
    ) -> Result<(), Error> {
        let var_count = lp.var_count();
        let dim = lp.row_count();
        columns.reset(dim, dim);
        for (_, &col) in self.partition.basic_cols().iter() {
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

    pub(super) fn repair_singular_slots(
        &mut self,
        info: &SingularInfo,
        ctx: RepairCtx<'_>,
        repaired_slots: &mut Vec<RepairedSlot>,
    ) -> Result<(), Error> {
        if info.missing_rows.is_empty() || info.missing_rows.len() != info.singular_cols.len() {
            return Err(Error::SingularBasis);
        }
        for &row in &info.missing_rows {
            if self.partition.is_basic(Col::logical(ctx.var_count, row)?) {
                return Err(Error::SingularBasis);
            }
        }
        for (&slot, &row) in info.singular_cols.iter().zip(&info.missing_rows) {
            let log = Col::logical(ctx.var_count, row)?;
            let ejected = self
                .partition
                .basic_col(slot)
                .ok_or(Error::DimensionMismatch)?;
            let status = match ctx.mode {
                RepairMode::EjectToSuperBasic => NonbasicStatus::SuperBasic,
                RepairMode::RestingBound => NonbasicStatus::default_for_bounds(
                    ctx.view
                        .col_bounds(ejected)
                        .ok_or(Error::DimensionMismatch)?,
                ),
            };
            let _ = self.partition.swap(slot, log, status)?;
            let _ = self.singular_slots.insert(slot);
            repaired_slots.push(RepairedSlot {
                slot,
                ejected,
                status,
            });
        }
        Ok(())
    }

    pub(super) fn validate_pivot_spec(&self, spec: PivotSpec) -> Result<(), Error> {
        let entering = self
            .partition
            .status(spec.entering)
            .ok_or(Error::DimensionMismatch)?;
        if entering.is_basic() {
            return Err(invariant::Error::new(Origin::Simplex, "column is already basic").into());
        }
        if self.partition.basic_col(spec.leaving).is_none() {
            return Err(Error::DimensionMismatch);
        }
        Ok(())
    }
}

impl Factorization {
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
