//! Public basis policy/outcome types and basis-column extraction helper.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::BitSet;
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, u32_to_usize, u64_to_f64, usize_to_u64};

use super::Basis;
use super::lu::build::RawLines;
use super::lu::{Factorization, SingularInfo};
use super::partition::{Partition, Status};
use super::solve::SolveScratch;
use crate::lp::{ScaledLp, WorkingView};
use crate::types::{
    Col, ColumnKind, Error, LpRow, Policy, Position, RunControl, Stage, classify_col, logical_col,
};

/// Floating-point precision tier used by basis factorization.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FactorPrecision {
    /// Standard IEEE-754 double-precision LU factorization.
    #[default]
    F64,
    /// Double-precision LU factorization paired with portable double-double iterative refinement.
    Dd,
}

/// Disposition of structural columns ejected during [`super::Basis::refactorize_or_repair`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RepairMode {
    /// Place each ejected column at its canonical resting bound status.
    RestingBound,
    /// Mark each ejected column [`Status::SuperBasic`] (used by crossover).
    EjectToSuperBasic,
}

/// Reason a basis refactorization is requested or recommended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefactorReason {
    /// No factorization has been computed yet.
    Initial,
    /// Eta update count reached [`crate::types::Policy::refactor_max_updates`].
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

/// Specification of one basis exchange passed to [`super::Basis::pivot_with`].
#[derive(Clone, Copy, Debug)]
pub struct PivotSpec {
    /// Basis slot being vacated.
    pub leaving: Position,
    /// Nonbasic extended column entering the basis at `leaving`.
    pub entering: Col,
    /// Nonbasic status assigned to the leaving column.
    pub leaving_status: Status,
    /// Observed absolute residual drift from the pivot step.
    pub residual: f64,
}

/// Outcome returned by [`super::Basis::pivot_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PivotOutcome {
    /// Eta update and partition exchange succeeded without triggering refactorization.
    Applied,
    /// Eta update and partition exchange succeeded; caller should refactorize soon.
    NeedsRefactor(RefactorReason),
    /// Eta update was singular or numerically unstable; partition and factor were unchanged.
    SingularUpdate,
}

/// Summary of one [`super::Basis::refactorize_or_repair`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepairReport {
    /// Chronological slot replacements with uncovered row logicals:
    /// `(slot, ejected_col, assigned_status)`. A slot may appear more than once across bounded
    /// nested repair rounds.
    pub repaired_slots: Vec<(Position, Col, Status)>,
}

impl RepairReport {
    /// Returns `true` when the basis factored at full rank with zero replacements.
    #[must_use]
    pub fn is_intact(&self) -> bool {
        self.repaired_slots.is_empty()
    }
}

impl Basis {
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
}

/// Pivot specification paired with an explicit pivot magnitude floor and one-shot cache flag.
#[derive(Clone, Copy, Debug)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "re-exported as pub(crate) from crate::basis"
)]
pub(crate) struct FloorPivot {
    /// Basis exchange specification.
    pub(crate) spec: PivotSpec,
    /// Strict lower bound on `|pivot|` required for this exchange.
    pub(crate) floor: f64,
    /// One-shot authorization to consume `scratch.cached_spike` from an immediately preceding
    /// `ftran_for_pivot` on this same basis.
    pub(crate) use_cached_spike: bool,
}

/// Output and scratch workspace for [`Basis::ftran_for_pivot`].
#[expect(
    clippy::redundant_pub_crate,
    reason = "shared within crate with simplex drivers"
)]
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
        super::solve::ftran_tau_sparse(factor, rhs, out, policy.zero_tol(), scratch)?;
        if self.precision == FactorPrecision::Dd {
            super::dd_refine::refine_ftran(factor, rhs, out, policy.zero_tol(), scratch, control)?;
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
            if self.precision == FactorPrecision::F64 {
                super::solve::ftran_for_pivot_sparse(
                    factor,
                    &spike,
                    out,
                    policy.zero_tol(),
                    (entering, self.factor_gen),
                    scratch,
                )
            } else {
                super::solve::ftran_sparse(factor, &spike, out, policy.zero_tol(), scratch)?;
                super::dd_refine::refine_ftran(
                    factor,
                    &spike,
                    out,
                    policy.zero_tol(),
                    scratch,
                    control,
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
    pub fn set_precision(&mut self, precision: FactorPrecision) {
        self.precision = precision;
        if precision == FactorPrecision::Dd
            && self.factor.as_ref().is_some_and(|f| f.dd_basis.is_none())
        {
            self.clear_factor(RefactorReason::BasisReset);
        }
    }

    /// Applies one basis exchange using an explicit pivot magnitude floor for the eta update.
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
            floor: pivot_floor,
            use_cached_spike,
        } = req;
        if !pivot_floor.is_finite() || pivot_floor.total_cmp(&0.0).is_le() {
            scratch.cached_spike.invalidate();
            return Err(Error::NumericalFailure {
                stage: Stage::Factorization,
            });
        }
        let _ = self.require_factor()?;
        validate_pivot_spec(&self.partition, spec)?;
        let use_cached = use_cached_spike
            && self.precision == FactorPrecision::F64
            && scratch.cached_spike.matches(spec.entering, self.factor_gen);
        let (update_res, spike_nnz) = if use_cached {
            let factor = self.factor.as_mut().ok_or(Error::NumericalFailure {
                stage: Stage::Factorization,
            })?;
            let nnz = scratch.cached_spike.touched().len();
            let res = super::eta::push_update_cached(
                factor,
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
                let factor = self.factor.as_mut().ok_or(Error::NumericalFailure {
                    stage: Stage::Factorization,
                })?;
                super::eta::push_update(
                    factor,
                    spec.leaving,
                    &spike,
                    pivot_floor,
                    policy.zero_tol(),
                    scratch,
                )
            });
            let nnz = spike.touched_count();
            let dd_res = if res.is_ok()
                && let Some(dd_basis) = self.factor.as_mut().and_then(|f| f.dd_basis.as_mut())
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
                let _ = self
                    .partition
                    .swap(spec.leaving, spec.entering, spec.leaving_status)?;
                self.singular_slots.remove(spec.leaving);
                self.factor_gen = self.factor_gen.wrapping_add(1);
                let _ = control.record(
                    CounterFamily::Update,
                    Ops::new(usize_to_u64(spike_nnz.max(1))),
                );
                let outcome =
                    match check_refactor_trigger(self.factor.as_ref(), policy, spec.residual) {
                        Some(reason) => {
                            self.need_refactor = Some(reason);
                            PivotOutcome::NeedsRefactor(reason)
                        }
                        None => PivotOutcome::Applied,
                    };
                Ok(outcome)
            }
            Err(Error::SingularBasis | Error::NumericalFailure { .. }) => {
                self.need_refactor = Some(RefactorReason::SingularUpdate);
                Ok(PivotOutcome::SingularUpdate)
            }
            Err(other) => Err(other),
        }
    }
}

pub(super) fn build_basis_columns(
    lp: &ScaledLp,
    partition: &Partition,
    columns: &mut RawLines<LpRow>,
    buf: &mut Vec<(LpRow, f64)>,
) -> Result<(), Error> {
    let var_count = lp.var_count();
    let dim = lp.row_count();
    columns.reset(dim, dim);
    for (_, &col) in partition.basic_cols().iter() {
        buf.clear();
        match classify_col(var_count, dim, col).ok_or(Error::DimensionMismatch)? {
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

#[derive(Clone, Copy)]
pub(super) struct RepairCtx<'a> {
    pub(super) var_count: usize,
    pub(super) view: WorkingView<'a>,
    pub(super) mode: RepairMode,
}

pub(super) fn repair_singular_slots(
    info: &SingularInfo,
    ctx: RepairCtx<'_>,
    partition: &mut Partition,
    singular_slots: &mut BitSet<Position>,
    repaired_slots: &mut Vec<(Position, Col, Status)>,
) -> Result<(), Error> {
    if info.missing_rows.is_empty() || info.missing_rows.len() != info.singular_cols.len() {
        return Err(Error::SingularBasis);
    }
    for &row in &info.missing_rows {
        if partition.is_basic(logical_col(ctx.var_count, row)?) {
            return Err(Error::SingularBasis);
        }
    }
    for (&slot, &row) in info.singular_cols.iter().zip(&info.missing_rows) {
        let log = logical_col(ctx.var_count, row)?;
        let leaving = partition.basic_col(slot).ok_or(Error::DimensionMismatch)?;
        let status = match ctx.mode {
            RepairMode::EjectToSuperBasic => Status::SuperBasic,
            RepairMode::RestingBound => Status::default_nonbasic(
                ctx.view
                    .col_bounds(leaving)
                    .ok_or(Error::DimensionMismatch)?,
            ),
        };
        let _ = partition.swap(slot, log, status)?;
        let _ = singular_slots.insert(slot);
        repaired_slots.push((slot, leaving, status));
    }
    Ok(())
}

pub(super) fn validate_pivot_spec(partition: &Partition, spec: PivotSpec) -> Result<(), Error> {
    if spec.leaving_status.is_basic() {
        return Err(Error::InvalidModel(
            crate::types::ModelError::ExpectedNonbasicStatus,
        ));
    }
    let entering = partition
        .status(spec.entering)
        .ok_or(Error::DimensionMismatch)?;
    if entering.is_basic() {
        return Err(Error::InvalidModel(
            crate::types::ModelError::ColumnAlreadyBasic,
        ));
    }
    if partition.basic_col(spec.leaving).is_none() {
        return Err(Error::DimensionMismatch);
    }
    Ok(())
}

pub(super) fn check_refactor_trigger(
    factor: Option<&Factorization>,
    policy: &Policy,
    residual: f64,
) -> Option<RefactorReason> {
    let factor = factor?;
    if factor.eta_count() >= u32_to_usize(policy.refactor_max_updates()) {
        return Some(RefactorReason::UpdateLimit);
    }
    let drift_tol = f64_max(1e-7, 100.0 * policy.zero_tol());
    if !residual.is_finite() || residual.abs().total_cmp(&drift_tol).is_gt() {
        return Some(RefactorReason::ResidualDrift);
    }
    if factor.initial_nnz > 0 {
        let ratio = u64_to_f64(usize_to_u64(factor.current_nnz()))
            / u64_to_f64(usize_to_u64(factor.initial_nnz));
        if ratio.total_cmp(&policy.refactor_growth_trigger()).is_gt() {
            return Some(RefactorReason::Growth);
        }
    }
    if factor.initial_max_pivot.total_cmp(&0.0).is_gt()
        && (factor.max_pivot_entry / factor.initial_max_pivot)
            .total_cmp(&policy.growth_limit())
            .is_gt()
    {
        return Some(RefactorReason::Growth);
    }
    None
}
