//! Public basis policy/outcome types and basis-column extraction helper.

use milp_core::index::BitSet;
use milp_core::util::{f64_max, u32_to_usize, u64_to_f64, usize_to_u64};

use super::Basis;
use super::lu::{Factorization, SingularInfo};
use super::lu_build::RawLines;
use super::partition::{Partition, Status};
use crate::lp::{ScaledLp, WorkingView};
use crate::types::{Col, ColumnKind, Error, LpRow, Policy, Position, classify_col, logical_col};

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
        return Err(Error::InvalidModel("leaving status cannot be basic"));
    }
    let entering = partition
        .status(spec.entering)
        .ok_or(Error::DimensionMismatch)?;
    if entering.is_basic() {
        return Err(Error::InvalidModel("entering column is already basic"));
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
