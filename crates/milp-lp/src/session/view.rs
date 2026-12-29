//! Public session outcome, probe scratch, stats, and read-only tableau facade types.

use milp_core::clock::{RunControl, StopKind, Work};
use milp_core::coord::{CutId, LpCol, LpRow};
use milp_core::domain::ObjSense;
use milp_core::index::IndexVec;
use milp_core::units::FiniteF64;
use milp_core::util::{canonical_zero, i64_to_f64};
use milp_exact::dyadic::mul_pow2;

use crate::basis::Status;
use crate::cert::{BasisMatrix, CertValue};
use crate::engine::{ExecutedEngine, WarmSnapshot};
use crate::error::{Error, Stage};
use crate::lp::{Col, ColumnKind, Position, ScaledLp, SharedLpCore, WorkingView};
use crate::simplex::{EngineState, SimplexWorkspace};

/// Provenance of an active LP constraint row inside [`TableauView`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LpRowSource {
    /// Row from the immutable base model.
    Base(LpRow),
    /// Dynamically appended cut row identified by its monotonic [`CutId`].
    Cut(CutId),
}

/// Deterministic summary statistics from the most recent [`super::Session::solve`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LpStats {
    /// Concrete engine that produced the outcome, if a solve has executed.
    pub engine: Option<ExecutedEngine>,
    /// Simplex/barrier iterations recorded during the solve.
    pub iterations: u64,
    /// Deterministic work units consumed during the solve.
    pub work: Work,
}

/// Fast single-pass dual probe outcome returned by [`super::Session::probe_dual_bound`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeBound {
    /// Uncertified finite floating-point dual bound oriented in the model's original sense
    /// (including objective offset).
    DualBound(FiniteF64),
    /// Primal infeasibility detected during probing.
    Infeasible,
    /// Dual infeasibility detected during probing.
    DualInfeasible,
    /// Probe halted cooperatively before finishing.
    Stopped(StopKind),
}

/// Reusable scratch buffers avoiding per-probe heap allocations across
/// [`super::Session::probe_dual_bound`] and [`super::Session::probe_dual_exact`].
#[derive(Clone, Debug, Default)]
pub struct ProbeScratch {
    pub(super) saved: Option<WarmSnapshot>,
    pub(super) ws: SimplexWorkspace,
}

impl ProbeScratch {
    /// Creates an empty reusable probe scratch handle.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Read-only view of the active simplex basis, statuses, exact tableau rows, and unscaled iterates.
#[derive(Clone, Copy, Debug)]
pub struct TableauView<'a> {
    pub(super) core: &'a SharedLpCore,
    pub(super) state: &'a EngineState,
    pub(super) base_rows: usize,
    pub(super) active_cuts: &'a [CutId],
}

impl TableauView<'_> {
    /// Provenance of active constraint row `row` (base model row vs dynamic cut).
    #[must_use]
    pub fn row_source(&self, row: LpRow) -> Option<LpRowSource> {
        if row.index() < self.base_rows {
            Some(LpRowSource::Base(row))
        } else {
            let cut = self
                .active_cuts
                .get(row.index().saturating_sub(self.base_rows))
                .copied()?;
            Some(LpRowSource::Cut(cut))
        }
    }

    /// Mapping from basis row positions to basic extended columns.
    #[must_use]
    pub const fn basis_header(&self) -> &IndexVec<Position, Col> {
        self.state.basis.partition().basic_cols()
    }

    /// Partition status of extended column `col`.
    #[must_use]
    pub fn status(&self, col: Col) -> Option<Status> {
        self.state.basis.partition().status(col)
    }

    /// Unscaled primal value of structural variable `col`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `col` is out of range.
    pub fn unscaled_primal(&self, col: LpCol) -> Result<f64, Error> {
        let scaled = self
            .state
            .iterate
            .primal()
            .get(Col::structural(col))
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        self.core
            .scaling()
            .unscale_primal(col, scaled)
            .ok_or(Error::DimensionMismatch)
    }

    /// Unscaled minimization-oriented dual multiplier of constraint row `row`
    /// (negated relative to [`milp_core::domain::ObjSense::Maximize`] objective).
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `row` is out of range.
    pub fn unscaled_dual(&self, row: LpRow) -> Result<f64, Error> {
        let scaled = self
            .state
            .iterate
            .dual()
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        self.core
            .scaling()
            .unscale_dual(row, scaled)
            .ok_or(Error::DimensionMismatch)
    }

    /// Computes the exact nonbasic tableau row `(B^{-1} A_N)[pos, :]` over [`CertValue`]
    /// (escalating to `Rational` under `feature = "bigint"`).
    ///
    /// Convention matches `Session::extract_tableau_row`: structural column `j` has `y^T A[:, j]`,
    /// logical column `r` has `-y[r]`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::SingularBasis`], [`Error::ExactOverflow`], or
    /// [`Error::LimitReached`].
    pub fn extract_exact_tableau_row(
        &self,
        pos: Position,
        control: &mut RunControl<'_>,
    ) -> Result<Vec<(Col, CertValue)>, Error> {
        let model = self.core.model();
        let dim = model.row_count();
        let var_count = model.var_count();
        if pos.index() >= dim {
            return Err(Error::DimensionMismatch);
        }
        let mut rhs = IndexVec::try_constant(dim, CertValue::from_i64(0))?;
        *rhs.get_mut(pos).ok_or(Error::DimensionMismatch)? = CertValue::from_i64(1);
        let view = WorkingView::from_model(model);
        let y = BasisMatrix::extract(view, self.state.basis.partition().basic_cols().as_slice())?
            .solve_transpose(&rhs, control)?;
        let mut row_entries = Vec::new();
        for (col, &status) in self.state.basis.partition().col_status().iter() {
            if status.is_basic() {
                continue;
            }
            let val = match col
                .classify(var_count, dim)
                .ok_or(Error::DimensionMismatch)?
            {
                ColumnKind::Structural(lp_col) => {
                    let (rows, coeffs) =
                        view.col_entries(lp_col).ok_or(Error::DimensionMismatch)?;
                    let mut acc = CertValue::from_i64(0);
                    for (&lp_row, &coeff) in rows.iter().zip(coeffs) {
                        if coeff.is_zero() {
                            continue;
                        }
                        let yv = y.get(lp_row).ok_or(Error::DimensionMismatch)?;
                        if yv.is_zero() {
                            continue;
                        }
                        let term = yv
                            .checked_mul(&CertValue::from_i64(coeff.get()))
                            .ok_or(Error::ExactOverflow)?;
                        acc = acc.checked_add(&term).ok_or(Error::ExactOverflow)?;
                    }
                    acc
                }
                ColumnKind::Logical(lp_row) => {
                    let yv = y.get(lp_row).ok_or(Error::DimensionMismatch)?;
                    yv.checked_neg().ok_or(Error::ExactOverflow)?
                }
            };
            if !val.is_zero() {
                row_entries.push((col, val));
            }
        }
        Ok(row_entries)
    }
}

impl ProbeBound {
    pub(super) fn from_solved(
        lp: &ScaledLp,
        state: &EngineState,
        view: WorkingView<'_>,
        cost_exp: i8,
    ) -> Result<Self, Error> {
        let mut obj = 0.0_f64;
        for (col, &x) in state.iterate.primal().iter() {
            if let Some(c) = lp.min_cost(col) {
                obj += c * x;
            }
        }
        let unscaled =
            mul_pow2(obj, -i32::from(cost_exp)) + i64_to_f64(view.min_obj_offset().get());
        let oriented = match view.sense() {
            ObjSense::Minimize => unscaled,
            ObjSense::Maximize => -unscaled,
        };
        let bound =
            FiniteF64::new(canonical_zero(oriented)).map_err(|_| Error::NumericalFailure {
                stage: Stage::Solve,
            })?;
        Ok(Self::DualBound(bound))
    }
}
