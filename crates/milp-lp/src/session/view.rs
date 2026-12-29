//! Public session outcome, probe scratch, executed-engine tag, and read-only tableau facade types.

use milp_core::clock::{RunControl, StopKind, Work};
use milp_core::coord::{CutId, LpCol, LpRow};
use milp_core::domain::ObjSense;
use milp_core::index::IndexVec;
use milp_core::units::FiniteF64;
use milp_core::util::{canonical_zero, i64_to_f64, total_eq_slice};
use milp_exact::dyadic::mul_pow2;

use super::warm::WarmSnapshot;
use crate::basis::Status;
use crate::cert::{
    BasisMatrix, CertValue, DualFarkasCertificate, FarkasCertificate, OptimalityCertificate,
    UnboundedRayCertificate,
};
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

/// Concrete algorithmic engine that produced the most recent [`super::Session::solve`] outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutedEngine {
    /// Primal revised simplex method.
    Primal,
    /// Dual revised simplex method.
    Dual,
    /// Interior-point barrier method.
    Barrier,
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

/// Terminal or cooperatively stopped outcome returned by [`super::Session::solve`] and [`super::solve`].
#[derive(Clone, Debug)]
pub enum LpOutcome {
    /// Exact certified optimal solution.
    Optimal(OptimalityCertificate),
    /// Exact certified Farkas proof of primal infeasibility.
    Infeasible(FarkasCertificate),
    /// Exact certified proof of primal unboundedness.
    Unbounded(UnboundedRayCertificate),
    /// Exact certified improving recession ray proving dual infeasibility without requiring a
    /// feasible base point.
    DualInfeasible(DualFarkasCertificate),
    /// Execution halted cooperatively before reaching a terminal proof.
    Stopped {
        /// Reason execution stopped.
        kind: StopKind,
        /// Exact verified dual bound when an unperturbed dual-feasible iterate exists.
        dual_bound: Option<CertValue>,
        /// Unscaled primal values when all structural entries are finite.
        primal: Option<IndexVec<LpCol, f64>>,
    },
}

impl LpOutcome {
    /// Constructs a validated [`Self::Stopped`] outcome, dropping `primal` if any entry is
    /// non-finite so callers enforce primal finiteness in one place.
    #[must_use]
    pub fn stopped(
        kind: StopKind,
        dual_bound: Option<CertValue>,
        primal: Option<IndexVec<LpCol, f64>>,
    ) -> Self {
        let primal = primal.filter(|vec| vec.as_slice().iter().all(|v| v.is_finite()));
        Self::Stopped {
            kind,
            dual_bound,
            primal,
        }
    }

    /// Returns `true` when `self` carries an exact terminal proof certificate.
    #[must_use]
    pub const fn is_certified_terminal(&self) -> bool {
        matches!(
            self,
            Self::Optimal(_) | Self::Infeasible(_) | Self::Unbounded(_) | Self::DualInfeasible(_)
        )
    }

    /// Optimal exact objective value when `self` is [`Self::Optimal`].
    #[must_use]
    pub const fn objective(&self) -> Option<&CertValue> {
        match self {
            Self::Optimal(cert) => Some(cert.objective()),
            Self::Infeasible(_)
            | Self::Unbounded(_)
            | Self::DualInfeasible(_)
            | Self::Stopped { .. } => None,
        }
    }

    /// Cooperative stop reason when `self` is [`Self::Stopped`].
    #[must_use]
    pub const fn stop_kind(&self) -> Option<StopKind> {
        match self {
            Self::Stopped { kind, .. } => Some(*kind),
            Self::Optimal(_)
            | Self::Infeasible(_)
            | Self::Unbounded(_)
            | Self::DualInfeasible(_) => None,
        }
    }
}

fn eq_opt_primal(a: Option<&IndexVec<LpCol, f64>>, b: Option<&IndexVec<LpCol, f64>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(va), Some(vb)) => total_eq_slice(va.as_slice(), vb.as_slice()),
        (Some(_), None) | (None, Some(_)) => false,
    }
}

impl PartialEq for LpOutcome {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Optimal(a), Self::Optimal(b)) => a == b,
            (Self::Infeasible(a), Self::Infeasible(b)) => a == b,
            (Self::Unbounded(a), Self::Unbounded(b)) => a == b,
            (Self::DualInfeasible(a), Self::DualInfeasible(b)) => a == b,
            (
                Self::Stopped {
                    kind: ka,
                    dual_bound: da,
                    primal: pa,
                },
                Self::Stopped {
                    kind: kb,
                    dual_bound: db,
                    primal: pb,
                },
            ) => ka == kb && da == db && eq_opt_primal(pa.as_ref(), pb.as_ref()),
            (
                Self::Optimal(_)
                | Self::Infeasible(_)
                | Self::Unbounded(_)
                | Self::DualInfeasible(_)
                | Self::Stopped { .. },
                _,
            ) => false,
        }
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

pub(super) fn sense_oriented_dual_bound(
    lp: &ScaledLp,
    state: &EngineState,
    view: WorkingView<'_>,
    cost_exp: i8,
) -> Result<FiniteF64, Error> {
    let mut obj = 0.0_f64;
    for (col, &x) in state.iterate.primal().iter() {
        if let Some(c) = lp.min_cost(col) {
            obj += c * x;
        }
    }
    let unscaled = mul_pow2(obj, -i32::from(cost_exp)) + i64_to_f64(view.min_obj_offset().get());
    let oriented = match view.sense() {
        ObjSense::Minimize => unscaled,
        ObjSense::Maximize => -unscaled,
    };
    FiniteF64::new(canonical_zero(oriented)).map_err(|_| Error::NumericalFailure {
        stage: Stage::Solve,
    })
}
