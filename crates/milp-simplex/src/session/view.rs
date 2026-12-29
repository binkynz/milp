//! Public session outcome, probe checkpoint, and read-only tableau facade types.

use milp_core::clock::{RunControl, StopKind, Work};
use milp_core::coord::{CutId, LpCol, LpRow};
use milp_core::domain::ObjSense;
use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::util::total_eq_slice;
use milp_exact::dyadic::mul_pow2;

use crate::basis::{Basis, BasisSnapshot, SolveScratch, Status};
use crate::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate,
    solve_basis_transpose_exact,
};
use crate::error::Error;
use crate::lp::{Col, ColumnKind, Position, ScaledLp, SharedLpCore, TrailMark, WorkingView};
use crate::policy::{EngineKind, Policy};
use crate::simplex::{EdgeWeightEngine, EngineState, Iterate, SimplexWorkspace};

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
    /// Engine selected by dispatch, if a solve has executed.
    pub engine: Option<EngineKind>,
    /// Simplex/barrier iterations recorded during the solve.
    pub iterations: u64,
    /// Deterministic work units consumed during the solve.
    pub work: Work,
}

/// Fast single-pass dual probe outcome returned by [`super::Session::probe_dual_bound`].
#[derive(Clone, Copy, Debug)]
pub enum ProbeBound {
    /// Uncertified floating-point dual bound oriented in the model's original sense.
    DualBound(f64),
    /// Primal infeasibility detected during probing.
    Infeasible,
    /// Dual infeasibility detected during probing.
    DualInfeasible,
    /// Probe halted cooperatively before finishing.
    Stopped(StopKind),
}

impl PartialEq for ProbeBound {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::DualBound(a), Self::DualBound(b)) => a.total_cmp(b).is_eq(),
            (Self::Infeasible, Self::Infeasible) | (Self::DualInfeasible, Self::DualInfeasible) => {
                true
            }
            (Self::Stopped(a), Self::Stopped(b)) => a == b,
            (
                Self::DualBound(_) | Self::Infeasible | Self::DualInfeasible | Self::Stopped(_),
                _,
            ) => false,
        }
    }
}

/// Reusable scratch buffers avoiding per-probe heap allocations across
/// [`super::Session::probe_dual_bound`] and [`super::Session::probe_dual_exact`].
#[derive(Clone, Debug, Default)]
pub struct ProbeScratch {
    pub(super) saved_basis: Option<Basis>,
    pub(super) saved_iterate: Option<Iterate>,
    pub(super) saved_dual_weights: Option<EdgeWeightEngine<Position>>,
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
    /// Dual infeasibility detected without distinguishing infeasibility from unboundedness.
    DualInfeasible,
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
            Self::Optimal(_) | Self::Infeasible(_) | Self::Unbounded(_)
        )
    }

    /// Optimal exact objective value when `self` is [`Self::Optimal`].
    #[must_use]
    pub const fn objective(&self) -> Option<&CertValue> {
        match self {
            Self::Optimal(cert) => Some(cert.objective()),
            Self::Infeasible(_)
            | Self::Unbounded(_)
            | Self::DualInfeasible
            | Self::Stopped { .. } => None,
        }
    }

    /// Cooperative stop reason when `self` is [`Self::Stopped`].
    #[must_use]
    pub const fn stop_kind(&self) -> Option<StopKind> {
        match self {
            Self::Stopped { kind, .. } => Some(*kind),
            Self::Optimal(_) | Self::Infeasible(_) | Self::Unbounded(_) | Self::DualInfeasible => {
                None
            }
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
            (Self::DualInfeasible, Self::DualInfeasible) => true,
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
                | Self::DualInfeasible
                | Self::Stopped { .. },
                _,
            ) => false,
        }
    }
}

/// Compact cloneable snapshot restored after [`super::Session::probe_dual`] (zero scratch buffers).
#[derive(Clone, Debug)]
pub struct ProbeCheckpoint {
    pub(super) partition: BasisSnapshot,
    pub(super) trail: TrailMark,
}

impl ProbeCheckpoint {
    /// Captured basis partition snapshot.
    #[must_use]
    pub const fn partition(&self) -> &BasisSnapshot {
        &self.partition
    }

    /// Captured bound-overlay backtrack mark.
    #[must_use]
    pub const fn trail(&self) -> TrailMark {
        self.trail
    }
}

/// Read-only view of the active simplex basis, statuses, tableau rows, and unscaled iterates.
#[derive(Clone, Copy, Debug)]
pub struct TableauView<'a> {
    pub(super) core: &'a SharedLpCore,
    pub(super) lp: &'a ScaledLp,
    pub(super) state: &'a EngineState,
    pub(super) policy: &'a Policy,
    pub(super) base_rows: usize,
    pub(super) active_cuts: &'a [Option<CutId>],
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
                .copied()
                .flatten()?;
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

    /// Extracts the unscaled nonbasic tableau row `(B^{-1} A_N)[pos, :]` into `out`,
    /// accounting deterministic work on `control`.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Capacity`], or
    /// [`Error::LimitReached`].
    pub fn extract_tableau_row(
        &self,
        pos: Position,
        out: &mut Scattered<Col, f64>,
        ws: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.state
            .basis
            .extract_tableau_row(self.lp, pos, self.policy, out, ws, control)?;

        if self.core.scaling().limit() == 0 {
            return Ok(());
        }
        let basic_col = self
            .state
            .basis
            .partition()
            .basic_col(pos)
            .ok_or(Error::DimensionMismatch)?;
        let basic_exp = self.core.scaling().primal_scale_exp(basic_col)?;
        let touched: Vec<Col> = out.touched().to_vec();
        for col in touched {
            let val = out.get(col).ok_or(Error::DimensionMismatch)?;
            let col_exp = self.core.scaling().primal_scale_exp(col)?;
            out.set(col, mul_pow2(val, basic_exp - col_exp))?;
        }
        Ok(())
    }

    /// Unscaled primal value of structural variable `col`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `col` is out of range.
    pub fn unscaled_primal(&self, col: LpCol) -> Result<f64, Error> {
        let scaled = self
            .state
            .iterate
            .primal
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
            .dual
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
    /// Convention matches `extract_tableau_row`: structural column `j` has `y^T A[:, j]`,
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
        let mut rhs = vec![CertValue::from_i64(0); dim];
        *rhs.get_mut(pos.index()).ok_or(Error::DimensionMismatch)? = CertValue::from_i64(1);
        let view = WorkingView::from_model(model);
        let y = solve_basis_transpose_exact(
            view,
            self.state.basis.partition().basic_cols().as_slice(),
            &rhs,
            control,
        )?;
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
                        let yv = y.get(lp_row.index()).ok_or(Error::DimensionMismatch)?;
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
                    let yv = y.get(lp_row.index()).ok_or(Error::DimensionMismatch)?;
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
    sense: ObjSense,
    cost_exp: i8,
) -> f64 {
    let mut obj = 0.0_f64;
    for (col, &x) in state.iterate.primal.iter() {
        if let Some(c) = lp.min_cost(col) {
            obj += c * x;
        }
    }
    let unscaled = mul_pow2(obj, -i32::from(cost_exp));
    match sense {
        ObjSense::Minimize => unscaled,
        ObjSense::Maximize => -unscaled,
    }
}
