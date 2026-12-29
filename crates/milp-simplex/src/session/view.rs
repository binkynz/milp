//! Public session outcome, probe checkpoint, and read-only tableau facade types.

use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_exact::dyadic::mul_pow2;

use crate::basis::{BasisSnapshot, SolveScratch, Status};
use crate::cert::{CertValue, FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
use crate::lp::{ScaledLp, SharedLpCore, TrailMark};
use crate::simplex::{EdgeWeightEngine, EngineState, Iterate};
use crate::types::{
    Col, ColumnKind, Error, LpCol, LpRow, Policy, Position, RunControl, StopKind, classify_col,
    structural_col,
};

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
        (Some(va), Some(vb)) => {
            va.len() == vb.len()
                && va
                    .as_slice()
                    .iter()
                    .zip(vb.as_slice())
                    .all(|(xa, xb)| xa.total_cmp(xb).is_eq())
        }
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
    pub(super) iterate: Iterate,
    pub(super) dual_weights: EdgeWeightEngine<Position>,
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
}

impl TableauView<'_> {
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
        let basic_exp = self.primal_scale_exp(basic_col)?;
        let touched: Vec<Col> = out.touched().to_vec();
        for col in touched {
            let val = out.get(col).ok_or(Error::DimensionMismatch)?;
            let col_exp = self.primal_scale_exp(col)?;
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
            .get(structural_col(col))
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

    fn primal_scale_exp(&self, col: Col) -> Result<i32, Error> {
        let model = self.core.model();
        match classify_col(model.var_count(), model.row_count(), col)
            .ok_or(Error::DimensionMismatch)?
        {
            ColumnKind::Structural(lp_col) => self
                .core
                .scaling()
                .col_exp(lp_col)
                .map(i32::from)
                .ok_or(Error::DimensionMismatch),
            ColumnKind::Logical(lp_row) => self
                .core
                .scaling()
                .row_exp(lp_row)
                .map(|e| -i32::from(e))
                .ok_or(Error::DimensionMismatch),
        }
    }
}
