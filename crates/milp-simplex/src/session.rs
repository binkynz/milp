//! Incremental warm-start LP session over a strictly immutable [`Model`] and sparse
//! bound overlay.
//!
//! [`Session`] never presolves silently and never mutates [`Model`]. Every bound update
//! lives solely inside the internal bound overlay with opaque session-checked
//! [`BoundChange`] handles, and scaling is computed once at session construction.

use milp_core::domain::{BoundSide, Endpoint};
use milp_core::exec::Execution;

use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
use crate::counter::RunControl;
use crate::engine::bound::{BoundChange, BoundOverlay, ScaledLp, Target, WorkingView};
use crate::engine::scale::Scaling;
use crate::engine::state::{Basis, EngineState, Iterate, ScaledCosts, SimplexWorkspace};
use crate::error::Error;
use crate::model::Model;
use crate::outcome::LpOutcome;
use crate::policy::SimplexPolicy;
use crate::slot::{LpCol, LpRow};
use crate::solve::{self, EngineCheckpoint};

/// Incremental single-owner LP solving session supporting warm-started bound updates (`8` fields).
#[derive(Clone, Debug)]
pub struct Session {
    model: Model,
    overlay: BoundOverlay,
    scaling: Scaling,
    lp: ScaledLp,
    policy: SimplexPolicy,
    basis: Basis,
    iterate: Iterate,
    costs: ScaledCosts,
}

impl Session {
    /// Creates a new incremental session from immutable `model` and validated `policy`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if scaling or initial basis allocation fails.
    pub fn new(model: Model, policy: SimplexPolicy) -> Result<Session, Error> {
        let overlay = BoundOverlay::new();
        let view = WorkingView::from_bounds(&model, &overlay);
        let scaling = Scaling::compute(&view, policy.scaling());
        let lp = ScaledLp::from_view(view, &scaling, policy.numerics())?;
        let costs = ScaledCosts::from_model(&model, &scaling)?;
        let basis = Basis::new_logical(view, policy.numerics())?;
        let iterate = Iterate::initialize(view, &scaling, basis.partition(), &costs)?;
        Ok(Session {
            model,
            overlay,
            scaling,
            lp,
            policy,
            basis,
            iterate,
            costs,
        })
    }

    /// Solves the current active bound view using the warm-start basis and iterate.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on numerical failure, dimension mismatch, or internal invariants.
    pub fn solve(
        &mut self,
        exec: &Execution,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        let view = WorkingView::from_bounds(&self.model, &self.overlay);
        let mut workspace = SimplexWorkspace::for_model(&self.model)?;
        let mut cp = EngineCheckpoint {
            state: EngineState {
                basis: std::mem::replace(
                    &mut self.basis,
                    Basis::new_logical(view, self.policy.numerics())?,
                ),
                iterate: std::mem::replace(
                    &mut self.iterate,
                    Iterate {
                        primal: milp_core::index::IndexVec::new(),
                        dual: milp_core::index::IndexVec::new(),
                        reduced_costs: milp_core::index::IndexVec::new(),
                    },
                ),
            },
            costs: std::mem::replace(
                &mut self.costs,
                ScaledCosts::from_model(&self.model, &self.scaling)?,
            ),
        };
        let result = solve::solve_session_view(
            solve::WarmContext {
                view,
                scaling: &self.scaling,
                lp: &self.lp,
                policy: &self.policy,
            },
            exec,
            &mut cp,
            &mut workspace,
            control,
        );
        self.basis = cp.state.basis;
        self.iterate = cp.state.iterate;
        self.costs = cp.costs;
        result
    }

    /// Tightens one endpoint of structural column `col`, returning an opaque [`BoundChange`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if `col` is invalid, the endpoint is unsupported, or the domain empties.
    pub fn tighten_col(
        &mut self,
        col: LpCol,
        side: BoundSide,
        bound: Endpoint<i64>,
    ) -> Result<Option<BoundChange>, Error> {
        let change = self.overlay.tighten_col(&self.model, col, side, bound)?;
        if change.is_some() {
            let interval = self
                .overlay
                .col_bounds(&self.model, col)
                .ok_or(Error::DimensionMismatch)?;
            self.lp
                .update_col_bound(col, interval, &self.scaling, self.policy.numerics())?;
        }
        Ok(change)
    }

    /// Tightens one endpoint of constraint row `row`, returning an opaque [`BoundChange`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if `row` is invalid, the endpoint is unsupported, or the domain empties.
    pub fn tighten_row(
        &mut self,
        row: LpRow,
        side: BoundSide,
        bound: Endpoint<i64>,
    ) -> Result<Option<BoundChange>, Error> {
        let change = self.overlay.tighten_row(&self.model, row, side, bound)?;
        if change.is_some() {
            let interval = self
                .overlay
                .row_bounds(&self.model, row)
                .ok_or(Error::DimensionMismatch)?;
            self.lp
                .update_row_bound(row, interval, &self.scaling, self.policy.numerics())?;
        }
        Ok(change)
    }

    /// Restores a previously applied [`BoundChange`] after validating session ownership
    /// and endpoint order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBound`] or [`Error::DimensionMismatch`] on foreign or
    /// out-of-order restores.
    pub fn restore(&mut self, change: &BoundChange) -> Result<(), Error> {
        self.overlay.restore(&self.model, change)?;
        match change.target() {
            Target::Col(col) => {
                let interval = self
                    .overlay
                    .col_bounds(&self.model, col)
                    .ok_or(Error::DimensionMismatch)?;
                self.lp
                    .update_col_bound(col, interval, &self.scaling, self.policy.numerics())
            }
            Target::Row(row) => {
                let interval = self
                    .overlay
                    .row_bounds(&self.model, row)
                    .ok_or(Error::DimensionMismatch)?;
                self.lp
                    .update_row_bound(row, interval, &self.scaling, self.policy.numerics())
            }
        }
    }

    /// Re-verifies an [`OptimalityCertificate`] against the session's active bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] or [`Error::DimensionMismatch`] if invalid.
    pub fn reverify_optimal(&self, cert: &OptimalityCertificate) -> Result<(), Error> {
        let view = WorkingView::from_bounds(&self.model, &self.overlay);
        cert.reverify_view(view)
    }

    /// Re-verifies a [`FarkasCertificate`] against the session's active bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] if invalid.
    pub fn reverify_infeasible(&self, cert: &FarkasCertificate) -> Result<(), Error> {
        let view = WorkingView::from_bounds(&self.model, &self.overlay);
        cert.reverify_view(view)
    }

    /// Re-verifies an [`UnboundedRayCertificate`] against the session's active bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] if invalid.
    pub fn reverify_unbounded(&self, cert: &UnboundedRayCertificate) -> Result<(), Error> {
        let view = WorkingView::from_bounds(&self.model, &self.overlay);
        cert.reverify_view(view)
    }

    /// Borrows the immutable underlying [`Model`].
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// Borrows the configured [`SimplexPolicy`].
    #[must_use]
    pub const fn policy(&self) -> &SimplexPolicy {
        &self.policy
    }

    /// Returns `true` when the session currently holds a cached basis factorization.
    #[must_use]
    pub const fn has_factor(&self) -> bool {
        self.basis.has_factor()
    }
}

#[cfg(test)]
mod tests;
