//! Adaptive scattered workspace for FTRAN, BTRAN, and dual/primal PRICE operations.
//!
//! Allocates scattered pivot vectors once per session (`rho`, `row`, `column`, `tau`, `unit`,
//! `flip`, `rhs`) and switches between sparse row-wise accumulation and nonbasic column-wise
//! accumulation via an operation-cost model (`W_row <= W_col`), preserving sparse indexing after
//! cancellation and canonical summation order so both paths produce identical IEEE 754 bits.
//!
//! # References
//!
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.
//! - Qi Huangfu, J. A. Julian Hall (2018). Parallelizing the dual revised simplex method. Mathematical Programming Computation 10(1):119-142.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use milp_core::index::Key as _;

use crate::basis::{inverse, price};
use crate::sparse::scattered;
use crate::state::{self, partition};
use crate::{factor, scale, session, slot};

/// The scattered vectors one iteration solves into, allocated once per session.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Workspace {
    pub(super) tableau: TableauVectors,
    basis: BasisVectors,
    pub(super) rho_bits: Vec<u64>,
    // Room for every variable, past the end of which PRICE writes those it may list.
    pub(super) listed: Vec<slot::Var>,
    pub(super) priced: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct TableauVectors {
    pub(super) rho: scattered::Scattered<slot::Row>,
    pub(super) row: scattered::Scattered<slot::Var>,
    column: scattered::Scattered<slot::Position>,
    tau: scattered::Scattered<slot::Position>,
    pse_tau: scattered::Scattered<slot::Row>,
}

#[derive(Clone, Debug, PartialEq)]
struct BasisVectors {
    unit: scattered::Scattered<slot::Position>,
    flip: scattered::Scattered<slot::Position>,
    rhs: scattered::Scattered<slot::Row>,
}

impl Workspace {
    pub(crate) fn new(scaling: &scale::Scaling) -> Workspace {
        let rows = scaling.rows();

        Workspace {
            tableau: TableauVectors {
                rho: scattered::Scattered::new(rows),
                row: scattered::Scattered::new(scaling.structurals().saturating_add(rows)),
                column: scattered::Scattered::new(rows),
                tau: scattered::Scattered::new(rows),
                pse_tau: scattered::Scattered::new(rows),
            },
            basis: BasisVectors {
                unit: scattered::Scattered::new(rows),
                flip: scattered::Scattered::new(rows),
                rhs: scattered::Scattered::new(rows),
            },
            rho_bits: Vec::new(),
            listed: Vec::new(),
            priced: 0,
        }
    }

    pub(crate) fn empty() -> Workspace {
        Workspace {
            tableau: TableauVectors {
                rho: scattered::Scattered::new(0),
                row: scattered::Scattered::new(0),
                column: scattered::Scattered::new(0),
                tau: scattered::Scattered::new(0),
                pse_tau: scattered::Scattered::new(0),
            },
            basis: BasisVectors {
                unit: scattered::Scattered::new(0),
                flip: scattered::Scattered::new(0),
                rhs: scattered::Scattered::new(0),
            },
            rho_bits: Vec::new(),
            listed: Vec::new(),
            priced: 0,
        }
    }

    pub(crate) fn tableau_for(scaling: &scale::Scaling) -> Workspace {
        let mut ws = Workspace::empty();
        ws.prepare_tableau(scaling);
        ws
    }

    pub(crate) fn prepare_tableau(&mut self, scaling: &scale::Scaling) {
        let rows = scaling.rows();
        let vars = scaling.structurals().saturating_add(rows);
        self.tableau.rho.resize(rows);
        self.tableau.row.resize(vars);
        self.basis.unit.resize(rows);
        self.priced = 0;
    }

    /// ρ_r = B⁻ᵀe_r.
    pub(crate) fn rho(&self) -> &scattered::Scattered<slot::Row> {
        &self.tableau.rho
    }

    /// α_r = ρ_rᵀ[A −I].
    pub(crate) fn row(&self) -> &scattered::Scattered<slot::Var> {
        &self.tableau.row
    }

    pub(crate) fn row_mut(&mut self) -> &mut scattered::Scattered<slot::Var> {
        &mut self.tableau.row
    }

    /// α_q = B⁻¹a_q.
    pub(crate) fn column(&self) -> &scattered::Scattered<slot::Position> {
        &self.tableau.column
    }

    /// τ = B⁻¹ρ_r.
    pub(crate) fn tau(&self) -> &scattered::Scattered<slot::Position> {
        &self.tableau.tau
    }

    /// B⁻¹ Σ a_j Δx_j over the flipped nonbasics.
    pub(crate) fn flip(&self) -> &scattered::Scattered<slot::Position> {
        &self.basis.flip
    }

    pub(crate) fn btran_unit(
        &mut self,
        inverse: &mut inverse::Inverse,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.basis.unit.clear();
        self.basis
            .unit
            .add(position, 1.0, scattered::Mode::Sparse)?;
        inverse.btran(
            &self.basis.unit,
            &mut self.tableau.rho,
            factor::route::Purpose::Unit,
        )
    }

    /// Solves `B^T rho = rhs` using an arbitrary sparse RHS vector (used by Phase I `w_B` and restarts).
    pub(crate) fn btran_rhs(
        &mut self,
        inverse: &mut inverse::Inverse,
        rhs: &scattered::Scattered<slot::Position>,
        purpose: factor::route::Purpose,
    ) -> Result<(), session::InvariantError> {
        inverse.btran(rhs, &mut self.tableau.rho, purpose)
    }

    /// Solves `B^T tau_p = alpha` for exact primal steepest-edge weight updates (`workspace.column()`).
    pub(crate) fn btran_tau_for_pse(
        &mut self,
        inverse: &mut inverse::Inverse,
    ) -> Result<(), session::InvariantError> {
        inverse.btran(
            &self.tableau.column,
            &mut self.tableau.pse_tau,
            factor::route::Purpose::Edge,
        )?;
        self.tableau.pse_tau.tidy();
        Ok(())
    }

    /// The same solve under its own running density, for reads that must not steer the pivots'.
    pub(crate) fn btran_tableau(
        &mut self,
        inverse: &mut inverse::Inverse,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.basis.unit.clear();
        self.basis
            .unit
            .add(position, 1.0, scattered::Mode::Sparse)?;
        inverse.btran(
            &self.basis.unit,
            &mut self.tableau.rho,
            factor::route::Purpose::Tableau,
        )
    }

    /// Prices `alpha_r = rho_r^T [A -I]` for `scope` with its sparse index materialized, for callers
    /// iterating `row().entries()`.
    pub(crate) fn price_indexed(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.price_indexed_scoped(scaling, state, partition::scope::ColumnScope::All)
    }

    /// Restricted variant of [`Workspace::price_indexed`] confining priced entries to `scope`.
    pub(crate) fn price_indexed_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        self.price_inner(scaling, state, price::PriceFinish::TidyExact, scope)
    }

    /// Prices `u_N = A_N^T tau_p` into `self.row()` while keeping `self.rho()` untouched, confining
    /// `u_N` to `scope`.
    pub(crate) fn price_tau_for_pse_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        std::mem::swap(&mut self.tableau.rho, &mut self.tableau.pse_tau);
        let finish = if scope.is_restricted() {
            price::PriceFinish::TidyExact
        } else {
            price::PriceFinish::TidyDense
        };
        let result = self.price_inner(scaling, state, finish, scope);
        std::mem::swap(&mut self.tableau.rho, &mut self.tableau.pse_tau);
        result
    }

    /// α_rj for the nonbasic j, the only entries the ratio test and the dual step read. A sparse ρ_r
    /// is priced through its rows, the long ones through their nonbasic entries alone; a dense one
    /// whose rows hold more entries than the whole matrix through the nonbasic columns instead.
    /// Both add each entry's terms in row order, so they give the same bits. A logical's column is
    /// −e_i, so it picks up −ρ_i.
    pub(crate) fn price(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.price_inner(
            scaling,
            state,
            price::PriceFinish::TidyDense,
            partition::scope::ColumnScope::All,
        )
    }

    /// Same priced row leaving dense row-wise output untidy so the ratio test can fuse tidying with
    /// breakpoint collection in a single pass.
    pub(crate) fn price_for_ratio(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.price_inner(
            scaling,
            state,
            price::PriceFinish::DeferDenseTidy,
            partition::scope::ColumnScope::All,
        )
    }

    pub(crate) fn take_priced(&mut self) -> u64 {
        std::mem::take(&mut self.priced)
    }

    pub(crate) fn priced_total(&self) -> u64 {
        self.priced
    }

    /// Keeps the partially transformed spike for the factor update that follows the pivot.
    pub(crate) fn ftran_entering(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        entering: slot::Var,
    ) -> Result<(), session::InvariantError> {
        let entering = if let Some(row) = scaling.logical(entering) {
            factor::EnteringColumn::Logical(row)
        } else {
            let column = u32::try_from(entering.slot()).map_err(|_| session::InvariantError {
                at: &"scale::entries",
            })?;
            let (rows, values) =
                scaling
                    .by_column()
                    .line_slices(column)
                    .ok_or(session::InvariantError {
                        at: &"scale::entries",
                    })?;
            factor::EnteringColumn::Structural(rows, values)
        };
        inverse.ftran_entering(entering, &mut self.tableau.column)
    }

    pub(crate) fn ftran_tau(
        &mut self,
        inverse: &mut inverse::Inverse,
    ) -> Result<(), session::InvariantError> {
        inverse.ftran(
            &self.tableau.rho,
            &mut self.tableau.tau,
            factor::route::Purpose::Edge,
        )
    }

    /// B⁻¹ Σ a_j Δx_j over the net-moved nonbasics the state recorded since x_B was last in line,
    /// into the flips' column.
    pub(crate) fn ftran_moved(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.basis.rhs.clear();
        for (var, delta) in state.moved().nonbasics() {
            if delta != 0.0 {
                scaling.add_column(var, delta, &mut self.basis.rhs)?;
            }
        }
        self.basis.rhs.tidy();

        self.basis.flip.clear();
        if self.basis.rhs.count() == 0 {
            return Ok(());
        }
        inverse.ftran(
            &self.basis.rhs,
            &mut self.basis.flip,
            factor::route::Purpose::Moved,
        )
    }

    /// One solve for every flip, taken before the flips change any status.
    pub(crate) fn ftran_flips(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        flips: &[slot::Var],
    ) -> Result<(), session::InvariantError> {
        self.basis.rhs.clear();
        for &var in flips {
            scaling.add_column(var, state.flip_delta(var)?, &mut self.basis.rhs)?;
        }
        self.basis.rhs.tidy();

        self.basis.flip.clear();
        if self.basis.rhs.count() == 0 {
            return Ok(());
        }
        inverse.ftran(
            &self.basis.rhs,
            &mut self.basis.flip,
            factor::route::Purpose::Moved,
        )
    }
}
