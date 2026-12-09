//! Per-pivot solves for dual steepest-edge pricing.
//!
//! The tau solve is skipped under Devex; the Devex framework check and leaving-row weight refresh and error estimate are wired here; work counted by purpose.
//!
//! # References
//!
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use crate::dual::{
    {basis_fallback as fallback, inverse, iteration, pivot, trust, workspace},
    {pricing, pricing_weight as weight},
};
use crate::engine::{self, tolerance};
use crate::factor::policy;
use crate::{scale, slot, state};

// One pivot's work on the factored basis: the pivot row, the entering column, the columns the
// weight update and the flips need, and the exchange that ends it.
pub(crate) struct Pivoting<'b> {
    inverse: &'b mut inverse::Inverse,
    workspace: &'b mut workspace::Workspace,
    pricing: &'b mut pricing::Pricing,
    fallback: &'b mut fallback::Fallback,
    trust: &'b mut trust::Trust,
    tolerances: tolerance::Pricing,
}

impl<'b> Pivoting<'b> {
    pub(super) fn new(
        inverse: &'b mut inverse::Inverse,
        workspace: &'b mut workspace::Workspace,
        pricing: &'b mut pricing::Pricing,
        fallback: &'b mut fallback::Fallback,
        trust: &'b mut trust::Trust,
        tolerances: tolerance::Pricing,
    ) -> Pivoting<'b> {
        Pivoting {
            inverse,
            workspace,
            pricing,
            fallback,
            trust,
            tolerances,
        }
    }

    // BTRAN for ρ_r, and the leaving row's carried weight measured against ‖ρ_r‖² and refreshed
    // under steepest edge.
    pub(crate) fn btran(
        self,
        position: slot::Position,
    ) -> Result<weight::Refresh, engine::InvariantError> {
        self.workspace.btran_unit(self.inverse, position)?;
        let touched = self.inverse.last_touched();
        self.pricing
            .refresh(position, self.workspace.rho(), touched, self.tolerances)
    }

    // PRICE for the pivot row α_r from the ρ_r of the last BTRAN, against which Devex weights
    // check the leaving row's, leaving `workspace.row()` tidy.
    #[cfg(test)]
    pub(crate) fn price(
        self,
        scaling: &scale::Scaling,
        state: &state::State,
        position: slot::Position,
    ) -> Result<(), engine::InvariantError> {
        self.workspace.price(scaling, state)?;
        if self.pricing.mode() == pricing::Mode::Devex {
            let _ = self.pricing.check(
                position,
                state.partition(),
                self.workspace.row(),
                self.tolerances.devex_reset,
            )?;
        }
        Ok(())
    }

    // PRICE for the pivot row α_r when the caller immediately passes `workspace.row_mut()` to the
    // ratio test. Under steepest edge, leaves dense row-wise output untidy so `choose_mut` can
    // fuse tidying with breakpoint collection.
    pub(crate) fn price_for_ratio(
        self,
        scaling: &scale::Scaling,
        state: &state::State,
        position: slot::Position,
    ) -> Result<(), engine::InvariantError> {
        let before = self.workspace.priced_total();
        let reset_work = if self.pricing.mode() == pricing::Mode::Devex {
            self.workspace.price(scaling, state)?;
            self.pricing.check(
                position,
                state.partition(),
                self.workspace.row(),
                self.tolerances.devex_reset,
            )?
        } else {
            self.workspace.price_for_ratio(scaling, state)?;
            0
        };
        let price_work = self.workspace.priced_total().saturating_sub(before);
        let row_nnz = u64::try_from(self.workspace.row().count()).unwrap_or(u64::MAX);
        self.pricing.record_price(price_work, row_nnz, reset_work);
        Ok(())
    }

    // Weighs every position afresh where a recall left it due, before CHUZR reads the weights,
    // while the factor is current.
    pub(crate) fn renew(self) -> Result<iteration::Work, engine::InvariantError> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(iteration::Work::NONE);
        }
        self.pricing
            .renew(self.inverse, self.workspace, self.tolerances)
    }

    // FTRAN for α_q; returns α_q[r], the pivot as the fresh solve computes it.
    pub(crate) fn column(
        self,
        scaling: &scale::Scaling,
        position: slot::Position,
        entering: slot::Var,
    ) -> Result<f64, engine::InvariantError> {
        self.workspace
            .ftran_entering(self.inverse, scaling, entering)?;
        self.pricing.record_entering(self.inverse.last_touched());

        self.workspace
            .column()
            .value(position)
            .ok_or(engine::InvariantError {
                at: "pivoting::column",
            })
    }

    // τ for the weight update, which Devex weights do without, and the combined column of the
    // flips.
    pub(crate) fn update_columns(
        self,
        scaling: &scale::Scaling,
        state: &state::State,
        flips: &[slot::Var],
    ) -> Result<(), engine::InvariantError> {
        let (tau_work, tau_nnz) = if self.pricing.mode() == pricing::Mode::Dse {
            self.workspace.ftran_tau(self.inverse)?;
            (
                self.inverse.last_touched(),
                u64::try_from(self.workspace.tau().count()).unwrap_or(u64::MAX),
            )
        } else {
            (0, 0)
        };
        self.workspace
            .ftran_flips(self.inverse, scaling, state, flips)?;
        let (flips_work, flips_nnz) = if flips.is_empty() {
            (0, 0)
        } else {
            (
                self.inverse.last_touched(),
                u64::try_from(self.workspace.flip().count()).unwrap_or(u64::MAX),
            )
        };
        self.pricing
            .record_update_columns(tau_work, tau_nnz, flips_work, flips_nnz);
        Ok(())
    }

    // The weights and the factor after `entering` takes `position` from `leaving`, with the dual
    // objective gain the work account weighs.
    pub(crate) fn exchange(
        self,
        position: slot::Position,
        leaving: slot::Var,
        (entering, gain): (slot::Var, f64),
    ) -> Result<Option<policy::Reason>, engine::InvariantError> {
        self.fallback
            .changed(pivot::Change::new(position, entering));
        let alpha = self
            .workspace
            .column()
            .value(position)
            .ok_or(engine::InvariantError {
                at: "pivoting::exchange",
            })?;

        self.pricing.update(
            weight::Update::new(position, alpha),
            self.workspace.column(),
            self.workspace.tau(),
            self.tolerances,
        )?;
        self.pricing.exchanged(leaving, entering)?;
        self.pricing.pivoted(self.workspace.column().count(), gain);
        self.pricing
            .touch(&[self.workspace.column(), self.workspace.flip()])?;
        self.trust.updated();

        self.inverse.update(position)
    }

    pub(crate) fn ftran_column(
        self,
        scaling: &scale::Scaling,
        entering: slot::Var,
    ) -> Result<(), engine::InvariantError> {
        self.workspace
            .ftran_entering(self.inverse, scaling, entering)
    }

    pub(crate) fn ftran_flip(
        self,
        scaling: &scale::Scaling,
        state: &state::State,
        var: slot::Var,
    ) -> Result<(), engine::InvariantError> {
        self.workspace
            .ftran_flips(self.inverse, scaling, state, &[var])
    }

    pub(crate) fn pivot_row(
        self,
        scaling: &scale::Scaling,
        state: &state::State,
        position: slot::Position,
    ) -> Result<(), engine::InvariantError> {
        self.workspace.btran_unit(self.inverse, position)?;
        self.workspace.price_indexed(scaling, state)
    }

    pub(crate) fn primal_exchange(
        self,
        position: slot::Position,
        _leaving: slot::Var,
        entering: slot::Var,
    ) -> Result<Option<policy::Reason>, engine::InvariantError> {
        self.fallback
            .changed(pivot::Change::new(position, entering));
        self.pricing.mark_unweighed();
        self.trust.updated();

        self.inverse.update(position)
    }
}
