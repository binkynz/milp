//! Dual steepest-edge row choice (CHUZR).
//!
//! Every weight write goes through one owner so heap keys stay fresh; deterministic total order on
//! ties; DSE/Devex pricing mode and CHUZR linear-scan/heap selection are steered by
//! [`crate::engine::crossover::Crossover`] controllers, transitioning pricing mode solely at
//! refactorisation boundaries.
//!
//! # References
//!
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear
//!   programming. Mathematical Programming 57(1-3):341-374.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable
//!   implementation. Dissertation, Universität Paderborn.

use std::ops::Range;

use crate::counter::diagnostics as counter_diag;
use crate::dual::{
    inverse, iteration, pivot, pricing_account as account, pricing_regime,
    pricing_selection as selection, pricing_weight as weight, workspace,
};
use crate::engine::{self, basis, settings, tolerance};
use crate::slot;
use crate::sparse::scattered;
use crate::state::{
    self, {domain, partition},
};

/// Snapshot of the pricing-mode and CHUZR regime crossover controllers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CrossoverSnapshot {
    account: account::Snapshot,
    chuzr: pricing_regime::Snapshot,
}

// CHUZR: the dual steepest-edge or Devex weights per basis position, the choice among the rows
// it may choose from, and, under the work account, the account that switches between the two
// kinds of weight. The choice may rank rows by their weights, so every weight is written here,
// where the rows a write changes are marked to be keyed again.
#[derive(Debug, PartialEq)]
pub(crate) struct Pricing {
    weights: weight::Weights,
    selection: selection::Selection,
    devex: settings::Devex,
    account: account::Account,
}

impl Pricing {
    pub(crate) fn new(
        shape: (u32, u32),
        (devex, chuzr): (settings::Devex, settings::Chuzr),
        wide_aspect_ratio: u32,
    ) -> Pricing {
        let mode = match devex {
            settings::Devex::Always => Mode::Devex,
            settings::Devex::Off | settings::Devex::Account | settings::Devex::Rows => Mode::Dse,
        };
        Pricing {
            weights: weight::Weights::new(shape, mode),
            selection: selection::Selection::new(shape.0, chuzr),
            devex,
            account: account::Account::for_shape(devex, shape, wide_aspect_ratio),
        }
    }

    pub(crate) fn mode(&self) -> Mode {
        self.weights.mode()
    }

    pub(crate) fn crossover_snapshot(&self) -> CrossoverSnapshot {
        CrossoverSnapshot {
            account: self.account.snapshot(),
            chuzr: self.selection.regime_snapshot(),
        }
    }

    pub(crate) fn restore_crossover(&mut self, snapshot: &CrossoverSnapshot) {
        self.account.restore(&snapshot.account);
        self.selection.restore_regime(&snapshot.chuzr);
        if matches!(self.devex, settings::Devex::Account | settings::Devex::Rows)
            && !self.account.is_barred()
        {
            match (self.account.active(), self.weights.mode()) {
                (account::PricingArm::Devex, Mode::Dse) => {
                    self.weights.switch(Mode::Devex);
                    self.rewritten();
                }
                (account::PricingArm::Dse, Mode::Devex) => {
                    self.weights.switch(Mode::Dse);
                    self.weights.schedule_reweigh();
                    self.rewritten();
                }
                _ => {}
            }
        }
    }

    // Recalls steepest edge and bars further adaptive Devex switches when entering strict vertex
    // recovery so borderline scaled models finish with exact steepest-edge weights.
    pub(crate) fn recall_for_recovery(&mut self) {
        if !matches!(self.devex, settings::Devex::Account | settings::Devex::Rows) {
            return;
        }
        self.account.bar();
        if self.weights.mode() == Mode::Devex {
            self.weights.recall();
            self.rewritten();
        } else if self.weights.provenance() == weight::Provenance::Reference {
            self.weights.schedule_reweigh();
        }
    }

    pub(crate) fn record_price(&mut self, price_work: u64, row_nnz: u64, reset_work: u64) {
        self.account.record_price(price_work, row_nnz, reset_work);
    }

    pub(crate) fn record_entering(&mut self, ftran_work: u64) {
        self.account.record_entering(ftran_work);
    }

    pub(crate) fn record_update_columns(
        &mut self,
        tau_work: u64,
        tau_nnz: u64,
        flips_work: u64,
        flips_nnz: u64,
    ) {
        self.account
            .record_update_columns(tau_work, tau_nnz, flips_work, flips_nnz);
    }

    // Records one applied pivot's work and dual gain into the refactorisation-interval account.
    pub(crate) fn pivoted(&mut self, alpha_count: usize, gain: f64) {
        self.account.pivoted(alpha_count, gain);
    }

    // Evaluates pricing-mode crossover and drift-vs-FTRAN DSE recompute at a refactorisation
    // boundary, keeping mode transitions strictly aligned with fresh LU factorisations.
    pub(crate) fn refactor_boundary(&mut self) {
        let rows = self.weights.count();
        let provenance = self.weights.provenance();
        let mode = self.weights.mode();
        match self.account.refactor_boundary(mode, provenance, rows) {
            Some(account::BoundarySwitch::Devex) => self.weights.switch(Mode::Devex),
            Some(account::BoundarySwitch::Dse) => {
                self.weights.switch(Mode::Dse);
                self.weights.schedule_reweigh();
            }
            Some(account::BoundarySwitch::Reweigh) => {
                self.weights.schedule_reweigh();
            }
            None => {}
        }
        self.rewritten();
    }

    // x_B moved outside a pivot.
    pub(crate) fn invalidate(&mut self) {
        self.selection.invalidate();
    }

    // After a pivot, x_B moved where α_q and the flips' column have entries.
    pub(crate) fn touch(
        &mut self,
        moved: &[&scattered::Scattered<slot::Position>],
    ) -> Result<(), engine::InvariantError> {
        self.selection.touch(moved)
    }

    pub(crate) fn touch_moved(
        &mut self,
        state: &state::State,
    ) -> Result<(), engine::InvariantError> {
        self.selection.touch_moved(state)
    }

    pub(crate) fn take_examined(&mut self) -> u64 {
        self.selection.take_examined()
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        self.selection.drain_into(diagnostics);
        self.weights.drain_into(diagnostics);
    }

    pub(crate) fn weights(&self) -> &weight::Weights {
        &self.weights
    }

    pub(crate) fn mark_unweighed(&mut self) {
        self.weights.mark_unweighed();
        self.rewritten();
    }

    // A new position, after every other.
    pub(crate) fn append(&mut self, weight: f64) -> slot::Position {
        self.selection.append();
        self.weights.append(weight)
    }

    // The leaving row's carried weight against ‖ρ_r‖², written back under steepest edge. The row
    // is marked so a ranked CHUZR keys it again, which the regime counts as work.
    pub(crate) fn refresh(
        &mut self,
        position: slot::Position,
        rho: &scattered::Scattered<slot::Row>,
        btran_touched: u64,
        tolerances: tolerance::Pricing,
    ) -> Result<weight::Refresh, engine::InvariantError> {
        let (refresh, drift) = self.weights.refresh(position, rho, tolerances)?;
        let drift = if self.weights.provenance() == weight::Provenance::Exact {
            weight::WeightDrift::Close
        } else {
            drift
        };
        let rho_nnz = u64::try_from(rho.count()).unwrap_or(u64::MAX);
        self.account
            .record_btran_rho(btran_touched, rho_nnz, drift, refresh);
        self.selection.mark(position)?;
        Ok(refresh)
    }

    // The Devex check of the leaving row, which may start every weight afresh. Returns reset work.
    pub(crate) fn check(
        &mut self,
        position: slot::Position,
        partition: &partition::Partition,
        row: &scattered::Scattered<slot::Var>,
        factor: f64,
    ) -> Result<u64, engine::InvariantError> {
        let reset_work = self.weights.check(position, partition, row, factor)?;
        self.rewritten();
        Ok(reset_work)
    }

    pub(crate) fn renew(
        &mut self,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        tolerances: tolerance::Pricing,
    ) -> Result<iteration::Work, engine::InvariantError> {
        let work = self.weights.renew(inverse, workspace, tolerances)?;
        self.rewritten();
        Ok(work)
    }

    // The weights carried across a pivot change only where α_q has entries, which the pivot
    // lists afterwards.
    pub(crate) fn update(
        &mut self,
        update: weight::Update,
        column: &scattered::Scattered<slot::Position>,
        tau: &scattered::Scattered<slot::Position>,
        tolerances: tolerance::Pricing,
    ) -> Result<(), engine::InvariantError> {
        self.weights.update(update, column, tau, tolerances)
    }

    pub(crate) fn exchanged(
        &mut self,
        leaving: slot::Var,
        entering: slot::Var,
    ) -> Result<(), engine::InvariantError> {
        self.weights.exchanged(leaving, entering)
    }

    pub(crate) fn reset(&mut self, position: slot::Position) -> Result<(), engine::InvariantError> {
        self.weights.reset(position)?;
        self.selection.mark(position)
    }

    pub(crate) fn mark_exact(&mut self) {
        self.weights.mark_exact();
    }

    pub(crate) fn load(&mut self, carried: Option<&basis::Carried>) -> Coverage {
        let coverage = self.weights.load(carried);
        self.rewritten();
        coverage
    }

    pub(crate) fn reweigh(
        &mut self,
        slots: Range<u32>,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<iteration::Work, engine::InvariantError> {
        let work = self.weights.reweigh(slots, inverse, workspace, floor)?;
        self.rewritten();
        Ok(work)
    }

    pub(crate) fn reweigh_listed(
        &mut self,
        positions: &[slot::Position],
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<iteration::Work, engine::InvariantError> {
        let work = self
            .weights
            .reweigh_listed(positions, inverse, workspace, floor)?;
        self.rewritten();
        Ok(work)
    }

    pub(crate) fn restore(
        &mut self,
        saved: (&[f64], weight::Provenance),
    ) -> Result<(), engine::InvariantError> {
        self.weights.restore(saved)?;
        self.rewritten();
        Ok(())
    }

    pub(crate) fn at(
        &self,
        state: &state::State,
        position: slot::Position,
        allowance: domain::Allowance,
    ) -> Result<Option<pivot::Leaving>, engine::InvariantError> {
        let var = state.partition().basic_at(position)?;
        let infeasibility = state.infeasibility(var, allowance)?;

        Ok((infeasibility != 0.0).then_some(pivot::Leaving {
            position,
            var,
            infeasibility,
        }))
    }

    pub(crate) fn clear_shortlist(&mut self) {
        self.selection.clear_shortlist();
    }

    pub(crate) fn choose(
        &mut self,
        state: &state::State,
        allowance: domain::Allowance,
        excluded: impl Fn(slot::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, engine::InvariantError> {
        let before = self.selection.examined_total();
        let chosen = self
            .selection
            .choose(state, &self.weights, allowance, excluded)?;
        let chuzr_work = self.selection.examined_total().saturating_sub(before);
        self.account.record_chuzr(chuzr_work);
        Ok(chosen)
    }

    #[cfg(test)]
    pub(crate) fn switch(&mut self, mode: Mode) {
        self.weights.switch(mode);
        self.rewritten();
    }

    #[cfg(test)]
    pub(crate) fn recall(&mut self) {
        self.weights.recall();
        self.rewritten();
    }

    // Weights rewritten wholesale: every listed row is keyed again.
    fn rewritten(&mut self) {
        if self.weights.take_rewritten() {
            self.selection.rekey();
        }
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Pricing {
    fn clone(&self) -> Pricing {
        Pricing {
            weights: self.weights.clone(),
            selection: self.selection.clone(),
            devex: self.devex,
            account: self.account,
        }
    }

    fn clone_from(&mut self, source: &Pricing) {
        self.weights.clone_from(&source.weights);
        self.selection.clone_from(&source.selection);
        self.devex = source.devex;
        self.account = source.account;
    }
}

// The weights a pivot keeps: steepest-edge weights, updated through τ = B⁻¹ρ_r, or Devex
// reference weights, updated from α_q alone, so that τ is not solved for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Dse,
    Devex,
}

// Whether a basis holds any structural variables (vs. pure slacks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StructuralPresence {
    Absent,
    Present,
}

// How many basis positions a snapshot's weights covered when loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Coverage {
    // The snapshot dropped its weights: every position starts from the slack basis's.
    None,
    // Taken before rows were appended: the positions after the carried ones are new rows'.
    Prefix(u32),
    All,
}

impl Coverage {
    // The positions to weigh exactly from the loaded factor. Without carried weights that is
    // every position when initial factor nonzeros fit inside the work budget, and none otherwise.
    pub(crate) fn stale(
        self,
        rows: u32,
        factor_nonzeros: usize,
        structurals: StructuralPresence,
    ) -> Range<u32> {
        match self {
            Coverage::None
                if structurals == StructuralPresence::Present
                    && factor_nonzeros <= tolerance::REWEIGH_FACTOR_NNZ_BUDGET =>
            {
                0..rows
            }
            Coverage::None | Coverage::All => rows..rows,
            Coverage::Prefix(carried) => carried..rows,
        }
    }
}
