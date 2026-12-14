//! Dual steepest-edge row choice (CHUZR).
//!
//! Every weight write goes through one owner so heap keys stay fresh; deterministic total order on
//! ties; DSE/Devex pricing mode and CHUZR linear-scan/heap selection are steered by
//! [`crate::session::basis::crossover::Crossover`] controllers, transitioning pricing mode solely at
//! refactorisation boundaries.
//!
//! # References
//!
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear
//!   programming. Mathematical Programming 57(1-3):341-374.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable
//!   implementation. Dissertation, Universität Paderborn.

use std::ops::Range;

use crate::basis::{self as shared_basis, inverse, maintenance, workspace};
use crate::counter::diagnostics as counter_diag;
use crate::dual::devex_account as account;
use crate::dual::devex_weight as weight;
use crate::dual::iteration;
use crate::dual::iteration::pivot;
use crate::dual::pricing_selection as selection;
use crate::policy;
use crate::session::{self, basis};
use crate::slot;
use crate::sparse::scattered;
use crate::state::{
    self, {domain, partition},
};

/// Snapshot of the pricing-mode and CHUZR regime crossover controllers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CrossoverSnapshot {
    account: account::Snapshot,
    chuzr: selection::Snapshot,
}

// CHUZR: the dual steepest-edge or Devex weights per basis position, the choice among the rows
// it may choose from, and, under the work account, the account that switches between the two
// kinds of weight. The choice may rank rows by their weights, so every weight is written here,
// where the rows a write changes are marked to be keyed again.
#[derive(Debug, PartialEq)]
pub(crate) struct Pricing {
    weights: weight::Weights,
    selection: selection::Selection,
    devex: policy::Devex,
    account: account::Account,
}

impl Pricing {
    // The entries a copy of the pricing writes: the edge weights and the selection's per-row
    // lists.
    pub(crate) fn footprint(&self) -> u64 {
        self.weights
            .footprint()
            .saturating_add(self.selection.footprint())
    }

    pub(crate) fn new(
        shape: (u32, u32),
        (devex, chuzr): (policy::Devex, policy::Chuzr),
    ) -> Pricing {
        let mode = match devex {
            policy::Devex::Always => Mode::Devex,
            policy::Devex::Off | policy::Devex::Account | policy::Devex::Rows => Mode::Dse,
        };
        Pricing {
            weights: weight::Weights::new(shape, mode),
            selection: selection::Selection::new(shape.0, chuzr),
            devex,
            account: account::Account::new(devex),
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
        if matches!(self.devex, policy::Devex::Account | policy::Devex::Rows) {
            let target =
                if self.account.is_barred() || self.account.active() == account::PricingArm::Dse {
                    Mode::Dse
                } else {
                    Mode::Devex
                };
            match (target, self.weights.mode()) {
                (Mode::Devex, Mode::Dse) => {
                    self.weights.switch(Mode::Devex);
                    self.rewritten();
                }
                (Mode::Dse, Mode::Devex) => {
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
        if !matches!(self.devex, policy::Devex::Account | policy::Devex::Rows) {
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

    pub(crate) fn adaptive_devex_eligible(&self) -> bool {
        matches!(self.devex, policy::Devex::Account | policy::Devex::Rows)
            && !self.account.is_barred()
    }

    pub(crate) fn enter_devex_from_budget(&mut self) {
        self.weights.switch(Mode::Devex);
        self.account.seed_devex();
        self.rewritten();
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
    ) -> Result<(), session::InvariantError> {
        self.selection.touch(moved)
    }

    pub(crate) fn touch_moved(
        &mut self,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.selection.touch_moved(state)
    }

    pub(crate) fn take_examined(&mut self) -> u64 {
        self.selection.take_examined()
    }

    pub(crate) fn take_clock_work_deltas(&mut self) -> (u64, u64, u64) {
        self.weights.take_clock_work_deltas()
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
        tolerances: policy::PricingPolicy,
    ) -> Result<weight::Refresh, session::InvariantError> {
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
    ) -> Result<u64, session::InvariantError> {
        let reset_work = self.weights.check(position, partition, row, factor)?;
        self.rewritten();
        Ok(reset_work)
    }

    pub(crate) fn renew(
        &mut self,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        tolerances: policy::PricingPolicy,
    ) -> Result<iteration::Work, session::InvariantError> {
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
        tolerances: policy::PricingPolicy,
    ) -> Result<(), session::InvariantError> {
        self.weights.update(update, column, tau, tolerances)
    }

    pub(crate) fn exchanged(
        &mut self,
        leaving: slot::Var,
        entering: slot::Var,
    ) -> Result<(), session::InvariantError> {
        self.weights.exchanged(leaving, entering)
    }

    pub(crate) fn reset(
        &mut self,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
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
    ) -> Result<iteration::Work, session::InvariantError> {
        let work = self.weights.reweigh(slots, inverse, workspace, floor)?;
        self.rewritten();
        Ok(work)
    }

    pub(crate) fn reweigh_within_budget(
        &mut self,
        slots: Range<u32>,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
        work_budget: Option<u64>,
    ) -> Result<weight::ReweighOutcome, session::InvariantError> {
        let outcome =
            self.weights
                .reweigh_within_budget(slots, inverse, workspace, floor, work_budget)?;
        self.rewritten();
        Ok(outcome)
    }

    pub(crate) fn reweigh_listed(
        &mut self,
        positions: &[slot::Position],
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<iteration::Work, session::InvariantError> {
        let work = self
            .weights
            .reweigh_listed(positions, inverse, workspace, floor)?;
        self.rewritten();
        Ok(work)
    }

    pub(crate) fn restore(
        &mut self,
        saved: (&[f64], weight::Provenance),
    ) -> Result<(), session::InvariantError> {
        self.weights.restore(saved)?;
        self.rewritten();
        Ok(())
    }

    pub(crate) fn at(
        &self,
        state: &state::State,
        position: slot::Position,
        allowance: domain::Allowance,
    ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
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
    ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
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

impl shared_basis::BasisPricing for Pricing {
    fn invalidate(&mut self) {
        Pricing::invalidate(self);
    }

    fn refactor_boundary(&mut self) {
        Pricing::refactor_boundary(self);
    }

    fn weight_slice(&self) -> (&[f64], maintenance::WeightTag) {
        let weights = self.weights();
        (
            weights.values(),
            maintenance::WeightTag::from(weights.provenance()),
        )
    }

    fn restore_weights(
        &mut self,
        values: &[f64],
        tag: maintenance::WeightTag,
    ) -> Result<(), session::InvariantError> {
        self.restore((values, weight::Provenance::from(tag)))
    }

    fn reset_position(&mut self, position: slot::Position) -> Result<(), session::InvariantError> {
        self.reset(position)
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
    // The positions to weigh exactly from the loaded factor; budget enforcement in
    // `reweigh_within_budget` bounds actual BTRAN work cleanly when `Coverage::None` spans
    // `0..rows`.
    pub(crate) fn stale(self, rows: u32, structurals: StructuralPresence) -> Range<u32> {
        match self {
            Coverage::None if structurals == StructuralPresence::Present => 0..rows,
            Coverage::None | Coverage::All => rows..rows,
            Coverage::Prefix(carried) => carried..rows,
        }
    }
}

// ---------------------------------------------------------------------------
/// Clamp every pricing weight to one finite range (resetting non-finite weights to 1) and tally weight accuracy and Devex events for diagnostics, because no numerical update may poison row selection and every weight event must remain observable.
pub(crate) mod tally {
    use crate::counter::{self, diagnostics as counter_diag};
    use crate::dual::pricing;
    use crate::policy;

    // The one range every weight write writes its weights in, from the floor to 2^1000. A finite
    // value outside it is moved to its nearer end; a non-finite one becomes 1, the slack basis's
    // weight, which leaves its row neither the most attractive nor hidden. A NaN must not reach the
    // floor, as a bare max would take it there and make its row the most attractive of all.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Clamp {
        floor: f64,
    }

    impl Clamp {
        pub(crate) fn new(floor: f64) -> Clamp {
            let floor = if floor.is_finite() && floor > 0.0 {
                floor.min(policy::WEIGHT_CEILING)
            } else {
                policy::DSE_WEIGHT_FLOOR
            };

            Clamp { floor }
        }

        pub(crate) fn floor(self) -> f64 {
            self.floor
        }

        pub(crate) fn weight(self, value: f64, tally: &mut Tally) -> f64 {
            if !value.is_finite() {
                tally.reset_non_finite();
                return 1.0_f64.max(self.floor).min(policy::WEIGHT_CEILING);
            }
            if value < self.floor {
                tally.clamped();
                return self.floor;
            }
            if value > policy::WEIGHT_CEILING {
                tally.clamped();
                return policy::WEIGHT_CEILING;
            }
            value
        }
    }

    // What the weights measured about themselves since they were last taken: the values the update
    // computed and where they hit the floor, the leaving row's weight error and its direction, what
    // the clamp did, and what the Devex weights read, how often they were used, restarted and
    // switched to and from.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Tally {
        dse: DseTally,
        leaving: LeavingTally,
        devex: DevexTally,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct DseTally {
        updated: u64,
        floor_binds: u64,
        nan: u64,
        infinite: u64,
        above_ceiling: u64,
        clamped: u64,
        non_finite_reset: u64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct LeavingTally {
        refresh: u64,
        low: u64,
        high: u64,
        error: counter::Histogram,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct DevexTally {
        reads: u64,
        pivots: u64,
        framework_starts: u64,
        devex_switches: u64,
        dse_switches: u64,
        recalls: u64,
    }

    impl Tally {
        // One weight the update computed, before the floor or any bound.
        pub(crate) fn updated(&mut self, weight: f64, floor: f64) {
            self.dse.updated = self.dse.updated.saturating_add(1);
            if weight.is_nan() {
                self.dse.nan = self.dse.nan.saturating_add(1);
            } else if weight.is_infinite() {
                self.dse.infinite = self.dse.infinite.saturating_add(1);
            } else if weight < floor {
                self.dse.floor_binds = self.dse.floor_binds.saturating_add(1);
            } else if weight > policy::WEIGHT_CEILING {
                self.dse.above_ceiling = self.dse.above_ceiling.saturating_add(1);
            }
        }

        // The carried weight against the exact one, from a sum over `entries` entries.
        pub(crate) fn refreshed(
            &mut self,
            carried: f64,
            exact: f64,
            entries: usize,
            estimate: Estimate,
        ) {
            self.leaving.refresh = self
                .leaving
                .refresh
                .saturating_add(u64::try_from(entries).unwrap_or(u64::MAX));
            self.leaving.error.record((carried - exact).abs() / exact);
            match estimate {
                Estimate::Low => self.leaving.low = self.leaving.low.saturating_add(1),
                Estimate::Close => {}
                Estimate::High => self.leaving.high = self.leaving.high.saturating_add(1),
            }
        }

        // Entries of the priced row a framework check read.
        pub(crate) fn referenced(&mut self, entries: u64) {
            self.devex.reads = self.devex.reads.saturating_add(entries);
        }

        // A framework started afresh, writing `entries` weights and members.
        pub(crate) fn restarted(&mut self, entries: u64) {
            self.devex.reads = self.devex.reads.saturating_add(entries);
            self.devex.framework_starts = self.devex.framework_starts.saturating_add(1);
        }

        pub(crate) fn devex_pivot(&mut self) {
            self.devex.pivots = self.devex.pivots.saturating_add(1);
        }

        pub(crate) fn switched(&mut self, mode: pricing::Mode) {
            match mode {
                pricing::Mode::Devex => {
                    self.devex.devex_switches = self.devex.devex_switches.saturating_add(1)
                }
                pricing::Mode::Dse => {
                    self.devex.dse_switches = self.devex.dse_switches.saturating_add(1)
                }
            }
        }

        pub(crate) fn recalled(&mut self) {
            self.devex.recalls = self.devex.recalls.saturating_add(1);
        }

        pub(crate) fn take_clock_work_deltas(&mut self) -> (u64, u64, u64) {
            (
                std::mem::take(&mut self.dse.updated),
                std::mem::take(&mut self.leaving.refresh),
                std::mem::take(&mut self.devex.reads),
            )
        }

        pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
            let tally = std::mem::take(self);
            let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
            add(&mut diagnostics.pricing.dse_update, tally.dse.updated);
            add(&mut diagnostics.pricing.floor_binds, tally.dse.floor_binds);
            add(&mut diagnostics.pricing.nan_weights, tally.dse.nan);
            add(
                &mut diagnostics.pricing.infinite_weights,
                tally.dse.infinite,
            );
            add(
                &mut diagnostics.pricing.above_ceiling,
                tally.dse.above_ceiling,
            );
            add(&mut diagnostics.pricing.refresh, tally.leaving.refresh);
            add(&mut diagnostics.pricing.clamped, tally.dse.clamped);
            add(
                &mut diagnostics.pricing.non_finite_reset,
                tally.dse.non_finite_reset,
            );
            add(&mut diagnostics.devex.leaving_low, tally.leaving.low);
            add(&mut diagnostics.devex.leaving_high, tally.leaving.high);
            add(&mut diagnostics.devex.devex, tally.devex.reads);
            add(&mut diagnostics.devex.devex_pivots, tally.devex.pivots);
            add(
                &mut diagnostics.devex.framework_starts,
                tally.devex.framework_starts,
            );
            add(
                &mut diagnostics.devex.devex_switches,
                tally.devex.devex_switches,
            );
            add(
                &mut diagnostics.devex.dse_switches,
                tally.devex.dse_switches,
            );
            add(&mut diagnostics.devex.devex_recalls, tally.devex.recalls);
            diagnostics.trace.leaving_error.absorb(&tally.leaving.error);
        }

        // A finite weight the clamp moved to the floor or the ceiling.
        fn clamped(&mut self) {
            self.dse.clamped = self.dse.clamped.saturating_add(1);
        }

        // A non-finite weight the clamp wrote as 1.
        fn reset_non_finite(&mut self) {
            self.dse.non_finite_reset = self.dse.non_finite_reset.saturating_add(1);
        }
    }

    // How a leaving row's carried weight compared with the exact ‖ρ_r‖² its BTRAN gave.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Estimate {
        // At most `weight_low` (by default half) times the exact weight: the row looked better than
        // it is.
        Low,
        Close,
        // At least `weight_high` (by default seventeen) times the exact weight: the row was hidden.
        High,
    }

    impl Estimate {
        pub(crate) fn of(carried: f64, exact: f64, tolerances: policy::PricingPolicy) -> Estimate {
            if carried <= tolerances.weight_low * exact {
                Estimate::Low
            } else if carried >= tolerances.weight_high * exact {
                Estimate::High
            } else {
                Estimate::Close
            }
        }
    }
}
