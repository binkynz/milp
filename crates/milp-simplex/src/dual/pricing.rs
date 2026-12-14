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
use crate::dual::devex::account;
use crate::dual::devex::weight;
use crate::dual::iteration;
use crate::dual::iteration::pivot;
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
    chuzr: regime::Snapshot,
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

/// Vector of primal infeasibilities for CHUZR.
///
/// Staleness rules force a full look after any x_B move outside a pivot; rows found feasible are dropped; debug audit of the invariant.
///
/// # References
///
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
mod candidate {
    use crate::dual::iteration::pivot;
    use crate::dual::pricing::ranking;
    use crate::index::{self, Key as _};
    use crate::sparse::scattered;
    use crate::{counter, session, slot};

    // The basis positions that may be primal infeasible: every infeasible one is listed. A pivot
    // moves x_B only where α_q and the flips' column have entries, so those positions are listed
    // after it; anything else that moves x_B makes the list stale, and the next CHUZR looks at every
    // position again. CHUZR drops the positions it finds feasible. The list keeps the order rows were
    // listed in; a position taken off it leaves its slot behind until the list is compacted. While
    // CHUZR ranks them, the ranking keeps the listed rows in a heap by score as well.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Candidates {
        listing: index::Vec<slot::Position, Listing>,
        list: Vec<slot::Position>,
        listed: u32,
        freshness: Freshness,
        ranking: ranking::Ranking,
    }

    impl Candidates {
        // The entries a copy of the candidates writes: each row's listing and the list itself.
        pub(crate) fn footprint(&self) -> u64 {
            counter::copied([self.listing.len(), self.list.len()])
        }

        pub(crate) fn new(rows: u32) -> Candidates {
            let mut listing = index::Vec::new();
            listing.fill(rows, Listing::Unlisted);

            Candidates {
                listing,
                list: Vec::new(),
                listed: 0,
                freshness: Freshness::Stale,
                ranking: ranking::Ranking::new(rows),
            }
        }

        pub(crate) fn append(&mut self) {
            self.listing.push(Listing::Unlisted);
            self.ranking.append();
            self.freshness = Freshness::Stale;
        }

        pub(crate) fn invalidate(&mut self) {
            self.freshness = Freshness::Stale;
        }

        // Every listed row's weight changed, or the tolerance its δ is measured by: the next ranked
        // CHUZR keys every listed row again, and the list stays as it is.
        pub(crate) fn rekey(&mut self) {
            self.ranking.forget();
        }

        // The weight of `position` changed.
        pub(crate) fn mark(
            &mut self,
            position: slot::Position,
        ) -> Result<(), session::InvariantError> {
            self.ranking.mark(position)
        }

        // Returns the positions listed or listed again.
        pub(crate) fn touch(
            &mut self,
            moved: &[&scattered::Scattered<slot::Position>],
        ) -> Result<u64, session::InvariantError> {
            if self.freshness == Freshness::Stale {
                return Ok(0);
            }

            let mut touched: u64 = 0;
            for &vector in moved {
                for &position in vector.keys_slice() {
                    self.list(position)?;
                    touched = touched.saturating_add(1);
                }
            }
            Ok(touched)
        }

        // Returns the positions listed or listed again.
        pub(crate) fn touch_position(
            &mut self,
            position: slot::Position,
        ) -> Result<u64, session::InvariantError> {
            if self.freshness == Freshness::Stale {
                return Ok(0);
            }

            self.list(position)?;
            Ok(1)
        }

        // Ready for a CHUZR: a stale list becomes every position, in position order, with the heap to
        // be built again. Returns whether it was made afresh.
        pub(crate) fn prepare(&mut self) -> bool {
            if self.freshness == Freshness::Fresh {
                return false;
            }
            self.ranking.forget();
            self.list.clear();
            for (slot, listing) in (0..).zip(self.listing.values_mut()) {
                *listing = Listing::Listed(slot);
                self.list.push(slot::Position::from_slot(slot));
            }
            self.listed = self.listing.count();
            self.freshness = Freshness::Fresh;
            true
        }

        pub(crate) fn rows(&self) -> u32 {
            self.listing.count()
        }

        pub(crate) fn listed(&self) -> u64 {
            u64::from(self.listed)
        }

        // Keeps the listed positions `keep` returns true for, in the order they were listed, and
        // stops asking once it fails.
        pub(crate) fn retain(
            &mut self,
            mut keep: impl FnMut(slot::Position) -> Result<bool, session::InvariantError>,
        ) -> Result<(), session::InvariantError> {
            self.compact(|_, position| keep(position))
        }

        // Keys the listed rows whose δ or weight changed, or every listed row when the heap is to be
        // rebuilt, and drops those `evaluate` finds feasible; returns the work, and the part of it
        // that ordered a rebuilt heap.
        pub(crate) fn rank(
            &mut self,
            evaluate: impl FnMut(
                slot::Position,
            ) -> Result<Option<ranking::Entry>, session::InvariantError>,
        ) -> Result<(u64, u64), session::InvariantError> {
            let ranked = self.keyed(evaluate);
            // A heap left part built or part keyed would steer a later CHUZR as if it held every
            // listed row's key: on a failure it is built again at the next.
            if ranked.is_err() {
                self.ranking.forget();
            }
            ranked
        }

        // Whether a listed row's score is not a number, so that only the list's order decides.
        pub(crate) fn is_unordered(&self) -> bool {
            self.ranking.is_unordered()
        }

        // The best listed entry `excluded` allows, by score and then rank, tied when another allowed
        // entry has its score; returns the work as well.
        pub(crate) fn top(
            &mut self,
            excluded: impl Fn(slot::Position) -> bool,
        ) -> (Option<(ranking::Entry, pivot::Tie)>, u64) {
            self.ranking.top(excluded)
        }

        // One pass over the list in its order that asks `keep` of every listed position, takes off
        // the ones it returns false for and moves the rest up into the slots left behind. Once `keep`
        // or a removal fails, the rest are kept without asking, and the first failure is returned.
        fn compact(
            &mut self,
            mut keep: impl FnMut(
                &mut Candidates,
                slot::Position,
            ) -> Result<bool, session::InvariantError>,
        ) -> Result<(), session::InvariantError> {
            let mut list = std::mem::take(&mut self.list);
            let mut failure = Ok(());
            let mut kept: u32 = 0;
            for read in 0..list.len() {
                let Some(&position) = list.get(read) else {
                    break;
                };
                if !self.is_listed_at(position, read) {
                    continue;
                }
                if failure.is_ok() {
                    match keep(self, position) {
                        Ok(true) => {}
                        Ok(false) => {
                            failure = self.unlist(position).map(|_| ());
                            continue;
                        }
                        Err(error) => failure = Err(error),
                    }
                }
                if let (Some(slot), Some(listing)) =
                    (list.get_mut(kept as usize), self.listing.get_mut(position))
                {
                    *slot = position;
                    *listing = Listing::Listed(kept);
                }
                kept = kept.saturating_add(1);
            }
            list.truncate(kept as usize);
            self.list = list;
            failure
        }

        fn keyed(
            &mut self,
            mut evaluate: impl FnMut(
                slot::Position,
            )
                -> Result<Option<ranking::Entry>, session::InvariantError>,
        ) -> Result<(u64, u64), session::InvariantError> {
            let mut work: u64 = 0;
            let mut built: u64 = 0;
            if self.ranking.is_kept() {
                while let Some(position) = self.ranking.next_dirty() {
                    if self.listing.get(position) == Some(&Listing::Unlisted) {
                        continue;
                    }
                    work = work.saturating_add(1);
                    let keyed = match evaluate(position)? {
                        Some(entry) => self.ranking.key(entry)?,
                        None => self.unlist(position)?,
                    };
                    work = work.saturating_add(keyed);
                }
            } else {
                let restage_work = self.restage(evaluate)?;
                let heapify_work = self.ranking.heapify()?;
                built = restage_work.saturating_add(heapify_work);
                work = built;
            }

            let slots = self.list.len() as u64;
            if slots > self.listed().saturating_mul(2).saturating_add(64) {
                self.retain(|_| Ok(true))?;
                work = work.saturating_add(slots);
            }
            Ok((work, built))
        }

        // The heap built afresh from every listed row, in one pass that compacts the list as `retain`
        // does; returns the rows looked at.
        fn restage(
            &mut self,
            mut evaluate: impl FnMut(
                slot::Position,
            )
                -> Result<Option<ranking::Entry>, session::InvariantError>,
        ) -> Result<u64, session::InvariantError> {
            self.ranking.clear();
            let mut looked: u64 = 0;
            self.compact(|candidates, position| {
                looked = looked.saturating_add(1);
                match evaluate(position)? {
                    Some(entry) => candidates.ranking.stage(entry).map(|()| true),
                    None => Ok(false),
                }
            })?;
            Ok(looked)
        }

        fn is_listed_at(&self, position: slot::Position, slot: usize) -> bool {
            self.listing.get(position).is_some_and(|&listing| {
                listing == Listing::Listed(u32::try_from(slot).unwrap_or(u32::MAX))
            })
        }

        fn list(&mut self, position: slot::Position) -> Result<(), session::InvariantError> {
            let listing = self
                .listing
                .get_mut(position)
                .ok_or(session::InvariantError {
                    at: "candidates::list",
                })?;

            if *listing == Listing::Unlisted {
                *listing = Listing::Listed(u32::try_from(self.list.len()).map_err(|_| {
                    session::InvariantError {
                        at: "candidates::list",
                    }
                })?);
                self.list.push(position);
                self.listed = self.listed.saturating_add(1);
            }
            self.ranking.mark(position)
        }

        // Returns the work of taking its entry out of the heap.
        fn unlist(&mut self, position: slot::Position) -> Result<u64, session::InvariantError> {
            let listing = self
                .listing
                .get_mut(position)
                .ok_or(session::InvariantError {
                    at: "candidates::unlist",
                })?;
            if *listing != Listing::Unlisted {
                *listing = Listing::Unlisted;
                self.listed = self.listed.saturating_sub(1);
            }
            self.ranking.unlist(position)
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Candidates {
        fn clone(&self) -> Candidates {
            Candidates {
                listing: self.listing.clone(),
                list: self.list.clone(),
                listed: self.listed,
                freshness: self.freshness,
                ranking: self.ranking.clone(),
            }
        }

        fn clone_from(&mut self, source: &Candidates) {
            self.listing.clone_from(&source.listing);
            self.list.clone_from(&source.list);
            self.listed = source.listed;
            self.freshness = source.freshness;
            self.ranking.clone_from(&source.ranking);
        }
    }

    // Whether a basis position is on the list of rows that may be primal infeasible, and where in
    // the list it stands.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Listing {
        Listed(u32),
        Unlisted,
    }

    // Whether the candidate list covers every infeasible row, or x_B changed outside a pivot and
    // every row must be looked at again.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Freshness {
        Fresh,
        Stale,
    }

    #[cfg(test)]
    mod tests {
        use crate::dual::iteration::pivot;
        use crate::dual::pricing::candidate;
        use crate::dual::pricing::ranking;
        use crate::dual::pricing::selection;
        use crate::index::Key as _;
        use crate::slot;
        use crate::state::partition;

        const ROWS: u32 = 40;

        // A deterministic stream of draws.
        struct Draws(u64);

        impl Draws {
            fn next(&mut self, below: u64) -> u64 {
                self.0 = self.0.wrapping_add(1);
                partition::SplitMix::mix(self.0) % below
            }

            fn pick<T: Copy>(&mut self, from: &[T]) -> T {
                *from.get(self.next(from.len() as u64) as usize).unwrap()
            }
        }

        fn position(slot: u32) -> slot::Position {
            slot::Position::from_slot(slot)
        }

        // The row a scan of every infeasible, allowed position chooses, and whether the second key
        // decided it.
        fn scanned(rows: &[(f64, f64)], excluded: &[bool]) -> Option<(pivot::Leaving, pivot::Tie)> {
            let mut best = None;
            for (slot, &(infeasibility, weight)) in rows.iter().enumerate() {
                let slot = u32::try_from(slot).unwrap();
                if infeasibility != 0.0 && !excluded.get(slot as usize).unwrap() {
                    let var = slot::Var::from_slot(slot);
                    best = selection::Choice::better(
                        best,
                        position(slot),
                        var,
                        (infeasibility, weight),
                    );
                }
            }
            best.map(|best| (best.leaving(), best.tie()))
        }

        // The heap's entry for a position, or none where it is feasible.
        fn entry(rows: &[(f64, f64)], position: slot::Position) -> Option<ranking::Entry> {
            let slot = position.slot();
            let (infeasibility, weight) = *rows.get(slot).unwrap();
            let var = slot::Var::from_slot(u32::try_from(slot).unwrap());
            (infeasibility != 0.0).then(|| {
                ranking::Entry::new(
                    pivot::Leaving {
                        position,
                        var,
                        infeasibility,
                    },
                    selection::Choice::score(infeasibility, weight),
                )
            })
        }

        // Rows whose δ or weight change one at a time, all weights at once, or none, and exclusions
        // that differ at every choice: the heap's top and its tie are the scan's every time, with ties
        // common, infinite scores and zero ones among them.
        #[test]
        fn the_ranked_choice_is_the_scan_of_every_row() {
            let infeasibilities = [0.0, 0.0, 1.0, -1.0, 2.0, 0.5, -0.5, f64::INFINITY, 1e-200];
            let weights = [1.0, 2.0, 4.0, 0.25, f64::INFINITY];
            for seed in 1..=3_u64 {
                let mut draws = Draws(seed);
                let mut rows: Vec<(f64, f64)> = (0..ROWS)
                    .map(|_| (draws.pick(&infeasibilities), draws.pick(&weights[..4])))
                    .collect();
                let mut candidates = candidate::Candidates::new(ROWS);
                let mut chosen = 0;

                for _ in 0..2_000 {
                    match draws.next(6) {
                        0 | 1 => {
                            let slot = draws.next(u64::from(ROWS)) as u32;
                            let row = rows.get_mut(slot as usize).unwrap();
                            row.0 = draws.pick(&infeasibilities);
                            if row.1.is_infinite() && row.0.is_infinite() {
                                row.1 = 1.0;
                            }
                            candidates.touch_position(position(slot)).unwrap();
                        }
                        2 => {
                            let slot = draws.next(u64::from(ROWS)) as u32;
                            let row = rows.get_mut(slot as usize).unwrap();
                            row.1 = draws.pick(&weights);
                            if row.1.is_infinite() && row.0.is_infinite() {
                                row.1 = 1.0;
                            }
                            candidates.mark(position(slot)).unwrap();
                        }
                        3 if draws.next(10) == 0 => {
                            for row in &mut rows {
                                row.1 = draws.pick(&weights[..4]);
                            }
                            candidates.rekey();
                        }
                        _ => {
                            let excluded: Vec<bool> =
                                (0..ROWS).map(|_| draws.next(8) == 0).collect();
                            let _ = candidates.prepare();
                            let _ = candidates
                                .rank(|position| Ok(entry(&rows, position)))
                                .unwrap();
                            assert!(!candidates.is_unordered());
                            let infeasible = rows.iter().filter(|row| row.0 != 0.0).count() as u64;
                            assert_eq!(candidates.listed(), infeasible);

                            let (top, _) =
                                candidates.top(|position| *excluded.get(position.slot()).unwrap());
                            let top = top.map(|(entry, tie)| (entry.leaving(), tie));
                            assert_eq!(top, scanned(&rows, &excluded));
                            chosen += usize::from(top.is_some());
                        }
                    }
                }
                assert!(chosen > 100);
            }
        }

        // The list keeps the order rows were listed in through removals and its compaction.
        #[test]
        fn the_list_keeps_its_order() {
            let mut candidates = candidate::Candidates::new(ROWS);
            let _ = candidates.prepare();
            let mut order = Vec::new();
            candidates
                .retain(|position| {
                    order.push(position.slot());
                    Ok(position.slot() % 3 == 0)
                })
                .unwrap();
            assert_eq!(order, (0..ROWS as usize).collect::<Vec<_>>());

            for slot in [7, 2, 5] {
                candidates.touch_position(position(slot)).unwrap();
            }
            let mut seen = Vec::new();
            candidates
                .retain(|position| {
                    seen.push(position.slot());
                    Ok(true)
                })
                .unwrap();
            let mut expected: Vec<usize> =
                (0..ROWS as usize).filter(|slot| slot % 3 == 0).collect();
            expected.extend([7, 2, 5]);
            assert_eq!(seen, expected);
            assert_eq!(candidates.listed(), expected.len() as u64);
        }

        // A keying that fails partway, while the heap is built or while marked rows are keyed again,
        // leaves no heap that a later CHUZR trusts: the next keying builds it again, and its top is the
        // scan's.
        #[test]
        fn a_failed_keying_builds_the_heap_again() {
            let mut draws = Draws(5);
            let mut rows: Vec<(f64, f64)> = (0..ROWS)
                .map(|_| {
                    (
                        draws.pick(&[0.0, 1.0, -2.0, 0.5]),
                        draws.pick(&[1.0, 2.0, 4.0]),
                    )
                })
                .collect();
            let mut candidates = candidate::Candidates::new(ROWS);
            let _ = candidates.prepare();
            let failing = |at: usize, rows: &[(f64, f64)]| {
                let rows = rows.to_vec();
                move |position: slot::Position| {
                    if position.slot() == at {
                        return Err(crate::session::InvariantError { at: "test" });
                    }
                    Ok(entry(&rows, position))
                }
            };
            let none = |_: slot::Position| false;

            assert!(candidates.rank(failing(ROWS as usize / 2, &rows)).is_err());
            candidates
                .rank(|position| Ok(entry(&rows, position)))
                .unwrap();
            let (top, _) = candidates.top(none);
            let top = top.map(|(entry, tie)| (entry.leaving(), tie));
            assert_eq!(top, scanned(&rows, &[false; ROWS as usize]));

            let best = top.unwrap().0.position.slot();
            for slot in [best, 3, 11, 29] {
                let row = rows.get_mut(slot).unwrap();
                *row = (row.0 + 8.0 * (slot as f64 + 1.0), 1.0);
                candidates
                    .touch_position(position(u32::try_from(slot).unwrap()))
                    .unwrap();
            }
            assert!(candidates.rank(failing(29, &rows)).is_err());
            candidates
                .rank(|position| Ok(entry(&rows, position)))
                .unwrap();
            let (top, _) = candidates.top(none);
            let top = top.map(|(entry, tie)| (entry.leaving(), tie));
            assert_eq!(top, scanned(&rows, &[false; ROWS as usize]));
            assert_eq!(top.unwrap().0.position.slot(), 29);
        }
    }
}

/// Indexed binary heap for CHUZR.
///
/// Key δ²/w with −0 normalised and the smaller basic variable winning a tie, so the heap top equals the scan's choice; work returned per operation.
///
/// # References
///
/// - J. W. J. Williams (1964). Algorithm 232: Heapsort. Communications of the ACM 7(6):347-348.
mod ranking {
    use std::cmp::Ordering;

    use crate::dual::iteration::pivot;
    use crate::{index, session, slot};

    // The listed rows in a heap by score, for CHUZR on a large basis: the positions whose δ or
    // weight changed since they were keyed, to key again at the next CHUZR, and the listed positions
    // whose score is not a number, which have no place in the heap.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Ranking {
        heap: Heap,
        pending: index::Vec<slot::Position, bool>,
        dirty: Vec<slot::Position>,
        unordered: index::Vec<slot::Position, bool>,
        nans: u32,
        upkeep: Upkeep,
        frontier: Vec<usize>,
    }

    impl Ranking {
        pub(crate) fn new(rows: u32) -> Ranking {
            let mut flags = index::Vec::new();
            flags.fill(rows, false);
            Ranking {
                heap: Heap::new(rows),
                pending: flags.clone(),
                dirty: Vec::new(),
                unordered: flags,
                nans: 0,
                upkeep: Upkeep::Rebuild,
                frontier: Vec::new(),
            }
        }

        pub(crate) fn append(&mut self) {
            self.heap.append();
            self.pending.push(false);
            self.unordered.push(false);
            self.upkeep = Upkeep::Rebuild;
        }

        // Every listed row is to be keyed again at the next CHUZR.
        pub(crate) fn forget(&mut self) {
            self.upkeep = Upkeep::Rebuild;
        }

        pub(crate) fn is_kept(&self) -> bool {
            self.upkeep == Upkeep::Kept
        }

        // Whether a listed row's score is not a number, so that only the list's order decides.
        pub(crate) fn is_unordered(&self) -> bool {
            self.nans > 0
        }

        // The δ or the weight of `position` changed.
        pub(crate) fn mark(
            &mut self,
            position: slot::Position,
        ) -> Result<(), session::InvariantError> {
            if !self.is_kept() {
                return Ok(());
            }
            let pending = self
                .pending
                .get_mut(position)
                .ok_or(session::InvariantError {
                    at: "ranking::mark",
                })?;
            if !*pending {
                *pending = true;
                self.dirty.push(position);
            }
            Ok(())
        }

        pub(crate) fn next_dirty(&mut self) -> Option<slot::Position> {
            let position = self.dirty.pop()?;
            if let Some(pending) = self.pending.get_mut(position) {
                *pending = false;
            }
            Some(position)
        }

        // An empty heap, to be staged from the whole list.
        pub(crate) fn clear(&mut self) {
            self.heap.clear();
            while self.next_dirty().is_some() {}
            self.unordered.values_mut().fill(false);
            self.nans = 0;
            self.upkeep = Upkeep::Kept;
        }

        // A listed row keyed afresh; returns the work.
        pub(crate) fn key(&mut self, entry: Entry) -> Result<u64, session::InvariantError> {
            let position = entry.position();
            self.order(position, entry.is_ordered())?;
            if entry.is_ordered() {
                self.heap.set(entry)
            } else {
                self.heap.remove(position)
            }
        }

        // A listed row keyed afresh while the heap is rebuilt, ordered by the next `heapify`.
        pub(crate) fn stage(&mut self, entry: Entry) -> Result<(), session::InvariantError> {
            self.order(entry.position(), entry.is_ordered())?;
            if entry.is_ordered() {
                self.heap.stage(entry)?;
            }
            Ok(())
        }

        pub(crate) fn heapify(&mut self) -> Result<u64, session::InvariantError> {
            self.heap.heapify()
        }

        // A row taken off the list; returns the work.
        pub(crate) fn unlist(
            &mut self,
            position: slot::Position,
        ) -> Result<u64, session::InvariantError> {
            self.order(position, true)?;
            self.heap.remove(position)
        }

        // The best entry `excluded` allows, found from the top through the excluded ones, and
        // whether another such entry has its score: those sit where every entry above them scores at
        // least as much. Returns the entries looked at as the work.
        pub(crate) fn top(
            &mut self,
            excluded: impl Fn(slot::Position) -> bool,
        ) -> (Option<(Entry, pivot::Tie)>, u64) {
            let mut work: u64 = 0;
            self.frontier.clear();
            if self.heap.get(0).is_some() {
                self.frontier.push(0);
            }
            let mut best = None;
            while let Some(at) = self.frontier_best() {
                let slot = self.frontier.swap_remove(at);
                work = work.saturating_add(1);
                let Some(&entry) = self.heap.get(slot) else {
                    continue;
                };
                if !excluded(entry.position()) {
                    best = Some((slot, entry));
                    break;
                }
                self.children(slot);
            }
            let Some((chosen, best)) = best else {
                self.frontier.clear();
                return (None, work);
            };

            let mut tie = pivot::Tie::Alone;
            if chosen == 0 {
                self.frontier.clear();
                for child in [1_usize, 2_usize] {
                    let Some(&entry) = self.heap.get(child) else {
                        continue;
                    };
                    work = work.saturating_add(1);
                    match entry.compare(&best) {
                        Ordering::Less => {}
                        Ordering::Equal if !excluded(entry.position()) => {
                            tie = pivot::Tie::Tied;
                            self.frontier.clear();
                            return (Some((best, tie)), work);
                        }
                        _ => self.frontier.push(child),
                    }
                }
            } else {
                self.children(chosen);
            }
            while let Some(slot) = self.frontier.pop() {
                let Some(&entry) = self.heap.get(slot) else {
                    continue;
                };
                work = work.saturating_add(1);
                match entry.compare(&best) {
                    Ordering::Less => continue,
                    Ordering::Equal if !excluded(entry.position()) => {
                        tie = pivot::Tie::Tied;
                        break;
                    }
                    _ => self.children(slot),
                }
            }
            self.frontier.clear();
            (Some((best, tie)), work)
        }

        // The frontier's place holding the entry that belongs highest.
        fn frontier_best(&self) -> Option<usize> {
            let mut best: Option<(usize, &Entry)> = None;
            for (at, &slot) in self.frontier.iter().enumerate() {
                let Some(entry) = self.heap.get(slot) else {
                    continue;
                };
                if best.is_none_or(|(_, top)| entry.above(top)) {
                    best = Some((at, entry));
                }
            }
            best.map(|(at, _)| at)
        }

        fn children(&mut self, slot: usize) {
            let left = slot.saturating_mul(2).saturating_add(1);
            for child in [left, left.saturating_add(1)] {
                if self.heap.get(child).is_some() {
                    self.frontier.push(child);
                }
            }
        }

        // Records whether the score of `position` is a number.
        fn order(
            &mut self,
            position: slot::Position,
            ordered: bool,
        ) -> Result<(), session::InvariantError> {
            let unordered = self
                .unordered
                .get_mut(position)
                .ok_or(session::InvariantError {
                    at: "ranking::order",
                })?;
            match (*unordered, ordered) {
                (true, true) => self.nans = self.nans.saturating_sub(1),
                (false, false) => self.nans = self.nans.saturating_add(1),
                _ => {}
            }
            *unordered = !ordered;
            Ok(())
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Ranking {
        fn clone(&self) -> Ranking {
            Ranking {
                heap: self.heap.clone(),
                pending: self.pending.clone(),
                dirty: self.dirty.clone(),
                unordered: self.unordered.clone(),
                nans: self.nans,
                upkeep: self.upkeep,
                frontier: Vec::new(),
            }
        }

        fn clone_from(&mut self, source: &Ranking) {
            self.heap.clone_from(&source.heap);
            self.pending.clone_from(&source.pending);
            self.dirty.clone_from(&source.dirty);
            self.unordered.clone_from(&source.unordered);
            self.nans = source.nans;
            self.upkeep = source.upkeep;
            self.frontier.clear();
        }
    }

    // One listed row as CHUZR's heap orders it: its steepest-edge score δ²/w, its basic variable,
    // which wins a tie when smaller, and the row as CHUZR returns it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Entry {
        score: f64,
        var: slot::Var,
        leaving: pivot::Leaving,
    }

    impl Entry {
        // Adding zero turns a score of −0 into +0, which `==` already holds equal to it, so the total
        // order below agrees with `>` and `==` on every score that is a number.
        pub(crate) fn new(leaving: pivot::Leaving, score: f64) -> Entry {
            Entry {
                score: score + 0.0,
                var: leaving.var,
                leaving,
            }
        }

        pub(crate) fn leaving(self) -> pivot::Leaving {
            self.leaving
        }

        // The larger score, ties to the smaller variable: the row `Choice::better` prefers.
        fn above(&self, other: &Entry) -> bool {
            match self.compare(other) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => self.var < other.var,
            }
        }

        // How the scores compare, in the total order `above` uses.
        fn compare(&self, other: &Entry) -> Ordering {
            self.score.total_cmp(&other.score)
        }

        // A score that is not a number has no place in the order.
        fn is_ordered(&self) -> bool {
            !self.score.is_nan()
        }

        fn position(&self) -> slot::Position {
            self.leaving.position
        }
    }

    // A binary heap of entries, at most one per basis position, with the one `Entry::above` puts
    // first on top, and each position's place in it, so that a position's entry is keyed again or
    // taken out where it stands. Every operation returns its work: one unit, and one for each level
    // an entry moves.
    #[derive(Debug, PartialEq)]
    struct Heap {
        entries: Vec<Entry>,
        slots: index::Vec<slot::Position, Option<u32>>,
    }

    impl Heap {
        fn new(rows: u32) -> Heap {
            let mut slots = index::Vec::new();
            slots.fill(rows, None);
            Heap {
                entries: Vec::new(),
                slots,
            }
        }

        fn append(&mut self) {
            self.slots.push(None);
        }

        fn get(&self, slot: usize) -> Option<&Entry> {
            self.entries.get(slot)
        }

        fn clear(&mut self) {
            for entry in &self.entries {
                if let Some(slot) = self.slots.get_mut(entry.position()) {
                    *slot = None;
                }
            }
            self.entries.clear();
        }

        // The entry of a position, in place of any it had.
        fn set(&mut self, entry: Entry) -> Result<u64, session::InvariantError> {
            let missing = session::InvariantError { at: "heap::set" };
            let position = entry.position();
            let slot = match *self.slots.get(position).ok_or(missing)? {
                Some(slot) => {
                    let slot = slot as usize;
                    *self.entries.get_mut(slot).ok_or(missing)? = entry;
                    slot
                }
                None => {
                    self.entries.push(entry);
                    let slot = self.entries.len().saturating_sub(1);
                    *self.slots.get_mut(position).ok_or(missing)? = Some(Heap::index(slot)?);
                    slot
                }
            };
            let (slot, up) = self.sift_up(slot)?;
            let down = if up == 0 { self.sift_down(slot)?.1 } else { 0 };
            Ok(up.saturating_add(down).saturating_add(1))
        }

        // Takes a position's entry out, if it has one.
        fn remove(&mut self, position: slot::Position) -> Result<u64, session::InvariantError> {
            let missing = session::InvariantError { at: "heap::remove" };
            let Some(slot) = self.slots.get_mut(position).ok_or(missing)?.take() else {
                return Ok(0);
            };
            let slot = slot as usize;
            let last = self.entries.len().saturating_sub(1);
            if slot > last {
                return Err(missing);
            }
            self.entries.swap_remove(slot);
            if slot == last {
                return Ok(1);
            }
            let moved = self.entries.get(slot).ok_or(missing)?.position();
            *self.slots.get_mut(moved).ok_or(missing)? = Some(Heap::index(slot)?);
            let (slot, up) = self.sift_up(slot)?;
            let down = if up == 0 { self.sift_down(slot)?.1 } else { 0 };
            Ok(up.saturating_add(down).saturating_add(1))
        }

        // An entry put in place by the next `heapify`, in any order until then.
        fn stage(&mut self, entry: Entry) -> Result<(), session::InvariantError> {
            let slot = Heap::index(self.entries.len())?;
            *self
                .slots
                .get_mut(entry.position())
                .ok_or(session::InvariantError { at: "heap::stage" })? = Some(slot);
            self.entries.push(entry);
            Ok(())
        }

        fn heapify(&mut self) -> Result<u64, session::InvariantError> {
            let mut steps: u64 = 0;
            for slot in (0..self.entries.len() / 2).rev() {
                let (_, down) = self.sift_down(slot)?;
                steps = steps.saturating_add(down).saturating_add(1);
            }
            Ok(steps)
        }

        fn index(slot: usize) -> Result<u32, session::InvariantError> {
            u32::try_from(slot).map_err(|_| session::InvariantError { at: "heap::index" })
        }

        fn sift_up(&mut self, mut slot: usize) -> Result<(usize, u64), session::InvariantError> {
            let missing = session::InvariantError {
                at: "heap::sift_up",
            };
            let moved = *self.entries.get(slot).ok_or(missing)?;
            let mut steps: u64 = 0;
            while slot > 0 {
                let parent = (slot - 1) / 2;
                let parent_entry = *self.entries.get(parent).ok_or(missing)?;
                if !moved.above(&parent_entry) {
                    break;
                }
                *self.entries.get_mut(slot).ok_or(missing)? = parent_entry;
                *self.slots.get_mut(parent_entry.position()).ok_or(missing)? =
                    Some(Heap::index(slot)?);
                slot = parent;
                steps = steps.saturating_add(1);
            }
            if steps > 0 {
                *self.entries.get_mut(slot).ok_or(missing)? = moved;
                *self.slots.get_mut(moved.position()).ok_or(missing)? = Some(Heap::index(slot)?);
            }
            Ok((slot, steps))
        }

        fn sift_down(&mut self, mut slot: usize) -> Result<(usize, u64), session::InvariantError> {
            let missing = session::InvariantError {
                at: "heap::sift_down",
            };
            let len = self.entries.len();
            let moved = *self.entries.get(slot).ok_or(missing)?;
            let mut steps: u64 = 0;
            loop {
                let left = 2 * slot + 1;
                if left >= len {
                    break;
                }
                let right = left + 1;
                let left_entry = *self.entries.get(left).ok_or(missing)?;
                let (child, child_entry) = match self.entries.get(right) {
                    Some(&right_entry) if right_entry.above(&left_entry) => (right, right_entry),
                    _ => (left, left_entry),
                };
                if !child_entry.above(&moved) {
                    break;
                }
                *self.entries.get_mut(slot).ok_or(missing)? = child_entry;
                *self.slots.get_mut(child_entry.position()).ok_or(missing)? =
                    Some(Heap::index(slot)?);
                slot = child;
                steps = steps.saturating_add(1);
            }
            if steps > 0 {
                *self.entries.get_mut(slot).ok_or(missing)? = moved;
                *self.slots.get_mut(moved.position()).ok_or(missing)? = Some(Heap::index(slot)?);
            }
            Ok((slot, steps))
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Heap {
        fn clone(&self) -> Heap {
            Heap {
                entries: self.entries.clone(),
                slots: self.slots.clone(),
            }
        }

        fn clone_from(&mut self, source: &Heap) {
            self.entries.clone_from(&source.entries);
            self.slots.clone_from(&source.slots);
        }
    }

    // Whether the heap holds the current key of every listed row whose score is a number, or is to be
    // built again from the list at the next CHUZR.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Upkeep {
        Kept,
        Rebuild,
    }

    #[cfg(test)]
    mod tests {
        use std::cmp::Ordering;

        use crate::dual::iteration::pivot;
        use crate::dual::pricing::ranking;
        use crate::index::Key as _;
        use crate::slot;
        use crate::state::partition;

        fn entry(slot: u32, score: f64) -> ranking::Entry {
            let var = slot::Var::from_slot(slot);
            ranking::Entry::new(
                pivot::Leaving {
                    position: slot::Position::from_slot(slot),
                    var,
                    infeasibility: 1.0,
                },
                score,
            )
        }

        fn drained(mut heap: ranking::Heap) -> Vec<ranking::Entry> {
            let mut out = Vec::new();
            while let Some(&entry) = heap.get(0) {
                out.push(entry);
                assert!(heap.remove(entry.position()).unwrap() >= 1);
            }
            out
        }

        // Pushed one by one or staged and heapified, entries come off in the order `above` gives, which
        // is a sort by score descending and then by variable, with ties among equal scores, −0 and +∞
        // included.
        #[test]
        fn entries_come_off_in_the_order_above_gives() {
            let scores = [0.0, -0.0, 1.0, f64::INFINITY, 2.5, 1.0, 1e-300, 7.0];
            for seed in 0..20_u64 {
                let entries: Vec<ranking::Entry> = (0..60_u32)
                    .map(|slot| {
                        let draw = partition::SplitMix::mix(seed ^ u64::from(slot));
                        entry(
                            slot,
                            *scores.get((draw % scores.len() as u64) as usize).unwrap(),
                        )
                    })
                    .collect();

                let mut expected = entries.clone();
                expected.sort_by(|a, b| {
                    if a.above(b) {
                        Ordering::Less
                    } else if b.above(a) {
                        Ordering::Greater
                    } else {
                        Ordering::Equal
                    }
                });

                let mut pushed = ranking::Heap::new(60);
                let mut staged = ranking::Heap::new(60);
                for &entry in &entries {
                    assert!(pushed.set(entry).unwrap() >= 1);
                    staged.stage(entry).unwrap();
                }
                let _ = staged.heapify().unwrap();
                assert_eq!(drained(pushed), expected);
                assert_eq!(drained(staged), expected);
            }
        }

        // −0 is +0 to the order, as `==` holds them, so the variable decides between them.
        #[test]
        fn a_negative_zero_score_ties_with_zero() {
            let (low, high) = (entry(4, -0.0), entry(3, 0.0));
            assert_eq!(low.compare(&high), Ordering::Equal);
            assert!(high.above(&low));
            assert!(!low.above(&high));
        }

        // Keyed again or taken out where they stand, entries keep the order.
        #[test]
        fn entries_keyed_again_or_taken_out_keep_the_order() {
            let mut heap = ranking::Heap::new(30);
            for slot in 0..30_u32 {
                let _ = heap.set(entry(slot, f64::from(slot % 7))).unwrap();
            }
            for slot in 0..30_u32 {
                let draw = partition::SplitMix::mix(u64::from(slot));
                match draw % 3 {
                    0 => {
                        let _ = heap.remove(slot::Position::from_slot(slot)).unwrap();
                    }
                    1 => {
                        let _ = heap.set(entry(slot, (draw % 11) as f64)).unwrap();
                    }
                    _ => {}
                }
            }
            let _ = heap.remove(slot::Position::from_slot(3)).unwrap();
            let left = drained(heap);
            assert!(
                left.windows(2)
                    .all(|pair| !pair.get(1).unwrap().above(pair.first().unwrap()))
            );
            let mut slots: Vec<usize> = left.iter().map(|entry| entry.position().slot()).collect();
            slots.sort_unstable();
            slots.dedup();
            assert_eq!(slots.len(), left.len());
        }

        #[test]
        fn top_detects_ties_across_excluded_roots_and_frontiers() {
            let scores = [5.0, 5.0, 5.0, 3.0, 3.0, 3.0, 2.0, 1.0, 1.0, 0.5];
            for mask in 0_u32..(1_u32 << scores.len()) {
                let mut rank = ranking::Ranking::new(scores.len() as u32);
                rank.clear();
                let entries: Vec<ranking::Entry> = scores
                    .iter()
                    .enumerate()
                    .map(|(slot, &score)| entry(slot as u32, score))
                    .collect();
                for &item in &entries {
                    rank.stage(item).unwrap();
                }
                let _ = rank.heapify().unwrap();

                let excluded = |pos: slot::Position| ((mask >> pos.slot()) & 1) != 0;
                let (got, _) = rank.top(excluded);

                let mut expected_best: Option<ranking::Entry> = None;
                for &item in &entries {
                    if excluded(item.position()) {
                        continue;
                    }
                    if expected_best.is_none_or(|best| item.above(&best)) {
                        expected_best = Some(item);
                    }
                }
                let expected = expected_best.map(|best| {
                    let ties = entries
                        .iter()
                        .filter(|item| {
                            !excluded(item.position())
                                && item.position() != best.position()
                                && item.compare(&best) == Ordering::Equal
                        })
                        .count();
                    let tie = if ties > 0 {
                        pivot::Tie::Tied
                    } else {
                        pivot::Tie::Alone
                    };
                    (best, tie)
                });
                assert_eq!(got, expected, "mask {mask:#x}");
            }
        }
    }
}

/// CHUZR linear-scan vs. candidate-heap crossover controller.
///
/// Uses [`crate::session::basis::crossover::Crossover`] over exact comparison and heap work units without
/// changing the row picked.
mod regime {
    use crate::policy;
    use crate::session::basis::crossover;

    const CHUZR_SPEC: crossover::Spec = crossover::Spec {
        probe_steps: 8,
        hold_steps: 128,
        max_hold_steps: 16_384,
        ewma_shift: 2,
        margin_num: 80,
        margin_den: 100,
    };

    /// CHUZR selection arm selected by [`crossover::Crossover`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub(super) enum ChuzrArm {
        LinearScan,
        CandidateHeap,
    }

    impl crossover::Arm for ChuzrArm {
        const ALL: &'static [Self] = &[ChuzrArm::LinearScan, ChuzrArm::CandidateHeap];

        fn slot(self) -> usize {
            match self {
                ChuzrArm::LinearScan => 0,
                ChuzrArm::CandidateHeap => 1,
            }
        }
    }

    /// Whether switching away from the heap requires rekeying on next heap use.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Transition {
        Kept,
        LeftHeap,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Regime {
        chuzr: policy::Chuzr,
        crossover: crossover::Crossover<ChuzrArm>,
    }

    /// Snapshot of the CHUZR linear-scan vs. candidate-heap crossover controller.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Snapshot {
        crossover: crossover::Crossover<ChuzrArm>,
    }

    impl Regime {
        pub(super) fn new(chuzr: policy::Chuzr) -> Regime {
            let initial = match chuzr {
                policy::Chuzr::Ranked => ChuzrArm::CandidateHeap,
                policy::Chuzr::Gauged => ChuzrArm::LinearScan,
            };
            Regime {
                chuzr,
                crossover: crossover::Crossover::new(CHUZR_SPEC, initial),
            }
        }

        pub(super) fn is_ranked(&self) -> bool {
            match self.chuzr {
                policy::Chuzr::Ranked => true,
                policy::Chuzr::Gauged => self.crossover.active() == ChuzrArm::CandidateHeap,
            }
        }

        pub(super) fn snapshot(&self) -> Snapshot {
            Snapshot {
                crossover: self.crossover,
            }
        }

        pub(super) fn restore(&mut self, snapshot: &Snapshot) {
            if self.chuzr != policy::Chuzr::Gauged {
                return;
            }
            self.crossover = snapshot.crossover;
        }

        pub(super) fn observe(
            &mut self,
            executed: ChuzrArm,
            listed: u64,
            step_work: u64,
            built: u64,
        ) -> Transition {
            if self.chuzr == policy::Chuzr::Ranked {
                return Transition::Kept;
            }
            let was_heap = self.crossover.active() == ChuzrArm::CandidateHeap;
            let steps_in_window = u64::from(CHUZR_SPEC.hold_steps.max(1));
            let work = step_work.saturating_add(built.div_ceil(steps_in_window));
            let next = self
                .crossover
                .observe_arm(executed, crossover::Observation { work, steps: 1 });
            if next == ChuzrArm::CandidateHeap && !was_heap && listed <= 1024 {
                self.crossover.defer_probe();
                return Transition::Kept;
            }
            if was_heap && next == ChuzrArm::LinearScan {
                Transition::LeftHeap
            } else {
                Transition::Kept
            }
        }
    }
}

/// CHUZR by scan or heap under one deterministic order and choose between them by measured work with exponential backoff, so the method chosen never changes the row picked.
mod selection {
    use crate::counter::{self, diagnostics as counter_diag};
    use crate::dual::devex::weight;
    use crate::dual::iteration::pivot;
    use crate::dual::pricing::candidate;
    use crate::dual::pricing::ranking;
    use crate::dual::pricing::regime;
    use crate::index::{self, Key as _};
    use crate::slot;
    use crate::sparse::scattered;
    use crate::state::{
        self, {domain, partition, primal},
    };
    use crate::{policy, session};

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct ShortlistFloor {
        score: f64,
        // Smallest basic variable dropped at `score`; `None` requires strict `score > floor.score`.
        var: Option<slot::Var>,
    }

    impl ShortlistFloor {
        #[inline]
        fn zero() -> ShortlistFloor {
            ShortlistFloor {
                score: 0.0,
                var: None,
            }
        }

        #[inline]
        fn admits(self, score: f64, var: slot::Var) -> bool {
            score > self.score || (score == self.score && self.var.is_some_and(|dv| var < dv))
        }

        #[inline]
        fn raise(&mut self, score: f64, var: Option<slot::Var>) {
            if score > self.score {
                self.score = score;
                self.var = var;
            } else if score == self.score {
                self.var = match (self.var, var) {
                    (None, _) | (_, None) => None,
                    (Some(a), Some(b)) => Some(a.min(b)),
                };
            }
        }
    }

    #[derive(Clone, Debug)]
    struct Shortlist {
        entries: Vec<slot::Position>,
        in_entries: index::Vec<slot::Position, bool>,
        dirty: Vec<slot::Position>,
        in_dirty: index::Vec<slot::Position, bool>,
        kept: Vec<slot::Position>,
        work_entries: Vec<slot::Position>,
        work_dirty: Vec<slot::Position>,
        top_k: Vec<(f64, slot::Var, slot::Position)>,
        floor: Option<ShortlistFloor>,
    }

    impl PartialEq for Shortlist {
        fn eq(&self, other: &Shortlist) -> bool {
            self.entries == other.entries
                && self.in_entries == other.in_entries
                && self.dirty == other.dirty
                && self.in_dirty == other.in_dirty
                && self.floor == other.floor
        }
    }

    impl Shortlist {
        const LIMIT: usize = 64;
        const MAX_ENTRIES: usize = 256;
        const MIN_MAX_DIRTY: usize = 1024;
        const MIN_LISTED: u64 = 256;
        const SCORE_MIN: f64 = 1.0e-290;
        const SKIP_FACTOR: f64 = 0.5;
        const EVICT_SAFETY: f64 = 0.55;
        const TIE_REL_EPS: f64 = 1.0e-12;

        // The entries a copy of the shortlist writes: its lists and per-row membership flags.
        fn footprint(&self) -> u64 {
            counter::copied([
                self.entries.len(),
                self.in_entries.len(),
                self.dirty.len(),
                self.in_dirty.len(),
                self.kept.len(),
            ])
        }

        fn new(_rows: u32) -> Shortlist {
            Shortlist {
                entries: Vec::new(),
                in_entries: index::Vec::new(),
                dirty: Vec::new(),
                in_dirty: index::Vec::new(),
                kept: Vec::new(),
                work_entries: Vec::new(),
                work_dirty: Vec::new(),
                top_k: Vec::new(),
                floor: None,
            }
        }

        fn ensure_allocated(&mut self, rows: u32) {
            if self.in_entries.count() < rows {
                self.in_entries.fill(rows, false);
            }
            if self.in_dirty.count() < rows {
                self.in_dirty.fill(rows, false);
            }
        }

        fn clone_from(&mut self, source: &Shortlist) {
            self.entries.clone_from(&source.entries);
            self.in_entries.clone_from(&source.in_entries);
            self.dirty.clone_from(&source.dirty);
            self.in_dirty.clone_from(&source.in_dirty);
            self.kept.clear();
            self.work_entries.clear();
            self.work_dirty.clear();
            self.top_k.clear();
            self.floor = source.floor;
        }

        fn append(&mut self) {
            if self.in_entries.count() > 0 {
                self.in_entries.push(false);
            }
            if self.in_dirty.count() > 0 {
                self.in_dirty.push(false);
            }
            self.clear();
        }

        fn clear(&mut self) {
            for pos in self.entries.drain(..) {
                if let Some(flag) = self.in_entries.get_mut(pos) {
                    *flag = false;
                }
            }
            for pos in self.dirty.drain(..) {
                if let Some(flag) = self.in_dirty.get_mut(pos) {
                    *flag = false;
                }
            }
            self.floor = None;
        }

        fn is_active(&self, listed: u64) -> bool {
            let max_dirty =
                Shortlist::MIN_MAX_DIRTY.max(usize::try_from(listed / 2).unwrap_or(usize::MAX));
            self.floor.is_some()
                && self.entries.len() <= Shortlist::MAX_ENTRIES
                && self.dirty.len() <= max_dirty
        }

        #[inline]
        fn mark(&mut self, position: slot::Position) {
            if self.floor.is_none() {
                return;
            }
            if let Some(flag) = self.in_dirty.get_mut(position)
                && !*flag
            {
                *flag = true;
                self.dirty.push(position);
            }
        }

        fn touch(&mut self, moved: &[&scattered::Scattered<slot::Position>]) {
            if self.floor.is_none() {
                return;
            }
            for &vector in moved {
                for &position in vector.keys_slice() {
                    self.mark(position);
                }
            }
        }
    }

    // CHUZR's choice among the rows that may be primal infeasible, the work it has done since the
    // count was last taken and what it measured about itself. The regime says whether the rows are
    // ranked in a heap; the tolerance of the last choice tells when every row is to be keyed again.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Selection {
        candidates: candidate::Candidates,
        shortlist: Shortlist,
        examined: u64,
        tally: Tally,
        regime: regime::Regime,
        allowance: Option<domain::Allowance>,
    }

    impl Selection {
        // The entries a copy of the selection writes: its candidates and its shortlist.
        pub(crate) fn footprint(&self) -> u64 {
            self.candidates
                .footprint()
                .saturating_add(self.shortlist.footprint())
        }

        pub(crate) fn new(rows: u32, chuzr: policy::Chuzr) -> Selection {
            Selection {
                candidates: candidate::Candidates::new(rows),
                shortlist: Shortlist::new(rows),
                examined: 0,
                tally: Tally::default(),
                regime: regime::Regime::new(chuzr),
                allowance: None,
            }
        }

        pub(crate) fn examined_total(&self) -> u64 {
            self.examined
        }

        pub(crate) fn regime_snapshot(&self) -> regime::Snapshot {
            self.regime.snapshot()
        }

        pub(crate) fn restore_regime(&mut self, snapshot: &regime::Snapshot) {
            let was_ranked = self.regime.is_ranked();
            self.regime.restore(snapshot);
            if was_ranked != self.regime.is_ranked() {
                self.rekey();
            }
        }

        pub(crate) fn append(&mut self) {
            self.candidates.append();
            self.shortlist.append();
        }

        // x_B moved outside a pivot.
        pub(crate) fn invalidate(&mut self) {
            self.candidates.invalidate();
            self.shortlist.clear();
        }

        // Every weight was written.
        pub(crate) fn rekey(&mut self) {
            self.candidates.rekey();
            self.shortlist.clear();
        }

        // The weight of `position` was written.
        pub(crate) fn mark(
            &mut self,
            position: slot::Position,
        ) -> Result<(), session::InvariantError> {
            self.shortlist.mark(position);
            self.candidates.mark(position)
        }

        // After a pivot, x_B moved where α_q and the flips' column have entries.
        pub(crate) fn touch(
            &mut self,
            moved: &[&scattered::Scattered<slot::Position>],
        ) -> Result<(), session::InvariantError> {
            self.shortlist.touch(moved);
            let _ = self.candidates.touch(moved)?;
            Ok(())
        }

        // Between solves x_B moved where the moved columns' solve has entries, which `touch` lists;
        // a basic whose box changed may be infeasible without having moved.
        pub(crate) fn touch_moved(
            &mut self,
            state: &state::State,
        ) -> Result<(), session::InvariantError> {
            if state.moved().tracking() != primal::Tracking::Tracked {
                return Ok(());
            }

            for var in state.moved().basics() {
                if let partition::Status::Basic(position) = state.partition().status(var)? {
                    self.shortlist.mark(position);
                    let _ = self.candidates.touch_position(position)?;
                }
            }
            Ok(())
        }

        pub(crate) fn take_examined(&mut self) -> u64 {
            std::mem::take(&mut self.examined)
        }

        pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
            self.tally.drain_into(diagnostics);
        }

        pub(crate) fn clear_shortlist(&mut self) {
            self.shortlist.clear();
        }

        // The listed row with the largest δ²/w, ties to the smaller basic variable. A
        // non-finite violation makes the choice depend on the order rows are looked at, so the list
        // then defers to a scan in position order. The heap gives the same row while every listed
        // score is a number, and the list in its order decides otherwise.
        pub(crate) fn choose(
            &mut self,
            state: &state::State,
            weights: &weight::Weights,
            allowance: domain::Allowance,
            excluded: impl Fn(slot::Position) -> bool,
        ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
            if self.allowance != Some(allowance) {
                self.allowance = Some(allowance);
                self.candidates.rekey();
                self.shortlist.clear();
            }
            if self.candidates.prepare() {
                self.shortlist.clear();
            }
            let listed = self.candidates.listed();
            self.tally.listed(listed);

            let before = self.examined;
            let ranked = self.regime.is_ranked();
            let (chosen, built) = if ranked {
                self.shortlist.clear();
                self.ranked(state, weights, allowance, &excluded)?
            } else {
                (self.listed(state, weights, allowance, &excluded)?, 0)
            };
            let work = self.examined.saturating_sub(before);
            let step_work = work.saturating_sub(built);
            let executed = if ranked && !self.candidates.is_unordered() {
                regime::ChuzrArm::CandidateHeap
            } else {
                regime::ChuzrArm::LinearScan
            };
            if self.regime.observe(executed, listed, step_work, built)
                == regime::Transition::LeftHeap
            {
                self.candidates.rekey();
            }

            #[cfg(debug_assertions)]
            if (self.candidates.rows() <= 2048 || self.tally.listed.total().is_multiple_of(64))
                && chosen
                    != self
                        .best_choice(state, weights, allowance, &excluded)?
                        .map(Choice::leaving)
            {
                return Err(session::InvariantError {
                    at: "pricing::choose list",
                });
            }
            Ok(chosen)
        }

        fn listed_from_shortlist(
            &mut self,
            rows: &Rows<'_>,
            excluded: &impl Fn(slot::Position) -> bool,
        ) -> Result<Option<Choice>, session::InvariantError> {
            let Some(floor) = self.shortlist.floor else {
                return Ok(None);
            };
            let mut entries = std::mem::take(&mut self.shortlist.work_entries);
            entries.clear();
            std::mem::swap(&mut entries, &mut self.shortlist.entries);
            let mut dirty = std::mem::take(&mut self.shortlist.work_dirty);
            dirty.clear();
            std::mem::swap(&mut dirty, &mut self.shortlist.dirty);
            let mut kept = std::mem::take(&mut self.shortlist.kept);
            kept.clear();
            let mut best: Option<Choice> = None;
            let mut checked = 0_u64;
            let mut failed = false;

            for &pos in &entries {
                if let Some(flag) = self.shortlist.in_entries.get_mut(pos) {
                    *flag = false;
                }
            }
            for &pos in &dirty {
                if let Some(flag) = self.shortlist.in_dirty.get_mut(pos) {
                    *flag = false;
                }
            }

            for &position in &entries {
                checked = checked.saturating_add(1);
                let (var, infeasibility) = rows.row_infeasibility(position)?;
                if infeasibility.is_nan() {
                    failed = true;
                    break;
                }
                if infeasibility == 0.0 {
                    continue;
                }
                let weight = rows.weight(position)?;
                let score = Choice::score(infeasibility, weight);
                if floor.admits(score, var) {
                    if let Some(flag) = self.shortlist.in_entries.get_mut(position)
                        && !*flag
                    {
                        *flag = true;
                        kept.push(position);
                    }
                    if !excluded(position) {
                        best = Choice::better(best, position, var, (infeasibility, weight));
                    }
                }
            }

            if !failed {
                for &position in &dirty {
                    checked = checked.saturating_add(1);
                    let (var, infeasibility) = rows.row_infeasibility(position)?;
                    if infeasibility.is_nan() {
                        failed = true;
                        break;
                    }
                    if infeasibility == 0.0 {
                        continue;
                    }
                    let weight = rows.weight(position)?;
                    let score = Choice::score(infeasibility, weight);
                    if floor.admits(score, var) {
                        let mut fresh = true;
                        if let Some(flag) = self.shortlist.in_entries.get_mut(position) {
                            fresh = !*flag;
                            if fresh {
                                *flag = true;
                                kept.push(position);
                            }
                        }
                        if fresh && !excluded(position) {
                            best = Choice::better(best, position, var, (infeasibility, weight));
                        }
                    }
                }
            }

            entries.clear();
            dirty.clear();
            self.shortlist.work_entries = entries;
            self.shortlist.work_dirty = dirty;
            self.examined = self.examined.saturating_add(checked);

            if failed || kept.len() > Shortlist::MAX_ENTRIES {
                for &pos in &kept {
                    if let Some(flag) = self.shortlist.in_entries.get_mut(pos) {
                        *flag = false;
                    }
                }
                kept.clear();
                self.shortlist.kept = kept;
                self.shortlist.floor = None;
                return Ok(None);
            }

            self.shortlist.kept = std::mem::replace(&mut self.shortlist.entries, kept);
            match best {
                Some(top) if floor.admits(top.score, top.leaving.var) => Ok(Some(top)),
                _ => {
                    self.shortlist.clear();
                    Ok(None)
                }
            }
        }

        // Every listed row looked at in list order, the feasible ones dropped.
        fn listed(
            &mut self,
            state: &state::State,
            weights: &weight::Weights,
            allowance: domain::Allowance,
            excluded: impl Fn(slot::Position) -> bool,
        ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
            let rows = Rows::new(state, weights, allowance, "pricing::listed");
            let examined = self.candidates.listed();
            if self.shortlist.is_active(examined)
                && let Some(top) = self.listed_from_shortlist(&rows, &excluded)?
            {
                self.tally.chose(top.tie());
                return Ok(Some(top.leaving()));
            }

            self.shortlist.clear();
            let mut best: Option<Choice> = None;
            let mut cross_best: Option<CrossBest> = None;
            let mut ordered = Order::Free;
            let collect_shortlist = examined >= Shortlist::MIN_LISTED;
            let mut saw_excluded = false;
            let mut top_k = std::mem::take(&mut self.shortlist.top_k);
            top_k.clear();
            let mut kth_floor = (0.0_f64, slot::Var::from_slot(u32::MAX));
            let mut dropped_floor = ShortlistFloor::zero();

            let retain_res = self.candidates.retain(|position| {
                let (var, infeasibility) = rows.row_infeasibility(position)?;
                if infeasibility == 0.0 {
                    return Ok(false);
                }
                if excluded(position) {
                    saw_excluded = true;
                    return Ok(true);
                }
                if infeasibility.is_nan() {
                    ordered = Order::Positions;
                }
                let weight = rows.weight(position)?;
                let sq = infeasibility * infeasibility;

                if collect_shortlist {
                    let skip_bound = if top_k.len() == Shortlist::LIMIT
                        && kth_floor.0.is_finite()
                        && kth_floor.0 >= Shortlist::SCORE_MIN
                    {
                        Shortlist::SKIP_FACTOR * kth_floor.0
                    } else {
                        0.0
                    };
                    if skip_bound > 0.0 && sq < skip_bound * weight {
                        dropped_floor.raise(Shortlist::EVICT_SAFETY * kth_floor.0, None);
                    } else {
                        let score = Choice::score(infeasibility, weight);
                        if score.is_finite() {
                            let beats = |&(s, v, _): &(f64, slot::Var, slot::Position)| -> bool {
                                s > score || (s == score && v < var)
                            };
                            if top_k.len() < Shortlist::LIMIT {
                                let at = top_k.partition_point(beats);
                                top_k.insert(at, (score, var, position));
                                if top_k.len() == Shortlist::LIMIT
                                    && let Some(&(s, v, _)) = top_k.last()
                                {
                                    kth_floor = (s, v);
                                }
                            } else if score > kth_floor.0
                                || (score == kth_floor.0 && var < kth_floor.1)
                            {
                                if let Some((ev_score, ev_var, _)) = top_k.pop() {
                                    dropped_floor.raise(ev_score, Some(ev_var));
                                }
                                let at = top_k.partition_point(beats);
                                top_k.insert(at, (score, var, position));
                                if let Some(&(s, v, _)) = top_k.last() {
                                    kth_floor = (s, v);
                                }
                            } else {
                                dropped_floor.raise(score, Some(var));
                            }
                        } else {
                            dropped_floor = ShortlistFloor {
                                score: f64::INFINITY,
                                var: None,
                            };
                        }
                        best = Choice::better(best, position, var, (infeasibility, weight));
                    }
                    return Ok(true);
                }

                // For un-shortlisted lists (including `rows <= 200`), use bounded division-free
                // cross-multiplication within `[1e-75, 1e75]`, falling back to exact `Choice::score`
                // division only on near-ties or out-of-range magnitudes.
                cross_best = Some(match cross_best {
                    None => CrossBest::first(position, var, infeasibility, weight, sq),
                    Some(current) => current.consider(position, var, infeasibility, weight, sq),
                });
                Ok(true)
            });
            if let Err(err) = retain_res {
                top_k.clear();
                self.shortlist.top_k = top_k;
                return Err(err);
            }
            self.examined = self.examined.saturating_add(examined);
            if !collect_shortlist && best.is_none() {
                best = cross_best.map(CrossBest::into_choice);
            }

            let chosen = match ordered {
                Order::Free => {
                    if collect_shortlist
                        && !saw_excluded
                        && dropped_floor.score.is_finite()
                        && !top_k.is_empty()
                    {
                        self.shortlist.ensure_allocated(self.candidates.rows());
                        for &(score, var, pos) in &top_k {
                            if self.shortlist.entries.len() >= Shortlist::LIMIT {
                                break;
                            }
                            if dropped_floor.admits(score, var)
                                && let Some(flag) = self.shortlist.in_entries.get_mut(pos)
                                && !*flag
                            {
                                *flag = true;
                                self.shortlist.entries.push(pos);
                            }
                        }
                        if !self.shortlist.entries.is_empty() {
                            self.shortlist.floor = Some(dropped_floor);
                        }
                    }
                    self.tally
                        .chose(best.map_or(pivot::Tie::Alone, |best| best.tie()));
                    best.map(Choice::leaving)
                }
                Order::Positions => {
                    self.shortlist.clear();
                    self.scan(state, weights, allowance, &excluded)?
                }
            };
            top_k.clear();
            self.shortlist.top_k = top_k;
            Ok(chosen)
        }

        // The rows whose δ or weight changed keyed again, then the heap's top.
        fn ranked(
            &mut self,
            state: &state::State,
            weights: &weight::Weights,
            allowance: domain::Allowance,
            excluded: impl Fn(slot::Position) -> bool,
        ) -> Result<(Option<pivot::Leaving>, u64), session::InvariantError> {
            let rows = Rows::new(state, weights, allowance, "pricing::ranked");
            let (work, built) = self.candidates.rank(|position| {
                let (var, infeasibility) = rows.row_infeasibility(position)?;
                if infeasibility == 0.0 {
                    return Ok(None);
                }
                let weight = rows.weight(position)?;
                let score = Choice::score(infeasibility, weight);
                let leaving = pivot::Leaving {
                    position,
                    var,
                    infeasibility,
                };
                Ok(Some(ranking::Entry::new(leaving, score)))
            })?;
            self.examined = self.examined.saturating_add(work);
            if self.candidates.is_unordered() {
                self.candidates.rekey();
                return Ok((self.listed(state, weights, allowance, excluded)?, built));
            }

            let (top, chosen) = self.candidates.top(excluded);
            self.examined = self.examined.saturating_add(chosen);
            self.tally
                .chose(top.map_or(pivot::Tie::Alone, |(_, tie)| tie));
            Ok((top.map(|(entry, _)| entry.leaving()), built))
        }

        fn scan(
            &mut self,
            state: &state::State,
            weights: &weight::Weights,
            allowance: domain::Allowance,
            excluded: impl Fn(slot::Position) -> bool,
        ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
            self.examined = self.examined.saturating_add(u64::from(weights.count()));

            let best = self.best_choice(state, weights, allowance, excluded)?;
            self.tally
                .chose(best.map_or(pivot::Tie::Alone, |best| best.tie()));
            Ok(best.map(Choice::leaving))
        }

        fn best_choice(
            &self,
            state: &state::State,
            weights: &weight::Weights,
            allowance: domain::Allowance,
            excluded: impl Fn(slot::Position) -> bool,
        ) -> Result<Option<Choice>, session::InvariantError> {
            let mut best: Option<Choice> = None;
            let rows = Rows::new(state, weights, allowance, "pricing::best_choice");

            for ((position, var), &weight) in state.partition().positions().zip(weights.values()) {
                if excluded(position) {
                    continue;
                }

                let infeasibility = rows.var_infeasibility(var)?;
                if infeasibility != 0.0 {
                    best = Choice::better(best, position, var, (infeasibility, weight));
                }
            }
            Ok(best)
        }
    }

    #[derive(Clone, Copy)]
    struct Rows<'a> {
        basics: &'a [slot::Var],
        primal: &'a [f64],
        scaled: &'a [domain::Scaled],
        strict: &'a [f64],
        weights: &'a [f64],
        allowance: domain::Allowance,
        missing: session::InvariantError,
    }

    impl<'a> Rows<'a> {
        fn new(
            state: &'a state::State,
            weights: &'a weight::Weights,
            allowance: domain::Allowance,
            at: &'static str,
        ) -> Rows<'a> {
            Rows {
                basics: state.partition().basic_slice(),
                primal: state.primal().values(),
                scaled: state.domain().scaled_slice(),
                strict: state.domain().strict_slice(),
                weights: weights.values(),
                allowance,
                missing: session::InvariantError { at },
            }
        }

        #[inline]
        fn row_infeasibility(
            &self,
            position: slot::Position,
        ) -> Result<(slot::Var, f64), session::InvariantError> {
            let var = *self.basics.get(position.slot()).ok_or(self.missing)?;
            let infeasibility = self.var_infeasibility(var)?;
            Ok((var, infeasibility))
        }

        #[inline]
        fn var_infeasibility(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
            let slot = var.slot();
            let value = *self.primal.get(slot).ok_or(self.missing)?;
            let bounds = *self.scaled.get(slot).ok_or(self.missing)?;
            let tolerance = match self.allowance {
                domain::Allowance::Loose(tolerance) => tolerance,
                domain::Allowance::Strict(tolerance) => {
                    tolerance * *self.strict.get(slot).ok_or(self.missing)?
                }
            };
            Ok(domain::Domain::violation_with(bounds, value, tolerance))
        }

        #[inline]
        fn weight(&self, position: slot::Position) -> Result<f64, session::InvariantError> {
            self.weights
                .get(position.slot())
                .copied()
                .ok_or(self.missing)
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Selection {
        fn clone(&self) -> Selection {
            Selection {
                candidates: self.candidates.clone(),
                shortlist: self.shortlist.clone(),
                examined: self.examined,
                tally: self.tally,
                regime: self.regime,
                allowance: self.allowance,
            }
        }

        fn clone_from(&mut self, source: &Selection) {
            self.candidates.clone_from(&source.candidates);
            self.shortlist.clone_from(&source.shortlist);
            self.examined = source.examined;
            self.tally = source.tally;
            self.regime = source.regime;
            self.allowance = source.allowance;
        }
    }

    // The best leaving row so far, its steepest-edge score δ²/w, and whether another row met that
    // score, so that the second key decided between them.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Choice {
        score: f64,
        leaving: pivot::Leaving,
        tie: pivot::Tie,
    }

    impl Choice {
        // The larger score, ties to the smaller basic variable.
        pub(crate) fn better(
            current: Option<Choice>,
            position: slot::Position,
            var: slot::Var,
            (infeasibility, weight): (f64, f64),
        ) -> Option<Choice> {
            let score = Choice::score(infeasibility, weight);
            let replaces = match &current {
                None => true,
                Some(top) => score > top.score || (score == top.score && var < top.leaving.var),
            };
            let tie = match &current {
                Some(top) if score == top.score => pivot::Tie::Tied,
                _ => pivot::Tie::Alone,
            };
            if !replaces {
                return current.map(|top| Choice {
                    tie: top.tie.or(tie),
                    ..top
                });
            }

            Some(Choice {
                score,
                leaving: pivot::Leaving {
                    position,
                    var,
                    infeasibility,
                },
                tie,
            })
        }

        // The steepest-edge score δ²/w a row is chosen by.
        pub(crate) fn score(infeasibility: f64, weight: f64) -> f64 {
            infeasibility * infeasibility / weight
        }

        pub(crate) fn tie(&self) -> pivot::Tie {
            self.tie
        }

        pub(crate) fn leaving(self) -> pivot::Leaving {
            self.leaving
        }
    }

    // Running best candidate maintained by division-free cross-multiplication within `[1e-75, 1e75]`,
    // lazily evaluating exact `sq / weight` division only when magnitudes exit that safe band or a
    // challenger lands within `Shortlist::TIE_REL_EPS`.
    #[derive(Clone, Copy, Debug)]
    struct CrossBest {
        sq: f64,
        weight: f64,
        score: Option<f64>,
        leaving: pivot::Leaving,
        tie: pivot::Tie,
        in_band: bool,
    }

    impl CrossBest {
        const MIN_MAG: f64 = 1.0e-75;
        const MAX_MAG: f64 = 1.0e75;

        #[inline]
        fn in_safe_band(sq: f64, weight: f64) -> bool {
            (Self::MIN_MAG..=Self::MAX_MAG).contains(&sq)
                && (Self::MIN_MAG..=Self::MAX_MAG).contains(&weight)
        }

        #[inline]
        fn first(
            position: slot::Position,
            var: slot::Var,
            infeasibility: f64,
            weight: f64,
            sq: f64,
        ) -> CrossBest {
            CrossBest {
                sq,
                weight,
                score: None,
                leaving: pivot::Leaving {
                    position,
                    var,
                    infeasibility,
                },
                tie: pivot::Tie::Alone,
                in_band: Self::in_safe_band(sq, weight),
            }
        }

        #[inline]
        fn consider(
            mut self,
            position: slot::Position,
            var: slot::Var,
            infeasibility: f64,
            weight: f64,
            sq: f64,
        ) -> CrossBest {
            let cand_in_band = Self::in_safe_band(sq, weight);
            if self.in_band && cand_in_band {
                let lhs = sq * self.weight;
                let rhs = self.sq * weight;
                if lhs < rhs * (1.0 - Shortlist::TIE_REL_EPS) {
                    return self;
                }
                if lhs > rhs * (1.0 + Shortlist::TIE_REL_EPS) {
                    return CrossBest::first(position, var, infeasibility, weight, sq);
                }
            }

            let top_score = *self
                .score
                .get_or_insert_with(|| Choice::score(self.leaving.infeasibility, self.weight));
            let score = Choice::score(infeasibility, weight);
            let tie = if score == top_score {
                pivot::Tie::Tied
            } else {
                pivot::Tie::Alone
            };
            let replaces = score > top_score || (score == top_score && var < self.leaving.var);
            if !replaces {
                self.tie = self.tie.or(tie);
                return self;
            }

            CrossBest {
                sq,
                weight,
                score: Some(score),
                leaving: pivot::Leaving {
                    position,
                    var,
                    infeasibility,
                },
                tie,
                in_band: cand_in_band,
            }
        }

        fn into_choice(self) -> Choice {
            Choice {
                score: self
                    .score
                    .unwrap_or_else(|| Choice::score(self.leaving.infeasibility, self.weight)),
                leaving: self.leaving,
                tie: self.tie,
            }
        }
    }

    // How CHUZR's choice was ordered: whatever order rows are looked at in, or only a scan in
    // position order gives it, as when a violation is not a number.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Order {
        Free,
        Positions,
    }

    // What CHUZR measured about itself since it was last taken: the ties it broke and the list
    // lengths it scanned. Only the counted scans add to it, never a debug check's.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Tally {
        ties: u64,
        listed: counter::Histogram,
    }

    impl Tally {
        // The infeasibility list's length at one CHUZR.
        fn listed(&mut self, listed: u64) {
            self.listed.record(listed as f64);
        }

        // How one CHUZR decision was made: counted once per decision, by whichever scan made it.
        fn chose(&mut self, tie: pivot::Tie) {
            self.ties = self.ties.saturating_add(tie.count());
        }

        fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
            let tally = std::mem::take(self);
            diagnostics.search.chuzr_ties =
                diagnostics.search.chuzr_ties.saturating_add(tally.ties);
            diagnostics.trace.infeasible.absorb(&tally.listed);
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::dual::iteration::pivot;
        use crate::dual::pricing::regime;
        use crate::dual::pricing::selection;
        use crate::index::Key as _;
        use crate::slot;

        fn chosen(candidates: &[(u32, f64)]) -> selection::Choice {
            candidates
                .iter()
                .fold(None, |best, &(slot, infeasibility)| {
                    selection::Choice::better(
                        best,
                        slot::Position::from_slot(slot),
                        slot::Var::from_slot(slot),
                        (infeasibility, 1.0),
                    )
                })
                .unwrap()
        }

        // The tie says whether the second key decided: an equal score met the winner, whichever of
        // the two won; a strictly larger score that took over afterwards clears it.
        #[test]
        fn a_choice_knows_whether_the_second_key_decided_it() {
            assert_eq!(chosen(&[(3, 1.0), (1, 2.0)]).tie(), pivot::Tie::Alone);
            assert_eq!(chosen(&[(3, 2.0), (1, 2.0)]).tie(), pivot::Tie::Tied);
            assert_eq!(chosen(&[(1, 2.0), (3, 2.0)]).tie(), pivot::Tie::Tied);
            assert_eq!(
                chosen(&[(1, 2.0), (3, 2.0), (4, 3.0)]).tie(),
                pivot::Tie::Alone
            );
            assert_eq!(
                chosen(&[(1, 2.0), (3, 2.0), (4, 1.0)]).tie(),
                pivot::Tie::Tied
            );
            assert_eq!(
                chosen(&[(3, 2.0), (1, 2.0)]).leaving().var,
                slot::Var::from_slot(1)
            );
        }

        #[test]
        fn subnormal_score_never_skips_tying_smaller_var() {
            let weight = crate::policy::WEIGHT_CEILING;
            // Choose tiny infeasibility (~2^-18) so score = sq / weight < 2^-1034 (subnormal f64).
            let infeas = f64::from_bits(0x3ED0_0000_0000_0001);
            let sq = infeas * infeas;
            let top = selection::Choice::better(
                None,
                slot::Position::from_slot(1),
                slot::Var::from_slot(10),
                (infeas, weight),
            )
            .unwrap();
            let top_score = selection::Choice::score(infeas, weight);
            // Use exact subnormal bit pattern 2^-1034 (runtime `2.0_f64.powi(-1034)` overflows
            // denominator 2^1034 to inf -> 0.0 in unoptimized debug builds).
            let bound_subnormal = f64::from_bits(1_u64 << (52 - 12));
            assert!(top_score < bound_subnormal);
            assert_eq!(top_score * (1.0 - 1e-12), top_score);

            // A smaller canonical var with identical (infeas, weight) must never be skipped by
            // the listed threshold filter.
            let best_threshold = if top_score.is_finite() && top_score >= 1.0e-290 {
                top_score * (1.0 - 1e-12)
            } else {
                0.0
            };
            let bound = best_threshold * weight;
            let below = bound >= f64::MIN_POSITIVE && sq < bound;
            assert!(!below);
            let next = selection::Choice::better(
                Some(top),
                slot::Position::from_slot(0),
                slot::Var::from_slot(2),
                (infeas, weight),
            )
            .unwrap();
            assert_eq!(next.leaving().var, slot::Var::from_slot(2));
        }

        #[test]
        fn cross_best_matches_choice_better_across_bands_and_near_ties() {
            let cases = [
                (0_u32, 3.0_f64, 1.0_f64),
                (4, 3.0 * (1.0 - 5e-13), 1.0),
                (2, 3.0, 1.0),
                (5, 1.0e40, 1.0e79),
                (1, 1.0e40, 2.0e79),
                (6, 1.0e-40, 1.0e-79),
                (3, 5.0, 1.0),
            ];
            let expected = cases.iter().fold(None, |best, &(slot, infeas, weight)| {
                selection::Choice::better(
                    best,
                    slot::Position::from_slot(slot),
                    slot::Var::from_slot(slot),
                    (infeas, weight),
                )
            });
            let actual = cases
                .iter()
                .fold(
                    None,
                    |best: Option<selection::CrossBest>, &(slot, infeas, weight)| {
                        let sq = infeas * infeas;
                        let pos = slot::Position::from_slot(slot);
                        let var = slot::Var::from_slot(slot);
                        Some(match best {
                            None => selection::CrossBest::first(pos, var, infeas, weight, sq),
                            Some(cur) => cur.consider(pos, var, infeas, weight, sq),
                        })
                    },
                )
                .map(selection::CrossBest::into_choice);
            assert_eq!(actual, expected);
        }
        #[test]
        fn chuzr_crossover_defers_small_lists_and_switches_on_measured_work() {
            let mut gauged = regime::Regime::new(crate::policy::Chuzr::Gauged);
            assert!(!gauged.is_ranked());

            // Small `listed <= 1024` defers probing `CandidateHeap` even past hold expiry.
            for _ in 0..140 {
                assert_eq!(
                    gauged.observe(regime::ChuzrArm::LinearScan, 512, 512, 0),
                    regime::Transition::Kept
                );
                assert!(!gauged.is_ranked());
            }

            // Large `listed > 1024` with expensive scan lets `Probe(CandidateHeap)` run and win
            // even when the first heap probe pays a one-time restage+heapify `built` cost.
            for step in 0..270 {
                let arm = if gauged.is_ranked() {
                    regime::ChuzrArm::CandidateHeap
                } else {
                    regime::ChuzrArm::LinearScan
                };
                let (work, built) = if gauged.is_ranked() {
                    (100, if step % 64 == 0 { 12_000 } else { 0 })
                } else {
                    (4_000, 0)
                };
                let _ = gauged.observe(arm, 4_000, work, built);
            }
            assert!(gauged.is_ranked());

            // When scan work beats heap work cleanly on later probes, transitioning back signals
            // `Transition::LeftHeap`.
            let mut left_heap = false;
            for _ in 0..300 {
                let arm = if gauged.is_ranked() {
                    regime::ChuzrArm::CandidateHeap
                } else {
                    regime::ChuzrArm::LinearScan
                };
                let work = if gauged.is_ranked() { 5_000 } else { 50 };
                if gauged.observe(arm, 4_000, work, 0) == regime::Transition::LeftHeap {
                    left_heap = true;
                    break;
                }
            }
            assert!(left_heap);

            // `Chuzr::Ranked` stays unconditionally ranked.
            let mut ranked = regime::Regime::new(crate::policy::Chuzr::Ranked);
            assert!(ranked.is_ranked());
            assert_eq!(
                ranked.observe(regime::ChuzrArm::CandidateHeap, 10, 10_000, 0),
                regime::Transition::Kept
            );
            assert!(ranked.is_ranked());
        }

        #[test]
        fn shortlist_retains_tied_top_candidates_across_limit_and_matches_full_scan() {
            use crate::dual::devex::weight;
            use crate::dual::pricing;
            use crate::model::{builder, fixture, row};
            use crate::scale;
            use crate::sparse::scattered;
            use crate::state::{self, domain};

            let total_rows = 512_u32;
            for tied_count in [1_u32, 2, 16, 64, 128] {
                let mut b = builder::Builder::new();
                let mut obj = Vec::new();
                for idx in 0..total_rows {
                    let x = b.column(fixture::bounds(0, 10)).unwrap();
                    obj.push((x, 1));
                    let rhs = if idx < tied_count { 10 } else { 2 };
                    b.row(fixture::terms([(x, 1)]), row::Range::AtLeast(rhs))
                        .unwrap();
                }
                let (b, _) = b.objective(fixture::terms(obj)).unwrap();
                let model = b.build();
                let scaling = scale::Scaling::new(&model);
                let mut st = state::State::slack(&model, &scaling);
                let mut sel = selection::Selection::new(total_rows, crate::policy::Chuzr::Gauged);
                let weights = weight::Weights::new((total_rows, total_rows), pricing::Mode::Dse);
                let allowance = domain::Allowance::Loose(1e-7);

                let first = sel
                    .choose(&st, &weights, allowance, |_| false)
                    .unwrap()
                    .unwrap();
                let expected_first = sel
                    .best_choice(&st, &weights, allowance, |_| false)
                    .unwrap()
                    .map(selection::Choice::leaving)
                    .unwrap();
                assert_eq!(first, expected_first);

                // Make the chosen basic row feasible (`x_B -= (-10.0)`) and mark it dirty so the
                // shortlist checks it without a full 512-row scan.
                let mut delta = scattered::Scattered::new(total_rows);
                delta
                    .add(first.position, -10.0, scattered::Mode::Sparse)
                    .unwrap();
                delta.tidy();
                st.placement().follow(&delta).unwrap();
                sel.mark(first.position).unwrap();

                let _ = sel.take_examined();
                let second = sel
                    .choose(&st, &weights, allowance, |_| false)
                    .unwrap()
                    .unwrap();
                let expected_second = sel
                    .best_choice(&st, &weights, allowance, |_| false)
                    .unwrap()
                    .map(selection::Choice::leaving)
                    .unwrap();
                assert_eq!(second, expected_second, "tied_count={tied_count}");
                if tied_count > 1 {
                    assert!(
                        sel.take_examined() < u64::from(total_rows),
                        "expected shortlist hit for tied_count={tied_count}"
                    );
                }
            }
        }
    }
}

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
