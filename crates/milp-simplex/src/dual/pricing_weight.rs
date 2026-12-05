//! Dual steepest-edge weights and updates and dual Devex updates.
//!
//! Refreshes the leaving row's steepest-edge weight to ‖ρ_r‖² between BTRAN and PRICE (leaving Devex reference weights alone) and signals a CHUZR repick when carried weight was below `0.25 · ‖ρ_r‖²`; provenance so reference weights never pass as exact; divides before squaring in both updates (`w_i + κ_i(κ_i w_r − 2τ_i)`, `(w_r/α_rq)/α_rq`, and `κ_i(κ_i w_r)` under Devex) to avoid spurious overflow/underflow and cancellation; writes every weight through the one finite clamp so non-finite values reset to 1 instead of reaching the floor; load-time recompute only within REWEIGH_FACTOR_NNZ_BUDGET, charged to the next solve.
//!
//! # References
//!
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

mod tally {
    //! Clamp every pricing weight to one finite range (resetting non-finite weights to 1) and tally weight accuracy and Devex events for diagnostics, because no numerical update may poison row selection and every weight event must remain observable.

    use crate::counter;
    use crate::dual::pricing;
    use crate::tolerance;

    // The one range every weight write writes its weights in, from the floor to 2^1000. A finite
    // value outside it is moved to its nearer end; a non-finite one becomes 1, the slack basis's
    // weight, which leaves its row neither the most attractive nor hidden. A NaN must not reach the
    // floor, as a bare max would take it there and make its row the most attractive of all.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(super) struct Clamp {
        floor: f64,
    }

    impl Clamp {
        pub(super) fn new(floor: f64) -> Clamp {
            let floor = if floor.is_finite() && floor > 0.0 {
                floor.min(tolerance::WEIGHT_CEILING)
            } else {
                tolerance::DSE_WEIGHT_FLOOR
            };

            Clamp { floor }
        }

        pub(super) fn floor(self) -> f64 {
            self.floor
        }

        pub(super) fn weight(self, value: f64, tally: &mut Tally) -> f64 {
            if !value.is_finite() {
                tally.reset_non_finite();
                return 1.0_f64.max(self.floor).min(tolerance::WEIGHT_CEILING);
            }
            if value < self.floor {
                tally.clamped();
                return self.floor;
            }
            if value > tolerance::WEIGHT_CEILING {
                tally.clamped();
                return tolerance::WEIGHT_CEILING;
            }
            value
        }
    }

    // What the weights measured about themselves since they were last taken: the values the update
    // computed and where they hit the floor, the leaving row's weight error and its direction, what
    // the clamp did, and what the Devex weights read, how often they were used, restarted and
    // switched to and from.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) struct Tally {
        updated: u64,
        floor_binds: u64,
        nan: u64,
        infinite: u64,
        above_ceiling: u64,
        refresh: u64,
        clamped: u64,
        non_finite_reset: u64,
        leaving_low: u64,
        leaving_high: u64,
        devex: u64,
        devex_pivots: u64,
        framework_starts: u64,
        devex_switches: u64,
        dse_switches: u64,
        recalls: u64,
        leaving_error: counter::Histogram,
    }

    impl Tally {
        // One weight the update computed, before the floor or any bound.
        pub(super) fn updated(&mut self, weight: f64, floor: f64) {
            self.updated = self.updated.saturating_add(1);
            if weight.is_nan() {
                self.nan = self.nan.saturating_add(1);
            } else if weight.is_infinite() {
                self.infinite = self.infinite.saturating_add(1);
            } else if weight < floor {
                self.floor_binds = self.floor_binds.saturating_add(1);
            } else if weight > tolerance::WEIGHT_CEILING {
                self.above_ceiling = self.above_ceiling.saturating_add(1);
            }
        }

        // The carried weight against the exact one, from a sum over `entries` entries.
        pub(super) fn refreshed(
            &mut self,
            carried: f64,
            exact: f64,
            entries: usize,
            estimate: Estimate,
        ) {
            self.refresh = self
                .refresh
                .saturating_add(u64::try_from(entries).unwrap_or(u64::MAX));
            self.leaving_error.record((carried - exact).abs() / exact);
            match estimate {
                Estimate::Low => self.leaving_low = self.leaving_low.saturating_add(1),
                Estimate::Close => {}
                Estimate::High => self.leaving_high = self.leaving_high.saturating_add(1),
            }
        }

        // Entries of the priced row a framework check read.
        pub(super) fn referenced(&mut self, entries: u64) {
            self.devex = self.devex.saturating_add(entries);
        }

        // A framework started afresh, writing `entries` weights and members.
        pub(super) fn restarted(&mut self, entries: u64) {
            self.devex = self.devex.saturating_add(entries);
            self.framework_starts = self.framework_starts.saturating_add(1);
        }

        pub(super) fn devex_pivot(&mut self) {
            self.devex_pivots = self.devex_pivots.saturating_add(1);
        }

        pub(super) fn switched(&mut self, mode: pricing::Mode) {
            match mode {
                pricing::Mode::Devex => self.devex_switches = self.devex_switches.saturating_add(1),
                pricing::Mode::Dse => self.dse_switches = self.dse_switches.saturating_add(1),
            }
        }

        pub(super) fn recalled(&mut self) {
            self.recalls = self.recalls.saturating_add(1);
        }

        pub(super) fn drain_into(&mut self, diagnostics: &mut counter::Diagnostics) {
            let tally = std::mem::take(self);
            let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
            add(&mut diagnostics.dse_update, tally.updated);
            add(&mut diagnostics.floor_binds, tally.floor_binds);
            add(&mut diagnostics.nan_weights, tally.nan);
            add(&mut diagnostics.infinite_weights, tally.infinite);
            add(&mut diagnostics.above_ceiling, tally.above_ceiling);
            add(&mut diagnostics.refresh, tally.refresh);
            add(&mut diagnostics.clamped, tally.clamped);
            add(&mut diagnostics.non_finite_reset, tally.non_finite_reset);
            add(&mut diagnostics.leaving_low, tally.leaving_low);
            add(&mut diagnostics.leaving_high, tally.leaving_high);
            add(&mut diagnostics.devex, tally.devex);
            add(&mut diagnostics.devex_pivots, tally.devex_pivots);
            add(&mut diagnostics.framework_starts, tally.framework_starts);
            add(&mut diagnostics.devex_switches, tally.devex_switches);
            add(&mut diagnostics.dse_switches, tally.dse_switches);
            add(&mut diagnostics.devex_recalls, tally.recalls);
            diagnostics.leaving_error.absorb(&tally.leaving_error);
        }

        // A finite weight the clamp moved to the floor or the ceiling.
        fn clamped(&mut self) {
            self.clamped = self.clamped.saturating_add(1);
        }

        // A non-finite weight the clamp wrote as 1.
        fn reset_non_finite(&mut self) {
            self.non_finite_reset = self.non_finite_reset.saturating_add(1);
        }
    }

    // How a leaving row's carried weight compared with the exact ‖ρ_r‖² its BTRAN gave.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Estimate {
        // At most `weight_low` (by default half) times the exact weight: the row looked better than
        // it is.
        Low,
        Close,
        // At least `weight_high` (by default seventeen) times the exact weight: the row was hidden.
        High,
    }

    impl Estimate {
        pub(super) fn of(carried: f64, exact: f64, tolerances: tolerance::Pricing) -> Estimate {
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

use std::ops::Range;

use crate::counter;
use crate::dual::{inverse, iteration, pricing, pricing_devex as devex, workspace};
use crate::index::Key as _;
use crate::sparse::scattered;
use crate::state::partition;
use crate::{basis, index, invariant, tolerance};

// Dual steepest-edge weights per basis position, which depend on B alone, so bound changes
// leave them exact; whether pivots update them as steepest-edge or Devex weights and the
// framework the latter are measured in, where they came from, and whether a recall has left
// them due to be weighed afresh. Every Devex pivot makes them reference weights. They only steer
// CHUZR: no bound or certificate reads them, and `edge_weight` shows them only while they are
// exact.
#[derive(Debug, PartialEq)]
pub(crate) struct Weights {
    values: index::Vec<index::Position, f64>,
    devex: devex::Devex,
    provenance: Provenance,
    pending: Pending,
    keys: Keys,
    tally: tally::Tally,
}

impl Weights {
    pub(crate) fn new((rows, structurals): (u32, u32), mode: pricing::Mode) -> Weights {
        let mut values = index::Vec::new();
        values.fill(rows, 1.0);

        Weights {
            values,
            devex: devex::Devex::new(mode, structurals),
            provenance: Provenance::Exact,
            pending: Pending::Nothing,
            keys: Keys::Outdated,
            tally: tally::Tally::default(),
        }
    }

    pub(crate) fn values(&self) -> &[f64] {
        self.values.values()
    }

    pub(crate) fn get(&self, position: index::Position) -> Result<f64, invariant::Error> {
        self.values
            .get(position)
            .copied()
            .ok_or(invariant::Error { at: "weights::get" })
    }

    pub(crate) fn count(&self) -> u32 {
        self.values.count()
    }

    pub(crate) fn provenance(&self) -> Provenance {
        self.provenance
    }

    pub(crate) fn pending(&self) -> Pending {
        self.pending
    }

    pub(crate) fn mode(&self) -> pricing::Mode {
        self.devex.mode()
    }

    pub(crate) fn mark_unweighed(&mut self) {
        self.provenance = Provenance::Unweighed;
        self.devex.adopt(Provenance::Unweighed, self.count());
    }

    // Whether every weight was written since the last call.
    pub(crate) fn take_rewritten(&mut self) -> bool {
        std::mem::take(&mut self.keys) == Keys::Outdated
    }

    pub(crate) fn switch(&mut self, mode: pricing::Mode) {
        self.tally.switched(mode);
        self.devex.switch(mode, self.provenance, self.count());
    }

    // Steepest edge recalled from Devex weights, which the next pivot weighs afresh.
    pub(crate) fn recall(&mut self) {
        self.tally.recalled();
        self.switch(pricing::Mode::Dse);
        self.pending = Pending::Reweigh;
    }

    pub(crate) fn mark_exact(&mut self) {
        self.provenance = Provenance::Exact;
        self.devex.adopt(Provenance::Exact, self.count());
    }

    // Schedules exact steepest-edge reweighing when weights are already in DSE mode with
    // non-exact provenance, without recording another mode switch.
    pub(crate) fn schedule_reweigh(&mut self) {
        self.pending = Pending::Reweigh;
    }

    // Under Devex weights, the leaving row's weight against its framework; a new framework
    // starts every weight at 1. Returns the reset work if a framework restart occurred.
    pub(crate) fn check(
        &mut self,
        position: index::Position,
        partition: &partition::Partition,
        row: &scattered::Scattered<index::Var>,
        factor: f64,
    ) -> Result<u64, invariant::Error> {
        if self.mode() != pricing::Mode::Devex {
            return Ok(0);
        }
        let leaving = (self.get(position)?, partition.basic_at(position)?);
        let check = self
            .devex
            .check(leaving, partition, row, (factor, self.count()))?;
        self.tally.referenced(check.read());
        if let devex::Check::Restarted { written, .. } = check {
            self.values.values_mut().fill(1.0);
            self.provenance = Provenance::Reference;
            self.keys = Keys::Outdated;
            let reset_work = written.saturating_add(u64::from(self.count()));
            self.tally.restarted(reset_work);
            return Ok(reset_work);
        }
        Ok(0)
    }

    // The weight of a position, while the weights estimate the steepest-edge norms.
    pub(crate) fn edge_weight(&self, slot: usize) -> Option<f64> {
        match self.provenance {
            Provenance::Exact => self.values().get(slot).copied(),
            Provenance::Unweighed | Provenance::Reference => None,
        }
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter::Diagnostics) {
        self.tally.drain_into(diagnostics);
    }

    // The leaving row's carried weight against ‖ρ_r‖², summed as `reweigh` sums it, so the two
    // give the same bits. Under steepest edge the exact weight replaces the carried one at once,
    // through the clamp, so a row that fails to pivot keeps it too and the update spreads it to
    // every other weight; severe underestimation (`carried < 0.25 * exact`) returns
    // `Refresh::Repick` so CHUZR can re-select a better leaving row. Under Devex the carried
    // weight is a reference weight and stays.
    pub(crate) fn refresh(
        &mut self,
        position: index::Position,
        rho: &scattered::Scattered<index::Row>,
        tolerances: tolerance::Pricing,
    ) -> Result<(Refresh, WeightDrift), invariant::Error> {
        let carried = self.values.get(position).copied().ok_or(invariant::Error {
            at: "weights::refresh",
        })?;
        let exact = Weights::norm_squared(rho);
        let estimate = tally::Estimate::of(carried, exact, tolerances);
        self.tally.refreshed(carried, exact, rho.count(), estimate);
        let drift = match estimate {
            tally::Estimate::Close => WeightDrift::Close,
            tally::Estimate::Low | tally::Estimate::High => WeightDrift::Drifted,
        };
        if self.mode() == pricing::Mode::Dse {
            let refreshed =
                tally::Clamp::new(tolerances.dse_weight_floor).weight(exact, &mut self.tally);
            *self.values.get_mut(position).ok_or(invariant::Error {
                at: "weights::refresh",
            })? = refreshed;
            if exact.is_finite()
                && carried < tolerance::WEIGHT_REPICK_RATIO * exact
                && refreshed > carried
            {
                return Ok((Refresh::Repick, drift));
            }
        }
        Ok((Refresh::Keep, drift))
    }

    // Weighs every position exactly where steepest edge was recalled from Devex weights, whose
    // guard has weighed the cost.
    pub(crate) fn renew(
        &mut self,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        tolerances: tolerance::Pricing,
    ) -> Result<iteration::Work, invariant::Error> {
        if std::mem::take(&mut self.pending) == Pending::Reweigh {
            return self.reweigh(
                0..self.count(),
                inverse,
                workspace,
                tolerances.dse_weight_floor,
            );
        }
        Ok(iteration::Work::NONE)
    }

    // `leaving` gave its place to `entering` at a pivot under Devex weights.
    pub(crate) fn exchanged(
        &mut self,
        leaving: index::Var,
        entering: index::Var,
    ) -> Result<(), invariant::Error> {
        self.devex.exchanged(leaving, entering)
    }

    // A repaired factor's position; the basis changed other than by a pivot.
    pub(crate) fn reset(&mut self, position: index::Position) -> Result<(), invariant::Error> {
        self.devex.lose();
        *self.values.get_mut(position).ok_or(invariant::Error {
            at: "weights::reset",
        })? = 1.0;
        Ok(())
    }

    // A new position, after every other.
    pub(crate) fn append(&mut self, weight: f64) -> index::Position {
        self.devex.append();
        self.values.push(weight)
    }

    // A snapshot taken before rows were appended carries fewer weights than there are positions,
    // and those it carries are still exact: the appended rows' logicals are basic, so B⁻¹ keeps
    // every old row.
    pub(crate) fn load(&mut self, carried: Option<&basis::Carried>) -> pricing::Coverage {
        let weights = carried.map_or(&[][..], basis::Carried::weights);
        let mut count: u32 = 0;
        for (slot, &weight) in self.values.values_mut().iter_mut().zip(weights) {
            *slot = weight;
            count = count.saturating_add(1);
        }
        self.provenance = match carried {
            Some(carried) if count > 0 => carried.provenance(),
            _ => Provenance::Unweighed,
        };

        let coverage = match count {
            0 => {
                self.values.values_mut().fill(1.0);
                pricing::Coverage::None
            }
            count if count == self.count() => pricing::Coverage::All,
            count => pricing::Coverage::Prefix(count),
        };
        self.devex.adopt(self.provenance, self.count());
        // A reweigh recalled for the weights the load replaced is no longer due.
        self.pending = Pending::Nothing;
        self.keys = Keys::Outdated;
        coverage
    }

    // w_i = ‖e_iᵀB⁻¹‖², one BTRAN per position. Every position weighed makes them exact again.
    pub(crate) fn reweigh(
        &mut self,
        slots: Range<u32>,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<iteration::Work, invariant::Error> {
        let work = iteration::Work::reweigh(slots.end.saturating_sub(slots.start));
        self.keys = Keys::Outdated;
        if slots.start == 0 && slots.end == self.count() {
            self.provenance = Provenance::Exact;
            self.devex.adopt(self.provenance, self.count());
        }

        for slot in slots {
            self.weigh(index::Position::from_slot(slot), inverse, workspace, floor)?;
        }
        Ok(work)
    }

    // The listed positions only, one BTRAN each, leaving where the weights came from as it was:
    // the positions a load's carried weights name as no longer estimating their norms.
    pub(crate) fn reweigh_listed(
        &mut self,
        positions: &[index::Position],
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<iteration::Work, invariant::Error> {
        let work = iteration::Work::reweigh(u32::try_from(positions.len()).unwrap_or(u32::MAX));
        self.keys = Keys::Outdated;

        for &position in positions {
            self.weigh(position, inverse, workspace, floor)?;
        }
        Ok(work)
    }

    // Weights saved at a clean factorisation, with where they came from then: the values in
    // use since may be of another kind. Exact ones end a reweigh a recall left due.
    pub(crate) fn restore(
        &mut self,
        (weights, provenance): (&[f64], Provenance),
    ) -> Result<(), invariant::Error> {
        if weights.len() != self.values().len() {
            return Err(invariant::Error {
                at: "weights::restore",
            });
        }

        self.values.values_mut().copy_from_slice(weights);
        self.provenance = provenance;
        self.keys = Keys::Outdated;
        if provenance == Provenance::Exact {
            self.pending = Pending::Nothing;
        }
        self.devex.lose();
        Ok(())
    }

    // Carried across the basis change as steepest-edge weights, or as Devex weights, which read
    // no τ.
    pub(crate) fn update(
        &mut self,
        update: Update,
        column: &scattered::Scattered<index::Position>,
        tau: &scattered::Scattered<index::Position>,
        tolerances: tolerance::Pricing,
    ) -> Result<(), invariant::Error> {
        let clamp = tally::Clamp::new(tolerances.dse_weight_floor);
        if self.mode() == pricing::Mode::Devex {
            self.provenance = Provenance::Reference;
            self.tally.devex_pivot();
            return update.devex(&mut self.values, column, clamp, &mut self.tally);
        }
        update.carried(&mut self.values, column, tau, clamp, &mut self.tally)
    }

    fn norm_squared(rho: &scattered::Scattered<index::Row>) -> f64 {
        rho.entries().map(|(_, value)| value * value).sum::<f64>()
    }

    fn weigh(
        &mut self,
        position: index::Position,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<(), invariant::Error> {
        workspace.btran_unit(inverse, position)?;

        let weight = Weights::norm_squared(workspace.rho());
        let clamped = tally::Clamp::new(floor).weight(weight, &mut self.tally);
        *self.values.get_mut(position).ok_or(invariant::Error {
            at: "weights::reweigh",
        })? = clamped;
        Ok(())
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Weights {
    fn clone(&self) -> Weights {
        Weights {
            values: self.values.clone(),
            devex: self.devex.clone(),
            provenance: self.provenance,
            pending: self.pending,
            keys: self.keys,
            tally: self.tally,
        }
    }

    fn clone_from(&mut self, source: &Weights) {
        self.values.clone_from(&source.values);
        self.devex.clone_from(&source.devex);
        self.provenance = source.provenance;
        self.pending = source.pending;
        self.keys = source.keys;
        self.tally = source.tally;
    }
}

// One basis change as the steepest-edge update sees it: the leaving position and the pivot α_rq
// from the FTRAN. With κ_i = α_iq / α_rq and τ = B⁻¹ρ_r, each weight w_i of a position in α_q's
// pattern is carried to the new basis, and the leaving position's to the entering variable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Update {
    leaving: index::Position,
    pivot: f64,
}

impl Update {
    pub(crate) fn new(leaving: index::Position, pivot: f64) -> Update {
        Update { leaving, pivot }
    }

    // w_i + κ_i(κ_i·w_r − 2τ_i) and (w_r/α_rq)/α_rq, dividing before squaring so extreme
    // magnitudes do not overflow or underflow spuriously and cancelling the two update terms
    // before adding w_i. Each write goes through the clamp so every weight stays finite and in
    // range and a NaN never reaches the floor.
    fn carried(
        &self,
        weights: &mut index::Vec<index::Position, f64>,
        column: &scattered::Scattered<index::Position>,
        tau: &scattered::Scattered<index::Position>,
        clamp: tally::Clamp,
        tally: &mut tally::Tally,
    ) -> Result<(), invariant::Error> {
        let missing = invariant::Error {
            at: "update::carried",
        };
        let row = *weights.get(self.leaving).ok_or(missing)?;

        for (position, alpha) in column.entries() {
            if position == self.leaving {
                continue;
            }

            let kappa = alpha / self.pivot;
            let tau = tau.value(position).ok_or(missing)?;
            let weight = weights.get_mut(position).ok_or(missing)?;
            let updated = *weight + kappa * (kappa * row - 2.0 * tau);
            tally.updated(updated, clamp.floor());
            *weight = clamp.weight(updated, tally);
        }

        let updated = (row / self.pivot) / self.pivot;
        tally.updated(updated, clamp.floor());
        *weights.get_mut(self.leaving).ok_or(missing)? = clamp.weight(updated, tally);
        Ok(())
    }

    // The Devex reference weights: max(w_i, κ_i(κ_i·w_r)) and max((w_r/α_rq)/α_rq, 1), the bound
    // the carried form's last term sets with the weight in place of the norm, so no τ is read.
    // Each goes through the clamp, so a weight stays finite and a NaN cannot reach the floor.
    fn devex(
        &self,
        weights: &mut index::Vec<index::Position, f64>,
        column: &scattered::Scattered<index::Position>,
        clamp: tally::Clamp,
        tally: &mut tally::Tally,
    ) -> Result<(), invariant::Error> {
        let missing = invariant::Error {
            at: "update::devex",
        };
        let row = *weights.get(self.leaving).ok_or(missing)?;

        for (position, alpha) in column.entries() {
            if position == self.leaving {
                continue;
            }

            let kappa = alpha / self.pivot;
            let weight = weights.get_mut(position).ok_or(missing)?;
            let candidate = kappa * (kappa * row);
            let updated = if candidate.is_finite() {
                weight.max(candidate)
            } else {
                candidate
            };
            tally.updated(updated, clamp.floor());
            *weight = clamp.weight(updated, tally);
        }

        let leaving = (row / self.pivot) / self.pivot;
        let updated = if leaving.is_finite() {
            leaving.max(1.0)
        } else {
            leaving
        };
        tally.updated(updated, clamp.floor());
        *weights.get_mut(self.leaving).ok_or(missing)? = clamp.weight(updated, tally);
        Ok(())
    }
}

// Whether refreshing a leaving row's DSE weight revealed severe underestimation that warrants
// re-running CHUZR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refresh {
    Keep,
    Repick,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WeightDrift {
    Close,
    Drifted,
}

// Where the weights came from. Exact weights were derived from the basis, by recomputation or
// by updates carried from a recomputation or the slack basis, and estimate the steepest-edge
// norms. Unweighed and reference weights still steer CHUZR, but say nothing about the norms
// until every position is weighed again. Unweighed weights are the 1s a load leaves on a basis
// too large to weigh exactly, which a snapshot keeps as it always has; reference weights are
// whatever a Devex pivot or framework start leaves, which a snapshot drops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Provenance {
    #[default]
    Exact,
    Unweighed,
    Reference,
}

// Whether the weights are due to be weighed afresh at the top of the next pivot, before CHUZR
// reads them: steepest edge recalled from Devex weights needs norms, not reference weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Pending {
    #[default]
    Nothing,
    Reweigh,
}

// Whether the weights were written wholesale since CHUZR last ranked its rows by them, so that
// every listed row is to be keyed again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Keys {
    #[default]
    Current,
    Outdated,
}

#[cfg(test)]
mod tests {
    mod update {
        use crate::counter;
        use crate::dual::{pricing, pricing_weight as weight};
        use crate::index;
        use crate::index::Key as _;
        use crate::sparse::scattered;
        use crate::tolerance;

        fn column(entries: &[(u32, f64)]) -> scattered::Scattered<index::Position> {
            let mut column = scattered::Scattered::new(4);
            for &(slot, value) in entries {
                column
                    .add(
                        index::Position::from_slot(slot),
                        value,
                        scattered::Mode::Sparse,
                    )
                    .unwrap();
            }
            column
        }

        // A Devex pivot raises each weight in α_q's pattern to κ_i²w_r where that is larger, gives the
        // entering variable max(w_r/α_rq², 1), reads no τ, and leaves reference weights behind.
        #[test]
        fn a_devex_pivot_takes_the_larger_weight_and_never_reads_tau() {
            let tolerances = tolerance::Tolerances::default().pricing;
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Devex);
            let pivot = index::Position::from_slot(0);
            let alpha = column(&[(0, 0.5), (1, 4.0), (2, 0.25), (3, 1e300)]);
            let stale = column(&[(1, f64::NAN), (2, f64::NAN)]);

            weights
                .update(weight::Update::new(pivot, 0.5), &alpha, &stale, tolerances)
                .unwrap();

            // w_r = 1 and α_rq = 0.5: κ = 8, 0.5 and 2e300, the last of which overflows and is written
            // as the clamp writes a non-finite weight.
            assert_eq!(weights.values(), &[4.0, 64.0, 1.0, 1.0]);
            assert_eq!(weights.provenance(), weight::Provenance::Reference);
            assert_eq!(weights.edge_weight(0), None);
        }

        #[test]
        fn under_steepest_edge_the_mode_leaves_the_update_as_it_was() {
            let tolerances = tolerance::Tolerances::default().pricing;
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
            let pivot = index::Position::from_slot(0);
            let alpha = column(&[(0, 0.5), (1, 4.0)]);
            let tau = column(&[(0, 1.0), (1, 2.0)]);

            weights
                .update(weight::Update::new(pivot, 0.5), &alpha, &tau, tolerances)
                .unwrap();

            // 1 − 2·8·2 + 64·1 = 33, and 1/0.25 = 4.
            assert_eq!(weights.values(), &[4.0, 33.0, 1.0, 1.0]);
            assert_eq!(weights.provenance(), weight::Provenance::Exact);
        }

        // Weights saved at a clean factorisation come back with where they came from: Devex weights
        // restored over exact ones are no norms, and exact ones restored over Devex weights are.
        #[test]
        fn restored_weights_keep_the_provenance_they_were_saved_with() {
            let tolerances = tolerance::Tolerances::default().pricing;
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Devex);
            let exact = (weights.values().to_vec(), weights.provenance());
            weights
                .update(
                    weight::Update::new(index::Position::from_slot(0), 0.5),
                    &column(&[(0, 0.5), (1, 4.0)]),
                    &column(&[]),
                    tolerances,
                )
                .unwrap();
            let devex = (weights.values().to_vec(), weights.provenance());

            weights.restore((&exact.0, exact.1)).unwrap();
            assert_eq!(weights.edge_weight(1), Some(1.0));
            weights.restore((&devex.0, devex.1)).unwrap();
            assert_eq!(weights.edge_weight(1), None);
        }

        fn diagnostics(weights: &mut weight::Weights) -> counter::Diagnostics {
            let mut diagnostics = counter::Diagnostics::default();
            weights.drain_into(&mut diagnostics);
            diagnostics
        }

        // Dividing before squaring and factoring κ_i avoids spurious overflow and underflow when alpha,
        // pivot, row weight and tau carry extreme magnitudes that cancel or balance.
        #[test]
        fn carried_update_divides_before_squaring_and_avoids_spurious_overflow_or_underflow() {
            let tolerances = tolerance::Tolerances::default().pricing;
            let pivot = index::Position::from_slot(0);

            // Matching extreme scales: κ_i = 1 regardless of whether |alpha| = |pivot| is 1e200, 1e-200 or
            // f64::MAX.
            for scale in [1e200, 1e-200, f64::MAX] {
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
                let alpha = column(&[(0, scale), (1, scale)]);
                let tau = column(&[(0, 0.0), (1, 0.0)]);
                weights
                    .update(weight::Update::new(pivot, scale), &alpha, &tau, tolerances)
                    .unwrap();
                assert_eq!(weights.values().get(1).copied(), Some(2.0));
                assert!(weights.values().iter().all(|w| w.is_finite() && *w > 0.0));
            }

            // κ_i = 1e200 with w_r = 1e-200: κ_i² would overflow to +Inf, whereas κ_i * (κ_i * w_r) =
            // 1e200 * 1.0 = 1e200 stays exact and finite. At the leaving position, (w_r / pivot) / pivot
            // with w_r = 1e-200 and pivot = 1e-200 gives 1e200 instead of dividing by underflowed 0.0.
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
            weights
                .restore((&[1e-200, 1.0, 1.0, 1.0], weight::Provenance::Exact))
                .unwrap();
            let alpha = column(&[(0, 1e-200), (1, 1.0), (2, 1e-200)]);
            let tau = column(&[(0, 0.0), (1, 0.0), (2, 0.0)]);
            weights
                .update(weight::Update::new(pivot, 1e-200), &alpha, &tau, tolerances)
                .unwrap();
            assert_eq!(weights.values().first().copied(), Some(1e200));
            assert_eq!(weights.values().get(1).copied(), Some(1e200));
            assert_eq!(weights.values().get(2).copied(), Some(1.0));

            // Leaving position with w_r = f64::MAX and pivot = 1e155: pivot² overflows to +Inf, whereas
            // (w_r / pivot) / pivot stays finite and accurate instead of collapsing to the floor.
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
            weights
                .restore((&[f64::MAX, 1.0, 1.0, 1.0], weight::Provenance::Exact))
                .unwrap();
            let alpha = column(&[(0, 1e155)]);
            let tau = column(&[(0, 0.0)]);
            weights
                .update(weight::Update::new(pivot, 1e155), &alpha, &tau, tolerances)
                .unwrap();
            let expected = (f64::MAX / 1e155) / 1e155;
            assert_eq!(weights.values().first().copied(), Some(expected));
            assert!(expected > tolerances.dse_weight_floor);

            // Near-cancelling huge terms: κ = 1e200, w_r = 1.0, τ = 0.5e200. The naive form computes
            // -Inf + Inf = NaN (which `.max(floor)` turned into 1e-4); the factored form cancels κ*w_r - 2τ
            // to 0.0 before multiplying by κ, keeping w_i = 1.0 exact.
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
            let alpha = column(&[(0, 1.0), (1, 1e200)]);
            let tau = column(&[(0, 0.0), (1, 0.5e200)]);
            weights
                .update(weight::Update::new(pivot, 1.0), &alpha, &tau, tolerances)
                .unwrap();
            assert_eq!(weights.values().get(1).copied(), Some(1.0));
        }

        // Overflowing ratios, non-finite intermediates and near-zero pivots never leave a NaN, an infinity
        // or a bogus floor weight: non-finite values reset to 1, finite values above the ceiling clamp to
        // WEIGHT_CEILING and finite values below the floor clamp to the floor.
        #[test]
        fn carried_update_clamps_overflow_and_resets_non_finite_without_hitting_floor() {
            let tolerances = tolerance::Tolerances::default().pricing;
            let floor = tolerances.dse_weight_floor;
            let pivot = index::Position::from_slot(0);

            // Position 1: huge product (1e200 * 2e200 = +Inf) -> non-finite reset to 1.0.
            // Position 2: finite above ceiling (2 * 1e152² = 2e304 > 2^1000) -> clamped to WEIGHT_CEILING.
            // Position 3: NaN from +Inf - +Inf (w_r = 2.0, alpha = f64::MAX, tau = f64::MAX) -> reset to 1.0, NOT floor.
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
            weights
                .restore((&[2.0, 1.0, 1.0, 1.0], weight::Provenance::Exact))
                .unwrap();
            let alpha = column(&[(0, 1.0), (1, 1e200), (2, 1e152), (3, f64::MAX)]);
            let tau = column(&[(0, 0.0), (1, 0.0), (2, 0.0), (3, f64::MAX)]);
            weights
                .update(weight::Update::new(pivot, 1.0), &alpha, &tau, tolerances)
                .unwrap();
            assert_eq!(
                weights.values(),
                &[2.0, 1.0, tolerance::WEIGHT_CEILING, 1.0]
            );
            let diag = diagnostics(&mut weights);
            assert_eq!(
                (
                    diag.nan_weights,
                    diag.infinite_weights,
                    diag.above_ceiling,
                    diag.non_finite_reset,
                    diag.clamped,
                ),
                (1, 1, 1, 2, 1)
            );

            // Near-zero pivot (f64::MIN_POSITIVE and 1e-200) and degenerate zero pivot: every weight stays
            // finite and in [floor, WEIGHT_CEILING].
            for tiny in [1e-200, f64::MIN_POSITIVE, 0.0] {
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
                let alpha = column(&[(0, tiny), (1, 1e200), (2, -1e200), (3, f64::MAX)]);
                let tau = column(&[(0, 0.0), (1, 1e200), (2, -1e200), (3, f64::MAX)]);
                weights
                    .update(weight::Update::new(pivot, tiny), &alpha, &tau, tolerances)
                    .unwrap();
                for &w in weights.values() {
                    assert!(
                        w.is_finite() && (floor..=tolerance::WEIGHT_CEILING).contains(&w),
                        "tiny pivot {tiny:e} left out-of-range weight {w}"
                    );
                }
            }

            // Large positive tau driving the finite update negative clamps to the floor, not 1.0.
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
            let alpha = column(&[(0, 1.0), (1, 1.0)]);
            let tau = column(&[(0, 0.0), (1, 100.0)]);
            weights
                .update(weight::Update::new(pivot, 1.0), &alpha, &tau, tolerances)
                .unwrap();
            assert_eq!(weights.values().get(1).copied(), Some(floor));
            let diag = diagnostics(&mut weights);
            assert_eq!(
                (diag.floor_binds, diag.clamped, diag.non_finite_reset),
                (1, 1, 0)
            );
        }

        // Devex updates divide before squaring as well and never leave a non-finite weight.
        #[test]
        fn devex_update_divides_before_squaring_and_stays_finite_on_extremes() {
            let tolerances = tolerance::Tolerances::default().pricing;
            let floor = tolerances.dse_weight_floor;
            let pivot = index::Position::from_slot(0);

            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Devex);
            weights
                .restore((&[1e-200, 1.0, 1.0, 1.0], weight::Provenance::Reference))
                .unwrap();
            let alpha = column(&[(0, 1e-200), (1, 1.0)]);
            let empty = column(&[]);
            weights
                .update(
                    weight::Update::new(pivot, 1e-200),
                    &alpha,
                    &empty,
                    tolerances,
                )
                .unwrap();
            assert_eq!(weights.values().first().copied(), Some(1e200));
            assert_eq!(weights.values().get(1).copied(), Some(1e200));

            for tiny in [f64::MIN_POSITIVE, 0.0] {
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Devex);
                let alpha = column(&[(0, tiny), (1, 1e200), (2, f64::MAX), (3, 0.0)]);
                weights
                    .update(weight::Update::new(pivot, tiny), &alpha, &empty, tolerances)
                    .unwrap();
                for &w in weights.values() {
                    assert!(
                        w.is_finite() && (floor..=tolerance::WEIGHT_CEILING).contains(&w),
                        "devex tiny pivot {tiny:e} left out-of-range weight {w}"
                    );
                }
            }
        }

        // Exhaustive deterministic sweep over extreme magnitudes for both DSE and Devex updates: every
        // resulting weight is finite and within [floor, WEIGHT_CEILING].
        #[test]
        fn carried_and_devex_updates_always_produce_finite_in_range_weights() {
            let tolerances = tolerance::Tolerances::default().pricing;
            let floor = tolerances.dse_weight_floor;
            let pivot = index::Position::from_slot(0);
            let extremes = [
                0.0,
                -0.0,
                f64::from_bits(1),
                1e-308,
                f64::MIN_POSITIVE,
                1e-200,
                1e-155,
                1e-4,
                1.0,
                1e152,
                1e155,
                1e200,
                f64::MAX,
            ];
            let pivots = [
                0.0,
                -0.0,
                f64::from_bits(1),
                1e-308,
                f64::MIN_POSITIVE,
                -f64::MIN_POSITIVE,
                1e-200,
                -1e-200,
                1e-155,
                1e-4,
                1.0,
                1e152,
                1e155,
                1e200,
                f64::MAX,
                -f64::MAX,
            ];

            for mode in [pricing::Mode::Dse, pricing::Mode::Devex] {
                for &row in &extremes {
                    for &piv in &pivots {
                        for &a in &[
                            -0.0,
                            f64::from_bits(1),
                            1e-308,
                            1e-200,
                            1.0,
                            1e152,
                            1e200,
                            f64::MAX,
                            -1e200,
                        ] {
                            for &t in &[0.0, 1e-200, 0.5e200, 1e200, f64::MAX, -f64::MAX] {
                                let mut weights = weight::Weights::new((4, 0), mode);
                                weights
                                    .restore((
                                        &[row, 1.0, f64::MAX, floor],
                                        weight::Provenance::Exact,
                                    ))
                                    .unwrap();
                                let alpha = column(&[(0, piv), (1, a), (2, a), (3, -a)]);
                                let tau = column(&[(0, t), (1, t), (2, -t), (3, t)]);
                                weights
                                    .update(
                                        weight::Update::new(pivot, piv),
                                        &alpha,
                                        &tau,
                                        tolerances,
                                    )
                                    .unwrap();
                                for &w in weights.values() {
                                    assert!(
                                        w.is_finite()
                                            && w > 0.0
                                            && !w.is_sign_negative()
                                            && (floor..=tolerance::WEIGHT_CEILING).contains(&w),
                                        "mode={mode:?} row={row:e} piv={piv:e} a={a:e} t={t:e} -> {w}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    use crate::counter;
    use crate::dual::{pricing, pricing_weight as weight};
    use crate::index::Key as _;
    use crate::sparse::scattered;
    use crate::{basis, index, tolerance};

    // The default pricing tolerances with another weight floor.
    fn floored(floor: f64) -> tolerance::Pricing {
        tolerance::Pricing {
            dse_weight_floor: floor,
            ..tolerance::Tolerances::default().pricing
        }
    }

    #[test]
    fn the_clamp_sends_non_finite_values_to_one_and_finite_ones_to_its_range() {
        let clamp = weight::tally::Clamp::new(1e-4);
        let mut tally = weight::tally::Tally::default();

        assert_eq!(clamp.weight(f64::NAN, &mut tally), 1.0);
        assert_eq!(clamp.weight(f64::NEG_INFINITY, &mut tally), 1.0);
        assert_eq!(clamp.weight(0.0, &mut tally), 1e-4);
        assert_eq!(
            clamp.weight(f64::MAX, &mut tally),
            tolerance::WEIGHT_CEILING
        );
        assert_eq!(clamp.weight(3.5, &mut tally), 3.5);

        let mut diagnostics = counter::Diagnostics::default();
        tally.drain_into(&mut diagnostics);
        assert_eq!((diagnostics.non_finite_reset, diagnostics.clamped), (2, 2));

        for bad in [0.0, -0.0, -1.0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            let sanitized = weight::tally::Clamp::new(bad);
            assert_eq!(sanitized.floor(), tolerance::DSE_WEIGHT_FLOOR);
            assert_eq!(
                sanitized.weight(0.0, &mut tally),
                tolerance::DSE_WEIGHT_FLOOR
            );
            assert_eq!(sanitized.weight(f64::NAN, &mut tally), 1.0);
        }
        let capped = weight::tally::Clamp::new(f64::MAX);
        assert_eq!(capped.floor(), tolerance::WEIGHT_CEILING);
        assert_eq!(capped.weight(0.0, &mut tally), tolerance::WEIGHT_CEILING);
        assert_eq!(
            capped.weight(f64::NAN, &mut tally),
            tolerance::WEIGHT_CEILING
        );
    }

    #[test]
    fn an_estimate_names_the_direction_of_a_large_error() {
        assert_eq!(
            weight::tally::Estimate::of(0.5, 1.0, floored(1e-4)),
            weight::tally::Estimate::Low
        );
        assert_eq!(
            weight::tally::Estimate::of(0.51, 1.0, floored(1e-4)),
            weight::tally::Estimate::Close
        );
        assert_eq!(
            weight::tally::Estimate::of(16.9, 1.0, floored(1e-4)),
            weight::tally::Estimate::Close
        );
        assert_eq!(
            weight::tally::Estimate::of(17.0, 1.0, floored(1e-4)),
            weight::tally::Estimate::High
        );
    }

    #[test]
    fn reference_weights_have_no_edge_weight() {
        let mut weights = weight::Weights::new((2, 0), pricing::Mode::Dse);
        assert_eq!(weights.edge_weight(0), Some(1.0));
        let _ = weights.load(None);
        weights.mark_exact();
        assert_eq!(weights.provenance(), weight::Provenance::Exact);

        weights
            .restore((&[1.0, 1.0], weight::Provenance::Reference))
            .unwrap();
        assert_eq!(weights.edge_weight(0), None);
    }

    // The unit weights a load leaves on an unweighed basis are hidden, and a snapshot of
    // them stays unweighed when it is loaded.
    #[test]
    fn unweighed_loads_have_no_edge_weight() {
        let large = 64_u32;
        let units = || vec![1.0; usize::try_from(large).unwrap()].into_boxed_slice();
        let mut weights = weight::Weights::new((large, 0), pricing::Mode::Dse);
        let _ = weights.load(None);
        assert_eq!(weights.provenance(), weight::Provenance::Unweighed);
        assert_eq!(weights.edge_weight(0), None);
        assert_eq!(weights.values(), &units()[..]);

        let unweighed = basis::Carried::new(units(), weight::Provenance::Unweighed);
        let _ = weights.load(Some(&unweighed));
        assert_eq!(weights.edge_weight(0), None);
        let exact = basis::Carried::new(units(), weight::Provenance::Exact);
        let _ = weights.load(Some(&exact));
        assert_eq!(weights.edge_weight(0), Some(1.0));
    }

    fn rho(entries: &[(u32, f64)]) -> scattered::Scattered<index::Row> {
        let mut vector = scattered::Scattered::new(4);
        for &(slot, value) in entries {
            vector
                .add(index::Row::from_slot(slot), value, scattered::Mode::Sparse)
                .unwrap();
        }
        vector
    }

    // Under steepest edge, refresh writes the clamped exact ‖ρ_r‖² back over a drifted carried weight
    // and guards extreme or non-finite norms; under Devex, the weight is a reference weight and stays.
    #[test]
    fn refresh_writes_back_clamped_exact_norm_under_dse_and_leaves_devex_alone() {
        let tolerances = floored(1e-4);
        let pos0 = index::Position::from_slot(0);
        let pos1 = index::Position::from_slot(1);

        let mut dse = weight::Weights::new((4, 0), pricing::Mode::Dse);
        dse.restore((&[100.0, 0.01, 1.0, 1.0], weight::Provenance::Exact))
            .unwrap();
        let exact = rho(&[(0, 1.0), (1, 2.0)]);
        let _ = dse.refresh(pos0, &exact, tolerances).unwrap();
        let _ = dse.refresh(pos1, &exact, tolerances).unwrap();
        assert_eq!(dse.get(pos0).unwrap(), 5.0);
        assert_eq!(dse.get(pos1).unwrap(), 5.0);
        let mut diagnostics = counter::Diagnostics::default();
        dse.drain_into(&mut diagnostics);
        assert_eq!(diagnostics.leaving_high, 1);
        assert_eq!(diagnostics.leaving_low, 1);
        assert_eq!((diagnostics.clamped, diagnostics.non_finite_reset), (0, 0));

        // Extreme norms clamp cleanly to [floor, WEIGHT_CEILING] and reset overflow/NaN to 1.0.
        let tiny = rho(&[(0, 1e-200)]);
        let _ = dse.refresh(pos0, &tiny, tolerances).unwrap();
        assert_eq!(dse.get(pos0).unwrap(), tolerances.dse_weight_floor);

        let above_ceiling = rho(&[(0, 1e152)]);
        let _ = dse.refresh(pos0, &above_ceiling, tolerances).unwrap();
        assert_eq!(dse.get(pos0).unwrap(), tolerance::WEIGHT_CEILING);

        let overflow = rho(&[(0, 1e200)]);
        let _ = dse.refresh(pos0, &overflow, tolerances).unwrap();
        assert_eq!(dse.get(pos0).unwrap(), 1.0);

        let nan = rho(&[(0, f64::NAN)]);
        let _ = dse.refresh(pos0, &nan, tolerances).unwrap();
        assert_eq!(dse.get(pos0).unwrap(), 1.0);

        let mut extremes = counter::Diagnostics::default();
        dse.drain_into(&mut extremes);
        assert_eq!(extremes.clamped, 2);
        assert_eq!(extremes.non_finite_reset, 2);

        // Under Devex, refresh measures diagnostics only and never overwrites the reference weight.
        let mut devex = weight::Weights::new((4, 0), pricing::Mode::Devex);
        devex
            .restore((&[7.0, 9.0, 1.0, 1.0], weight::Provenance::Reference))
            .unwrap();
        assert_eq!(
            devex.refresh(pos0, &exact, tolerances).unwrap().0,
            weight::Refresh::Keep
        );
        assert_eq!(devex.get(pos0).unwrap(), 7.0);
    }

    // Severe underestimation (carried < 0.25 * exact) under DSE requests a CHUZR repick after writing
    // back the exact norm, while milder underestimation, exact matches, non-finite norms, and Devex
    // mode keep the current leaving row.
    #[test]
    fn refresh_requests_repick_only_on_severe_dse_underestimation() {
        let tolerances = floored(1e-4);
        let pos0 = index::Position::from_slot(0);
        let pos1 = index::Position::from_slot(1);
        let pos2 = index::Position::from_slot(2);
        let exact = rho(&[(0, 2.0)]); // ||rho||^2 = 4.0

        let mut dse = weight::Weights::new((4, 0), pricing::Mode::Dse);
        dse.restore((&[0.99, 1.0, 4.0, 1.0], weight::Provenance::Exact))
            .unwrap();
        assert_eq!(
            dse.refresh(pos0, &exact, tolerances).unwrap().0,
            weight::Refresh::Repick
        );
        assert_eq!(dse.get(pos0).unwrap(), 4.0);
        // Boundary carried == 0.25 * exact stays Keep.
        assert_eq!(
            dse.refresh(pos1, &exact, tolerances).unwrap().0,
            weight::Refresh::Keep
        );
        assert_eq!(dse.get(pos1).unwrap(), 4.0);
        assert_eq!(
            dse.refresh(pos2, &exact, tolerances).unwrap().0,
            weight::Refresh::Keep
        );

        // Non-finite norms reset to 1.0 and do not trigger a repick.
        let nan = rho(&[(0, f64::NAN)]);
        dse.restore((&[0.01, 1.0, 1.0, 1.0], weight::Provenance::Exact))
            .unwrap();
        assert_eq!(
            dse.refresh(pos0, &nan, tolerances).unwrap().0,
            weight::Refresh::Keep
        );
        assert_eq!(dse.get(pos0).unwrap(), 1.0);

        // Under Devex, even a tiny carried weight never triggers a DSE repick.
        let mut devex = weight::Weights::new((4, 0), pricing::Mode::Devex);
        devex
            .restore((&[0.01, 1.0, 1.0, 1.0], weight::Provenance::Reference))
            .unwrap();
        assert_eq!(
            devex.refresh(pos0, &exact, tolerances).unwrap().0,
            weight::Refresh::Keep
        );
        assert_eq!(devex.get(pos0).unwrap(), 0.01);
    }
}
