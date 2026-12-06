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
