//! Clamp every pricing weight to one finite range (resetting non-finite weights to 1) and
//! tally weight accuracy and Devex events for diagnostics, because no numerical update may poison
//! row selection and every weight event must remain observable.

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

    // Updates all DSE weight diagnostics and clamps `value` in a single pass.
    #[inline]
    pub(crate) fn apply(self, value: f64, tally: &mut Tally) -> f64 {
        let floor = self.floor();
        tally.dse.updated = tally.dse.updated.saturating_add(1);
        if value >= floor && value <= policy::WEIGHT_CEILING {
            return value;
        }
        if !value.is_finite() {
            if value.is_nan() {
                tally.dse.nan = tally.dse.nan.saturating_add(1);
            } else {
                tally.dse.infinite = tally.dse.infinite.saturating_add(1);
            }
            tally.dse.non_finite_reset = tally.dse.non_finite_reset.saturating_add(1);
            return 1.0_f64.max(floor).min(policy::WEIGHT_CEILING);
        }
        tally.dse.clamped = tally.dse.clamped.saturating_add(1);
        if value < floor {
            tally.dse.floor_binds = tally.dse.floor_binds.saturating_add(1);
            floor
        } else {
            tally.dse.above_ceiling = tally.dse.above_ceiling.saturating_add(1);
            policy::WEIGHT_CEILING
        }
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
    // The errors `error` holds.
    refreshed: u64,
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
        self.leaving.refreshed = self.leaving.refreshed.saturating_add(1);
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
        let dse = std::mem::take(&mut self.dse);
        let devex = std::mem::take(&mut self.devex);
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut diagnostics.pricing.dse_update, dse.updated);
        add(&mut diagnostics.pricing.floor_binds, dse.floor_binds);
        add(&mut diagnostics.pricing.nan_weights, dse.nan);
        add(&mut diagnostics.pricing.infinite_weights, dse.infinite);
        add(&mut diagnostics.pricing.above_ceiling, dse.above_ceiling);
        add(&mut diagnostics.pricing.refresh, self.leaving.refresh);
        add(&mut diagnostics.pricing.clamped, dse.clamped);
        add(
            &mut diagnostics.pricing.non_finite_reset,
            dse.non_finite_reset,
        );
        add(&mut diagnostics.devex.leaving_low, self.leaving.low);
        add(&mut diagnostics.devex.leaving_high, self.leaving.high);
        add(&mut diagnostics.devex.devex, devex.reads);
        add(&mut diagnostics.devex.devex_pivots, devex.pivots);
        add(
            &mut diagnostics.devex.framework_starts,
            devex.framework_starts,
        );
        add(&mut diagnostics.devex.devex_switches, devex.devex_switches);
        add(&mut diagnostics.devex.dse_switches, devex.dse_switches);
        add(&mut diagnostics.devex.devex_recalls, devex.recalls);
        // The rest of the leaving measurements come with an error each.
        if self.leaving.refreshed != 0 {
            diagnostics.trace.leaving_error.absorb(&self.leaving.error);
            self.leaving = LeavingTally::default();
        }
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
