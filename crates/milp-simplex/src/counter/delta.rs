//! Work drained from the counters on its way to a clock and the session's tally.
//!
//! Every engine drains into a [`WorkDelta`], and [`WorkDelta::record`] alone decides which clock
//! family an operation belongs to.

use milp_core::clock;

use crate::counter::{self, touched};

/// Operations that an engine's pricing counts apart from the basis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Priced {
    pub(crate) engine: u64,
    pub(crate) scan: u64,
    pub(crate) update: u64,
}

/// Work taken out of the counters since their last drain.
///
/// It is neither `Copy` nor `Clone`: a drain is recorded on one clock and counted in one tally.
#[must_use = "dropping drained work hides it from the clock and the counters"]
#[derive(Debug, Default, PartialEq)]
pub(crate) struct WorkDelta {
    pub(crate) touched: counter::Touched,
    pub(crate) steps: touched::ClockWorkDeltas,
    pub(crate) priced: Priced,
}

impl WorkDelta {
    /// Records the work on `clock` by family.
    pub(crate) fn record(&self, clock: &mut clock::DetClock) {
        let engine = self
            .touched
            .solves()
            .saturating_add(self.touched.linear.kernel)
            .saturating_add(self.touched.passes.recomputed)
            .saturating_add(self.priced.engine);
        for (family, ops) in [
            (clock::CounterFamily::Engine, engine),
            (clock::CounterFamily::Scan, self.priced.scan),
            (clock::CounterFamily::Factorisation, self.steps.factor_ops()),
            (
                clock::CounterFamily::Update,
                self.steps.update_ops().saturating_add(self.priced.update),
            ),
        ] {
            if ops > 0 {
                clock.record(family, ops);
            }
        }
    }

    /// The work as session counters, the factorisations' and updates' entries among them.
    pub(crate) fn into_counts(self) -> counter::Touched {
        let WorkDelta {
            touched: mut counts,
            steps,
            priced: _,
        } = self;
        counts.absorb(steps.counted());
        counts
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;

    use crate::counter::{self, delta, touched};

    fn delta() -> delta::WorkDelta {
        let mut raw = counter::Touched::default();
        raw.linear.ftran = 1;
        raw.linear.btran = 2;
        raw.linear.price = 4;
        raw.linear.kernel = 8;
        raw.passes.recomputed = 16;
        // CHUZR reaches the clock through `priced`, never through the counter.
        raw.linear.chuzr = 1 << 40;
        delta::WorkDelta {
            touched: raw,
            steps: touched::ClockWorkDeltas {
                factor: 1,
                eliminated: 2,
                replaced: 4,
                chuzc: 8,
                dse_update: 16,
                primal_update: 32,
                dual_update: 64,
                refresh: 128,
                devex: 256,
            },
            priced: delta::Priced {
                engine: 32,
                scan: 64,
                update: 512,
            },
        }
    }

    // Each operation lands in one family, once.
    #[test]
    fn every_operation_is_recorded_in_its_family() {
        let clock = || clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut recorded = clock();
        delta().record(&mut recorded);

        let mut by_hand = clock();
        for (family, ops) in [
            (clock::CounterFamily::Engine, 63),
            (clock::CounterFamily::Scan, 64),
            (clock::CounterFamily::Factorisation, 7),
            (clock::CounterFamily::Update, 1016),
        ] {
            by_hand.record(family, ops);
        }
        assert_eq!(recorded.take_delta(), by_hand.take_delta());
    }

    #[test]
    fn counts_fold_the_steps_into_their_counters() {
        let counts = delta().into_counts();
        assert_eq!(counts.linear.factor, 1);
        assert_eq!(counts.passes.eliminated, 2);
        assert_eq!(counts.passes.replaced, 4);
        assert_eq!(counts.linear.update, 504);
        assert_eq!(counts.solves(), 7);
        assert_eq!(counts.linear.kernel, 8);
    }
}
