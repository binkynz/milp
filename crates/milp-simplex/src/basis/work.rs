//! Deterministic work counters and solve budgets shared by dual and primal simplex.
//!
//! Pivot budgets meter structural work such as pivots, basis refactors, edge-weight rebuilds,
//! and snapshot setup against [`milp_core::clock::DetClock`] operation families so every engine
//! hits identical budget cutoffs independent of wall-clock timing.

use milp_core::clock;

use crate::{policy, solve};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ClockOps {
    engine: u64,
    factorisation: u64,
    update: u64,
    setup: u64,
}

impl ClockOps {
    const ZERO: ClockOps = ClockOps {
        engine: 0,
        factorisation: 0,
        update: 0,
        setup: 0,
    };

    const fn plus(self, other: ClockOps) -> ClockOps {
        ClockOps {
            engine: self.engine.saturating_add(other.engine),
            factorisation: self.factorisation.saturating_add(other.factorisation),
            update: self.update.saturating_add(other.update),
            setup: self.setup.saturating_add(other.setup),
        }
    }

    fn flush(&mut self, clock: &mut clock::DetClock) {
        if self.engine > 0 {
            clock.record(
                clock::CounterFamily::Engine,
                std::mem::take(&mut self.engine),
            );
        }
        if self.factorisation > 0 {
            clock.record(
                clock::CounterFamily::Factorisation,
                std::mem::take(&mut self.factorisation),
            );
        }
        if self.update > 0 {
            clock.record(
                clock::CounterFamily::Update,
                std::mem::take(&mut self.update),
            );
        }
        if self.setup > 0 {
            clock.record(clock::CounterFamily::Setup, std::mem::take(&mut self.setup));
        }
    }
}

/// Deterministic budget tracker metering simplex pivot units and exact `DetClock` operation
/// deltas across a single solve chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Budget {
    limit: solve::Pivots,
    spent: Work,
    pending: ClockOps,
}

impl Budget {
    pub(crate) fn new(limit: solve::Pivots, owed: Work) -> Budget {
        Budget {
            limit,
            spent: owed,
            pending: owed.ops,
        }
    }

    pub(crate) fn charge(&mut self, work: Work) {
        self.spent = self.spent.plus(work);
        self.pending = self.pending.plus(work.ops);
    }

    pub(crate) fn charge_engine_ops(&mut self, ops: u64) {
        self.pending.engine = self.pending.engine.saturating_add(ops);
    }

    pub(crate) fn poll_clock(&mut self, clock: &mut clock::DetClock) -> bool {
        self.pending.flush(clock);
        self.spent.reaches(self.limit) || clock.is_frame_expired()
    }
}

/// Work done between solves, such as loading a snapshot or appending a row, that the next solve
/// pays for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Debt(Work);

impl Debt {
    pub(crate) fn owe(&mut self, work: Work) {
        self.0 = self.0.plus(work);
    }

    pub(crate) fn settle(&mut self) -> Work {
        std::mem::take(&mut self.0)
    }
}

/// Deterministic work in pivot units plus exact `DetClock` operation counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Work {
    units: u32,
    ops: ClockOps,
}

impl Work {
    pub(crate) const NONE: Work = Work {
        units: 0,
        ops: ClockOps::ZERO,
    };
    pub(crate) const PIVOT: Work = Work {
        units: 1,
        ops: ClockOps {
            engine: clock::SIMPLEX_PIVOT_OPS,
            ..ClockOps::ZERO
        },
    };

    pub(crate) fn refactor(rows: u32) -> Work {
        Work {
            units: rows.div_ceil(policy::REFACTOR_PIVOT_CHARGE),
            ops: ClockOps {
                factorisation: u64::from(rows),
                ..ClockOps::ZERO
            },
        }
    }

    pub(crate) fn reweigh(positions: u32) -> Work {
        Work {
            units: positions.div_ceil(policy::DSE_RECOMPUTE_CHARGE),
            ops: ClockOps {
                update: u64::from(positions),
                ..ClockOps::ZERO
            },
        }
    }

    pub(crate) fn entries(nonzeros: u64) -> Work {
        let charge = u64::from(policy::APPEND_ENTRY_CHARGE);
        Work {
            units: u32::try_from(nonzeros.div_ceil(charge)).unwrap_or(u32::MAX),
            ops: if nonzeros == 0 {
                ClockOps::ZERO
            } else {
                ClockOps {
                    setup: nonzeros,
                    ..ClockOps::ZERO
                }
            },
        }
    }

    pub(crate) fn plus(self, other: Work) -> Work {
        Work {
            units: self.units.saturating_add(other.units),
            ops: self.ops.plus(other.ops),
        }
    }

    pub(crate) fn reaches(self, pivots: solve::Pivots) -> bool {
        self.units >= pivots.get()
    }
}

#[cfg(test)]
mod tests {
    impl super::Budget {
        pub(crate) fn exhausted(&self) -> bool {
            self.spent.reaches(self.limit)
        }
    }
}
