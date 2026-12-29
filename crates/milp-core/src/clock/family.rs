//! Counter families, exact pricing weights, base operation constants, and unweighted stats.

use super::{Ops, Work};

/// The 12 deterministic work-accounting families tracked by [`super::ClockStack`] and
/// [`super::GlobalClock`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CounterFamily {
    /// LP simplex solves, pivots, and working-objective or exact-bound passes.
    Engine,
    /// LU Markowitz factorisations, eliminations, and basis-factor replacements.
    Factorisation,
    /// Basis LU updates.
    Update,
    /// Branch-and-bound node visits, trail/copy/queue operations, fixing, and acceptance.
    Node,
    /// Linear row and column scans.
    Scan,
    /// Structure, decomposition, and classification scans.
    Detection,
    /// Bound, conflict-clause, objective-cutoff, and store propagation.
    Propagation,
    /// Cut separation, preparation, clique walks, and exact cut derivation.
    Cut,
    /// Problem formation, screening, hashing, and completion preparation or reuse.
    Setup,
    /// Primal heuristics, repair, and post-schedule polish.
    Polish,
    /// Fixed-width 384-bit exact dual-bound correction operations.
    Correction384,
    /// Multi-precision exact dual-bound corrections and root bound shifts.
    CorrectionWide,
}

impl CounterFamily {
    /// Total number of dense counter families.
    pub const COUNT: usize = 12;

    /// All 12 counter families in canonical dense-array order.
    pub const ALL: [CounterFamily; CounterFamily::COUNT] = [
        CounterFamily::Engine,
        CounterFamily::Factorisation,
        CounterFamily::Update,
        CounterFamily::Node,
        CounterFamily::Scan,
        CounterFamily::Detection,
        CounterFamily::Propagation,
        CounterFamily::Cut,
        CounterFamily::Setup,
        CounterFamily::Polish,
        CounterFamily::Correction384,
        CounterFamily::CorrectionWide,
    ];

    /// Returns the dense zero-based array index (`0..CounterFamily::COUNT`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            CounterFamily::Engine => 0,
            CounterFamily::Factorisation => 1,
            CounterFamily::Update => 2,
            CounterFamily::Node => 3,
            CounterFamily::Scan => 4,
            CounterFamily::Detection => 5,
            CounterFamily::Propagation => 6,
            CounterFamily::Cut => 7,
            CounterFamily::Setup => 8,
            CounterFamily::Polish => 9,
            CounterFamily::Correction384 => 10,
            CounterFamily::CorrectionWide => 11,
        }
    }

    /// Resolves a dense array index back into a [`CounterFamily`], or `None` if out of range.
    #[must_use]
    pub const fn from_index(index: usize) -> Option<CounterFamily> {
        match index {
            0 => Some(CounterFamily::Engine),
            1 => Some(CounterFamily::Factorisation),
            2 => Some(CounterFamily::Update),
            3 => Some(CounterFamily::Node),
            4 => Some(CounterFamily::Scan),
            5 => Some(CounterFamily::Detection),
            6 => Some(CounterFamily::Propagation),
            7 => Some(CounterFamily::Cut),
            8 => Some(CounterFamily::Setup),
            9 => Some(CounterFamily::Polish),
            10 => Some(CounterFamily::Correction384),
            11 => Some(CounterFamily::CorrectionWide),
            _ => None,
        }
    }

    /// Returns the stable lowercase label for this counter family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            CounterFamily::Engine => "engine",
            CounterFamily::Factorisation => "factorisation",
            CounterFamily::Update => "update",
            CounterFamily::Node => "node",
            CounterFamily::Scan => "scan",
            CounterFamily::Detection => "detection",
            CounterFamily::Propagation => "propagation",
            CounterFamily::Cut => "cut",
            CounterFamily::Setup => "setup",
            CounterFamily::Polish => "polish",
            CounterFamily::Correction384 => "correction_384",
            CounterFamily::CorrectionWide => "correction_wide",
        }
    }
}

/// Pricing weights (raw [`Work`] per [`Ops`]) across all 12 [`CounterFamily`] buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FamilyWeights {
    rates: [u32; CounterFamily::COUNT],
}

impl FamilyWeights {
    /// Constructs weights from dense rates in [`CounterFamily::ALL`] order.
    #[must_use]
    pub const fn new(rates: [u32; CounterFamily::COUNT]) -> FamilyWeights {
        FamilyWeights { rates }
    }

    /// Returns all 12 rates in canonical order.
    #[must_use]
    pub const fn rates(&self) -> &[u32; CounterFamily::COUNT] {
        &self.rates
    }

    /// Returns the per-operation pricing rate for `family`.
    #[must_use]
    pub const fn rate(self, family: CounterFamily) -> u32 {
        let [
            engine,
            factorisation,
            update,
            node,
            scan,
            detection,
            propagation,
            cut,
            setup,
            polish,
            correction_384,
            correction_wide,
        ] = self.rates;

        match family {
            CounterFamily::Engine => engine,
            CounterFamily::Factorisation => factorisation,
            CounterFamily::Update => update,
            CounterFamily::Node => node,
            CounterFamily::Scan => scan,
            CounterFamily::Detection => detection,
            CounterFamily::Propagation => propagation,
            CounterFamily::Cut => cut,
            CounterFamily::Setup => setup,
            CounterFamily::Polish => polish,
            CounterFamily::Correction384 => correction_384,
            CounterFamily::CorrectionWide => correction_wide,
        }
    }

    /// Returns a copy of `self` with `family`'s rate replaced by `rate`.
    #[must_use]
    pub const fn with_rate(self, family: CounterFamily, rate: u32) -> FamilyWeights {
        let [
            mut engine,
            mut factorisation,
            mut update,
            mut node,
            mut scan,
            mut detection,
            mut propagation,
            mut cut,
            mut setup,
            mut polish,
            mut correction_384,
            mut correction_wide,
        ] = self.rates;

        match family {
            CounterFamily::Engine => engine = rate,
            CounterFamily::Factorisation => factorisation = rate,
            CounterFamily::Update => update = rate,
            CounterFamily::Node => node = rate,
            CounterFamily::Scan => scan = rate,
            CounterFamily::Detection => detection = rate,
            CounterFamily::Propagation => propagation = rate,
            CounterFamily::Cut => cut = rate,
            CounterFamily::Setup => setup = rate,
            CounterFamily::Polish => polish = rate,
            CounterFamily::Correction384 => correction_384 = rate,
            CounterFamily::CorrectionWide => correction_wide = rate,
        }

        FamilyWeights {
            rates: [
                engine,
                factorisation,
                update,
                node,
                scan,
                detection,
                propagation,
                cut,
                setup,
                polish,
                correction_384,
                correction_wide,
            ],
        }
    }

    /// Prices `ops` operations in `family` into saturating [`Work`].
    #[must_use]
    pub const fn price(self, family: CounterFamily, ops: Ops) -> Work {
        Work::new(
            ops.get()
                .saturating_mul(crate::util::u32_to_u64(self.rate(family))),
        )
    }

    /// Prices a full [`UnweightedStats`] snapshot into saturating [`Work`].
    #[must_use]
    pub fn price_stats(self, stats: &UnweightedStats) -> Work {
        let mut total = 0_u128;
        for (ops, rate) in stats.counts.iter().zip(self.rates.iter()) {
            total = total.saturating_add(u128::from(ops.get()) * u128::from(*rate));
        }
        Work::new(crate::util::saturating_u64(total))
    }
}

impl Default for FamilyWeights {
    fn default() -> FamilyWeights {
        FamilyWeights::new([16, 8, 27, 85, 32, 41, 192, 160, 384, 80, 48, 96])
    }
}

/// Base operation count charged in [`CounterFamily::Node`] per visited search node.
pub const NODE_BASE_OPS: Ops = Ops::new(566);

/// Operation count charged in [`CounterFamily::Engine`] per dual simplex pivot.
pub const SIMPLEX_PIVOT_OPS: Ops = Ops::new(5_696);

/// Unweighted operation counts across all 12 [`CounterFamily`] buckets.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct UnweightedStats {
    counts: [Ops; CounterFamily::COUNT],
}

impl UnweightedStats {
    /// Constructs unweighted statistics from dense counts in [`CounterFamily::ALL`] order.
    #[must_use]
    pub const fn new(counts: [Ops; CounterFamily::COUNT]) -> UnweightedStats {
        UnweightedStats { counts }
    }

    /// Zero counts across all 12 families.
    pub const ZERO: UnweightedStats = UnweightedStats {
        counts: [Ops::ZERO; CounterFamily::COUNT],
    };

    /// Returns all 12 dense family counts.
    #[must_use]
    pub const fn counts(&self) -> &[Ops; CounterFamily::COUNT] {
        &self.counts
    }

    /// Returns the operation count recorded for `family`.
    #[must_use]
    pub const fn get(&self, family: CounterFamily) -> Ops {
        let [
            engine,
            factorisation,
            update,
            node,
            scan,
            detection,
            propagation,
            cut,
            setup,
            polish,
            correction_384,
            correction_wide,
        ] = self.counts;

        match family {
            CounterFamily::Engine => engine,
            CounterFamily::Factorisation => factorisation,
            CounterFamily::Update => update,
            CounterFamily::Node => node,
            CounterFamily::Scan => scan,
            CounterFamily::Detection => detection,
            CounterFamily::Propagation => propagation,
            CounterFamily::Cut => cut,
            CounterFamily::Setup => setup,
            CounterFamily::Polish => polish,
            CounterFamily::Correction384 => correction_384,
            CounterFamily::CorrectionWide => correction_wide,
        }
    }

    /// Returns the saturating sum across all 12 families.
    #[must_use]
    pub fn total(&self) -> Ops {
        self.counts
            .iter()
            .copied()
            .fold(Ops::ZERO, Ops::saturating_add)
    }

    /// Saturatingly increments `family` by `ops`.
    pub fn record(&mut self, family: CounterFamily, ops: Ops) {
        if let Some(slot) = self.counts.get_mut(family.index()) {
            *slot = slot.saturating_add(ops);
        }
    }

    /// Saturatingly merges `other` into `self`.
    pub fn merge(&mut self, other: &UnweightedStats) {
        for (dst, src) in self.counts.iter_mut().zip(other.counts.iter()) {
            *dst = dst.saturating_add(*src);
        }
    }

    /// Returns the saturating per-family difference `self - earlier`.
    #[must_use]
    pub fn diff(&self, earlier: &UnweightedStats) -> UnweightedStats {
        let mut counts = [Ops::ZERO; CounterFamily::COUNT];
        for ((dst, now), prev) in counts
            .iter_mut()
            .zip(self.counts.iter())
            .zip(earlier.counts.iter())
        {
            *dst = now.saturating_sub(*prev);
        }
        UnweightedStats { counts }
    }
}
