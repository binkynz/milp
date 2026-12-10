//! Counter families, fixed-point sub-tick pricing weights, base operation constants, and
//! unweighted statistics.

/// The 12 deterministic work-accounting families tracked by [`crate::clock::DetClock`] and
/// [`crate::clock::GlobalClock`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CounterFamily {
    /// LP simplex solves, pivots, and working-objective or exact-bound passes.
    Engine,
    /// LU Markowitz factorisations, eliminations, and basis-factor replacements.
    Factorisation,
    /// Basis LU updates.
    Update,
    /// Branch-and-bound node visits, trail/copy/queue operations, fixing, narrowing, acceptance.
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
    pub const fn name(self) -> &'static str {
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

/// Fixed-point sub-tick pricing weights (sub-ticks per operation, where `2^20 = 1_048_576`
/// sub-ticks equal one unit work tick) across all 12 [`CounterFamily`] buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FamilyWeights {
    sub_ticks_per_op: [u32; CounterFamily::COUNT],
}

impl FamilyWeights {
    /// Fixed sub-tick scale (`1_048_576 = 2^20` sub-ticks per unit work tick).
    pub const SUB_TICKS_PER_TICK: u64 = 1_u64 << 20;

    /// Constructs weights from dense sub-ticks-per-operation rates in [`CounterFamily::ALL`]
    /// order.
    pub const fn new(sub_ticks_per_op: [u32; CounterFamily::COUNT]) -> FamilyWeights {
        FamilyWeights { sub_ticks_per_op }
    }

    /// Uniform weights where `1,024` operations equal one work tick (`1,024` sub-ticks per op).
    pub const fn uniform() -> FamilyWeights {
        FamilyWeights {
            sub_ticks_per_op: [1_024; CounterFamily::COUNT],
        }
    }

    /// Unit sub-tick weights where each operation records exactly `1` sub-tick.
    pub const fn unit_sub_ticks() -> FamilyWeights {
        FamilyWeights {
            sub_ticks_per_op: [1; CounterFamily::COUNT],
        }
    }

    /// Unit work-tick weights where each operation records `1 << 20` sub-ticks (`1` whole tick).
    pub const fn unit_ticks() -> FamilyWeights {
        FamilyWeights {
            sub_ticks_per_op: [1_u32 << 20; CounterFamily::COUNT],
        }
    }

    /// Returns all sub-ticks-per-operation weights in [`CounterFamily::ALL`] order.
    pub const fn sub_ticks_per_op(self) -> [u32; CounterFamily::COUNT] {
        self.sub_ticks_per_op
    }

    /// Returns the sub-tick rate per operation for `family`.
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
        ] = self.sub_ticks_per_op;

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

    /// Returns a copy with `family` updated to `rate` sub-ticks per operation.
    pub const fn with(self, family: CounterFamily, rate: u32) -> FamilyWeights {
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
        ] = self.sub_ticks_per_op;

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
            sub_ticks_per_op: [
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

    /// Computes saturating sub-ticks for `count` operations in `family`.
    pub const fn charge_for(self, family: CounterFamily, count: u64) -> u64 {
        count.saturating_mul(self.rate(family) as u64)
    }

    /// Prices unweighted family totals into deterministic sub-ticks using saturating multiplication
    /// and addition.
    pub fn price(self, counts: &[u64; CounterFamily::COUNT]) -> u64 {
        let mut total = 0_u128;
        for (count, rate) in counts.iter().zip(self.sub_ticks_per_op.iter()) {
            total = total.saturating_add(u128::from(*count) * u128::from(*rate));
        }

        u64::try_from(total).unwrap_or(u64::MAX)
    }
}

impl Default for FamilyWeights {
    fn default() -> FamilyWeights {
        FamilyWeights::new([16, 8, 27, 85, 32, 41, 192, 160, 384, 80, 48, 96])
    }
}

/// Base deterministic operation count recorded in [`CounterFamily::Node`] per visited
/// branch-and-bound node.
///
/// Captures per-node dispatch, trail/bound-delta replay, and bookkeeping overhead, priced by
/// [`FamilyWeights::default`] alongside path-depth and child-spawn operation counts.
pub const NODE_BASE_OPS: u64 = 566;

/// Deterministic operation cost recorded in [`CounterFamily::Engine`] per dual simplex pivot.
///
/// Priced alongside touched row, column, objective, and bound entries so simplex pivot cost
/// stays aligned across direct LP, node relaxation, and continuous-completion solves.
pub const SIMPLEX_PIVOT_OPS: u64 = 5_696;

/// Unweighted deterministic operation counts across all 12 [`CounterFamily`] buckets.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct UnweightedStats {
    counts: [u64; CounterFamily::COUNT],
}

impl UnweightedStats {
    /// Constructs unweighted statistics from dense counts in [`CounterFamily::ALL`] order.
    pub const fn new(counts: [u64; CounterFamily::COUNT]) -> UnweightedStats {
        UnweightedStats { counts }
    }

    /// Returns all 12 dense family counts.
    pub const fn counts(&self) -> &[u64; CounterFamily::COUNT] {
        &self.counts
    }

    /// Returns the count recorded for `family`.
    pub const fn get(&self, family: CounterFamily) -> u64 {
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
    pub fn total(&self) -> u64 {
        self.counts.iter().copied().fold(0_u64, u64::saturating_add)
    }

    /// Saturatingly increments `family` by `count`.
    pub fn record(&mut self, family: CounterFamily, count: u64) {
        if let Some(slot) = self.counts.get_mut(family.index()) {
            *slot = slot.saturating_add(count);
        }
    }

    /// Saturatingly merges `other` into `self`.
    pub fn merge(&mut self, other: &UnweightedStats) {
        for (dst, src) in self.counts.iter_mut().zip(other.counts.iter()) {
            *dst = dst.saturating_add(*src);
        }
    }

    /// Returns the saturating per-family difference `self - earlier`.
    pub fn diff(&self, earlier: &UnweightedStats) -> UnweightedStats {
        let mut counts = [0_u64; CounterFamily::COUNT];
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
