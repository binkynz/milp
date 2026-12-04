//! Dense 12-family deterministic work clock with width-tiered exact arithmetic accounting and
//! fixed power-of-two coarse tick reporting.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization through atomic task computation. US Patent Application US 2012/0311604 A1 (granted as US 8,601,486 B2).

mod project {
    //! Project raw tally counters into 12 dense TickClock families with saturating prior scaling, because family-level per-1,024 pricing keeps zero-allocation accounting aligned with wall-time calibration while separating 384-bit and wide exact corrections.

    use crate::control::{clock, tally};

    // Projects every raw counter of a `Tally` into its dense family bucket with saturating prior
    // scaling so each kind stays aligned with its calibrated wall-time rate while keeping 384-bit and
    // wide exact dual-bound correction tiers distinct.
    pub(super) fn project_tally(tally: &tally::Tally) -> [u64; clock::Counter::COUNT] {
        let counts = tally.counts();
        let priced = counts.priced_apart();
        let apart = counts.counted_apart();
        let (completing, pumping) = (apart.completing_engine(), apart.pumping_engine());
        let corr = counts.correction();

        // Engine (rate 16/1024): Touched×1, Objective×1, Bound×2, Pivots×5696 (= 89×64), Refactored×0.
        let touched = counts
            .touched()
            .saturating_sub(priced.objective())
            .saturating_sub(priced.bound())
            .saturating_add(apart.completing_touched())
            .saturating_add(apart.pumping_touched());
        let pivots = counts
            .pivots()
            .saturating_add(apart.completing_pivots())
            .saturating_add(apart.pumping_pivots());
        let engine = touched
            .saturating_add(priced.objective())
            .saturating_add(priced.bound().saturating_mul(2))
            .saturating_add(pivots.saturating_mul(5_696));

        // Factorisation (rate 8/1024): Factored×1, Eliminated×1, Replaced×1.
        let factorisation = apart
            .factored()
            .saturating_add(completing.factored())
            .saturating_add(pumping.factored())
            .saturating_add(apart.eliminated())
            .saturating_add(completing.eliminated())
            .saturating_add(pumping.eliminated())
            .saturating_add(apart.replaced())
            .saturating_add(completing.replaced())
            .saturating_add(pumping.replaced());

        // Update (rate 27/1024): Updated×1.
        let update = apart
            .updated()
            .saturating_add(completing.updated())
            .saturating_add(pumping.updated());

        // Node (rate 85/1024): Narrowed×1, Trailed/Given/Kept×2,
        // Undone/Copied/Keyed/Queued/Fixed/Accepted×4, Nodes×566 (~47.0 units/node).
        let node_x2 = counts
            .trailed()
            .saturating_add(counts.given())
            .saturating_add(counts.kept());
        let node_x4 = apart
            .undone()
            .saturating_add(apart.copied())
            .saturating_add(apart.keyed())
            .saturating_add(counts.queued())
            .saturating_add(counts.fixed())
            .saturating_add(counts.accepted());
        let node = counts
            .narrowed()
            .saturating_add(node_x2.saturating_mul(2))
            .saturating_add(node_x4.saturating_mul(4))
            .saturating_add(counts.nodes().saturating_mul(566));

        // Scan (rate 32/1024): Scanned + Removed × 1.
        let scan = counts.scanned().saturating_add(counts.removed());

        // Detection (rate 41/1024): Decomposed×1.
        let detection = apart.decomposed();

        // Propagation (rate 192/1024): Propagated + Analysed + Conflicted + ObjectiveRead + Stored × 1.
        let propagation = counts
            .propagated()
            .saturating_add(counts.analysed())
            .saturating_add(counts.conflicted())
            .saturating_add(counts.objective_read())
            .saturating_add(counts.stored());

        // Cut (rate 160/1024): Walked×1, Separated/Classified/Formed/Structured/Derived×2.
        let cut_x2 = counts
            .separated()
            .saturating_add(priced.classified())
            .saturating_add(apart.formed())
            .saturating_add(apart.structured())
            .saturating_add(apart.derived());
        let cut = apart.walked().saturating_add(cut_x2.saturating_mul(2));

        // Setup (rate 384/1024): Read + Screen + Hashed + Prepared × 1, Completions×0,
        // Reuses×2133 (~800 units/reuse).
        let read = counts
            .entries()
            .saturating_sub(priced.screened())
            .saturating_add(counts.screened());
        let setup = read
            .saturating_add(priced.screened())
            .saturating_add(apart.hashed())
            .saturating_add(apart.prepared())
            .saturating_add(priced.reuses().saturating_mul(2_133));

        // Polish (rate 80/1024): Polished×1, Repaired×4.
        let polish = counts
            .polished_entries()
            .saturating_add(counts.repaired().saturating_mul(4));

        // Correction384 (rate 48/1024): CorrectedInteger×3 (9/64), CorrectedKernel×12 (36/64),
        // CorrectedFraction×84 (252/64).
        let correction_384 = corr
            .integer
            .saturating_mul(3)
            .saturating_add(corr.kernel.saturating_mul(12))
            .saturating_add(corr.fraction.saturating_mul(84));

        // CorrectionWide (rate 96/1024): Verified×1 (6/64), Projected×7 (42/64), Shifted×13 (78/64),
        // WidenedInteger×14 (84/64), WidenedKernel×38 (228/64), WidenedFraction×58 (348/64).
        let correction_wide = corr
            .verified
            .saturating_add(corr.projected.saturating_mul(7))
            .saturating_add(corr.shifted.saturating_mul(13))
            .saturating_add(corr.wide_integer.saturating_mul(14))
            .saturating_add(corr.wide_kernel.saturating_mul(38))
            .saturating_add(corr.wide_fraction.saturating_mul(58));

        [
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
        ]
    }
}

use crate::control::{tally, work};

/// Zero-allocation dense deterministic work clock over the 12 [`Counter`] families with fixed
/// power-of-two coarse tick reporting.
///
/// Limit enforcement ([`work::Limit`]) and facade work budgets operate 1:1 in
/// [`TickClock::raw_units`] ([`work::Units`]), while [`TickClock::ticks`] and
/// [`TickClock::ticks_of`] report coarse power-of-two scaled ticks (`raw_units >> TICK_SHIFT`,
/// where one scaled tick equals `1,024` raw units).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TickClock {
    counts: [u64; Counter::COUNT],
    rates: Rates,
    epoch: Epoch,
}

impl TickClock {
    /// Bit shift converting raw deterministic units into coarse scaled ticks (`1 << 10 = 1,024`).
    pub const TICK_SHIFT: u32 = 10;

    /// Number of raw deterministic work units per coarse scaled tick (`1,024`).
    pub const UNITS_PER_TICK: u64 = 1 << TickClock::TICK_SHIFT;

    /// Calibrated raw-unit anchor matching one calibrated solve unit in the clock's currency.
    pub const CALIBRATED: work::Units = work::Units::new(477_196);

    /// Creates a zeroed clock priced by `rates` in the current [`Epoch::V3`].
    pub const fn new(rates: Rates) -> TickClock {
        TickClock {
            counts: [0; Counter::COUNT],
            rates,
            epoch: Epoch::V3,
        }
    }

    /// Creates a zeroed clock priced by `rates` with an explicit calibration [`Epoch`].
    pub const fn with_epoch(rates: Rates, epoch: Epoch) -> TickClock {
        TickClock {
            counts: [0; Counter::COUNT],
            rates,
            epoch,
        }
    }

    /// Returns the calibration epoch marker carried by this clock.
    pub const fn epoch(&self) -> Epoch {
        self.epoch
    }

    /// Returns the per-family pricing rates carried by this clock.
    pub const fn rates(&self) -> Rates {
        self.rates
    }

    /// Saturatingly adds `count` weighted units into `counter`.
    pub fn record(&mut self, counter: Counter, count: u64) {
        if let Some(slot) = self.counts.get_mut(counter.index()) {
            *slot = slot.saturating_add(count);
        }
    }

    /// Deterministically projects raw counts from `tally` into the 12 dense [`Counter`] buckets,
    /// preserving per-kind prior scaling within each family and separating 384-bit and wide
    /// exact dual-bound correction work.
    pub fn add_tally(&mut self, tally: &tally::Tally) {
        let projected = project::project_tally(tally);
        for (dst, add) in self.counts.iter_mut().zip(projected.iter()) {
            *dst = dst.saturating_add(*add);
        }
    }

    /// Saturatingly merges another clock's dense counter totals into this clock.
    pub fn merge(&mut self, other: &TickClock) {
        for (dst, src) in self.counts.iter_mut().zip(other.counts.iter()) {
            *dst = dst.saturating_add(*src);
        }
    }

    /// Returns the accumulated weighted count for `counter`.
    pub const fn count(&self, counter: Counter) -> u64 {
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

        match counter {
            Counter::Engine => engine,
            Counter::Factorisation => factorisation,
            Counter::Update => update,
            Counter::Node => node,
            Counter::Scan => scan,
            Counter::Detection => detection,
            Counter::Propagation => propagation,
            Counter::Cut => cut,
            Counter::Setup => setup,
            Counter::Polish => polish,
            Counter::Correction384 => correction_384,
            Counter::CorrectionWide => correction_wide,
        }
    }

    /// Returns a reference to all 12 dense counter totals in [`Counter::ALL`] order.
    pub const fn counts(&self) -> &[u64; Counter::COUNT] {
        &self.counts
    }

    /// Returns total priced deterministic work units across all 12 counter families.
    pub fn raw_units(&self) -> work::Units {
        self.rates.price(&self.counts)
    }

    /// Returns coarse deterministic ticks using the fixed power-of-two scale
    /// (`raw_units >> TICK_SHIFT`, where one scaled tick equals [`TickClock::UNITS_PER_TICK`] raw
    /// units).
    pub fn ticks(&self) -> u64 {
        TickClock::ticks_of(self.raw_units())
    }

    /// Converts raw deterministic units into coarse scaled ticks (`units >> TICK_SHIFT`).
    pub const fn ticks_of(units: work::Units) -> u64 {
        units.get() >> TickClock::TICK_SHIFT
    }

    /// Stateless helper projecting and pricing a single [`tally::Tally`] under `rates`.
    pub fn units_of_tally(rates: Rates, tally: &tally::Tally) -> work::Units {
        rates.price(&project::project_tally(tally))
    }

    /// Returns the saturating per-counter difference `self - earlier` for prefix-safe effort
    /// accounting that reads only deterministic work spent.
    pub fn diff(&self, earlier: &TickClock) -> TickClock {
        let mut counts = [0_u64; Counter::COUNT];
        for ((dst, now), prev) in counts
            .iter_mut()
            .zip(self.counts.iter())
            .zip(earlier.counts.iter())
        {
            *dst = now.saturating_sub(*prev);
        }

        TickClock {
            counts,
            rates: self.rates,
            epoch: self.epoch,
        }
    }
}

impl Default for TickClock {
    fn default() -> TickClock {
        TickClock::new(Rates::default())
    }
}

/// Fixed-denominator pricing rates (units per 1,024 weighted counter units) for all 12 [`Counter`]
/// families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rates {
    per_1024: [u32; Counter::COUNT],
}

impl Rates {
    /// Fixed denominator for all rates (`1,024` weighted counter units).
    pub const DENOMINATOR: u64 = 1_024;

    /// Constructs a rate table from dense per-1,024 rates in [`Counter::ALL`] order.
    pub const fn new(per_1024: [u32; Counter::COUNT]) -> Rates {
        Rates { per_1024 }
    }

    /// Returns all per-1,024 rates in [`Counter::ALL`] order.
    pub const fn per_1024(self) -> [u32; Counter::COUNT] {
        self.per_1024
    }

    /// Returns the per-1,024 rate for `counter`.
    pub const fn rate(self, counter: Counter) -> u32 {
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
        ] = self.per_1024;

        match counter {
            Counter::Engine => engine,
            Counter::Factorisation => factorisation,
            Counter::Update => update,
            Counter::Node => node,
            Counter::Scan => scan,
            Counter::Detection => detection,
            Counter::Propagation => propagation,
            Counter::Cut => cut,
            Counter::Setup => setup,
            Counter::Polish => polish,
            Counter::Correction384 => correction_384,
            Counter::CorrectionWide => correction_wide,
        }
    }

    /// Returns a copy of this rate table with `counter` set to `rate`.
    pub const fn with(self, counter: Counter, rate: u32) -> Rates {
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
        ] = self.per_1024;

        match counter {
            Counter::Engine => engine = rate,
            Counter::Factorisation => factorisation = rate,
            Counter::Update => update = rate,
            Counter::Node => node = rate,
            Counter::Scan => scan = rate,
            Counter::Detection => detection = rate,
            Counter::Propagation => propagation = rate,
            Counter::Cut => cut = rate,
            Counter::Setup => setup = rate,
            Counter::Polish => polish = rate,
            Counter::Correction384 => correction_384 = rate,
            Counter::CorrectionWide => correction_wide = rate,
        }

        Rates {
            per_1024: [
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

    /// Prices dense counter totals into deterministic [`work::Units`] using overflow-free `u128`
    /// arithmetic and per-counter ceiling division by [`Rates::DENOMINATOR`].
    pub fn price(self, counts: &[u64; Counter::COUNT]) -> work::Units {
        let mut total = 0_u128;
        for (count, rate) in counts.iter().zip(self.per_1024.iter()) {
            let weighted = u128::from(*count) * u128::from(*rate);
            total = total.saturating_add(weighted.div_ceil(u128::from(Rates::DENOMINATOR)));
        }

        work::Units::new(u64::try_from(total).unwrap_or(u64::MAX))
    }
}

// Empirically calibrated per-1,024 family rates derived from the committed wall-time fit, keeping
// exact width-tiered separation between 384-bit and wide multi-precision dual-bound corrections.
impl Default for Rates {
    fn default() -> Rates {
        Rates::new([
            16,  // Engine
            8,   // Factorisation
            27,  // Update
            85,  // Node
            32,  // Scan
            41,  // Detection
            192, // Propagation
            160, // Cut
            384, // Setup
            80,  // Polish
            48,  // Correction384
            96,  // CorrectionWide
        ])
    }
}

/// The 12 cohesive work-accounting families tracked by [`TickClock`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Counter {
    /// LP simplex solves, pivots, and working-objective / exact-bound passes.
    Engine,
    /// LU Markowitz factorisations, eliminations, and basis-factor replacements.
    Factorisation,
    /// Forrest–Tomlin basis updates.
    Update,
    /// Branch-and-bound node visits, trail/undo/copy/queue operations, fixing, narrowing, and acceptance.
    Node,
    /// Linear row and column scans.
    Scan,
    /// Structure, decomposition, and classification scans.
    Detection,
    /// Bound, conflict-clause, objective-cutoff, and store propagation.
    Propagation,
    /// Cut separation, preparation, clique walks, and exact cut derivation.
    Cut,
    /// Problem formation, presolve screening, hashing, and completion preparation or reuse.
    Setup,
    /// Primal heuristics, repair, and post-schedule polish.
    Polish,
    /// Width-tiered 384-bit exact dual-bound correction kernels, fractions, and integers.
    Correction384,
    /// Width-tiered wide multi-precision exact dual-bound corrections and root bound shifts.
    CorrectionWide,
}

impl Counter {
    /// Total number of dense counter families tracked by [`TickClock`].
    pub const COUNT: usize = 12;

    /// Every counter family in canonical dense-array order.
    pub const ALL: [Counter; Counter::COUNT] = [
        Counter::Engine,
        Counter::Factorisation,
        Counter::Update,
        Counter::Node,
        Counter::Scan,
        Counter::Detection,
        Counter::Propagation,
        Counter::Cut,
        Counter::Setup,
        Counter::Polish,
        Counter::Correction384,
        Counter::CorrectionWide,
    ];

    /// Dense array index of this counter family (`0..Counter::COUNT`).
    pub const fn index(self) -> usize {
        match self {
            Counter::Engine => 0,
            Counter::Factorisation => 1,
            Counter::Update => 2,
            Counter::Node => 3,
            Counter::Scan => 4,
            Counter::Detection => 5,
            Counter::Propagation => 6,
            Counter::Cut => 7,
            Counter::Setup => 8,
            Counter::Polish => 9,
            Counter::Correction384 => 10,
            Counter::CorrectionWide => 11,
        }
    }

    /// Resolves a dense array index back into its [`Counter`], returning `None` if out of range.
    pub const fn from_index(index: usize) -> Option<Counter> {
        match index {
            0 => Some(Counter::Engine),
            1 => Some(Counter::Factorisation),
            2 => Some(Counter::Update),
            3 => Some(Counter::Node),
            4 => Some(Counter::Scan),
            5 => Some(Counter::Detection),
            6 => Some(Counter::Propagation),
            7 => Some(Counter::Cut),
            8 => Some(Counter::Setup),
            9 => Some(Counter::Polish),
            10 => Some(Counter::Correction384),
            11 => Some(Counter::CorrectionWide),
            _ => None,
        }
    }

    /// Stable snake_case name of this counter family.
    pub const fn name(self) -> &'static str {
        match self {
            Counter::Engine => "engine",
            Counter::Factorisation => "factorisation",
            Counter::Update => "update",
            Counter::Node => "node",
            Counter::Scan => "scan",
            Counter::Detection => "detection",
            Counter::Propagation => "propagation",
            Counter::Cut => "cut",
            Counter::Setup => "setup",
            Counter::Polish => "polish",
            Counter::Correction384 => "correction_384",
            Counter::CorrectionWide => "correction_wide",
        }
    }
}

/// Calibration epoch marker identifying the committed family rate table for replay and telemetry
/// provenance.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Epoch {
    /// Dense 12-family calibrated epoch with width-tiered exact correction accounting.
    #[default]
    V3,
}

impl Epoch {
    /// Stable lowercase label for this calibration epoch.
    pub const fn name(self) -> &'static str {
        match self {
            Epoch::V3 => "v3",
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::control::{clock, job, measure, tally, work};

    #[test]
    fn counter_variants_have_distinct_indices_names_and_round_trip() {
        assert_eq!(clock::Counter::ALL.len(), clock::Counter::COUNT);
        assert_eq!(clock::Counter::COUNT, 12);

        let mut indices = BTreeSet::new();
        let mut names = BTreeSet::new();
        for (expected_idx, &counter) in clock::Counter::ALL.iter().enumerate() {
            assert_eq!(counter.index(), expected_idx);
            assert_eq!(clock::Counter::from_index(expected_idx), Some(counter));
            assert!(indices.insert(counter.index()));
            assert!(!counter.name().is_empty());
            assert!(names.insert(counter.name()));
        }
        assert_eq!(clock::Counter::from_index(clock::Counter::COUNT), None);
        assert_eq!(clock::Counter::from_index(usize::MAX), None);
        assert_eq!(clock::Epoch::default(), clock::Epoch::V3);
        assert_eq!(clock::Epoch::V3.name(), "v3");
    }

    #[test]
    fn record_merge_diff_and_price_are_monotonic_additive_and_overflow_safe() {
        let rates = clock::Rates::default();
        assert_eq!(clock::Rates::DENOMINATOR, 1_024);
        assert_eq!(rates.per_1024().len(), clock::Counter::COUNT);

        let mut a = clock::TickClock::new(rates);
        let mut b = clock::TickClock::new(rates);
        assert_eq!(a.raw_units(), work::Units::new(0));
        assert_eq!(a.ticks(), 0);

        a.record(clock::Counter::Scan, 32);
        assert_eq!(a.count(clock::Counter::Scan), 32);
        assert_eq!(a.raw_units(), work::Units::new(1));

        b.record(clock::Counter::Scan, 32);
        b.record(clock::Counter::Propagation, 64);
        let before_merge = a;
        a.merge(&b);
        assert_eq!(a.count(clock::Counter::Scan), 64);
        assert_eq!(a.count(clock::Counter::Propagation), 64);
        // 64 * 32 / 1024 + 64 * 192 / 1024 = 2 + 12 = 14.
        assert_eq!(a.raw_units(), work::Units::new(14));

        let delta = a.diff(&before_merge);
        assert_eq!(delta.counts(), b.counts());
        assert_eq!(delta.raw_units(), b.raw_units());

        let under = before_merge.diff(&a);
        assert_eq!(under.counts(), &[0; clock::Counter::COUNT]);
        assert_eq!(under.raw_units(), work::Units::new(0));

        let mut maxed = clock::TickClock::new(clock::Rates::new([u32::MAX; clock::Counter::COUNT]));
        for counter in clock::Counter::ALL {
            maxed.record(counter, u64::MAX);
            maxed.record(counter, 1_000);
            assert_eq!(maxed.count(counter), u64::MAX);
        }
        assert_eq!(maxed.raw_units(), work::Units::new(u64::MAX));
        assert_eq!(maxed.ticks(), u64::MAX >> clock::TickClock::TICK_SHIFT);

        let mut sat_merge = maxed;
        sat_merge.merge(&a);
        assert_eq!(sat_merge.counts(), maxed.counts());

        let mut sat_tally = clock::TickClock::default();
        let max_engine = tally::Tally::engine(u64::MAX, 0, 0, u64::MAX);
        let max_nodes = tally::Tally::visited(u64::MAX);
        sat_tally.add_tally(&max_engine);
        sat_tally.add_tally(&max_engine);
        sat_tally.add_tally(&max_nodes);
        sat_tally.add_tally(&max_nodes);
        assert_eq!(sat_tally.count(clock::Counter::Engine), u64::MAX);
        assert_eq!(sat_tally.count(clock::Counter::Node), u64::MAX);
        assert!(sat_tally.raw_units().get() > 0);

        let custom = rates.with(clock::Counter::Scan, 128);
        assert_eq!(custom.rate(clock::Counter::Scan), 128);
        for counter in clock::Counter::ALL {
            if counter != clock::Counter::Scan {
                assert_eq!(custom.rate(counter), rates.rate(counter));
            }
        }
    }

    #[test]
    fn width_tiered_exact_corrections_separate_384_and_wide_tiers() {
        let rates = clock::Rates::default();
        assert!(
            rates.rate(clock::Counter::CorrectionWide) > rates.rate(clock::Counter::Correction384),
            "wide exact correction tier must carry strictly higher base rate than 384-bit tier"
        );

        let t384 = tally::Tally::corrected(tally::Corrected {
            kernel: 64,
            fraction: 64,
            integer: 64,
            ..tally::Corrected::default()
        });
        let mut c384 = clock::TickClock::default();
        c384.add_tally(&t384);
        assert!(c384.count(clock::Counter::Correction384) > 0);
        for counter in clock::Counter::ALL {
            if counter != clock::Counter::Correction384 {
                assert_eq!(
                    c384.count(counter),
                    0,
                    "384-bit correction leaked into {}",
                    counter.name()
                );
            }
        }

        let twide = tally::Tally::corrected(tally::Corrected {
            wide_kernel: 64,
            wide_fraction: 64,
            wide_integer: 64,
            verified: 64,
            projected: 64,
            shifted: 64,
            ..tally::Corrected::default()
        });
        let mut cwide = clock::TickClock::default();
        cwide.add_tally(&twide);
        assert!(cwide.count(clock::Counter::CorrectionWide) > 0);
        for counter in clock::Counter::ALL {
            if counter != clock::Counter::CorrectionWide {
                assert_eq!(
                    cwide.count(counter),
                    0,
                    "wide correction leaked into {}",
                    counter.name()
                );
            }
        }

        let k384 = tally::Tally::corrected(tally::Corrected {
            kernel: 64,
            ..tally::Corrected::default()
        });
        let kwide = tally::Tally::corrected(tally::Corrected {
            wide_kernel: 64,
            ..tally::Corrected::default()
        });
        assert!(
            clock::TickClock::units_of_tally(rates, &kwide)
                > clock::TickClock::units_of_tally(rates, &k384),
            "wide kernel must cost strictly more than 384-bit kernel"
        );

        let i384 = tally::Tally::corrected(tally::Corrected {
            integer: 64,
            ..tally::Corrected::default()
        });
        let iwide = tally::Tally::corrected(tally::Corrected {
            wide_integer: 64,
            ..tally::Corrected::default()
        });
        assert!(
            clock::TickClock::units_of_tally(rates, &iwide)
                > clock::TickClock::units_of_tally(rates, &i384),
            "wide integer op must cost strictly more than 384-bit integer op"
        );

        let f384 = tally::Tally::corrected(tally::Corrected {
            fraction: 64,
            ..tally::Corrected::default()
        });
        let fwide = tally::Tally::corrected(tally::Corrected {
            wide_fraction: 64,
            ..tally::Corrected::default()
        });
        assert!(
            clock::TickClock::units_of_tally(rates, &fwide)
                > clock::TickClock::units_of_tally(rates, &f384),
            "wide fraction op must cost strictly more than 384-bit fraction op"
        );
    }

    #[test]
    fn rate_fidelity_aligns_closely_with_measure_across_single_and_mixed_workloads() {
        let measure = measure::Measure::default();
        let rates = clock::Rates::default();

        let workloads: [(&str, tally::Tally, f64, f64); 12] = [
            (
                "engine",
                tally::Tally::engine(50, 2, 120, 64_000)
                    .add(tally::Tally::priced(tally::Priced::engine(8_000, 4_000))),
                0.99,
                1.01,
            ),
            (
                "factorisation",
                tally::Tally::apart(tally::Apart::engine(8_192, 0, 4_096, 2_048)),
                0.99,
                1.01,
            ),
            (
                "update",
                tally::Tally::apart(tally::Apart::engine(0, 8_192, 0, 0)),
                0.99,
                1.01,
            ),
            (
                "node",
                tally::Tally::visited(20)
                    .add(tally::Tally::fixing(4_096))
                    .add(tally::Tally::narrowing(8_192))
                    .add(tally::Tally::keeping(4_096))
                    .add(tally::Tally::acceptance(4_096))
                    .add(tally::Tally::trail(4_096))
                    .add(tally::Tally::queue(2_048))
                    .add(tally::Tally::apart(tally::Apart::undo(4_096)))
                    .add(tally::Tally::apart(tally::Apart::copy(4_096))),
                0.99,
                1.01,
            ),
            ("scan", tally::Tally::scan(64_000), 1.00, 1.00),
            (
                "detection",
                tally::Tally::apart(tally::Apart::decomposition(8_192)),
                0.99,
                1.01,
            ),
            (
                "propagation",
                tally::Tally::propagation(32_000)
                    .add(tally::Tally::conflict(4_000, 8_000))
                    .add(tally::Tally::objective(4_000))
                    .add(tally::Tally::store(4_000, 0)),
                1.00,
                1.00,
            ),
            (
                "cut",
                tally::Tally::separation(16_000)
                    .add(tally::Tally::priced(tally::Priced::classification(8_000)))
                    .add(tally::Tally::apart(tally::Apart::classification(8_000)))
                    .add(tally::Tally::apart(tally::Apart::structure(4_000)))
                    .add(tally::Tally::apart(tally::Apart::walk(8_000)))
                    .add(tally::Tally::apart(tally::Apart::derivation(4_000))),
                0.99,
                1.01,
            ),
            (
                "setup",
                tally::Tally::read(32_000)
                    .add(tally::Tally::priced(tally::Priced::screen(8_000)))
                    .add(tally::Tally::apart(tally::Apart::screen(4_000)))
                    .add(tally::Tally::apart(tally::Apart::completion(
                        work::Source::Ran,
                        4_000,
                    )))
                    .add(tally::Tally::priced(tally::Priced::completion(
                        work::Source::Kept,
                    ))),
                0.99,
                1.01,
            ),
            (
                "polish",
                tally::Tally::polished(32_000).add(tally::Tally::repair(8_000)),
                0.98,
                1.06,
            ),
            (
                "correction_384",
                tally::Tally::corrected(tally::Corrected {
                    kernel: 4_096,
                    fraction: 1_024,
                    integer: 8_192,
                    ..tally::Corrected::default()
                }),
                0.95,
                1.05,
            ),
            (
                "correction_wide",
                tally::Tally::corrected(tally::Corrected {
                    wide_kernel: 4_096,
                    wide_fraction: 1_024,
                    wide_integer: 8_192,
                    verified: 8_192,
                    projected: 2_048,
                    shifted: 2_048,
                    ..tally::Corrected::default()
                }),
                0.95,
                1.05,
            ),
        ];

        let mut mixed = tally::Tally::default();
        for (label, workload, lo, hi) in workloads {
            let m_units = measure.units(&workload).get();
            let c_units = clock::TickClock::units_of_tally(rates, &workload).get();
            assert!(m_units > 0, "{label}: expected non-zero measure units");
            let ratio = c_units as f64 / m_units as f64;
            assert!(
                ratio >= lo && ratio <= hi,
                "{label}: clock={c_units} vs measure={m_units} (ratio {ratio:.4} outside [{lo}, {hi}])"
            );
            mixed = mixed.add(workload);
        }

        let mixed_m = measure.units(&mixed).get();
        let mixed_c = clock::TickClock::units_of_tally(rates, &mixed).get();
        let mixed_ratio = mixed_c as f64 / mixed_m as f64;
        assert!(
            (0.97..=1.03).contains(&mixed_ratio),
            "mixed workload clock={mixed_c} vs measure={mixed_m} (ratio {mixed_ratio:.4})"
        );

        let charged_only = tally::Tally::charged(work::Units::new(50_000))
            .add(tally::Tally::improved(work::Units::new(10_000)))
            .add(tally::Tally::passed(work::Units::new(5_000)));
        assert_eq!(
            clock::TickClock::units_of_tally(rates, &charged_only),
            work::Units::new(0)
        );
    }

    #[test]
    fn fixed_power_of_two_tick_reporting_and_job_backing() {
        assert_eq!(clock::TickClock::TICK_SHIFT, 10);
        assert_eq!(clock::TickClock::UNITS_PER_TICK, 1_024);
        assert_eq!(clock::TickClock::CALIBRATED, measure::Measure::CALIBRATED);
        assert_eq!(clock::TickClock::ticks_of(work::Units::new(0)), 0);
        assert_eq!(clock::TickClock::ticks_of(work::Units::new(1_023)), 0);
        assert_eq!(clock::TickClock::ticks_of(work::Units::new(1_024)), 1);
        assert_eq!(clock::TickClock::ticks_of(work::Units::new(2_048)), 2);

        let j = job::Job::new(work::Limit::At(work::Units::new(10_000)), None);
        j.count(tally::Tally::scan(1_024 * 32));
        assert_eq!(j.measured(), work::Units::new(1_024));
        assert_eq!(j.ticks(), 1);
        assert_eq!(j.tick_clock().ticks(), 1);
        assert_eq!(j.tick_clock().count(clock::Counter::Scan), 1_024 * 32);

        j.meter(work::Units::new(1_024));
        assert_eq!(j.ticks(), 2);
        assert_eq!(j.tick_clock().ticks(), 1);

        let off = job::Job::new(work::Limit::Off, None);
        off.count(tally::Tally::scan(1_024 * 32));
        assert_eq!(off.ticks(), 0);
        assert_eq!(off.tick_clock().raw_units(), work::Units::new(0));
    }
}
