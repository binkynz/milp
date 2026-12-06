//! Worker-local monotonic deterministic work clocks, nested deadline frames, and global clock
//! aggregation.
//!
//! Each worker maintains a lock-free [`WorkClock`] that counts deterministic operations across
//! twelve calibrated [`CounterFamily`] buckets. Algorithmic code inspects only [`ClockView`],
//! which exposes cumulative work spent without exposing root limits, remaining budget, wall-clock
//! safety nets, or cancellation tokens. Sub-search phases bound their effort via RAII
//! [`ClockFrame`] guards backed by [`ClockStack`], whose deadline clamps to
//! `min(parent_deadline, now + own_cap)`. At deterministic epoch barriers, [`GlobalClock`] merges
//! per-worker [`ClockDelta`] reports in canonical [`WorkerId`] order, guaranteeing strict prefix
//! invariance across work limits `L` and `2L`.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.
//! - Guy L. Steele Jr., Doug Lea, Christine H. Flood (2014). Fast splittable pseudorandom number
//!   generators. In Proceedings of OOPSLA 2014, ACM, pp. 453-472.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Dense identifier of a logical solver worker (`0` is [`WorkerId::MAIN`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerId(u16);

impl WorkerId {
    /// Logical identifier of the coordinator / main worker running inline on the caller thread.
    pub const MAIN: WorkerId = WorkerId(0);

    /// Wraps a raw `u16` worker index.
    pub const fn new(id: u16) -> WorkerId {
        WorkerId(id)
    }

    /// Returns the raw `u16` worker index.
    pub const fn get(self) -> u16 {
        self.0
    }

    /// Returns the worker index as `usize`.
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for WorkerId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "worker#{}", self.0)
    }
}

/// Deterministic `SplitMix64` pseudo-random generator keyed by `(seed, level, restart, worker)`.
///
/// Independent of thread scheduling and wall-clock time; identical coordinates always emit the
/// exact same stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

    /// Creates a deterministic stream seeded from `(seed, level, restart, worker)`.
    pub const fn new(seed: u64, level: u32, restart: u32, worker: WorkerId) -> DeterministicRng {
        let mut s = seed ^ DeterministicRng::GAMMA;
        s = DeterministicRng::mix(s.wrapping_add(u64::from_le_bytes([
            (level & 0xFF) as u8,
            ((level >> 8) & 0xFF) as u8,
            ((level >> 16) & 0xFF) as u8,
            ((level >> 24) & 0xFF) as u8,
            (restart & 0xFF) as u8,
            ((restart >> 8) & 0xFF) as u8,
            ((restart >> 16) & 0xFF) as u8,
            ((restart >> 24) & 0xFF) as u8,
        ])));
        s = DeterministicRng::mix(s ^ ((worker.0 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)));
        s = DeterministicRng::mix(s.wrapping_add(DeterministicRng::GAMMA));

        DeterministicRng { state: s }
    }

    /// Advances the generator and returns the next 64-bit output.
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(DeterministicRng::GAMMA);
        DeterministicRng::mix(self.state)
    }

    /// Advances the generator and returns the upper 32 bits.
    pub fn next_u32(&mut self) -> u32 {
        u32::try_from(self.next_u64() >> 32).unwrap_or(0)
    }

    /// Returns a uniform integer in `0..upper` (`0` when `upper <= 1`).
    pub fn next_bounded(&mut self, upper: u64) -> u64 {
        if upper <= 1 {
            return 0;
        }
        let zone = u64::MAX - (u64::MAX % upper);
        loop {
            let candidate = self.next_u64();
            if candidate < zone {
                return candidate % upper;
            }
        }
    }

    /// Returns a uniform floating-point number in `[0.0, 1.0)` for steering only.
    pub fn next_f64(&mut self) -> f64 {
        let mantissa = self.next_u64() >> 12;
        f64::from_bits(0x3FF0_0000_0000_0000_u64 | mantissa) - 1.0
    }

    const fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// The 12 deterministic work-accounting families tracked by [`WorkClock`] and [`GlobalClock`].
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

/// Fixed-denominator pricing weights (raw units per 1,024 family operations) across all 12
/// [`CounterFamily`] buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FamilyWeights {
    per_1024: [u32; CounterFamily::COUNT],
}

impl FamilyWeights {
    /// Fixed denominator for per-family weights (`1,024`).
    pub const DENOMINATOR: u64 = 1_024;

    /// Constructs weights from dense per-1,024 rates in [`CounterFamily::ALL`] order.
    pub const fn new(per_1024: [u32; CounterFamily::COUNT]) -> FamilyWeights {
        FamilyWeights { per_1024 }
    }

    /// Uniform weights where every operation costs 1 raw work unit (`1,024 / 1,024`).
    pub const fn uniform() -> FamilyWeights {
        FamilyWeights {
            per_1024: [1_024; CounterFamily::COUNT],
        }
    }

    /// Returns all per-1,024 weights in [`CounterFamily::ALL`] order.
    pub const fn per_1024(self) -> [u32; CounterFamily::COUNT] {
        self.per_1024
    }

    /// Returns the per-1,024 weight for `family`.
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
        ] = self.per_1024;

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

    /// Returns a copy with `family` updated to `rate`.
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
        ] = self.per_1024;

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

    /// Prices unweighted family totals into deterministic raw work units using `u128` ceiling
    /// division and saturating addition.
    pub fn price(self, counts: &[u64; CounterFamily::COUNT]) -> u64 {
        let mut total = 0_u128;
        for (count, rate) in counts.iter().zip(self.per_1024.iter()) {
            let weighted = u128::from(*count) * u128::from(*rate);
            total = total.saturating_add(weighted.div_ceil(u128::from(FamilyWeights::DENOMINATOR)));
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

/// Coarse power-of-two deterministic work ticks (`raw_units >> WorkTicks::TICK_SHIFT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkTicks(u64);

impl WorkTicks {
    /// Bit shift converting raw work units into coarse ticks (`1 << 10 = 1,024`).
    pub const TICK_SHIFT: u32 = 10;

    /// Raw deterministic units per coarse tick (`1,024`).
    pub const UNITS_PER_TICK: u64 = 1 << WorkTicks::TICK_SHIFT;

    /// Wraps an explicit coarse tick count.
    pub const fn new(ticks: u64) -> WorkTicks {
        WorkTicks(ticks)
    }

    /// Converts raw deterministic work units to coarse ticks (`raw_units >> TICK_SHIFT`).
    pub const fn from_raw(raw_units: u64) -> WorkTicks {
        WorkTicks(raw_units >> WorkTicks::TICK_SHIFT)
    }

    /// Returns the coarse tick count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns the saturating raw-unit floor corresponding to this tick count.
    pub const fn raw_floor(self) -> u64 {
        self.0.saturating_mul(WorkTicks::UNITS_PER_TICK)
    }
}

/// Thread-safe asynchronous cancellation token shared across a solve's workers.
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    /// Creates an uncancelled token.
    pub fn new() -> CancelToken {
        CancelToken(Arc::new(AtomicBool::new(false)))
    }

    /// Signals cancellation to all holders of this token.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Returns `true` once cancellation has been signaled.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    /// Borrows the underlying atomic flag for downstream cooperative cancellation checks.
    pub fn as_atomic(&self) -> &AtomicBool {
        &self.0
    }

    /// Returns `true` if `cancel` is present and has cancellation signaled.
    pub fn any_cancelled(cancel: Option<&CancelToken>) -> bool {
        cancel.is_some_and(CancelToken::is_cancelled)
    }

    /// Returns `true` if the raw atomic cancellation `flag` is present and set.
    pub fn flag_cancelled(flag: Option<&AtomicBool>) -> bool {
        flag.is_some_and(|atomic| atomic.load(Ordering::Acquire))
    }
}

/// Reason a solve or barrier check halted.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StopReason {
    /// Solve finished normally.
    Completed,
    /// Deterministic work budget was reached.
    WorkLimit,
    /// Wall-clock safety limit was reached.
    TimeLimit,
    /// Tree memory budget was reached.
    MemoryLimit,
    /// Asynchronous cancellation was requested.
    Cancelled,
    /// A worker or internal invariant fault occurred.
    Fault,
}

/// Result of a barrier or control-point limit check.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CheckOutcome {
    /// Execution may continue.
    Continue,
    /// Execution must stop for the given [`StopReason`].
    Stop(StopReason),
}

impl CheckOutcome {
    /// Returns `true` if [`CheckOutcome::Continue`].
    pub const fn is_continue(self) -> bool {
        matches!(self, CheckOutcome::Continue)
    }

    /// Returns `Some(reason)` if [`CheckOutcome::Stop`], or `None` if [`CheckOutcome::Continue`].
    pub const fn reason(self) -> Option<StopReason> {
        match self {
            CheckOutcome::Continue => None,
            CheckOutcome::Stop(reason) => Some(reason),
        }
    }
}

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

/// Epoch-level work delta emitted by one worker for deterministic merging into [`GlobalClock`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClockDelta {
    worker: WorkerId,
    stats: UnweightedStats,
    raw_units: u64,
}

impl ClockDelta {
    /// Creates a clock delta for `worker` carrying incremental `stats` and `raw_units`.
    pub const fn new(worker: WorkerId, stats: UnweightedStats, raw_units: u64) -> ClockDelta {
        ClockDelta {
            worker,
            stats,
            raw_units,
        }
    }

    /// Returns the worker that produced this delta.
    pub const fn worker(&self) -> WorkerId {
        self.worker
    }

    /// Returns the incremental unweighted operation counts.
    pub const fn stats(&self) -> &UnweightedStats {
        &self.stats
    }

    /// Returns the incremental priced raw work units.
    pub const fn raw_units(&self) -> u64 {
        self.raw_units
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrameEntry {
    start_raw: u64,
    deadline_raw: u64,
}

/// Worker-local stack of nested sub-search deadline frames.
///
/// Each pushed frame clamps its absolute raw-unit deadline to
/// `min(parent_deadline, now.saturating_add(own_cap_raw))`, ensuring nested phases can only
/// tighten their inherited bound and never observe global root limits.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClockStack {
    frames: Vec<FrameEntry>,
}

impl ClockStack {
    /// Creates an empty deadline stack.
    pub fn new() -> ClockStack {
        ClockStack { frames: Vec::new() }
    }

    /// Returns the current nesting depth.
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    /// Returns the active innermost frame deadline in raw units, or `None` if no frame is open.
    pub fn current_deadline(&self) -> Option<u64> {
        self.frames.last().map(|frame| frame.deadline_raw)
    }

    /// Returns `true` when at least one frame is open and `now_raw >= current_deadline`.
    pub fn is_expired(&self, now_raw: u64) -> bool {
        self.current_deadline()
            .is_some_and(|deadline| now_raw >= deadline)
    }

    fn push(&mut self, now_raw: u64, own_cap_raw: u64) -> (usize, u64) {
        let prev_len = self.frames.len();
        let own_deadline = now_raw.saturating_add(own_cap_raw);
        let deadline_raw = match self.current_deadline() {
            Some(parent) => parent.min(own_deadline),
            None => own_deadline,
        };
        self.frames.push(FrameEntry {
            start_raw: now_raw,
            deadline_raw,
        });

        (prev_len, deadline_raw)
    }

    fn truncate(&mut self, len: usize) {
        self.frames.truncate(len);
    }
}

/// Lock-free, worker-local monotonic deterministic work clock (`Send`, zero locks).
#[derive(Clone, Debug)]
pub struct WorkClock {
    worker: WorkerId,
    weights: FamilyWeights,
    stats: UnweightedStats,
    flushed_stats: UnweightedStats,
    flushed_raw: u64,
    stack: ClockStack,
}

impl WorkClock {
    /// Creates a zeroed clock for `worker` priced by `weights`.
    pub fn new(worker: WorkerId, weights: FamilyWeights) -> WorkClock {
        WorkClock {
            worker,
            weights,
            stats: UnweightedStats::default(),
            flushed_stats: UnweightedStats::default(),
            flushed_raw: 0,
            stack: ClockStack::new(),
        }
    }

    /// Returns the worker identifier owning this clock.
    pub const fn worker(&self) -> WorkerId {
        self.worker
    }

    /// Returns the pricing weights carried by this clock.
    pub const fn weights(&self) -> FamilyWeights {
        self.weights
    }

    /// Saturatingly records `count` operations in `family`.
    pub fn record(&mut self, family: CounterFamily, count: u64) {
        self.stats.record(family, count);
    }

    /// Returns cumulative priced raw work units recorded on this worker.
    pub fn spent_raw(&self) -> u64 {
        self.weights.price(self.stats.counts())
    }

    /// Returns cumulative priced raw work units recorded on this worker since the last
    /// [`WorkClock::take_delta`].
    pub fn unflushed_raw(&self) -> u64 {
        self.spent_raw().saturating_sub(self.flushed_raw)
    }

    /// Returns cumulative coarse work ticks recorded on this worker.
    pub fn spent_ticks(&self) -> WorkTicks {
        WorkTicks::from_raw(self.spent_raw())
    }

    /// Returns the unweighted operation count recorded for `family`.
    pub const fn family_count(&self, family: CounterFamily) -> u64 {
        self.stats.get(family)
    }

    /// Returns a copy of all unweighted operation counts on this worker.
    pub const fn stats(&self) -> UnweightedStats {
        self.stats
    }

    /// Returns a read-only algorithmic view exposing only cumulative spent work.
    pub fn view(&self) -> ClockView<'_> {
        ClockView {
            spent_raw: self.spent_raw(),
            stats: &self.stats,
        }
    }

    /// Returns the current [`ClockStack`] nesting depth.
    pub fn frame_depth(&self) -> usize {
        self.stack.depth()
    }

    /// Returns `true` if the active innermost [`ClockFrame`] (if any) has reached its deadline.
    pub fn is_frame_expired(&self) -> bool {
        self.stack.is_expired(self.spent_raw())
    }

    /// Opens an RAII [`ClockFrame`] capped at `min(parent_deadline, now + own_cap_raw)`.
    pub fn push_frame(&mut self, own_cap_raw: u64) -> ClockFrame<'_> {
        let now_raw = self.spent_raw();
        let (prev_len, deadline_raw) = self.stack.push(now_raw, own_cap_raw);

        ClockFrame {
            clock: self,
            prev_len,
            start_raw: now_raw,
            deadline_raw,
        }
    }

    /// Extracts the incremental [`ClockDelta`] since the previous flush and advances the
    /// flushed baseline.
    pub fn take_delta(&mut self) -> ClockDelta {
        let current_raw = self.spent_raw();
        let delta_stats = self.stats.diff(&self.flushed_stats);
        let delta_raw = current_raw.saturating_sub(self.flushed_raw);
        self.flushed_stats = self.stats;
        self.flushed_raw = current_raw;

        ClockDelta::new(self.worker, delta_stats, delta_raw)
    }
}

/// Read-only algorithmic view over a worker's [`WorkClock`].
///
/// Intentionally exposes only cumulative work spent (`spent_raw`, `spent_ticks`,
/// `family_count`, `stats`), keeping root limits, frame deadlines, remaining budget, wall-clock
/// safety nets, and cancellation tokens inaccessible to algorithmic decisions.
#[derive(Clone, Copy, Debug)]
pub struct ClockView<'a> {
    spent_raw: u64,
    stats: &'a UnweightedStats,
}

impl ClockView<'_> {
    /// Returns cumulative priced raw work units spent on this worker.
    pub const fn spent_raw(&self) -> u64 {
        self.spent_raw
    }

    /// Returns cumulative coarse ticks spent on this worker.
    pub const fn spent_ticks(&self) -> WorkTicks {
        WorkTicks::from_raw(self.spent_raw)
    }

    /// Returns the unweighted operation count recorded for `family`.
    pub const fn family_count(&self, family: CounterFamily) -> u64 {
        self.stats.get(family)
    }

    /// Returns the worker's unweighted operation statistics.
    pub const fn stats(&self) -> &UnweightedStats {
        self.stats
    }
}

/// RAII nested deadline frame on a worker's [`WorkClock`].
///
/// Dropping or calling [`ClockFrame::finish`] automatically pops the frame and restores the
/// enclosing [`ClockStack`] depth.
#[derive(Debug)]
pub struct ClockFrame<'a> {
    clock: &'a mut WorkClock,
    prev_len: usize,
    start_raw: u64,
    deadline_raw: u64,
}

impl ClockFrame<'_> {
    /// Records `count` operations in `family` on the underlying worker clock.
    pub fn record(&mut self, family: CounterFamily, count: u64) {
        self.clock.record(family, count);
    }

    /// Returns a read-only [`ClockView`] of the underlying worker clock.
    pub fn view(&self) -> ClockView<'_> {
        self.clock.view()
    }

    /// Returns `true` if `spent_raw() >= frame_deadline`.
    pub fn is_expired(&self) -> bool {
        self.clock.spent_raw() >= self.deadline_raw
    }

    /// Returns the raw work elapsed since this frame was pushed.
    pub fn elapsed_raw(&self) -> u64 {
        self.clock.spent_raw().saturating_sub(self.start_raw)
    }

    /// Returns the current [`ClockStack`] nesting depth including this frame.
    pub fn depth(&self) -> usize {
        self.clock.frame_depth()
    }

    /// Opens a nested child frame clamped to `min(self.deadline, now + own_cap_raw)`.
    pub fn push_frame(&mut self, own_cap_raw: u64) -> ClockFrame<'_> {
        self.clock.push_frame(own_cap_raw)
    }

    /// Returns a mutable reference to the underlying [`WorkClock`].
    pub fn clock_mut(&mut self) -> &mut WorkClock {
        self.clock
    }

    /// Closes this frame, pops it from the [`ClockStack`], and returns raw work units elapsed
    /// inside it.
    pub fn finish(self) -> u64 {
        let elapsed = self.elapsed_raw();
        self.clock.stack.truncate(self.prev_len);
        elapsed
    }
}

impl Drop for ClockFrame<'_> {
    fn drop(&mut self) {
        self.clock.stack.truncate(self.prev_len);
    }
}

/// Coordinator-owned deterministic clock aggregating worker [`ClockDelta`]s at epoch barriers.
#[derive(Clone, Debug)]
pub struct GlobalClock {
    weights: FamilyWeights,
    worker_raw: BTreeMap<WorkerId, u64>,
    worker_stats: BTreeMap<WorkerId, UnweightedStats>,
    total_raw: u64,
    total_stats: UnweightedStats,
    epoch: u64,
}

impl GlobalClock {
    /// Creates an empty global clock priced by `weights`.
    pub fn new(weights: FamilyWeights) -> GlobalClock {
        GlobalClock {
            weights,
            worker_raw: BTreeMap::new(),
            worker_stats: BTreeMap::new(),
            total_raw: 0,
            total_stats: UnweightedStats::default(),
            epoch: 0,
        }
    }

    /// Returns the pricing weights carried by this global clock.
    pub const fn weights(&self) -> FamilyWeights {
        self.weights
    }

    /// Merges worker [`ClockDelta`] reports deterministically in canonical [`WorkerId`] order,
    /// advancing the barrier epoch by one.
    pub fn merge_deltas(&mut self, deltas: impl IntoIterator<Item = ClockDelta>) {
        let mut sorted: Vec<ClockDelta> = deltas.into_iter().collect();
        sorted.sort_by_key(ClockDelta::worker);

        for delta in sorted {
            let entry_raw = self.worker_raw.entry(delta.worker).or_insert(0);
            *entry_raw = entry_raw.saturating_add(delta.raw_units);

            let entry_stats = self.worker_stats.entry(delta.worker).or_default();
            entry_stats.merge(&delta.stats);

            self.total_stats.merge(&delta.stats);
        }

        self.total_raw = self
            .worker_raw
            .values()
            .copied()
            .fold(0_u64, u64::saturating_add);
        self.epoch = self.epoch.saturating_add(1);
    }

    /// Returns total merged raw work units across all workers.
    pub const fn total_raw(&self) -> u64 {
        self.total_raw
    }

    /// Returns total merged coarse work ticks across all workers.
    pub const fn total_ticks(&self) -> WorkTicks {
        WorkTicks::from_raw(self.total_raw)
    }

    /// Returns cumulative unweighted statistics across all workers.
    pub const fn stats(&self) -> &UnweightedStats {
        &self.total_stats
    }

    /// Returns cumulative raw work units merged for `worker`.
    pub fn worker_raw(&self, worker: WorkerId) -> u64 {
        self.worker_raw.get(&worker).copied().unwrap_or(0)
    }

    /// Returns the number of epoch barriers merged so far.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Evaluates barrier stop conditions against optional `work_limit_raw` and `cancel`.
    pub fn check(&self, work_limit_raw: Option<u64>, cancel: Option<&CancelToken>) -> CheckOutcome {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            return CheckOutcome::Stop(StopReason::Cancelled);
        }
        if work_limit_raw.is_some_and(|limit| self.total_raw >= limit) {
            return CheckOutcome::Stop(StopReason::WorkLimit);
        }

        CheckOutcome::Continue
    }
}

const fn assert_send<T: Send>() {}
const fn assert_send_sync<T: Send + Sync>() {}

const _: () = {
    assert_send::<WorkClock>();
    assert_send_sync::<WorkerId>();
    assert_send_sync::<DeterministicRng>();
    assert_send_sync::<CounterFamily>();
    assert_send_sync::<FamilyWeights>();
    assert_send_sync::<WorkTicks>();
    assert_send_sync::<CancelToken>();
    assert_send_sync::<StopReason>();
    assert_send_sync::<CheckOutcome>();
    assert_send_sync::<UnweightedStats>();
    assert_send_sync::<ClockDelta>();
    assert_send_sync::<ClockStack>();
    assert_send_sync::<GlobalClock>();
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::clock;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Decision {
        worker: clock::WorkerId,
        depth: usize,
        start_worker: u64,
        end_worker: u64,
        start_total: u64,
        end_total: u64,
    }

    fn simulate_prefix_run(
        workers_count: u16,
        root_limit: u64,
        max_depth: usize,
        seed: u64,
    ) -> Vec<Decision> {
        let weights = clock::FamilyWeights::uniform();
        let mut clocks: Vec<clock::WorkClock> = (0..workers_count)
            .map(|w| clock::WorkClock::new(clock::WorkerId::new(w), weights))
            .collect();
        let mut global = clock::GlobalClock::new(weights);
        let mut rng = clock::DeterministicRng::new(seed, 0, 0, clock::WorkerId::MAIN);
        let mut decisions = Vec::new();
        let mut total_running = 0_u64;

        while global.check(Some(root_limit), None).is_continue() {
            for clock in &mut clocks {
                let worker = clock.worker();
                let start_total = total_running;
                let depth_budget = u64::try_from(max_depth).unwrap_or(1);
                let mut f1 = clock.push_frame(depth_budget);
                let start1 = f1.view().spent_raw();
                f1.record(clock::CounterFamily::Engine, 1);
                total_running = total_running.saturating_add(1);

                let do_nested = rng.next_bounded(2) == 1 && !f1.is_expired();
                if do_nested {
                    let start2 = f1.view().spent_raw();
                    let s2_total = total_running;
                    let mut f2 = f1.push_frame(depth_budget.saturating_sub(1).max(1));
                    f2.record(clock::CounterFamily::Node, 1);
                    total_running = total_running.saturating_add(1);
                    let elapsed2 = f2.finish();
                    assert_eq!(elapsed2, 1);
                    decisions.push(Decision {
                        worker,
                        depth: 2,
                        start_worker: start2,
                        end_worker: start2 + elapsed2,
                        start_total: s2_total,
                        end_total: total_running,
                    });
                }

                let end1 = f1.view().spent_raw();
                let _ = f1.finish();
                decisions.push(Decision {
                    worker,
                    depth: 1,
                    start_worker: start1,
                    end_worker: end1,
                    start_total,
                    end_total: total_running,
                });
            }

            let deltas: Vec<clock::ClockDelta> = clocks
                .iter_mut()
                .map(clock::WorkClock::take_delta)
                .collect();
            global.merge_deltas(deltas);
        }

        decisions
    }

    #[test]
    fn strict_prefix_invariance_holds_across_l_and_2l_including_l_equals_1() {
        for workers in [1_u16, 2, 3] {
            for limit in [1_u64, 2, 4, 7] {
                let run_l = simulate_prefix_run(workers, limit, 3, 0xCAFE_BABE);
                let run_2l = simulate_prefix_run(workers, limit * 2, 3, 0xCAFE_BABE);

                let prefix_l: Vec<Decision> = run_l
                    .into_iter()
                    .filter(|d| d.start_total < limit && d.end_total < limit)
                    .collect();
                let prefix_2l: Vec<Decision> = run_2l
                    .into_iter()
                    .filter(|d| d.start_total < limit && d.end_total < limit)
                    .collect();

                assert_eq!(
                    prefix_l, prefix_2l,
                    "prefix mismatch for workers={workers}, limit={limit}"
                );
            }
        }
    }

    #[test]
    fn clock_frame_clamps_to_parent_deadline_and_restores_depth_on_finish_or_drop() {
        let mut clock =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        assert_eq!(clock.frame_depth(), 0);
        assert!(!clock.is_frame_expired());

        {
            let mut outer = clock.push_frame(5);
            assert_eq!(outer.depth(), 1);
            outer.record(clock::CounterFamily::Scan, 2);
            assert!(!outer.is_expired());
            assert_eq!(outer.view().spent_raw(), 2);
            assert_eq!(outer.view().family_count(clock::CounterFamily::Scan), 2);
            assert_eq!(outer.view().spent_ticks(), clock::WorkTicks::from_raw(2));

            // Inner requests 10 units, but parent only has 3 units left (deadline = 5).
            {
                let mut inner = outer.push_frame(10);
                assert_eq!(inner.depth(), 2);
                inner.record(clock::CounterFamily::Cut, 2);
                assert!(!inner.is_expired());
                inner.record(clock::CounterFamily::Cut, 1);
                assert!(inner.is_expired());
                assert_eq!(inner.elapsed_raw(), 3);
                // Drop without finish() still restores stack depth.
            }

            assert_eq!(outer.depth(), 1);
            assert!(outer.is_expired());
            assert_eq!(outer.finish(), 5);
        }

        assert_eq!(clock.frame_depth(), 0);
        assert_eq!(clock.spent_raw(), 5);
    }

    #[test]
    fn clock_stack_standalone_and_delta_merge_order_independence() {
        let stack = clock::ClockStack::new();
        assert_eq!(stack.depth(), 0);
        assert_eq!(stack.current_deadline(), None);
        assert!(!stack.is_expired(100));

        let weights = clock::FamilyWeights::default();
        let mut c0 = clock::WorkClock::new(clock::WorkerId::new(0), weights);
        let mut c1 = clock::WorkClock::new(clock::WorkerId::new(1), weights);
        let mut c2 = clock::WorkClock::new(clock::WorkerId::new(2), weights);

        c0.record(clock::CounterFamily::Engine, 64);
        c1.record(clock::CounterFamily::Propagation, 64);
        c2.record(clock::CounterFamily::Setup, 128);

        let d0 = c0.take_delta();
        let d1 = c1.take_delta();
        let d2 = c2.take_delta();

        let mut g_forward = clock::GlobalClock::new(weights);
        g_forward.merge_deltas([d0, d1, d2]);

        let mut g_reversed = clock::GlobalClock::new(weights);
        g_reversed.merge_deltas([d2, d0, d1]);

        assert_eq!(g_forward.total_raw(), g_reversed.total_raw());
        assert_eq!(g_forward.total_ticks(), g_reversed.total_ticks());
        assert_eq!(g_forward.stats(), g_reversed.stats());
        assert_eq!(g_forward.epoch(), 1);
        assert_eq!(g_forward.worker_raw(clock::WorkerId::new(1)), 12);
        assert_eq!(
            g_forward.check(Some(g_forward.total_raw()), None),
            clock::CheckOutcome::Stop(clock::StopReason::WorkLimit)
        );
        assert_eq!(
            g_forward.check(Some(g_forward.total_raw() + 1), None),
            clock::CheckOutcome::Continue
        );
    }

    #[test]
    fn cancel_token_and_deterministic_rng_behave_deterministically() {
        let token = clock::CancelToken::new();
        let clone = token.clone();
        assert!(!token.is_cancelled());
        let g = clock::GlobalClock::new(clock::FamilyWeights::uniform());
        assert_eq!(g.check(None, Some(&token)), clock::CheckOutcome::Continue);

        clone.cancel();
        assert!(token.is_cancelled());
        assert_eq!(
            g.check(None, Some(&token)),
            clock::CheckOutcome::Stop(clock::StopReason::Cancelled)
        );

        let mut r1 = clock::DeterministicRng::new(42, 1, 2, clock::WorkerId::new(0));
        let mut r2 = clock::DeterministicRng::new(42, 1, 2, clock::WorkerId::new(0));
        let seq1: Vec<u64> = (0..16).map(|_| r1.next_u64()).collect();
        let seq2: Vec<u64> = (0..16).map(|_| r2.next_u64()).collect();
        assert_eq!(seq1, seq2);

        let distinct: BTreeSet<u64> = [
            clock::DeterministicRng::new(42, 1, 2, clock::WorkerId::new(0)).next_u64(),
            clock::DeterministicRng::new(43, 1, 2, clock::WorkerId::new(0)).next_u64(),
            clock::DeterministicRng::new(42, 2, 2, clock::WorkerId::new(0)).next_u64(),
            clock::DeterministicRng::new(42, 1, 3, clock::WorkerId::new(0)).next_u64(),
            clock::DeterministicRng::new(42, 1, 2, clock::WorkerId::new(1)).next_u64(),
        ]
        .into_iter()
        .collect();
        assert_eq!(distinct.len(), 5);

        let mut r3 = clock::DeterministicRng::new(99, 0, 0, clock::WorkerId::MAIN);
        for _ in 0..32 {
            let f = r3.next_f64();
            assert!((0.0..1.0).contains(&f));
            assert!(r3.next_bounded(7) < 7);
        }
        assert_eq!(r3.next_bounded(0), 0);
        assert_eq!(r3.next_bounded(1), 0);

        let mut stats = clock::UnweightedStats::default();
        stats.record(clock::CounterFamily::Polish, 10);
        assert_eq!(stats.total(), 10);
        assert_eq!(clock::WorkTicks::new(2).raw_floor(), 2_048);
    }
}
