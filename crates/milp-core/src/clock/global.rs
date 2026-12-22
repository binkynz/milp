//! Deterministic RNG, per-worker delta reports, and coordinator global clock aggregation.

use std::collections::BTreeMap;

use crate::clock;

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
    pub const fn new(
        seed: u64,
        level: u32,
        restart: u32,
        worker: clock::WorkerId,
    ) -> DeterministicRng {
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
        s = DeterministicRng::mix(s ^ ((worker.get() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)));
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
        self.next_u64() % upper
    }

    /// Returns a uniform deterministic float in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        let top_53 = self.next_u64() >> 11;
        f64::from_bits(0x3FF0_0000_0000_0000 | top_53) - 1.0
    }

    const fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Epoch-level work delta emitted by one worker for deterministic merging into [`GlobalClock`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClockDelta {
    worker: clock::WorkerId,
    stats: clock::UnweightedStats,
    sub_ticks: u64,
}

impl ClockDelta {
    /// Creates a clock delta for `worker` carrying incremental `stats` and `sub_ticks`.
    pub const fn new(
        worker: clock::WorkerId,
        stats: clock::UnweightedStats,
        sub_ticks: u64,
    ) -> ClockDelta {
        ClockDelta {
            worker,
            stats,
            sub_ticks,
        }
    }

    /// Creates a zero-work clock delta for `worker`.
    pub const fn zero(worker: clock::WorkerId) -> ClockDelta {
        ClockDelta {
            worker,
            stats: clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]),
            sub_ticks: 0,
        }
    }

    /// Returns the worker that produced this delta.
    pub const fn worker(&self) -> clock::WorkerId {
        self.worker
    }

    /// Returns the incremental unweighted operation counts.
    pub const fn stats(&self) -> &clock::UnweightedStats {
        &self.stats
    }

    /// Returns the incremental priced deterministic sub-ticks (`2^20` sub-ticks per unit work).
    pub const fn sub_ticks(&self) -> u64 {
        self.sub_ticks
    }
}

/// Coordinator-owned deterministic clock aggregating worker [`ClockDelta`]s at epoch barriers and
/// preserving historical work across restarts and lexicographic levels.
#[derive(Clone, Debug)]
pub struct GlobalClock {
    weights: clock::FamilyWeights,
    worker_sub_ticks: BTreeMap<clock::WorkerId, u64>,
    worker_stats: BTreeMap<clock::WorkerId, clock::UnweightedStats>,
    level_sub_ticks: u64,
    level_stats: clock::UnweightedStats,
    historical_sub_ticks: u64,
    historical_stats: clock::UnweightedStats,
    epoch: u64,
}

impl GlobalClock {
    /// Creates an empty global clock priced by `weights`.
    pub fn new(weights: clock::FamilyWeights) -> GlobalClock {
        GlobalClock {
            weights,
            worker_sub_ticks: BTreeMap::new(),
            worker_stats: BTreeMap::new(),
            level_sub_ticks: 0,
            level_stats: clock::UnweightedStats::default(),
            historical_sub_ticks: 0,
            historical_stats: clock::UnweightedStats::default(),
            epoch: 0,
        }
    }

    /// Creates a global clock seeded with historical work carried over from earlier passes or
    /// levels.
    pub fn with_historical(
        weights: clock::FamilyWeights,
        historical_sub_ticks: u64,
        historical_stats: clock::UnweightedStats,
    ) -> GlobalClock {
        GlobalClock {
            weights,
            worker_sub_ticks: BTreeMap::new(),
            worker_stats: BTreeMap::new(),
            level_sub_ticks: 0,
            level_stats: clock::UnweightedStats::default(),
            historical_sub_ticks,
            historical_stats,
            epoch: 0,
        }
    }

    /// Returns the pricing weights carried by this global clock.
    pub const fn weights(&self) -> clock::FamilyWeights {
        self.weights
    }

    /// Merges worker [`ClockDelta`] reports deterministically in canonical [`clock::WorkerId`] order,
    /// advancing the barrier epoch by one.
    pub fn merge_deltas(&mut self, deltas: impl IntoIterator<Item = ClockDelta>) {
        let mut sorted: Vec<ClockDelta> = deltas.into_iter().collect();
        sorted.sort_by_key(ClockDelta::worker);

        for delta in sorted {
            let entry_sub = self.worker_sub_ticks.entry(delta.worker).or_insert(0);
            *entry_sub = entry_sub.saturating_add(delta.sub_ticks);

            let entry_stats = self.worker_stats.entry(delta.worker).or_default();
            entry_stats.merge(&delta.stats);

            self.level_stats.merge(&delta.stats);
        }

        self.level_sub_ticks = self
            .worker_sub_ticks
            .values()
            .copied()
            .fold(0_u64, u64::saturating_add);
        self.epoch = self.epoch.saturating_add(1);
    }

    /// Merges the unflushed work of `clk` as one epoch and returns the sub-ticks merged.
    ///
    /// Equivalent to [`GlobalClock::merge_deltas`] over a single [`clock::DetClock::take_delta`]:
    /// the epoch advances even when no work is pending, and inside a [`clock::DummyClockGuard`]
    /// nothing is flushed and `0` is returned.
    pub fn absorb(&mut self, clk: &mut clock::DetClock) -> u64 {
        let delta = clk.take_delta();
        self.merge_deltas([delta]);

        delta.sub_ticks()
    }

    /// Commits current phase/level sub-ticks and stats into the historical baseline and resets
    /// per-worker counters for the next restart or lexicographic level.
    pub fn roll_over(&mut self) {
        self.historical_sub_ticks = self
            .historical_sub_ticks
            .saturating_add(self.level_sub_ticks);
        self.historical_stats.merge(&self.level_stats);
        self.worker_sub_ticks.clear();
        self.worker_stats.clear();
        self.level_sub_ticks = 0;
        self.level_stats = clock::UnweightedStats::default();
    }

    /// Returns sub-ticks accumulated in the current active phase/level.
    pub const fn level_sub_ticks(&self) -> u64 {
        self.level_sub_ticks
    }

    /// Returns historical sub-ticks accumulated prior to the current active phase/level.
    pub const fn historical_sub_ticks(&self) -> u64 {
        self.historical_sub_ticks
    }

    /// Returns total cumulative deterministic sub-ticks (`historical + current level`) across all
    /// workers and phases.
    pub const fn cumulative_sub_ticks(&self) -> u64 {
        self.historical_sub_ticks
            .saturating_add(self.level_sub_ticks)
    }

    /// Returns total cumulative coarse work ticks across all workers and phases.
    pub const fn total_ticks(&self) -> clock::WorkTicks {
        clock::WorkTicks::from_sub_ticks(self.cumulative_sub_ticks())
    }

    /// Returns cumulative unweighted statistics for the current active phase/level.
    pub const fn stats(&self) -> &clock::UnweightedStats {
        &self.level_stats
    }

    /// Returns cumulative unweighted statistics across historical and current phases/levels.
    pub fn cumulative_stats(&self) -> clock::UnweightedStats {
        let mut combined = self.historical_stats;
        combined.merge(&self.level_stats);
        combined
    }

    /// Returns deterministic sub-ticks merged for `worker` in the current phase/level.
    pub fn worker_sub_ticks(&self, worker: clock::WorkerId) -> u64 {
        self.worker_sub_ticks.get(&worker).copied().unwrap_or(0)
    }

    /// Returns the number of epoch barriers merged so far.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Evaluates barrier stop conditions against optional `work_limit_sub_ticks` and `cancel`.
    pub fn check(
        &self,
        work_limit_sub_ticks: Option<u64>,
        cancel: Option<&clock::CancelToken>,
    ) -> clock::CheckOutcome {
        if cancel.is_some_and(clock::CancelToken::is_cancelled) {
            return clock::CheckOutcome::Stop(clock::StopReason::Cancelled);
        }
        if work_limit_sub_ticks.is_some_and(|limit| self.cumulative_sub_ticks() >= limit) {
            return clock::CheckOutcome::Stop(clock::StopReason::WorkLimit);
        }

        clock::CheckOutcome::Continue
    }
}
