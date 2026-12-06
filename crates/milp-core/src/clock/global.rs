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
    raw_units: u64,
}

impl ClockDelta {
    /// Creates a clock delta for `worker` carrying incremental `stats` and `raw_units`.
    pub const fn new(
        worker: clock::WorkerId,
        stats: clock::UnweightedStats,
        raw_units: u64,
    ) -> ClockDelta {
        ClockDelta {
            worker,
            stats,
            raw_units,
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

    /// Returns the incremental priced raw work units.
    pub const fn raw_units(&self) -> u64 {
        self.raw_units
    }
}

/// Coordinator-owned deterministic clock aggregating worker [`ClockDelta`]s at epoch barriers.
#[derive(Clone, Debug)]
pub struct GlobalClock {
    weights: clock::FamilyWeights,
    worker_raw: BTreeMap<clock::WorkerId, u64>,
    worker_stats: BTreeMap<clock::WorkerId, clock::UnweightedStats>,
    total_raw: u64,
    total_stats: clock::UnweightedStats,
    epoch: u64,
}

impl GlobalClock {
    /// Creates an empty global clock priced by `weights`.
    pub fn new(weights: clock::FamilyWeights) -> GlobalClock {
        GlobalClock {
            weights,
            worker_raw: BTreeMap::new(),
            worker_stats: BTreeMap::new(),
            total_raw: 0,
            total_stats: clock::UnweightedStats::default(),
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
    pub const fn total_ticks(&self) -> clock::WorkTicks {
        clock::WorkTicks::from_raw(self.total_raw)
    }

    /// Returns cumulative unweighted statistics across all workers.
    pub const fn stats(&self) -> &clock::UnweightedStats {
        &self.total_stats
    }

    /// Returns cumulative raw work units merged for `worker`.
    pub fn worker_raw(&self, worker: clock::WorkerId) -> u64 {
        self.worker_raw.get(&worker).copied().unwrap_or(0)
    }

    /// Returns the number of epoch barriers merged so far.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Evaluates barrier stop conditions against optional `work_limit_raw` and `cancel`.
    pub fn check(
        &self,
        work_limit_raw: Option<u64>,
        cancel: Option<&clock::CancelToken>,
    ) -> clock::CheckOutcome {
        if cancel.is_some_and(clock::CancelToken::is_cancelled) {
            return clock::CheckOutcome::Stop(clock::StopReason::Cancelled);
        }
        if work_limit_raw.is_some_and(|limit| self.total_raw >= limit) {
            return clock::CheckOutcome::Stop(clock::StopReason::WorkLimit);
        }

        clock::CheckOutcome::Continue
    }
}
