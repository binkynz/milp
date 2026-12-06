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

mod family;
mod global;
#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub use family::{CounterFamily, FamilyWeights, NODE_BASE_OPS, SIMPLEX_PIVOT_OPS, UnweightedStats};
pub use global::{ClockDelta, DeterministicRng, GlobalClock};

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
