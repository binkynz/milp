//! Worker-local fixed-point deterministic clocks, quantized frame caps, dummy isolation guards,
//! and global clock aggregation.
//!
//! Each worker maintains a lock-free [`DetClock`] accumulating deterministic work in fixed-point
//! sub-ticks (`SUB_TICK_SHIFT = 20`, so `2^20 = 1_048_576` sub-ticks equal one coarse work tick,
//! and `WORK_UNIT_SHIFT = 10`, so `2^10 = 1_024` sub-ticks equal one user-facing work unit)
//! across twelve [`CounterFamily`] buckets or direct shift increments. Algorithmic code inspects
//! only [`ClockView`], which exposes cumulative work spent without exposing root limits, frame
//! deadlines, remaining budgets, or wall-clock time. Sub-search phases bound effort via RAII
//! [`ClockFrame`] guards backed by [`ClockStack`], clamping deadlines to
//! `min(parent_deadline, now + own_cap)` using [`QuantizedCap`]. Read-only and speculative probes
//! enter an RAII [`DummyClockGuard`] to meter isolated work without mutating the solver clock.
//!
//! Frame caps come in two roles. Budget caps are planning budgets fixed from the model, the
//! policy, or committed work; besides bounding expiry they are readable through
//! [`DetClock::frame_budget_remaining_sub_ticks`], so a rule can decline a fixed-cost setup step
//! that cannot finish inside its frame instead of overshooting the deadline. Stop caps
//! ([`DetClock::push_stop_frame_sub_ticks`]) carry outer limits that may depend on the global
//! work limit; they bound expiry only and stay invisible to that accessor. Expiry is a pure stop,
//! so every decision taken before a stop is identical under a limit `L` and any larger limit,
//! which keeps the strict prefix property (frame budgets never depend on `limit - spent`).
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

/// Whole power-of-two deterministic work ticks (`sub_ticks >> WorkTicks::TICK_SHIFT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkTicks(u64);

impl WorkTicks {
    /// Bit shift converting sub-ticks into whole work ticks (`1 << 20 = 1_048_576`).
    pub const TICK_SHIFT: u32 = DetClock::SUB_TICK_SHIFT;

    /// Sub-ticks per unit work tick (`1_048_576`).
    pub const UNITS_PER_TICK: u64 = DetClock::SUB_TICKS_PER_TICK;

    /// Wraps an explicit whole tick count.
    pub const fn new(ticks: u64) -> WorkTicks {
        WorkTicks(ticks)
    }

    /// Converts deterministic sub-ticks to whole work ticks (`sub_ticks >> TICK_SHIFT`).
    pub const fn from_sub_ticks(sub_ticks: u64) -> WorkTicks {
        WorkTicks(sub_ticks >> WorkTicks::TICK_SHIFT)
    }

    /// Returns the whole tick count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns the saturating sub-tick floor corresponding to this tick count.
    pub const fn sub_ticks_floor(self) -> u64 {
        self.0.saturating_mul(WorkTicks::UNITS_PER_TICK)
    }
}

/// Decimal-bucketed quantized deterministic work cap preventing cross-CPU floating-point drift on
/// frame and heuristic stopping boundaries.
///
/// Rounds non-zero bounds upward through decimal resolution buckets (`<100` exact, `<1_000`
/// multiple of `10`, `<10_000` multiple of `100`, `<100_000` multiple of `1_000`, otherwise
/// multiple of `10_000`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QuantizedCap {
    sub_ticks: u64,
}

impl QuantizedCap {
    /// Zero work cap (`0` sub-ticks).
    pub const ZERO: QuantizedCap = QuantizedCap { sub_ticks: 0 };

    /// Unbounded saturating work cap (`u64::MAX` sub-ticks).
    pub const UNBOUNDED: QuantizedCap = QuantizedCap {
        sub_ticks: u64::MAX,
    };

    /// Quantizes a whole-tick limit via decimal round-up buckets and converts to sub-ticks.
    pub const fn from_ticks(ticks: u64) -> QuantizedCap {
        let bucketed = QuantizedCap::bucket_ceil(ticks);
        QuantizedCap {
            sub_ticks: bucketed.saturating_mul(DetClock::SUB_TICKS_PER_TICK),
        }
    }

    /// Quantizes a raw sub-tick limit directly via decimal round-up buckets.
    pub const fn from_sub_ticks(sub_ticks: u64) -> QuantizedCap {
        QuantizedCap {
            sub_ticks: QuantizedCap::bucket_ceil(sub_ticks),
        }
    }

    /// Quantizes a steering-derived floating-point tick limit monotonically without cross-CPU ULP
    /// boundary drift.
    pub fn from_ticks_f64(ticks: f64) -> QuantizedCap {
        if ticks.is_nan() || ticks <= 0.0 {
            return QuantizedCap::ZERO;
        }
        const MAX_WHOLE_TICKS: u64 = u64::MAX >> DetClock::SUB_TICK_SHIFT;
        if !ticks.is_finite() || ticks >= (MAX_WHOLE_TICKS as f64) {
            return QuantizedCap::UNBOUNDED;
        }
        if ticks < 100.0 {
            let scaled = (ticks * (DetClock::SUB_TICKS_PER_TICK as f64)).ceil();
            let raw_sub = if scaled >= (u64::MAX as f64) {
                u64::MAX
            } else {
                scaled as u64
            };
            let ceil_100 = 100_u64.saturating_mul(DetClock::SUB_TICKS_PER_TICK);
            return QuantizedCap {
                sub_ticks: QuantizedCap::bucket_ceil(raw_sub).min(ceil_100),
            };
        }

        QuantizedCap::from_ticks(ticks.ceil() as u64)
    }

    /// Returns the quantized cap in fixed-point sub-ticks.
    pub const fn sub_ticks(self) -> u64 {
        self.sub_ticks
    }

    /// Returns the whole-tick floor of this quantized cap.
    pub const fn ticks_floor(self) -> u64 {
        self.sub_ticks >> DetClock::SUB_TICK_SHIFT
    }

    /// Returns the whole-tick ceiling of this quantized cap.
    pub const fn ticks_ceil(self) -> u64 {
        self.sub_ticks.div_ceil(DetClock::SUB_TICKS_PER_TICK)
    }

    /// Returns a floating-point tick approximation for steering only.
    pub fn as_f64_ticks(self) -> f64 {
        (self.sub_ticks as f64) / (DetClock::SUB_TICKS_PER_TICK as f64)
    }

    const fn bucket_ceil(value: u64) -> u64 {
        let step = if value < 100 {
            return value;
        } else if value < 1_000 {
            10
        } else if value < 10_000 {
            100
        } else if value < 100_000 {
            1_000
        } else {
            10_000
        };

        let rem = value % step;
        if rem == 0 {
            value
        } else {
            value.saturating_add(step - rem)
        }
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
    start_sub_ticks: u64,
    deadline_sub_ticks: u64,
    budget_deadline_sub_ticks: Option<u64>,
}

/// Caps applied by one pushed [`ClockFrame`].
///
/// A budget cap is a planning budget derived from the model, the policy, or committed work; it
/// both bounds expiry and is visible through [`DetClock::frame_budget_remaining_sub_ticks`]. A
/// stop cap is a hard stop derived from an outer limit that may itself depend on the global work
/// limit (`limit - spent`); it bounds expiry only and is never visible to algorithmic decisions,
/// so work started before the stop behaves identically under any larger limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrameCaps {
    budget_sub_ticks: Option<u64>,
    stop_sub_ticks: Option<u64>,
}

/// Worker-local stack of nested sub-search deadline frames.
///
/// Each pushed frame clamps its absolute sub-tick deadline to
/// `min(parent_deadline, now.saturating_add(own_cap_sub_ticks))`, ensuring nested phases can only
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

    /// Returns the active innermost frame deadline in sub-ticks, or `None` if no frame is open.
    pub fn current_deadline(&self) -> Option<u64> {
        self.frames.last().map(|frame| frame.deadline_sub_ticks)
    }

    /// Returns `true` when at least one frame is open and `now_sub_ticks >= current_deadline`.
    pub fn is_expired(&self, now_sub_ticks: u64) -> bool {
        self.current_deadline()
            .is_some_and(|deadline| now_sub_ticks >= deadline)
    }

    /// Returns the innermost budget deadline in sub-ticks: the minimum over every open frame's
    /// budget cap, ignoring stop caps, or `None` if no budget cap is open.
    pub fn current_budget_deadline(&self) -> Option<u64> {
        self.frames
            .last()
            .and_then(|frame| frame.budget_deadline_sub_ticks)
    }

    fn push(&mut self, now_sub_ticks: u64, caps: FrameCaps) -> (usize, u64) {
        let prev_len = self.frames.len();
        let parent_budget = self.current_budget_deadline();
        let own_budget = caps
            .budget_sub_ticks
            .map(|cap| now_sub_ticks.saturating_add(cap));
        let own_stop = caps
            .stop_sub_ticks
            .map(|cap| now_sub_ticks.saturating_add(cap));
        let budget_deadline_sub_ticks = min_deadline(parent_budget, own_budget);
        let own_deadline = min_deadline(own_budget, own_stop).unwrap_or(u64::MAX);
        let deadline_sub_ticks = match self.current_deadline() {
            Some(parent) => parent.min(own_deadline),
            None => own_deadline,
        };
        self.frames.push(FrameEntry {
            start_sub_ticks: now_sub_ticks,
            deadline_sub_ticks,
            budget_deadline_sub_ticks,
        });

        (prev_len, deadline_sub_ticks)
    }

    fn truncate(&mut self, len: usize) {
        self.frames.truncate(len);
    }
}

fn min_deadline(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    }
}

#[derive(Clone, Debug, Default)]
struct ClockLane {
    sub_ticks: u64,
    stats: UnweightedStats,
    flushed_sub_ticks: u64,
    flushed_stats: UnweightedStats,
    stack: ClockStack,
}

/// Lock-free, worker-local monotonic deterministic clock (`Send`, zero locks) accumulating
/// fixed-point sub-ticks (`2^20 = 1_048_576` sub-ticks per unit work).
#[derive(Clone, Debug)]
pub struct DetClock {
    worker: WorkerId,
    weights: FamilyWeights,
    active: ClockLane,
    saved: Vec<ClockLane>,
    dummy_total_sub_ticks: u64,
}

impl DetClock {
    /// Bit shift from fixed-point sub-ticks to unit work (`2^20 = 1_048_576` sub-ticks/tick).
    pub const SUB_TICK_SHIFT: u32 = 20;

    /// Sub-ticks per unit deterministic work (`1_048_576`).
    pub const SUB_TICKS_PER_TICK: u64 = 1_u64 << DetClock::SUB_TICK_SHIFT;

    /// Bit shift from fixed-point sub-ticks to user-facing work units (`2^10 = 1_024`
    /// sub-ticks per work unit, so `1` coarse work tick equals `1_024` work units).
    pub const WORK_UNIT_SHIFT: u32 = 10;

    /// Sub-ticks per user-facing deterministic work unit (`1_024`).
    pub const SUB_TICKS_PER_WORK_UNIT: u64 = 1_u64 << DetClock::WORK_UNIT_SHIFT;

    /// Converts user-facing deterministic work units into fixed-point sub-ticks
    /// (`work_units.saturating_mul(DetClock::SUB_TICKS_PER_WORK_UNIT)`).
    pub const fn work_units_to_sub_ticks(work_units: u64) -> u64 {
        work_units.saturating_mul(DetClock::SUB_TICKS_PER_WORK_UNIT)
    }

    /// Converts fixed-point sub-ticks into user-facing deterministic work units
    /// (`sub_ticks >> DetClock::WORK_UNIT_SHIFT`).
    pub const fn sub_ticks_to_work_units(sub_ticks: u64) -> u64 {
        sub_ticks >> DetClock::WORK_UNIT_SHIFT
    }

    /// Creates a zeroed deterministic clock for `worker` priced by `weights`.
    pub fn new(worker: WorkerId, weights: FamilyWeights) -> DetClock {
        DetClock {
            worker,
            weights,
            active: ClockLane::default(),
            saved: Vec::new(),
            dummy_total_sub_ticks: 0,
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

    /// Saturatingly records `count` operations in `family`, incrementing monotonic sub-ticks.
    pub fn record(&mut self, family: CounterFamily, count: u64) {
        self.active.stats.record(family, count);
        let delta = self.weights.charge_for(family, count);
        self.active.sub_ticks = self.active.sub_ticks.saturating_add(delta);
    }

    /// Saturatingly advances sub-ticks by `ops << shift` without consulting wall-clock time.
    pub fn tick(&mut self, ops: u64, shift: u32) {
        if ops == 0 {
            return;
        }
        let delta = if shift >= 64 {
            u64::MAX
        } else {
            u64::try_from(u128::from(ops) << shift).unwrap_or(u64::MAX)
        };
        self.active.sub_ticks = self.active.sub_ticks.saturating_add(delta);
    }

    /// Saturatingly adds `sub_ticks` directly to the active clock lane.
    pub fn charge_sub_ticks(&mut self, sub_ticks: u64) {
        self.active.sub_ticks = self.active.sub_ticks.saturating_add(sub_ticks);
    }

    /// Returns cumulative deterministic sub-ticks recorded on the currently active lane.
    pub const fn spent_sub_ticks(&self) -> u64 {
        self.active.sub_ticks
    }

    /// Returns cumulative whole work ticks recorded on the active lane.
    pub const fn spent_ticks(&self) -> WorkTicks {
        WorkTicks::from_sub_ticks(self.active.sub_ticks)
    }

    /// Returns floating-point work ticks recorded on the active lane for steering only.
    pub fn spent_ticks_f64(&self) -> f64 {
        (self.active.sub_ticks as f64) / (DetClock::SUB_TICKS_PER_TICK as f64)
    }

    /// Returns sub-ticks recorded on the active lane since the previous [`DetClock::take_delta`].
    pub const fn unflushed_sub_ticks(&self) -> u64 {
        self.active
            .sub_ticks
            .saturating_sub(self.active.flushed_sub_ticks)
    }

    /// Returns the unweighted operation count recorded for `family` on the active lane.
    pub const fn family_count(&self, family: CounterFamily) -> u64 {
        self.active.stats.get(family)
    }

    /// Returns a copy of all unweighted operation counts on the active lane.
    pub const fn stats(&self) -> UnweightedStats {
        self.active.stats
    }

    /// Returns a read-only algorithmic view exposing only cumulative spent work.
    pub fn view(&self) -> ClockView<'_> {
        ClockView {
            spent_sub_ticks: self.active.sub_ticks,
            stats: &self.active.stats,
        }
    }

    /// Returns the current [`ClockStack`] nesting depth on the active lane.
    pub fn frame_depth(&self) -> usize {
        self.active.stack.depth()
    }

    /// Returns `true` if the active innermost [`ClockFrame`] (if any) has reached its deadline.
    pub fn is_frame_expired(&self) -> bool {
        self.active.stack.is_expired(self.active.sub_ticks)
    }

    /// Opens an RAII [`ClockFrame`] capped at `min(parent_deadline, now + cap.sub_ticks())`.
    pub fn push_frame(&mut self, cap: QuantizedCap) -> ClockFrame<'_> {
        self.push_frame_sub_ticks(cap.sub_ticks())
    }

    /// Opens an RAII [`ClockFrame`] capped at `min(parent_deadline, now + own_cap_sub_ticks)`.
    ///
    /// The cap is a planning budget: it is visible through
    /// [`DetClock::frame_budget_remaining_sub_ticks`] inside the frame.
    pub fn push_frame_sub_ticks(&mut self, own_cap_sub_ticks: u64) -> ClockFrame<'_> {
        self.push_frame_with_caps(FrameCaps {
            budget_sub_ticks: Some(own_cap_sub_ticks),
            stop_sub_ticks: None,
        })
    }

    /// Opens an RAII [`ClockFrame`] whose expiry is `min(parent_deadline, now + stop_sub_ticks)`
    /// but which adds no planning budget.
    ///
    /// Use this for caps derived from an outer limit that may depend on the global work limit
    /// (such as the remaining global work): expiry still stops the enclosed work at the limit,
    /// while [`DetClock::frame_budget_remaining_sub_ticks`] keeps reporting only the enclosing
    /// budget frames, so decisions taken before the stop are identical under any larger limit.
    pub fn push_stop_frame_sub_ticks(&mut self, stop_sub_ticks: u64) -> ClockFrame<'_> {
        self.push_frame_with_caps(FrameCaps {
            budget_sub_ticks: None,
            stop_sub_ticks: Some(stop_sub_ticks),
        })
    }

    /// Opens an RAII [`ClockFrame`] with planning budget `budget_sub_ticks` and an optional hard
    /// stop `stop_sub_ticks` (see [`DetClock::push_stop_frame_sub_ticks`]); expiry is the
    /// minimum of the parent deadline and both caps.
    pub fn push_bounded_frame_sub_ticks(
        &mut self,
        budget_sub_ticks: u64,
        stop_sub_ticks: Option<u64>,
    ) -> ClockFrame<'_> {
        self.push_frame_with_caps(FrameCaps {
            budget_sub_ticks: Some(budget_sub_ticks),
            stop_sub_ticks,
        })
    }

    /// Returns the deterministic work still available to planning decisions in the active
    /// frame: the innermost budget deadline minus the work spent, in sub-ticks, or `None` when
    /// no budget frame is open.
    ///
    /// Both operands are deterministic work counts (frame caps are fixed when frames are pushed
    /// and spent work is charged by operation counts), so reading this never consults wall-clock
    /// time. Stop caps pushed via [`DetClock::push_stop_frame_sub_ticks`] are excluded, so the
    /// value never depends on the global work limit. Rules use it to decline a fixed-cost setup
    /// step that cannot complete within the frame instead of overshooting its deadline.
    pub fn frame_budget_remaining_sub_ticks(&self) -> Option<u64> {
        self.active
            .stack
            .current_budget_deadline()
            .map(|deadline| deadline.saturating_sub(self.active.sub_ticks))
    }

    fn push_frame_with_caps(&mut self, caps: FrameCaps) -> ClockFrame<'_> {
        let now_sub_ticks = self.active.sub_ticks;
        let (prev_len, deadline_sub_ticks) = self.active.stack.push(now_sub_ticks, caps);

        ClockFrame {
            clock: self,
            prev_len,
            start_sub_ticks: now_sub_ticks,
            deadline_sub_ticks,
        }
    }

    /// Enters an isolated RAII [`DummyClockGuard`] lane so speculative or read-only probes never
    /// mutate the solver clock.
    pub fn enter_dummy(&mut self) -> DummyClockGuard<'_> {
        let paused = std::mem::take(&mut self.active);
        self.saved.push(paused);

        DummyClockGuard {
            clock: self,
            finished: false,
        }
    }

    /// Returns `true` while inside one or more [`DummyClockGuard`] scopes.
    pub fn is_dummy(&self) -> bool {
        !self.saved.is_empty()
    }

    /// Returns the nesting depth of active [`DummyClockGuard`] scopes.
    pub fn dummy_depth(&self) -> usize {
        self.saved.len()
    }

    /// Returns cumulative sub-ticks charged inside completed [`DummyClockGuard`] scopes
    /// (diagnostic only; never merged into solver [`GlobalClock`] deltas).
    pub const fn dummy_sub_ticks_total(&self) -> u64 {
        self.dummy_total_sub_ticks
    }

    /// Extracts the incremental [`ClockDelta`] since the previous flush and advances the flushed
    /// baseline. Returns a zero delta if called while a [`DummyClockGuard`] is active.
    pub fn take_delta(&mut self) -> ClockDelta {
        if self.is_dummy() {
            return ClockDelta::zero(self.worker);
        }
        let current_sub = self.active.sub_ticks;
        let delta_stats = self.active.stats.diff(&self.active.flushed_stats);
        let delta_sub = current_sub.saturating_sub(self.active.flushed_sub_ticks);
        self.active.flushed_stats = self.active.stats;
        self.active.flushed_sub_ticks = current_sub;

        ClockDelta::new(self.worker, delta_stats, delta_sub)
    }

    fn exit_dummy(&mut self) -> u64 {
        let dummy_spent = self.active.sub_ticks;
        self.dummy_total_sub_ticks = self.dummy_total_sub_ticks.saturating_add(dummy_spent);
        if let Some(restored) = self.saved.pop() {
            self.active = restored;
        }

        dummy_spent
    }
}

/// Read-only algorithmic view over a worker's [`DetClock`].
///
/// Intentionally exposes only cumulative work spent (`spent_sub_ticks`, `spent_ticks`,
/// `spent_ticks_f64`, `family_count`, `stats`), keeping root limits, frame deadlines, remaining
/// budget, wall-clock safety nets, and cancellation tokens inaccessible to algorithmic decisions.
#[derive(Clone, Copy, Debug)]
pub struct ClockView<'a> {
    spent_sub_ticks: u64,
    stats: &'a UnweightedStats,
}

impl ClockView<'_> {
    /// Returns cumulative deterministic sub-ticks spent on the active clock lane.
    pub const fn spent_sub_ticks(&self) -> u64 {
        self.spent_sub_ticks
    }

    /// Returns cumulative whole work ticks spent on the active clock lane.
    pub const fn spent_ticks(&self) -> WorkTicks {
        WorkTicks::from_sub_ticks(self.spent_sub_ticks)
    }

    /// Returns floating-point work ticks spent on the active lane for steering only.
    pub fn spent_ticks_f64(&self) -> f64 {
        (self.spent_sub_ticks as f64) / (DetClock::SUB_TICKS_PER_TICK as f64)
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

/// RAII nested deadline frame on a worker's [`DetClock`].
///
/// Dropping or calling [`ClockFrame::finish`] automatically pops the frame and restores the
/// enclosing [`ClockStack`] depth.
#[derive(Debug)]
pub struct ClockFrame<'a> {
    clock: &'a mut DetClock,
    prev_len: usize,
    start_sub_ticks: u64,
    deadline_sub_ticks: u64,
}

impl ClockFrame<'_> {
    /// Records `count` operations in `family` on the underlying worker clock.
    pub fn record(&mut self, family: CounterFamily, count: u64) {
        self.clock.record(family, count);
    }

    /// Saturatingly advances sub-ticks by `ops << shift` on the underlying worker clock.
    pub fn tick(&mut self, ops: u64, shift: u32) {
        self.clock.tick(ops, shift);
    }

    /// Saturatingly adds `sub_ticks` directly to the underlying worker clock.
    pub fn charge_sub_ticks(&mut self, sub_ticks: u64) {
        self.clock.charge_sub_ticks(sub_ticks);
    }

    /// Returns a read-only [`ClockView`] of the underlying worker clock.
    pub fn view(&self) -> ClockView<'_> {
        self.clock.view()
    }

    /// Returns `true` if `spent_sub_ticks() >= frame_deadline`.
    pub const fn is_expired(&self) -> bool {
        self.clock.spent_sub_ticks() >= self.deadline_sub_ticks
    }

    /// Returns the sub-ticks elapsed since this frame was pushed.
    pub const fn elapsed_sub_ticks(&self) -> u64 {
        self.clock
            .spent_sub_ticks()
            .saturating_sub(self.start_sub_ticks)
    }

    /// Returns the current [`ClockStack`] nesting depth including this frame.
    pub fn depth(&self) -> usize {
        self.clock.frame_depth()
    }

    /// Opens a nested child frame clamped to `min(self.deadline, now + cap.sub_ticks())`.
    pub fn push_frame(&mut self, cap: QuantizedCap) -> ClockFrame<'_> {
        self.clock.push_frame(cap)
    }

    /// Opens a nested child frame clamped to `min(self.deadline, now + own_cap_sub_ticks)`.
    pub fn push_frame_sub_ticks(&mut self, own_cap_sub_ticks: u64) -> ClockFrame<'_> {
        self.clock.push_frame_sub_ticks(own_cap_sub_ticks)
    }

    /// Opens a nested stop-only child frame (see [`DetClock::push_stop_frame_sub_ticks`]).
    pub fn push_stop_frame_sub_ticks(&mut self, stop_sub_ticks: u64) -> ClockFrame<'_> {
        self.clock.push_stop_frame_sub_ticks(stop_sub_ticks)
    }

    /// Returns [`DetClock::frame_budget_remaining_sub_ticks`] of the underlying worker clock.
    pub fn budget_remaining_sub_ticks(&self) -> Option<u64> {
        self.clock.frame_budget_remaining_sub_ticks()
    }

    /// Enters an isolated [`DummyClockGuard`] without disturbing this enclosing frame.
    pub fn enter_dummy(&mut self) -> DummyClockGuard<'_> {
        self.clock.enter_dummy()
    }

    /// Returns a mutable reference to the underlying [`DetClock`].
    pub fn clock_mut(&mut self) -> &mut DetClock {
        self.clock
    }

    /// Closes this frame, pops it from the [`ClockStack`], and returns sub-ticks elapsed inside it.
    pub fn finish(self) -> u64 {
        let elapsed = self.elapsed_sub_ticks();
        self.clock.active.stack.truncate(self.prev_len);
        elapsed
    }
}

impl Drop for ClockFrame<'_> {
    fn drop(&mut self) {
        self.clock.active.stack.truncate(self.prev_len);
    }
}

/// RAII dummy-clock guard isolating speculative or read-only probes from solver clock accounting.
///
/// While active, operations charged to [`DummyClockGuard::clock_mut`] accumulate on a fresh
/// isolated lane starting at zero. Dropping or calling [`DummyClockGuard::finish`] restores the
/// suspended solver clock lane bit-for-bit.
#[derive(Debug)]
pub struct DummyClockGuard<'a> {
    clock: &'a mut DetClock,
    finished: bool,
}

impl DummyClockGuard<'_> {
    /// Returns sub-ticks charged within this isolated dummy probe so far.
    pub const fn elapsed_sub_ticks(&self) -> u64 {
        self.clock.spent_sub_ticks()
    }

    /// Returns a read-only [`ClockView`] of the isolated dummy lane.
    pub fn view(&self) -> ClockView<'_> {
        self.clock.view()
    }

    /// Returns a mutable reference to the underlying [`DetClock`] in dummy mode.
    pub fn clock_mut(&mut self) -> &mut DetClock {
        self.clock
    }

    /// Enters a nested isolated dummy scope.
    pub fn enter_dummy(&mut self) -> DummyClockGuard<'_> {
        self.clock.enter_dummy()
    }

    /// Exits this dummy scope, restores the suspended solver lane, and returns dummy sub-ticks
    /// spent.
    pub fn finish(mut self) -> u64 {
        self.finished = true;
        self.clock.exit_dummy()
    }
}

impl Drop for DummyClockGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            let _ = self.clock.exit_dummy();
        }
    }
}

const fn assert_send<T: Send>() {}
const fn assert_send_sync<T: Send + Sync>() {}

const _: () = {
    assert_send::<DetClock>();
    assert_send_sync::<WorkerId>();
    assert_send_sync::<DeterministicRng>();
    assert_send_sync::<CounterFamily>();
    assert_send_sync::<FamilyWeights>();
    assert_send_sync::<WorkTicks>();
    assert_send_sync::<QuantizedCap>();
    assert_send_sync::<CancelToken>();
    assert_send_sync::<StopReason>();
    assert_send_sync::<CheckOutcome>();
    assert_send_sync::<UnweightedStats>();
    assert_send_sync::<ClockDelta>();
    assert_send_sync::<ClockStack>();
    assert_send_sync::<GlobalClock>();
};
