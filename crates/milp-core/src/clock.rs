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
//! [`BudgetFrame`] and [`StopFrame`] carry the role in the type: only the former exposes a
//! remaining planning budget.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.
//! - Guy L. Steele Jr., Doug Lea, Christine H. Flood (2014). Fast splittable pseudorandom number
//!   generators. In Proceedings of OOPSLA 2014, ACM, pp. 453-472.

mod family;
mod frame;
mod global;
mod reserve;
#[cfg(test)]
mod tests;
mod typed_frame;

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::util;

pub use self::family::{
    CounterFamily, FamilyWeights, NODE_BASE_OPS, SIMPLEX_PIVOT_OPS, UnweightedStats,
};
pub use self::frame::{ClockFrame, ClockStack, ClockView, DummyClockGuard, StopRun, ZeroStop};
pub use self::global::{ClockDelta, DeterministicRng, GlobalClock};
pub use self::reserve::ReservePolicy;
pub use self::typed_frame::{BudgetFrame, StopFrame};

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
    #[must_use]
    pub fn new() -> CancelToken {
        CancelToken(Arc::new(AtomicBool::new(false)))
    }

    /// Signals cancellation to all holders of this token.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Returns `true` once cancellation has been signaled.
    #[inline]
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    /// Borrows the underlying atomic flag for downstream cooperative cancellation checks.
    #[must_use]
    pub fn as_atomic(&self) -> &AtomicBool {
        &self.0
    }

    /// Returns `true` if `cancel` is present and has cancellation signaled.
    #[inline]
    #[must_use]
    pub fn any_cancelled(cancel: Option<&CancelToken>) -> bool {
        cancel.is_some_and(CancelToken::is_cancelled)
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

/// Outcome of a budgeted computation, keeping an exhausted budget or a cancellation distinct
/// from a finished answer that happens to be empty or infeasible.
#[must_use = "an unfinished computation proves nothing; handle `Incomplete` and `Cancelled`"]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Budgeted<T> {
    /// Finished within its frame, so the value is the full answer.
    Complete(T),
    /// The frame expired first.
    Incomplete {
        /// Sound best result found before expiry, if any.
        partial: Option<T>,
    },
    /// Cancellation was signaled first.
    Cancelled {
        /// Sound best result found before cancellation, if any.
        partial: Option<T>,
    },
}

impl<T> Budgeted<T> {
    /// Returns `true` if the computation finished ([`Budgeted::Complete`]).
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self, Budgeted::Complete(_))
    }

    /// Returns the full or best partial value, dropping why the computation ended.
    #[must_use]
    pub fn into_partial(self) -> Option<T> {
        match self {
            Budgeted::Complete(value) => Some(value),
            Budgeted::Incomplete { partial } | Budgeted::Cancelled { partial } => partial,
        }
    }

    /// Applies `f` to the full or partial value, keeping how the computation ended.
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Budgeted<U> {
        match self {
            Budgeted::Complete(value) => Budgeted::Complete(f(value)),
            Budgeted::Incomplete { partial } => Budgeted::Incomplete {
                partial: partial.map(f),
            },
            Budgeted::Cancelled { partial } => Budgeted::Cancelled {
                partial: partial.map(f),
            },
        }
    }
}

/// Lock-free, worker-local monotonic deterministic clock (`Send`, zero locks) accumulating
/// fixed-point sub-ticks (`2^20 = 1_048_576` sub-ticks per unit work).
#[derive(Clone, Debug)]
pub struct DetClock {
    worker: WorkerId,
    weights: FamilyWeights,
    active: frame::ClockLane,
    saved: Vec<frame::ClockLane>,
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
            active: frame::ClockLane::default(),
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

    /// Records a scan over `len` entries in [`CounterFamily::Scan`].
    pub fn record_scan(&mut self, len: usize) {
        self.record(CounterFamily::Scan, util::sat_u64(len));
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
    #[inline]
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
        self.push_frame_with_caps(frame::FrameCaps {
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
        self.push_frame_with_caps(frame::FrameCaps {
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
        self.push_frame_with_caps(frame::FrameCaps {
            budget_sub_ticks: Some(budget_sub_ticks),
            stop_sub_ticks,
        })
    }

    /// Opens a [`BudgetFrame`] with planning budget `budget_sub_ticks` and an optional hard stop
    /// `stop_sub_ticks`, bounded exactly as [`DetClock::push_bounded_frame_sub_ticks`].
    pub fn push_budget_frame_sub_ticks(
        &mut self,
        budget_sub_ticks: u64,
        stop_sub_ticks: Option<u64>,
    ) -> BudgetFrame<'_> {
        let own_deadline = self.active.sub_ticks.saturating_add(budget_sub_ticks);
        let budget_deadline_sub_ticks = self
            .active
            .stack
            .current_budget_deadline()
            .map_or(own_deadline, |parent| parent.min(own_deadline));

        BudgetFrame {
            frame: self.push_bounded_frame_sub_ticks(budget_sub_ticks, stop_sub_ticks),
            budget_deadline_sub_ticks,
        }
    }

    /// Opens a [`StopFrame`], bounded exactly as [`DetClock::push_stop_frame_sub_ticks`].
    pub fn push_typed_stop_frame_sub_ticks(&mut self, stop_sub_ticks: u64) -> StopFrame<'_> {
        StopFrame {
            frame: self.push_stop_frame_sub_ticks(stop_sub_ticks),
        }
    }

    /// Runs `op` inside a [`StopFrame`] when `stop_sub_ticks` is `Some`, or directly otherwise, and
    /// reports whether that frame was expired on exit.
    ///
    /// The stop bounds expiry only (see [`DetClock::push_stop_frame_sub_ticks`]), and `zero` says
    /// what a stop of no work at all means.
    pub fn run_with_stop<T>(
        &mut self,
        stop_sub_ticks: Option<u64>,
        zero: ZeroStop,
        op: impl FnOnce(&mut DetClock) -> T,
    ) -> StopRun<T> {
        let Some(stop) = stop_sub_ticks else {
            return StopRun {
                value: op(self),
                expired: false,
            };
        };
        let mut frame = self.push_typed_stop_frame_sub_ticks(zero.applied_to(stop));
        let value = op(frame.clock_mut());

        StopRun {
            value,
            expired: frame.is_expired(),
        }
    }

    /// Returns the work left before the innermost frame expires, whichever of its budget and stop
    /// deadlines is nearer, in sub-ticks, or `None` when no frame is open.
    ///
    /// For forwarding a hard stop only, never for planning: the value may depend on the global
    /// work limit, so a decision read from it would differ under a larger limit. Plan with
    /// [`DetClock::frame_budget_remaining_sub_ticks`] instead.
    #[must_use]
    pub fn effective_stop_remaining_sub_ticks(&self) -> Option<u64> {
        self.active
            .stack
            .current_deadline()
            .map(|deadline| deadline.saturating_sub(self.active.sub_ticks))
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

    fn push_frame_with_caps(&mut self, caps: frame::FrameCaps) -> ClockFrame<'_> {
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
