//! Nested deadline stacks, read-only clock views, RAII deadline frames, and dummy isolation
//! guards for [`super::DetClock`].

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrameEntry {
    start_sub_ticks: u64,
    budget_deadline_sub_ticks: Option<u64>,
    stop_deadline_sub_ticks: Option<u64>,
}

impl FrameEntry {
    #[inline]
    fn deadline_sub_ticks(&self) -> u64 {
        min_deadline(self.budget_deadline_sub_ticks, self.stop_deadline_sub_ticks)
            .unwrap_or(u64::MAX)
    }
}

/// Caps applied by one pushed [`ClockFrame`].
///
/// A budget cap is a planning budget derived from the model, the policy, or committed work; it
/// both bounds expiry and is visible through [`super::DetClock::frame_budget_remaining_sub_ticks`]. A
/// stop cap is a hard stop derived from an outer limit that may itself depend on the global work
/// limit (`limit - spent`); it bounds expiry only and is never visible to algorithmic decisions,
/// so work started before the stop behaves identically under any larger limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FrameCaps {
    pub(super) budget_sub_ticks: Option<u64>,
    pub(super) stop_sub_ticks: Option<u64>,
}

/// Worker-local stack of nested sub-search deadline frames.
///
/// Each frame tracks its budget and stop deadlines separately, each clamped to the parent's
/// deadline of the same role; the effective deadline is the smaller of the two. Nested phases can
/// only tighten their inherited bounds and never observe global root limits.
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
    #[inline]
    pub fn current_deadline(&self) -> Option<u64> {
        self.frames.last().map(FrameEntry::deadline_sub_ticks)
    }

    /// Returns `true` when at least one frame is open and `now_sub_ticks >= current_deadline`.
    #[inline]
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

    /// Returns the innermost stop deadline in sub-ticks: the minimum over every open frame's
    /// stop cap, ignoring budget caps, or `None` if no stop cap is open.
    ///
    /// May depend on the global work limit, so it must never steer algorithmic decisions.
    pub fn current_stop_deadline(&self) -> Option<u64> {
        self.frames
            .last()
            .and_then(|frame| frame.stop_deadline_sub_ticks)
    }

    pub(super) fn push(&mut self, now_sub_ticks: u64, caps: FrameCaps) -> (usize, u64) {
        let prev_len = self.frames.len();
        let own_deadline = |cap: u64| now_sub_ticks.saturating_add(cap);
        let entry = FrameEntry {
            start_sub_ticks: now_sub_ticks,
            budget_deadline_sub_ticks: min_deadline(
                self.current_budget_deadline(),
                caps.budget_sub_ticks.map(own_deadline),
            ),
            stop_deadline_sub_ticks: min_deadline(
                self.current_stop_deadline(),
                caps.stop_sub_ticks.map(own_deadline),
            ),
        };
        self.frames.push(entry);

        (prev_len, entry.deadline_sub_ticks())
    }

    pub(super) fn truncate(&mut self, len: usize) {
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
pub(super) struct ClockLane {
    pub(super) sub_ticks: u64,
    pub(super) stats: super::UnweightedStats,
    pub(super) flushed_sub_ticks: u64,
    pub(super) flushed_stats: super::UnweightedStats,
    pub(super) stack: ClockStack,
}

/// What a stop of zero sub-ticks means to [`super::DetClock::run_with_stop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroStop {
    /// Raise it to one sub-tick, so the operation starts inside a live frame and expires with its
    /// first charge.
    FloorToOne,
    /// Take it literally: the operation starts inside a frame that is expired already.
    AlreadyExpired,
}

impl ZeroStop {
    pub(super) const fn applied_to(self, stop_sub_ticks: u64) -> u64 {
        match self {
            ZeroStop::FloorToOne if stop_sub_ticks == 0 => 1,
            ZeroStop::FloorToOne | ZeroStop::AlreadyExpired => stop_sub_ticks,
        }
    }
}

/// Result of one [`super::DetClock::run_with_stop`] call.
#[must_use = "an expired run was cut by its stop, so its value may be incomplete"]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopRun<T> {
    /// What the operation returned.
    pub value: T,
    /// Whether the frame had reached its deadline on exit; always `false` without a stop.
    pub expired: bool,
}

/// Read-only algorithmic view over a worker's [`super::DetClock`].
///
/// Intentionally exposes only cumulative work spent (`spent_sub_ticks`, `spent_ticks`,
/// `spent_ticks_f64`, `family_count`, `stats`), keeping root limits, frame deadlines, remaining
/// budget, wall-clock safety nets, and cancellation tokens inaccessible to algorithmic decisions.
#[derive(Clone, Copy, Debug)]
pub struct ClockView<'a> {
    pub(super) spent_sub_ticks: u64,
    pub(super) stats: &'a super::UnweightedStats,
}

impl ClockView<'_> {
    /// Returns cumulative deterministic sub-ticks spent on the active clock lane.
    pub const fn spent_sub_ticks(&self) -> u64 {
        self.spent_sub_ticks
    }

    /// Returns cumulative whole work ticks spent on the active clock lane.
    pub const fn spent_ticks(&self) -> super::WorkTicks {
        super::WorkTicks::from_sub_ticks(self.spent_sub_ticks)
    }

    /// Returns floating-point work ticks spent on the active lane for steering only.
    pub fn spent_ticks_f64(&self) -> f64 {
        (self.spent_sub_ticks as f64) / (super::DetClock::SUB_TICKS_PER_TICK as f64)
    }

    /// Returns the unweighted operation count recorded for `family`.
    pub const fn family_count(&self, family: super::CounterFamily) -> u64 {
        self.stats.get(family)
    }

    /// Returns the worker's unweighted operation statistics.
    pub const fn stats(&self) -> &super::UnweightedStats {
        self.stats
    }
}

/// RAII nested deadline frame on a worker's [`super::DetClock`].
///
/// Dropping or calling [`ClockFrame::finish`] automatically pops the frame and restores the
/// enclosing [`ClockStack`] depth.
#[derive(Debug)]
pub struct ClockFrame<'a> {
    pub(super) clock: &'a mut super::DetClock,
    pub(super) prev_len: usize,
    pub(super) start_sub_ticks: u64,
    pub(super) deadline_sub_ticks: u64,
}

impl ClockFrame<'_> {
    /// Records `count` operations in `family` on the underlying worker clock.
    pub fn record(&mut self, family: super::CounterFamily, count: u64) {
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
    pub fn push_frame(&mut self, cap: super::QuantizedCap) -> ClockFrame<'_> {
        self.clock.push_frame(cap)
    }

    /// Opens a nested child frame clamped to `min(self.deadline, now + own_cap_sub_ticks)`.
    pub fn push_frame_sub_ticks(&mut self, own_cap_sub_ticks: u64) -> ClockFrame<'_> {
        self.clock.push_frame_sub_ticks(own_cap_sub_ticks)
    }

    /// Opens a nested stop-only child frame (see [`super::DetClock::push_stop_frame_sub_ticks`]).
    pub fn push_stop_frame_sub_ticks(&mut self, stop_sub_ticks: u64) -> ClockFrame<'_> {
        self.clock.push_stop_frame_sub_ticks(stop_sub_ticks)
    }

    /// Returns [`super::DetClock::frame_budget_remaining_sub_ticks`] of the underlying worker clock.
    pub fn budget_remaining_sub_ticks(&self) -> Option<u64> {
        self.clock.frame_budget_remaining_sub_ticks()
    }

    /// Returns hard-stop sub-ticks remaining until this frame's effective deadline
    /// (`min(parent_deadline, own_budget, own_stop) - spent`), or `0` once expired.
    ///
    /// Unlike [`ClockFrame::budget_remaining_sub_ticks`], this includes enclosing stop caps
    /// derived from global work limits. Callers must use this value strictly to propagate a
    /// hard stop ceiling into an isolated child solver clock (never for algorithmic planning
    /// decisions that must remain prefix-deterministic across global work limits).
    #[must_use]
    pub const fn stop_remaining_sub_ticks(&self) -> u64 {
        self.deadline_sub_ticks
            .saturating_sub(self.clock.spent_sub_ticks())
    }

    /// Enters an isolated [`DummyClockGuard`] without disturbing this enclosing frame.
    pub fn enter_dummy(&mut self) -> DummyClockGuard<'_> {
        self.clock.enter_dummy()
    }

    /// Returns a mutable reference to the underlying [`super::DetClock`].
    pub fn clock_mut(&mut self) -> &mut super::DetClock {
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
    pub(super) clock: &'a mut super::DetClock,
    pub(super) finished: bool,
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

    /// Returns a mutable reference to the underlying [`super::DetClock`] in dummy mode.
    pub fn clock_mut(&mut self) -> &mut super::DetClock {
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
