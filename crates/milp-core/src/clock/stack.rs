//! Pure sans-IO [`ClockStack`], read-only [`ClockView`], and typed RAII deadline/isolation guards.
//!
//! [`ClockStack`] stores an active lane and a stack of isolated dummy lanes. Every state
//! transition is pure, synchronous, allocation-free on hot charges, and derives
//! `Clone + Debug + PartialEq + Eq + Hash` for exhaustive model checking.

use super::{
    BudgetCap, ClockDelta, CounterFamily, Deadline, FamilyWeights, Ops, StopCap, UnweightedStats,
    Work, WorkMark,
};
use crate::coord::WorkerId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FrameEntry {
    start: WorkMark,
    budget_deadline: Deadline,
    stop_deadline: Deadline,
}

impl FrameEntry {
    #[inline]
    fn effective_deadline(&self) -> Deadline {
        self.budget_deadline.tighten(self.stop_deadline)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct ClockLane {
    now: WorkMark,
    stats: UnweightedStats,
    flushed_at: WorkMark,
    flushed_stats: UnweightedStats,
    frames: Vec<FrameEntry>,
}

impl ClockLane {
    #[inline]
    fn current_budget_deadline(&self) -> Deadline {
        self.frames
            .last()
            .map_or(Deadline::NONE, |frame| frame.budget_deadline)
    }

    #[inline]
    fn current_stop_deadline(&self) -> Deadline {
        self.frames
            .last()
            .map_or(Deadline::NONE, |frame| frame.stop_deadline)
    }

    #[inline]
    fn current_effective_deadline(&self) -> Deadline {
        self.frames
            .last()
            .map_or(Deadline::NONE, FrameEntry::effective_deadline)
    }

    fn push_frame(&mut self, budget: Option<BudgetCap>, stop: Option<StopCap>) -> usize {
        let prev_depth = self.frames.len();
        let own_budget =
            Deadline::from_option(budget.map(|cap| self.now.saturating_add(cap.get())));
        let own_stop = Deadline::from_option(stop.map(|cap| self.now.saturating_add(cap.get())));
        let entry = FrameEntry {
            start: self.now,
            budget_deadline: self.current_budget_deadline().tighten(own_budget),
            stop_deadline: self.current_stop_deadline().tighten(own_stop),
        };
        self.frames.push(entry);
        prev_depth
    }

    fn pop_to(&mut self, depth: usize) {
        self.frames.truncate(depth);
    }

    #[inline]
    fn is_expired(&self) -> bool {
        self.current_effective_deadline().is_reached(self.now)
    }
}

/// Pure sans-IO hierarchical clock stack supporting nested budget/stop deadlines and
/// nested isolated dummy lanes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ClockStack {
    active: ClockLane,
    dummies: Vec<ClockLane>,
}

impl ClockStack {
    /// Creates an empty clock stack at [`WorkMark::ZERO`].
    #[must_use]
    pub fn new() -> ClockStack {
        ClockStack {
            active: ClockLane::default(),
            dummies: Vec::new(),
        }
    }

    #[inline]
    fn lane(&self) -> &ClockLane {
        self.dummies.last().unwrap_or(&self.active)
    }

    #[inline]
    fn lane_mut(&mut self) -> &mut ClockLane {
        self.dummies.last_mut().unwrap_or(&mut self.active)
    }

    /// Returns the active lane's current monotonic [`WorkMark`].
    #[inline]
    #[must_use]
    pub fn now(&self) -> WorkMark {
        self.lane().now
    }

    /// Returns a read-only [`ClockView`] exposing only `now` and committed [`Ops`].
    #[must_use]
    pub fn view(&self) -> ClockView<'_> {
        let lane = self.lane();
        ClockView {
            now: lane.now,
            stats: &lane.stats,
        }
    }

    /// Returns the committed operation counts on the active lane.
    #[must_use]
    pub fn stats(&self) -> &UnweightedStats {
        &self.lane().stats
    }

    /// Returns the current frame nesting depth on the active lane.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.lane().frames.len()
    }

    /// Returns the current dummy-lane nesting depth (`0` when on the real active lane).
    #[must_use]
    pub fn dummy_depth(&self) -> usize {
        self.dummies.len()
    }

    /// Returns `true` when executing inside an isolated dummy lane.
    #[must_use]
    pub fn is_in_dummy(&self) -> bool {
        !self.dummies.is_empty()
    }

    /// Returns the innermost inherited budget deadline, ignoring stop caps.
    #[must_use]
    pub fn current_budget_deadline(&self) -> Option<WorkMark> {
        self.lane().current_budget_deadline().get()
    }

    /// Returns the innermost inherited stop deadline, ignoring budget caps.
    #[must_use]
    pub fn current_stop_deadline(&self) -> Option<WorkMark> {
        self.lane().current_stop_deadline().get()
    }

    /// Returns the innermost effective deadline (`min(budget, stop)`).
    #[must_use]
    pub fn current_effective_deadline(&self) -> Option<WorkMark> {
        self.lane().current_effective_deadline().get()
    }

    /// Returns remaining planning budget ignoring stop caps, or `None` if no budget cap is open.
    #[must_use]
    pub fn current_budget_remaining(&self) -> Option<Work> {
        self.lane()
            .current_budget_deadline()
            .remaining(self.lane().now)
    }

    /// Returns `true` when an open frame's effective deadline has been reached.
    #[inline]
    #[must_use]
    pub fn is_expired(&self) -> bool {
        self.lane().is_expired()
    }

    /// Saturatingly charges `delta` work to the currently active lane.
    #[inline]
    pub fn charge(&mut self, delta: Work) {
        let lane = self.lane_mut();
        lane.now = lane.now.saturating_add(delta);
    }

    /// Records `ops` in `family` and charges the priced [`Work`] to the active lane.
    pub fn record(&mut self, weights: FamilyWeights, family: CounterFamily, ops: Ops) -> Work {
        let cost = weights.price(family, ops);
        let lane = self.lane_mut();
        lane.stats.record(family, ops);
        lane.now = lane.now.saturating_add(cost);
        cost
    }

    /// Absorbs a [`ClockDelta`] directly onto the active lane, preserving per-family stats.
    pub fn absorb_delta(&mut self, delta: ClockDelta) {
        let lane = self.lane_mut();
        lane.stats.merge(delta.stats());
        lane.now = lane.now.saturating_add(delta.work());
    }

    /// Runs `f` under a scoped planning [`BudgetCap`] frame.
    pub fn with_budget<R>(&mut self, cap: BudgetCap, f: impl FnOnce(&mut Self) -> R) -> R {
        let depth = self.push_frame(Some(cap), None);
        let out = f(self);
        self.pop_to(depth);
        out
    }

    /// Runs `f` under a scoped hard [`StopCap`] frame.
    pub fn with_stop<R>(&mut self, cap: StopCap, f: impl FnOnce(&mut Self) -> R) -> R {
        let depth = self.push_frame(None, Some(cap));
        let out = f(self);
        self.pop_to(depth);
        out
    }

    /// Runs `f` inside an isolated throwaway dummy lane.
    pub fn with_dummy<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let depth = self.enter_dummy_lane();
        let out = f(self);
        self.exit_dummy_to(depth);
        out
    }

    /// Runs `f` inside an isolated dummy lane and returns its accumulated [`ClockDelta`].
    pub fn with_dummy_tracked<R>(
        &mut self,
        worker: WorkerId,
        f: impl FnOnce(&mut Self) -> R,
    ) -> (R, ClockDelta) {
        let depth = self.enter_dummy_lane();
        let out = f(self);
        let delta = self.dummies.pop().map_or_else(
            || ClockDelta::zero(worker),
            |lane| {
                ClockDelta::new(
                    worker,
                    lane.stats,
                    lane.now.saturating_since(WorkMark::ZERO),
                )
            },
        );
        self.exit_dummy_to(depth);
        (out, delta)
    }

    pub(super) fn push_frame(&mut self, budget: Option<BudgetCap>, stop: Option<StopCap>) -> usize {
        self.lane_mut().push_frame(budget, stop)
    }

    pub(super) fn pop_to(&mut self, depth: usize) {
        self.lane_mut().pop_to(depth);
    }

    fn enter_dummy_lane(&mut self) -> usize {
        let saved = self.dummies.len();
        self.dummies.push(ClockLane::default());
        saved
    }

    fn exit_dummy_to(&mut self, depth: usize) {
        self.dummies.truncate(depth);
    }

    /// Opens an RAII planning [`BudgetGuard`] clamped to any enclosing budget deadline.
    pub fn push_budget(&mut self, cap: BudgetCap) -> BudgetGuard<'_> {
        let start = self.now();
        let saved_depth = self.push_frame(Some(cap), None);
        let budget_deadline = self
            .current_budget_deadline()
            .unwrap_or_else(|| start.saturating_add(cap.get()));
        BudgetGuard {
            stack: self,
            start,
            budget_deadline,
            saved_depth,
        }
    }

    /// Opens an RAII planning [`BudgetGuard`] paired with an outer [`StopCap`].
    ///
    /// The stop cap bounds expiry only and never affects [`BudgetGuard::remaining`].
    pub fn push_budget_with_stop(&mut self, budget: BudgetCap, stop: StopCap) -> BudgetGuard<'_> {
        let start = self.now();
        let saved_depth = self.push_frame(Some(budget), Some(stop));
        let budget_deadline = self
            .current_budget_deadline()
            .unwrap_or_else(|| start.saturating_add(budget.get()));
        BudgetGuard {
            stack: self,
            start,
            budget_deadline,
            saved_depth,
        }
    }

    /// Opens an RAII hard [`StopGuard`] that never exposes a remaining budget.
    pub fn push_stop(&mut self, cap: StopCap) -> StopGuard<'_> {
        let start = self.now();
        let saved_depth = self.push_frame(None, Some(cap));
        StopGuard {
            stack: self,
            start,
            saved_depth,
        }
    }

    /// Enters an isolated RAII [`DummyGuard`] on a fresh throwaway lane.
    pub fn enter_dummy(&mut self) -> DummyGuard<'_> {
        let saved_dummy_depth = self.enter_dummy_lane();
        DummyGuard {
            stack: self,
            saved_dummy_depth,
        }
    }

    /// Drains work accumulated on the real active lane since the previous delta flush.
    ///
    /// While executing inside a dummy lane, returns [`ClockDelta::zero`] without mutating
    /// the real lane.
    pub fn take_delta(&mut self, worker: WorkerId) -> ClockDelta {
        if self.is_in_dummy() {
            return ClockDelta::zero(worker);
        }
        let work = self.active.now.saturating_since(self.active.flushed_at);
        let stats = self.active.stats.diff(&self.active.flushed_stats);
        self.active.flushed_at = self.active.now;
        self.active.flushed_stats = self.active.stats;
        ClockDelta::new(worker, stats, work)
    }
}

/// Read-only view exposing only committed [`WorkMark`] progress and [`Ops`] counters.
///
/// Deadlines, remaining budgets, and stop caps are intentionally inaccessible here.
#[derive(Clone, Copy, Debug)]
pub struct ClockView<'a> {
    now: WorkMark,
    stats: &'a UnweightedStats,
}

impl ClockView<'_> {
    /// Returns the current monotonic [`WorkMark`].
    #[must_use]
    pub const fn now(&self) -> WorkMark {
        self.now
    }

    /// Returns the committed [`Ops`] recorded in `family`.
    #[must_use]
    pub const fn ops(&self, family: CounterFamily) -> Ops {
        self.stats.get(family)
    }

    /// Returns the full committed [`UnweightedStats`] snapshot.
    #[must_use]
    pub const fn stats(&self) -> &UnweightedStats {
        self.stats
    }

    /// Returns the saturating sum of committed [`Ops`] across all families.
    #[must_use]
    pub fn total_ops(&self) -> Ops {
        self.stats.total()
    }
}

/// RAII planning budget guard clamped to enclosing budget deadlines.
///
/// Stop caps are excluded from [`BudgetGuard::remaining`], preserving prefix invariance.
#[must_use = "dropping the guard immediately lifts its budget frame"]
#[derive(Debug)]
pub struct BudgetGuard<'a> {
    stack: &'a mut ClockStack,
    start: WorkMark,
    budget_deadline: WorkMark,
    saved_depth: usize,
}

impl BudgetGuard<'_> {
    /// Returns the remaining planning budget, ignoring any enclosing stop caps.
    #[must_use]
    pub fn remaining(&self) -> Work {
        self.budget_deadline.saturating_since(self.stack.now())
    }

    /// Returns the [`Work`] elapsed since this guard was pushed.
    #[must_use]
    pub fn spent(&self) -> Work {
        self.stack.now().saturating_since(self.start)
    }

    /// Returns `true` when the effective deadline (budget or enclosing stop) is reached.
    #[must_use]
    pub fn is_expired(&self) -> bool {
        self.stack.is_expired()
    }

    /// Saturatingly charges `delta` work to the active lane.
    pub fn charge(&mut self, delta: Work) {
        self.stack.charge(delta);
    }

    /// Records `ops` in `family` and charges the priced [`Work`].
    pub fn record(&mut self, weights: FamilyWeights, family: CounterFamily, ops: Ops) -> Work {
        self.stack.record(weights, family, ops)
    }

    /// Returns a read-only [`ClockView`] of committed progress.
    #[must_use]
    pub fn view(&self) -> ClockView<'_> {
        self.stack.view()
    }

    /// Opens a nested planning [`BudgetGuard`].
    pub fn push_budget(&mut self, cap: BudgetCap) -> BudgetGuard<'_> {
        self.stack.push_budget(cap)
    }

    /// Opens a nested planning [`BudgetGuard`] paired with a [`StopCap`].
    pub fn push_budget_with_stop(&mut self, budget: BudgetCap, stop: StopCap) -> BudgetGuard<'_> {
        self.stack.push_budget_with_stop(budget, stop)
    }

    /// Opens a nested hard [`StopGuard`].
    pub fn push_stop(&mut self, cap: StopCap) -> StopGuard<'_> {
        self.stack.push_stop(cap)
    }

    /// Enters an isolated [`DummyGuard`] on a fresh throwaway lane.
    pub fn enter_dummy(&mut self) -> DummyGuard<'_> {
        self.stack.enter_dummy()
    }

    /// Closes this guard and returns the [`Work`] elapsed inside it.
    #[must_use]
    pub fn finish(self) -> Work {
        self.spent()
    }
}

impl Drop for BudgetGuard<'_> {
    fn drop(&mut self) {
        self.stack.pop_to(self.saved_depth);
    }
}

/// RAII hard stop guard providing compile-time prefix invariance.
///
/// [`StopGuard`] exposes only [`StopGuard::is_stopped`] and [`StopGuard::spent`] (plus
/// charge/nesting helpers); it intentionally provides no `remaining()` method:
///
/// ```compile_fail,E0599
/// use milp_core::clock::{ClockStack, StopCap, Work};
///
/// let mut stack = ClockStack::new();
/// let guard = stack.push_stop(StopCap::new(Work::from_units(4)));
/// let _ = guard.remaining();
/// ```
#[must_use = "dropping the guard immediately lifts its stop frame"]
#[derive(Debug)]
pub struct StopGuard<'a> {
    stack: &'a mut ClockStack,
    start: WorkMark,
    saved_depth: usize,
}

impl StopGuard<'_> {
    /// Returns `true` once the effective stop deadline has been reached.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.stack.is_expired()
    }

    /// Returns the [`Work`] elapsed since this stop guard was pushed.
    #[must_use]
    pub fn spent(&self) -> Work {
        self.stack.now().saturating_since(self.start)
    }

    /// Saturatingly charges `delta` work to the active lane.
    pub fn charge(&mut self, delta: Work) {
        self.stack.charge(delta);
    }

    /// Records `ops` in `family` and charges the priced [`Work`].
    pub fn record(&mut self, weights: FamilyWeights, family: CounterFamily, ops: Ops) -> Work {
        self.stack.record(weights, family, ops)
    }

    /// Returns a read-only [`ClockView`] of committed progress.
    #[must_use]
    pub fn view(&self) -> ClockView<'_> {
        self.stack.view()
    }

    /// Opens a nested planning [`BudgetGuard`].
    pub fn push_budget(&mut self, cap: BudgetCap) -> BudgetGuard<'_> {
        self.stack.push_budget(cap)
    }

    /// Opens a nested hard [`StopGuard`].
    pub fn push_stop(&mut self, cap: StopCap) -> StopGuard<'_> {
        self.stack.push_stop(cap)
    }

    /// Enters an isolated [`DummyGuard`] on a fresh throwaway lane.
    pub fn enter_dummy(&mut self) -> DummyGuard<'_> {
        self.stack.enter_dummy()
    }

    /// Closes this guard and returns the [`Work`] elapsed inside it.
    #[must_use]
    pub fn finish(self) -> Work {
        self.spent()
    }
}

impl Drop for StopGuard<'_> {
    fn drop(&mut self) {
        self.stack.pop_to(self.saved_depth);
    }
}

/// RAII isolation guard routing all work and nested frames onto a throwaway lane.
///
/// Dropping this guard restores the enclosing lane bit-for-bit.
#[must_use = "dropping the guard immediately exits the isolated dummy lane"]
#[derive(Debug)]
pub struct DummyGuard<'a> {
    stack: &'a mut ClockStack,
    saved_dummy_depth: usize,
}

impl DummyGuard<'_> {
    /// Returns the throwaway [`Work`] accumulated inside this dummy lane.
    #[must_use]
    pub fn spent(&self) -> Work {
        self.stack.now().saturating_since(WorkMark::ZERO)
    }

    /// Saturatingly charges `delta` work to the throwaway dummy lane.
    pub fn charge(&mut self, delta: Work) {
        self.stack.charge(delta);
    }

    /// Records `ops` in `family` on the throwaway dummy lane.
    pub fn record(&mut self, weights: FamilyWeights, family: CounterFamily, ops: Ops) -> Work {
        self.stack.record(weights, family, ops)
    }

    /// Returns a read-only [`ClockView`] of the throwaway dummy lane.
    #[must_use]
    pub fn view(&self) -> ClockView<'_> {
        self.stack.view()
    }

    /// Opens a nested planning [`BudgetGuard`] isolated inside this dummy lane.
    pub fn push_budget(&mut self, cap: BudgetCap) -> BudgetGuard<'_> {
        self.stack.push_budget(cap)
    }

    /// Opens a nested hard [`StopGuard`] isolated inside this dummy lane.
    pub fn push_stop(&mut self, cap: StopCap) -> StopGuard<'_> {
        self.stack.push_stop(cap)
    }

    /// Enters a further nested isolated dummy lane.
    pub fn enter_dummy(&mut self) -> DummyGuard<'_> {
        self.stack.enter_dummy()
    }

    /// Closes this guard and returns the throwaway [`Work`] spent inside it.
    #[must_use]
    pub fn finish(self) -> Work {
        self.spent()
    }
}

impl Drop for DummyGuard<'_> {
    fn drop(&mut self) {
        self.stack.exit_dummy_to(self.saved_dummy_depth);
    }
}
