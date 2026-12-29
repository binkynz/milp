//! Worker-local [`DetClock`], cooperative [`CancelToken`], per-worker [`ClockDelta`], and
//! coordinator [`GlobalClock`] aggregation.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{
    BudgetCap, BudgetGuard, ClockStack, ClockView, CounterFamily, DummyGuard, FamilyWeights, Ops,
    StopCap, StopGuard, UnweightedStats, Work, WorkMark,
};
use crate::coord::WorkerId;

/// Reason a cooperative stop check halted execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StopReason {
    /// An external or cooperative [`CancelToken`] signaled cancellation.
    Cancelled,
    /// Cumulative deterministic [`Work`] reached its configured limit.
    WorkLimit,
}

/// Outcome of polling a [`GlobalClock`] barrier check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CheckOutcome {
    /// Execution may continue.
    Continue,
    /// Execution should stop cooperatively for the reported reason.
    Stop(StopReason),
}

type CancelHook = Arc<dyn Fn() -> bool + Send + Sync>;

struct CancelInner {
    flag: AtomicBool,
    hook: Option<CancelHook>,
}

/// Cooperative cancellation token supporting both an atomic flag and an optional
/// polling callback (enabling deadline checks on single-threaded WebAssembly targets).
#[derive(Clone)]
pub struct CancelToken {
    inner: Arc<CancelInner>,
}

impl CancelToken {
    /// Creates an uncancelled token backed solely by an [`AtomicBool`].
    #[must_use]
    pub fn new() -> CancelToken {
        CancelToken {
            inner: Arc::new(CancelInner {
                flag: AtomicBool::new(false),
                hook: None,
            }),
        }
    }

    /// Creates a token that also polls `hook` whenever [`CancelToken::is_cancelled`] is checked.
    #[must_use]
    pub fn with_hook(hook: impl Fn() -> bool + Send + Sync + 'static) -> CancelToken {
        CancelToken {
            inner: Arc::new(CancelInner {
                flag: AtomicBool::new(false),
                hook: Some(Arc::new(hook)),
            }),
        }
    }

    /// Latches the atomic cancellation flag.
    pub fn cancel(&self) {
        self.inner.flag.store(true, Ordering::Release);
    }

    /// Returns `true` if the atomic flag is set or the optional poll hook returns `true`.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.inner.flag.load(Ordering::Acquire)
            || self.inner.hook.as_ref().is_some_and(|hook| hook())
    }

    /// Returns `true` if a cooperative poll hook is attached.
    #[must_use]
    pub fn has_hook(&self) -> bool {
        self.inner.hook.is_some()
    }
}

impl Default for CancelToken {
    fn default() -> CancelToken {
        CancelToken::new()
    }
}

impl fmt::Debug for CancelToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CancelToken")
            .field("flag", &self.inner.flag.load(Ordering::Acquire))
            .field("has_hook", &self.inner.hook.is_some())
            .finish()
    }
}

/// Worker-local deterministic clock pairing a sans-IO [`ClockStack`] with pricing
/// weights and an optional cooperative [`CancelToken`].
#[derive(Clone, Debug)]
pub struct DetClock {
    worker: WorkerId,
    weights: FamilyWeights,
    stack: ClockStack,
    cancel: Option<CancelToken>,
}

impl DetClock {
    /// Creates a worker-local clock at [`WorkMark::ZERO`] without a cancel token.
    #[must_use]
    pub fn new(worker: WorkerId, weights: FamilyWeights) -> DetClock {
        DetClock {
            worker,
            weights,
            stack: ClockStack::new(),
            cancel: None,
        }
    }

    /// Creates a worker-local clock bound to a cooperative [`CancelToken`].
    #[must_use]
    pub fn with_cancel(worker: WorkerId, weights: FamilyWeights, cancel: CancelToken) -> DetClock {
        DetClock {
            worker,
            weights,
            stack: ClockStack::new(),
            cancel: Some(cancel),
        }
    }

    /// Returns the owning logical worker identifier.
    #[must_use]
    pub const fn worker(&self) -> WorkerId {
        self.worker
    }

    /// Returns the family pricing weights.
    #[must_use]
    pub const fn weights(&self) -> FamilyWeights {
        self.weights
    }

    /// Returns the current monotonic [`WorkMark`] on the active lane.
    #[must_use]
    pub fn now(&self) -> WorkMark {
        self.stack.now()
    }

    /// Returns a read-only [`ClockView`] of committed progress.
    #[must_use]
    pub fn view(&self) -> ClockView<'_> {
        self.stack.view()
    }

    /// Returns a shared reference to the underlying sans-IO [`ClockStack`].
    #[must_use]
    pub fn stack(&self) -> &ClockStack {
        &self.stack
    }

    /// Records `ops` in `family` and charges the priced [`Work`].
    pub fn record(&mut self, family: CounterFamily, ops: Ops) -> Work {
        self.stack.record(self.weights, family, ops)
    }

    /// Saturatingly charges `delta` work directly to the active lane.
    pub fn charge(&mut self, delta: Work) {
        self.stack.charge(delta);
    }

    /// Opens an RAII planning [`BudgetGuard`].
    pub fn push_budget(&mut self, cap: BudgetCap) -> BudgetGuard<'_> {
        self.stack.push_budget(cap)
    }

    /// Opens an RAII planning [`BudgetGuard`] paired with an outer [`StopCap`].
    pub fn push_budget_with_stop(&mut self, budget: BudgetCap, stop: StopCap) -> BudgetGuard<'_> {
        self.stack.push_budget_with_stop(budget, stop)
    }

    /// Opens an RAII hard [`StopGuard`].
    pub fn push_stop(&mut self, cap: StopCap) -> StopGuard<'_> {
        self.stack.push_stop(cap)
    }

    /// Enters an isolated RAII [`DummyGuard`].
    pub fn enter_dummy(&mut self) -> DummyGuard<'_> {
        self.stack.enter_dummy()
    }

    /// Returns `true` if the active frame deadline has expired.
    #[must_use]
    pub fn is_expired(&self) -> bool {
        self.stack.is_expired()
    }

    /// Returns `true` if the attached [`CancelToken`] is cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(CancelToken::is_cancelled)
    }

    /// Returns the cooperative [`CancelToken`] attached to this clock, if any.
    #[must_use]
    pub fn cancel_token(&self) -> Option<&CancelToken> {
        self.cancel.as_ref()
    }

    /// Absorbs a [`ClockDelta`] directly onto the active lane, preserving per-family stats.
    pub fn absorb_delta(&mut self, delta: ClockDelta) {
        self.stack.absorb_delta(delta);
    }

    /// Runs `f` under a scoped planning [`BudgetCap`] frame.
    pub fn with_budget<R>(&mut self, cap: BudgetCap, f: impl FnOnce(&mut Self) -> R) -> R {
        let depth = self.stack.push_frame(Some(cap), None);
        let out = f(self);
        self.stack.pop_to(depth);
        out
    }

    /// Runs `f` under a scoped hard [`StopCap`] frame.
    pub fn with_stop<R>(&mut self, cap: StopCap, f: impl FnOnce(&mut Self) -> R) -> R {
        let depth = self.stack.push_frame(None, Some(cap));
        let out = f(self);
        self.stack.pop_to(depth);
        out
    }

    /// Runs `f` inside an isolated throwaway dummy lane.
    pub fn with_dummy<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let mut stack = std::mem::take(&mut self.stack);
        let out = stack.with_dummy(|s| {
            self.stack = std::mem::take(s);
            let res = f(self);
            *s = std::mem::take(&mut self.stack);
            res
        });
        self.stack = stack;
        out
    }

    /// Runs `f` inside an isolated dummy lane and returns its accumulated [`ClockDelta`].
    pub fn with_dummy_tracked<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> (R, ClockDelta) {
        let worker = self.worker;
        let mut stack = std::mem::take(&mut self.stack);
        let (out, delta) = stack.with_dummy_tracked(worker, |s| {
            self.stack = std::mem::take(s);
            let res = f(self);
            *s = std::mem::take(&mut self.stack);
            res
        });
        self.stack = stack;
        (out, delta)
    }

    pub(super) fn push_budget_raw(&mut self, cap: BudgetCap) -> usize {
        self.stack.push_frame(Some(cap), None)
    }

    pub(super) fn pop_frame_raw(&mut self, depth: usize) {
        self.stack.pop_to(depth);
    }

    /// Returns `true` if the active frame deadline has expired or cancellation was signaled.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.is_expired() || self.is_cancelled()
    }

    /// Drains pending work into a [`ClockDelta`] for merging into [`GlobalClock`].
    pub fn take_delta(&mut self) -> ClockDelta {
        self.stack.take_delta(self.worker)
    }
}

/// Epoch-level work delta emitted by one worker for canonical [`WorkerId`]-ordered merging.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClockDelta {
    worker: WorkerId,
    stats: UnweightedStats,
    work: Work,
}

impl ClockDelta {
    /// Creates a clock delta for `worker`.
    #[must_use]
    pub const fn new(worker: WorkerId, stats: UnweightedStats, work: Work) -> ClockDelta {
        ClockDelta {
            worker,
            stats,
            work,
        }
    }

    /// Creates a zero-work clock delta for `worker`.
    #[must_use]
    pub const fn zero(worker: WorkerId) -> ClockDelta {
        ClockDelta {
            worker,
            stats: UnweightedStats::ZERO,
            work: Work::ZERO,
        }
    }

    /// Returns the worker that produced this delta.
    #[must_use]
    pub const fn worker(&self) -> WorkerId {
        self.worker
    }

    /// Returns the incremental unweighted operation counts.
    #[must_use]
    pub const fn stats(&self) -> &UnweightedStats {
        &self.stats
    }

    /// Returns the incremental priced deterministic [`Work`].
    #[must_use]
    pub const fn work(&self) -> Work {
        self.work
    }
}

/// Per-worker cumulative work and unweighted operation tally.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Tally {
    work: Work,
    stats: UnweightedStats,
}

/// Coordinator-owned deterministic clock aggregating worker [`ClockDelta`]s at epoch
/// barriers in canonical [`WorkerId`] order.
#[derive(Clone, Debug)]
pub struct GlobalClock {
    weights: FamilyWeights,
    workers: Vec<Tally>,
    level_work: Work,
    level_stats: UnweightedStats,
    historical_work: Work,
    historical_stats: UnweightedStats,
    epoch: u64,
}

impl GlobalClock {
    /// Creates an empty global clock priced by `weights`.
    #[must_use]
    pub fn new(weights: FamilyWeights) -> GlobalClock {
        GlobalClock {
            weights,
            workers: Vec::new(),
            level_work: Work::ZERO,
            level_stats: UnweightedStats::ZERO,
            historical_work: Work::ZERO,
            historical_stats: UnweightedStats::ZERO,
            epoch: 0,
        }
    }

    /// Creates a global clock seeded with historical work carried over from earlier phases.
    #[must_use]
    pub fn with_historical(
        weights: FamilyWeights,
        historical_work: Work,
        historical_stats: UnweightedStats,
    ) -> GlobalClock {
        GlobalClock {
            weights,
            workers: Vec::new(),
            level_work: Work::ZERO,
            level_stats: UnweightedStats::ZERO,
            historical_work,
            historical_stats,
            epoch: 0,
        }
    }

    /// Returns the pricing weights carried by this global clock.
    #[must_use]
    pub const fn weights(&self) -> FamilyWeights {
        self.weights
    }

    /// Merges worker [`ClockDelta`] reports deterministically in canonical [`WorkerId`]
    /// order without sorting or allocating temporary buffers, advancing the epoch by one.
    pub fn merge_deltas(&mut self, deltas: impl IntoIterator<Item = ClockDelta>) {
        for delta in deltas {
            let idx = delta.worker.index();
            if idx >= self.workers.len() {
                self.workers.resize(idx.saturating_add(1), Tally::default());
            }
            if let Some(tally) = self.workers.get_mut(idx) {
                tally.work = tally.work.saturating_add(delta.work);
                tally.stats.merge(&delta.stats);
            }
            self.level_stats.merge(&delta.stats);
        }

        self.level_work = self
            .workers
            .iter()
            .map(|tally| tally.work)
            .fold(Work::ZERO, Work::saturating_add);
        self.epoch = self.epoch.saturating_add(1);
    }

    /// Merges the unflushed work of `clock` as a single epoch and returns the merged [`Work`].
    pub fn absorb(&mut self, clock: &mut DetClock) -> Work {
        let delta = clock.take_delta();
        self.merge_deltas([delta]);
        delta.work()
    }

    /// Folds current phase/level totals into the historical baseline and clears per-worker maps.
    pub fn roll_over(&mut self) {
        self.historical_work = self.historical_work.saturating_add(self.level_work);
        self.historical_stats.merge(&self.level_stats);
        self.workers.clear();
        self.level_work = Work::ZERO;
        self.level_stats = UnweightedStats::ZERO;
    }

    /// Returns work accumulated in the current active phase/level.
    #[must_use]
    pub const fn level_work(&self) -> Work {
        self.level_work
    }

    /// Returns historical work accumulated prior to the current active phase/level.
    #[must_use]
    pub const fn historical_work(&self) -> Work {
        self.historical_work
    }

    /// Returns total cumulative deterministic work (`historical + current level`).
    #[must_use]
    pub const fn total_work(&self) -> Work {
        self.historical_work.saturating_add(self.level_work)
    }

    /// Returns work merged for `worker` in the current phase/level.
    #[must_use]
    pub fn worker_work(&self, worker: WorkerId) -> Work {
        self.workers
            .get(worker.index())
            .map_or(Work::ZERO, |tally| tally.work)
    }

    /// Returns unweighted operation counts for the current phase/level.
    #[must_use]
    pub const fn stats(&self) -> &UnweightedStats {
        &self.level_stats
    }

    /// Returns cumulative unweighted operation counts across historical and current phases.
    #[must_use]
    pub fn cumulative_stats(&self) -> UnweightedStats {
        let mut combined = self.historical_stats;
        combined.merge(&self.level_stats);
        combined
    }

    /// Returns the number of epoch barriers merged so far.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Evaluates barrier stop conditions against optional `limit` and `cancel`.
    #[must_use]
    pub fn check(&self, limit: Option<Work>, cancel: Option<&CancelToken>) -> CheckOutcome {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            return CheckOutcome::Stop(StopReason::Cancelled);
        }
        if limit.is_some_and(|cap| self.total_work() >= cap) {
            return CheckOutcome::Stop(StopReason::WorkLimit);
        }
        CheckOutcome::Continue
    }
}
