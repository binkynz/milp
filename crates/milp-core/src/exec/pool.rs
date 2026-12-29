//! Bounded caller-owned OS thread pool with `SolveId`-partitioned fair round-robin
//! scheduling, `WORKER_DEPTH` nesting guards, panic isolation, and full barrier drain.

use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::num::NonZeroU64;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::{fmt, thread};

use crate::clock::CancelToken;
use crate::coord::WorkerId;
use crate::exec::{Error, SolveId, ThreadPoolConfig, WorkerCount, run_inline_only};

thread_local! {
    static WORKER_DEPTH: Cell<u32> = const { Cell::new(0) };
}

struct WorkerDepthGuard {
    outer: u32,
}

impl WorkerDepthGuard {
    fn enter() -> WorkerDepthGuard {
        let outer = WORKER_DEPTH.get();
        WORKER_DEPTH.set(outer.saturating_add(1));
        WorkerDepthGuard { outer }
    }

    fn run<R>(task: impl FnOnce() -> R) -> thread::Result<R> {
        let _depth = WorkerDepthGuard::enter();
        catch_unwind(AssertUnwindSafe(task))
    }
}

impl Drop for WorkerDepthGuard {
    fn drop(&mut self) {
        WORKER_DEPTH.set(self.outer);
    }
}

/// Returns `true` while the current thread is executing inside a multi-worker epoch task.
pub(super) fn inside_worker() -> bool {
    WORKER_DEPTH.get() > 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoolShutdown {
    Running,
    ShuttingDown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueHealth {
    Healthy,
    Poisoned { worker: Option<WorkerId> },
}

impl QueueHealth {
    const fn is_poisoned(self) -> bool {
        matches!(self, QueueHealth::Poisoned { .. })
    }

    fn poison(&mut self, worker: WorkerId) {
        match self {
            QueueHealth::Healthy => {
                *self = QueueHealth::Poisoned {
                    worker: Some(worker),
                };
            }
            QueueHealth::Poisoned { worker: existing } => {
                existing.get_or_insert(worker);
            }
        }
    }

    fn poison_unknown(&mut self) {
        if matches!(self, QueueHealth::Healthy) {
            *self = QueueHealth::Poisoned { worker: None };
        }
    }
}

struct QueuedTask {
    worker: WorkerId,
    cancel: Option<CancelToken>,
    run: Box<dyn FnOnce() + Send + 'static>,
}

struct SolveQueue {
    tasks: VecDeque<QueuedTask>,
    in_flight: usize,
    health: QueueHealth,
    barrier: Arc<Condvar>,
}

struct PoolState {
    solves: BTreeMap<SolveId, SolveQueue>,
    rr_cursor: SolveId,
    shutdown: PoolShutdown,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work_available: Condvar,
    next_solve: AtomicU64,
}

struct PoolInner {
    shared: Arc<PoolShared>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl fmt::Debug for PoolInner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PoolInner")
            .field("threads", &self.handles.len())
            .finish_non_exhaustive()
    }
}

impl Drop for PoolInner {
    fn drop(&mut self) {
        if let Ok(mut state) = self.shared.state.lock() {
            state.shutdown = PoolShutdown::ShuttingDown;
        }
        self.shared.work_available.notify_all();
        for handle in self.handles.drain(..) {
            if handle.join().is_err() {
                #[cfg(feature = "tracing")]
                tracing::error!("pool worker thread panicked during shutdown");
            }
        }
    }
}

struct SolveDrainGuard {
    shared: Option<Arc<PoolShared>>,
    solve: SolveId,
}

impl SolveDrainGuard {
    fn disarm(&mut self) {
        self.shared.take();
    }
}

impl Drop for SolveDrainGuard {
    fn drop(&mut self) {
        let Some(shared) = self.shared.take() else {
            return;
        };
        let Ok(mut state) = shared.state.lock() else {
            return;
        };
        if let Some(queue) = state.solves.get_mut(&self.solve) {
            queue.health.poison_unknown();
            queue.tasks.clear();
        }
        while let Some(barrier_ref) = state
            .solves
            .get(&self.solve)
            .filter(|q| q.in_flight > 0)
            .map(|q| Arc::clone(&q.barrier))
        {
            match barrier_ref.wait(state) {
                Ok(next) => state = next,
                Err(_) => return,
            }
        }
        state.solves.remove(&self.solve);
    }
}

struct Slots<R>(Vec<Mutex<Option<R>>>);

impl<R> Slots<R> {
    fn new(workers: usize) -> Slots<R> {
        Slots((0..workers).map(|_| Mutex::new(None)).collect())
    }

    fn fill(&self, worker: WorkerId, task: &impl Fn(WorkerId) -> R) {
        let out = task(worker);
        if let Some(cell) = self.0.get(worker.index())
            && let Ok(mut slot) = cell.lock()
        {
            *slot = Some(out);
        }
    }

    fn into_vec(self, solve: SolveId) -> Result<Vec<R>, Error> {
        let mut out = Vec::with_capacity(self.0.len());
        for cell in self.0 {
            let mut guard = cell.into_inner().map_err(|_| Error::WorkerPanicked {
                solve,
                worker: None,
            })?;
            let val = guard.take().ok_or(Error::Cancelled { solve })?;
            out.push(val);
        }
        Ok(out)
    }
}

fn run_queued_task(task: QueuedTask, poisoned: bool) -> bool {
    let QueuedTask { cancel, run, .. } = task;
    WorkerDepthGuard::run(move || {
        let aborted = poisoned || cancel.as_ref().is_some_and(CancelToken::is_cancelled);
        if aborted {
            drop(run);
        } else {
            run();
        }
    })
    .is_err()
}

fn next_solve_cursor(id: SolveId) -> SolveId {
    match id {
        SolveId::Caller(n) => match n.checked_add(1) {
            Some(next) => SolveId::Caller(next),
            None => SolveId::Pool(NonZeroU64::MIN),
        },
        SolveId::Pool(n) => match n.get().checked_add(1).and_then(NonZeroU64::new) {
            Some(next) => SolveId::Pool(next),
            None => SolveId::Caller(0),
        },
    }
}

fn pick_fair_solve(state: &mut PoolState) -> Option<(SolveId, QueuedTask)> {
    let target = state
        .solves
        .range(state.rr_cursor..)
        .chain(state.solves.range(..state.rr_cursor))
        .find(|(_, queue)| !queue.tasks.is_empty())
        .map(|(&id, _)| id)?;

    let queue = state.solves.get_mut(&target)?;
    let task = queue.tasks.pop_front()?;
    queue.in_flight = queue.in_flight.saturating_add(1);
    state.rr_cursor = next_solve_cursor(target);

    Some((target, task))
}

fn pool_worker_loop(shared: &Arc<PoolShared>) {
    loop {
        let (solve, task, poisoned) = {
            let Ok(mut state) = shared.state.lock() else {
                return;
            };
            loop {
                if let Some((solve, task)) = pick_fair_solve(&mut state) {
                    let poisoned = state
                        .solves
                        .get(&solve)
                        .is_some_and(|queue| queue.health.is_poisoned());
                    break (solve, task, poisoned);
                }
                if state.shutdown == PoolShutdown::ShuttingDown {
                    return;
                }
                match shared.work_available.wait(state) {
                    Ok(next) => state = next,
                    Err(_) => return,
                }
            }
        };

        let worker = task.worker;
        let panicked = run_queued_task(task, poisoned);

        let Ok(mut state) = shared.state.lock() else {
            return;
        };
        if let Some(queue) = state.solves.get_mut(&solve) {
            queue.in_flight = queue.in_flight.saturating_sub(1);
            if panicked {
                queue.health.poison(worker);
            }
            if queue.tasks.is_empty() && queue.in_flight == 0 {
                queue.barrier.notify_all();
            }
        }
    }
}

/// Caller-owned bounded pool of persistent OS worker threads (`Clone` via `Arc`).
///
/// Dropping the final handle cleanly signals shutdown and joins every worker thread.
#[derive(Clone, Debug)]
pub struct ThreadPool {
    inner: Arc<PoolInner>,
}

impl ThreadPool {
    /// Spawns a bounded persistent thread pool configured by `config`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidNamePrefix`], [`Error::InvalidStackSize`], or
    /// [`Error::SpawnFailed`] if configuration is invalid or thread creation fails.
    pub fn new(config: &ThreadPoolConfig) -> Result<ThreadPool, Error> {
        if config.name_prefix.contains('\0') {
            return Err(Error::InvalidNamePrefix);
        }
        if config.stack_size == Some(0) {
            return Err(Error::InvalidStackSize);
        }

        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                solves: BTreeMap::new(),
                rr_cursor: SolveId::Caller(0),
                shutdown: PoolShutdown::Running,
            }),
            work_available: Condvar::new(),
            next_solve: AtomicU64::new(1),
        });

        let mut inner = PoolInner {
            shared: Arc::clone(&shared),
            handles: Vec::with_capacity(config.threads.as_usize()),
        };

        for index in 0..config.threads.get() {
            let mut builder =
                thread::Builder::new().name(format!("{}-{index}", config.name_prefix));
            if let Some(stack_size) = config.stack_size {
                builder = builder.stack_size(stack_size);
            }
            let thread_shared = Arc::clone(&shared);
            let handle = builder
                .spawn(move || pool_worker_loop(&thread_shared))
                .map_err(|err| Error::SpawnFailed {
                    index,
                    reason: err.to_string(),
                })?;
            inner.handles.push(handle);
        }

        Ok(ThreadPool {
            inner: Arc::new(inner),
        })
    }

    /// Returns the number of persistent OS threads owned by this pool.
    #[must_use]
    pub fn thread_count(&self) -> usize {
        self.inner.handles.len()
    }

    /// Allocates a unique [`SolveId`] from this pool's monotonic counter.
    #[must_use]
    pub fn next_solve_id(&self) -> SolveId {
        loop {
            let raw = self.inner.shared.next_solve.fetch_add(1, Ordering::Relaxed);
            if let Some(id) = NonZeroU64::new(raw) {
                return SolveId::Pool(id);
            }
        }
    }

    /// Executes one synchronous epoch for `solve` across `workers` logical workers.
    ///
    /// When `workers == WorkerCount::ONE`, runs inline without touching the pool queue.
    ///
    /// # Errors
    ///
    /// Returns [`Error::PoolShutDown`], [`Error::DuplicateSolve`], [`Error::Cancelled`],
    /// or [`Error::WorkerPanicked`] if the epoch cannot complete cleanly.
    pub fn execute_epoch<R, F>(
        &self,
        solve: SolveId,
        workers: WorkerCount,
        cancel: Option<&CancelToken>,
        task: F,
    ) -> Result<Vec<R>, Error>
    where
        F: Fn(WorkerId) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        if workers == WorkerCount::ONE {
            return run_inline_only(solve, cancel, &task);
        }

        let results = Arc::new(Slots::new(workers.as_usize()));
        let task_arc = Arc::new(task);
        let cancel_arc = cancel.cloned();
        let barrier = Arc::new(Condvar::new());
        let tasks = build_tasks(workers, &results, &task_arc, cancel_arc.as_ref());

        {
            let Ok(mut state) = self.inner.shared.state.lock() else {
                return Err(Error::WorkerPanicked {
                    solve,
                    worker: None,
                });
            };
            if state.shutdown == PoolShutdown::ShuttingDown {
                return Err(Error::PoolShutDown);
            }
            if state.solves.contains_key(&solve) {
                return Err(Error::DuplicateSolve { solve });
            }
            state.solves.insert(
                solve,
                SolveQueue {
                    tasks,
                    in_flight: 0,
                    health: QueueHealth::Healthy,
                    barrier: Arc::clone(&barrier),
                },
            );
        }
        self.inner.shared.work_available.notify_all();

        let mut drain_guard = SolveDrainGuard {
            shared: Some(Arc::clone(&self.inner.shared)),
            solve,
        };

        self.run_main_and_help(solve, cancel, &results, &task_arc);
        let health = self.await_barrier(solve);
        drain_guard.disarm();

        if let QueueHealth::Poisoned { worker } = health {
            return Err(Error::WorkerPanicked { solve, worker });
        }
        Arc::try_unwrap(results)
            .map_err(|_| Error::WorkerPanicked {
                solve,
                worker: None,
            })?
            .into_vec(solve)
    }

    fn run_main_and_help<R, F>(
        &self,
        solve: SolveId,
        cancel: Option<&CancelToken>,
        results: &Arc<Slots<R>>,
        task_arc: &Arc<F>,
    ) where
        F: Fn(WorkerId) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        let poisoned = {
            let Ok(state) = self.inner.shared.state.lock() else {
                return;
            };
            state
                .solves
                .get(&solve)
                .is_some_and(|queue| queue.health.is_poisoned())
        };
        if poisoned {
            return;
        }
        let outcome = WorkerDepthGuard::run(|| {
            if !cancel.is_some_and(CancelToken::is_cancelled) {
                results.fill(WorkerId::MAIN, &**task_arc);
            }
        });
        if outcome.is_err() {
            self.record_panic(solve, WorkerId::MAIN);
        }
    }

    fn await_barrier(&self, solve: SolveId) -> QueueHealth {
        loop {
            let claimed = {
                let Ok(mut state) = self.inner.shared.state.lock() else {
                    return QueueHealth::Poisoned { worker: None };
                };
                let Some(queue) = state.solves.get_mut(&solve) else {
                    return QueueHealth::Healthy;
                };
                if let Some(queued) = queue.tasks.pop_front() {
                    let poisoned = queue.health.is_poisoned();
                    Some((queued, poisoned))
                } else if queue.in_flight > 0 {
                    let barrier_ref = Arc::clone(&queue.barrier);
                    if barrier_ref.wait(state).is_err() {
                        return QueueHealth::Poisoned { worker: None };
                    }
                    continue;
                } else {
                    let finished = state.solves.remove(&solve);
                    return finished.map_or(QueueHealth::Healthy, |q| q.health);
                }
            };

            if let Some((queued, poisoned)) = claimed {
                let worker = queued.worker;
                if run_queued_task(queued, poisoned) {
                    self.record_panic(solve, worker);
                }
            }
        }
    }

    fn record_panic(&self, solve: SolveId, worker: WorkerId) {
        if let Ok(mut state) = self.inner.shared.state.lock()
            && let Some(queue) = state.solves.get_mut(&solve)
        {
            queue.health.poison(worker);
        }
    }
}

fn build_tasks<R, F>(
    workers: WorkerCount,
    results: &Arc<Slots<R>>,
    task_arc: &Arc<F>,
    cancel_arc: Option<&CancelToken>,
) -> VecDeque<QueuedTask>
where
    F: Fn(WorkerId) -> R + Send + Sync + 'static,
    R: Send + 'static,
{
    let mut tasks = VecDeque::with_capacity(workers.as_usize().saturating_sub(1));
    for w in 1..workers.get() {
        let worker = WorkerId::new(w);
        let task_ref = Arc::clone(task_arc);
        let results_ref = Arc::clone(results);
        let cancel_ref = cancel_arc.cloned();
        tasks.push_back(QueuedTask {
            worker,
            cancel: cancel_ref,
            run: Box::new(move || results_ref.fill(worker, &*task_ref)),
        });
    }
    tasks
}

pub(super) fn run_dedicated<R, F>(
    solve: SolveId,
    workers: WorkerCount,
    cancel: Option<&CancelToken>,
    task: &F,
) -> Result<Vec<R>, Error>
where
    F: Fn(WorkerId) -> R + Send + Sync,
    R: Send,
{
    if workers == WorkerCount::ONE {
        return run_inline_only(solve, cancel, task);
    }

    let results = Slots::new(workers.as_usize());
    let panicked: Mutex<Option<WorkerId>> = Mutex::new(None);
    let run = |worker: WorkerId| {
        let outcome = WorkerDepthGuard::run(|| {
            if !cancel.is_some_and(CancelToken::is_cancelled) {
                results.fill(worker, task);
            }
        });
        if outcome.is_err()
            && let Ok(mut slot) = panicked.lock()
        {
            slot.get_or_insert(worker);
        }
    };

    thread::scope(|scope| {
        for w in 1..workers.get() {
            let run = &run;
            scope.spawn(move || run(WorkerId::new(w)));
        }
        run(WorkerId::MAIN);
    });

    let Ok(slot) = panicked.lock() else {
        return Err(Error::WorkerPanicked {
            solve,
            worker: None,
        });
    };
    if let Some(worker) = *slot {
        return Err(Error::WorkerPanicked {
            solve,
            worker: Some(worker),
        });
    }
    drop(slot);
    results.into_vec(solve)
}

#[cfg(test)]
mod tests;
